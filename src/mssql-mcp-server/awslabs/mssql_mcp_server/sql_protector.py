# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pluggable SQL protectors applied to every query before it reaches the database.

A protector takes the SQL a caller submitted and either returns the SQL that is safe to
execute or raises `SqlProtectionError`.
"""

import logging
import re
import sqlglot
from abc import ABC, abstractmethod
from awslabs.mssql_mcp_server.mutable_sql_detector import (
    check_sql_injection_risk,
    detect_mutating_keywords,
)
from loguru import logger
from sqlglot import exp
from sqlglot.expressions.core import Expr, Expression
from sqlglot.tokenizer_core import TokenType
from typing import Sequence


# sqlglot warns on every Command fallback; splitting a batch can trigger several per query.
logging.getLogger('sqlglot').setLevel(logging.ERROR)

write_query_prohibited_key = 'Your MCP tool only allows readonly query. If you want to write, change the MCP configuration per README.md'
query_injection_risk_key = 'Your query contains risky injection patterns'


class SqlProtectionError(Exception):
    """Raised when a protector refuses to let a query run.

    `message` is safe to return to the caller; `reasons` holds diagnostic detail for logs.
    """

    def __init__(self, message: str, reasons: object = None):
        """Create the error with a caller-facing message and optional diagnostic reasons."""
        super().__init__(message)
        self.message = message
        self.reasons = reasons


class SqlProtector(ABC):
    """Checks a query and returns the SQL that is safe to execute, or raises."""

    @abstractmethod
    def protect(self, sql: str, *, readonly: bool) -> str:
        """Return SQL that is safe to execute.

        Args:
            sql: the query as submitted, or as returned by the previous protector.
            readonly: whether the target connection is in read-only mode.

        Raises:
            SqlProtectionError: if the query must not run.
        """


class RegexSqlProtector(SqlProtector):
    """The regex-based mutating-keyword and injection-pattern checks."""

    def protect(self, sql: str, *, readonly: bool) -> str:
        """Reject mutating SQL in read-only mode and injection patterns in every mode."""
        if readonly:
            matches = detect_mutating_keywords(sql)
            if matches:
                logger.info(f'query rejected: readonly mode, detected keywords: {matches}')
                raise SqlProtectionError(write_query_prohibited_key, matches)

        issues = check_sql_injection_risk(sql)
        if issues:
            logger.info(f'query rejected: injection risk, reasons:{issues}')
            raise SqlProtectionError(query_injection_risk_key, issues)

        return sql


class SqlProtectorChain(SqlProtector):
    """Runs protectors in order, feeding each one the SQL returned by the previous one.

    The first protector to raise stops the chain, so the query is rejected if any one rejects it.
    """

    def __init__(self, protectors: Sequence[SqlProtector]):
        """Create a chain from protectors, run in the order given. An empty chain is refused."""
        if not protectors:
            raise ValueError('SqlProtectorChain requires at least one protector')
        self.protectors: tuple[SqlProtector, ...] = tuple(protectors)

    def protect(self, sql: str, *, readonly: bool) -> str:
        """Pass the SQL through every protector in order."""
        for protector in self.protectors:
            sql = protector.protect(sql, readonly=readonly)
        return sql


query_not_verifiable_key = (
    'Your MCP tool only allows readonly query, and this query could not be verified as '
    'read-only. Use a single SELECT-style query.'
)

# Statement types allowed in a read-only batch, at the top level or inside IF / WHILE /
# BEGIN...END blocks. Anything else, including statements sqlglot does not model and falls back
# to parsing as `Command`, is rejected.
_READONLY_STATEMENT_TYPES: tuple[type[Expression], ...] = (
    exp.Select,
    exp.SetOperation,  # UNION / INTERSECT / EXCEPT
    exp.Declare,
    exp.Set,  # dangerous SET options are rejected by RegexSqlProtector
)

# sqlglot defines every DDL, DML, transaction-control and procedure-execution node in these
# modules (CREATE, DROP, ALTER, INSERT, UPDATE, DELETE, MERGE, COMMIT, ROLLBACK, EXECUTE, USE,
# KILL, TRUNCATE, NEXT VALUE FOR, Command, ...). Any node from them is rejected wherever it
# appears, so statement types added in later sqlglot releases are denied by default. Matching
# by module rather than by base class matters: `Drop` and `Alter` do not subclass `exp.DDL`.
_STATEMENT_MODULES = frozenset({'sqlglot.expressions.ddl', 'sqlglot.expressions.dml'})

# Nodes from those modules that belong to the allowed DECLARE and SET statements.
_ALLOWED_STATEMENT_MODULE_NODES: tuple[type[Expression], ...] = (
    exp.Declare,
    exp.DeclareItem,
    exp.Set,
    exp.SetItem,
)

# Nodes outside those modules that write, change permissions, or are statements that may only
# appear where `_statement_violation` expects a statement.
_DENIED_NODE_TYPES: tuple[type[Expression], ...] = (
    exp.Into,  # SELECT ... INTO creates a table
    exp.Grant,
    exp.Revoke,
    exp.Analyze,
    exp.Lock,
    exp.StoredProcedure,
    exp.Block,
    exp.IfBlock,
    exp.WhileBlock,
)

# Rowset functions that reach external data sources or linked servers.
_READONLY_DENIED_FUNCTIONS = frozenset({'OPENROWSET', 'OPENDATASOURCE', 'OPENQUERY', 'OPENXML'})

# T-SQL reserved keywords (learn.microsoft.com/sql/t-sql/language-elements/reserved-keywords-transact-sql),
# minus niladic functions that are legitimately used unquoted (CURRENT_USER, USER, ...).
# SQL Server never accepts these as bare identifiers, so an unquoted identifier with one of
# these names means sqlglot read the batch differently from SQL Server: for example
# `SELECT 1\nDELETE FROM t\nCOMMIT` parses as `SELECT 1 AS DELETE FROM t AS COMMIT`.
_TSQL_RESERVED_KEYWORDS = frozenset(
    """
    ADD ALL ALTER AND ANY AS ASC AUTHORIZATION BACKUP BEGIN BETWEEN BREAK BROWSE BULK BY
    CASCADE CASE CHECK CHECKPOINT CLOSE CLUSTERED COLLATE COLUMN COMMIT COMPUTE CONSTRAINT
    CONTAINS CONTAINSTABLE CONTINUE CREATE CROSS CURRENT CURSOR DATABASE DBCC DEALLOCATE
    DECLARE DEFAULT DELETE DENY DESC DISK DISTINCT DISTRIBUTED DOUBLE DROP DUMP ELSE END
    ERRLVL ESCAPE EXCEPT EXEC EXECUTE EXISTS EXIT EXTERNAL FETCH FILE FILLFACTOR FOR FOREIGN
    FREETEXT FREETEXTTABLE FROM FULL FUNCTION GOTO GRANT GROUP HAVING HOLDLOCK IDENTITY
    IDENTITY_INSERT IDENTITYCOL IF IN INDEX INNER INSERT INTERSECT INTO IS JOIN KEY KILL LEFT
    LIKE LINENO LOAD MERGE NATIONAL NOCHECK NONCLUSTERED NOT NULL OF OFF OFFSETS ON OPEN
    OPENDATASOURCE OPENQUERY OPENROWSET OPENXML OPTION OR ORDER OUTER OVER PERCENT PIVOT PLAN
    PRECISION PRIMARY PRINT PROC PROCEDURE PUBLIC RAISERROR READ READTEXT RECONFIGURE
    REFERENCES REPLICATION RESTORE RESTRICT RETURN REVERT REVOKE RIGHT ROLLBACK ROWCOUNT
    ROWGUIDCOL RULE SAVE SCHEMA SECURITYAUDIT SELECT SEMANTICKEYPHRASETABLE
    SEMANTICSIMILARITYDETAILSTABLE SEMANTICSIMILARITYTABLE SET SETUSER SHUTDOWN SOME
    STATISTICS TABLE TABLESAMPLE TEXTSIZE THEN TO TOP TRAN TRANSACTION TRIGGER TRUNCATE
    TSEQUAL UNION UNIQUE UNPIVOT UPDATE UPDATETEXT USE VALUES VARYING VIEW WAITFOR WHEN WHERE
    WHILE WITH WITHIN WRITETEXT
    """.split()
)

# pymssql positional placeholders (`%s`, `%d`; run_query binds parameters positionally) are not
# T-SQL. They are replaced with a T-SQL variable in the copy that gets parsed; the SQL that runs
# is never modified. The replacement removes no tokens, so it cannot hide anything from the check.
_PYMSSQL_PLACEHOLDER_RE = re.compile(r'%[sd]')


def _expression_violation(expression: Expression) -> str | None:
    """Return why an expression tree is not read-only, or None if it is."""
    for node in expression.walk():
        name = type(node).__name__
        if type(node).__module__ in _STATEMENT_MODULES and not isinstance(
            node, _ALLOWED_STATEMENT_MODULE_NODES
        ):
            return f'{name} is not allowed'
        if isinstance(node, _DENIED_NODE_TYPES):
            return f'{name} is not allowed here'
        if isinstance(node, exp.Anonymous) and node.name.upper() in _READONLY_DENIED_FUNCTIONS:
            return f'{node.name.upper()} is not allowed'
        if (
            isinstance(node, exp.Identifier)
            and not node.quoted
            and node.name.upper() in _TSQL_RESERVED_KEYWORDS
        ):
            return f'unquoted reserved keyword {node.name.upper()} used as an identifier'
    return None


def _parse_print_argument(command: exp.Command) -> Expression | None:
    """Parse a PRINT statement's argument, or return None if it is not a single expression.

    sqlglot does not model PRINT and keeps its argument as raw text. The argument is parsed as
    `SELECT <argument>`, which must be a bare single-expression SELECT with no FROM, WHERE or
    any other clause.
    """
    argument = command.expression
    text = argument.this if isinstance(argument, exp.Literal) else ''
    if not text or not text.strip():
        return None
    try:
        parsed = sqlglot.parse(f'SELECT {text}', read='tsql')
    except Exception:
        return None
    if len(parsed) != 1 or not isinstance(parsed[0], exp.Select):
        return None
    select = parsed[0]
    clauses = {key for key, value in select.args.items() if value}
    if clauses != {'expressions'} or len(select.expressions) != 1:
        return None
    return select


def _is_print(statement: object) -> bool:
    return isinstance(statement, exp.Command) and str(statement.this).upper() == 'PRINT'


def _print_violation(command: exp.Command) -> str | None:
    """Return why a PRINT statement is not read-only, or None if it is.

    PRINT only outputs a message, so it is read-only when its argument is: the argument gets
    the same expression checks as any other query.
    """
    select = _parse_print_argument(command)
    if select is None:
        return 'PRINT argument must be a single expression'
    return _expression_violation(select)


def _statement_violation(statement: object) -> str | None:
    """Return why a parsed statement is not read-only, or None if it is.

    Recurses into control-flow blocks, checking each branch's statements as statements and
    every condition as an expression. A missing branch is stored as None or False.
    """
    if not isinstance(statement, Expression):
        return None
    if isinstance(statement, exp.Block):
        for child in statement.expressions:
            violation = _statement_violation(child)
            if violation:
                return violation
        return None
    if isinstance(statement, exp.IfBlock):
        return (
            _expression_violation(statement.this)
            or _statement_violation(statement.args.get('true'))
            or _statement_violation(statement.args.get('false'))
        )
    if isinstance(statement, exp.WhileBlock):
        return _expression_violation(statement.this) or _statement_violation(
            statement.args.get('body')
        )
    if _is_print(statement):
        assert isinstance(statement, exp.Command)
        return _print_violation(statement)
    if not isinstance(statement, _READONLY_STATEMENT_TYPES):
        return f'statement type {type(statement).__name__} is not allowed'
    return _expression_violation(statement)


# Keywords that can begin a T-SQL statement. T-SQL does not require a separator between
# statements, so any of these outside parentheses and CASE...END may start a new one. Write
# keywords are included so that a write starts its own statement and is rejected.
_STATEMENT_START_KEYWORDS = frozenset(
    """
    ALTER BACKUP BEGIN BREAK BULK CHECKPOINT CLOSE COMMIT CONTINUE CREATE DBCC DEALLOCATE
    DECLARE DELETE DENY DISABLE DROP ENABLE END EXEC EXECUTE FETCH GOTO GRANT IF INSERT KILL
    MERGE OPEN PRINT RAISERROR RECONFIGURE RESTORE RETURN REVERT REVOKE ROLLBACK SAVE SELECT
    SET SHUTDOWN THROW TRUNCATE UPDATE UPDATETEXT USE WAITFOR WHILE WITH WRITETEXT
    """.split()
)

# Splitting reparses growing prefixes of the batch, so the number of possible statement
# boundaries is capped to bound the work. Batches beyond the cap are rejected.
_MAX_STATEMENT_BOUNDARIES = 50


def _parse_cleanly(sql: str) -> list[Expr] | None:
    """Parse SQL into statements, or return None unless sqlglot fully understood it.

    sqlglot falls back to an opaque `Command` for syntax it does not model. A parse containing
    one is not clean, except a top-level PRINT whose argument is a single expression.
    """
    try:
        statements = [s for s in sqlglot.parse(sql, read='tsql') if s is not None]
    except Exception:
        return None
    if not statements:
        return None
    for statement in statements:
        if _is_print(statement):
            assert isinstance(statement, exp.Command)
            if _parse_print_argument(statement) is None:
                return None
        elif any(isinstance(node, exp.Command) for node in statement.walk()):
            return None
    return statements


def _statement_boundaries(sql: str) -> list[int] | None:
    """Return source offsets where a new statement may begin, or None if there are too many.

    Uses sqlglot's tokenizer, so keywords inside string literals, delimited identifiers and
    comments are never boundaries. A token is a keyword only if its source text is exactly the
    keyword, which excludes quoted forms such as `[select]` and `'select'`.
    """
    tokens = sqlglot.tokenize(sql, read='tsql')
    boundaries = []
    paren_depth = 0
    case_depth = 0
    for index, token in enumerate(tokens):
        if token.token_type == TokenType.L_PAREN:
            paren_depth += 1
            continue
        if token.token_type == TokenType.R_PAREN:
            paren_depth -= 1
            continue
        word = sql[token.start : token.end + 1].upper()
        if word == 'CASE':
            case_depth += 1
        elif word == 'END' and case_depth:
            case_depth -= 1
        elif (
            index > 0
            and paren_depth == 0
            and case_depth == 0
            and word in _STATEMENT_START_KEYWORDS
        ):
            boundaries.append(token.start)
    if len(boundaries) > _MAX_STATEMENT_BOUNDARIES:
        return None
    return boundaries


def _parse_batch(sql: str) -> list[Expr] | None:
    """Parse a T-SQL batch into statements, or return None if it cannot be parsed cleanly.

    sqlglot only separates statements at semicolons, but T-SQL does not require them. When
    the batch does not parse as a whole, it is split the way SQL Server reads it: each
    statement extends as far as it can, so from each statement's start the longest run up to a
    possible boundary that parses cleanly is taken. Every token lands in exactly one
    statement, and every statement is then checked on its own.
    """
    whole = _parse_cleanly(sql)
    if whole is not None:
        return whole

    boundaries = _statement_boundaries(sql)
    if not boundaries:
        return None

    ends = boundaries + [len(sql)]
    statements: list[Expr] = []
    start = 0
    while start < len(sql):
        for end in reversed([e for e in ends if e > start]):
            parsed = _parse_cleanly(sql[start:end])
            if parsed is not None:
                statements.extend(parsed)
                start = end
                break
        else:
            return None
    return statements


class SqlglotSqlProtector(SqlProtector):
    """Parses the query as T-SQL and walks the AST to confirm it is read-only.

    Fails closed: a query that does not parse, or contains anything not recognized as a read,
    is rejected. The SQL is returned unchanged rather than regenerated from the AST, so what
    runs is exactly what was checked. Does nothing in write mode.
    """

    def protect(self, sql: str, *, readonly: bool) -> str:
        """Reject any query that cannot be shown to be read-only in read-only mode."""
        if not readonly:
            return sql

        try:
            statements = _parse_batch(_PYMSSQL_PLACEHOLDER_RE.sub('@p', sql))
        except Exception as e:
            logger.info(f'query rejected: readonly mode, unparseable as T-SQL: {e}')
            raise SqlProtectionError(query_not_verifiable_key, str(e)) from e

        if not statements:
            logger.info('query rejected: readonly mode, not parseable as T-SQL statements')
            raise SqlProtectionError(query_not_verifiable_key, 'no statements parsed')

        for statement in statements:
            violation = _statement_violation(statement)
            if violation:
                logger.info(f'query rejected: readonly mode, {violation}')
                raise SqlProtectionError(write_query_prohibited_key, violation)

        return sql


def default_sql_protector() -> SqlProtector:
    """Build the protector chain the server applies to every query."""
    return SqlProtectorChain([RegexSqlProtector(), SqlglotSqlProtector()])
