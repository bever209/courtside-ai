"""Validate LLM-written SQL before it touches the database.

Defense in depth:
  1. This parser check: exactly one read-only SELECT over core.* / mart.* (or CTEs).
  2. The agent connection is read-only with external (file/network) access disabled.
  3. Results are capped at MAX_ROWS.
"""

from __future__ import annotations

from dataclasses import dataclass

import sqlglot
from sqlglot import exp

ALLOWED_SCHEMAS = {"core", "mart"}
MAX_ROWS = 200

_FORBIDDEN_NODES = tuple(
    getattr(exp, n) for n in [
        "Insert", "Update", "Delete", "Create", "Drop", "Alter", "Command", "Copy", "Set", "Pragma",
        "Attach", "Detach", "Use", "Transaction", "Merge", "Install", "LoadData", "Export",
    ] if hasattr(exp, n)
)
_FORBIDDEN_FUNC_PREFIXES = ("read_", "glob", "getenv", "query", "sniff_", "parquet_", "duckdb_",
                            "pragma_", "load", "install", "httpfs", "current_setting", "sql_auto")


@dataclass
class GuardResult:
    ok: bool
    reason: str = ""
    sql: str = ""


def check(query: str) -> GuardResult:
    if not query or not query.strip():
        return GuardResult(False, "empty query")
    try:
        statements = [s for s in sqlglot.parse(query, read="duckdb") if s is not None]
    except sqlglot.errors.ParseError as e:
        return GuardResult(False, f"could not parse SQL: {str(e).splitlines()[0]}")
    if len(statements) != 1:
        return GuardResult(False, "send exactly one SQL statement")
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)):
        return GuardResult(False, f"only SELECT queries are allowed (got {type(tree).__name__})")
    for node in tree.walk():
        if isinstance(node, _FORBIDDEN_NODES):
            return GuardResult(False, f"{type(node).__name__} statements are not allowed")
        if isinstance(node, exp.Func):
            name = (node.name if isinstance(node, exp.Anonymous) else node.sql_name()).lower()
            if name.startswith(_FORBIDDEN_FUNC_PREFIXES) or type(node).__name__.lower().startswith("read"):
                return GuardResult(False, f"function {name} is not allowed")
    cte_names = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        if not isinstance(table.this, exp.Identifier):
            return GuardResult(False, "table functions are not allowed; query core.* or mart.* tables")
        schema, name = table.db.lower(), table.name.lower()
        if not schema and name in cte_names:
            continue
        if schema not in ALLOWED_SCHEMAS:
            return GuardResult(False, f"table '{table.sql()}' is not allowed; use core.* or mart.* (call describe_schema)")
    return GuardResult(True, sql=tree.sql(dialect="duckdb"))
