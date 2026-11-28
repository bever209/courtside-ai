"""Execution-accuracy evaluation for the stats analyst (text-to-SQL)."""

from __future__ import annotations

from collections import Counter
from importlib import resources

import pandas as pd
import yaml

from courtside import db
from courtside.scout import agent as scout_agent
from courtside.scout import chat, sql_guard, tools


def load_questions() -> list[dict]:
    text = resources.files("courtside.scout").joinpath("eval_questions.yaml").read_text()
    return yaml.safe_load(text)["questions"]


def _norm(v):
    if isinstance(v, float):
        return round(v, 1)
    if hasattr(v, "isoformat"):
        return v.isoformat()[:10]
    return str(v).strip().lower() if isinstance(v, str) else v


def _columns(rows: list[tuple]) -> list[Counter]:
    if not rows:
        return []
    return [Counter(_norm(r[i]) for r in rows) for i in range(len(rows[0]))]


def results_match(gold_rows: list[tuple], pred_rows: list[tuple]) -> bool:
    """True if every gold column appears (same multiset of values) in the predicted result."""
    if len(gold_rows) != len(pred_rows):
        return False
    pred_cols = _columns(pred_rows)
    return all(any(g == p for p in pred_cols) for g in _columns(gold_rows))


def _execute(sql: str) -> list[tuple]:
    con = db.connect_agent()
    try:
        return con.execute(sql).fetchmany(sql_guard.MAX_ROWS)
    finally:
        con.close()


def run(limit: int | None = None) -> pd.DataFrame:
    agent = scout_agent.build_stats_agent()
    rows = []
    for q in load_questions()[:limit]:
        tools.SQL_LOG.clear()
        error = ""
        try:
            chat.ask(agent, q["question"])
        except Exception as e:  # keep evaluating other questions
            error = f"{type(e).__name__}: {e}"
        ok_queries = [e["query"] for e in tools.SQL_LOG if e["ok"]]
        correct = False
        if ok_queries:
            try:
                correct = results_match(_execute(q["gold"]), _execute(sql_guard.check(ok_queries[-1]).sql))
            except Exception as e:
                error = error or f"{type(e).__name__}: {e}"
        rows.append({"id": q["id"], "type": q["type"], "correct": correct, "sql_calls": len(tools.SQL_LOG),
                     "agent_sql": ok_queries[-1] if ok_queries else "", "error": error})
    return pd.DataFrame(rows)
