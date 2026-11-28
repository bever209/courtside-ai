"""Run every rule in rules.yaml against the raw layer and record the results."""

from __future__ import annotations

import datetime as dt
import json
import uuid
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import duckdb
import pandas as pd
import yaml

SAMPLE_ROWS = 20


@dataclass
class Rule:
    name: str
    category: str
    severity: str
    description: str
    sql: str


@dataclass
class RuleResult:
    rule: Rule
    failures: pd.DataFrame
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and self.failures.empty

    @property
    def failing_game_ids(self) -> set[str]:
        if "game_id" not in self.failures.columns:
            return set()
        return set(self.failures["game_id"].dropna().astype(str))


@dataclass
class RunReport:
    run_id: str
    run_at: dt.datetime
    results: list[RuleResult] = field(default_factory=list)
    rows_checked: int = 0

    @property
    def errors(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed and r.rule.severity == "error"]

    @property
    def warnings(self) -> list[RuleResult]:
        return [r for r in self.results if not r.passed and r.rule.severity == "warn"]

    def quarantined_games(self) -> dict[str, list[str]]:
        """game_id -> rules (error severity only) that flagged it."""
        out: dict[str, list[str]] = {}
        for r in self.errors:
            for g in r.failing_game_ids:
                out.setdefault(g, []).append(r.rule.name)
        return out

    def flagged_games(self) -> set[str]:
        """Every game flagged by any failing rule, errors and warnings."""
        return set().union(*(r.failing_game_ids for r in self.results)) if self.results else set()

    def summary_frame(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"rule": r.rule.name, "category": r.rule.category, "severity": r.rule.severity,
             "failing_rows": len(r.failures), "passed": r.passed, "description": r.rule.description,
             "error": r.error}
            for r in self.results
        ])


def load_rules(path: Path | str | None = None) -> list[Rule]:
    if path is None:
        text = resources.files("courtside.statguard").joinpath("rules.yaml").read_text()
    else:
        text = Path(path).read_text()
    data = yaml.safe_load(text)
    rules = [Rule(**r) for r in data["rules"]]
    names = [r.name for r in rules]
    if len(names) != len(set(names)):
        raise ValueError("duplicate rule names in rules.yaml")
    for r in rules:
        if r.severity not in {"error", "warn"}:
            raise ValueError(f"{r.name}: severity must be 'error' or 'warn'")
    return rules


def run(con: duckdb.DuckDBPyConnection, rules: list[Rule] | None = None, persist: bool = True) -> RunReport:
    rules = rules or load_rules()
    report = RunReport(run_id=uuid.uuid4().hex[:12], run_at=dt.datetime.now().replace(microsecond=0))
    report.rows_checked = (con.execute("SELECT count(*) FROM raw.player_box").fetchone()[0]
                           + con.execute("SELECT count(*) FROM raw.team_games").fetchone()[0])
    for rule in rules:
        try:
            df = con.execute(rule.sql).df()
            report.results.append(RuleResult(rule, df))
        except duckdb.Error as e:
            report.results.append(RuleResult(rule, pd.DataFrame(), error=str(e)))
    if persist:
        _persist(con, report)
    return report


def _persist(con: duckdb.DuckDBPyConnection, report: RunReport) -> None:
    rows = []
    for r in report.results:
        sample = r.failures.head(SAMPLE_ROWS).astype(str).to_dict(orient="records") if not r.failures.empty else []
        rows.append((report.run_id, report.run_at, r.rule.name, r.rule.category, r.rule.severity,
                     r.rule.description, len(r.failures), r.passed,
                     json.dumps({"error": r.error} if r.error else sample)))
    con.executemany("INSERT INTO ops.validation_results VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(
        "INSERT INTO ops.validation_runs VALUES (?, ?, ?, ?, ?, ?, ?)",
        [report.run_id, report.run_at, len(report.results),
         sum(not r.passed for r in report.results), len(report.errors), len(report.warnings),
         report.rows_checked],
    )
    con.execute("DELETE FROM ops.quarantine")
    q = [(report.run_id, g, ",".join(rs)) for g, rs in report.quarantined_games().items()]
    if q:
        con.executemany("INSERT INTO ops.quarantine VALUES (?, ?, ?)", q)
