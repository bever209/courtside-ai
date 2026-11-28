"""Ask Gemini to explain failing rules in plain English (optional)."""

from __future__ import annotations

import json

from courtside import llm
from courtside.statguard.runner import RunReport

PROMPT = """You are a sports data engineer. A validation rule failed on NBA box-score data.
Explain in 2-3 sentences what most likely caused it (for example a stat correction,
an overtime game, a traded player, an ingestion bug) and what to check next.

Rule: {name} ({severity}) - {description}
SQL: {sql}
Failing rows: {count}
Examples: {examples}
"""


def explain(report: RunReport, max_rules: int = 5) -> dict[str, str]:
    out: dict[str, str] = {}
    failing = [r for r in report.results if not r.passed][:max_rules]
    for r in failing:
        prompt = PROMPT.format(
            name=r.rule.name, severity=r.rule.severity, description=r.rule.description,
            sql=r.rule.sql, count=len(r.failures),
            examples=json.dumps(r.failures.head(5).astype(str).to_dict(orient="records")),
        )
        out[r.rule.name] = llm.generate(prompt) or "(Gemini not configured: set GOOGLE_API_KEY)"
    return out
