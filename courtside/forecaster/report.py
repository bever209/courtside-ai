"""Weekly recap of model predictions: SQL for the facts, Gemini for the write-up."""

from __future__ import annotations

import datetime as dt

import duckdb
import pandas as pd

from courtside import llm

WEEK_SQL = """
SELECT game_date, home_team, away_team, p_home_win, home_won,
       (p_home_win > 0.5) = home_won AS correct,
       abs(p_home_win - CASE WHEN home_won THEN 1 ELSE 0 END) AS miss_size
FROM ops.predictions
WHERE model = 'margin_v2' AND game_date > ?::DATE - INTERVAL 7 DAY AND game_date <= ?::DATE
ORDER BY game_date
"""

PROMPT = """Write a short, punchy weekly NBA model recap in Markdown (under 250 words) for a
sports analytics blog. Use only these facts. Include: overall record, the most confident
correct pick, the biggest upsets the model missed, and one takeaway. Frame it as
forecasting, not betting.

Week ending {end}
Record: {correct}/{games} ({acc:.0%})
Most confident correct picks:
{best}
Biggest misses:
{misses}
"""


def _fmt(df: pd.DataFrame) -> str:
    return "\n".join(
        f"- {r.away_team} @ {r.home_team} ({str(r.game_date)[:10]}): model gave home {r.p_home_win:.0%}, "
        f"home {'won' if r.home_won else 'lost'}" for r in df.itertuples()
    ) or "- none"


def weekly(con: duckdb.DuckDBPyConnection, end: dt.date | None = None) -> str:
    if end is None:
        end = con.execute("SELECT max(game_date) FROM ops.predictions").fetchone()[0]
        if end is None:
            raise ValueError("no predictions yet: run `courtside backtest` first")
    df = con.execute(WEEK_SQL, [end, end]).df()
    if df.empty:
        return f"No predictions in the week ending {end}."
    correct = df[df["correct"]]
    best = correct.assign(conf=(correct["p_home_win"] - 0.5).abs()).nlargest(3, "conf")
    misses = df[~df["correct"]].nlargest(3, "miss_size")
    facts = dict(end=end, correct=int(df["correct"].sum()), games=len(df), acc=df["correct"].mean(),
                 best=_fmt(best), misses=_fmt(misses))
    text = llm.generate(PROMPT.format(**facts))
    if text:
        return text
    # Template fallback when Gemini isn't configured.
    return (f"## Courtside Forecaster: week ending {end}\n\n"
            f"**Record:** {facts['correct']}/{facts['games']} ({facts['acc']:.0%})\n\n"
            f"**Most confident correct picks**\n{facts['best']}\n\n"
            f"**Biggest misses**\n{facts['misses']}\n\n"
            "_Set GOOGLE_API_KEY to have Gemini write this recap._")
