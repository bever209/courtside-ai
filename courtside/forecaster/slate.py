"""Predictions for a day's real NBA schedule (ScoreboardV3)."""

from __future__ import annotations

import datetime as dt

import duckdb

from courtside.forecaster import model


def fetch_games(date: dt.date) -> list[dict]:
    from nba_api.stats.endpoints import scoreboardv3

    data = scoreboardv3.ScoreboardV3(game_date=date.isoformat(), timeout=60).get_dict()
    out = []
    for g in data["scoreboard"]["games"]:
        out.append({"game_id": g["gameId"], "status": g["gameStatusText"].strip(),
                    "home": g["homeTeam"]["teamTricode"], "away": g["awayTeam"]["teamTricode"],
                    "home_score": g["homeTeam"]["score"], "away_score": g["awayTeam"]["score"],
                    "state": g["gameStatus"]})  # 1 scheduled, 2 live, 3 final
    return out


def predict(con: duckdb.DuckDBPyConnection, date: dt.date | None = None, games: list[dict] | None = None) -> list[dict]:
    date = date or dt.date.today()
    games = fetch_games(date) if games is None else games
    fc = model.get_forecaster(con)
    rows = []
    for g in games:
        try:
            p = fc.predict(g["home"], g["away"], game_date=date)
        except ValueError as e:
            rows.append({**g, "error": str(e)})
            continue
        fav = g["home"] if p["p_home_win"] >= 0.5 else g["away"]
        rows.append({**g, "favorite": fav, "p_home_win": p["p_home_win"],
                     "projected_margin": p["projected_margin"],
                     "home_rest_days": p["home_rest_days"], "away_rest_days": p["away_rest_days"]})
    return rows


def save_picks(con: duckdb.DuckDBPyConnection, date: dt.date, rows: list[dict]) -> int:
    """Store pre-game picks (games not yet started) so they can be graded after the results come in."""
    picks = [r for r in rows if "error" not in r and r.get("state") == 1]
    for r in picks:
        con.execute("DELETE FROM ops.live_picks WHERE game_id = ?", [r["game_id"]])
        con.execute("INSERT INTO ops.live_picks VALUES (?, ?, ?, ?, ?, ?, now())",
                    [date, r["game_id"], r["home"], r["away"], r["p_home_win"], r["projected_margin"]])
    return len(picks)


GRADE_SQL = """
SELECT p.game_date, p.away_team || ' @ ' || p.home_team AS matchup, p.p_home_win,
       g.home_pts, g.away_pts, (p.p_home_win > 0.5) = g.home_won AS correct
FROM ops.live_picks p JOIN core.games g USING (game_id)
ORDER BY p.game_date DESC
"""


def grade(con: duckdb.DuckDBPyConnection):
    return con.execute(GRADE_SQL).df()
