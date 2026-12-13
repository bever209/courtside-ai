"""Python tools the Scout agents can call. Each returns JSON-friendly dicts.

ADK reads each function's signature and docstring to build the tool schema,
so the docstrings below are written for the model.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from typing import Any

import duckdb
from rapidfuzz import fuzz, process, utils

from courtside import db, transform
from courtside.scout import sql_guard

TABLE_DOCS = {
    "core.games": "One row per game: home/away teams and points, home_won, overtimes.",
    "core.team_games": "One row per team per game with opponent, won, margin, box totals, possessions (poss).",
    "core.player_games": "Validated box score: one row per player per game, incl. opp_abbr, is_home and fantasy_pts.",
    "core.players": "One row per player: player_id, player_name, current_team, last_game.",
    "core.teams": "team_id, team_abbr (e.g. BOS), team_name.",
    "mart.player_season": "Season averages per player (games, min, pts, reb, ast, stl, blk, tov, shooting %, fantasy_pts).",
    "mart.player_form": "Per player-game rolling form: pts_l5, pts_l10, reb_l10, ast_l10, fantasy_l10, pts_per36_l10, ts_pct_l10.",
    "mart.team_form": ("Per team-game form BEFORE the game: off/def/net rating and pace over the prior "
                       f"{transform.FORM_WINDOW} games (columns keep the _l10 suffix), rest_days, win_pct_before."),
    "mart.defense_allowed": "Per game, what each defense allowed: fantasy_allowed, pts_allowed, threes_allowed, rolling l10.",
    "mart.defense_rankings": "Season view: fantasy points allowed per game by defense; softest_rank 1 = easiest matchup.",
    "mart.standings": "Season standings: games, wins, losses, win_pct, avg_margin.",
    "mart.elo": "Elo rating before and after every game (game_id, team_id, elo_pre, elo_post).",
    "mart.elo_latest": "Current Elo rating per team.",
}

# Log of SQL the agent ran (used by the evaluation harness).
SQL_LOG: list[dict[str, Any]] = []


def _clean(v: Any) -> Any:
    if isinstance(v, float):
        return None if math.isnan(v) else round(v, 3)
    if isinstance(v, (dt.date, dt.datetime)):
        return v.isoformat()[:10]
    return v


def _con() -> duckdb.DuckDBPyConnection:
    return db.connect_agent()


def _query(sql: str, params: list | None = None) -> list[dict]:
    con = _con()
    try:
        cur = con.execute(sql, params or [])
        cols = [d[0] for d in cur.description]
        return [{c: _clean(v) for c, v in zip(cols, row)} for row in cur.fetchall()]
    finally:
        con.close()


def describe_schema() -> dict:
    """List every table the agent may query, with a description and its columns.

    Call this before writing SQL if you are unsure of a table or column name.
    """
    con = _con()
    try:
        rows = con.execute(
            "SELECT table_schema || '.' || table_name AS t, column_name, data_type "
            "FROM information_schema.columns WHERE table_schema IN ('core', 'mart') "
            "ORDER BY t, ordinal_position"
        ).fetchall()
        seasons = [r[0] for r in con.execute("SELECT DISTINCT season FROM core.games ORDER BY 1").fetchall()]
    finally:
        con.close()
    tables: dict[str, dict] = {}
    for t, col, typ in rows:
        tables.setdefault(t, {"description": TABLE_DOCS.get(t, ""), "columns": []})["columns"].append(f"{col} {typ}")
    return {"dialect": "DuckDB", "seasons": seasons, "tables": tables}


def compact_schema() -> str:
    """One line per table ("table(col, col, ...): description") to embed in the agent's instructions.

    Giving the model the schema up front saves a describe_schema round trip on most questions.
    """
    try:
        s = describe_schema()
    except Exception:  # warehouse not built yet
        return "(schema unavailable: call describe_schema)"
    lines = [f"Seasons: {', '.join(s['seasons'])}"]
    for t, info in s["tables"].items():
        cols = ", ".join(c.split()[0] for c in info["columns"])
        lines.append(f"- {t}({cols}): {info['description']}")
    return "\n".join(lines)


def run_sql(query: str) -> dict:
    """Run ONE read-only DuckDB SELECT query against the NBA warehouse (core.* and mart.* tables).

    Args:
        query: A single SELECT (CTEs allowed). Seasons look like '2024-25'.

    Returns:
        ok, columns, rows (at most 200), row_count, truncated, and an error message if rejected.
    """
    guard = sql_guard.check(query)
    entry = {"query": query, "ok": guard.ok}
    SQL_LOG.append(entry)
    if not guard.ok:
        return {"ok": False, "error": guard.reason}
    con = _con()
    try:
        cur = con.execute(guard.sql)
        cols = [d[0] for d in cur.description]
        data = cur.fetchmany(sql_guard.MAX_ROWS + 1)
    except duckdb.Error as e:
        entry["ok"] = False
        return {"ok": False, "error": str(e).splitlines()[0]}
    finally:
        con.close()
    truncated = len(data) > sql_guard.MAX_ROWS
    rows = [[_clean(v) for v in r] for r in data[: sql_guard.MAX_ROWS]]
    return {"ok": True, "columns": cols, "rows": rows, "row_count": len(rows), "truncated": truncated}


# Nicknames the letters can't match (e.g. "SGA"), or where a common first name ties several players.
# Keys are lowercase; a nickname only applies if its player is in the loaded data.
NICKNAMES = {
    "steph": "Stephen Curry", "chef curry": "Stephen Curry",
    "sga": "Shai Gilgeous-Alexander", "shai": "Shai Gilgeous-Alexander",
    "kat": "Karl-Anthony Towns", "greek freak": "Giannis Antetokounmpo",
    "joker": "Nikola Jokić", "luka": "Luka Dončić", "king james": "LeBron James",
    "kd": "Kevin Durant", "ad": "Anthony Davis", "ant": "Anthony Edwards", "ant man": "Anthony Edwards",
    "wemby": "Victor Wembanyama", "jjj": "Jaren Jackson Jr.", "cp3": "Chris Paul",
    "dame": "Damian Lillard", "pg13": "Paul George", "the beard": "James Harden",
    "russ": "Russell Westbrook", "jimmy buckets": "Jimmy Butler III", "unicorn": "Kristaps Porziņģis",
    "book": "Devin Booker", "spida": "Donovan Mitchell", "zo": "Zion Williamson",
}
TIE_GAP = 5        # fuzzy scores within this many points count as a tie
CLEAR_LEADER = 2.0  # ...unless the leader has played at least this many times the runner-up's minutes

_PLAYERS_SQL = """
SELECT p.player_id, p.player_name, p.current_team, p.last_game, coalesce(sum(g.min), 0) AS minutes
FROM core.players p LEFT JOIN core.player_games g USING (player_id)
GROUP BY ALL
"""


def rank_candidates(candidates: list[dict], nickname: str | None = None) -> tuple[list[dict], bool]:
    """Order fuzzy matches and decide whether the name is ambiguous.

    candidates: dicts with player_name, score (0-100) and minutes (total minutes in the data).
    Order: nickname match first, then fuzzy score, then minutes played (more established player first).
    Ambiguous: no nickname, no exact match, and the top two are tied on score without a clear leader in minutes.
    """
    ranked = sorted(candidates, key=lambda c: (c["player_name"] != nickname, -c["score"], -c["minutes"]))
    if not ranked or (nickname and ranked[0]["player_name"] == nickname) or ranked[0]["score"] >= 100:
        return ranked, False
    if len(ranked) < 2 or ranked[0]["score"] - ranked[1]["score"] > TIE_GAP:
        return ranked, False
    return ranked, ranked[0]["minutes"] < CLEAR_LEADER * ranked[1]["minutes"]


def find_player(name: str) -> dict:
    """Match a player name or nickname to player records (e.g. 'Steph' -> Stephen Curry, 'SGA').

    Args:
        name: Full or partial player name, or a common nickname.

    Returns:
        Up to 5 candidates (player_id, player_name, current_team, last_game, minutes, score), best first,
        and `ambiguous`: true when several players fit equally well. If ambiguous, pick using context
        (team, the question) or ask the user which player they mean.
    """
    players = _query(_PLAYERS_SQL)
    names = [p["player_name"] for p in players]
    matches = process.extract(name, names, scorer=fuzz.WRatio, processor=utils.default_process, limit=25)
    cands = {players[i]["player_name"]: {**players[i], "score": round(s)} for _, s, i in matches}
    nick = NICKNAMES.get(utils.default_process(name))
    if nick and nick in names:
        cands[nick] = {**players[names.index(nick)], "score": 100}
    else:
        nick = None
    ranked, ambiguous = rank_candidates(list(cands.values()), nick)
    return {"query": name, "candidates": ranked[:5], "ambiguous": ambiguous, "nickname": nick}


def _resolve(name: str) -> tuple[dict | None, dict | None]:
    """(player, None) for a confident match, else (None, error dict the agent can act on)."""
    r = find_player(name)
    c = r["candidates"]
    if not c or c[0]["score"] < 70:
        return None, {"error": f"no player found matching '{name}'"}
    if r["ambiguous"]:
        return None, {"error": f"'{name}' matches several players equally well; call again with the full name "
                               "or ask the user which one they mean", "candidates": c}
    return c[0], None


def player_recent_form(player_name: str, last_n: int = 10) -> dict:
    """Recent form for one player: latest-season averages plus their last N games.

    Args:
        player_name: Player name (fuzzy matched).
        last_n: Number of recent games to return (default 10).
    """
    p, err = _resolve(player_name)
    if err:
        return err
    season = _query("SELECT * FROM mart.player_season WHERE player_id = ? ORDER BY season DESC LIMIT 1", [p["player_id"]])
    games = _query(
        "SELECT game_date, opp_abbr, is_home, won, min, pts, reb, ast, stl, blk, tov, fg3m, fantasy_pts "
        "FROM core.player_games WHERE player_id = ? ORDER BY game_date DESC LIMIT ?",
        [p["player_id"], int(last_n)],
    )
    recent = [g["fantasy_pts"] for g in games]
    avg_recent = sum(recent) / len(recent) if recent else None
    season_fp = season[0]["fantasy_pts"] if season else None
    trend = None
    if avg_recent is not None and season_fp:
        trend = "hot" if avg_recent > 1.1 * season_fp else "cold" if avg_recent < 0.9 * season_fp else "steady"
    return {"player": p, "season_averages": season[0] if season else None,
            f"last_{last_n}_fantasy_avg": round(avg_recent, 1) if avg_recent else None,
            "trend_vs_season": trend, "games": games}


def matchup_report(player_name: str, opponent: str) -> dict:
    """How favorable a matchup is: the player's form vs how much that defense allows.

    Args:
        player_name: Player name (fuzzy matched).
        opponent: Opponent team abbreviation, e.g. 'BOS'.
    """
    p, err = _resolve(player_name)
    if err:
        return err
    opp = opponent.upper()
    season = _query("SELECT max(season) AS s FROM core.games")[0]["s"]
    defense = _query("SELECT * FROM mart.defense_rankings WHERE season = ? AND defense = ?", [season, opp])
    league = _query("SELECT round(avg(fantasy_allowed_pg), 1) AS avg FROM mart.defense_rankings WHERE season = ?", [season])
    vs = _query(
        "SELECT game_date, min, pts, reb, ast, fantasy_pts FROM core.player_games "
        "WHERE player_id = ? AND opp_abbr = ? ORDER BY game_date DESC LIMIT 5", [p["player_id"], opp])
    form = player_recent_form(p["player_name"], 10)
    if not defense:
        return {"error": f"no defensive data for '{opp}' in {season}"}
    d = defense[0]
    n_teams = _query("SELECT count(*) AS n FROM mart.defense_rankings WHERE season = ?", [season])[0]["n"]
    rating = "favorable" if d["softest_rank"] <= n_teams / 3 else "tough" if d["softest_rank"] > 2 * n_teams / 3 else "neutral"
    return {"player": p, "season": season, "opponent_defense": d,
            "league_avg_fantasy_allowed": league[0]["avg"], "matchup_rating": rating,
            "player_last_10_fantasy_avg": form.get("last_10_fantasy_avg"),
            "trend": form.get("trend_vs_season"), "recent_games_vs_opponent": vs}


def predict_game(home_team: str, away_team: str) -> dict:
    """Win probability for a game between two teams using the Game Forecaster model (Elo + recent form).

    Args:
        home_team: Home team abbreviation, e.g. 'LAL'.
        away_team: Away team abbreviation, e.g. 'BOS'.
    """
    from courtside.forecaster import model

    con = _con()
    try:
        return model.predict_matchup(con, home_team, away_team)
    except ValueError as e:
        return {"error": str(e)}
    finally:
        con.close()


def todays_games(date: str = "") -> dict:
    """Model predictions for every game on a date's real NBA schedule (default: today).

    Args:
        date: Optional date as YYYY-MM-DD.
    """
    import datetime as _dt

    from courtside.forecaster import slate

    day = _dt.date.fromisoformat(date) if date else _dt.date.today()
    con = _con()
    try:
        return {"date": day.isoformat(), "games": slate.predict(con, day)}
    except Exception as e:
        return {"error": f"could not load the schedule: {e}"}
    finally:
        con.close()


def data_quality_summary() -> dict:
    """Latest StatGuard validation run: rules checked, failures, and quarantined games.

    Use this when asked whether the data can be trusted or what problems were found.
    """
    con = _con()
    try:
        run = con.execute("SELECT * FROM ops.validation_runs ORDER BY run_at DESC LIMIT 1").df()
        if run.empty:
            return {"error": "no validation runs yet"}
        rid = run.iloc[0]["run_id"]
        fails = con.execute(
            "SELECT rule, severity, failing_rows, description FROM ops.validation_results "
            "WHERE run_id = ? AND NOT passed ORDER BY severity, failing_rows DESC", [rid]).df()
        q = con.execute("SELECT count(*) FROM ops.quarantine").fetchone()[0]
    finally:
        con.close()
    r = run.iloc[0]
    return {"run_at": str(r["run_at"]), "rules_total": int(r["rules_total"]), "rules_failed": int(r["rules_failed"]),
            "rows_checked": int(r["rows_checked"]), "quarantined_games": int(q),
            "failures": json.loads(fails.to_json(orient="records"))}
