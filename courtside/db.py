"""DuckDB connection helpers and the raw-layer schema.

Layers:
  raw.*   data exactly as ingested (one table per source endpoint)
  ops.*   pipeline bookkeeping: validation runs/results, quarantine, predictions
  core.*  validated, cleaned tables (built by courtside.transform)
  mart.*  analysis-ready tables: rolling form, Elo, matchup splits
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import duckdb

from courtside import config

STAT_COLS = [
    "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta",
    "oreb", "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts", "plus_minus",
]

RAW_DDL = f"""
CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS ops;
CREATE SCHEMA IF NOT EXISTS core;
CREATE SCHEMA IF NOT EXISTS mart;

CREATE TABLE IF NOT EXISTS raw.player_box (
    season VARCHAR, game_id VARCHAR, game_date DATE,
    player_id BIGINT, player_name VARCHAR,
    team_id BIGINT, team_abbr VARCHAR, matchup VARCHAR, wl VARCHAR,
    {", ".join(f"{c} DOUBLE" for c in STAT_COLS)}
);

CREATE TABLE IF NOT EXISTS raw.team_games (
    season VARCHAR, game_id VARCHAR, game_date DATE,
    team_id BIGINT, team_abbr VARCHAR, team_name VARCHAR, matchup VARCHAR, wl VARCHAR,
    {", ".join(f"{c} DOUBLE" for c in STAT_COLS)}
);

CREATE TABLE IF NOT EXISTS ops.validation_runs (
    run_id VARCHAR, run_at TIMESTAMP, rules_total INTEGER,
    rules_failed INTEGER, errors INTEGER, warnings INTEGER, rows_checked BIGINT
);

CREATE TABLE IF NOT EXISTS ops.validation_results (
    run_id VARCHAR, run_at TIMESTAMP, rule VARCHAR, category VARCHAR,
    severity VARCHAR, description VARCHAR, failing_rows BIGINT,
    passed BOOLEAN, sample_json VARCHAR
);

CREATE TABLE IF NOT EXISTS ops.quarantine (
    run_id VARCHAR, game_id VARCHAR, rule VARCHAR
);

CREATE TABLE IF NOT EXISTS ops.live_picks (
    game_date DATE, game_id VARCHAR, home_team VARCHAR, away_team VARCHAR,
    p_home_win DOUBLE, projected_margin DOUBLE, made_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ops.predictions (
    game_id VARCHAR, game_date DATE, season VARCHAR,
    home_team VARCHAR, away_team VARCHAR, model VARCHAR,
    p_home_win DOUBLE, home_won BOOLEAN
);
"""


def connect(path: Path | str | None = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    path = str(path or config.db_path())
    con = duckdb.connect(path, read_only=read_only)
    if not read_only:
        con.execute(RAW_DDL)
    return con


@contextmanager
def session(path: Path | str | None = None, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
    con = connect(path, read_only=read_only)
    try:
        yield con
    finally:
        con.close()


def connect_agent(path: Path | str | None = None) -> duckdb.DuckDBPyConnection:
    """Read-only connection for LLM-written SQL: no writes, no file or network access."""
    con = duckdb.connect(str(path or config.db_path()), read_only=True)
    con.execute("SET enable_external_access = false")
    con.execute("SET lock_configuration = true")
    return con


def table_exists(con: duckdb.DuckDBPyConnection, schema: str, table: str) -> bool:
    q = "SELECT count(*) FROM information_schema.tables WHERE table_schema = ? AND table_name = ?"
    return con.execute(q, [schema, table]).fetchone()[0] > 0
