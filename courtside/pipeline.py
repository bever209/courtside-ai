"""End-to-end pipeline: ingest -> validate -> build core/mart -> Elo -> player ratings."""

from __future__ import annotations

import duckdb

from courtside import transform
from courtside.forecaster import elo, player_rating
from courtside.ingest import common, sample
from courtside.statguard import runner


def ingest_sample(con: duckdb.DuckDBPyConnection, seasons=("2023-24", "2024-25"), games_per_team: int = 40) -> tuple[int, int]:
    totals = [0, 0]
    for i, s in enumerate(seasons):
        p, t = sample.generate(season=s, games_per_team=games_per_team, seed=7 + i)
        a, b = common.write_raw(con, p, t)
        totals[0] += a
        totals[1] += b
    return totals[0], totals[1]


def ingest_nba(con: duckdb.DuckDBPyConnection, seasons, use_cache: bool = True) -> tuple[int, int]:
    from courtside.ingest import nba

    totals = [0, 0]
    for s in seasons:
        p, t = nba.fetch_season(s, use_cache=use_cache)
        a, b = common.write_raw(con, p, t)
        totals[0] += a
        totals[1] += b
    return totals[0], totals[1]


def validate_and_build(con: duckdb.DuckDBPyConnection) -> tuple[runner.RunReport, dict[str, int]]:
    report = runner.run(con)
    counts = transform.build(con)
    counts["mart.elo"] = elo.build(con)
    counts["mart.player_rating"] = player_rating.build(con)
    return report, counts
