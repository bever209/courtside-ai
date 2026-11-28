from __future__ import annotations

import duckdb
import pandas as pd

from courtside.db import STAT_COLS

PLAYER_COLS = ["season", "game_id", "game_date", "player_id", "player_name",
               "team_id", "team_abbr", "matchup", "wl", *STAT_COLS]
TEAM_COLS = ["season", "game_id", "game_date", "team_id", "team_abbr",
             "team_name", "matchup", "wl", *STAT_COLS]


def write_raw(con: duckdb.DuckDBPyConnection, players: pd.DataFrame, teams: pd.DataFrame,
              replace_seasons: bool = True) -> tuple[int, int]:
    """Load player and team frames into raw.*, replacing any seasons they contain."""
    players = players[PLAYER_COLS].copy()
    teams = teams[TEAM_COLS].copy()
    seasons = sorted(set(players["season"]) | set(teams["season"]))
    if replace_seasons and seasons:
        placeholders = ",".join("?" * len(seasons))
        con.execute(f"DELETE FROM raw.player_box WHERE season IN ({placeholders})", seasons)
        con.execute(f"DELETE FROM raw.team_games WHERE season IN ({placeholders})", seasons)
    con.register("_players", players)
    con.register("_teams", teams)
    con.execute(f"INSERT INTO raw.player_box SELECT {', '.join(PLAYER_COLS)} FROM _players")
    con.execute(f"INSERT INTO raw.team_games SELECT {', '.join(TEAM_COLS)} FROM _teams")
    con.unregister("_players")
    con.unregister("_teams")
    return len(players), len(teams)
