"""Pull real NBA game logs with nba_api.

Two independent endpoints are loaded so StatGuard can cross-check them:
  - LeagueGameLog(P): one row per player per game  -> raw.player_box
  - LeagueGameLog(T): one row per team per game    -> raw.team_games
Responses are cached as parquet in data/cache so re-runs don't hit the API.
"""

from __future__ import annotations

import datetime as dt
import time
from pathlib import Path

import pandas as pd

from courtside import config

RENAME = {
    "GAME_ID": "game_id", "GAME_DATE": "game_date", "PLAYER_ID": "player_id",
    "PLAYER_NAME": "player_name", "TEAM_ID": "team_id", "TEAM_ABBREVIATION": "team_abbr",
    "TEAM_NAME": "team_name", "MATCHUP": "matchup", "WL": "wl", "MIN": "min", "FGM": "fgm",
    "FGA": "fga", "FG3M": "fg3m", "FG3A": "fg3a", "FTM": "ftm", "FTA": "fta", "OREB": "oreb",
    "DREB": "dreb", "REB": "reb", "AST": "ast", "STL": "stl", "BLK": "blk", "TOV": "tov",
    "PF": "pf", "PTS": "pts", "PLUS_MINUS": "plus_minus",
}


def _cache_dir() -> Path:
    d = config.db_path().parent / "cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def season_finished(season: str, today: dt.date | None = None) -> bool:
    """A season like '2025-26' is finished once July of its second year arrives."""
    today = today or dt.date.today()
    return today >= dt.date(int(season[:4]) + 1, 7, 1)


def _fetch(season: str, kind: str, season_type: str, use_cache: bool, retries: int = 3) -> pd.DataFrame:
    from nba_api.stats.endpoints import leaguegamelog

    cache = _cache_dir() / f"gamelog_{kind}_{season}_{season_type.replace(' ', '')}.parquet"
    use_cache = use_cache and season_finished(season)  # never serve a stale in-progress season
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            df = leaguegamelog.LeagueGameLog(
                season=season,
                season_type_all_star=season_type,
                player_or_team_abbreviation=kind,
                timeout=60,
            ).get_data_frames()[0]
            df.to_parquet(cache, index=False)
            return df
        except Exception as e:  # network hiccups / rate limiting
            last_err = e
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"nba_api request failed for {season} {kind}: {last_err}")


def _clean(df: pd.DataFrame, season: str) -> pd.DataFrame:
    out = df.rename(columns=RENAME)
    out["season"] = season
    out["game_date"] = pd.to_datetime(out["game_date"]).dt.date
    out["game_id"] = out["game_id"].astype(str)
    return out


def fetch_season(season: str, season_type: str = "Regular Season",
                 use_cache: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (player_box, team_games) frames for one season, e.g. '2024-25'."""
    players = _clean(_fetch(season, "P", season_type, use_cache), season)
    time.sleep(1)  # be polite to stats.nba.com
    teams = _clean(_fetch(season, "T", season_type, use_cache), season)
    return players, teams
