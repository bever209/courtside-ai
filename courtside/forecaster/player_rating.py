"""Player ridge rating: each player's contribution to the point margin, learned from who played.

For every game,

    home margin = sum(home minute share * rating) - sum(away minute share * rating) + home edge + noise

where a player's minute share is his minutes / his team's minutes * 5 (five full-game players sum
to 5). Ridge regression (ALPHA) shrinks every rating toward 0, a league-average player, and older
games count less (half-life HALF_LIFE_DAYS). This is adjusted plus-minus at the game level: a
player is credited with how his team did while he played, adjusted for teammates and opponents,
so it captures defense and other things the box score misses.

Walk-forward: ratings are refit every week on earlier games only. A team's pre-game strength is
the sum of the ratings of the players who suited up (known at tip-off, as with availability),
weighted by their EXPECTED minutes (average of their previous EXP_MIN_GAMES games).
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import Ridge

# Chosen by walk-forward cross-validation on 2023-24 and 2024-25 (`courtside tune`, lowest Brier).
ALPHA = 10.0
HALF_LIFE_DAYS = 1460
EXP_MIN_GAMES = 10
MIN_TRAIN_GAMES = 150

PLAYERS_SQL = """
SELECT p.game_id, p.game_date, p.player_id, p.team_id, p.min, g.home_team_id, g.neutral_site,
       g.home_pts - g.away_pts AS margin
FROM core.player_games p JOIN core.games g USING (game_id)
WHERE p.min > 0
ORDER BY p.player_id, p.game_date, p.game_id
"""


def _load(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    pb = con.execute(PLAYERS_SQL).df()
    pb["game_date"] = pd.to_datetime(pb["game_date"])
    pb["min"] = pb["min"].astype(float)
    pb["sign"] = np.where(pb["team_id"] == pb["home_team_id"], 1.0, -1.0)
    team_min = pb.groupby(["game_id", "team_id"])["min"].transform("sum")
    pb["share"] = pb["min"] / team_min * 5
    # expected minutes: the player's average over his previous games (pre-game information only)
    pb["exp_min"] = pb.groupby("player_id")["min"].transform(
        lambda s: s.shift(1).rolling(EXP_MIN_GAMES, min_periods=1).mean())
    pb["exp_min"] = pb["exp_min"].fillna(pb["min"].median() / 2)
    pb["exp_share"] = pb["exp_min"] / pb.groupby(["game_id", "team_id"])["exp_min"].transform("sum") * 5
    return pb


def _fit(X: sparse.csr_matrix, hca: np.ndarray, y: np.ndarray, age_days: np.ndarray,
         alpha: float, half_life: float) -> np.ndarray:
    Xh = sparse.hstack([X, sparse.csr_matrix(hca.reshape(-1, 1))]).tocsr()
    m = Ridge(alpha=alpha, fit_intercept=False).fit(Xh, y, sample_weight=0.5 ** (age_days / half_life))
    return m.coef_[:-1]


def walk_forward(con: duckdb.DuckDBPyConnection, alpha: float = ALPHA, half_life: float = HALF_LIFE_DAYS,
                 seasons: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Pre-game team strength for every team-game, from ratings fit on earlier weeks only.

    Returns one row per (game_id, team_id) with `strength` (points above an average lineup).
    """
    pb = _load(con)
    games = (pb.groupby("game_id")
               .agg(game_date=("game_date", "first"), margin=("margin", "first"), neutral=("neutral_site", "first"))
               .reset_index())
    gi = pd.Series(np.arange(len(games)), index=games["game_id"])
    pi = pd.Series(np.arange(pb["player_id"].nunique()), index=pb["player_id"].unique())
    rows, cols = pb["game_id"].map(gi).values, pb["player_id"].map(pi).values
    X = sparse.csr_matrix((pb["share"] * pb["sign"], (rows, cols)), shape=(len(games), len(pi)))
    hca = (~games["neutral"].astype(bool)).astype(float).values
    y = games["margin"].astype(float).values
    dates = games["game_date"].values
    week_of = pd.Series(games["game_date"].dt.to_period("W").dt.start_time.values, index=games["game_id"])

    target = pb["game_id"].isin(con.execute("SELECT game_id FROM core.games WHERE season IN ({})".format(
        ", ".join(f"'{s}'" for s in seasons))).df()["game_id"]) if seasons else pd.Series(True, index=pb.index)
    pb["week"] = pb["game_id"].map(week_of).values
    pb["strength"] = np.nan
    for week in sorted(pb.loc[target, "week"].unique()):
        train = games["game_date"].values < week
        if train.sum() < MIN_TRAIN_GAMES:
            continue
        age = (np.datetime64(week) - dates[train]).astype("timedelta64[D]").astype(float)
        coef = _fit(X[train], hca[train], y[train], age, alpha, half_life)
        idx = pb.index[(pb["week"] == week).values & target.values]
        pb.loc[idx, "strength"] = pb.loc[idx, "exp_share"].values * coef[cols[idx]]
    out = pb.dropna(subset=["strength"]).groupby(["game_id", "team_id"], as_index=False)["strength"].sum()
    return out


def build(con: duckdb.DuckDBPyConnection) -> int:
    """Write mart.player_rating: each team's pre-game player-rating strength, walk-forward."""
    out = walk_forward(con)
    con.register("_pr", out)
    con.execute("CREATE OR REPLACE TABLE mart.player_rating AS SELECT game_id, team_id, strength FROM _pr")
    con.unregister("_pr")
    return len(out)


def current_strength(con: duckdb.DuckDBPyConnection, roster_size: int = 15) -> pd.Series:
    """Full-strength rating for each team today: ratings fit on every game, applied to each team's
    current players (latest team this season), weighted by their average minutes over recent games."""
    pb = _load(con)
    games = pb.groupby("game_id").agg(game_date=("game_date", "first"), margin=("margin", "first"),
                                      neutral=("neutral_site", "first")).reset_index()
    if len(games) < MIN_TRAIN_GAMES:
        return pd.Series(dtype=float)
    gi = pd.Series(np.arange(len(games)), index=games["game_id"])
    pi = pd.Series(np.arange(pb["player_id"].nunique()), index=pb["player_id"].unique())
    X = sparse.csr_matrix((pb["share"] * pb["sign"], (pb["game_id"].map(gi).values, pb["player_id"].map(pi).values)),
                          shape=(len(games), len(pi)))
    last = games["game_date"].max()
    age = (np.datetime64(last) - games["game_date"].values).astype("timedelta64[D]").astype(float)
    coef = pd.Series(_fit(X, (~games["neutral"].astype(bool)).astype(float).values,
                          games["margin"].astype(float).values, age, ALPHA, HALF_LIFE_DAYS), index=pi.index)

    season = con.execute("SELECT max(season) FROM core.games").fetchone()[0]
    cur = con.execute("""
        SELECT p.player_id, t.team_abbr, avg(p.min) AS exp_min FROM (
            SELECT player_id, team_id, min, row_number() OVER (PARTITION BY player_id ORDER BY game_date DESC) AS rn,
                   first_value(team_id) OVER (PARTITION BY player_id ORDER BY game_date DESC) AS cur_team
            FROM core.player_games WHERE season = ? AND min > 0) p
        JOIN core.teams t ON t.team_id = p.cur_team
        WHERE p.rn <= ? GROUP BY ALL""", [season, EXP_MIN_GAMES]).df()
    cur = cur.sort_values("exp_min", ascending=False).groupby("team_abbr").head(roster_size)
    cur["share"] = cur["exp_min"] / cur.groupby("team_abbr")["exp_min"].transform("sum") * 5
    cur["strength"] = cur["share"] * cur["player_id"].map(coef).fillna(0.0)
    return cur.groupby("team_abbr")["strength"].sum()
