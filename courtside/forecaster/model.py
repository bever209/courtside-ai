"""Game models, walk-forward backtest, and single-game predictions.

Main model (v2): ridge regression on the final point margin, turned into a win
probability with a normal CDF (sigma = residual std on the training data).
Predicting the margin uses more information than win/loss alone, which made it
the most accurate candidate in `courtside experiment`.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from courtside import transform
from courtside.forecaster import elo, features, player_rating

MIN_TRAIN_GAMES = 150
MAIN_MODEL = "margin_v2"
# Regularization strengths, chosen by walk-forward cross-validation on 2023-24 and 2024-25
# (one-standard-error rule: the strongest penalty within one standard error of the best Brier).
RIDGE_ALPHA = 100.0
LOGIT_C = 0.1


def make_model(C: float | None = None):
    """v1: logistic regression on win/loss."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=LOGIT_C if C is None else C, max_iter=2000))


class MarginModel:
    """v2: predict the point margin, convert to P(home win) = Phi(margin_hat / sigma)."""

    def __init__(self, alpha: float | None = None):
        self.reg = make_pipeline(StandardScaler(), Ridge(alpha=RIDGE_ALPHA if alpha is None else alpha))
        self.sigma = 12.0

    def fit(self, X, margin):
        self.reg.fit(X, margin)
        self.sigma = float(np.std(np.asarray(margin) - self.reg.predict(X)))
        return self

    def predict_margin(self, X) -> np.ndarray:
        return self.reg.predict(X)

    def predict_proba(self, X) -> np.ndarray:
        p = norm.cdf(self.predict_margin(X) / self.sigma)
        return np.column_stack([1 - p, p])


class EnsembleModel:
    """Experimental: average of the margin model (v2) and a logistic model on the same features.

    In testing it always landed between the two (within 0.002 Brier), so v2 stays the main model.
    """

    def __init__(self):
        self.margin = MarginModel()
        self.logit = make_model()

    def fit(self, X, margin):
        self.margin.fit(X, margin)
        self.logit.fit(X, (np.asarray(margin) > 0).astype(int))
        return self

    def predict_margin(self, X) -> np.ndarray:
        return self.margin.predict_margin(X)

    def predict_proba(self, X) -> np.ndarray:
        p = 0.5 * self.margin.predict_proba(X)[:, 1] + 0.5 * self.logit.predict_proba(X)[:, 1]
        return np.column_stack([1 - p, p])


@dataclass
class BacktestResult:
    predictions: pd.DataFrame  # one row per game per model
    metrics: pd.DataFrame      # one row per model
    calibration: pd.DataFrame  # main model, by probability bucket


def _metrics(df: pd.DataFrame) -> dict:
    p = df["p_home_win"].clip(1e-6, 1 - 1e-6)
    y = df["home_won"].astype(int)
    return {"games": len(df), "accuracy": float(((p > 0.5) == y).mean()),
            "brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1]))}


def backtest(con: duckdb.DuckDBPyConnection, persist: bool = True) -> BacktestResult:
    """Walk forward one week at a time: train on every earlier game, predict the week."""
    df = features.load(con)
    if len(df) <= MIN_TRAIN_GAMES:
        raise ValueError(f"need more than {MIN_TRAIN_GAMES} games to backtest, have {len(df)}")
    df["week"] = df["game_date"].dt.to_period("W").dt.start_time
    preds = []
    for week in sorted(df["week"].unique()):
        train = df[df["game_date"] < week]
        test = df[df["week"] == week]
        if len(train) < MIN_TRAIN_GAMES or test.empty:
            continue
        v1 = make_model().fit(train[features.BASE_FEATURES], train["home_won"])
        v2 = MarginModel().fit(train[features.FEATURES], train["margin"])
        home_rate = train["home_won"].mean()
        p_elo = 1 / (1 + 10 ** (-test["elo_diff"] / 400))
        base = test[["game_id", "game_date", "season", "home_team", "away_team", "home_won"]]
        preds.append(base.assign(model="home_baseline", p_home_win=home_rate))
        preds.append(base.assign(model="elo", p_home_win=p_elo.values))
        preds.append(base.assign(model="logistic_v1", p_home_win=v1.predict_proba(test[features.BASE_FEATURES])[:, 1]))
        preds.append(base.assign(model=MAIN_MODEL, p_home_win=v2.predict_proba(test[features.FEATURES])[:, 1]))
    pred = pd.concat(preds, ignore_index=True)

    metrics = pd.DataFrame([{"model": m, **_metrics(g)} for m, g in pred.groupby("model")])
    metrics = metrics.sort_values("brier").reset_index(drop=True)

    lg = pred[pred["model"] == MAIN_MODEL].copy()
    lg["bucket"] = pd.cut(lg["p_home_win"], bins=np.linspace(0, 1, 11), include_lowest=True)
    calib = (lg.groupby("bucket", observed=True)
               .agg(games=("home_won", "size"), predicted=("p_home_win", "mean"), actual=("home_won", "mean"))
               .reset_index())
    calib["bucket"] = calib["bucket"].astype(str)

    if persist:
        con.execute("DELETE FROM ops.predictions")
        out = pred[["game_id", "game_date", "season", "home_team", "away_team", "model", "p_home_win", "home_won"]].copy()
        out["home_won"] = out["home_won"].astype(bool)
        out["game_date"] = out["game_date"].dt.date
        con.register("_pred", out)
        con.execute("INSERT INTO ops.predictions SELECT * FROM _pred")
        con.unregister("_pred")
    return BacktestResult(pred, metrics, calib)


CURRENT_FORM_SQL = """
WITH recent AS (
    SELECT team_abbr, pts, opp_pts, poss, opp_poss, game_date, season,
           row_number() OVER (PARTITION BY team_abbr ORDER BY game_date DESC) AS rn,
           count(*) FILTER (WHERE won) OVER (PARTITION BY team_abbr, season) AS season_wins,
           count(*) OVER (PARTITION BY team_abbr, season) AS season_games,
           max(season) OVER () AS latest_season
    FROM core.team_games
)
SELECT team_abbr,
       avg(100 * pts / poss) AS off_rtg, avg(100 * opp_pts / opp_poss) AS def_rtg,
       avg(100 * pts / poss - 100 * opp_pts / opp_poss) AS net_rtg,
       max(game_date) AS last_game,
       any_value(season_wins / season_games) FILTER (WHERE season = latest_season) AS win_pct
FROM recent WHERE rn <= 10 GROUP BY team_abbr
"""


FULL_STRENGTH_SQL = """
-- each team's top-N players by current value (the same empirical-Bayes estimate as
-- mart.player_value, updated through the latest game): the team's healthy-roster value
WITH latest AS (SELECT max(season) AS s FROM core.games),
vals AS (
    SELECT v.team_id, v.player_id, count(*) AS n, any_value(v.prev_gs) AS prev_gs,
           any_value(v.prev_games) AS prev_games,
           (sum(v.game_score) + CASE WHEN any_value(v.prev_gs) IS NULL THEN 0
                                     ELSE {k} * any_value(v.prev_gs) END)
             / (count(*) + CASE WHEN any_value(v.prev_gs) IS NULL THEN 0 ELSE {k} END) AS gs
    FROM mart.player_value v, latest WHERE v.season = latest.s GROUP BY v.team_id, v.player_id
),
ranked AS (
    SELECT *, row_number() OVER (PARTITION BY team_id ORDER BY gs DESC) AS rk FROM vals
    WHERE n >= {min_games} OR (prev_gs IS NOT NULL AND prev_games >= {min_prev})
)
SELECT t.team_abbr, sum(gs) AS full_value FROM ranked JOIN core.teams t USING (team_id)
WHERE rk <= {roster_size} GROUP BY t.team_abbr
"""

SEASON_NET_SQL = """
SELECT team_abbr, count(*) AS n, avg(100 * pts / poss - 100 * opp_pts / opp_poss) AS net
FROM core.team_games WHERE season = (SELECT max(season) FROM core.games) GROUP BY team_abbr
"""


class Forecaster:
    """Fit once on all games, then predict any number of matchups (used by the CLI, slate, and agents)."""

    def __init__(self, con: duckdb.DuckDBPyConnection):
        df = features.load(con)
        self.model = MarginModel().fit(df[features.FEATURES], df["margin"])
        self.form = con.execute(CURRENT_FORM_SQL).df().set_index("team_abbr")
        self.elos = con.execute("SELECT team_abbr, elo FROM mart.elo_latest").df().set_index("team_abbr")["elo"]
        self.full = con.execute(FULL_STRENGTH_SQL.format(
            k=transform.PRIOR_GAMES, min_games=transform.MIN_GAMES, min_prev=transform.MIN_PREV_GAMES,
            roster_size=transform.ROSTER_SIZE)).df().set_index("team_abbr")["full_value"]
        self.season = con.execute(SEASON_NET_SQL).df().set_index("team_abbr")
        self.rating = player_rating.current_strength(con, roster_size=transform.ROSTER_SIZE)
        self.last_game = con.execute(
            "SELECT team_abbr, max(game_date) AS d FROM core.team_games GROUP BY 1").df().set_index("team_abbr")["d"]

    def _rest(self, team: str, game_date) -> int | None:
        if game_date is None or team not in self.last_game.index:
            return None
        return (pd.Timestamp(game_date) - pd.Timestamp(self.last_game[team])).days

    def predict(self, home: str, away: str, game_date=None, neutral: bool = False) -> dict:
        home, away = home.upper(), away.upper()
        for t in (home, away):
            if t not in self.form.index or t not in self.elos.index:
                raise ValueError(f"unknown team abbreviation: {t}")
        h, a = self.form.loc[home], self.form.loc[away]
        k = features.TEAM_SHRINK_K
        shrunk = lambda t: (float(self.season.loc[t, "net"] * self.season.loc[t, "n"] / (self.season.loc[t, "n"] + k))
                            if t in self.season.index else 0.0)
        rh, ra = self._rest(home, game_date), self._rest(away, game_date)
        x = pd.DataFrame([{
            "elo_diff": self.elos[home] - self.elos[away] + (0 if neutral else elo.HOME_ADV),
            "net_rtg_diff": h.net_rtg - a.net_rtg, "off_rtg_diff": h.off_rtg - a.off_rtg,
            "def_rtg_diff": a.def_rtg - h.def_rtg,
            "rest_diff": (min(rh if rh is not None else features.REST_DEFAULT, features.REST_CAP)
                          - min(ra if ra is not None else features.REST_DEFAULT, features.REST_CAP)),
            "home_b2b": int(rh == 1), "away_b2b": int(ra == 1),
            "win_pct_diff": (h.win_pct or 0.5) - (a.win_pct or 0.5),
            "net_rtg_std_diff": shrunk(home) - shrunk(away),
            "avail_share_diff": 0.0,
            "avail_value_diff": float(self.full.get(home, 0) - self.full.get(away, 0)),
            "player_rating_diff": float(self.rating.get(home, 0.0) - self.rating.get(away, 0.0)),
        }])[features.FEATURES]
        p = float(self.model.predict_proba(x)[0, 1])
        return {
            "home": home, "away": away, "p_home_win": round(p, 3),
            "projected_margin": round(float(self.model.predict_margin(x)[0]), 1),
            "p_elo_only": round(float(elo.expected(self.elos[home] + (0 if neutral else elo.HOME_ADV), self.elos[away])), 3),
            "home_elo": round(float(self.elos[home])), "away_elo": round(float(self.elos[away])),
            "home_net_rtg_l10": round(float(h.net_rtg), 1), "away_net_rtg_l10": round(float(a.net_rtg), 1),
            "home_rest_days": rh, "away_rest_days": ra,
            "note": "Assumes both teams at full strength; check injury news.",
        }


_CACHE: dict = {}


def get_forecaster(con: duckdb.DuckDBPyConnection) -> Forecaster:
    """Cached Forecaster, rebuilt only when the data changes (new games or a new validation run)."""
    key = con.execute("SELECT count(*), max(game_date) FROM core.games").fetchone()
    if _CACHE.get("key") != key:
        _CACHE.update(key=key, fc=Forecaster(con))
    return _CACHE["fc"]


def predict_matchup(con: duckdb.DuckDBPyConnection, home: str, away: str, game_date=None) -> dict:
    """Win probability and projected margin for HOME vs AWAY (today, or on game_date for real rest days)."""
    return get_forecaster(con).predict(home, away, game_date)
