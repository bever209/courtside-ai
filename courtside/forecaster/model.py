"""Logistic-regression game model, walk-forward backtest, and single-game predictions."""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from courtside.forecaster import elo, features

MIN_TRAIN_GAMES = 150


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))


@dataclass
class BacktestResult:
    predictions: pd.DataFrame  # one row per game per model
    metrics: pd.DataFrame      # one row per model
    calibration: pd.DataFrame  # logistic model, by probability bucket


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
        model = make_model().fit(train[features.FEATURES], train["home_won"])
        p_log = model.predict_proba(test[features.FEATURES])[:, 1]
        home_rate = train["home_won"].mean()
        p_elo = 1 / (1 + 10 ** (-test["elo_diff"] / 400))
        base = test[["game_id", "game_date", "season", "home_team", "away_team", "home_won"]]
        preds.append(base.assign(model="home_baseline", p_home_win=home_rate))
        preds.append(base.assign(model="elo", p_home_win=p_elo.values))
        preds.append(base.assign(model="logistic", p_home_win=p_log))
    pred = pd.concat(preds, ignore_index=True)

    metrics = pd.DataFrame([{"model": m, **_metrics(g)} for m, g in pred.groupby("model")])
    metrics = metrics.sort_values("brier").reset_index(drop=True)

    lg = pred[pred["model"] == "logistic"].copy()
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


def predict_matchup(con: duckdb.DuckDBPyConnection, home: str, away: str) -> dict:
    """Win probability for a hypothetical game today, using each team's latest Elo and form."""
    home, away = home.upper(), away.upper()
    df = features.load(con)
    model = make_model().fit(df[features.FEATURES], df["home_won"])
    form = con.execute(CURRENT_FORM_SQL).df().set_index("team_abbr")
    elos = con.execute("SELECT team_abbr, elo FROM mart.elo_latest").df().set_index("team_abbr")["elo"]
    for t in (home, away):
        if t not in form.index or t not in elos.index:
            raise ValueError(f"unknown team abbreviation: {t}")
    h, a = form.loc[home], form.loc[away]
    x = pd.DataFrame([{
        "elo_diff": elos[home] - elos[away] + elo.HOME_ADV,
        "net_rtg_diff": h.net_rtg - a.net_rtg, "off_rtg_diff": h.off_rtg - a.off_rtg,
        "def_rtg_diff": a.def_rtg - h.def_rtg, "rest_diff": 0, "home_b2b": 0, "away_b2b": 0,
        "win_pct_diff": (h.win_pct or 0.5) - (a.win_pct or 0.5),
    }])[features.FEATURES]
    p = float(model.predict_proba(x)[0, 1])
    return {
        "home": home, "away": away, "p_home_win": round(p, 3),
        "p_elo_only": round(float(elo.expected(elos[home] + elo.HOME_ADV, elos[away])), 3),
        "home_elo": round(float(elos[home])), "away_elo": round(float(elos[away])),
        "home_net_rtg_l10": round(float(h.net_rtg), 1), "away_net_rtg_l10": round(float(a.net_rtg), 1),
        "note": "Assumes normal rest for both teams; ignores injuries.",
    }
