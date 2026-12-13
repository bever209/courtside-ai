"""Compare feature sets and models on the SAME walk-forward test games.

Every candidate is retrained weekly on all earlier games and scored on the same
test seasons, so differences in accuracy / Brier are apples to apples.
"""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from courtside.forecaster import features

BASE = features.BASE_FEATURES
FULL = features.FEATURES
CANDIDATES = {
    "elo_only": (["elo_diff"], "logistic"),
    "base features (v1 model)": (BASE, "logistic"),
    "base + season-to-date rating": (BASE + ["net_rtg_std_diff"], "logistic"),
    "base + availability": (BASE + ["avail_share_diff", "avail_value_diff"], "logistic"),
    "all features (logistic)": (FULL, "logistic"),
    "v2 without player rating": ([c for c in FULL if c != "player_rating_diff"], "margin"),
    "all features (gradient boosting)": (FULL, "hgb"),
    "all features (margin model, v2)": (FULL, "margin"),
    "all features (ensemble of v2 + logistic)": (FULL, "ensemble"),
}


def load(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return features.load(con)


def _model(kind: str):
    if kind == "margin":
        from courtside.forecaster.model import MarginModel
        return MarginModel()
    if kind == "ensemble":
        from courtside.forecaster.model import EnsembleModel
        return EnsembleModel()
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                              l2_regularization=1.0, random_state=0)
    from courtside.forecaster.model import make_model
    return make_model()


def compare(con: duckdb.DuckDBPyConnection, test_seasons=("2023-24", "2024-25"),
            candidates: dict | None = None) -> pd.DataFrame:
    df = load(con)
    df["week"] = df["game_date"].dt.to_period("W").dt.start_time
    test_weeks = sorted(df.loc[df["season"].isin(test_seasons), "week"].unique())
    rows = []
    for name, (cols, kind) in (candidates or CANDIDATES).items():
        preds = []
        for week in test_weeks:
            train = df[df["game_date"] < week]
            test = df[(df["week"] == week) & df["season"].isin(test_seasons)]
            if test.empty:
                continue
            m = _model(kind)
            m = m.fit(train[cols], train["margin"]) if kind in ("margin", "ensemble") else m.fit(train[cols], train["home_won"])
            preds.append(pd.DataFrame({"y": test["home_won"].values, "p": m.predict_proba(test[cols])[:, 1]}))
        p = pd.concat(preds)
        pp = p["p"].clip(1e-6, 1 - 1e-6)
        rows.append({"candidate": name, "games": len(p), "accuracy": ((pp > 0.5) == p["y"]).mean(),
                     "brier": brier_score_loss(p["y"], pp), "log_loss": log_loss(p["y"], pp)})
    return pd.DataFrame(rows).sort_values("brier").reset_index(drop=True)
