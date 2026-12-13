"""Derive every forecaster parameter from data instead of picking it by hand.

Only 2021-22 to 2024-25 are used. The 2025-26 season stays a true holdout and the
2026-27 season to date stays a forward test.

1. Elo K, home edge, carryover: maximum likelihood (lowest log loss), 2021-22 as burn-in.
2. Shrinkage constants: empirical Bayes (normal-normal), k = within variance / between variance.
3. Rest: regression of the final margin on rest-day levels, controlling for Elo and home court.
4. Form window, roster size, player-rating penalty and half-life, ridge alpha, logistic C: weekly
   walk-forward cross-validation on 2023-24 and 2024-25 (trained on all earlier games), scored by Brier.

Run with `courtside tune`. It prints the working; it does not change any files.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd

from courtside import db, transform
from courtside.forecaster import elo, features, player_rating

FIT_SEASONS = ("2021-22", "2022-23", "2023-24", "2024-25")
CV_SEASONS = ("2023-24", "2024-25")
_FIT = "(" + ", ".join(f"'{s}'" for s in FIT_SEASONS) + ")"


# ---------------------------------------------------------------- 1. Elo by maximum likelihood
def elo_log_loss(games: pd.DataFrame, k: float, home: float, carry: float, burn_in: str = "2021-22") -> float:
    ratings: dict[int, float] = {}
    season_of: dict[int, str] = {}
    ll, n = 0.0, 0
    for g in games.itertuples(index=False):
        for t in (g.home_team_id, g.away_team_id):
            if t not in ratings:
                ratings[t] = elo.MEAN
            elif season_of[t] != g.season:
                ratings[t] = carry * ratings[t] + (1 - carry) * elo.MEAN
            season_of[t] = g.season
        adv = 0.0 if g.neutral_site else home
        h, a = ratings[g.home_team_id], ratings[g.away_team_id]
        p = elo.expected(h + adv, a)
        y = 1.0 if g.home_pts > g.away_pts else 0.0
        if g.season != burn_in:
            q = min(max(p, 1e-9), 1 - 1e-9)
            ll -= y * np.log(q) + (1 - y) * np.log(1 - q)
            n += 1
        diff = (h + adv - a) if y else (a - h - adv)
        shift = k * elo.mov_multiplier(g.home_pts - g.away_pts, diff) * (y - p)
        ratings[g.home_team_id], ratings[g.away_team_id] = h + shift, a - shift
    return ll / n


def fit_elo(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    games = con.execute(f"""SELECT game_id, season, home_team_id, away_team_id, home_pts, away_pts, neutral_site
                            FROM core.games WHERE season IN {_FIT} ORDER BY game_date, game_id""").df()
    rows = [{"K": k, "home_adv": h, "carry": c, "log_loss": elo_log_loss(games, k, h, c)}
            for k in (14, 16, 18, 20, 22, 24) for h in (30, 40, 45, 50, 60, 80, 100)
            for c in (0.5, 0.6, 0.7, 0.75, 0.8, 1.0)]
    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


# ---------------------------------------------------------------- 2. empirical-Bayes shrinkage
@dataclass
class Shrinkage:
    team_sigma2: float
    team_tau2: float
    player_sigma2: float
    player_tau2_change: float
    player_tau2_new: float
    player_tau2_all: float

    @property
    def team_k(self) -> float:
        """Season-to-date team rating counts as n / (n + k)."""
        return self.team_sigma2 / self.team_tau2

    @property
    def prior_games(self) -> float:
        """Weight of a full (82-game) previous season, in games."""
        return self.player_sigma2 / (self.player_tau2_change + self.player_sigma2 / 82)

    @property
    def min_games(self) -> int:
        """Games before a newcomer's average is at least 50% data: n >= sigma^2 / tau^2_new."""
        return int(np.ceil(self.player_sigma2 / self.player_tau2_new))

    @property
    def min_prev_games(self) -> int:
        """Previous-season games before that average is at least 50% data."""
        return int(np.ceil(self.player_sigma2 / self.player_tau2_all))


def estimate_shrinkage(con: duckdb.DuckDBPyConnection) -> Shrinkage:
    # Teams: observed variance of season means = true variance + sigma^2 / n.
    tg = con.execute(f"""SELECT season, team_id, 100 * pts / poss - 100 * opp_pts / opp_poss AS nr
                         FROM core.team_games WHERE season IN {_FIT}""").df()
    g = tg.groupby(["season", "team_id"])["nr"]
    t_sigma2 = float(g.var().mean())
    t_tau2 = float(g.mean().var() - t_sigma2 / g.size().mean())

    # Players: game score within player-seasons, season-to-season change, and newcomers.
    pv = con.execute(f"SELECT season, player_id, game_score FROM mart.player_value WHERE season IN {_FIT}").df()
    st = (pv.groupby(["season", "player_id"])["game_score"]
            .agg(m="mean", n="size", v="var").reset_index().sort_values("season"))
    multi = st[st["n"] > 1]
    p_sigma2 = float((multi["v"] * (multi["n"] - 1)).sum() / (multi["n"] - 1).sum())
    st["prev_m"] = st.groupby("player_id")["m"].shift()
    st["prev_n"] = st.groupby("player_id")["n"].shift()
    both = st.dropna(subset=["prev_m"])
    tau2_change = float(((both["m"] - both["prev_m"]) ** 2).mean()
                        - (p_sigma2 / both["n"]).mean() - (p_sigma2 / both["prev_n"]).mean())
    new = st[st["prev_m"].isna() & (st["season"] != FIT_SEASONS[0])]  # everyone is "new" in the first season
    tau2_new = float(new["m"].var() - (p_sigma2 / new["n"]).mean())
    tau2_all = float(st["m"].var() - (p_sigma2 / st["n"]).mean())
    return Shrinkage(t_sigma2, t_tau2, p_sigma2, tau2_change, tau2_new, tau2_all)


# ---------------------------------------------------------------- 3. rest effects
def rest_effects(con: duckdb.DuckDBPyConnection, top: int = 5) -> pd.DataFrame:
    """Points of margin for each rest level relative to 2 days, controlling for Elo and home court."""
    df = con.execute(f"""
        SELECT g.home_pts - g.away_pts AS margin, eh.elo_pre - ea.elo_pre AS elo_diff,
               CASE WHEN g.neutral_site THEN 0 ELSE 1 END AS home, h.rest_days AS rh, a.rest_days AS ra
        FROM core.games g
        JOIN mart.team_form h ON h.game_id = g.game_id AND h.team_id = g.home_team_id
        JOIN mart.team_form a ON a.game_id = g.game_id AND a.team_id = g.away_team_id
        JOIN mart.elo eh ON eh.game_id = g.game_id AND eh.team_id = g.home_team_id
        JOIN mart.elo ea ON ea.game_id = g.game_id AND ea.team_id = g.away_team_id
        WHERE g.season IN {_FIT} AND h.rest_days IS NOT NULL AND a.rest_days IS NOT NULL""").df()
    rh, ra = np.minimum(df["rh"], top), np.minimum(df["ra"], top)
    levels = [lv for lv in range(1, top + 1) if lv != 2]
    X = np.column_stack([np.ones(len(df)), df["elo_diff"], df["home"]]
                        + [(rh == lv).astype(float) - (ra == lv).astype(float) for lv in levels])
    y = df["margin"].to_numpy(float)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    cov = resid.var(ddof=X.shape[1]) * np.linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    out = pd.DataFrame({"rest_days": [f"{lv}{'+' if lv == top else ''}" for lv in levels],
                        "points_vs_2_days": beta[3:], "std_error": se[3:]})
    out["significant"] = (out["points_vs_2_days"].abs() > 2 * out["std_error"])
    return out


# ---------------------------------------------------------------- 4. walk-forward cross-validation
def _copy(con: duckdb.DuckDBPyConnection) -> duckdb.DuckDBPyConnection:
    mem = db.connect(":memory:")
    for t in ("raw.player_box", "raw.team_games", "ops.quarantine"):
        mem.register("_t", con.execute(f"SELECT * FROM {t}").df())
        mem.execute(f"INSERT INTO {t} SELECT * FROM _t")
        mem.unregister("_t")
    return mem


def _squared_errors(df: pd.DataFrame, cols: list[str], kind: str, param: float) -> np.ndarray:
    from courtside.forecaster.model import MarginModel, make_model

    df = df.assign(week=df["game_date"].dt.to_period("W").dt.start_time)
    out = []
    for week in sorted(df.loc[df["season"].isin(CV_SEASONS), "week"].unique()):
        train = df[df["game_date"] < week]
        test = df[(df["week"] == week) & df["season"].isin(CV_SEASONS)]
        if kind == "margin":
            p = MarginModel(alpha=param).fit(train[cols], train["margin"]).predict_proba(test[cols])[:, 1]
        else:
            p = make_model(C=param).fit(train[cols], train["home_won"]).predict_proba(test[cols])[:, 1]
        out.append((p - test["home_won"].to_numpy()) ** 2)
    return np.concatenate(out)


def _summarize(name: str, errs: dict, prefer: str) -> tuple[pd.DataFrame, float]:
    """Brier per value, paired standard error vs the best, and the one-standard-error choice."""
    best = min(errs, key=lambda v: errs[v].mean())
    rows = []
    for v, e in errs.items():
        d = e - errs[best]
        rows.append({name: v, "brier": e.mean(), "vs_best": d.mean(), "se_vs_best": d.std(ddof=1) / np.sqrt(len(d))})
    tab = pd.DataFrame(rows)
    ok = tab[tab["vs_best"] <= tab["se_vs_best"] + 1e-12]
    if prefer == "max":
        pick = ok[name].max()
    elif prefer == "min":
        pick = ok[name].min()
    else:
        pick = best
    return tab, pick


def cross_validate(con: duckdb.DuckDBPyConnection, shrink: Shrinkage | None = None) -> dict:
    """Tune structure first (form window, roster), then the penalties, all on the CV seasons."""
    mem = _copy(con)
    saved = {k: getattr(transform, k) for k in ("FORM_WINDOW", "ROSTER_SIZE", "PRIOR_GAMES",
                                               "MIN_GAMES", "MIN_PREV_GAMES")}
    try:
        if shrink:
            transform.PRIOR_GAMES, transform.MIN_GAMES = shrink.prior_games, shrink.min_games
            transform.MIN_PREV_GAMES = shrink.min_prev_games
        res = {}

        def frame():
            transform.build(mem)
            elo.build(mem)
            return features.load(mem)

        transform.build(mem)
        elo.build(mem)
        player_rating.build(mem)  # does not depend on the form window or roster size

        errs = {}
        for w in (5, 7, 10, 15, 20, 30):
            transform.FORM_WINDOW = w
            errs[w] = _squared_errors(frame(), features.FEATURES, "margin", None)
        res["form_window"] = _summarize("form_window", errs, prefer="best")
        transform.FORM_WINDOW = res["form_window"][1]

        errs = {}
        for r in (7, 9, 11, 13, 15, 18):
            transform.ROSTER_SIZE = r
            errs[r] = _squared_errors(frame(), features.FEATURES, "margin", None)
        res["roster_size"] = _summarize("roster_size", errs, prefer="best")
        transform.ROSTER_SIZE = res["roster_size"][1]

        def rating_errs(alpha, half_life):
            out = player_rating.walk_forward(mem, alpha, half_life)  # every season, so training rows have it too
            mem.register("_pr", out)
            mem.execute("CREATE OR REPLACE TABLE mart.player_rating AS SELECT * FROM _pr")
            mem.unregister("_pr")
            return _squared_errors(features.load(mem), features.FEATURES, "margin", None)

        frame()
        res["player_rating_alpha"] = _summarize("player_rating_alpha", {
            a: rating_errs(a, player_rating.HALF_LIFE_DAYS) for a in (0.3, 1, 3, 10, 30)}, prefer="max")
        alpha = res["player_rating_alpha"][1]
        res["player_rating_half_life"] = _summarize("player_rating_half_life", {
            h: rating_errs(alpha, h) for h in (180, 365, 730, 1460)}, prefer="max")

        df = features.load(mem)
        res["ridge_alpha"] = _summarize("ridge_alpha", {a: _squared_errors(df, features.FEATURES, "margin", a)
                                                        for a in (0.1, 1, 3, 10, 30, 100, 300, 1000)}, prefer="max")
        res["logit_C"] = _summarize("logit_C", {c: _squared_errors(df, features.BASE_FEATURES, "logistic", c)
                                                for c in (0.001, 0.003, 0.01, 0.03, 0.1, 0.5, 1, 10)}, prefer="min")
        return res
    finally:
        for k, v in saved.items():
            setattr(transform, k, v)
        mem.close()
