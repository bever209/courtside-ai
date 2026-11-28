"""Error injection: plant known errors in a copy of the data and measure StatGuard.

The clean data is copied into an in-memory DuckDB, StatGuard runs once as a
baseline, then each corruption type is planted in N random games that were
clean in the baseline. A planted error counts as caught if its game is newly
flagged by any rule. Games flagged that were never corrupted are false positives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import duckdb
import numpy as np
import pandas as pd

from courtside import db
from courtside.statguard import runner

Corruption = Callable[[pd.DataFrame, pd.DataFrame, str, np.random.Generator], tuple[pd.DataFrame, pd.DataFrame]]


def _pick_player(players: pd.DataFrame, game_id: str, rng: np.random.Generator) -> int:
    idx = players.index[players["game_id"] == game_id]
    return int(rng.choice(idx))


def negative_rebounds(p, t, g, rng):
    i = _pick_player(p, g, rng)
    p.loc[i, "dreb"] = -2
    p.loc[i, "reb"] = p.loc[i, "oreb"] - 2
    return p, t


def duplicated_row(p, t, g, rng):
    i = _pick_player(p, g, rng)
    return pd.concat([p, p.loc[[i]]], ignore_index=True), t


def points_typo(p, t, g, rng):
    i = _pick_player(p, g, rng)
    p.loc[i, "pts"] += 10
    return p, t


def missing_team_row(p, t, g, rng):
    idx = t.index[t["game_id"] == g]
    return p, t.drop(index=int(rng.choice(idx)))


def flipped_result(p, t, g, rng):
    idx = t.index[t["game_id"] == g]
    t.loc[idx, "wl"] = t.loc[idx, "wl"].map({"W": "L", "L": "W"})
    return p, t


def makes_over_attempts(p, t, g, rng):
    i = _pick_player(p, g, rng)
    p.loc[i, "ftm"] = p.loc[i, "fta"] + 2
    p.loc[i, "pts"] = 2 * p.loc[i, "fgm"] + p.loc[i, "fg3m"] + p.loc[i, "ftm"]
    return p, t


def wrong_team_id(p, t, g, rng):
    i = _pick_player(p, g, rng)
    p.loc[i, "team_id"] = 999999
    return p, t


def assist_drift(p, t, g, rng):
    """Subtle: one extra assist on one player. Only the cross-source warning can see it."""
    i = _pick_player(p, g, rng)
    p.loc[i, "ast"] += 1
    return p, t


CORRUPTIONS: dict[str, Corruption] = {
    "negative_rebounds": negative_rebounds,
    "duplicated_row": duplicated_row,
    "points_typo": points_typo,
    "missing_team_row": missing_team_row,
    "flipped_result": flipped_result,
    "makes_over_attempts": makes_over_attempts,
    "wrong_team_id": wrong_team_id,
    "assist_drift": assist_drift,
}


@dataclass
class InjectionReport:
    by_type: pd.DataFrame
    false_positive_games: int
    clean_games: int

    @property
    def recall(self) -> float:
        return float(self.by_type["caught"].sum() / self.by_type["injected"].sum())


def _load(con: duckdb.DuckDBPyConnection, p: pd.DataFrame, t: pd.DataFrame) -> None:
    con.execute("DELETE FROM raw.player_box")
    con.execute("DELETE FROM raw.team_games")
    con.register("_p", p)
    con.register("_t", t)
    con.execute("INSERT INTO raw.player_box SELECT * FROM _p")
    con.execute("INSERT INTO raw.team_games SELECT * FROM _t")
    con.unregister("_p")
    con.unregister("_t")


def evaluate(source: duckdb.DuckDBPyConnection, per_type: int = 5, seed: int = 0) -> InjectionReport:
    rng = np.random.default_rng(seed)
    players = source.execute("SELECT * FROM raw.player_box").df()
    teams = source.execute("SELECT * FROM raw.team_games").df()

    mem = db.connect(":memory:")
    _load(mem, players, teams)
    baseline = runner.run(mem, persist=False)
    base_flagged = baseline.flagged_games()

    clean_games = sorted(set(teams["game_id"]) - base_flagged)
    need = per_type * len(CORRUPTIONS)
    if len(clean_games) < need:
        raise ValueError(f"need {need} clean games to inject into, found {len(clean_games)}")
    targets = list(rng.choice(clean_games, size=need, replace=False))

    p, t = players.copy(), teams.copy()
    planted: list[tuple[str, str]] = []
    for k, (name, fn) in enumerate(CORRUPTIONS.items()):
        for g in targets[k * per_type:(k + 1) * per_type]:
            p, t = fn(p, t, g, rng)
            planted.append((name, g))

    _load(mem, p, t)
    after = runner.run(mem, persist=False)
    rules_by_game: dict[str, list[str]] = {}
    for r in after.results:
        for g in r.failing_game_ids:
            rules_by_game.setdefault(g, []).append(r.rule.name)
    new_flagged = after.flagged_games() - base_flagged

    rows = []
    for name in CORRUPTIONS:
        games = [g for n, g in planted if n == name]
        caught = [g for g in games if g in new_flagged]
        rules = sorted({r for g in caught for r in rules_by_game.get(g, [])})
        rows.append({"corruption": name, "injected": len(games), "caught": len(caught),
                     "recall": len(caught) / len(games), "caught_by": ", ".join(rules)})
    planted_games = {g for _, g in planted}
    mem.close()
    return InjectionReport(pd.DataFrame(rows), len(new_flagged - planted_games), len(clean_games))
