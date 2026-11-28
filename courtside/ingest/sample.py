"""Generate a synthetic but internally consistent NBA-like league.

Used for tests, CI, and running the whole project offline. Every accounting
identity StatGuard checks holds in the generated data, so a clean sample run
should produce zero validation errors.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

TEAMS = [
    ("ATL", "Atlanta Comets"), ("BOS", "Boston Harbor"), ("BKN", "Brooklyn Bridges"),
    ("CHA", "Charlotte Hornets SIM"), ("CHI", "Chicago Winds"), ("CLE", "Cleveland Forge"),
    ("DAL", "Dallas Stars SIM"), ("DEN", "Denver Peaks"), ("DET", "Detroit Motors"),
    ("GSW", "Golden State Gate"), ("HOU", "Houston Rockets SIM"), ("IND", "Indiana Racers"),
    ("LAC", "LA Coast"), ("LAL", "LA Stars"), ("MEM", "Memphis Blues"), ("MIA", "Miami Heatwave"),
    ("MIL", "Milwaukee Deer"), ("MIN", "Minnesota Lakes"), ("NOP", "New Orleans Brass"),
    ("NYK", "New York Knights"), ("OKC", "Oklahoma City Storm"), ("ORL", "Orlando Magic SIM"),
    ("PHI", "Philadelphia Bells"), ("PHX", "Phoenix Suns SIM"), ("POR", "Portland Trails"),
    ("SAC", "Sacramento Crowns"), ("SAS", "San Antonio Spurs SIM"), ("TOR", "Toronto North"),
    ("UTA", "Utah Peaks"), ("WAS", "Washington Monuments"),
]
FIRST = ["Jalen", "Marcus", "Tyrese", "Devin", "Jaylen", "Anthony", "Luka", "Chris", "Kevin",
         "Darius", "Miles", "Isaiah", "Andre", "Malik", "Jordan", "Cam", "Zion", "Paolo", "Evan", "Trey"]
LAST = ["Walker", "Brooks", "Carter", "Hayes", "Mitchell", "Porter", "Reed", "Green", "Young",
        "Allen", "Bridges", "Murray", "Holiday", "Barnes", "Banks", "Price", "Sullivan", "Grant", "Wells", "Ford"]


def _split_int(total: int, weights: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Split an integer total across players proportional to weights (exact sum)."""
    total = max(0, int(total))
    raw = weights / weights.sum() * total
    base = np.floor(raw).astype(int)
    rem = total - base.sum()
    if rem > 0:
        order = np.argsort(-(raw - base) + rng.random(len(raw)) * 1e-6)
        base[order[:rem]] += 1
    return base


def generate(season: str = "2024-25", games_per_team: int = 40, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    start_year = int(season[:4])
    n = len(TEAMS)
    team_ids = [1610612700 + i for i in range(n)]
    strength = rng.normal(0, 4, n)  # points per game above average

    # rosters: 12 players per team with a usage/skill weight
    roster = {}
    pid = 1_900_000 + start_year * 100
    for t in range(n):
        players = []
        for k in range(12):
            pid += 1
            name = f"{FIRST[rng.integers(len(FIRST))]} {LAST[rng.integers(len(LAST))]}"
            usage = max(0.15, rng.gamma(2.0, 0.5) * (1.6 if k < 5 else 0.7))
            players.append((pid, name, usage, rng.uniform(0.25, 0.42)))
        roster[t] = players

    # schedule: round-robin style pairs spread over days
    pairs = []
    rounds = games_per_team
    for _ in range(rounds):
        perm = rng.permutation(n)
        pairs.extend((int(perm[i]), int(perm[i + 1])) for i in range(0, n, 2))
    day0 = dt.date(start_year, 10, 22)
    games_per_day = 8

    p_rows, t_rows = [], []
    for g, (home, away) in enumerate(pairs):
        date = day0 + dt.timedelta(days=g // games_per_day)
        game_id = f"002{str(start_year)[2:]}{g + 1:05d}"
        exp_home = 113 + strength[home] - strength[away] / 2 + 1.5
        exp_away = 113 + strength[away] - strength[home] / 2 - 1.5
        pts_target = [max(85, int(rng.normal(exp_home, 11))), max(85, int(rng.normal(exp_away, 11)))]
        team_stats = []
        for side, t in enumerate((home, away)):
            players = roster[t]
            usage = np.array([p[2] for p in players])
            active = rng.random(12) > 0.08
            active[:5] = True
            w = usage * active
            minutes = _split_int(240, np.where(active, np.sqrt(usage) + 0.3, 0), rng)
            while minutes.max() > 44:  # cap heavy minutes, give the excess to the bench
                i = int(minutes.argmax())
                excess = minutes[i] - 44
                minutes[i] = 44
                minutes += _split_int(int(excess), np.where(active & (minutes < 40), 1.0, 0), rng)
            fg3a_tot = int(rng.normal(36, 5))
            fta_tot = int(rng.normal(22, 5))
            fg3a = _split_int(max(fg3a_tot, 10), w, rng)
            fta = _split_int(max(fta_tot, 6), w, rng)
            fg3m = np.array([rng.binomial(a, players[i][3]) for i, a in enumerate(fg3a)])
            ftm = np.array([rng.binomial(a, 0.78) for a in fta])
            # two-point makes needed to reach the points target
            need2 = max(0, (pts_target[side] - 3 * fg3m.sum() - ftm.sum()) // 2)
            fg2m = _split_int(int(need2), w, rng)
            fg2a = np.array([m + rng.binomial(m + 3, 0.45) if m or a else 0 for m, a in zip(fg2m, active)])
            fgm, fga = fg2m + fg3m, fg2a + fg3a
            pts = 2 * fgm + fg3m + ftm
            reb_tot, ast_tot = int(rng.normal(44, 5)), int(rng.normal(26, 4))
            reb = _split_int(reb_tot, w + 0.2 * active, rng)
            oreb = np.array([rng.binomial(r, 0.24) for r in reb])
            ast = _split_int(ast_tot, w * active, rng)
            stl = _split_int(int(rng.normal(8, 2)), active * 1.0, rng)
            blk = _split_int(int(rng.normal(5, 2)), active * 1.0, rng)
            tov = _split_int(int(rng.normal(14, 3)), w, rng)
            pf = _split_int(int(rng.normal(19, 3)), active * 1.0, rng)
            team_stats.append(dict(t=t, active=active, players=players, min=minutes, fgm=fgm, fga=fga,
                                   fg3m=fg3m, fg3a=fg3a, ftm=ftm, fta=fta, oreb=oreb,
                                   dreb=reb - oreb, reb=reb, ast=ast, stl=stl, blk=blk,
                                   tov=tov, pf=pf, pts=pts))
        # no ties: give the home team a made free throw if needed
        if team_stats[0]["pts"].sum() == team_stats[1]["pts"].sum():
            s = team_stats[0]
            s["ftm"][0] += 1; s["fta"][0] += 1; s["pts"][0] += 1
        totals = [int(s["pts"].sum()) for s in team_stats]
        for side, s in enumerate(team_stats):
            t = s["t"]; o = team_stats[1 - side]["t"]
            diff = totals[side] - totals[1 - side]
            pm = _split_int(abs(5 * diff), np.maximum(s["min"], 0.01), rng) * np.sign(diff) if diff else np.zeros(12, int)
            pm = np.where(s["min"] > 0, pm, 0)
            pm[0] += 5 * diff - pm.sum()  # exact identity
            abbr, name = TEAMS[t]
            matchup = f"{abbr} vs. {TEAMS[o][0]}" if side == 0 else f"{abbr} @ {TEAMS[o][0]}"
            wl = "W" if diff > 0 else "L"
            for i, (p_id, p_name, _, _) in enumerate(s["players"]):
                if s["min"][i] <= 0:
                    continue
                p_rows.append(dict(season=season, game_id=game_id, game_date=date, player_id=p_id,
                                   player_name=p_name, team_id=team_ids[t], team_abbr=abbr,
                                   matchup=matchup, wl=wl, plus_minus=float(pm[i]),
                                   **{c: float(s[c][i]) for c in
                                      ["min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb",
                                       "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"]}))
            t_rows.append(dict(season=season, game_id=game_id, game_date=date, team_id=team_ids[t],
                               team_abbr=abbr, team_name=name, matchup=matchup, wl=wl,
                               plus_minus=float(diff),
                               **{c: float(s[c].sum()) for c in
                                  ["min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb",
                                   "dreb", "reb", "ast", "stl", "blk", "tov", "pf", "pts"]}))
    return pd.DataFrame(p_rows), pd.DataFrame(t_rows)
