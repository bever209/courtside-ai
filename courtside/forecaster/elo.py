"""Team Elo ratings (FiveThirtyEight-style NBA Elo).

- Win probability: the standard logistic Elo curve (400 points = 10:1 odds)
- Margin-of-victory multiplier that shrinks for expected blowouts (FiveThirtyEight)
- K, home-court advantage and the between-season carryover are fit by maximum
  likelihood (lowest log loss of Elo's pre-game probabilities) on 2022-23 to 2024-25,
  with 2021-22 as burn-in. The 2025-26 holdout is never used. Reproduce: `courtside tune`.
"""

from __future__ import annotations

import duckdb
import pandas as pd

# Maximum-likelihood fit (log loss 0.6220 vs 0.6235 for the previous K=20 / home 60 / carry 0.75).
K = 18.0          # rating change per unit of surprise
HOME_ADV = 45.0   # = 56.5% for evenly matched teams; home teams won 55.2% of games
MEAN = 1505.0     # average rating (a scale convention, not a fitted value)
CARRY = 0.60      # share of a rating kept between seasons; 40% regresses to the mean


def expected(elo_a: float, elo_b: float) -> float:
    """Probability that team A beats team B (A's rating already includes any home bonus)."""
    return 1.0 / (1.0 + 10 ** ((elo_b - elo_a) / 400.0))


def mov_multiplier(margin: float, elo_diff_winner: float) -> float:
    return ((abs(margin) + 3) ** 0.8) / (7.5 + 0.006 * elo_diff_winner)


def update(home_elo: float, away_elo: float, home_pts: float, away_pts: float,
           neutral: bool = False) -> tuple[float, float]:
    adv = 0.0 if neutral else HOME_ADV
    p_home = expected(home_elo + adv, away_elo)
    home_won = home_pts > away_pts
    winner_diff = (home_elo + adv - away_elo) if home_won else (away_elo - home_elo - adv)
    shift = K * mov_multiplier(home_pts - away_pts, winner_diff) * ((1.0 if home_won else 0.0) - p_home)
    return home_elo + shift, away_elo - shift


def compute(games: pd.DataFrame) -> pd.DataFrame:
    """games: game_id, game_date, season, home_team_id, away_team_id, home_pts, away_pts[, neutral_site].
    Returns one row per team per game with elo_pre / elo_post."""
    ratings: dict[int, float] = {}
    season_of: dict[int, str] = {}
    rows = []
    for g in games.sort_values(["game_date", "game_id"]).itertuples(index=False):
        for team in (g.home_team_id, g.away_team_id):
            if team not in ratings:
                ratings[team] = MEAN
            elif season_of[team] != g.season:  # new season: regress to the mean
                ratings[team] = CARRY * ratings[team] + (1 - CARRY) * MEAN
            season_of[team] = g.season
        h0, a0 = ratings[g.home_team_id], ratings[g.away_team_id]
        h1, a1 = update(h0, a0, g.home_pts, g.away_pts, bool(getattr(g, "neutral_site", False)))
        ratings[g.home_team_id], ratings[g.away_team_id] = h1, a1
        rows.append((g.game_id, g.home_team_id, h0, h1))
        rows.append((g.game_id, g.away_team_id, a0, a1))
    return pd.DataFrame(rows, columns=["game_id", "team_id", "elo_pre", "elo_post"])


def build(con: duckdb.DuckDBPyConnection) -> int:
    games = con.execute(
        "SELECT game_id, game_date, season, home_team_id, away_team_id, home_pts, away_pts, neutral_site FROM core.games"
    ).df()
    elo = compute(games)
    con.register("_elo", elo)
    con.execute("CREATE OR REPLACE TABLE mart.elo AS SELECT * FROM _elo")
    con.unregister("_elo")
    con.execute("""
        CREATE OR REPLACE VIEW mart.elo_latest AS
        SELECT t.team_abbr, e.team_id, arg_max(e.elo_post, g.game_date) AS elo,
               max(g.game_date) AS as_of
        FROM mart.elo e JOIN core.games g USING (game_id) JOIN core.teams t USING (team_id)
        GROUP BY t.team_abbr, e.team_id
    """)
    return len(elo)
