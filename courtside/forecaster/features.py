"""Pre-game features for every game, all built from information known before tip-off.

Availability features assume starting lineups / injury reports are known at tip-off:
they use which players actually played, valued by their PRIOR games only.
"""

from __future__ import annotations

import duckdb
import pandas as pd

from courtside.forecaster import elo

BASE_FEATURES = ["elo_diff", "net_rtg_diff", "off_rtg_diff", "def_rtg_diff",
                 "rest_diff", "home_b2b", "away_b2b", "win_pct_diff"]
FEATURES = BASE_FEATURES + ["net_rtg_std_diff", "avail_share_diff", "avail_value_diff", "player_rating_diff"]

# Data-derived constants (fit on 2021-22 to 2024-25 only; `courtside tune` prints the working).
# Rest: relative to 2 days off, a back-to-back costs 2.9 +/- 0.4 points, while 3, 4 and 5+ days
# add +0.1 +/- 0.4, +1.1 +/- 0.9 and +0.2 +/- 1.8 (none significant). Rest stops mattering after
# 2 days, so it is capped there; 2 days is also the median and the most common gap.
REST_CAP = 2
REST_DEFAULT = 2
# Season-to-date net rating shrinkage k = sigma^2 / tau^2: game-to-game variance of a team's net
# rating (218) over the variance of true team strength (24.4) = 9.0 games.
TEAM_SHRINK_K = 9.0

FEATURE_SQL = """
SELECT g.game_id, g.game_date, g.season, g.home_team, g.away_team, g.home_won,
       g.home_pts - g.away_pts AS margin, g.neutral_site,
       eh.elo_pre - ea.elo_pre + CASE WHEN g.neutral_site THEN 0 ELSE {home_adv} END AS elo_diff,
       coalesce(h.net_rtg_l10, 0) - coalesce(a.net_rtg_l10, 0) AS net_rtg_diff,
       coalesce(h.off_rtg_l10, 0) - coalesce(a.off_rtg_l10, 0) AS off_rtg_diff,
       coalesce(a.def_rtg_l10, 0) - coalesce(h.def_rtg_l10, 0) AS def_rtg_diff,
       least(coalesce(h.rest_days, {rest_default}), {rest_cap}) - least(coalesce(a.rest_days, {rest_default}), {rest_cap}) AS rest_diff,
       CASE WHEN h.rest_days = 1 THEN 1 ELSE 0 END AS home_b2b,
       CASE WHEN a.rest_days = 1 THEN 1 ELSE 0 END AS away_b2b,
       coalesce(h.win_pct_before, 0.5) - coalesce(a.win_pct_before, 0.5) AS win_pct_diff,
       -- season-to-date net rating, empirical-Bayes shrunk toward 0 (league average): n / (n + k)
       coalesce(sh.net_rtg_std * sh.n_prior / (sh.n_prior + {k_team}), 0)
         - coalesce(sa.net_rtg_std * sa.n_prior / (sa.n_prior + {k_team}), 0) AS net_rtg_std_diff,
       coalesce(ah.avail_share, 1) - coalesce(aa.avail_share, 1) AS avail_share_diff,
       coalesce(ah.avail_value, 0) - coalesce(aa.avail_value, 0) AS avail_value_diff,
       -- player ridge rating of who suited up (walk-forward, see player_rating.py)
       coalesce(rh.strength, 0) - coalesce(ra.strength, 0) AS player_rating_diff
FROM core.games g
JOIN mart.team_form h ON h.game_id = g.game_id AND h.team_id = g.home_team_id
JOIN mart.team_form a ON a.game_id = g.game_id AND a.team_id = g.away_team_id
JOIN mart.elo eh ON eh.game_id = g.game_id AND eh.team_id = g.home_team_id
JOIN mart.elo ea ON ea.game_id = g.game_id AND ea.team_id = g.away_team_id
LEFT JOIN mart.team_season_form sh ON sh.game_id = g.game_id AND sh.team_id = g.home_team_id
LEFT JOIN mart.team_season_form sa ON sa.game_id = g.game_id AND sa.team_id = g.away_team_id
LEFT JOIN mart.team_availability ah ON ah.game_id = g.game_id AND ah.team_id = g.home_team_id
LEFT JOIN mart.team_availability aa ON aa.game_id = g.game_id AND aa.team_id = g.away_team_id
LEFT JOIN mart.player_rating rh ON rh.game_id = g.game_id AND rh.team_id = g.home_team_id
LEFT JOIN mart.player_rating ra ON ra.game_id = g.game_id AND ra.team_id = g.away_team_id
ORDER BY g.game_date, g.game_id
"""


def load(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute(FEATURE_SQL.format(home_adv=elo.HOME_ADV, rest_cap=REST_CAP, rest_default=REST_DEFAULT,
                                        k_team=TEAM_SHRINK_K)).df()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["home_won"] = df["home_won"].astype(int)
    return df
