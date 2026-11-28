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
FEATURES = BASE_FEATURES + ["net_rtg_std_diff", "avail_share_diff", "avail_value_diff"]

FEATURE_SQL = """
SELECT g.game_id, g.game_date, g.season, g.home_team, g.away_team, g.home_won,
       g.home_pts - g.away_pts AS margin, g.neutral_site,
       eh.elo_pre - ea.elo_pre + CASE WHEN g.neutral_site THEN 0 ELSE {home_adv} END AS elo_diff,
       coalesce(h.net_rtg_l10, 0) - coalesce(a.net_rtg_l10, 0) AS net_rtg_diff,
       coalesce(h.off_rtg_l10, 0) - coalesce(a.off_rtg_l10, 0) AS off_rtg_diff,
       coalesce(a.def_rtg_l10, 0) - coalesce(h.def_rtg_l10, 0) AS def_rtg_diff,
       least(coalesce(h.rest_days, 3), 4) - least(coalesce(a.rest_days, 3), 4) AS rest_diff,
       CASE WHEN h.rest_days = 1 THEN 1 ELSE 0 END AS home_b2b,
       CASE WHEN a.rest_days = 1 THEN 1 ELSE 0 END AS away_b2b,
       coalesce(h.win_pct_before, 0.5) - coalesce(a.win_pct_before, 0.5) AS win_pct_diff,
       -- season-to-date net rating, shrunk toward 0 for small samples
       coalesce(sh.net_rtg_std * sh.n_prior / (sh.n_prior + 8), 0)
         - coalesce(sa.net_rtg_std * sa.n_prior / (sa.n_prior + 8), 0) AS net_rtg_std_diff,
       coalesce(ah.avail_share, 1) - coalesce(aa.avail_share, 1) AS avail_share_diff,
       coalesce(ah.avail_value, 0) - coalesce(aa.avail_value, 0) AS avail_value_diff
FROM core.games g
JOIN mart.team_form h ON h.game_id = g.game_id AND h.team_id = g.home_team_id
JOIN mart.team_form a ON a.game_id = g.game_id AND a.team_id = g.away_team_id
JOIN mart.elo eh ON eh.game_id = g.game_id AND eh.team_id = g.home_team_id
JOIN mart.elo ea ON ea.game_id = g.game_id AND ea.team_id = g.away_team_id
LEFT JOIN mart.team_season_form sh ON sh.game_id = g.game_id AND sh.team_id = g.home_team_id
LEFT JOIN mart.team_season_form sa ON sa.game_id = g.game_id AND sa.team_id = g.away_team_id
LEFT JOIN mart.team_availability ah ON ah.game_id = g.game_id AND ah.team_id = g.home_team_id
LEFT JOIN mart.team_availability aa ON aa.game_id = g.game_id AND aa.team_id = g.away_team_id
ORDER BY g.game_date, g.game_id
"""


def load(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    df = con.execute(FEATURE_SQL.format(home_adv=elo.HOME_ADV)).df()
    df["game_date"] = pd.to_datetime(df["game_date"])
    df["home_won"] = df["home_won"].astype(int)
    return df
