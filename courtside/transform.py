"""Build the validated core.* and analysis-ready mart.* layers from raw.*.

Games quarantined by StatGuard (ops.quarantine) are excluded from core.*,
so nothing downstream (agents, model, dashboard) sees data that failed an
error-level rule.
"""

from __future__ import annotations

import duckdb

# NBA.com fantasy scoring (matches the FANTASY_PTS column in nba_api)
FANTASY = "(pts + 1.2 * reb + 1.5 * ast + 3 * stl + 3 * blk - tov)"
FANTASY_P = "(p.pts + 1.2 * p.reb + 1.5 * p.ast + 3 * p.stl + 3 * p.blk - p.tov)"

CORE_SQL = f"""
CREATE OR REPLACE TABLE core.teams AS
SELECT team_id, any_value(team_abbr) AS team_abbr, any_value(team_name) AS team_name
FROM raw.team_games GROUP BY team_id;

CREATE OR REPLACE TABLE core.players AS
SELECT player_id, arg_max(player_name, game_date) AS player_name,
       arg_max(team_abbr, game_date) AS current_team, max(game_date) AS last_game
FROM raw.player_box GROUP BY player_id;

CREATE OR REPLACE TABLE core.team_games AS
SELECT t.season, t.game_id, t.game_date, t.team_id, t.team_abbr,
       o.team_id AS opp_team_id, o.team_abbr AS opp_abbr,
       -- neutral-site games list both teams as away; the lower team_id is the nominal home team
       (t.matchup LIKE '%vs.%' OR (t.matchup LIKE '%@%' AND o.matchup LIKE '%@%' AND t.team_id < o.team_id)) AS is_home,
       (t.matchup LIKE '%@%' AND o.matchup LIKE '%@%') AS neutral_site,
       t.wl = 'W' AS won,
       t.pts, o.pts AS opp_pts, t.pts - o.pts AS margin,
       -- both teams play the same game length; if the two team rows disagree (e.g. a team-log row
       -- reporting 168 minutes), repair from the larger, valid value and flag the repair
       greatest(t.min, o.min) AS min, t.min <> o.min AS min_repaired,
       t.fgm, t.fga, t.fg3m, t.fg3a, t.ftm, t.fta, t.oreb, t.dreb, t.reb,
       t.ast, t.stl, t.blk, t.tov, t.pf,
       t.fga - t.oreb + t.tov + 0.44 * t.fta AS poss,
       o.fga - o.oreb + o.tov + 0.44 * o.fta AS opp_poss,
       round((greatest(t.min, o.min) - 240) / 25) AS overtimes
FROM raw.team_games t
JOIN raw.team_games o ON o.game_id = t.game_id AND o.team_id <> t.team_id
WHERE t.game_id NOT IN (SELECT game_id FROM ops.quarantine);

CREATE OR REPLACE TABLE core.games AS
SELECT h.game_id, h.game_date, h.season,
       h.team_id AS home_team_id, h.team_abbr AS home_team,
       h.opp_team_id AS away_team_id, h.opp_abbr AS away_team,
       h.pts AS home_pts, h.opp_pts AS away_pts, h.won AS home_won, h.overtimes, h.neutral_site
FROM core.team_games h WHERE h.is_home;

CREATE OR REPLACE TABLE core.player_games AS
SELECT p.season, p.game_id, p.game_date, p.player_id, p.player_name, p.team_id, p.team_abbr,
       tg.opp_abbr, tg.is_home, tg.won,
       p.min, p.pts, p.reb, p.oreb, p.dreb, p.ast, p.stl, p.blk, p.tov, p.pf,
       p.fgm, p.fga, p.fg3m, p.fg3a, p.ftm, p.fta, p.plus_minus,
       round({FANTASY_P}, 1) AS fantasy_pts
FROM raw.player_box p
JOIN core.team_games tg ON tg.game_id = p.game_id AND tg.team_id = p.team_id;
"""

MART_SQL = """
-- Player form: rolling averages including the current game (for scouting).
CREATE OR REPLACE TABLE mart.player_form AS
SELECT season, game_id, game_date, player_id, player_name, team_abbr, opp_abbr, min, pts, reb, ast,
       fantasy_pts,
       count(*) OVER w_season AS games_played,
       avg(pts) OVER w5 AS pts_l5, avg(pts) OVER w10 AS pts_l10,
       avg(reb) OVER w10 AS reb_l10, avg(ast) OVER w10 AS ast_l10,
       avg(min) OVER w10 AS min_l10,
       avg(fantasy_pts) OVER w5 AS fantasy_l5, avg(fantasy_pts) OVER w10 AS fantasy_l10,
       36 * sum(pts) OVER w10 / nullif(sum(min) OVER w10, 0) AS pts_per36_l10,
       sum(fg3m) OVER w10 / nullif(sum(fg3a) OVER w10, 0) AS fg3_pct_l10,
       sum(pts) OVER w10 / nullif(2 * (sum(fga) OVER w10 + 0.44 * sum(fta) OVER w10), 0) AS ts_pct_l10
FROM core.player_games
WINDOW w5 AS (PARTITION BY player_id, season ORDER BY game_date ROWS BETWEEN 4 PRECEDING AND CURRENT ROW),
       w10 AS (PARTITION BY player_id, season ORDER BY game_date ROWS BETWEEN 9 PRECEDING AND CURRENT ROW),
       w_season AS (PARTITION BY player_id, season ORDER BY game_date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW);

-- Season averages per player.
CREATE OR REPLACE TABLE mart.player_season AS
SELECT season, player_id, any_value(player_name) AS player_name, arg_max(team_abbr, game_date) AS team_abbr,
       count(*) AS games, round(avg(min), 1) AS min, round(avg(pts), 1) AS pts, round(avg(reb), 1) AS reb,
       round(avg(ast), 1) AS ast, round(avg(stl), 1) AS stl, round(avg(blk), 1) AS blk,
       round(avg(tov), 1) AS tov, round(sum(fgm) / nullif(sum(fga), 0), 3) AS fg_pct,
       round(sum(fg3m) / nullif(sum(fg3a), 0), 3) AS fg3_pct, round(sum(ftm) / nullif(sum(fta), 0), 3) AS ft_pct,
       round(avg(fantasy_pts), 1) AS fantasy_pts
FROM core.player_games GROUP BY season, player_id;

-- Team form BEFORE each game (window ends one game earlier: no leakage).
CREATE OR REPLACE TABLE mart.team_form AS
SELECT season, game_id, game_date, team_id, team_abbr, opp_abbr, is_home, won, pts, opp_pts, margin,
       count(*) OVER w_prior AS games_before,
       avg(100 * pts / poss) OVER w10 AS off_rtg_l10,
       avg(100 * opp_pts / opp_poss) OVER w10 AS def_rtg_l10,
       avg(100 * pts / poss - 100 * opp_pts / opp_poss) OVER w10 AS net_rtg_l10,
       avg((poss + opp_poss) / 2 * 240 / min) OVER w10 AS pace_l10,
       avg(CASE WHEN won THEN 1.0 ELSE 0.0 END) OVER w_prior AS win_pct_before,
       datediff('day', lag(game_date) OVER (PARTITION BY team_id, season ORDER BY game_date), game_date) AS rest_days
FROM core.team_games
WINDOW w10 AS (PARTITION BY team_id, season ORDER BY game_date ROWS BETWEEN __FORM_WINDOW__ PRECEDING AND 1 PRECEDING),
       w_prior AS (PARTITION BY team_id, season ORDER BY game_date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING);

-- Fantasy points each defense allows per game (for matchup analysis).
CREATE OR REPLACE TABLE mart.defense_allowed AS
WITH per_game AS (
    SELECT season, game_id, game_date, opp_abbr AS defense, sum(fantasy_pts) AS fantasy_allowed,
           sum(pts) AS pts_allowed, sum(fg3m) AS threes_allowed, sum(reb) AS reb_allowed, sum(ast) AS ast_allowed
    FROM core.player_games GROUP BY season, game_id, game_date, opp_abbr
)
SELECT *,
       avg(fantasy_allowed) OVER (PARTITION BY defense, season ORDER BY game_date
                                  ROWS BETWEEN 9 PRECEDING AND CURRENT ROW) AS fantasy_allowed_l10
FROM per_game;

CREATE OR REPLACE VIEW mart.defense_rankings AS
SELECT season, defense, count(*) AS games,
       round(avg(fantasy_allowed), 1) AS fantasy_allowed_pg, round(avg(pts_allowed), 1) AS pts_allowed_pg,
       round(avg(threes_allowed), 1) AS threes_allowed_pg,
       rank() OVER (PARTITION BY season ORDER BY avg(fantasy_allowed) DESC) AS softest_rank
FROM mart.defense_allowed GROUP BY season, defense;

-- Standings.
CREATE OR REPLACE VIEW mart.standings AS
SELECT season, team_abbr, count(*) AS games, sum(CASE WHEN won THEN 1 ELSE 0 END) AS wins,
       sum(CASE WHEN won THEN 0 ELSE 1 END) AS losses,
       round(avg(CASE WHEN won THEN 1.0 ELSE 0.0 END), 3) AS win_pct,
       round(avg(margin), 1) AS avg_margin
FROM core.team_games GROUP BY season, team_abbr;
"""


# ---------------------------------------------------------------------------
# Data-derived parameters. Estimated on 2021-22 to 2024-25 only (never the 2025-26
# holdout); `courtside tune` re-derives every value and prints the working.
# ---------------------------------------------------------------------------
# Player value = Hollinger game score, with an empirical-Bayes (normal-normal) model:
#   one game = true level + noise (variance SIGMA2); true level varies across players (TAU2_ALL),
#   among first-year players (TAU2_NEW), and from one season to the next (TAU2_CHANGE).
SIGMA2 = 35.0          # game-to-game variance of one player's game score
TAU2_CHANGE = 4.1      # variance of the change in a player's true level between seasons
TAU2_NEW = 7.4         # variance of true level among players with no previous season
TAU2_ALL = 25.4        # variance of true level across all player-seasons
# Last season's average counts as k games: k = SIGMA2 / (TAU2_CHANGE + SIGMA2 / 82) = 7.7
PRIOR_GAMES = 7.7
# A player counts once his estimate is at least 50% data (reliability n / (n + k) >= 1/2, i.e. n >= k):
MIN_GAMES = 5          # no previous season: k = SIGMA2 / TAU2_NEW = 4.7 -> 5 games
MIN_PREV_GAMES = 2     # last season's average as the prior: k = SIGMA2 / TAU2_ALL = 1.4 -> 2 games
# Rolling team-form window (games), chosen by walk-forward cross-validation (one-standard-error rule).
FORM_WINDOW = 7
# Healthy-roster size for availability, chosen by walk-forward cross-validation: Brier keeps
# improving up to 15 (the NBA roster limit) and is flat after, i.e. count the whole roster.
ROSTER_SIZE = 15


def _fill(sql: str) -> str:
    for k, v in {"__PRIOR_GAMES__": PRIOR_GAMES, "__MIN_GAMES__": int(MIN_GAMES),
                 "__MIN_PREV_GAMES__": int(MIN_PREV_GAMES), "__FORM_WINDOW__": int(FORM_WINDOW),
                 "__ROSTER_SIZE__": int(ROSTER_SIZE)}.items():
        sql = sql.replace(k, str(v))
    return sql


def build(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    con.execute(CORE_SQL)
    con.execute(_fill(MART_SQL))
    con.execute(_fill(AVAILABILITY_SQL))
    counts = {}
    for t in ["core.games", "core.team_games", "core.player_games", "mart.player_form", "mart.team_form",
              "mart.team_availability"]:
        counts[t] = con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
    return counts


# ---------------------------------------------------------------------------
# Player availability: who actually suited up, weighted by how good they've been.
# Starting lineups and injury reports are public before tip-off, so "which players
# played" is treated as pre-game information. Each player's value uses ONLY games
# before this one (Hollinger game score, season-to-date average).
# ---------------------------------------------------------------------------
AVAILABILITY_SQL = """
CREATE OR REPLACE TABLE mart.player_value AS
WITH gs AS (
    SELECT season, game_id, game_date, player_id, team_id, min,
           pts + 0.4 * fgm - 0.7 * fga - 0.4 * (fta - ftm) + 0.7 * oreb + 0.3 * dreb
               + stl + 0.7 * ast + 0.7 * blk - 0.4 * pf - tov AS game_score
    FROM core.player_games
),
prev AS (
    -- each player's average game score in their previous season (a prior for early-season games)
    SELECT player_id, season, avg(game_score) AS season_gs, count(*) AS season_games FROM gs GROUP BY ALL
),
prior AS (
    SELECT p.player_id, p.season,
           lag(p.season_gs) OVER (PARTITION BY p.player_id ORDER BY p.season) AS prev_gs,
           lag(p.season_games) OVER (PARTITION BY p.player_id ORDER BY p.season) AS prev_games
    FROM prev p
)
SELECT g.*,
       sum(g.game_score) OVER w_prior AS gs_sum_prior,
       count(*) OVER w_prior AS games_prior,
       pr.prev_gs, coalesce(pr.prev_games, 0) AS prev_games,
       -- empirical-Bayes posterior mean: shrink this season's average toward last season's,
       -- with last season worth k = __PRIOR_GAMES__ games (k = sigma^2 / prior variance)
       (coalesce(sum(g.game_score) OVER w_prior, 0) + __PRIOR_GAMES__ * pr.prev_gs)
         / nullif(count(*) OVER w_prior + CASE WHEN pr.prev_gs IS NULL THEN 0 ELSE __PRIOR_GAMES__ END, 0) AS gs_prior,
       avg(g.min) OVER w_prior AS min_prior
FROM gs g LEFT JOIN prior pr ON pr.player_id = g.player_id AND pr.season = g.season
WINDOW w_prior AS (PARTITION BY g.player_id, g.season ORDER BY g.game_date
                   ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING);

CREATE OR REPLACE TABLE mart.team_availability AS
WITH per_game AS (
    SELECT season, game_id, game_date, team_id,
           sum(CASE WHEN games_prior >= __MIN_GAMES__ OR (prev_gs IS NOT NULL AND prev_games >= __MIN_PREV_GAMES__) THEN gs_prior ELSE 0 END) AS avail_value
    FROM mart.player_value GROUP BY season, game_id, game_date, team_id
),
roster AS (
    -- best possible value: the team's top-N players by prior game score as of this date
    SELECT pg.game_id, pg.team_id, sum(gs) AS full_value
    FROM per_game pg
    JOIN LATERAL (
        SELECT arg_max(v.gs_prior, v.game_date) AS gs
        FROM mart.player_value v
        WHERE v.team_id = pg.team_id AND v.season = pg.season AND v.game_date < pg.game_date
              AND (v.games_prior >= __MIN_GAMES__ OR (v.prev_gs IS NOT NULL AND v.prev_games >= __MIN_PREV_GAMES__))
        GROUP BY v.player_id ORDER BY gs DESC LIMIT __ROSTER_SIZE__
    ) top ON TRUE
    GROUP BY pg.game_id, pg.team_id
)
SELECT p.*, r.full_value,
       p.avail_value / nullif(r.full_value, 0) AS avail_share
FROM per_game p LEFT JOIN roster r USING (game_id, team_id);

-- Season-to-date team ratings before each game (shrunk toward 0 early in the season)
CREATE OR REPLACE TABLE mart.team_season_form AS
SELECT game_id, team_id,
       count(*) OVER w AS n_prior,
       avg(100 * pts / poss - 100 * opp_pts / opp_poss) OVER w AS net_rtg_std,
       avg(margin) OVER w AS margin_std
FROM core.team_games
WINDOW w AS (PARTITION BY team_id, season ORDER BY game_date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING);
"""


def build_availability(con: duckdb.DuckDBPyConnection) -> int:
    con.execute(_fill(AVAILABILITY_SQL))
    return con.execute("SELECT count(*) FROM mart.team_availability").fetchone()[0]
