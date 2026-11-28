import datetime as dt

from courtside.forecaster import model, slate
from courtside.ingest import nba


def _teams(con):
    return [r[0] for r in con.execute("SELECT team_abbr FROM core.teams ORDER BY 1 LIMIT 4").fetchall()]


def test_forecaster_is_cached_until_data_changes(con):
    a = model.get_forecaster(con)
    assert model.get_forecaster(con) is a


def test_rest_days_come_from_schedule(con):
    t = _teams(con)
    last = con.execute("SELECT max(game_date) FROM core.team_games WHERE team_abbr = ?", [t[0]]).fetchone()[0]
    p = model.predict_matchup(con, t[0], t[1], game_date=last + dt.timedelta(days=1))
    assert p["home_rest_days"] == 1


def test_slate_predicts_and_saves_only_pregame_picks(con):
    t = _teams(con)
    games = [{"game_id": "X1", "status": "7:00 pm ET", "home": t[0], "away": t[1], "home_score": 0, "away_score": 0, "state": 1},
             {"game_id": "X2", "status": "2nd Qtr", "home": t[2], "away": t[3], "home_score": 40, "away_score": 38, "state": 2},
             {"game_id": "X3", "status": "7:00 pm ET", "home": "ZZZ", "away": t[3], "home_score": 0, "away_score": 0, "state": 1}]
    rows = slate.predict(con, dt.date(2030, 1, 1), games=games)
    assert 0 < rows[0]["p_home_win"] < 1 and "error" in rows[2]
    assert slate.save_picks(con, dt.date(2030, 1, 1), rows) == 1   # live game and unknown team skipped
    assert con.execute("SELECT count(*) FROM ops.live_picks WHERE game_id = 'X1'").fetchone()[0] == 1


def test_grading_joins_final_results(con):
    g = con.execute("SELECT game_id, game_date, home_team, away_team, home_won FROM core.games LIMIT 1").fetchone()
    con.execute("INSERT INTO ops.live_picks VALUES (?, ?, ?, ?, 0.7, 3.0, now())", [g[1], g[0], g[2], g[3]])
    df = slate.grade(con)
    assert bool(df.loc[df.matchup == f"{g[3]} @ {g[2]}", "correct"].iloc[0]) == bool(g[4])


def test_in_progress_seasons_are_never_cached():
    assert nba.season_finished("2024-25", today=dt.date(2026, 11, 28))
    assert not nba.season_finished("2026-27", today=dt.date(2026, 11, 28))
