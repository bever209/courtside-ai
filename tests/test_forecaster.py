import pytest

from courtside.forecaster import elo, model, report


def test_elo_expected_is_symmetric():
    assert elo.expected(1500, 1500) == pytest.approx(0.5)
    assert elo.expected(1600, 1500) + elo.expected(1500, 1600) == pytest.approx(1.0)


def test_elo_update_is_zero_sum_and_rewards_winner():
    h, a = elo.update(1500, 1500, 110, 100)
    assert h > 1500 > a
    assert h + a == pytest.approx(3000)


def test_neutral_site_removes_home_advantage():
    h_home, _ = elo.update(1500, 1500, 101, 100)
    h_neutral, _ = elo.update(1500, 1500, 101, 100, neutral=True)
    assert h_neutral > h_home  # winning without home court is worth more


def test_elo_table_has_two_rows_per_game(con):
    games = con.execute("SELECT count(*) FROM core.games").fetchone()[0]
    assert con.execute("SELECT count(*) FROM mart.elo").fetchone()[0] == 2 * games


def test_backtest_beats_home_baseline(con):
    res = model.backtest(con)
    m = res.metrics.set_index("model")
    assert {"logistic", "elo", "home_baseline"} <= set(m.index)
    assert m.loc["logistic", "brier"] < m.loc["home_baseline", "brier"]
    assert con.execute("SELECT count(*) FROM ops.predictions").fetchone()[0] == len(res.predictions)


def test_no_leakage_in_team_form(con):
    # The first game of each team's season must have no prior-form features.
    first = con.execute("""
        SELECT off_rtg_l10 FROM mart.team_form
        QUALIFY row_number() OVER (PARTITION BY team_id, season ORDER BY game_date) = 1
    """).fetchall()
    assert all(r[0] is None for r in first)


def test_predict_matchup(con):
    teams = [r[0] for r in con.execute("SELECT team_abbr FROM core.teams LIMIT 2").fetchall()]
    r = model.predict_matchup(con, teams[0], teams[1])
    assert 0 < r["p_home_win"] < 1
    with pytest.raises(ValueError):
        model.predict_matchup(con, "XXX", teams[1])


def test_weekly_report_falls_back_without_gemini(con):
    model.backtest(con)
    text = report.weekly(con)
    assert "Record" in text
