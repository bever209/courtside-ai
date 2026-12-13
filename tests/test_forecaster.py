import pandas as pd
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
    assert {"margin_v2", "logistic_v1", "elo", "home_baseline"} <= set(m.index)
    assert m.loc["margin_v2", "brier"] < m.loc["home_baseline", "brier"]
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


def test_margin_model_probabilities_are_monotonic():
    import numpy as np
    import pandas as pd
    X = pd.DataFrame({"a": np.linspace(-10, 10, 200)})
    y = 2 * X["a"] + np.random.default_rng(0).normal(0, 5, 200)
    m = model.MarginModel().fit(X, y)
    p = m.predict_proba(pd.DataFrame({"a": [-5.0, 0.0, 5.0]}))[:, 1]
    assert p[0] < p[1] < p[2] and abs(p[1] - 0.5) < 0.1


def test_availability_uses_only_prior_games(con):
    # First game of a season: no value in a player's first season, last season's average after that.
    firsts = con.execute("""
        SELECT gs_prior, prev_gs FROM mart.player_value
        QUALIFY row_number() OVER (PARTITION BY player_id, season ORDER BY game_date) = 1
    """).fetchall()
    assert all((g is None) if p is None else abs(g - p) < 1e-9 for g, p in firsts)
    assert any(p is not None for _, p in firsts)  # the sample has two seasons, so priors exist
    share = con.execute("SELECT avg(avail_share) FROM mart.team_availability WHERE full_value IS NOT NULL").fetchone()[0]
    assert 0.5 < share < 1.3


def test_experiment_harness_runs(con):
    from courtside.forecaster import experiments
    seasons = [r[0] for r in con.execute("SELECT DISTINCT season FROM core.games ORDER BY 1").fetchall()]
    df = experiments.compare(con, test_seasons=(seasons[-1],), candidates={
        "elo_only": (["elo_diff"], "logistic"),
        "v2": (experiments.FULL, "margin"),
    })
    assert set(df["candidate"]) == {"elo_only", "v2"} and (df["games"] > 0).all()


def test_player_rating_uses_only_earlier_weeks(con, monkeypatch):
    """Changing the results of the last week must not change any earlier pre-game strength."""
    from courtside.forecaster import player_rating
    before = player_rating.walk_forward(con)
    last = con.execute("SELECT max(game_date) FROM core.games").fetchone()[0]
    real_load = player_rating._load

    def flipped(c):
        pb = real_load(c)
        pb.loc[pb["game_date"] == pd.Timestamp(last), "margin"] *= -1
        return pb

    monkeypatch.setattr(player_rating, "_load", flipped)
    after = player_rating.walk_forward(con)
    assert len(before) > 0
    pd.testing.assert_frame_equal(before.reset_index(drop=True), after.reset_index(drop=True))
