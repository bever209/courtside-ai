import pandas as pd

from courtside import db
from courtside.ingest import common, sample
from courtside.statguard import inject, runner


def test_rules_load_and_are_unique():
    rules = runner.load_rules()
    assert len(rules) >= 20
    assert len({r.name for r in rules}) == len(rules)


def test_clean_sample_passes_every_rule(sample_db):
    rep = sample_db["report"]
    assert not [r.rule.name for r in rep.results if r.error], "a rule failed to execute"
    assert rep.errors == [] and rep.warnings == []


def test_results_are_persisted(con):
    n = con.execute("SELECT count(*) FROM ops.validation_results").fetchone()[0]
    assert n >= 20


def test_injection_catches_every_corruption(con):
    rep = inject.evaluate(con, per_type=3, seed=1)
    assert rep.recall == 1.0, rep.by_type
    assert rep.false_positive_games == 0


def test_bad_game_is_quarantined_and_excluded():
    con = db.connect(":memory:")
    p, t = sample.generate(games_per_team=4, seed=3)
    bad = p.index[0]
    p.loc[bad, "pts"] += 7  # break the points formula
    common.write_raw(con, p, t)
    from courtside import pipeline
    report, _ = pipeline.validate_and_build(con)
    bad_game = p.loc[bad, "game_id"]
    assert bad_game in report.quarantined_games()
    assert con.execute("SELECT count(*) FROM core.games WHERE game_id = ?", [bad_game]).fetchone()[0] == 0


def test_neutral_site_game_is_warning_not_error():
    con = db.connect(":memory:")
    p, t = sample.generate(games_per_team=4, seed=4)
    g = t["game_id"].iloc[0]
    home = t.index[(t["game_id"] == g) & t["matchup"].str.contains("vs.")]
    t.loc[home, "matchup"] = t.loc[home, "matchup"].str.replace(" vs. ", " @ ")
    common.write_raw(con, p, t)
    from courtside import pipeline
    report, _ = pipeline.validate_and_build(con)
    assert g not in report.quarantined_games()
    assert "tg_neutral_site_games" in {r.rule.name for r in report.warnings}
    row = con.execute("SELECT neutral_site FROM core.games WHERE game_id = ?", [g]).fetchone()
    assert row == (True,)
