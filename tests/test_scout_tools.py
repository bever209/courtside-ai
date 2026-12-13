from courtside.scout import evaluate, tools


def test_run_sql_returns_rows(sample_db):
    r = tools.run_sql("SELECT team_abbr, wins FROM mart.standings ORDER BY wins DESC LIMIT 3")
    assert r["ok"] and r["row_count"] == 3 and r["columns"] == ["team_abbr", "wins"]


def test_run_sql_rejects_writes_with_a_reason(sample_db):
    r = tools.run_sql("DROP TABLE core.games")
    assert not r["ok"] and "SELECT" in r["error"]


def test_run_sql_reports_sql_errors(sample_db):
    r = tools.run_sql("SELECT no_such_column FROM core.games")
    assert not r["ok"] and r["error"]


def test_run_sql_caps_rows(sample_db):
    r = tools.run_sql("SELECT * FROM core.player_games")
    assert r["row_count"] == 200 and r["truncated"]


def test_describe_schema_lists_tables(sample_db):
    s = tools.describe_schema()
    assert "core.games" in s["tables"] and "mart.player_season" in s["tables"]
    assert s["seasons"]


def test_find_player_is_fuzzy_and_case_insensitive(sample_db):
    name = tools.run_sql("SELECT player_name FROM core.players LIMIT 1")["rows"][0][0]
    best = tools.find_player(name.lower())["candidates"][0]
    assert best["player_name"] == name and best["score"] == 100


def test_player_and_matchup_tools(sample_db):
    row = tools.run_sql("SELECT player_name, current_team FROM core.players LIMIT 1")["rows"][0]
    form = tools.player_recent_form(row[0], 5)
    assert len(form["games"]) <= 5 and form["season_averages"]
    opp = tools.run_sql(f"SELECT team_abbr FROM core.teams WHERE team_abbr <> '{row[1]}' LIMIT 1")["rows"][0][0]
    m = tools.matchup_report(row[0], opp)
    assert m["matchup_rating"] in {"favorable", "neutral", "tough"}


def test_predict_and_quality_tools(sample_db):
    t = tools.run_sql("SELECT team_abbr FROM core.teams LIMIT 2")["rows"]
    assert 0 < tools.predict_game(t[0][0], t[1][0])["p_home_win"] < 1
    assert "error" in tools.predict_game("ZZZ", t[1][0])
    q = tools.data_quality_summary()
    assert q["rules_total"] >= 20


def test_eval_gold_queries_run(sample_db):
    for q in evaluate.load_questions():
        assert evaluate._execute(q["gold"]) is not None, q["id"]


def test_results_match_ignores_column_order_and_extra_columns():
    gold = [("BOS",)]
    assert evaluate.results_match(gold, [(61, "bos")])
    assert not evaluate.results_match(gold, [("NYK", 50)])
    assert not evaluate.results_match(gold, [("BOS",), ("NYK",)])


def _c(name, score, minutes):
    return {"player_name": name, "score": score, "minutes": minutes}


def test_ties_break_toward_the_more_established_player():
    ranked, ambiguous = tools.rank_candidates(
        [_c("Stephon Castle", 90, 3000), _c("Stephen Curry", 90, 12000), _c("Lance Stephenson", 90, 800)])
    assert ranked[0]["player_name"] == "Stephen Curry" and not ambiguous  # 4x the minutes: clear leader


def test_close_tie_is_flagged_ambiguous():
    ranked, ambiguous = tools.rank_candidates([_c("Anthony Davis", 90, 9000), _c("Anthony Edwards", 90, 8500)])
    assert ambiguous


def test_nickname_and_exact_match_are_never_ambiguous():
    _, amb = tools.rank_candidates([_c("Luka Garza", 90, 2000), _c("Luka Dončić", 90, 2100)], nickname="Luka Dončić")
    assert not amb
    ranked, amb = tools.rank_candidates([_c("Kevin Love", 100, 10), _c("Kevin Porter", 95, 9000)])
    assert ranked[0]["player_name"] == "Kevin Love" and not amb


def test_nickname_lookup(sample_db, monkeypatch):
    name = tools.run_sql("SELECT player_name FROM core.players ORDER BY player_id LIMIT 1")["rows"][0][0]
    monkeypatch.setitem(tools.NICKNAMES, "the test guy", name)
    r = tools.find_player("The Test Guy")
    assert r["candidates"][0]["player_name"] == name and r["nickname"] == name and not r["ambiguous"]


def test_ambiguous_name_returns_candidates_instead_of_guessing(sample_db, monkeypatch):
    monkeypatch.setattr(tools, "find_player", lambda n: {"candidates": [_c("A B", 90, 5), _c("A C", 90, 5)],
                                                         "ambiguous": True})
    out = tools.player_recent_form("A")
    assert "several players" in out["error"] and len(out["candidates"]) == 2
