import pytest

from courtside.scout.sql_guard import check


@pytest.mark.parametrize("sql", [
    "SELECT * FROM core.games",
    "select player_name, pts from mart.player_season where season = '2024-25' order by pts desc limit 5",
    "WITH t AS (SELECT team_abbr, avg(pts) p FROM core.team_games GROUP BY 1) SELECT * FROM t ORDER BY p DESC",
    "SELECT a.team_abbr FROM core.team_games a JOIN core.teams b USING (team_id)",
    "SELECT 1 UNION ALL SELECT 2",
])
def test_allows_read_only_selects(sql):
    assert check(sql).ok, check(sql).reason


@pytest.mark.parametrize("sql, why", [
    ("DROP TABLE core.games", "only SELECT"),
    ("DELETE FROM core.games", "only SELECT"),
    ("INSERT INTO core.teams VALUES (1, 'X', 'Y')", "only SELECT"),
    ("SELECT 1; DROP TABLE core.games", "exactly one"),
    ("SELECT * FROM read_csv('/etc/passwd')", "not allowed"),
    ("SELECT * FROM 'secrets.csv'", "not allowed"),
    ("SELECT * FROM ops.quarantine", "not allowed"),
    ("SELECT * FROM raw.player_box", "not allowed"),
    ("SELECT getenv('HOME')", "not allowed"),
    ("ATTACH 'other.db'", ""),
    ("COPY core.games TO 'out.csv'", ""),
    ("", "empty"),
])
def test_blocks_unsafe_sql(sql, why):
    r = check(sql)
    assert not r.ok
    assert why in r.reason
