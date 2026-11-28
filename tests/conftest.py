import pytest

from courtside import db, pipeline


@pytest.fixture(scope="session")
def sample_db(tmp_path_factory):
    """A warehouse built from the synthetic league (no network, no API key)."""
    path = tmp_path_factory.mktemp("wh") / "test.duckdb"
    mp = pytest.MonkeyPatch()
    mp.setenv("COURTSIDE_DB", str(path))
    mp.delenv("GOOGLE_API_KEY", raising=False)
    mp.delenv("GEMINI_API_KEY", raising=False)
    with db.session(path) as con:
        pipeline.ingest_sample(con, games_per_team=20)
        report, counts = pipeline.validate_and_build(con)
    yield {"path": path, "report": report, "counts": counts}
    mp.undo()


@pytest.fixture
def con(sample_db):
    c = db.connect(sample_db["path"])
    yield c
    c.close()
