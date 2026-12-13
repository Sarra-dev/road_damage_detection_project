import pytest


@pytest.fixture(autouse=True)
def feedback_db(tmp_path, monkeypatch):
    """Every test writes its feedback to its own temporary SQLite file (never to the project folder)."""
    monkeypatch.setenv("FEEDBACK_DB", str(tmp_path / "feedback.db"))
