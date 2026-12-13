"""User feedback on the predictions: the only source of real labels in production.

Each feedback is one row in a small SQLite file (FEEDBACK_DB, default feedback/feedback.db):
  - correct / wrong: the user confirms or rejects one detection  -> estimated precision
  - missed:         the user says a damage of a class was not detected -> missed detections per class
The summary is shown on the Model & health page and exposed on /metrics.
"""
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

VERDICTS = ("correct", "wrong", "missed")


class FeedbackStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path or os.environ.get("FEEDBACK_DB", "feedback/feedback.db"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS feedback (
                created_at TEXT, prediction_id TEXT, verdict TEXT, class_name TEXT,
                confidence REAL, model TEXT)""")

    def _connect(self):
        return sqlite3.connect(self.path)

    def add(self, prediction_id: str, verdict: str, class_name: str, confidence: float | None, model: str) -> None:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {VERDICTS}")
        with self._lock, self._connect() as db:
            db.execute("INSERT INTO feedback VALUES (?, ?, ?, ?, ?, ?)",
                       (datetime.now(timezone.utc).isoformat(), prediction_id, verdict, class_name, confidence, model))

    def summary(self) -> dict:
        with self._lock, self._connect() as db:
            rows = db.execute("SELECT verdict, class_name, COUNT(*) FROM feedback GROUP BY verdict, class_name").fetchall()
        counts = {v: 0 for v in VERDICTS}
        per_class: dict[str, dict[str, int]] = {}
        for verdict, class_name, n in rows:
            counts[verdict] += n
            per_class.setdefault(class_name, {v: 0 for v in VERDICTS})[verdict] += n
        judged = counts["correct"] + counts["wrong"]
        return {
            "total": sum(counts.values()),
            "counts": counts,
            "precision": counts["correct"] / judged if judged else None,
            "per_class": per_class,
        }
