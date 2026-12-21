"""SQLite storage for the prediction history."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    model_name TEXT NOT NULL,
    label TEXT NOT NULL,
    confidence REAL NOT NULL
)
"""


def connect(path: Path) -> sqlite3.Connection:
    """Open the database, creating the file and table if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute(SCHEMA)
    return connection


def save_prediction(
    connection: sqlite3.Connection,
    filename: str,
    model_name: str,
    label: str,
    confidence: float,
) -> int:
    """Store the top prediction for one image and return its id."""
    cursor = connection.execute(
        "INSERT INTO predictions (created_at, filename, model_name, label, confidence) "
        "VALUES (?, ?, ?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(), filename, model_name, label, confidence),
    )
    connection.commit()
    return int(cursor.lastrowid)


def list_predictions(connection: sqlite3.Connection, limit: int = 50) -> list[dict]:
    """Return the most recent predictions, newest first."""
    rows = connection.execute(
        "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(row) for row in rows]
