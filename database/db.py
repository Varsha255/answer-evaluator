"""
Lightweight SQLite persistence layer.

Stores every evaluation (single or batch) so the system has a history
view -- useful for an instructor reviewing past gradings, and for
demonstrating "reduced manual effort" with an audit trail.
"""

import sqlite3
from contextlib import contextmanager
from datetime import datetime
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "evaluations.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question TEXT,
    model_answer TEXT,
    student_answer TEXT,
    semantic_similarity_pct REAL,
    keyword_coverage_pct REAL,
    final_score REAL,
    max_marks REAL,
    percentage REAL,
    grade_label TEXT,
    engine TEXT,
    batch_tag TEXT,
    created_at TEXT
);
"""


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        conn.execute(SCHEMA)


def save_evaluation(question, model_answer, student_answer, result, batch_tag=None):
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO evaluations
               (question, model_answer, student_answer, semantic_similarity_pct,
                keyword_coverage_pct, final_score, max_marks, percentage,
                grade_label, engine, batch_tag, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                question,
                model_answer,
                student_answer,
                result["semantic_similarity_pct"],
                result["keyword_coverage_pct"],
                result["final_score"],
                result["max_marks"],
                result["percentage"],
                result["grade_label"],
                result["engine"],
                batch_tag,
                datetime.utcnow().isoformat(timespec="seconds"),
            ),
        )


def get_history(limit=50):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM evaluations ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [dict(r) for r in rows]


def clear_history():
    with get_conn() as conn:
        conn.execute("DELETE FROM evaluations")
