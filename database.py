import sqlite3
import json
from datetime import datetime, timezone

DB_PATH = "fact_check.db"


def init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS verdicts (
                id        INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id    TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                claim     TEXT NOT NULL,
                verdict   TEXT NOT NULL,
                confidence REAL NOT NULL,
                reasoning TEXT NOT NULL,
                iterations INTEGER NOT NULL,
                sources   TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reasoning_trace (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id     TEXT NOT NULL,
                iteration  INTEGER NOT NULL,
                reasoning  TEXT NOT NULL,
                confidence REAL NOT NULL
            )
        """)
        conn.commit()


def log_verdict(run_id: str, claim: str, verdict: str, confidence: float,
                reasoning: str, iterations: int, sources: list[str]):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO verdicts
                (run_id, timestamp, claim, verdict, confidence, reasoning, iterations, sources)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, datetime.now(timezone.utc).isoformat(), claim, verdict,
             confidence, reasoning, iterations, json.dumps(sources))
        )
        conn.commit()


def log_reasoning_trace(run_id: str, iteration: int, reasoning: str, confidence: float):
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO reasoning_trace (run_id, iteration, reasoning, confidence)
            VALUES (?, ?, ?, ?)
            """,
            (run_id, iteration, reasoning, confidence)
        )
        conn.commit()
