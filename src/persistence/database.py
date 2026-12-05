import sqlite3
import threading
from pathlib import Path
from typing import Iterator


class Database:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.initialize()

    def connect(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(self.path, timeout=30)
            connection.row_factory = sqlite3.Row
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA foreign_keys=ON")
            self._local.connection = connection
        return connection

    def initialize(self) -> None:
        connection = self.connect()
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS events (
                session_id TEXT NOT NULL,
                roll_no TEXT NOT NULL,
                event_id TEXT NOT NULL,
                snapshot_id TEXT,
                as_of TEXT,
                target_date TEXT,
                state TEXT,
                payload_json TEXT,
                created_at TEXT NOT NULL,
                PRIMARY KEY (session_id, roll_no, event_id)
            );
            CREATE TABLE IF NOT EXISTS predictions (
                session_id TEXT NOT NULL,
                roll_no TEXT NOT NULL,
                event_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                payload_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                accepted INTEGER NOT NULL DEFAULT 0,
                attempt_no INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                PRIMARY KEY (session_id, roll_no, event_id)
            );
            CREATE TABLE IF NOT EXISTS submission_attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                roll_no TEXT NOT NULL,
                event_id TEXT NOT NULL,
                attempt_no INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                http_status INTEGER,
                receipt_json TEXT,
                error TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS receipts (
                session_id TEXT NOT NULL,
                roll_no TEXT NOT NULL,
                event_id TEXT NOT NULL,
                receipt_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                http_status INTEGER NOT NULL,
                received_at TEXT NOT NULL,
                PRIMARY KEY (session_id, roll_no, event_id)
            );
            CREATE TABLE IF NOT EXISTS evidence (
                session_id TEXT NOT NULL,
                roll_no TEXT NOT NULL,
                evidence_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                sent INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                PRIMARY KEY (session_id, roll_no, evidence_id)
            );
            CREATE TABLE IF NOT EXISTS evidence_receipts (
                session_id TEXT NOT NULL,
                roll_no TEXT NOT NULL,
                evidence_id TEXT NOT NULL,
                receipt_id TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                http_status INTEGER NOT NULL,
                received_at TEXT NOT NULL,
                PRIMARY KEY (session_id, roll_no, evidence_id)
            );
            CREATE TABLE IF NOT EXISTS promotion_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                model_version TEXT NOT NULL,
                candidate_sha256 TEXT NOT NULL,
                incumbent_sha256 TEXT,
                promoted INTEGER NOT NULL,
                metrics_json TEXT NOT NULL,
                gate_json TEXT NOT NULL,
                reason TEXT,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS matured_predictions (
                session_id TEXT NOT NULL,
                roll_no TEXT NOT NULL,
                event_id TEXT NOT NULL,
                target_date TEXT NOT NULL,
                probability REAL NOT NULL,
                outcome INTEGER NOT NULL,
                matured_at TEXT NOT NULL,
                PRIMARY KEY (session_id, roll_no, event_id)
            );
            CREATE TABLE IF NOT EXISTS runtime_state (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULl
            );
            """
        )
        connection.commit()

    def persist_prediction(self, session_id: str, roll_no: str, event_id: str,
                           payload: dict, payload_hash: str, status: str) -> bool:
        connection = self.connect()
        with connection:
            cursor = connection.execute(
                "SELECT payload_json FROM predictions WHERE session_id=? AND roll_no=? AND event_id=?",
                (session_id, roll_no, event_id),
            )
            existing = cursor.fetchone()
            if existing:
                return existing["payload_json"] == __import__("json").dumps(payload, sort_keys=True)
            connection.execute(
                "INSERT INTO predictions VALUES (?, ?, ?, ?, ?, ?, 0, 0, ?)",
                (session_id, roll_no, event_id, __import__("json").dumps(payload, sort_keys=True),
                 payload_hash, status, __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()),
            )
        return True

    def get_prediction(self, session_id: str, roll_no: str, event_id: str):
        return self.connect().execute(
            "SELECT * FROM predictions WHERE session_id=? AND roll_no=? AND event_id=?",
            (session_id, roll_no, event_id),
        ).fetchone()

    def get_latest_prediction(self):
        return self.connect().execute(
            "SELECT * FROM predictions ORDER BY rowid DESC LIMIT 1"
        ).fetchone()

    def mark_accepted(self, session_id: str, roll_no: str, event_id: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "UPDATE predictions SET accepted=1 WHERE session_id=? AND roll_no=? AND event_id=?",
                (session_id, roll_no, event_id),
            )

    def record_attempt(self, session_id: str, roll_no: str, event_id: str,
                       attempt_no: int, payload: dict, http_status: int | None,
                       receipt: dict | None, error: str | None) -> None:
        import json
        from datetime import datetime, timezone
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO submission_attempts "
                "(session_id,roll_no,event_id,attempt_no,payload_json,http_status,receipt_json,error,created_at) "
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (session_id, roll_no, event_id, attempt_no, json.dumps(payload, sort_keys=True),
                 http_status, json.dumps(receipt) if receipt else None, error,
                 datetime.now(timezone.utc).isoformat()),
            )
            connection.execute(
                "UPDATE predictions SET attempt_no=? WHERE session_id=? AND roll_no=? AND event_id=?",
                (attempt_no, session_id, roll_no, event_id),
            )

    def record_receipt(self, session_id: str, roll_no: str, event_id: str,
                       receipt_id: str, payload: dict, http_status: int) -> None:
        import json
        from datetime import datetime, timezone
        with self.connect() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO receipts "
                "(session_id,roll_no,event_id,receipt_id,payload_json,http_status,received_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (session_id, roll_no, event_id, receipt_id, json.dumps(payload, sort_keys=True),
                 http_status, datetime.now(timezone.utc).isoformat()),
            )

    def set_runtime(self, key: str, value: str) -> None:
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO runtime_state(key,value) VALUES (?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value),
            )

    def get_runtime(self, key: str) -> str | None:
        row = self.connect().execute(
            "SELECT value FROM runtime_state WHERE key=?", (key,)
        ).fetchone()
        return row["value"] if row else None
