"""Append-only SQLite audit log with a SHA-256 hash chain."""

import hashlib
import json
import sqlite3
from datetime import datetime, timezone

from pathlib import Path
from typing import Any, Mapping


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class AuditStore:
    """Store tamper-evident event records in a local SQLite database."""

    def __init__(self, path: str | Path = PROJECT_ROOT / "data/shield.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """CREATE TABLE IF NOT EXISTS audit (
                    id INTEGER PRIMARY KEY, timestamp TEXT, event_type TEXT,
                    payload TEXT, previous_hash TEXT, record_hash TEXT
                )"""
            )

    def add(self, event_type: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Append one record, linking its hash to the prior record."""
        with sqlite3.connect(self.path) as connection:
            prior = connection.execute("SELECT record_hash FROM audit ORDER BY id DESC LIMIT 1").fetchone()
            previous = prior[0] if prior else "GENESIS"
            timestamp = datetime.now(timezone.utc).isoformat()
            body = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            record_hash = hashlib.sha256(f"{timestamp}|{event_type}|{body}|{previous}".encode()).hexdigest()
            connection.execute(
                "INSERT INTO audit(timestamp,event_type,payload,previous_hash,record_hash) VALUES(?,?,?,?,?)",
                (timestamp, event_type, body, previous, record_hash),
            )
            return {"timestamp": timestamp, "event_type": event_type, "payload": dict(payload), "record_hash": record_hash}

    def all(self) -> list[dict[str, Any]]:
        """Return audit rows newest first."""
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute("SELECT * FROM audit ORDER BY id DESC").fetchall()
        return [
            {"id": row[0], "timestamp": row[1], "event_type": row[2], "payload": json.loads(row[3]), "record_hash": row[5]}
            for row in rows
        ]

    def verify(self) -> bool:
        """Recalculate every hash and link; return false on any tampering."""
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute(
                "SELECT timestamp,event_type,payload,previous_hash,record_hash FROM audit ORDER BY id"
            ).fetchall()
        previous = "GENESIS"
        for timestamp, event_type, payload, stored_previous, stored_hash in rows:
            calculated = hashlib.sha256(
                f"{timestamp}|{event_type}|{payload}|{previous}".encode()
            ).hexdigest()
            if stored_previous != previous or calculated != stored_hash:
                return False
            previous = stored_hash
        return True
