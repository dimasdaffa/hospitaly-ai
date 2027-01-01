"""SQLite-backed human-in-the-loop (HITL) escalation queue for Hospitaly AI Patient Ops.

ponytail: stdlib sqlite3 is plenty for single-node demos and offline evals;
upgrade to PostgreSQL + Alembic migrations when running multiple replicas.
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent / "escalations.db"


class EscalationStore:
    def __init__(self, db_path: Path | str | None = None) -> None:
        raw_path = db_path if db_path is not None else os.getenv("ESCALATION_DB_PATH", str(DEFAULT_DB_PATH))
        self.db_path = Path(raw_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    redacted_message TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    triage_level TEXT NOT NULL,
                    guardrail_flags TEXT NOT NULL,
                    reply TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    resolution_note TEXT
                )
                """
            )
            conn.commit()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["id"],
            "created_at": row["created_at"],
            "redacted_message": row["redacted_message"],
            "intent": row["intent"],
            "triage_level": row["triage_level"],
            "guardrail_flags": json.loads(row["guardrail_flags"]),
            "reply": row["reply"],
            "status": row["status"],
            "resolution_note": row["resolution_note"],
        }

    def create(
        self,
        *,
        redacted_message: str,
        intent: str,
        triage_level: str,
        guardrail_flags: list[str],
        reply: str,
    ) -> int:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO escalations (
                    created_at, redacted_message, intent, triage_level, guardrail_flags, reply, status
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending')
                """,
                (
                    created_at,
                    redacted_message,
                    intent,
                    triage_level,
                    json.dumps(guardrail_flags, ensure_ascii=False),
                    reply,
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_all(self, status: str | None = None) -> list[dict[str, Any]]:
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM escalations WHERE status = ? ORDER BY id DESC",
                    (status,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM escalations ORDER BY id DESC").fetchall()
        return [self._row_to_dict(row) for row in rows]

    def resolve(self, escalation_id: int, resolution_note: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE escalations SET status = 'resolved', resolution_note = ? WHERE id = ?",
                (resolution_note, escalation_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM escalations WHERE id = ?", (escalation_id,)).fetchone()
        return self._row_to_dict(row) if row is not None else None
