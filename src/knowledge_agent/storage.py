import json
import sqlite3
import time
from pathlib import Path

from .models import AgentError


class Store:
    def __init__(self, path: Path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA busy_timeout=5000")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS proposals (
          id TEXT PRIMARY KEY, owner INTEGER NOT NULL, request_id TEXT NOT NULL,
          path TEXT NOT NULL, before_text TEXT, after_text TEXT,
          base_hash TEXT, after_hash TEXT, rationale TEXT NOT NULL,
          citations TEXT NOT NULL, created REAL NOT NULL, expires REAL NOT NULL,
          status TEXT NOT NULL DEFAULT 'draft', chat_id INTEGER, message_id INTEGER,
          kind TEXT NOT NULL DEFAULT 'edit', parent_id TEXT
        );
        CREATE TABLE IF NOT EXISTS materials (
          id TEXT PRIMARY KEY, owner INTEGER NOT NULL, name TEXT NOT NULL,
          body TEXT NOT NULL, created REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS conversations (
          owner INTEGER PRIMARY KEY, summary TEXT NOT NULL DEFAULT '',
          turns TEXT NOT NULL DEFAULT '[]'
        );
        CREATE TABLE IF NOT EXISTS requests (
          id TEXT PRIMARY KEY, owner INTEGER NOT NULL, input TEXT NOT NULL,
          material_id TEXT, status TEXT NOT NULL, output TEXT, created REAL NOT NULL
        );
        PRAGMA user_version=1;
        """)

    def close(self):
        self.db.close()

    def proposal(self, proposal_id: str, owner: int) -> dict:
        row = self.db.execute(
            "SELECT * FROM proposals WHERE id=? AND owner=?", (proposal_id, owner)
        ).fetchone()
        if row is None:
            raise AgentError("Предложение не найдено.")
        return dict(row)

    def insert_proposal(self, item: dict):
        keys = list(item)
        with self.db:
            self.db.execute(
                f"INSERT INTO proposals ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})",
                [item[k] for k in keys],
            )

    def status(self, proposal_id: str, status: str):
        with self.db:
            self.db.execute("UPDATE proposals SET status=? WHERE id=?", (status, proposal_id))

    def bind_preview(self, proposal_id: str, owner: int, chat_id: int, message_id: int):
        self.proposal(proposal_id, owner)
        with self.db:
            self.db.execute(
                "UPDATE proposals SET chat_id=?,message_id=?,status='pending' "
                "WHERE id=? AND status IN ('draft','pending')",
                (chat_id, message_id, proposal_id),
            )

    def pending(self, owner: int) -> list[dict]:
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM proposals WHERE owner=? AND status IN ('draft','pending') "
                "AND expires>? ORDER BY created LIMIT 20",
                (owner, time.time()),
            )
        ]

    def add_material(self, material_id: str, owner: int, name: str, body: str):
        with self.db:
            self.db.execute(
                "INSERT INTO materials VALUES (?,?,?,?,?)",
                (material_id, owner, name, body, time.time()),
            )

    def material(self, material_id: str, owner: int) -> dict:
        row = self.db.execute(
            "SELECT * FROM materials WHERE id=? AND owner=?", (material_id, owner)
        ).fetchone()
        if row is None:
            raise AgentError("Материал не найден.")
        return dict(row)

    def memory(self, owner: int) -> tuple[str, list]:
        row = self.db.execute("SELECT * FROM conversations WHERE owner=?", (owner,)).fetchone()
        return (row["summary"], json.loads(row["turns"])) if row else ("", [])

    def save_memory(self, owner: int, summary: str, turns: list):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO conversations VALUES (?,?,?)",
                (owner, summary, json.dumps(turns, ensure_ascii=False)),
            )

    def begin_request(self, rid: str, owner: int, text: str, material_id: str | None):
        with self.db:
            self.db.execute(
                "INSERT INTO requests VALUES (?,?,?,?,?,?,?)",
                (rid, owner, text, material_id, "running", None, time.time()),
            )

    def finish_request(self, rid: str, status: str, output: str):
        with self.db:
            self.db.execute(
                "UPDATE requests SET status=?,output=? WHERE id=?", (status, output, rid)
            )
