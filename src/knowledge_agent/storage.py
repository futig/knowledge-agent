"""Domain data and owner→thread routing. Dialogue state belongs to LangGraph."""

import json
import sqlite3
import time
import uuid
from pathlib import Path

from .models import AgentError

MAX_PREFERENCES = 30
MAX_PREFERENCE_CHARS = 500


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
        CREATE TABLE IF NOT EXISTS sessions (
          owner INTEGER PRIMARY KEY, thread_id TEXT NOT NULL UNIQUE
        );
        CREATE TABLE IF NOT EXISTS renames (
          proposal_id TEXT PRIMARY KEY, owner INTEGER NOT NULL, package TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS preferences (
          id INTEGER PRIMARY KEY AUTOINCREMENT, owner INTEGER NOT NULL,
          text TEXT NOT NULL, created REAL NOT NULL
        );
        CREATE TABLE IF NOT EXISTS memory_proposals (
          id TEXT PRIMARY KEY, owner INTEGER NOT NULL, request_id TEXT NOT NULL,
          text TEXT NOT NULL, rationale TEXT NOT NULL, action TEXT NOT NULL DEFAULT 'add',
          preference_id INTEGER, status TEXT NOT NULL DEFAULT 'pending',
          created REAL NOT NULL, chat_id INTEGER, message_id INTEGER
        );
        PRAGMA user_version=6;
        """)
        columns = {
            row[1] for row in self.db.execute("PRAGMA table_info(memory_proposals)").fetchall()
        }
        if "action" not in columns:
            with self.db:
                self.db.execute(
                    "ALTER TABLE memory_proposals ADD COLUMN action TEXT NOT NULL DEFAULT 'add'"
                )
        if "preference_id" not in columns:
            with self.db:
                self.db.execute("ALTER TABLE memory_proposals ADD COLUMN preference_id INTEGER")

    def close(self):
        self.db.close()

    def session(self, owner: int) -> str:
        row = self.db.execute("SELECT thread_id FROM sessions WHERE owner=?", (owner,)).fetchone()
        if row:
            return row[0]
        # Pre-HITL proposals have no suspended graph to resume: require a fresh proposal.
        with self.db:
            self.db.execute(
                "UPDATE proposals SET status='rejected' WHERE owner=? "
                "AND status IN ('draft','pending')",
                (owner,),
            )
            thread_id = f"telegram:{owner}:{uuid.uuid4().hex}"
            self.db.execute("INSERT INTO sessions VALUES (?,?)", (owner, thread_id))
        return thread_id

    def new_session(self, owner: int) -> str:
        thread_id = f"telegram:{owner}:{uuid.uuid4().hex}"
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO sessions VALUES (?,?)", (owner, thread_id))
        return thread_id

    def legacy_memory(self, owner: int) -> tuple[str, list]:
        exists = self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversations'"
        ).fetchone()
        if not exists:
            return "", []
        row = self.db.execute("SELECT * FROM conversations WHERE owner=?", (owner,)).fetchone()
        return (row["summary"], json.loads(row["turns"])) if row else ("", [])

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

    def unbind_preview(self, proposal_id: str):
        """Invalidate old diff buttons while a revised draft is being prepared."""
        with self.db:
            self.db.execute(
                "UPDATE proposals SET chat_id=NULL,message_id=NULL WHERE id=?",
                (proposal_id,),
            )

    def revise_proposal(self, proposal_id: str, after_text: str, after_hash: str, expires: float):
        with self.db:
            self.db.execute(
                "UPDATE proposals SET after_text=?,after_hash=?,expires=? WHERE id=?",
                (after_text, after_hash, expires, proposal_id),
            )

    def pending(self, owner: int) -> list[dict]:
        """Domain inventory for cancellation/migration; UI uses the graph's active interrupt."""
        return [
            dict(r)
            for r in self.db.execute(
                "SELECT * FROM proposals WHERE owner=? AND status IN ('draft','pending') "
                "ORDER BY created",
                (owner,),
            )
        ]

    def save_rename(self, proposal_id: str, owner: int, package: dict):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO renames (proposal_id, owner, package) VALUES (?,?,?)",
                (proposal_id, owner, json.dumps(package, ensure_ascii=False)),
            )

    def rename_package(self, proposal_id: str, owner: int) -> dict:
        row = self.db.execute(
            "SELECT package FROM renames WHERE proposal_id=? AND owner=?",
            (proposal_id, owner),
        ).fetchone()
        if row is None:
            raise AgentError("Пакет переименования не найден.")
        return json.loads(row["package"])

    def add_preference(self, owner: int, text: str) -> dict:
        created = time.time()
        with self.db:
            cursor = self.db.execute(
                "INSERT INTO preferences (owner, text, created) VALUES (?,?,?)",
                (owner, text, created),
            )
            pref_id = cursor.lastrowid
        return {"id": pref_id, "text": text, "created": created}

    def preferences(self, owner: int) -> list[dict]:
        return [
            dict(row)
            for row in self.db.execute(
                "SELECT id, text, created FROM preferences WHERE owner=? ORDER BY id",
                (owner,),
            )
        ]

    def preference(self, owner: int, pref_id: int) -> dict:
        row = self.db.execute(
            "SELECT id, text, created FROM preferences WHERE id=? AND owner=?",
            (pref_id, owner),
        ).fetchone()
        if row is None:
            raise AgentError("Предпочтение не найдено.")
        return dict(row)

    def delete_preference(self, owner: int, pref_id: int) -> dict:
        row = self.db.execute(
            "SELECT id, text, created FROM preferences WHERE id=? AND owner=?",
            (pref_id, owner),
        ).fetchone()
        if row is None:
            raise AgentError("Предпочтение не найдено.")
        with self.db:
            self.db.execute("DELETE FROM preferences WHERE id=? AND owner=?", (pref_id, owner))
        return dict(row)

    def insert_memory_proposal(self, item: dict) -> dict:
        keys = list(item)
        with self.db:
            self.db.execute(
                f"INSERT INTO memory_proposals ({','.join(keys)}) "
                f"VALUES ({','.join('?' for _ in keys)})",
                [item[key] for key in keys],
            )
        return item

    def memory_proposal(self, proposal_id: str, owner: int) -> dict:
        row = self.db.execute(
            "SELECT * FROM memory_proposals WHERE id=? AND owner=?",
            (proposal_id, owner),
        ).fetchone()
        if row is None:
            raise AgentError("Предложение памяти не найдено.")
        return dict(row)

    def pending_memory_proposals(self, owner: int, request_id: str | None = None) -> list[dict]:
        if request_id is None:
            rows = self.db.execute(
                "SELECT * FROM memory_proposals WHERE owner=? AND status='pending' "
                "ORDER BY created",
                (owner,),
            ).fetchall()
        else:
            rows = self.db.execute(
                "SELECT * FROM memory_proposals WHERE owner=? AND status='pending' "
                "AND request_id=? ORDER BY created",
                (owner, request_id),
            ).fetchall()
        return [dict(row) for row in rows]

    def bind_memory_preview(
        self, proposal_id: str, owner: int, chat_id: int, message_id: int
    ) -> None:
        self.memory_proposal(proposal_id, owner)
        with self.db:
            self.db.execute(
                "UPDATE memory_proposals SET chat_id=?, message_id=? "
                "WHERE id=? AND owner=? AND status='pending'",
                (chat_id, message_id, proposal_id, owner),
            )

    def update_memory_status(self, proposal_id: str, owner: int, status: str) -> None:
        with self.db:
            self.db.execute(
                "UPDATE memory_proposals SET status=? WHERE id=? AND owner=?",
                (status, proposal_id, owner),
            )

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
