import json
import os
import sqlite3
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

from adaptive.request_limits import RequestDeadlineExceeded, current_deadline, remaining_request_seconds
from typing import Any, Dict, Iterable, List, Optional, Sequence

from adaptive.chunking import split_sections
from adaptive.contracts import AuthorizationScope, PageDocument, SyncJob


_SQLITE_BUSY_MS = 5000


def connect(path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_MS}")
    return conn


class _Snapshot:
    """Rows copied while the connection lock is held, so another thread cannot invalidate the cursor."""

    def __init__(self, rows, rowcount: int, lastrowid):
        self._rows = rows
        self._index = 0
        self.rowcount = rowcount
        self.lastrowid = lastrowid

    def fetchone(self):
        if self._index >= len(self._rows):
            return None
        row = self._rows[self._index]
        self._index += 1
        return row

    def fetchall(self):
        rows = self._rows[self._index :]
        self._index = len(self._rows)
        return rows


class _LockedConnection:
    """Serializes statements. Multi-statement transactions hold the same lock."""

    def __init__(self, raw: sqlite3.Connection, lock: threading.RLock):
        self._raw = raw
        self._lock = lock

    def execute(self, *args, **kwargs):
        deadline = current_deadline()
        if deadline is None:
            with self._lock:
                return self._snapshot(*args, **kwargs)
        if not self._lock.acquire(timeout=remaining_request_seconds()):
            raise RequestDeadlineExceeded("Search deadline exceeded waiting for SQLite")
        try:
            # sqlite3's progress callback is per connection, so install and clear it
            # while holding the same lock used by every operation on this connection.
            busy_ms = int(remaining_request_seconds(_SQLITE_BUSY_MS / 1000) * 1000)
            if busy_ms < _SQLITE_BUSY_MS:
                self._raw.execute(f"PRAGMA busy_timeout={busy_ms}")
            self._raw.set_progress_handler(lambda: time.monotonic() >= deadline, 2000)
            try:
                return self._snapshot(*args, **kwargs)
            except sqlite3.Error:
                remaining_request_seconds()
                raise
            finally:
                self._raw.set_progress_handler(None, 0)
                if busy_ms < _SQLITE_BUSY_MS:
                    self._raw.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_MS}")
        finally:
            self._lock.release()

    def _snapshot(self, *args, **kwargs):
        cursor = self._raw.execute(*args, **kwargs)
        rowcount, lastrowid = cursor.rowcount, cursor.lastrowid
        return _Snapshot(cursor.fetchall(), rowcount, lastrowid)

    def executemany(self, *args, **kwargs):
        with self._lock:
            cursor = self._raw.executemany(*args, **kwargs)
            return _Snapshot([], cursor.rowcount, cursor.lastrowid)

    def executescript(self, *args, **kwargs):
        with self._lock:
            return self._raw.executescript(*args, **kwargs)

    def close(self):
        with self._lock:
            return self._raw.close()


class StateStore:
    def __init__(self, path: str):
        self.path = path
        self._lock = threading.RLock()
        self._raw = connect(path)
        self.conn = _LockedConnection(self._raw, self._lock)
        self._search_reader: ContextVar[Optional[_LockedConnection]] = ContextVar("sqlite_search_reader", default=None)
        self._init()

    @contextmanager
    def search_reads(self):
        # One WAL reader per search keeps retrieval off the publication lock.
        # Autocommit gives each statement a fresh view of committed revisions.
        if self.path == ":memory:" or self._search_reader.get() is not None:
            yield
            return
        remaining_request_seconds()
        uri = Path(self.path).resolve().as_uri() + "?mode=ro"
        raw = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=_SQLITE_BUSY_MS / 1000)
        raw.row_factory = sqlite3.Row
        reader = _LockedConnection(raw, threading.RLock())
        token = self._search_reader.set(reader)
        try:
            yield
        finally:
            self._search_reader.reset(token)
            reader.close()

    @property
    def _read_conn(self) -> _LockedConnection:
        return self._search_reader.get() or self.conn

    def close(self) -> None:
        self.conn.close()

    def _init(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS source_keys (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                external_id TEXT NOT NULL,
                UNIQUE (source, external_id)
            );
            CREATE TABLE IF NOT EXISTS scopes (
                scope_ref TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                acl_version TEXT NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS sync_jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                page_id INTEGER NOT NULL,
                event TEXT NOT NULL,
                generation INTEGER NOT NULL,
                status TEXT NOT NULL,
                lease_owner TEXT,
                lease_until REAL,
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 5,
                next_attempt_at REAL NOT NULL,
                last_error TEXT,
                payload_json TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_jobs_status ON sync_jobs(status, next_attempt_at);
            CREATE TABLE IF NOT EXISTS page_state (
                page_id INTEGER PRIMARY KEY,
                source_updated_at TEXT,
                content_hash TEXT,
                metadata_hash TEXT,
                active_revision TEXT,
                chunk_schema_version TEXT,
                embedding_model_id TEXT,
                status TEXT NOT NULL,
                generation INTEGER NOT NULL DEFAULT 0,
                book_id INTEGER,
                book_name TEXT,
                chapter_name TEXT,
                shelf_names TEXT,
                title TEXT,
                url TEXT,
                tags_str TEXT,
                error TEXT,
                updated_at REAL
            );
            CREATE TABLE IF NOT EXISTS revisions (
                revision_id TEXT PRIMARY KEY,
                page_id INTEGER NOT NULL,
                state TEXT NOT NULL,
                generation INTEGER NOT NULL,
                content_hash TEXT,
                metadata_hash TEXT,
                page_json TEXT,
                chunk_schema_version TEXT,
                embedding_model_id TEXT,
                updated_at REAL
            );
            CREATE TABLE IF NOT EXISTS parent_records (
                parent_id TEXT PRIMARY KEY,
                page_id INTEGER NOT NULL,
                revision_id TEXT NOT NULL,
                heading TEXT,
                body TEXT,
                ordinal INTEGER
            );
            CREATE TABLE IF NOT EXISTS chunk_records (
                chunk_id TEXT PRIMARY KEY,
                page_id INTEGER NOT NULL,
                revision_id TEXT NOT NULL,
                parent_id TEXT,
                heading TEXT,
                body TEXT,
                embed_text TEXT,
                ordinal INTEGER
            );
            CREATE TABLE IF NOT EXISTS catalog_pages (
                page_id INTEGER PRIMARY KEY,
                title TEXT,
                url TEXT,
                book_id INTEGER,
                book_name TEXT,
                chapter_id INTEGER,
                chapter_name TEXT,
                shelf_names TEXT,
                tags_str TEXT,
                revision_id TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_catalog_book_sort ON catalog_pages(book_name, title);
            CREATE INDEX IF NOT EXISTS idx_catalog_book_id ON catalog_pages(book_id);
            CREATE INDEX IF NOT EXISTS idx_page_state_published ON page_state(status, page_id);
            CREATE TABLE IF NOT EXISTS vector_gc (
                chunk_id TEXT PRIMARY KEY,
                revision_id TEXT
            );
            CREATE TABLE IF NOT EXISTS shadow_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                query_fp TEXT,
                legacy_pages TEXT,
                adaptive_pages TEXT,
                latency_ms REAL
            );
            CREATE TABLE IF NOT EXISTS usage_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                purpose TEXT,
                provider TEXT,
                model TEXT,
                prompt_tokens_est INTEGER,
                completion_tokens_est INTEGER,
                prompt_tokens_actual INTEGER,
                completion_tokens_actual INTEGER,
                latency_ms REAL
            );
            CREATE TABLE IF NOT EXISTS assistant_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                user_id TEXT,
                query TEXT,
                answer TEXT,
                provider TEXT,
                model TEXT,
                reasoning_effort TEXT,
                input_tokens INTEGER,
                output_tokens INTEGER,
                input_usd_per_mtok REAL,
                output_usd_per_mtok REAL,
                cost_usd REAL,
                evidence_json TEXT
            );
            CREATE TABLE IF NOT EXISTS failed_questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at REAL NOT NULL,
                code TEXT NOT NULL,
                user_id TEXT NOT NULL,
                query TEXT NOT NULL,
                status INTEGER NOT NULL,
                reason TEXT NOT NULL,
                detail TEXT NOT NULL,
                seconds REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS service_flags (
                name TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(assistant_turns)").fetchall()}
        if "evidence_json" not in columns:
            self.conn.execute("ALTER TABLE assistant_turns ADD COLUMN evidence_json TEXT")
        self.conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                page_id UNINDEXED,
                revision_id UNINDEXED,
                body,
                tokenize = "unicode61 remove_diacritics 2"
            )
            """
        )

        with self.transaction():
            revision_columns = {row["name"] for row in self.conn.execute("PRAGMA table_info(revisions)").fetchall()}
            for column in ("chunk_schema_version", "embedding_model_id"):
                if column not in revision_columns:
                    self.conn.execute(f"ALTER TABLE revisions ADD COLUMN {column} TEXT")

        self._init_page_metadata_search()

    def _init_page_metadata_search(self) -> None:
        with self.transaction():
            existing = self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE name = 'page_metadata_fts'"
            ).fetchone()
            if existing:
                return
            self.conn.execute("""
                CREATE VIRTUAL TABLE page_metadata_fts USING fts5(
                    title, book_name, chapter_name, shelf_names,
                    tokenize = "unicode61 remove_diacritics 2"
                )
            """)
            self.conn.execute("""
                INSERT INTO page_metadata_fts(rowid, title, book_name, chapter_name, shelf_names)
                SELECT page_id, title, book_name, chapter_name, shelf_names FROM page_state
                WHERE status = 'published'
            """)
            self.conn.execute("""
                CREATE TRIGGER page_metadata_insert AFTER INSERT ON page_state
                WHEN new.status = 'published' BEGIN
                    INSERT INTO page_metadata_fts(rowid, title, book_name, chapter_name, shelf_names)
                    VALUES (new.page_id, new.title, new.book_name, new.chapter_name, new.shelf_names);
                END
            """)
            self.conn.execute("""
                CREATE TRIGGER page_metadata_update
                AFTER UPDATE OF status, title, book_name, chapter_name, shelf_names ON page_state BEGIN
                    DELETE FROM page_metadata_fts WHERE rowid = old.page_id;
                    INSERT INTO page_metadata_fts(rowid, title, book_name, chapter_name, shelf_names)
                    SELECT new.page_id, new.title, new.book_name, new.chapter_name, new.shelf_names
                    WHERE new.status = 'published';
                END
            """)
            self.conn.execute("""
                CREATE TRIGGER page_metadata_delete AFTER DELETE ON page_state BEGIN
                    DELETE FROM page_metadata_fts WHERE rowid = old.page_id;
                END
            """)

    def metadata_page_ids(
        self, match: str, limit: int, allowed: Optional[Sequence[int]], *, bookstack_only: bool = False,
    ) -> List[int]:
        if not match or limit <= 0 or allowed == []:
            return []
        filters = ["page_metadata_fts MATCH ?"]
        params: List[Any] = [match]
        if bookstack_only:
            filters.append("rowid > 0")
        if allowed is not None:
            # Keep FTS MATCH as the driving scan. A bare rowid IN lets SQLite
            # choose repeated virtual-table lookups, one for each allowed page.
            filters.append("CAST(rowid AS INTEGER) IN (SELECT value FROM json_each(?))")
            params.append(json.dumps(list(allowed)))
        rows = self._read_conn.execute(
            f"""
            SELECT rowid AS page_id FROM page_metadata_fts
            WHERE {" AND ".join(filters)}
            ORDER BY bm25(page_metadata_fts, 4.0, 2.0, 2.0, 1.0), rowid
            LIMIT ?
            """,
            [*params, limit],
        ).fetchall()
        return [int(row["page_id"]) for row in rows]

    def first_chunk_id(self, page_id: int, revision_id: str) -> Optional[str]:
        row = self._read_conn.execute(
            """
            SELECT chunk_id FROM chunk_records WHERE page_id = ? AND revision_id = ?
            ORDER BY ordinal LIMIT 1
            """,
            (page_id, revision_id),
        ).fetchone()
        return str(row["chunk_id"]) if row else None

    def transaction(self):
        return _Transaction(self._raw, self._lock)

    def save_scope(self, scope_ref: str, scope: AuthorizationScope) -> None:
        self.purge_expired_scopes()
        payload = scope.model_dump()
        self.conn.execute(
            """
            INSERT INTO scopes(scope_ref, payload_json, fingerprint, acl_version, expires_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(scope_ref) DO UPDATE SET
                payload_json=excluded.payload_json,
                fingerprint=excluded.fingerprint,
                acl_version=excluded.acl_version,
                expires_at=excluded.expires_at
            """,
            (scope_ref, json.dumps(payload), scope.fingerprint, scope.acl_version, scope.expires_at),
        )

    def purge_expired_scopes(self, now: Optional[int] = None) -> int:
        current = int(time.time() if now is None else now)
        removed = self.conn.execute("DELETE FROM scopes WHERE expires_at <= ?", (current,))
        return int(removed.rowcount)

    def get_scope(self, scope_ref: str, now: Optional[int] = None) -> Optional[AuthorizationScope]:
        current = int(time.time() if now is None else now)
        row = self.conn.execute("SELECT payload_json, expires_at FROM scopes WHERE scope_ref = ?", (scope_ref,)).fetchone()
        if row is None:
            return None
        if current >= int(row["expires_at"]):
            self.conn.execute("DELETE FROM scopes WHERE scope_ref = ?", (scope_ref,))
            return None
        return AuthorizationScope.model_validate(json.loads(row["payload_json"]))

    def enqueue(self, page_id: int, event: str, payload: Optional[dict] = None, max_attempts: int = 5) -> int:
        now = time.time()
        with self.transaction():
            current = self.conn.execute("SELECT COALESCE(MAX(generation), 0) AS gen FROM sync_jobs WHERE page_id = ?", (page_id,)).fetchone()
            state = self.conn.execute("SELECT generation FROM page_state WHERE page_id = ?", (page_id,)).fetchone()
            generation = max(int(current["gen"] if current else 0), int(state["generation"] if state else 0)) + 1
            related_events = ("page_upsert", "page_delete") if event in {"page_upsert", "page_delete"} else (event, event)
            self.conn.execute(
                """
                UPDATE sync_jobs SET status = 'superseded', updated_at = ?
                WHERE page_id = ? AND status = 'queued' AND event IN (?, ?)
                """,
                (now, page_id, *related_events),
            )
            cursor = self.conn.execute(
                """
                INSERT INTO sync_jobs(
                    page_id, event, generation, status, attempts, max_attempts,
                    next_attempt_at, payload_json, created_at, updated_at
                ) VALUES (?, ?, ?, 'queued', 0, ?, ?, ?, ?, ?)
                """,
                (page_id, event, generation, max_attempts, now, json.dumps(payload or {}), now, now),
            )
            return int(cursor.lastrowid)

    def release_expired_leases(self, now: Optional[float] = None) -> int:
        current = time.time() if now is None else now
        with self.transaction():
            rows = self.conn.execute(
                "SELECT id, attempts, max_attempts FROM sync_jobs WHERE status = 'leased' AND lease_until IS NOT NULL AND lease_until < ?",
                (current,),
            ).fetchall()
            dead = 0
            for row in rows:
                attempts = int(row["attempts"]) + 1
                if attempts >= int(row["max_attempts"]):
                    self.conn.execute(
                        "UPDATE sync_jobs SET status = 'dead', attempts = ?, last_error = ?, updated_at = ? WHERE id = ?",
                        (attempts, "lease expired", current, row["id"]),
                    )
                    dead += 1
                else:
                    self.conn.execute(
                        """
                        UPDATE sync_jobs
                        SET status = 'queued', attempts = ?, lease_owner = NULL, lease_until = NULL,
                            next_attempt_at = ?, last_error = ?, updated_at = ?
                        WHERE id = ?
                        """,
                        (attempts, current, "lease expired", current, row["id"]),
                    )
            return dead

    def lease_next(self, owner: str, lease_seconds: int, now: Optional[float] = None) -> Optional[SyncJob]:
        current = time.time() if now is None else now
        self.release_expired_leases(current)
        with self.transaction():
            row = self.conn.execute(
                """
                SELECT * FROM sync_jobs
                WHERE status = 'queued' AND next_attempt_at <= ?
                ORDER BY generation ASC, id ASC
                LIMIT 1
                """,
                (current,),
            ).fetchone()
            if row is None:
                return None
            updated = self.conn.execute(
                """
                UPDATE sync_jobs
                SET status = 'leased', lease_owner = ?, lease_until = ?, updated_at = ?
                WHERE id = ? AND status = 'queued'
                """,
                (owner, current + lease_seconds, current, row["id"]),
            )
            if updated.rowcount != 1:
                return None
        return self._job(row)

    def complete_job(self, job_id: int) -> None:
        now = time.time()
        self.conn.execute(
            "UPDATE sync_jobs SET status = 'done', lease_owner = NULL, lease_until = NULL, updated_at = ? WHERE id = ?",
            (now, job_id),
        )

    def fail_job(self, job_id: int, error: str, backoff_s: float = 2.0) -> None:
        now = time.time()
        row = self.conn.execute("SELECT attempts, max_attempts FROM sync_jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            return
        attempts = int(row["attempts"]) + 1
        status = "dead" if attempts >= int(row["max_attempts"]) else "queued"
        self.conn.execute(
            """
            UPDATE sync_jobs
            SET status = ?, attempts = ?, last_error = ?, next_attempt_at = ?,
                lease_owner = NULL, lease_until = NULL, updated_at = ?
            WHERE id = ?
            """,
            (status, attempts, error[:500], now + backoff_s * attempts, now, job_id),
        )

    def retry_dead(self, job_id: int) -> bool:
        now = time.time()
        updated = self.conn.execute(
            """
            UPDATE sync_jobs
            SET status = 'queued', attempts = 0, next_attempt_at = ?, last_error = NULL, updated_at = ?
            WHERE id = ? AND status = 'dead'
            """,
            (now, now, job_id),
        )
        return updated.rowcount == 1

    def set_flag(self, name: str, value: str) -> None:
        with self.transaction():
            self.conn.execute(
                "INSERT OR REPLACE INTO service_flags(name, value, updated_at) VALUES (?, ?, ?)",
                (name, str(value), time.time()),
            )

    def get_flag(self, name: str) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM service_flags WHERE name = ?", (name,)).fetchone()
        return str(row["value"]) if row else None

    def job_counts(self) -> Dict[str, int]:
        rows = self.conn.execute("SELECT status, COUNT(*) AS n FROM sync_jobs GROUP BY status").fetchall()
        counts = {row["status"]: int(row["n"]) for row in rows}
        for name in ("queued", "leased", "done", "dead", "superseded"):
            counts.setdefault(name, 0)
        return counts

    def get_page_state(self, page_id: int) -> Optional[sqlite3.Row]:
        return self._read_conn.execute("SELECT * FROM page_state WHERE page_id = ?", (page_id,)).fetchone()

    def get_page_states(self, page_ids: Iterable[int]) -> Dict[int, sqlite3.Row]:
        ids = sorted(set(page_ids))
        if not ids:
            return {}
        rows = self._read_conn.execute(
            "SELECT * FROM page_state WHERE page_id IN (SELECT value FROM json_each(?))",
            (json.dumps(ids),),
        ).fetchall()
        return {int(row["page_id"]): row for row in rows}

    def active_revision_map(self) -> Dict[int, str]:
        rows = self._read_conn.execute(
            "SELECT page_id, active_revision FROM page_state WHERE status = 'published' AND active_revision IS NOT NULL"
        ).fetchall()
        return {int(row["page_id"]): str(row["active_revision"]) for row in rows}

    def published_snapshots(self, page_ids: Iterable[int], *, include_pending: bool = False) -> Dict[int, sqlite3.Row]:
        pending = "" if include_pending else """
                  AND NOT EXISTS (
                      SELECT 1 FROM sync_jobs j
                      WHERE j.page_id = p.page_id AND j.generation > p.generation
                        AND j.event IN ('page_upsert', 'page_delete') AND j.status != 'superseded'
                  )"""
        return {
            int(row["page_id"]): row for row in self._read_conn.execute(
                f"""
                SELECT p.page_id, p.active_revision, r.page_json
                FROM page_state p
                JOIN revisions r ON r.revision_id = p.active_revision AND r.page_id = p.page_id
                WHERE p.status = 'published'
                  AND p.page_id IN (SELECT value FROM json_each(?)){pending}
                """,
                (json.dumps([int(page_id) for page_id in page_ids]),),
            ).fetchall()
        }

    def container_page_ids(self, *, book_id: Optional[int] = None, chapter_id: Optional[int] = None) -> List[int]:
        """Indexed pages that the store places in a book or chapter."""
        if chapter_id:
            rows = self.conn.execute("SELECT page_id FROM catalog_pages WHERE chapter_id = ?", (int(chapter_id),)).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT page_id FROM page_state WHERE book_id = ? AND status != 'tombstone'
                UNION SELECT page_id FROM catalog_pages WHERE book_id = ?
                """,
                (int(book_id or 0), int(book_id or 0)),
            ).fetchall()
        return sorted({int(row["page_id"]) for row in rows if int(row["page_id"]) > 0})

    def list_page_ids(self, *, bookstack_only: bool = False) -> List[int]:
        source_filter = " AND page_id > 0" if bookstack_only else ""
        rows = self.conn.execute(
            "SELECT page_id FROM page_state WHERE status != 'tombstone'" + source_filter
        ).fetchall()
        return [int(row["page_id"]) for row in rows]

    def published_page_titles(
        self, allowed: Optional[Sequence[int]], *, bookstack_only: bool = False,
    ) -> List[tuple[int, str]]:
        if allowed == []:
            return []
        filters = ["status = 'published'", "active_revision IS NOT NULL", "title IS NOT NULL"]
        params = []
        if bookstack_only:
            filters.append("page_id > 0")
        if allowed is not None:
            filters.append("page_id IN (SELECT value FROM json_each(?))")
            params.append(json.dumps(list(allowed)))
        rows = self._read_conn.execute(
            f"SELECT page_id, title FROM page_state WHERE {' AND '.join(filters)}", params,
        ).fetchall()
        return [(int(row["page_id"]), str(row["title"])) for row in rows]

    def allocate_source_id(self, source: str, external_id: str) -> int:
        with self.transaction():
            existing = self.source_page_id(source, external_id)
            if existing is not None:
                return existing
            row = self.conn.execute(
                "INSERT INTO source_keys(source, external_id) VALUES (?, ?)", (source, external_id)
            )
            return -int(row.lastrowid)

    def source_page_id(self, source: str, external_id: str) -> Optional[int]:
        row = self.conn.execute(
            "SELECT id FROM source_keys WHERE source = ? AND external_id = ?", (source, external_id)
        ).fetchone()
        return -int(row["id"]) if row else None

    def source_document(self, page_id: int) -> Optional[dict]:
        row = self.conn.execute(
            "SELECT source, external_id FROM source_keys WHERE id = ? AND external_id != ''", (-page_id,)
        ).fetchone()
        return {"source": row["source"], "document_id": row["external_id"]} if row else None

    def stage_revision(
        self,
        *,
        revision_id: str,
        page: Any,
        parents: Sequence[Any],
        children: Sequence[Any],
        content_hash: str,
        metadata_hash: str,
        generation: int,
        schema_version: str,
        model_id: str,
    ) -> None:
        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO revisions(
                    revision_id, page_id, state, generation, content_hash, metadata_hash, page_json,
                    chunk_schema_version, embedding_model_id, updated_at
                ) VALUES (?, ?, 'prepared', ?, ?, ?, ?, ?, ?, ?)
                """,
                (revision_id, page.page_id, generation, content_hash, metadata_hash, page.model_dump_json(),
                 schema_version, model_id, time.time()),
            )
            self.conn.executemany(
                "INSERT INTO parent_records(parent_id, page_id, revision_id, heading, body, ordinal) VALUES (?, ?, ?, ?, ?, ?)",
                [(item.parent_id, page.page_id, revision_id, item.heading, item.text, item.ordinal) for item in parents],
            )
            self.conn.executemany(
                """
                INSERT INTO chunk_records(chunk_id, page_id, revision_id, parent_id, heading, body, embed_text, ordinal)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (item.chunk_id, page.page_id, revision_id, item.parent_id, item.heading, item.text, item.embed_text, item.ordinal)
                    for item in children
                ],
            )

    def write_fts(self, revision_id: str) -> None:
        rows = self.conn.execute(
            "SELECT chunk_id, page_id, revision_id, heading, body FROM chunk_records WHERE revision_id = ?",
            (revision_id,),
        ).fetchall()
        with self.transaction():
            self.conn.executemany(
                "INSERT INTO chunks_fts(chunk_id, page_id, revision_id, body) VALUES (?, ?, ?, ?)",
                [
                    (row["chunk_id"], str(row["page_id"]), row["revision_id"], f"{row['heading']}\n{row['body']}")
                    for row in rows
                ],
            )

    def mark_revision(self, revision_id: str, state: str) -> None:
        self.conn.execute(
            "UPDATE revisions SET state = ?, updated_at = ? WHERE revision_id = ?",
            (state, time.time(), revision_id),
        )

    def discard_revision(self, revision_id: str) -> List[str]:
        rows = self.conn.execute("SELECT chunk_id FROM chunk_records WHERE revision_id = ?", (revision_id,)).fetchall()
        ids = [row["chunk_id"] for row in rows]
        with self.transaction():
            self.conn.execute("DELETE FROM chunks_fts WHERE revision_id = ?", (revision_id,))
            self.conn.execute("DELETE FROM chunk_records WHERE revision_id = ?", (revision_id,))
            self.conn.execute("DELETE FROM parent_records WHERE revision_id = ?", (revision_id,))
            self.conn.execute(
                "UPDATE revisions SET state = 'failed', updated_at = ? WHERE revision_id = ?",
                (time.time(), revision_id),
            )
        return ids

    def publish(self, page: Any, revision_id: str, content_hash: str, metadata_hash: str, generation: int, schema_version: str, model_id: str, *, recovering: bool = False) -> Optional[List[str]]:
        now = time.time()
        with self.transaction():
            state = self.conn.execute("SELECT generation, status FROM page_state WHERE page_id = ?", (page.page_id,)).fetchone()
            if state and int(state["generation"]) > generation:
                return None
            if state and state["status"] == "tombstone" and int(state["generation"]) >= generation:
                return None
            if recovering:
                if state and int(state["generation"]) >= generation:
                    return None
                revision = self.conn.execute(
                    "SELECT state FROM revisions WHERE revision_id = ?", (revision_id,)
                ).fetchone()
                if not revision or revision["state"] != "indexed":
                    return None
            retired_revisions = (page.page_id, revision_id, generation)
            old_rows = self.conn.execute(
                """
                SELECT chunk_id, revision_id FROM chunk_records
                WHERE revision_id IN (
                    SELECT revision_id FROM revisions WHERE page_id = ? AND revision_id != ? AND generation <= ?
                )
                """,
                retired_revisions,
            ).fetchall()
            old_ids = [row["chunk_id"] for row in old_rows]
            if old_ids:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO vector_gc(chunk_id, revision_id) VALUES (?, ?)",
                    [(row["chunk_id"], row["revision_id"]) for row in old_rows],
                )
            shelf_json = json.dumps(page.shelf_names)
            self.conn.execute(
                """
                INSERT INTO page_state(
                    page_id, source_updated_at, content_hash, metadata_hash, active_revision,
                    chunk_schema_version, embedding_model_id, status, generation, book_id, book_name,
                    chapter_name, shelf_names, title, url, tags_str, error, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'published', ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                ON CONFLICT(page_id) DO UPDATE SET
                    source_updated_at=excluded.source_updated_at,
                    content_hash=excluded.content_hash,
                    metadata_hash=excluded.metadata_hash,
                    active_revision=excluded.active_revision,
                    chunk_schema_version=excluded.chunk_schema_version,
                    embedding_model_id=excluded.embedding_model_id,
                    status='published',
                    generation=excluded.generation,
                    book_id=excluded.book_id,
                    book_name=excluded.book_name,
                    chapter_name=excluded.chapter_name,
                    shelf_names=excluded.shelf_names,
                    title=excluded.title,
                    url=excluded.url,
                    tags_str=excluded.tags_str,
                    error=NULL,
                    updated_at=excluded.updated_at
                """,
                (
                    page.page_id,
                    page.updated_at,
                    content_hash,
                    metadata_hash,
                    revision_id,
                    schema_version,
                    model_id,
                    generation,
                    page.book_id,
                    page.book_name,
                    page.chapter_name,
                    shelf_json,
                    page.name,
                    page.url,
                    page.tags_str,
                    now,
                ),
            )
            self.conn.execute(
                """
                INSERT INTO catalog_pages(page_id, title, url, book_id, book_name, chapter_id, chapter_name, shelf_names, tags_str, revision_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(page_id) DO UPDATE SET
                    title=excluded.title, url=excluded.url, book_id=excluded.book_id, book_name=excluded.book_name,
                    chapter_id=excluded.chapter_id, chapter_name=excluded.chapter_name, shelf_names=excluded.shelf_names,
                    tags_str=excluded.tags_str, revision_id=excluded.revision_id
                """,
                (
                    page.page_id,
                    page.name,
                    page.url,
                    page.book_id,
                    page.book_name,
                    page.chapter_id,
                    page.chapter_name,
                    shelf_json,
                    page.tags_str,
                    revision_id,
                ),
            )
            self.conn.execute("UPDATE revisions SET state = 'published', updated_at = ? WHERE revision_id = ?", (now, revision_id))
            self.conn.execute(
                """
                UPDATE revisions SET state = 'retired', updated_at = ?
                WHERE page_id = ? AND revision_id != ? AND generation <= ?
                  AND state IN ('prepared', 'indexed', 'published')
                """,
                (now, *retired_revisions),
            )
            for table in ("chunks_fts", "chunk_records", "parent_records"):
                self.conn.execute(
                    f"""
                    DELETE FROM {table} WHERE revision_id IN (
                        SELECT revision_id FROM revisions
                        WHERE page_id = ? AND revision_id != ? AND generation <= ?
                    )
                    """,
                    retired_revisions,
                )
        return old_ids

    def advance_unchanged(self, page: PageDocument, active_revision: str, generation: int) -> bool:
        with self.transaction():
            updated = self.conn.execute(
                """
                UPDATE page_state SET generation = ?, source_updated_at = ?, updated_at = ?
                WHERE page_id = ? AND status = 'published' AND active_revision = ? AND generation <= ?
                """,
                (generation, page.updated_at, time.time(), page.page_id, active_revision, generation),
            )
            if updated.rowcount == 1:
                self._refresh_snapshot(page, active_revision)
        return updated.rowcount == 1

    def _refresh_snapshot(self, page: Any, revision_id: str) -> None:
        # The content is unchanged; keep the stored revision's metadata (book, chapter, updated_at) current
        # so live binding compares against what BookStack reports now.
        self.conn.execute(
            "UPDATE revisions SET page_json = ? WHERE revision_id = ? AND page_id = ?",
            (page.model_dump_json(), revision_id, page.page_id),
        )

    def update_metadata_only(self, page: Any, metadata_hash: str, generation: int) -> bool:
        state = self.get_page_state(page.page_id)
        if state is None or state["status"] != "published":
            return False
        if int(state["generation"]) > generation:
            return False
        shelf_json = json.dumps(page.shelf_names)
        now = time.time()
        with self.transaction():
            self.conn.execute(
                """
                UPDATE page_state
                SET metadata_hash = ?, generation = ?, book_id = ?, book_name = ?, chapter_name = ?,
                    shelf_names = ?, title = ?, url = ?, tags_str = ?, source_updated_at = ?, updated_at = ?
                WHERE page_id = ?
                """,
                (
                    metadata_hash,
                    generation,
                    page.book_id,
                    page.book_name,
                    page.chapter_name,
                    shelf_json,
                    page.name,
                    page.url,
                    page.tags_str,
                    page.updated_at,
                    now,
                    page.page_id,
                ),
            )
            if state["active_revision"]:
                self._refresh_snapshot(page, str(state["active_revision"]))
            self.conn.execute(
                """
                UPDATE catalog_pages
                SET title = ?, url = ?, book_id = ?, book_name = ?, chapter_id = ?, chapter_name = ?, shelf_names = ?, tags_str = ?
                WHERE page_id = ?
                """,
                (
                    page.name,
                    page.url,
                    page.book_id,
                    page.book_name,
                    page.chapter_id,
                    page.chapter_name,
                    shelf_json,
                    page.tags_str,
                    page.page_id,
                ),
            )
        return True

    def tombstone(self, page_id: int, generation: int) -> List[str]:
        rows = self.conn.execute("SELECT chunk_id, revision_id FROM chunk_records WHERE page_id = ?", (page_id,)).fetchall()
        ids = [row["chunk_id"] for row in rows]
        now = time.time()
        with self.transaction():
            state = self.conn.execute("SELECT generation FROM page_state WHERE page_id = ?", (page_id,)).fetchone()
            if state and int(state["generation"]) > generation:
                return []
            if ids:
                self.conn.executemany(
                    "INSERT OR REPLACE INTO vector_gc(chunk_id, revision_id) VALUES (?, ?)",
                    [(row["chunk_id"], row["revision_id"]) for row in rows],
                )
            self.conn.execute("DELETE FROM chunks_fts WHERE page_id = ?", (str(page_id),))
            self.conn.execute("DELETE FROM chunk_records WHERE page_id = ?", (page_id,))
            self.conn.execute("DELETE FROM parent_records WHERE page_id = ?", (page_id,))
            self.conn.execute("DELETE FROM catalog_pages WHERE page_id = ?", (page_id,))
            self.conn.execute(
                """
                INSERT INTO page_state(page_id, status, generation, active_revision, updated_at)
                VALUES (?, 'tombstone', ?, NULL, ?)
                ON CONFLICT(page_id) DO UPDATE SET
                    status = 'tombstone', generation = excluded.generation, active_revision = NULL, updated_at = excluded.updated_at
                """,
                (page_id, generation, now),
            )
        return ids

    def gc_ids(self) -> List[str]:
        return [row["chunk_id"] for row in self.conn.execute("SELECT chunk_id FROM vector_gc").fetchall()]

    def clear_gc(self, chunk_ids: Iterable[str]) -> None:
        ids = list(chunk_ids)
        if not ids:
            return
        self.conn.executemany("DELETE FROM vector_gc WHERE chunk_id = ?", [(item,) for item in ids])

    def incomplete_revisions(self) -> List[sqlite3.Row]:
        return self.conn.execute(
            """
            SELECT * FROM revisions WHERE state IN ('prepared', 'indexed')
            ORDER BY generation DESC, updated_at DESC, revision_id
            """
        ).fetchall()

    def lexical_search(
        self, match: str, limit: int, page_ids: Optional[Sequence[int]] = None, *, bookstack_only: bool = False,
    ) -> List[sqlite3.Row]:
        if not match or limit <= 0 or (page_ids is not None and not page_ids):
            return []
        filters = ["chunks_fts MATCH ?"]
        params: List[Any] = [match]
        if bookstack_only:
            filters.append("p.page_id > 0")
        if page_ids is not None:
            # One bound ACL set keeps the query count independent of library size.
            filters.append("p.page_id IN (SELECT value FROM json_each(?))")
            params.append(json.dumps([int(page_id) for page_id in page_ids]))
        return self._read_conn.execute(
            f"""
            SELECT chunks_fts.chunk_id AS chunk_id, chunks_fts.page_id AS page_id,
                   chunks_fts.revision_id AS revision_id, bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN page_state p
              ON p.page_id = CAST(chunks_fts.page_id AS INTEGER)
             AND p.active_revision = chunks_fts.revision_id
             AND p.status = 'published'
            WHERE {" AND ".join(filters)}
            ORDER BY score, chunks_fts.chunk_id
            LIMIT ?
            """,
            [*params, limit],
        ).fetchall()

    def relabel_book(self, book_id: int, book_name: str, shelf_names: Sequence[str]) -> int:
        shelf_json = json.dumps(list(shelf_names), ensure_ascii=False)
        with self.transaction():
            updated = self.conn.execute(
                "UPDATE page_state SET book_name = ?, shelf_names = ? WHERE book_id = ?",
                (book_name, shelf_json, book_id),
            )
            self.conn.execute(
                "UPDATE catalog_pages SET book_name = ?, shelf_names = ? WHERE book_id = ?",
                (book_name, shelf_json, book_id),
            )
        return int(updated.rowcount)

    def get_chunks(self, chunk_ids: Sequence[str]) -> Dict[str, sqlite3.Row]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self._read_conn.execute(
            f"SELECT * FROM chunk_records WHERE chunk_id IN ({placeholders})",
            list(chunk_ids),
        ).fetchall()
        return {row["chunk_id"]: row for row in rows}

    def get_parent(self, parent_id: str, revision_id: str) -> Optional[sqlite3.Row]:
        return self._read_conn.execute(
            "SELECT * FROM parent_records WHERE parent_id = ? AND revision_id = ?",
            (parent_id, revision_id),
        ).fetchone()

    def structured_visual_chunks(self, chunk_ids: Sequence[str], schema_version: str) -> set[str]:
        if not chunk_ids:
            return set()
        placeholders = ",".join("?" for _ in chunk_ids)
        rows = self._read_conn.execute(
            f"""
            SELECT c.chunk_id, c.revision_id, p.ordinal, r.page_json
            FROM chunk_records c
            JOIN parent_records p ON p.parent_id = c.parent_id AND p.revision_id = c.revision_id
            JOIN page_state s ON s.page_id = c.page_id AND s.active_revision = c.revision_id
            JOIN revisions r ON r.revision_id = c.revision_id
            WHERE c.chunk_id IN ({placeholders}) AND r.chunk_schema_version = ?
            """,
            [*chunk_ids, schema_version],
        ).fetchall()
        bounds = {}
        visuals = set()
        for row in rows:
            revision = row["revision_id"]
            if revision not in bounds:
                page = json.loads(row["page_json"] or "{}")
                markdown = page.get("text_markdown")
                start = len(split_sections(markdown)) if markdown is not None else 0
                count = len(page.get("visuals") or []) if markdown is not None else 0
                bounds[revision] = range(start, start + count)
            if row["ordinal"] in bounds[revision]:
                visuals.add(row["chunk_id"])
        return visuals

    def page_chunks(self, page_id: int, revision_id: str) -> List[sqlite3.Row]:
        return self._read_conn.execute(
            "SELECT * FROM chunk_records WHERE page_id = ? AND revision_id = ? ORDER BY ordinal",
            (page_id, revision_id),
        ).fetchall()

    def page_parents(self, page_id: int, revision_id: str) -> List[sqlite3.Row]:
        return self._read_conn.execute(
            "SELECT * FROM parent_records WHERE page_id = ? AND revision_id = ? ORDER BY ordinal",
            (page_id, revision_id),
        ).fetchall()

    def catalog_rows(self, allowed: Optional[Sequence[int]], offset: int, limit: int) -> List[sqlite3.Row]:
        if allowed is None:
            return self.conn.execute(
                "SELECT * FROM catalog_pages ORDER BY book_name, title LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        if not allowed:
            return []
        rows = []
        ids = list(allowed)
        for start in range(0, len(ids), 200):
            batch = ids[start : start + 200]
            placeholders = ",".join("?" for _ in batch)
            rows.extend(
                self.conn.execute(
                    f"SELECT * FROM catalog_pages WHERE page_id IN ({placeholders}) ORDER BY book_name, title",
                    batch,
                ).fetchall()
            )
        rows.sort(key=lambda row: (row["book_name"] or "", row["title"] or ""))
        return rows[offset : offset + limit]

    def catalog_counts(self, allowed: Optional[Sequence[int]]) -> Dict[str, Any]:
        if allowed is not None and len(allowed) == 0:
            return {"pages": 0, "books": 0, "book_pages": {}, "shelves": []}
        book_pages: Dict[str, int] = {}
        shelves = set()
        page_total = 0
        if allowed is None:
            page_total = int(self.conn.execute("SELECT COUNT(*) AS n FROM catalog_pages").fetchone()["n"])
            for row in self.conn.execute(
                """
                SELECT book_id, COALESCE(book_name, 'General Library') AS book_name, COUNT(*) AS n
                FROM catalog_pages
                GROUP BY book_id, book_name
                """
            ).fetchall():
                _remember_book(book_pages, row["book_id"], row["book_name"], row["n"])
            for row in self.conn.execute("SELECT shelf_names FROM catalog_pages").fetchall():
                shelves.update(_shelf_names(row["shelf_names"]))
            return {"pages": page_total, "books": len(book_pages), "book_pages": book_pages, "shelves": sorted(shelves)}

        ids = list(allowed)
        for start in range(0, len(ids), 200):
            batch = ids[start : start + 200]
            placeholders = ",".join("?" for _ in batch)
            page_total += int(
                self.conn.execute(
                    f"SELECT COUNT(*) AS n FROM catalog_pages WHERE page_id IN ({placeholders})",
                    batch,
                ).fetchone()["n"]
            )
            for row in self.conn.execute(
                f"""
                SELECT book_id, COALESCE(book_name, 'General Library') AS book_name, COUNT(*) AS n
                FROM catalog_pages
                WHERE page_id IN ({placeholders})
                GROUP BY book_id, book_name
                """,
                batch,
            ).fetchall():
                _remember_book(book_pages, row["book_id"], row["book_name"], row["n"])
            for row in self.conn.execute(
                f"SELECT shelf_names FROM catalog_pages WHERE page_id IN ({placeholders})",
                batch,
            ).fetchall():
                shelves.update(_shelf_names(row["shelf_names"]))
        return {"pages": page_total, "books": len(book_pages), "book_pages": book_pages, "shelves": sorted(shelves)}

    def catalog_books(self, allowed: Optional[Sequence[int]], offset: int, limit: int) -> List[Dict[str, Any]]:
        if limit <= 0:
            return []
        if allowed is not None and len(allowed) == 0:
            return []
        if allowed is None:
            rows = self.conn.execute(
                """
                SELECT book_id,
                       COALESCE(book_name, 'General Library') AS book_name,
                       COUNT(*) AS page_count
                FROM catalog_pages
                GROUP BY book_id, book_name
                ORDER BY book_name
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
            return [
                {"book_id": int(row["book_id"] or 0), "book_name": row["book_name"], "page_count": int(row["page_count"])}
                for row in rows
            ]
        merged: Dict[int, Dict[str, Any]] = {}
        ids = list(allowed)
        for start in range(0, len(ids), 200):
            batch = ids[start : start + 200]
            placeholders = ",".join("?" for _ in batch)
            for row in self.conn.execute(
                f"""
                SELECT book_id,
                       COALESCE(book_name, 'General Library') AS book_name,
                       COUNT(*) AS page_count
                FROM catalog_pages
                WHERE page_id IN ({placeholders})
                GROUP BY book_id, book_name
                """,
                batch,
            ).fetchall():
                book_id = int(row["book_id"] or 0)
                current = merged.setdefault(book_id, {"book_id": book_id, "book_name": row["book_name"], "page_count": 0})
                current["page_count"] += int(row["page_count"])
                if row["book_name"]:
                    current["book_name"] = row["book_name"]
        ordered = sorted(merged.values(), key=lambda item: (item["book_name"] or "", item["book_id"]))
        return ordered[offset : offset + limit]

    def log_shadow(self, query_fp: str, legacy_pages: List[int], adaptive_pages: List[int], latency_ms: float) -> None:
        self.conn.execute(
            "INSERT INTO shadow_log(created_at, query_fp, legacy_pages, adaptive_pages, latency_ms) VALUES (?, ?, ?, ?, ?)",
            (time.time(), query_fp, json.dumps(legacy_pages), json.dumps(adaptive_pages), latency_ms),
        )

    def log_usage(self, usage: Any) -> None:
        self.conn.execute(
            """
            INSERT INTO usage_log(
                created_at, purpose, provider, model, prompt_tokens_est, completion_tokens_est,
                prompt_tokens_actual, completion_tokens_actual, latency_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                usage.purpose,
                usage.provider,
                usage.model,
                usage.prompt_tokens_est,
                usage.completion_tokens_est,
                usage.prompt_tokens_actual,
                usage.completion_tokens_actual,
                usage.latency_ms,
            ),
        )

    def log_assistant_turn(
        self,
        *,
        user_id: str,
        query: str,
        answer: str,
        provider: str,
        model: str,
        reasoning_effort: str,
        input_tokens: int,
        output_tokens: int,
        input_usd_per_mtok: Optional[float],
        output_usd_per_mtok: Optional[float],
        cost_usd: Optional[float],
        evidence_json: str = "",
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO assistant_turns(
                created_at, user_id, query, answer, provider, model, reasoning_effort,
                input_tokens, output_tokens, input_usd_per_mtok, output_usd_per_mtok, cost_usd,
                evidence_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                time.time(),
                user_id,
                query,
                answer,
                provider,
                model,
                reasoning_effort,
                input_tokens,
                output_tokens,
                input_usd_per_mtok,
                output_usd_per_mtok,
                cost_usd,
                evidence_json,
            ),
        )

    def log_failed_question(
        self, *, code: str, user_id: str, query: str, status: int, reason: str, detail: str, seconds: float,
        keep: int = 10_000,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO failed_questions(created_at, code, user_id, query, status, reason, detail, seconds)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (time.time(), code, user_id, query, status, reason, detail, seconds),
        )
        self.conn.execute("DELETE FROM failed_questions WHERE id <= (SELECT MAX(id) FROM failed_questions) - ?", (keep,))

    def failed_questions(self, limit: int = 50) -> List[sqlite3.Row]:
        """The newest failed questions first."""
        return self.conn.execute("SELECT * FROM failed_questions ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    def _job(self, row: sqlite3.Row) -> SyncJob:
        payload = json.loads(row["payload_json"] or "{}")
        return SyncJob(
            id=int(row["id"]),
            page_id=int(row["page_id"]),
            event=row["event"],
            generation=int(row["generation"]),
            status=row["status"],
            attempts=int(row["attempts"]),
            payload=payload,
            last_error=row["last_error"] or "",
        )


class _Transaction:
    def __init__(self, conn: sqlite3.Connection, lock: threading.RLock):
        self.conn = conn
        self.lock = lock

    def __enter__(self):
        self.lock.acquire()
        try:
            self.conn.execute("BEGIN IMMEDIATE")
        except Exception:
            self.lock.release()
            raise
        return self.conn

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                self.conn.execute("COMMIT")
            else:
                self.conn.execute("ROLLBACK")
        finally:
            self.lock.release()
        return False


def _remember_book(books: Dict[str, Dict[str, Any]], book_id: Any, book_name: str, count: Any) -> None:
    name = book_name or "General Library"
    key = f"{int(book_id or 0)}:{name}"
    current = books.get(key)
    if current is None:
        books[key] = {"book_id": int(book_id or 0), "book_name": name, "pages": int(count)}
        return
    current["pages"] += int(count)


def _shelf_names(raw: Optional[str]) -> List[str]:
    try:
        names = json.loads(raw or "[]")
    except json.JSONDecodeError:
        return []
    return [str(name) for name in names if name]
