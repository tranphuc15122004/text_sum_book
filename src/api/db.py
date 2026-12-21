"""SQLite WAL persistence layer for books, batches, and summarization jobs."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class BookSumDB:
    """Thread-safe SQLite storage using WAL mode."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._init_tables()

    def _init_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS books (
                book_id TEXT PRIMARY KEY,
                sha256 TEXT UNIQUE NOT NULL,
                filename TEXT NOT NULL,
                title TEXT NOT NULL,
                file_path TEXT NOT NULL,
                input_format TEXT NOT NULL,
                page_count INTEGER,
                word_count INTEGER NOT NULL,
                genre TEXT NOT NULL,
                ocr_applied INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS batches (
                batch_id TEXT PRIMARY KEY,
                mode TEXT NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS jobs (
                job_id TEXT PRIMARY KEY,
                batch_id TEXT NOT NULL,
                book_id TEXT NOT NULL,
                mode TEXT NOT NULL,
                params_json TEXT NOT NULL,
                status TEXT NOT NULL,
                status_code TEXT NOT NULL DEFAULT 'PENDING',
                index_cache_hit INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL DEFAULT '',
                citations_json TEXT NOT NULL DEFAULT '[]',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                route TEXT NOT NULL DEFAULT '',
                error TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            """
        )
        # Safe online migration for existing SQLite DBs created before v3.7
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(jobs)").fetchall()}
        if "metadata_json" not in cols:
            self._conn.execute("ALTER TABLE jobs ADD COLUMN metadata_json TEXT NOT NULL DEFAULT '{}'")
        self._conn.commit()

    def recover_stuck_jobs(self) -> int:
        """Mark jobs left in `queued`/`summarizing` from a previous server crash as failed."""
        with self._lock:
            cur = self._conn.execute(
                """
                UPDATE jobs
                SET status = 'failed', status_code = 'SERVER_RESTARTED',
                    error = 'Server restarted before job completed', updated_at = ?
                WHERE status IN ('queued', 'summarizing')
                """,
                (time.time(),),
            )
            self._conn.commit()
            return int(cur.rowcount or 0)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get_book_by_sha256(self, sha256: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM books WHERE sha256 = ?", (sha256,)).fetchone()
            return dict(row) if row else None

    def get_book(self, book_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM books WHERE book_id = ?", (book_id,)).fetchone()
            return dict(row) if row else None

    def upsert_book(
        self,
        *,
        book_id: str,
        sha256: str,
        filename: str,
        title: str,
        file_path: str,
        input_format: str,
        page_count: int | None,
        word_count: int,
        genre: str,
        ocr_applied: bool,
    ) -> dict[str, Any]:
        with self._lock:
            existing = self._conn.execute("SELECT * FROM books WHERE sha256 = ?", (sha256,)).fetchone()
            if existing:
                return dict(existing)
            now = time.time()
            self._conn.execute(
                """
                INSERT INTO books (book_id, sha256, filename, title, file_path, input_format, page_count, word_count, genre, ocr_applied, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (book_id, sha256, filename, title, file_path, input_format, page_count, word_count, genre, int(ocr_applied), now),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM books WHERE book_id = ?", (book_id,)).fetchone()
            return dict(row)

    def create_batch_and_jobs(
        self,
        *,
        book_ids: list[str],
        mode: str,
        params: dict[str, Any],
    ) -> tuple[str, list[dict[str, Any]]]:
        batch_id = f"batch_{uuid.uuid4().hex[:12]}"
        now = time.time()
        params_json = json.dumps(params, ensure_ascii=False)
        jobs: list[dict[str, Any]] = []
        with self._lock:
            self._conn.execute(
                "INSERT INTO batches (batch_id, mode, created_at) VALUES (?, ?, ?)",
                (batch_id, mode, now),
            )
            for bid in book_ids:
                job_id = f"job_{uuid.uuid4().hex[:12]}"
                self._conn.execute(
                    """
                    INSERT INTO jobs (job_id, batch_id, book_id, mode, params_json, status, status_code, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, 'queued', 'PENDING', ?, ?)
                    """,
                    (job_id, batch_id, bid, mode, params_json, now, now),
                )
                jobs.append({"job_id": job_id, "book_id": bid})
            self._conn.commit()
        return batch_id, jobs

    def update_job(
        self,
        job_id: str,
        *,
        status: str,
        status_code: str | None = None,
        index_cache_hit: bool | None = None,
        summary: str | None = None,
        citations: list[dict[str, Any]] | None = None,
        metadata: dict[str, Any] | None = None,
        route: str | None = None,
        error: str | None = None,
    ) -> None:
        sets = ["status = ?", "updated_at = ?"]
        vals: list[Any] = [status, time.time()]
        if status_code is not None:
            sets.append("status_code = ?")
            vals.append(status_code)
        if index_cache_hit is not None:
            sets.append("index_cache_hit = ?")
            vals.append(int(index_cache_hit))
        if summary is not None:
            sets.append("summary = ?")
            vals.append(summary)
        if citations is not None:
            sets.append("citations_json = ?")
            vals.append(json.dumps(citations, ensure_ascii=False))
        if metadata is not None:
            sets.append("metadata_json = ?")
            vals.append(json.dumps(metadata, ensure_ascii=False))
        if route is not None:
            sets.append("route = ?")
            vals.append(route)
        if error is not None:
            sets.append("error = ?")
            vals.append(error)
        vals.append(job_id)
        with self._lock:
            self._conn.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE job_id = ?", vals)
            self._conn.commit()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            if not row:
                return None
            return self._row_to_job(row)

    def get_batch(self, batch_id: str) -> dict[str, Any] | None:
        with self._lock:
            b_row = self._conn.execute("SELECT * FROM batches WHERE batch_id = ?", (batch_id,)).fetchone()
            if not b_row:
                return None
            j_rows = self._conn.execute(
                "SELECT * FROM jobs WHERE batch_id = ? ORDER BY created_at ASC, job_id ASC",
                (batch_id,),
            ).fetchall()
            return {
                "batch_id": b_row["batch_id"],
                "mode": b_row["mode"],
                "jobs": [self._row_to_job(r) for r in j_rows],
            }

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "job_id": row["job_id"],
            "batch_id": row["batch_id"],
            "book_id": row["book_id"],
            "mode": row["mode"],
            "status": row["status"],
            "status_code": row["status_code"],
            "index_cache_hit": bool(row["index_cache_hit"]),
            "summary": row["summary"] or "",
            "citations": json.loads(row["citations_json"] or "[]"),
            "metadata": json.loads(row["metadata_json"] or "{}") if "metadata_json" in row.keys() else {},
            "route": row["route"] or "",
            "error": row["error"],
        }
