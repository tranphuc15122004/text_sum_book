"""Persistent Atomic SHA-256 Disk Cache for BookIndex (v2), full-corpus BM25, and L1 notes."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from pathlib import Path

from src.indexing.bm25 import VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.models import BookIndex

CURRENT_SCHEMA_VERSION = 2


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


class BookIndexStore:
    """Caches parsed `BookIndex`, full-corpus `VietnameseBM25Index`, and per-model L1 notes by `sha256`."""

    def __init__(self, cache_dir: Path | str = Path("data/book_index")) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._locks_guard = threading.Lock()
        self._entry_locks: dict[str, threading.Lock] = {}

    def _entry_dir(self, content_sha256: str) -> Path:
        return self.cache_dir / content_sha256[:16]

    def _lock_for(self, key: str) -> threading.Lock:
        with self._locks_guard:
            lock = self._entry_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._entry_locks[key] = lock
            return lock

    def load_or_build(
        self,
        source: Path | str,
        *,
        book_id: str | None = None,
        title: str | None = None,
        indexer: BookIndexer | None = None,
        force_rebuild: bool = False,
        is_raw_text: bool = False,
    ) -> tuple[BookIndex, VietnameseBM25Index, bool]:
        """Load cached index if `sha256` and `schema_version` match, otherwise build atomically once."""
        idxer = indexer or BookIndexer()
        path_obj = (
            Path(source)
            if (not is_raw_text and isinstance(source, Path))
            else (
                Path(source)
                if (
                    not is_raw_text
                    and isinstance(source, str)
                    and len(source) < 512
                    and "\n" not in source
                    and Path(source).is_file()
                )
                else None
            )
        )
        # Always hash raw bytes for files so cp1252/UTF-8 encodings never drift between lookup & save.
        if path_obj is not None:
            sha = hashlib.sha256(path_obj.read_bytes()).hexdigest()
        else:
            sha = hashlib.sha256(str(source).encode("utf-8", errors="replace")).hexdigest()

        entry_dir = self._entry_dir(sha)
        idx_file = entry_dir / "index.json"
        bm25_file = entry_dir / "bm25.json"

        with self._lock_for(sha[:16]):
            if not force_rebuild and idx_file.exists() and bm25_file.exists():
                try:
                    book_index = BookIndex.model_validate_json(idx_file.read_text(encoding="utf-8"))
                    if book_index.schema_version >= CURRENT_SCHEMA_VERSION:
                        bm25 = VietnameseBM25Index.from_dict(json.loads(bm25_file.read_text(encoding="utf-8")))
                        return book_index, bm25, True
                except (ValueError, KeyError, OSError):
                    pass

            if path_obj is not None:
                book_index = idxer.index_file(path_obj, title=title)
            else:
                book_index = idxer.index_text(
                    str(source),
                    book_id=book_id or f"book_{sha[:10]}",
                    title=title,
                )

            # Index ALL chunks so `allowed_roles` filters work for normal AND fallback (`front/back_matter`) queries.
            bm25 = VietnameseBM25Index.build(book_index.chunks)
            idx_json = book_index.model_dump_json(indent=2)
            bm25_json = json.dumps(bm25.to_dict(), ensure_ascii=False)
            _atomic_write_text(idx_file, idx_json)
            _atomic_write_text(bm25_file, bm25_json)

            # Also persist alias under content_sha256 when decoded text hash differs from raw bytes hash.
            content_dir = self._entry_dir(book_index.metadata.content_sha256)
            if content_dir != entry_dir:
                _atomic_write_text(content_dir / "index.json", idx_json)
                _atomic_write_text(content_dir / "bm25.json", bm25_json)

            return book_index, bm25, False

    def load_l1_cache(self, content_sha256: str, model_key: str) -> dict[str, str]:
        path = self._entry_dir(content_sha256) / "l1_cache.json"
        with self._lock_for(f"l1:{content_sha256[:16]}"):
            if not path.exists():
                return {}
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return dict(data.get(model_key) or {})
            except (ValueError, OSError):
                return {}

    def save_l1_cache(self, content_sha256: str, model_key: str, chapter_notes: dict[str, str]) -> None:
        if not chapter_notes:
            return
        entry_dir = self._entry_dir(content_sha256)
        path = entry_dir / "l1_cache.json"
        with self._lock_for(f"l1:{content_sha256[:16]}"):
            data: dict[str, dict[str, str]] = {}
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (ValueError, OSError):
                    data = {}
            existing = dict(data.get(model_key) or {})
            existing.update(chapter_notes)
            data[model_key] = existing
            _atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
