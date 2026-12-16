"""Persistent SHA-256 Disk Cache for BookIndex, BM25 index, and L1 chapter summaries."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.indexing.bm25 import VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.models import BookIndex


class BookIndexStore:
    """Caches parsed `BookIndex`, `VietnameseBM25Index`, and per-model L1 chapter notes by `sha256`."""

    def __init__(self, cache_dir: Path | str = Path("data/book_index")) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _entry_dir(self, content_sha256: str) -> Path:
        return self.cache_dir / content_sha256[:16]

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
        """Load cached index if `content_sha256` matches, otherwise build and persist it once."""
        idxer = indexer or BookIndexer()
        path_obj = Path(source) if (not is_raw_text and isinstance(source, Path)) else (
            Path(source) if (not is_raw_text and isinstance(source, str) and len(source) < 512 and "\n" not in source and Path(source).is_file()) else None
        )
        if path_obj is not None:
            raw_bytes = path_obj.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            if path_obj.suffix.lower() != ".pdf":
                text_for_hash = raw_bytes.decode("utf-8-sig", errors="replace")
                sha = hashlib.sha256(text_for_hash.encode("utf-8", errors="replace")).hexdigest()
        else:
            raw_str = str(source)
            sha = hashlib.sha256(raw_str.encode("utf-8", errors="replace")).hexdigest()

        entry_dir = self._entry_dir(sha)
        idx_file = entry_dir / "index.json"
        bm25_file = entry_dir / "bm25.json"

        if not force_rebuild and idx_file.exists() and bm25_file.exists():
            book_index = BookIndex.model_validate_json(idx_file.read_text(encoding="utf-8"))
            bm25 = VietnameseBM25Index.from_dict(json.loads(bm25_file.read_text(encoding="utf-8")))
            return book_index, bm25, True

        if path_obj is not None:
            book_index = idxer.index_file(path_obj, title=title)
        else:
            book_index = idxer.index_text(
                str(source),
                book_id=book_id or f"book_{sha[:10]}",
                title=title,
            )

        entry_dir = self._entry_dir(book_index.metadata.content_sha256)
        entry_dir.mkdir(parents=True, exist_ok=True)
        bm25 = VietnameseBM25Index.build(book_index.searchable_chunks or book_index.chunks)
        (entry_dir / "index.json").write_text(book_index.model_dump_json(indent=2), encoding="utf-8")
        (entry_dir / "bm25.json").write_text(json.dumps(bm25.to_dict(), ensure_ascii=False), encoding="utf-8")
        return book_index, bm25, False

    def load_l1_cache(self, content_sha256: str, model_key: str) -> dict[str, str]:
        path = self._entry_dir(content_sha256) / "l1_cache.json"
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return dict(data.get(model_key) or {})

    def save_l1_cache(self, content_sha256: str, model_key: str, chapter_notes: dict[str, str]) -> None:
        entry_dir = self._entry_dir(content_sha256)
        entry_dir.mkdir(parents=True, exist_ok=True)
        path = entry_dir / "l1_cache.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        existing = dict(data.get(model_key) or {})
        existing.update(chapter_notes)
        data[model_key] = existing
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
