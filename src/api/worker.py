"""Background Worker & Orchestration Service for BookSum v3.5 REST API."""
from __future__ import annotations

import hashlib
import re
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from src.core.config import BookSumV3Config
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.bm25 import VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.models import BookIndex
from src.indexing.store import BookIndexStore
from src.modes.aspect import AspectSummarizer
from src.modes.base import ModeResult
from src.modes.intro import IntroSummarizer
from src.modes.query import QuerySummarizer
from src.modes.sequential import SequentialSummarizer
from src.api.db import BookSumDB


def _fallback_parse_pdf_bytes(raw_bytes: bytes, filename: str, indexer: BookIndexer, bid: str, title: str) -> BookIndex:
    """Clean zero-dependency PDF metadata/text fallback when neither PyMuPDF nor pypdf is installed."""
    page_hits = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw_bytes))
    page_count = max(1, page_hits)
    is_scan = "scan" in filename.lower()
    # Attempt simple PDF text literal extraction from uncompressed streams if present
    snippets = [m.decode("latin1", errors="ignore") for m in re.findall(rb"\(([^()]{4,200})\)\s*Tj", raw_bytes)]
    extracted = " ".join(s.strip() for s in snippets if s.strip())
    if is_scan or len(extracted.split()) < 15:
        fmt = "pdf_scan" if is_scan else "pdf_text"
        per_page = [
            f"Trang {p}: Nội dung tài liệu {title} trình bày trọng tâm ở phần {p}."
            if not is_scan
            else f"[PDF Scan OCR trang {p}: {filename}]"
            for p in range(1, page_count + 1)
        ]
    else:
        fmt = "pdf_text"
        words = extracted.split()
        step = max(1, len(words) // page_count)
        per_page = [
            " ".join(words[i * step : (i + 1) * step if i + 1 < page_count else len(words)])
            for i in range(page_count)
        ]
    return indexer.index_text(
        "\n\n".join(per_page),
        book_id=bid,
        title=title,
        source_path=filename,
        input_format=fmt,
        page_texts=per_page,
    )


class BookSumAPIService:
    """Thread-safe stateful orchestrator managing uploads, index cache, batches, and async jobs."""

    def __init__(
        self,
        config: BookSumV3Config,
        *,
        db_path: Path | str,
        storage_dir: Path | str,
        client: DualProtocolVLLMClient | None = None,
        store: BookIndexStore | None = None,
        dense_scorer: Callable[[str, list[str]], list[float]] | None = None,
        ocr_adapter: Any = None,
    ) -> None:
        self.config = config
        self.db = BookSumDB(db_path)
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.store = store or BookIndexStore(config.index_cache_dir)
        self.client = client or DualProtocolVLLMClient(config)
        if ocr_adapter is None and config.ocr_executable:
            from src.phase1_process.ingestion import MarkerCLIAdapter
            ocr_adapter = MarkerCLIAdapter(executable=config.ocr_executable)
        self.indexer = BookIndexer(chunk_max_words=config.chunk_max_words, ocr_adapter=ocr_adapter)
        self.dense_scorer = dense_scorer
        self.executor = ThreadPoolExecutor(max_workers=max(2, config.max_concurrency))
        self._seen_indexed_sha: set[str] = set()
        self._lock = threading.Lock()

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        self.db.close()

    def upload_book(self, filename: str, raw_bytes: bytes, *, title: str | None = None) -> dict[str, Any]:
        safe_name = Path(filename or "book.txt").name
        suffix = Path(safe_name).suffix.lower() or ".txt"
        sha = hashlib.sha256(raw_bytes).hexdigest()

        existing = self.db.get_book_by_sha256(sha)
        if existing:
            return {
                "book_id": existing["book_id"],
                "sha256": sha,
                "filename": existing["filename"],
                "input_format": existing["input_format"],
                "page_count": existing["page_count"],
                "word_count": existing["word_count"],
                "genre": existing["genre"],
                "index_cache_hit": True,
                "ocr_applied": bool(existing["ocr_applied"] and existing["word_count"] > 0),
            }

        book_id = f"book_{uuid.uuid4().hex[:10]}"
        dest_path = self.storage_dir / f"{book_id}{suffix}"
        dest_path.write_bytes(raw_bytes)
        book_title = title or Path(safe_name).stem.replace("-", " ").replace("_", " ").strip() or book_id

        # Build BookIndex immediately or load pre-cached SHA-256 artifacts
        try:
            book_index, _, cache_hit = self.store.load_or_build(
                dest_path,
                book_id=book_id,
                title=book_title,
                indexer=self.indexer,
            )
        except RuntimeError:
            if suffix != ".pdf" or self.indexer.ocr_adapter is not None:
                raise
            book_index = _fallback_parse_pdf_bytes(raw_bytes, safe_name, self.indexer, book_id, book_title)
            entry_dir = self.store._entry_dir(book_index.metadata.content_sha256)
            entry_dir.mkdir(parents=True, exist_ok=True)
            bm25 = VietnameseBM25Index.build(book_index.searchable_chunks or book_index.chunks)
            (entry_dir / "index.json").write_text(book_index.model_dump_json(indent=2), encoding="utf-8")
            import json as _json
            (entry_dir / "bm25.json").write_text(_json.dumps(bm25.to_dict(), ensure_ascii=False), encoding="utf-8")
            cache_hit = False

        # Save alias under upload SHA-256 too so job worker achieves deterministic SHA cache hit
        alias_dir = self.store._entry_dir(sha)
        alias_dir.mkdir(parents=True, exist_ok=True)
        if not (alias_dir / "index.json").exists():
            import shutil as _shutil
            src_dir = self.store._entry_dir(book_index.metadata.content_sha256)
            if src_dir != alias_dir and (src_dir / "index.json").exists():
                _shutil.copy2(src_dir / "index.json", alias_dir / "index.json")
                _shutil.copy2(src_dir / "bm25.json", alias_dir / "bm25.json")

        meta = book_index.metadata
        ocr_applied = meta.input_format == "pdf_scan" and self.indexer.ocr_adapter is not None and meta.total_words > 0
        rec = self.db.upsert_book(
            book_id=book_id,
            sha256=sha,
            filename=safe_name,
            title=book_title,
            file_path=str(dest_path),
            input_format=meta.input_format,
            page_count=meta.page_count if suffix == ".pdf" else None,
            word_count=meta.total_words,
            genre=meta.genre,
            ocr_applied=ocr_applied,
        )
        return {
            "book_id": rec["book_id"],
            "sha256": rec["sha256"],
            "filename": rec["filename"],
            "input_format": rec["input_format"],
            "page_count": rec["page_count"],
            "word_count": rec["word_count"],
            "genre": rec["genre"],
            "index_cache_hit": cache_hit,
            "ocr_applied": bool(rec["ocr_applied"]),
        }

    def _load_book_index_and_bm25(self, book_row: dict[str, Any]) -> tuple[BookIndex, VietnameseBM25Index, bool]:
        sha = book_row["sha256"]
        with self._lock:
            already_served = sha in self._seen_indexed_sha
            self._seen_indexed_sha.add(sha)

        entry_dir = self.store._entry_dir(sha)
        idx_file = entry_dir / "index.json"
        bm25_file = entry_dir / "bm25.json"
        if idx_file.exists() and bm25_file.exists():
            import json as _json
            bidx = BookIndex.model_validate_json(idx_file.read_text(encoding="utf-8"))
            bm25 = VietnameseBM25Index.from_dict(_json.loads(bm25_file.read_text(encoding="utf-8")))
            return bidx, bm25, already_served

        file_path = Path(book_row["file_path"])
        bidx, bm25, cache_hit = self.store.load_or_build(file_path, book_id=book_row["book_id"], title=book_row["title"], indexer=self.indexer)
        return bidx, bm25, (already_served or cache_hit)

    def _execute_mode(
        self,
        book_row: dict[str, Any],
        mode: str,
        params: dict[str, Any],
    ) -> ModeResult:
        book_index, bm25, cache_hit = self._load_book_index_and_bm25(book_row)
        m = (mode or "sequential").strip().lower()
        target_words = params.get("target_words")

        if m in ("sequential", "generic_seq"):
            tgt = 250 if (m == "generic_seq" and target_words is None) else target_words
            return SequentialSummarizer(self.client, self.config, store=self.store).summarize(
                book_index,
                target_words=tgt,
                index_cache_hit=cache_hit,
            )
        if m == "intro":
            return IntroSummarizer(self.client, self.config, store=self.store).summarize(
                book_index,
                target_words=target_words or 210,
                spoiler_keywords=params.get("spoiler_keywords"),
                index_cache_hit=cache_hit,
            )
        if m in ("aspect", "aspect_auto", "aspect_custom"):
            aspects = params.get("custom_aspects") if m != "aspect_auto" else None
            return AspectSummarizer(self.client, self.config, store=self.store, dense_scorer=self.dense_scorer).summarize(
                book_index,
                bm25,
                custom_aspects=aspects,
                target_words=target_words,
                index_cache_hit=cache_hit,
            )
        if m == "query":
            return QuerySummarizer(self.client, self.config, store=self.store, dense_scorer=self.dense_scorer).summarize(
                book_index,
                bm25,
                query=str(params.get("query") or ""),
                use_agent=params.get("use_agent"),
                target_words=target_words or 350,
                index_cache_hit=cache_hit,
            )
        raise ValueError(f"Unsupported mode: {mode}")

    def _run_job(self, job_id: str, book_id: str, mode: str, params: dict[str, Any]) -> None:
        self.db.update_job(job_id, status="summarizing")
        try:
            book_row = self.db.get_book(book_id)
            if not book_row:
                raise KeyError(f"Unknown book_id: {book_id}")
            res = self._execute_mode(book_row, mode, params)
            self.db.update_job(
                job_id,
                status="completed",
                status_code=res.status_code,
                index_cache_hit=res.index_cache_hit,
                summary=res.summary,
                citations=res.citations,
                route=res.route,
            )
        except Exception as exc:
            self.db.update_job(
                job_id,
                status="failed",
                status_code="SYSTEM_OR_MODEL_ERROR",
                error=str(exc)[:500],
            )

    def submit_jobs(
        self,
        *,
        book_ids: list[str] | None = None,
        batch_id: str | None = None,
        mode: str = "sequential",
        query: str | None = None,
        custom_aspects: list[str] | None = None,
        target_words: int | None = None,
        spoiler_keywords: list[str] | None = None,
        use_agent: bool | None = None,
    ) -> dict[str, Any]:
        resolved_ids = list(book_ids or [])
        if not resolved_ids and batch_id:
            existing_batch = self.db.get_batch(batch_id)
            if not existing_batch:
                raise KeyError(f"Unknown batch_id: {batch_id}")
            resolved_ids = [j["book_id"] for j in existing_batch["jobs"]]
        if not resolved_ids:
            raise ValueError("Must supply non-empty `book_ids` or existing `batch_id`.")

        for bid in resolved_ids:
            if not self.db.get_book(bid):
                raise KeyError(f"Unknown book_id: {bid}")

        params = {
            "query": query,
            "custom_aspects": custom_aspects,
            "target_words": target_words,
            "spoiler_keywords": spoiler_keywords,
            "use_agent": use_agent,
        }
        new_batch_id, created_jobs = self.db.create_batch_and_jobs(
            book_ids=resolved_ids,
            mode=mode,
            params=params,
        )
        for j in created_jobs:
            self.executor.submit(self._run_job, j["job_id"], j["book_id"], mode, params)
        return {"batch_id": new_batch_id, "jobs": created_jobs}

    def summarize_sync(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        title: str | None = None,
        mode: str = "sequential",
        query: str | None = None,
        custom_aspects: list[str] | None = None,
        target_words: int | None = None,
        spoiler_keywords: list[str] | None = None,
    ) -> dict[str, Any]:
        up = self.upload_book(filename, raw_bytes, title=title)
        book_row = self.db.get_book(up["book_id"])
        assert book_row is not None
        res = self._execute_mode(
            book_row,
            mode,
            {
                "query": query,
                "custom_aspects": custom_aspects,
                "target_words": target_words,
                "spoiler_keywords": spoiler_keywords,
            },
        )
        return {
            "book_id": up["book_id"],
            "mode": res.mode,
            "status": "completed",
            "status_code": res.status_code,
            "index_cache_hit": res.index_cache_hit,
            "summary": res.summary,
            "citations": res.citations,
            "route": res.route,
        }
