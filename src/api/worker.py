"""Background Worker & Orchestration Service for BookSum v3.7 REST API."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from src.api.db import BookSumDB
from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.runtime_factory import build_runtime_components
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

logger = logging.getLogger(__name__)

_VALID_MODES = {"intro", "sequential", "generic_seq", "aspect", "aspect_auto", "aspect_custom", "query"}


class PayloadTooLargeError(ValueError):
    """Raised when an upload exceeds `config.max_upload_bytes`."""


class UnsupportedDocumentError(ValueError):
    """Raised when a PDF cannot be parsed (missing PyMuPDF/pypdf or OCR adapter for scans)."""


class BookSumAPIService:
    """Thread-safe stateful orchestrator managing uploads, atomic index cache, batches, and async jobs."""

    def __init__(
        self,
        config: BookSumV3Config,
        *,
        db_path: Path | str,
        storage_dir: Path | str,
        client: DualProtocolVLLMClient | None = None,
        store: BookIndexStore | None = None,
        dense_scorer: Callable[[str, list[str]], list[float]] | None = None,
        decider: BookSumDecider | None = None,
        ocr_adapter: Any = None,
    ) -> None:
        self.config = config
        self.db = BookSumDB(db_path)
        recovered = self.db.recover_stuck_jobs()
        if recovered:
            logger.warning("Recovered %d stuck jobs from previous server run.", recovered)
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.store = store or BookIndexStore(
            config.index_cache_dir,
            max_memory_entries=int(getattr(config, "lru_cache_size", 32) or 32),
        )
        self.client = client or DualProtocolVLLMClient(config)
        comps = build_runtime_components(
            config,
            ocr_override=ocr_adapter,
            decider_override=decider,
            dense_override=dense_scorer,
        )
        self.indexer = BookIndexer(
            chunk_max_words=config.chunk_max_words,
            ocr_adapter=comps.ocr_adapter,
            ocr_per_page_min_chars=config.ocr_per_page_min_chars,
        )
        self.dense_scorer = comps.dense_scorer
        self.decider = comps.decider
        self.executor = ThreadPoolExecutor(max_workers=max(2, config.max_concurrency))
        self._lock = threading.Lock()

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        if hasattr(self.client, "close"):
            self.client.close()
        if self.decider is not None and hasattr(self.decider, "close"):
            self.decider.close()
        self.db.close()

    def metrics_snapshot(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        try:
            with self.db._lock:
                counts["books"] = int(self.db._conn.execute("SELECT COUNT(*) FROM books").fetchone()[0])
                counts["batches"] = int(self.db._conn.execute("SELECT COUNT(*) FROM batches").fetchone()[0])
                rows = self.db._conn.execute(
                    "SELECT status, COUNT(*) FROM jobs GROUP BY status"
                ).fetchall()
                counts["jobs_by_status"] = {str(r[0]): int(r[1]) for r in rows}  # type: ignore[assignment]
        except Exception:
            pass
        dense_cache = getattr(self.dense_scorer, "cache_stats", None)
        return {
            "version": "4.0.0",
            "think_model": self.config.think_model,
            "think_policy": self.config.think_policy,
            "cache_version": self.config.cache_version,
            "decider_enabled": bool(self.decider is not None and self.decider.enabled),
            "decider_stats": dict(self.decider.stats) if self.decider is not None else None,
            "dense_enabled": self.dense_scorer is not None,
            "dense_cache": dict(dense_cache) if isinstance(dense_cache, dict) else None,
            "lru_cache": self.store.cache_stats() if hasattr(self.store, "cache_stats") else None,
            "db_counts": counts,
        }

    def upload_book(self, filename: str, raw_bytes: bytes, *, title: str | None = None) -> dict[str, Any]:
        if not raw_bytes:
            raise ValueError("Uploaded file content is empty.")
        if len(raw_bytes) > self.config.max_upload_bytes:
            raise PayloadTooLargeError(
                f"File exceeds max_upload_bytes ({self.config.max_upload_bytes} bytes)."
            )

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

        try:
            book_index, _, cache_hit = self.store.load_or_build(
                dest_path,
                book_id=book_id,
                title=book_title,
                indexer=self.indexer,
            )
        except RuntimeError as exc:
            if suffix != ".pdf":
                dest_path.unlink(missing_ok=True)
                raise UnsupportedDocumentError(str(exc)) from exc
            # Minimal stdlib PDF stream extraction fallback (NO fake placeholder text ever generated).
            page_hits = len(re.findall(rb"/Type\s*/Page\b(?!s)", raw_bytes))
            page_count = max(1, page_hits)
            snippets = [
                m.decode("latin1", errors="ignore").strip()
                for m in re.findall(rb"\(([^()]{4,400})\)\s*Tj", raw_bytes)
            ]
            extracted = " ".join(s for s in snippets if s)
            if len(extracted.split()) >= 10:
                words = extracted.split()
                step = max(1, len(words) // page_count)
                per_page = [
                    " ".join(words[i * step : (i + 1) * step if i + 1 < page_count else len(words)])
                    for i in range(page_count)
                ]
                fmt = "pdf_text"
            elif self.indexer.ocr_adapter is not None:
                try:
                    per_page = self.indexer.ocr_adapter.extract_markdown(dest_path)
                except Exception:
                    dest_path.unlink(missing_ok=True)
                    raise
                fmt = "pdf_scan"
            else:
                per_page = ["" for _ in range(page_count)]
                fmt = "pdf_scan"
            book_index = self.indexer.index_text(
                "\n\n".join(per_page),
                book_id=book_id,
                title=book_title,
                source_path=safe_name,
                input_format=fmt,
                page_texts=per_page,
            )
            entry_dir = self.store._entry_dir(book_index.metadata.content_sha256)
            entry_dir.mkdir(parents=True, exist_ok=True)
            bm25 = VietnameseBM25Index.build(book_index.chunks)
            (entry_dir / "index.json").write_text(book_index.model_dump_json(indent=2), encoding="utf-8")
            (entry_dir / "bm25.json").write_text(json.dumps(bm25.to_dict(), ensure_ascii=False), encoding="utf-8")
            cache_hit = False
        except Exception:
            dest_path.unlink(missing_ok=True)
            raise

        alias_dir = self.store._entry_dir(sha)
        alias_dir.mkdir(parents=True, exist_ok=True)
        if not (alias_dir / "index.json").exists():
            src_dir = self.store._entry_dir(book_index.metadata.content_sha256)
            if src_dir != alias_dir and (src_dir / "index.json").exists():
                shutil.copy2(src_dir / "index.json", alias_dir / "index.json")
                shutil.copy2(src_dir / "bm25.json", alias_dir / "bm25.json")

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
        # Clean up orphan file if a concurrent upload with the same SHA-256 won the DB insert race.
        if rec["file_path"] != str(dest_path):
            dest_path.unlink(missing_ok=True)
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
        mem_hit = self.store.get_cached_memory(sha) if hasattr(self.store, "get_cached_memory") else None
        if mem_hit is not None:
            return mem_hit[0], mem_hit[1], True
        entry_dir = self.store._entry_dir(sha)
        idx_file = entry_dir / "index.json"
        bm25_file = entry_dir / "bm25.json"
        if idx_file.exists() and bm25_file.exists():
            try:
                bidx = BookIndex.model_validate_json(idx_file.read_text(encoding="utf-8"))
                if bidx.schema_version >= 2:
                    bm25 = VietnameseBM25Index.from_dict(json.loads(bm25_file.read_text(encoding="utf-8")))
                    if hasattr(self.store, "put_cached_memory"):
                        self.store.put_cached_memory(sha, bidx, bm25)
                    return bidx, bm25, True
            except (ValueError, KeyError, OSError):
                pass

        file_path = Path(book_row["file_path"])
        return self.store.load_or_build(
            file_path,
            book_id=book_row["book_id"],
            title=book_row["title"],
            indexer=self.indexer,
        )

    @staticmethod
    def _validate_mode_request(
        mode: str,
        *,
        query: str | None = None,
        custom_aspects: list[str] | None = None,
    ) -> str:
        m = (mode or "sequential").strip().lower()
        if m not in _VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode!r}")
        if m == "query" and not (query or "").strip():
            raise ValueError("`query` must be non-empty when mode='query'.")
        if m == "aspect_custom" and not [a for a in (custom_aspects or []) if str(a).strip()]:
            raise ValueError("`custom_aspects` must be non-empty when mode='aspect_custom'.")
        return m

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
            return SequentialSummarizer(
                self.client,
                self.config,
                store=self.store,
                decider=self.decider,
            ).summarize(
                book_index,
                target_words=tgt,
                index_cache_hit=cache_hit,
            )
        if m == "intro":
            return IntroSummarizer(self.client, self.config, store=self.store, decider=self.decider).summarize(
                book_index,
                target_words=target_words or 210,
                spoiler_keywords=params.get("spoiler_keywords"),
                index_cache_hit=cache_hit,
            )
        if m in ("aspect", "aspect_auto", "aspect_custom"):
            aspects = params.get("custom_aspects") if m != "aspect_auto" else None
            return AspectSummarizer(
                self.client,
                self.config,
                store=self.store,
                dense_scorer=self.dense_scorer,
                decider=self.decider,
            ).summarize(
                book_index,
                bm25,
                custom_aspects=aspects,
                target_words=target_words,
                index_cache_hit=cache_hit,
            )
        if m == "query":
            return QuerySummarizer(
                self.client,
                self.config,
                store=self.store,
                dense_scorer=self.dense_scorer,
                decider=self.decider,
            ).summarize(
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
                metadata={
                    "latency_s": res.latency_s,
                    "n_llm_calls": len(res.call_logs),
                    "genre": res.genre,
                    "verification": res.verification,
                    **res.metadata,
                },
                route=res.route,
            )
        except Exception as exc:
            logger.exception("Job %s failed (%s)", job_id, mode)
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
        norm_mode = self._validate_mode_request(mode, query=query, custom_aspects=custom_aspects)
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
            mode=norm_mode,
            params=params,
        )
        for j in created_jobs:
            self.executor.submit(self._run_job, j["job_id"], j["book_id"], norm_mode, params)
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
        use_agent: bool | None = None,
    ) -> dict[str, Any]:
        norm_mode = self._validate_mode_request(mode, query=query, custom_aspects=custom_aspects)
        up = self.upload_book(filename, raw_bytes, title=title)
        book_row = self.db.get_book(up["book_id"])
        assert book_row is not None
        res = self._execute_mode(
            book_row,
            norm_mode,
            {
                "query": query,
                "custom_aspects": custom_aspects,
                "target_words": target_words,
                "spoiler_keywords": spoiler_keywords,
                "use_agent": use_agent,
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
            "metadata": {
                "latency_s": res.latency_s,
                "n_llm_calls": len(res.call_logs),
                "genre": res.genre,
                "verification": res.verification,
                **res.metadata,
            },
            "route": res.route,
        }
