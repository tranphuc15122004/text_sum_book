"""FastAPI ASGI wrapper around `BookSumAPIService` (lazily imports fastapi for B200 uvicorn hosting)."""
from __future__ import annotations

import base64
import binascii
from pathlib import Path
from typing import Any

from src.api.schemas import (
    BatchStatusResponse,
    CreateJobsRequest,
    CreateJobsResponse,
    JobStatusResponse,
    SummarizeRequest,
    UploadBookRequest,
    UploadBookResponse,
)
from src.api.worker import BookSumAPIService, PayloadTooLargeError, UnsupportedDocumentError
from src.core.config import BookSumV3Config


def create_fastapi_app(
    service: BookSumAPIService | None = None,
    config_path: Path | str | None = None,
) -> Any:
    """Create FastAPI app (requires `fastapi` + `python-multipart` extra)."""
    from fastapi import FastAPI, HTTPException

    cfg = BookSumV3Config.from_yaml(config_path) if config_path else BookSumV3Config()
    svc = service or BookSumAPIService(
        cfg,
        db_path=cfg.index_cache_dir / "booksum_api.db",
        storage_dir=cfg.index_cache_dir / "uploads",
    )
    app = FastAPI(title="BookSum v4.0 API", version="4.0.0")

    def _decode_bytes(content_b64: str | None, content: str | None) -> bytes:
        if content_b64 is not None:
            try:
                return base64.b64decode(content_b64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(status_code=400, detail=f"Invalid base64 payload: {exc}") from exc
        if content is not None:
            return content.encode("utf-8")
        raise HTTPException(status_code=400, detail="Missing content_b64 or content")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "booksum-v3",
            "version": "4.0.0",
            "think_model": svc.config.think_model,
            "decider_enabled": bool(svc.decider is not None and svc.decider.enabled),
            "dense_enabled": svc.dense_scorer is not None,
        }

    @app.get("/metrics")
    def metrics() -> dict[str, Any]:
        return svc.metrics_snapshot()

    @app.post("/api/v1/books/upload", response_model=UploadBookResponse, status_code=201)
    def upload_book(req: UploadBookRequest) -> dict[str, Any]:
        raw = _decode_bytes(req.content_b64, req.content)
        try:
            return svc.upload_book(req.filename, raw, title=req.title)
        except PayloadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except UnsupportedDocumentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/v1/jobs", response_model=CreateJobsResponse, status_code=202)
    def create_jobs(req: CreateJobsRequest) -> dict[str, Any]:
        try:
            return svc.submit_jobs(
                book_ids=req.book_ids,
                batch_id=req.batch_id,
                mode=req.mode,
                query=req.query,
                custom_aspects=req.custom_aspects,
                target_words=req.target_words,
                spoiler_keywords=req.spoiler_keywords,
                use_agent=req.use_agent,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str) -> dict[str, Any]:
        job = svc.db.get_job(job_id)
        if not job:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return job

    @app.get("/api/v1/batches/{batch_id}", response_model=BatchStatusResponse)
    def get_batch(batch_id: str) -> dict[str, Any]:
        batch = svc.db.get_batch(batch_id)
        if not batch:
            raise HTTPException(status_code=404, detail=f"Batch not found: {batch_id}")
        return batch

    @app.post("/api/v1/summarize")
    def summarize_sync(req: SummarizeRequest) -> dict[str, Any]:
        raw = _decode_bytes(req.content_b64, req.content)
        try:
            return svc.summarize_sync(
                filename=req.filename,
                raw_bytes=raw,
                title=req.title,
                mode=req.mode,
                query=req.query,
                custom_aspects=req.custom_aspects,
                target_words=req.target_words,
                spoiler_keywords=req.spoiler_keywords,
                use_agent=req.use_agent,
            )
        except PayloadTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except UnsupportedDocumentError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app
