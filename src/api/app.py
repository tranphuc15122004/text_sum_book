"""FastAPI ASGI wrapper around `BookSumAPIService` (lazily imports fastapi for B200 uvicorn hosting)."""
from __future__ import annotations

import base64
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
from src.api.worker import BookSumAPIService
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
    app = FastAPI(title="BookSum v3.5 API", version="3.5.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "booksum-v3"}

    @app.post("/api/v1/books/upload", response_model=UploadBookResponse, status_code=201)
    def upload_book(req: UploadBookRequest) -> dict[str, Any]:
        if req.content_b64 is not None:
            raw = base64.b64decode(req.content_b64)
        elif req.content is not None:
            raw = req.content.encode("utf-8")
        else:
            raise HTTPException(status_code=400, detail="Missing content_b64 or content")
        return svc.upload_book(req.filename, raw, title=req.title)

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
        raw = base64.b64decode(req.content_b64) if req.content_b64 is not None else (req.content or "").encode("utf-8")
        return svc.summarize_sync(
            filename=req.filename,
            raw_bytes=raw,
            title=req.title,
            mode=req.mode,
            query=req.query,
            custom_aspects=req.custom_aspects,
            target_words=req.target_words,
            spoiler_keywords=req.spoiler_keywords,
        )

    return app
