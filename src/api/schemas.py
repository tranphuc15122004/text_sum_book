"""Pydantic v2 request and response contracts for BookSum v3.7 REST API."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class UploadBookRequest(BaseModel):
    filename: str = Field(min_length=1)
    content_b64: str | None = None
    content: str | None = None
    title: str | None = None


class UploadBookResponse(BaseModel):
    book_id: str
    sha256: str
    filename: str
    input_format: str
    page_count: int | None = None
    word_count: int = 0
    genre: str = "non_fiction"
    index_cache_hit: bool = False
    ocr_applied: bool = False


class CreateJobsRequest(BaseModel):
    book_ids: list[str] = Field(default_factory=list)
    batch_id: str | None = None
    mode: Literal["intro", "sequential", "generic_seq", "aspect", "aspect_auto", "aspect_custom", "query"] = "sequential"
    query: str | None = None
    custom_aspects: list[str] | None = None
    target_words: int | None = None
    spoiler_keywords: list[str] | None = None
    use_agent: bool | None = None
    use_agent: bool | None = None


class JobRef(BaseModel):
    job_id: str
    book_id: str


class CreateJobsResponse(BaseModel):
    batch_id: str
    jobs: list[JobRef]


class JobStatusResponse(BaseModel):
    job_id: str
    batch_id: str
    book_id: str
    mode: str
    status: str
    status_code: str = "PENDING"
    index_cache_hit: bool = False
    summary: str = ""
    citations: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    route: str = ""
    error: str | None = None


class BatchStatusResponse(BaseModel):
    batch_id: str
    mode: str
    jobs: list[JobStatusResponse]


class SummarizeRequest(BaseModel):
    filename: str = Field(default="book.txt")
    content_b64: str | None = None
    content: str | None = None
    title: str | None = None
    mode: Literal["intro", "sequential", "generic_seq", "aspect", "aspect_auto", "aspect_custom", "query"] = "sequential"
    query: str | None = None
    custom_aspects: list[str] | None = None
    target_words: int | None = None
    spoiler_keywords: list[str] | None = None
    use_agent: bool | None = None
