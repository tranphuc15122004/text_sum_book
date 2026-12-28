"""Pydantic v2 schemas for BookSum v3.5 BookIndex, chapters, chunks, and BM25 retrieval."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class IndexedChapter(BaseModel):
    chapter_id: int
    title: str
    level: int = 2
    section_role: Literal["front_matter", "body", "back_matter", "appendix"] = "body"
    page_start: int = 1
    page_end: int = 1
    char_start: int = 0
    char_end: int = 0
    word_count: int = 0
    est_tokens: int = 0
    chunk_ids: list[str] = Field(default_factory=list)


class IndexedChunk(BaseModel):
    chunk_id: str
    chapter_id: int
    chapter_title: str
    chunk_index_in_chapter: int
    total_chunks_in_chapter: int
    section_role: Literal["front_matter", "body", "back_matter", "appendix"] = "body"
    page_start: int = 1
    page_end: int = 1
    char_start: int = 0
    char_end: int = 0
    word_count: int = 0
    est_tokens: int = 0
    contextual_header: str = ""
    text: str


class BookMetadata(BaseModel):
    book_id: str
    title: str
    source_path: str = ""
    content_sha256: str
    input_format: Literal["txt", "md", "pdf_text", "pdf_scan"] = "txt"
    estimated_page: bool = True
    page_count: int = 1
    total_words: int = 0
    est_tokens: int = 0
    genre: Literal["fiction", "non_fiction", "anthology"] = "non_fiction"
    structure_type: Literal["chaptered", "flat"] = "flat"
    has_front_back_matter: bool = False
    toc_count: int = 0
    is_thin_or_toc_only: bool = False


class BookIndex(BaseModel):
    schema_version: Literal[1, 2] = 2
    metadata: BookMetadata
    chapters: list[IndexedChapter] = Field(default_factory=list)
    chunks: list[IndexedChunk] = Field(default_factory=list)

    @property
    def body_chapters(self) -> list[IndexedChapter]:
        return [c for c in self.chapters if c.section_role == "body"]

    @property
    def body_chunks(self) -> list[IndexedChunk]:
        return [c for c in self.chunks if c.section_role == "body"]

    @property
    def searchable_chunks(self) -> list[IndexedChunk]:
        return [c for c in self.chunks if c.section_role in ("body", "appendix")]

    @property
    def toc_headings(self) -> list[dict[str, object]]:
        target = self.body_chapters or self.chapters
        return [{"index": c.chapter_id, "title": c.title, "page_start": c.page_start} for c in target]

    def chapter_text(self, chapter_id: int) -> str:
        parts = [c.text for c in self.chunks if c.chapter_id == chapter_id]
        return "\n\n".join(parts)

    def chunks_for_chapter(self, chapter_id: int) -> list[IndexedChunk]:
        return [c for c in self.chunks if c.chapter_id == chapter_id]

    def chunk_position_label(self, chunk: IndexedChunk) -> str:
        """Compute truthful relative position across the whole book (`Đầu sách` / `Giữa sách` / `Cuối sách`).

        Avoids the v3.7 bug where `chunk.chapter_id / len(body_chapters)` exceeded 1.0 whenever
        front-matter chapters preceded body chapters.
        """
        ratio: float | None = None
        if self.metadata.page_count > 1 and 1 <= chunk.page_start <= self.metadata.page_count:
            span = max(0, chunk.page_end - chunk.page_start)
            # Only use midpoint when chunk covers < 45% of book pages; otherwise `page_start` anchors opening chunks as `Đầu sách`!
            if span < 0.45 * self.metadata.page_count:
                mid_page = (float(chunk.page_start) + float(max(chunk.page_start, chunk.page_end))) / 2.0
                ratio = (mid_page - 0.5) / float(self.metadata.page_count)
            else:
                ratio = (float(chunk.page_start) - 0.5) / float(self.metadata.page_count)
        if ratio is None:
            b_chunks = self.body_chunks or self.chunks
            n_b = max(1, len(b_chunks))
            try:
                idx = next(i for i, c in enumerate(b_chunks) if c.chunk_id == chunk.chunk_id)
                ratio = (idx + 0.5) / float(n_b)
            except StopIteration:
                ratio = (chunk.chunk_index_in_chapter + 0.5) / float(max(1, chunk.total_chunks_in_chapter))
        if ratio <= 0.34:
            return "Đầu sách"
        if ratio <= 0.67:
            return "Giữa sách"
        return "Cuối sách"
