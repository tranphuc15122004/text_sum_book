"""Pydantic v2 schemas for BookSum v3.5 BookIndex, chapters, chunks, and BM25 retrieval."""
from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

_ROMAN_NUM_VAL = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_EXPLICIT_CHAP_TITLE_RE = re.compile(
    r"\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+|[ivxlcdm]+)\b",
    re.I,
)
_LEADING_NUM_CHAP_RE = re.compile(r"^\s*(\d{1,3})\s*[.)]\s+\S")
_INTRO_OUTRO_TITLE_RE = re.compile(
    r"^\s*(?:phần\s+mở\s+đầu|mở\s+đầu|lời\s+mở\s+đầu|lời\s+nói\s+đầu|lời\s+tựa|lời\s+giới\s+thiệu|"
    r"lời\s+tác\s+giả|tựa|dẫn\s+nhập|mục\s+lục|table\s+of\s+contents|kết\s+luận|lời\s+kết|lời\s+bạt|"
    r"về\s+tác\s+giả|phụ\s+lục|appendix|tài\s+liệu\s+tham\s+khảo|thư\s+mục|chỉ\s+mục)\b",
    re.I,
)
_SYNTHETIC_FLAT_PART_RE = re.compile(r"^Phần\s+(\d+)$", re.I)


def parse_roman_or_int(token: str) -> int | None:
    tok = (token or "").strip().lower()
    if not tok:
        return None
    if tok.isdigit():
        return int(tok)
    total, prev = 0, 0
    for ch in reversed(tok):
        val = _ROMAN_NUM_VAL.get(ch)
        if val is None:
            return None
        total = total - val if val < prev else total + val
        prev = val
    return total if total > 0 else None


def is_intro_or_outro_title(title: str) -> bool:
    """Return True for non-numbered preamble/outro sections (`Phần mở đầu`, `Lời nói đầu`, `Kết luận`, ...)."""
    t = (title or "").strip()
    if not t:
        return False
    return bool(_INTRO_OUTRO_TITLE_RE.match(t))


def extract_printed_chapter_number(title: str, *, allow_synthetic_part: bool = False) -> int | None:
    """Extract the printed chapter number from a heading (`CHƯƠNG 1`, `8. Tôi tín nhiệm bạn`, etc.)."""
    t = (title or "").strip()
    if not t or is_intro_or_outro_title(t):
        return None
    if not allow_synthetic_part and _SYNTHETIC_FLAT_PART_RE.match(t):
        return None
    m_c = _EXPLICIT_CHAP_TITLE_RE.search(t)
    if m_c:
        return parse_roman_or_int(m_c.group(1))
    m_l = _LEADING_NUM_CHAP_RE.match(t)
    if m_l:
        return int(m_l.group(1))
    return None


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
    schema_version: Literal[1, 2, 3] = 3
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

    def body_numbered_ordinal_map(self) -> dict[int, int]:
        """Map non-preamble body chapters (`chapter_id`) to 1..N ordinals WITHOUT counting `Phần mở đầu`/`Kết luận`."""
        mapping: dict[int, int] = {}
        ord_n = 0
        for ch in (self.body_chapters or self.chapters):
            if is_intro_or_outro_title(ch.title):
                continue
            ord_n += 1
            mapping[ch.chapter_id] = ord_n
        return mapping

    def canonical_chunk_tag(
        self,
        chunk: IndexedChunk,
        *,
        is_flat: bool = False,
        allow_synthetic_part: bool = False,
        valid_chapter_nums: set[int] | None = None,
    ) -> str:
        """Canonical truthful citation label shared across Mode 3 and Mode 4.

        Prevents `Phần mở đầu` from colliding with `Chương 1`, preserves printed numbers
        (e.g. `8. Tôi tín nhiệm bạn` -> `Chương 8`, never `ch9`), and preserves `Phần N`
        when explicitly requested on partitioned flat books.
        """
        t_raw = (chunk.chapter_title or "").strip()
        t_low = t_raw.lower()
        if is_flat and chunk.section_role == "front_matter":
            return "Đầu sách"
        if is_intro_or_outro_title(t_raw):
            if "mục lục" in t_low or "table of contents" in t_low:
                return "Mục lục"
            if "lời nói đầu" in t_low or "lời tựa" in t_low or "lời giới thiệu" in t_low:
                return t_raw.split(":")[0].strip()[:36] or "Lời nói đầu"
            if "phần mở đầu" in t_low or "mở đầu" in t_low or "dẫn nhập" in t_low:
                return "Phần mở đầu"
            if "phụ lục" in t_low or "appendix" in t_low:
                return t_raw.split(":")[0].strip()[:36] or "Phụ lục"
            if "kết luận" in t_low or "lời kết" in t_low:
                return "Kết luận"
            return t_raw.split(":")[0].strip()[:36] or "Phần cuối"
        if chunk.section_role == "front_matter":
            return "Đầu sách" if is_flat else (t_raw.split(":")[0].strip()[:36] or "Lời nói đầu")
        if chunk.section_role == "appendix":
            return t_raw.split(":")[0].strip()[:36] or "Phụ lục"
        if chunk.section_role == "back_matter":
            return t_raw.split(":")[0].strip()[:36] or "Phần cuối"

        if allow_synthetic_part and _SYNTHETIC_FLAT_PART_RE.match(t_raw):
            return t_raw
        if is_flat:
            return self.chunk_position_label(chunk)

        m_part_lbl = re.match(r"^(phần|part)\s+(\d+|[ivxlcdm]+)\b", t_raw, re.I)
        if m_part_lbl:
            return f"Phần {m_part_lbl.group(2).upper()}"

        printed = extract_printed_chapter_number(t_raw, allow_synthetic_part=False)
        if printed is not None and (not valid_chapter_nums or printed in valid_chapter_nums):
            return f"Chương {printed}"
        ord_map = self.body_numbered_ordinal_map()
        ord_n = ord_map.get(chunk.chapter_id)
        if ord_n is not None and (not valid_chapter_nums or ord_n in valid_chapter_nums):
            return f"Chương {ord_n}"
        if valid_chapter_nums:
            return f"Chương {min(valid_chapter_nums, key=lambda n: abs(n - (ord_n or chunk.chapter_id)))}"
        return f"Chương {ord_n or chunk.chapter_id}"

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
