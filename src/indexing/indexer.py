"""Vietnamese Book Indexer: TXT/PDF ingestion, TOC-guarded structure, and sub-chunking."""
from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path
from typing import Any

from src.core.think_protocol import split_sentences
from src.indexing.models import BookIndex, BookMetadata, IndexedChapter, IndexedChunk
from src.indexing.vietnamese import normalize_vietnamese_text

_CHAPTER_LINE_RE = re.compile(
    r"(?im)^\s*(?:(chương|phần|hồi|quyển|tập|chapter|part)\s+"
    r"(\d+|[ivxlcdm]+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\b([^\n]{0,90}))"
)
_PROSE_AFTER_PART_RE = re.compile(
    r"^(?:\s+(?:của|trong|này|đó|nói|giải|cho|là|đã|sẽ|đang|được|có|không|nêu|trình|bàn|kể)\b)",
    re.I,
)
_NUMBERED_LINE_RE = re.compile(r"(?m)^\s*(?:(\d{1,3}|[IVXLCDM]{1,5})\.\s+([^\n]{4,80}))$")
_MATTER_HEADING_RE = re.compile(
    r"(?im)^\s*(mục lục|table of contents|lời nói đầu|lời tựa|lời cảm ơn|lời giới thiệu|"
    r"bản quyền|phụ lục|tài liệu tham khảo|lời bạt|thư mục|chỉ mục)\b([^\n]{0,60})"
)

_FRONT_MATTER_KW = ("mục lục", "table of contents", "lời nói đầu", "lời tựa", "lời cảm ơn", "lời giới thiệu", "bản quyền")
_BACK_MATTER_KW = ("tài liệu tham khảo", "lời bạt", "thư mục", "chỉ mục")
_APPENDIX_KW = ("phụ lục", "appendix")

_ANTHOLOGY_NAME_RE = re.compile(
    r"(cau-do|câu\s*đố|tuyen-tap-tho|tuyển\s*tập\s*thơ|10-van-cau-hoi|hoi-dap|bai-thuoc|bài\s*thuốc|danh-ngon|tu-dien)",
    re.I,
)
_DIALOGUE_LINE_RE = re.compile(r'^\s*[-–—"\“\'«]')
_FICTION_CUE_RE = re.compile(
    r"\b(tiểu thuyết|truyện ngắn|nàng|chàng|hắn|lão|nhân vật|cô gái|anh chàng|thám tử|án mạng)\b",
    re.I,
)
_NONFICTION_CUE_RE = re.compile(
    r"\b(nguyên tắc|chiến lược|kinh doanh|tài chính|lịch sử|khoa học|phương pháp|quản lý|kỹ năng|nghiên cứu|tâm lý|bài học)\b",
    re.I,
)


def _infer_genre(text: str, title: str = "") -> str:
    if _ANTHOLOGY_NAME_RE.search(title):
        return "anthology"
    lines = [ln.strip() for ln in text[:30000].splitlines() if ln.strip()]
    if len(lines) >= 20:
        short_lines = sum(1 for ln in lines[:120] if len(ln.split()) <= 24)
        numbered_q = sum(1 for ln in lines[:120] if re.match(r"^(?:câu\s+)?\d+[.:)]", ln, re.I))
        if short_lines / min(len(lines), 120) >= 0.72 and numbered_q >= 8:
            return "anthology"
    opening = f"{title}\n{text[:600]}".lower()
    opening_fic_bonus = 6 if re.search(r"\b(tiểu thuyết|truyện ngắn|tiểu thuyết về|cuốn truyện|hồi ký)\b", opening) else 0
    sample = text[:50000]
    sample_words = max(1, len(sample.split()))
    scale = 1000.0 / sample_words
    sample_lines = [ln for ln in sample.splitlines() if ln.strip()]
    dial_ratio = sum(1 for ln in sample_lines if _DIALOGUE_LINE_RE.match(ln)) / max(1, len(sample_lines))
    fic_hits = len(_FICTION_CUE_RE.findall(sample)) * scale + opening_fic_bonus + (8.0 if dial_ratio >= 0.14 else 0.0)
    nonfic_hits = len(_NONFICTION_CUE_RE.findall(sample)) * scale
    return "fiction" if fic_hits > nonfic_hits else "non_fiction"


def _classify_role(title: str, raw_body: str = "") -> str:
    low = title.lower()
    if any(k in low for k in _APPENDIX_KW):
        return "appendix"
    if any(k in low for k in _FRONT_MATTER_KW):
        return "front_matter"
    if any(k in low for k in _BACK_MATTER_KW):
        return "back_matter"
    if len(raw_body.split()) <= 60 and any(k in raw_body.lower() for k in ("nhà xuất bản", "isbn", "tải ebook")):
        return "front_matter"
    return "body"


def _read_pdf_pages(path: Path, ocr_adapter: Any = None, *, min_page_chars: int = 30) -> tuple[list[str], str]:
    """Lazily read PDF pages via PyMuPDF (with margin crop) or `pypdf` fallback, with per-page OCR detection."""
    page_texts: list[str] = []
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(path))
        for page in doc:
            h = float(page.rect.height or 800.0)
            blocks = page.get_text("blocks", sort=True)
            kept = []
            for blk in blocks:
                if len(blk) < 5:
                    continue
                _, y0, _, y1, txt = blk[:5]
                # Filter running headers/footers in extreme top/bottom 7% margins
                if y1 < 0.07 * h or y0 > 0.93 * h:
                    continue
                if isinstance(txt, str) and txt.strip():
                    kept.append(txt.strip())
            page_texts.append("\n".join(kept))
        doc.close()
    except ImportError:
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(path))
            page_texts = [(p.extract_text() or "").strip() for p in reader.pages]
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot read PDF {path.name}: neither `PyMuPDF` (fitz) nor `pypdf` is installed."
            ) from exc

    n_pages = max(1, len(page_texts))
    avg_chars = sum(len(p) for p in page_texts) / n_pages
    blank_pages = sum(1 for p in page_texts if len(p.strip()) < min_page_chars)
    is_scan_or_mixed = avg_chars < min_page_chars or (n_pages >= 2 and (blank_pages / n_pages) >= 0.25)
    if is_scan_or_mixed and ocr_adapter is not None:
        ocr_pages = ocr_adapter.extract_markdown(path)
        if avg_chars < min_page_chars:
            return ocr_pages, "pdf_scan"
        # Mixed PDF: keep extracted text-layer pages, replace only empty/scanned pages
        merged = [
            (ocr_pages[i] if (i < len(ocr_pages) and len(pg.strip()) < min_page_chars) else pg)
            for i, pg in enumerate(page_texts)
        ]
        return merged, "pdf_scan"
    return page_texts, ("pdf_text" if avg_chars >= min_page_chars else "pdf_scan")


class BookIndexer:
    """Build structured, paginated, chunked `BookIndex` for any `.txt`/`.md`/`.pdf` book."""

    def __init__(
        self,
        chunk_max_words: int = 2200,
        virtual_words_per_page: int = 320,
        ocr_adapter: Any = None,
        ocr_per_page_min_chars: int = 30,
    ) -> None:
        self.chunk_max_words = max(400, chunk_max_words)
        self.virtual_words_per_page = max(150, virtual_words_per_page)
        self.ocr_adapter = ocr_adapter
        self.ocr_per_page_min_chars = max(5, int(ocr_per_page_min_chars))

    def index_file(self, file_path: str | Path, *, title: str | None = None) -> BookIndex:
        path = Path(file_path)
        if not path.is_file():
            raise FileNotFoundError(f"Book file not found: {path}")
        bid = path.stem
        book_title = title or path.stem.replace("-", " ").replace("_", " ").strip()
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            pages, fmt = _read_pdf_pages(
                path,
                ocr_adapter=self.ocr_adapter,
                min_page_chars=self.ocr_per_page_min_chars,
            )
            joined = "\n\n".join(pages)
            return self.index_text(
                joined,
                book_id=bid,
                title=book_title,
                source_path=str(path),
                input_format=fmt,
                page_texts=pages,
            )

        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("cp1252", errors="replace")
        fmt = "md" if suffix == ".md" else "txt"
        return self.index_text(
            text,
            book_id=bid,
            title=book_title,
            source_path=str(path),
            input_format=fmt,
        )

    def _split_chapters(self, norm_text: str) -> tuple[list[dict[str, Any]], str]:
        """Extract Vietnamese chapters with TOC Guard and Numbered-List Guard."""
        n_len = max(1, len(norm_text))
        candidates: list[dict[str, Any]] = []
        seen_pos: set[int] = set()

        def add_cand(pos: int, end_line_pos: int, title: str, prefix: str, explicit: bool) -> None:
            # Keep distance tight (< 5 chars) so short consecutive TOC lines (~15-24 chars) aren't swallowed.
            if any(abs(pos - p) < 5 for p in seen_pos):
                return
            seen_pos.add(pos)
            candidates.append(
                {"pos": pos, "end": end_line_pos, "title": " ".join(title.split())[:120], "prefix": prefix.lower(), "explicit": explicit}
            )

        for m in _CHAPTER_LINE_RE.finditer(norm_text):
            tail = m.group(3) or ""
            # Skip ordinary prose sentences beginning with e.g. `Phần hai của cuốn sách...`
            if tail and not tail.lstrip().startswith((":", "-", "–", "—", ".")) and _PROSE_AFTER_PART_RE.match(tail):
                continue
            prefix = f"{m.group(1)} {m.group(2)}"
            add_cand(m.start(), m.end(), m.group(0), prefix, explicit=True)

        for m in _MATTER_HEADING_RE.finditer(norm_text):
            add_cand(m.start(), m.end(), m.group(0), m.group(1), explicit=True)

        # Standalone numbered lines (`1. Title`) only accepted if median span >= 180 words (blocks quiz/QA lists).
        if len([c for c in candidates if _classify_role(c["title"]) == "body"]) < 3:
            num_hits = list(_NUMBERED_LINE_RE.finditer(norm_text))
            if 3 <= len(num_hits) <= 300:
                spans = [
                    len(norm_text[num_hits[i].end() : (num_hits[i + 1].start() if i + 1 < len(num_hits) else n_len)].split())
                    for i in range(len(num_hits))
                ]
                med_span = sorted(spans)[len(spans) // 2] if spans else 0
                if med_span >= 180:
                    for m in num_hits:
                        add_cand(m.start(), m.end(), m.group(0), m.group(1), explicit=False)

        candidates.sort(key=lambda c: c["pos"])
        if not candidates:
            return [{"title": "Phần 1: Nội dung chính", "role": "body", "start": 0, "end": n_len, "text": norm_text}], "flat"

        # TOC Guard: collapse an early compact block of headings whose prefixes reappear later in body
        # (including partial/non-consecutive TOC previews like `Chương 1, 3, 5` before `Chương 1, 2, ...`).
        toc_cutoff_idx = 0
        early_limit = max(2500, min(18000, int(n_len * 0.25)))
        if len(candidates) >= 3 and candidates[0]["pos"] < early_limit:
            run_end = 0
            saw_toc_or_repeat = False
            for idx, c in enumerate(candidates):
                if c["pos"] >= early_limit:
                    break
                nxt_pos = candidates[idx + 1]["pos"] if idx + 1 < len(candidates) else n_len
                gap_words = len(norm_text[c["end"] : nxt_pos].split())
                has_later_repeat = any(other["prefix"] == c["prefix"] for other in candidates[idx + 1 :])
                is_front_label = _classify_role(c["title"]) == "front_matter"
                if gap_words <= 65 and (is_front_label or has_later_repeat):
                    run_end = idx + 1
                    if "mục lục" in c["prefix"] or "table of contents" in c["prefix"] or has_later_repeat:
                        saw_toc_or_repeat = True
                else:
                    break
            if saw_toc_or_repeat and run_end >= 2:
                toc_cutoff_idx = run_end

        sections: list[dict[str, Any]] = []
        if toc_cutoff_idx > 0:
            toc_end_pos = candidates[toc_cutoff_idx]["pos"]
            if candidates[0]["pos"] > 0 or toc_end_pos > 0:
                sections.append(
                    {
                        "title": "Mục lục & Phần mở đầu",
                        "role": "front_matter",
                        "start": 0,
                        "end": toc_end_pos,
                        "text": norm_text[:toc_end_pos].strip(),
                    }
                )
            active_cands = candidates[toc_cutoff_idx:]
        else:
            if candidates[0]["pos"] > 0:
                pre_txt = norm_text[: candidates[0]["pos"]].strip()
                if len(pre_txt.split()) >= 15:
                    sections.append(
                        {
                            "title": "Phần mở đầu",
                            "role": _classify_role("Phần mở đầu", pre_txt),
                            "start": 0,
                            "end": candidates[0]["pos"],
                            "text": pre_txt,
                        }
                    )
            active_cands = candidates

        # Deduplicate remaining identical early chapter headers caused by malformed TOC without triggering run_end
        seen_body_prefixes: set[str] = set()
        for idx, c in enumerate(active_cands):
            nxt_pos = active_cands[idx + 1]["pos"] if idx + 1 < len(active_cands) else n_len
            seg = norm_text[c["pos"] : nxt_pos].strip()
            seg_words = len(seg.split())
            role = _classify_role(c["title"], seg)
            if role == "body" and seg_words < 20 and c["prefix"] in seen_body_prefixes:
                role = "front_matter"
            if role == "body" and seg_words >= 40:
                seen_body_prefixes.add(c["prefix"])
            if seg:
                sections.append({"title": c["title"], "role": role, "start": c["pos"], "end": nxt_pos, "text": seg})

        body_count = sum(1 for s in sections if s["role"] == "body")
        # Regression fix (v3.6 Bug A): if a book has e.g. only `Lời nói đầu` and no `Chương N` headings,
        # avoid leaving zero `body` sections (which caused Mode 4 BM25 role-filtering to return 0 hits).
        if body_count == 0 and sections:
            promotable = [
                s for s in sections
                if len(s["text"].split()) >= 80
                and not any(k in s["title"].lower() for k in ("mục lục", "table of contents", "tài liệu tham khảo", "chỉ mục"))
            ]
            if not promotable:
                promotable = [max(sections, key=lambda s: len(s["text"].split()))]
            for s in promotable:
                s["role"] = "body"
            body_count = sum(1 for s in sections if s["role"] == "body")

        if body_count >= 2:
            return sections, "chaptered"
        return sections, "flat"

    def _partition_flat_body(self, sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Partition overly large flat body sections on paragraph boundaries."""
        max_sec_words = self.chunk_max_words * 2
        out: list[dict[str, Any]] = []
        part_idx = 1
        for sec in sections:
            words = sec["text"].split()
            if sec["role"] != "body" or len(words) <= max_sec_words:
                out.append(sec)
                continue
            paras = [p.strip() for p in sec["text"].split("\n\n") if p.strip()]
            buf: list[str] = []
            buf_w = 0
            cur_start = sec["start"]
            for p in paras:
                pw = len(p.split())
                if buf and buf_w + pw > max_sec_words:
                    chunk_txt = "\n\n".join(buf)
                    out.append(
                        {
                            "title": f"Phần {part_idx}",
                            "role": "body",
                            "start": cur_start,
                            "end": min(sec["end"], cur_start + len(chunk_txt)),
                            "text": chunk_txt,
                        }
                    )
                    part_idx += 1
                    cur_start = min(sec["end"], cur_start + len(chunk_txt) + 2)
                    buf = [p]
                    buf_w = pw
                else:
                    buf.append(p)
                    buf_w += pw
            if buf:
                chunk_txt = "\n\n".join(buf)
                out.append(
                    {
                        "title": f"Phần {part_idx}",
                        "role": "body",
                        "start": cur_start,
                        "end": sec["end"],
                        "text": chunk_txt,
                    }
                )
                part_idx += 1
        return out

    def _split_text_into_chunks(self, text: str) -> list[str]:
        """Split a chapter cleanly into `<= chunk_max_words` pieces on paragraph/sentence boundaries."""
        if len(text.split()) <= self.chunk_max_words:
            return [text.strip()] if text.strip() else []

        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        units: list[str] = []
        for p in paras:
            if len(p.split()) <= self.chunk_max_words:
                units.append(p)
            else:
                units.extend(split_sentences(p))

        chunks: list[str] = []
        buf: list[str] = []
        buf_w = 0
        for u in units:
            uw = len(u.split())
            if uw > self.chunk_max_words:
                if buf:
                    chunks.append("\n\n".join(buf))
                    buf, buf_w = [], 0
                wlist = u.split()
                for i in range(0, len(wlist), self.chunk_max_words):
                    chunks.append(" ".join(wlist[i : i + self.chunk_max_words]))
                continue
            if buf and buf_w + uw > self.chunk_max_words:
                chunks.append("\n\n".join(buf))
                buf = [u]
                buf_w = uw
            else:
                buf.append(u)
                buf_w += uw
        if buf:
            chunks.append("\n\n".join(buf))
        return chunks

    def index_text(
        self,
        text: str,
        *,
        book_id: str,
        title: str | None = None,
        source_path: str = "",
        input_format: str = "txt",
        page_texts: list[str] | None = None,
    ) -> BookIndex:
        content_sha = hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()
        # Normalize per-page before joining so PDF page character spans never drift.
        page_spans: list[tuple[int, int, int]] = []
        if page_texts:
            norm_pages = [normalize_vietnamese_text(pg) for pg in page_texts]
            cursor = 0
            for idx, clean_pg in enumerate(norm_pages, 1):
                end_pos = cursor + len(clean_pg)
                page_spans.append((cursor, end_pos, idx))
                cursor = end_pos + 2
            norm_text = "\n\n".join(norm_pages).strip()
            estimated_page = False
            page_count = max(1, len(page_texts))
        else:
            norm_text = normalize_vietnamese_text(text)
            estimated_page = True
            total_w = max(1, len(norm_text.split()))
            page_count = max(1, math.ceil(total_w / self.virtual_words_per_page))
        book_title = title or book_id.replace("-", " ").replace("_", " ").strip()
        genre = _infer_genre(norm_text, book_title)

        total_chars = max(1, len(norm_text))

        def span_to_pages(c_start: int, c_end: int) -> tuple[int, int]:
            if page_spans:
                matched = [pg for s, e, pg in page_spans if e >= c_start and s <= c_end]
                if matched:
                    return matched[0], matched[-1]
            p_s = max(1, min(page_count, int((c_start / total_chars) * page_count) + 1))
            p_e = max(p_s, min(page_count, int((c_end / total_chars) * page_count) + 1))
            return p_s, p_e

        raw_sections, structure_type = self._split_chapters(norm_text)
        if structure_type == "flat":
            raw_sections = self._partition_flat_body(raw_sections)

        chapters: list[IndexedChapter] = []
        chunks: list[IndexedChunk] = []
        for ch_idx, sec in enumerate(raw_sections, 1):
            p_s, p_e = span_to_pages(sec["start"], sec["end"])
            sec_words = len(sec["text"].split())
            sub_texts = self._split_text_into_chunks(sec["text"])
            if not sub_texts:
                continue

            ch_chunk_ids: list[str] = []
            local_cursor = sec["start"]
            n_sub = len(sub_texts)
            for s_idx, sub in enumerate(sub_texts):
                cid = f"c{ch_idx:03d}_k{s_idx:03d}"
                sub_len = len(sub)
                cp_s, cp_e = span_to_pages(local_cursor, min(sec["end"], local_cursor + sub_len))
                local_cursor += sub_len + 2
                sw = len(sub.split())
                ctx_header = f"[Sách: {book_title} | {sec['title']} | Tr. {cp_s}–{cp_e}]"
                chunks.append(
                    IndexedChunk(
                        chunk_id=cid,
                        chapter_id=ch_idx,
                        chapter_title=sec["title"],
                        chunk_index_in_chapter=s_idx,
                        total_chunks_in_chapter=n_sub,
                        section_role=sec["role"],
                        page_start=cp_s,
                        page_end=cp_e,
                        word_count=sw,
                        est_tokens=int(sw * 1.35),
                        contextual_header=ctx_header,
                        text=sub,
                    )
                )
                ch_chunk_ids.append(cid)

            chapters.append(
                IndexedChapter(
                    chapter_id=ch_idx,
                    title=sec["title"],
                    section_role=sec["role"],
                    page_start=p_s,
                    page_end=p_e,
                    word_count=sec_words,
                    est_tokens=int(sec_words * 1.35),
                    char_start=sec["start"],
                    char_end=sec["end"],
                    chunk_ids=ch_chunk_ids,
                )
            )

        body_count = sum(1 for c in chapters if c.section_role == "body")
        if structure_type == "chaptered" and body_count < 2:
            structure_type = "flat"

        total_words = len(norm_text.split())
        meta = BookMetadata(
            book_id=book_id,
            title=book_title,
            source_path=source_path,
            content_sha256=content_sha,
            input_format=input_format,  # type: ignore[arg-type]
            estimated_page=estimated_page,
            page_count=page_count,
            total_words=total_words,
            est_tokens=int(total_words * 1.35),
            genre=genre,  # type: ignore[arg-type]
            structure_type=structure_type,  # type: ignore[arg-type]
            has_front_back_matter=any(c.section_role in ("front_matter", "back_matter") for c in chapters),
            toc_count=body_count if structure_type == "chaptered" else 0,
        )
        return BookIndex(metadata=meta, chapters=chapters, chunks=chunks)
