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
    r"^(?:\s+(?:của|trong|này|đó|nói|giải|cho|là|đã|sẽ|đang|được|có|không|nêu|trình|bàn|kể|"
    r"khám phá|thảo luận|giới thiệu|tập trung|phân tích|chỉ ra|đề cập|mô tả|xem xét|mang đến|"
    r"giúp|làm rõ|quyển sách|cuốn sách|tác giả|bàn về|hướng dẫn|đưa ra|nhấn mạnh|kể về|"
    r"tổng kết|trình bày|đặt ra)\b)",
    re.I,
)
_CHAP_NUM_PREFIX_RE = re.compile(
    r"^\s*(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+|[ivxlcdm]+)\b",
    re.I,
)
_ROMAN_VAL = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_NUMBERED_LINE_RE = re.compile(r"(?m)^\s*(?:(\d{1,3}|[IVXLCDM]{1,5})\.\s+([^\n]{4,80}))$")
_TIME_AFTER_HOI_RE = re.compile(
    r"^\s*hồi\s+\d{1,2}\s+(?:giờ|phút|giây|sáng|trưa|chiều|tối|đêm|hôm|ngày|tháng|năm)\b",
    re.I,
)
_INITIALS_AFTER_ROMAN_RE = re.compile(r"^[IVXLCDM]{1,4}\.\s+[A-ZÀ-ỸĐ]\.\s+")
_DIRECTIVE_VERB_RE = re.compile(
    r"\b(?:phải|cần|sẽ|đã|được|đang|sẵn\s+sàng|tăng\s+cường|bảo\s+vệ|chuyển|trả\s+lại|cấp\s+phát|"
    r"thi\s+hành|thực\s+hiện|tấn\s+công|tiến\s+hành|quyết\s+định|gọi\s+dây|báo\s+cáo|ra\s+lệnh)\b",
    re.I,
)
_MATTER_HEADING_RE = re.compile(
    r"(?im)^\s*(mục lục|table of contents|lời nói đầu|lời tựa|lời cảm ơn|lời giới thiệu|"
    r"bản quyền|phụ lục|tài liệu tham khảo|lời bạt|thư mục|chỉ mục)\b([^\n]{0,60})"
)

_FRONT_MATTER_KW = ("mục lục", "table of contents", "lời nói đầu", "lời tựa", "lời cảm ơn", "lời giới thiệu", "bản quyền")
_BACK_MATTER_KW = ("tài liệu tham khảo", "lời bạt", "thư mục", "chỉ mục")
_APPENDIX_KW = ("phụ lục", "appendix")
_GLUED_TITLE_BOUNDARY_RE = re.compile(
    r"^(.*?[a-zà-ỹđ0-9)\"”’])([A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ][a-zà-ỹđ].{20,})$"
)
_GLUED_ALLCAPS_TITLE_RE = re.compile(
    r"^((?:CHƯƠNG|PHẦN|PHỤ LỤC|HỒI|QUYỂN|TẬP)\s+[\dIVXLCDM]+(?:\s+[A-ZÀ-ỸĐ0-9–—\-:.,!?&/()]{1,20})+)([A-ZÀ-ỸĐ][a-zà-ỹđ].{20,})$"
)


def _parse_heading_number(title: str) -> int | None:
    m = _CHAP_NUM_PREFIX_RE.match(title or "")
    if not m:
        return None
    tok = m.group(1).strip().lower()
    if tok.isdigit():
        return int(tok)
    total, prev = 0, 0
    for ch in reversed(tok):
        val = _ROMAN_VAL.get(ch)
        if val is None:
            return None
        total = total - val if val < prev else total + val
        prev = val
    return total if total > 0 else None

_ANTHOLOGY_NAME_RE = re.compile(
    r"(cau[\s_-]*do|tuyen[\s_-]*tap|10[\s_-]*van[\s_-]*cau[\s_-]*hoi|hoi[\s_-]*dap|bai[\s_-]*thuoc|danh[\s_-]*ngon|tu[\s_-]*dien)",
    re.I,
)
_DIALOGUE_LINE_RE = re.compile(r'^\s*[-–—"\“\'«]')
_FICTION_CUE_RE = re.compile(
    r"\b(tiểu thuyết|truyện ngắn|nàng|chàng|hắn|lão|nhân vật|cô gái|anh chàng|thám tử|án mạng)\b",
    re.I,
)
_NONFICTION_CUE_RE = re.compile(
    r"\b(nguyên tắc|chiến lược|kinh doanh|tài chính|lịch sử|khoa học|phương pháp|quản lý|kỹ năng|nghiên cứu|"
    r"tâm lý|bài học|ngụy biện|lập luận|quyển sách này|cuốn sách này|mục đích của|lời khuyên|quy trình|"
    r"bước 1|độc giả|áp dụng|tư duy|lãnh đạo|đầu tư|giao tiếp|thành công|quản trị|phê bình|lý luận|"
    r"tác giả viết|nghệ thuật viết|chữa bệnh|dinh dưỡng|triết lý|thực dưỡng|những điều bạn nên biết)\b",
    re.I,
)
_ANALYTICAL_FICTION_TITLE_RE = re.compile(
    r"\b((?:viet|viết)\s+(?:va|và)\s+(?:doc|đọc)\s+(?:tieu\s*thuyet|tiểu\s+thuyết)|"
    r"nghệ\s+thuật\s+tiểu\s+thuyết|nghe\s+thuat\s+tieu\s+thuyet|"
    r"lý\s+luận|ly\s+luan|phê\s+bình|phe\s+binh|cách\s+viết|kỹ\s+thuật\s+viết)\b",
    re.I,
)
_MATTER_PROSE_CLAUSE_RE = re.compile(
    r"\b(gửi\s+đến|vì\s+nỗ\s+lực|của\s+tôi|đến\s+các|xin\s+cảm\s+ơn|trân\s+trọng\s+cảm\s+ơn|dành\s+cho)\b",
    re.I,
)
_LIST_ENTRY_LINE_RE = re.compile(
    r"^\s*(?:bài|câu|mục|chương|phần|điều|phương pháp|bí quyết)\s*\d+\s*[:.)\-–—]|^\s*\d{1,3}[.:)]\s+\S",
    re.I,
)


def _infer_genre(text: str, title: str = "") -> str:
    if _ANTHOLOGY_NAME_RE.search(title):
        return "anthology"
    lines = [ln.strip() for ln in text[:30000].splitlines() if ln.strip()]
    if len(lines) >= 20:
        sample_ln = lines[:120]
        short_lines = sum(1 for ln in sample_ln if len(ln.split()) <= 24)
        numbered_q = sum(1 for ln in sample_ln if re.match(r"^(?:câu|bài)\s+\d+[.:)]|^\d+[.:)]", ln, re.I))
        med_words = sorted(len(ln.split()) for ln in sample_ln)[len(sample_ln) // 2]
        if short_lines / len(sample_ln) >= 0.72 and numbered_q >= 8 and med_words <= 14:
            return "anthology"
    opening = f"{title}\n{text[:600]}".lower()
    is_meta_literary = bool(_ANALYTICAL_FICTION_TITLE_RE.search(opening))
    if not is_meta_literary:
        from src.indexing.vietnamese import strip_vi_accents as _sva
        is_meta_literary = bool(_ANALYTICAL_FICTION_TITLE_RE.search(_sva(opening)))
    if is_meta_literary:
        return "non_fiction"
    opening_fic_bonus = (
        0
        if is_meta_literary
        else (6 if re.search(r"\b(tiểu thuyết|truyện ngắn|cuốn truyện|hồi ký)\b", opening) else 0)
    )
    sample = text[:50000]
    sample_words = max(1, len(sample.split()))
    scale = 1000.0 / sample_words
    sample_lines = [ln for ln in sample.splitlines() if ln.strip()]
    dial_ratio = sum(1 for ln in sample_lines if _DIALOGUE_LINE_RE.match(ln)) / max(1, len(sample_lines))
    fic_hits = len(_FICTION_CUE_RE.findall(sample)) * scale + opening_fic_bonus + (8.0 if (dial_ratio >= 0.14 and not is_meta_literary) else 0.0)
    nonfic_hits = len(_NONFICTION_CUE_RE.findall(sample)) * scale + (6.0 if is_meta_literary else 0.0)
    if re.search(r"\b(quyển sách này|cuốn sách này|mục đích của cuốn sách|mục đích của quyển sách)\b", sample[:6000], re.I):
        nonfic_hits += 5.0
    # Also check inline `nghệ thuật viết` / `viết và đọc tiểu thuyết` inside the first 500 chars
    if re.search(r"\b(viết\s+và\s+đọc\s+tiểu\s+thuyết|nghệ\s+thuật\s+viết\s+và\s+đọc|tư\s+duy\s+phân\s+tích)\b", opening):
        nonfic_hits += 8.0
    if is_meta_literary:
        nonfic_hits += 8.0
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
        """Extract Vietnamese chapters with universal TOC Guard, Glued-Body Rescue, and Prose Guard."""
        n_len = max(1, len(norm_text))
        total_doc_words = max(1, len(norm_text.split()))
        candidates: list[dict[str, Any]] = []
        seen_pos: set[int] = set()

        def _is_prose_heading_line(full_line: str, tail: str) -> bool:
            stripped = full_line.strip()
            if _TIME_AFTER_HOI_RE.match(stripped):
                return True
            # Reject wrapped inline cross-references like `Chương 8).`, `chương 4, 5 và 6)`, `Chương 4) vào ngày...`, `Chương 10,`
            tail_s = (tail or "").lstrip()
            if tail_s.startswith((")", "]", ",")) or re.match(r"^(?:,\s*\d+|và\s+\d+|đến\s+\d+)\b", tail_s, re.I):
                return True
            if re.match(r"^(?:chương|phần|hồi|quyển|tập)\s+\d+(?:\s*,\s*\d+)*\s+(?:và|hoặc|đến)\s+\d+\)?", stripped, re.I):
                return True
            if stripped.endswith((",", ");", ").")):
                return True
            if re.search(r"\b(?:chương|phần)\s+\d+\s*\)", stripped[:20], re.I):
                return True
            words = stripped.split()
            if len(words) > 18 and stripped.rstrip().endswith((".", "!", "?")):
                prefix_before_sep = re.split(r"[:\-–—]", stripped, maxsplit=1)[0]
                if ":" not in prefix_before_sep and len(prefix_before_sep.split()) > 6:
                    return True
            if len(words) >= 8 and stripped.rstrip().endswith((".", "”", "\"", "’", ",")) and ":" not in stripped[:22]:
                return True
            has_explicit_sep = bool(
                re.match(r"^(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(?:\d+|[ivxlcdm]+)\s*[:.\-–—]\s*\S", stripped, re.I)
            )
            if (
                len(words) >= 7
                and _DIRECTIVE_VERB_RE.search(stripped)
                and ":" not in stripped[:22]
                and not (has_explicit_sep and len(words) <= 16 and not stripped.endswith((".", "”", "\"", ";", ",")))
            ):
                return True
            if tail and not tail.lstrip().startswith((":", "-", "–", "—", ".")) and _PROSE_AFTER_PART_RE.match(tail):
                return True
            return False

        def add_cand(pos: int, end_line_pos: int, title: str, prefix: str, explicit: bool) -> None:
            # Keep distance tight (< 5 chars) so short consecutive TOC lines (~15-24 chars) aren't swallowed.
            if any(abs(pos - p) < 5 for p in seen_pos):
                return
            seen_pos.add(pos)
            clean_title = " ".join(title.split())[:120]
            # Clean glued ALL-CAPS heading -> prose boundary (e.g., `CHƯƠNG VI ...CỐT CÁNKhông có...`)
            m_all = _GLUED_ALLCAPS_TITLE_RE.match(clean_title)
            if m_all:
                clean_title = m_all.group(1).strip()
            else:
                m_gl = _GLUED_TITLE_BOUNDARY_RE.match(clean_title)
                if m_gl and any(k in m_gl.group(1).lower() for k in ("phụ lục", "bản quyền", "lời nhà xuất bản", "lời cảm ơn", "mục lục")):
                    clean_title = m_gl.group(1).strip()
            candidates.append(
                {"pos": pos, "end": end_line_pos, "title": clean_title, "prefix": prefix.lower(), "explicit": explicit}
            )

        for m in _CHAPTER_LINE_RE.finditer(norm_text):
            tail = m.group(3) or ""
            # Advance past leading newlines consumed by `^\s*` so `full_line` is never empty!
            line_start = m.start()
            while line_start < n_len and norm_text[line_start] in "\r\n":
                line_start += 1
            line_end = norm_text.find("\n", line_start)
            full_line = norm_text[line_start : (line_end if line_end >= 0 else n_len)].strip()
            if _is_prose_heading_line(full_line, tail):
                continue
            prefix = f"{m.group(1)} {m.group(2)}"
            add_cand(line_start, m.end(), m.group(0), prefix, explicit=True)

        for m in _MATTER_HEADING_RE.finditer(norm_text):
            line_start = m.start()
            while line_start < n_len and norm_text[line_start] in "\r\n":
                line_start += 1
            line_end = norm_text.find("\n", line_start)
            full_line = norm_text[line_start : (line_end if line_end >= 0 else n_len)].strip()
            # Keep short standalone matter headings (`Mục lục`, `Lời nói đầu`, `Bản quyền ...`).
            # Reject prose sentences starting with matter words (e.g. `Lời cảm ơn gửi đến Jay và Rich vì...`).
            if len(full_line.split()) > 10:
                continue
            if _MATTER_PROSE_CLAUSE_RE.search(full_line) or ("," in full_line and len(full_line.split()) > 5):
                continue
            if len(full_line.split()) > 6 and full_line.endswith((".", "!", "?")):
                continue
            add_cand(line_start, m.end(), m.group(0), m.group(1), explicit=True)

        # Standalone numbered lines (`1. Title`) only accepted if title-like AND median span >= 180 words
        # (blocks quiz/QA lists, initials like `I. V. Xta-lin.`, and numbered directive sentences ending in `.`/`”`).
        if len([c for c in candidates if _classify_role(c["title"]) == "body"]) < 3:
            raw_num_hits = list(_NUMBERED_LINE_RE.finditer(norm_text))
            num_hits: list[re.Match[str]] = []
            for m in raw_num_hits:
                ln_txt = m.group(0).strip()
                ln_body = (m.group(2) or "").strip()
                if _INITIALS_AFTER_ROMAN_RE.match(ln_txt):
                    continue
                if ln_txt.endswith((".", "”", "\"", "’", ";", ",")) and (
                    len(ln_body.split()) >= 5 or _DIRECTIVE_VERB_RE.search(ln_body)
                ):
                    continue
                if ln_txt.endswith((".", "”", "\"")) and len(m.group(1)) <= 2 and m.group(1).isupper() and "." in ln_body:
                    continue
                if len(ln_body.split()) >= 7 and _DIRECTIVE_VERB_RE.search(ln_body):
                    continue
                # Reject numbered items preceded inside a quotation or colon-introduced directive block
                prev_ctx = norm_text[max(0, m.start() - 120) : m.start()].rstrip()
                if prev_ctx.endswith(":") and len(ln_body.split()) >= 5:
                    continue
                num_hits.append(m)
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
            is_catalog = False
            if total_doc_words < 4000:
                non_empty_lines = [ln.strip() for ln in norm_text.splitlines() if ln.strip()]
                if len(non_empty_lines) >= 20:
                    short_list_hits = sum(
                        1 for ln in non_empty_lines if len(ln.split()) <= 16 and (_LIST_ENTRY_LINE_RE.match(ln) or len(ln.split()) <= 12)
                    )
                    med_ln_w = sorted(len(ln.split()) for ln in non_empty_lines)[len(non_empty_lines) // 2]
                    if short_list_hits / len(non_empty_lines) >= 0.65 and med_ln_w <= 14:
                        is_catalog = True
                if not is_catalog:
                    inline_entries = len(re.findall(r"\b(?:Bài|Câu|Mục)\s+\d+\s*[:.)]", norm_text, re.I))
                    if inline_entries >= 15 and (total_doc_words / max(1, inline_entries)) <= 22:
                        is_catalog = True
            sec_out: dict[str, Any] = {
                "title": "Nội dung chính" if is_catalog else "Phần 1: Nội dung chính",
                "role": "body",
                "start": 0,
                "end": n_len,
                "text": norm_text,
            }
            if is_catalog:
                sec_out["_is_thin"] = True
            return [sec_out], "flat"

        def _span_words(idx: int) -> int:
            nxt_pos = candidates[idx + 1]["pos"] if idx + 1 < len(candidates) else n_len
            return len(norm_text[candidates[idx]["end"] : nxt_pos].split())

        # Universal TOC Block Collapse: find ANY contiguous run of >= 3 candidates (front, mid, or end)
        # whose inter-heading spans are compact (< 45w, median < 35w) — plus glued final-TOC-entry rescue!
        n_cands = len(candidates)
        cand_spans = [_span_words(i) for i in range(n_cands)]
        skip_indices: set[int] = set()
        toc_blocks: list[tuple[int, int, str]] = []  # (start_idx, end_idx_exclusive, role)
        rescued_glued_titles: dict[int, str] = {}

        i = 0
        while i < n_cands:
            j = i
            run_spans: list[int] = []
            while j < n_cands and cand_spans[j] < 45:
                run_spans.append(cand_spans[j])
                j += 1
            # Also include one immediately following entry if it looks like a TOC label glued onto body text
            # (e.g., `CHƯƠNG 21. ...`, `PHỤ LỤC 2Lời nhà xuất bản`, `CHƯƠNG VI ...Không có...`)
            glued_end_idx: int | None = None
            if len(run_spans) >= 2 and j < n_cands:
                nxt_line_end = norm_text.find("\n", candidates[j]["pos"])
                nxt_full_line = norm_text[candidates[j]["pos"] : (nxt_line_end if nxt_line_end >= 0 else n_len)]
                nxt_is_glued = bool(
                    _GLUED_ALLCAPS_TITLE_RE.match(nxt_full_line)
                    or _GLUED_TITLE_BOUNDARY_RE.match(nxt_full_line)
                    or _classify_role(candidates[j]["title"]) in ("front_matter", "back_matter", "appendix")
                    or (j == i + len(run_spans) and cand_spans[j] >= max(500, int(0.20 * total_doc_words)))
                )
                if cand_spans[j] >= max(500, int(0.20 * total_doc_words)) and (
                    nxt_is_glued or len(run_spans) >= 3
                ):
                    glued_end_idx = j
                    # Check if the candidate itself is actually a copyright/TOC/appendix glue header
                    cand_role = _classify_role(candidates[j]["title"])
                    if cand_role in ("front_matter", "back_matter", "appendix") or "lời nhà xuất bản" in candidates[j]["title"].lower():
                        rescued_glued_titles[j] = "Nội dung chính"
                elif cand_spans[j] < 65:
                    # Include compact final trailing TOC entry
                    run_spans.append(cand_spans[j])
                    j += 1

            total_run = len(run_spans)
            med_run = sorted(run_spans)[total_run // 2] if run_spans else 999
            run_has_toc_cue = any(
                "mục lục" in candidates[k]["title"].lower()
                or "table of contents" in candidates[k]["title"].lower()
                or any(candidates[m]["prefix"] == candidates[k]["prefix"] for m in range(n_cands) if m != k)
                for k in range(i, j)
            )
            # Collapse TOC run, AND handle glued body sections that start with metadata/TOC
            if (total_run >= 3 and med_run < 35) or (total_run >= 2 and med_run < 35 and run_has_toc_cue):
                block_start_pos = candidates[i]["pos"]
                block_role = "front_matter" if (block_start_pos / n_len) < 0.35 else (
                    "back_matter" if (block_start_pos / n_len) >= 0.65 else "front_matter"
                )
                if glued_end_idx is not None:
                    rescued_glued_titles.setdefault(glued_end_idx, candidates[glued_end_idx]["title"])
                toc_blocks.append((i, j, block_role))
                skip_indices.update(range(i, j))
                i = j
                continue
            i += 1

        # Build sections from non-TOC candidates + collapsed TOC blocks
        sections: list[dict[str, Any]] = []
        block_by_start = {b[0]: b for b in toc_blocks}

        # Preserve leading text before first candidate if substantive
        if candidates[0]["pos"] > 0:
            pre_txt = norm_text[: candidates[0]["pos"]].strip()
            if len(pre_txt.split()) >= 15:
                first_block = block_by_start.get(0)
                if first_block and first_block[2] == "front_matter":
                    # Leading text before front TOC may be pure metadata or actual story (like `franny`).
                    # Check if pre_txt is copyright/ebook metadata or real prose.
                    is_meta = len(pre_txt.split()) < 150 and any(
                        k in pre_txt.lower() for k in ("nhà xuất bản", "ebook", "tác giả", "dịch giả", "bản quyền", "thể loại", "phát hành")
                    )
                    sections.append(
                        {
                            "title": "Mục lục & Phần mở đầu" if is_meta else "Phần mở đầu",
                            "role": "front_matter" if is_meta else "body",
                            "start": 0,
                            "end": candidates[0]["pos"],
                            "text": pre_txt,
                        }
                    )
                else:
                    sections.append(
                        {
                            "title": "Phần mở đầu",
                            "role": _classify_role("Phần mở đầu", pre_txt),
                            "start": 0,
                            "end": candidates[0]["pos"],
                            "text": pre_txt,
                        }
                    )

        seen_body_prefixes: set[str] = set()
        idx = 0
        while idx < n_cands:
            if idx in block_by_start:
                b_start, b_end, b_role = block_by_start[idx]
                pos_s = candidates[b_start]["pos"]
                pos_e = candidates[b_end]["pos"] if b_end < n_cands else n_len
                seg = norm_text[pos_s:pos_e].strip()
                if seg:
                    label = "Mục lục & Phần mở đầu" if b_role == "front_matter" else "Mục lục cuối sách"
                    sections.append({"title": label, "role": b_role, "start": pos_s, "end": pos_e, "text": seg})
                idx = b_end
                continue
            if idx in skip_indices:
                idx += 1
                continue

            c = candidates[idx]
            nxt_pos = candidates[idx + 1]["pos"] if idx + 1 < n_cands else n_len
            seg = norm_text[c["pos"] : nxt_pos].strip()
            seg_words = len(seg.split())
            title_out = rescued_glued_titles.get(idx, c["title"])
            role = "body" if idx in rescued_glued_titles else _classify_role(c["title"], seg)
            if idx in rescued_glued_titles:
                # If glued heading line contains copyright/TOC prefix followed by prose, strip the header prefix cleanly
                line_nl = seg.find("\n")
                if line_nl >= 0:
                    first_ln = seg[:line_nl].strip()
                    rest = seg[line_nl + 1 :].strip()
                    if any(k in first_ln.lower() for k in ("bản quyền", "phụ lục", "lời nhà xuất bản", "mục lục")):
                        if title_out == "Nội dung chính" and len(rest.split()) >= 100:
                            seg = rest
                            seg_words = len(seg.split())
                    else:
                        m_gl_all = _GLUED_ALLCAPS_TITLE_RE.match(first_ln)
                        if m_gl_all and len(rest.split()) >= 50:
                            title_out = m_gl_all.group(1).strip()
                            seg = f"{m_gl_all.group(2).strip()}\n{rest}"
                            seg_words = len(seg.split())
            if role == "body" and seg_words < 20 and c["prefix"] in seen_body_prefixes:
                role = "front_matter"
            if role == "body" and seg_words >= 40:
                seen_body_prefixes.add(c["prefix"])
            if role == "body" and c.get("explicit") and _parse_heading_number(title_out) is not None and len(title_out.split()) <= 3:
                seg_lines = [ln.strip() for ln in seg.splitlines() if ln.strip()]
                if len(seg_lines) >= 2:
                    nxt_ln = seg_lines[1]
                    nxt_words = nxt_ln.split()
                    if (
                        2 <= len(nxt_words) <= 12
                        and not nxt_ln.endswith((".", "!", "?", ";"))
                        and not _CHAPTER_LINE_RE.match(nxt_ln)
                        and not _MATTER_HEADING_RE.match(nxt_ln)
                        and not nxt_ln.startswith(("-", "–", "—", "\"", "“", "'"))
                    ):
                        title_out = f"{title_out} {nxt_ln}"[:100]
            if seg:
                sections.append({"title": title_out, "role": role, "start": c["pos"], "end": nxt_pos, "text": seg})
            idx += 1

        # Oversized Non-Body Protection (`DROPPED_BODY` invariant): never discard >=20% of book as non-body!
        all_words = sum(len(s["text"].split()) for s in sections)
        body_words = sum(len(s["text"].split()) for s in sections if s["role"] == "body")
        if all_words > 0 and body_words < int(0.70 * all_words):
            big_non_body = sorted(
                (
                    (idx_s, s, len(s["text"].split()))
                    for idx_s, s in enumerate(sections)
                    if s["role"] in ("front_matter", "back_matter", "appendix")
                ),
                key=lambda x: -x[2],
            )
            min_rescue = max(600, int(0.20 * all_words))
            for _, sec, sw in big_non_body:
                if body_words >= int(0.70 * all_words):
                    break
                if sw >= min_rescue or (body_words == 0 and sw >= 100):
                    sec["role"] = "body"
                    low_t = sec["title"].lower()
                    if any(k in low_t for k in ("bản quyền", "mục lục", "table of contents", "phụ lục")):
                        first_ln = sec["text"].splitlines()[0].strip() if sec["text"].splitlines() else ""
                        if "mục lục" in first_ln.lower() or "bản quyền" in first_ln.lower():
                            sec["title"] = "Nội dung chính"
                    elif any(k in low_t for k in ("lời giới thiệu", "lời nói đầu", "lời tựa")) and sw >= max(3000, int(0.45 * all_words)):
                        # Glued preface heading swallowed the whole book body (e.g. `CanVuong` 32,988w under `Lời giới thiệu`).
                        sec["title"] = "Nội dung chính"
                    body_words += sw

        # Thin / TOC-only book guard: collapse tiny fragmented TOC entries so LLM won't hallucinate chapters
        # Notice: `sections` might have collapsed a TOC-only book into a single `front_matter` section (like `tuong-tu-ac-quy`)
        # before the oversized non-body check promoted it to `body`! Check `is_thin` using both original and promoted counts.
        body_secs = [s for s in sections if s["role"] == "body"]
        tiny_body_secs = [s for s in body_secs if len(s["text"].split()) < 40]
        is_toc_only_book = False
        if (all_words < 1200 and len(candidates) >= 8 and (len(candidates) / max(1, all_words / 20)) >= 0.8):
            is_toc_only_book = True
        # Detect short list/catalog-only books (e.g. 206 recipes TOC without body paragraphs)
        if all_words < 4000:
            non_empty_lines = [ln.strip() for ln in norm_text.splitlines() if ln.strip()]
            if len(non_empty_lines) >= 20:
                short_list_hits = sum(
                    1 for ln in non_empty_lines if len(ln.split()) <= 16 and (_LIST_ENTRY_LINE_RE.match(ln) or len(ln.split()) <= 12)
                )
                med_ln_w = sorted(len(ln.split()) for ln in non_empty_lines)[len(non_empty_lines) // 2]
                if short_list_hits / len(non_empty_lines) >= 0.65 and med_ln_w <= 14:
                    is_toc_only_book = True
            # Also catch unwrapped single-line catalogs packed with >=15 `Bài N:` entries
            if not is_toc_only_book:
                inline_entries = len(re.findall(r"\b(?:Bài|Câu|Mục)\s+\d+\s*[:.)]", norm_text, re.I))
                if inline_entries >= 15 and (all_words / max(1, inline_entries)) <= 22:
                    is_toc_only_book = True

        if (all_words < 3000 and len(body_secs) >= 3 and len(tiny_body_secs) / max(1, len(body_secs)) >= 0.60):
            is_toc_only_book = True
            non_body = [s for s in sections if s["role"] != "body"]
            merged_txt = "\n\n".join(s["text"] for s in body_secs).strip()
            merged_sec = {
                "title": "Nội dung chính",
                "role": "body",
                "start": body_secs[0]["start"],
                "end": body_secs[-1]["end"],
                "text": merged_txt,
                "_is_thin": True,
            }
            sections = [s for s in non_body if s["start"] < merged_sec["start"]] + [merged_sec] + [
                s for s in non_body if s["start"] >= merged_sec["start"]
            ]
        elif is_toc_only_book and body_secs:
            body_secs[0]["_is_thin"] = True
            if len(body_secs) == 1:
                body_secs[0]["title"] = "Nội dung chính"

        # Clean up `CHƯƠNG 7:` -> `Nội dung chính` if a glued TOC tail swallowed the whole book into 1 chapter
        # (e.g., `khi-nguoi-ta-tu-duy` has 1 real body section of 9947w labelled `CHƯƠNG 7:`).
        body_secs = [s for s in sections if s["role"] == "body"]
        meaningful_body = [s for s in body_secs if len(s["text"].split()) >= 250]
        if len(meaningful_body) == 1:
            solo = meaningful_body[0]
            solo_num = _parse_heading_number(solo["title"])
            other_body = [s for s in body_secs if s is not solo]
            all_others_tiny = all(len(s["text"].split()) < 80 for s in other_body)
            if solo_num is not None and solo_num >= 2 and all_others_tiny and len(solo["text"].split()) >= 1000:
                solo["title"] = "Nội dung chính"

        # Out-of-order early heading guard: if an early body heading is `Chương >=3` right before `Chương 1`
        # (e.g., preface mentioning `Chương 8` before real `Chương 1`, or glued TOC tail `CHƯƠNG 7:` right before `CHƯƠNG 1:`).
        for i_mb in range(len(body_secs) - 1):
            cur_num = _parse_heading_number(body_secs[i_mb]["title"])
            nxt_num = _parse_heading_number(body_secs[i_mb + 1]["title"])
            if cur_num is not None and nxt_num == 1 and cur_num >= 3 and len(body_secs[i_mb]["text"].split()) < 600:
                body_secs[i_mb]["title"] = "Phần mở đầu"
        if len(meaningful_body) >= 2:
            first_num = _parse_heading_number(meaningful_body[0]["title"])
            second_num = _parse_heading_number(meaningful_body[1]["title"])
            if first_num is not None and second_num == 1 and first_num >= 3:
                meaningful_body[0]["title"] = "Phần mở đầu"

        # Merge duplicate `Phần mở đầu` body sections (even if separated by a tiny front_matter noise block)
        deduped_sections: list[dict[str, Any]] = []
        last_intro_idx: int | None = None
        for s in sections:
            is_intro_body = s["role"] == "body" and s["title"].strip().lower() == "phần mở đầu"
            if is_intro_body and last_intro_idx is not None:
                prev = deduped_sections[last_intro_idx]
                between = deduped_sections[last_intro_idx + 1 :]
                only_tiny_front = all(
                    b["role"] == "front_matter" and len(b["text"].split()) <= 120 for b in between
                )
                if only_tiny_front:
                    if len(s["text"].split()) < 120:
                        s["role"] = "front_matter"
                        deduped_sections.append(s)
                        continue
                    prev["text"] = f"{prev['text']}\n\n{s['text']}".strip()
                    prev["end"] = s["end"]
                    prev["_is_thin"] = bool(prev.get("_is_thin") or s.get("_is_thin"))
                    continue
            deduped_sections.append(s)
            if is_intro_body:
                last_intro_idx = len(deduped_sections) - 1
        sections = deduped_sections
        body_secs = [s for s in sections if s["role"] == "body"]

        # Ensure `Phụ lục` heading containing >40% of book is titled cleanly as `Nội dung chính` when rescued
        for s in body_secs:
            if s["title"].strip().lower().startswith("phụ lục") and len(s["text"].split()) >= int(0.40 * all_words):
                s["title"] = "Nội dung chính"

        # Demote tiny preamble before `MỤC LỤC` if a real `Phần mở đầu` comes right after, and ensure `flat`
        # classification when a single huge body section (`Nội dung chính`) dominates (>=95% of body).
        body_secs = [s for s in sections if s["role"] == "body"]
        if len(body_secs) >= 2 and body_secs[0]["title"] == "Phần mở đầu" and len(body_secs[0]["text"].split()) < 60:
            body_secs[0]["role"] = "front_matter"
            body_secs = [s for s in sections if s["role"] == "body"]
        if (
            len(body_secs) == 2
            and body_secs[0]["title"] == "Phần mở đầu"
            and body_secs[1]["title"] == "Nội dung chính"
            and len(body_secs[0]["text"].split()) < 500
            and len(body_secs[1]["text"].split()) >= max(3000, int(0.90 * all_words))
        ):
            merged_txt = f"{body_secs[0]['text']}\n\n{body_secs[1]['text']}".strip()
            body_secs[1]["text"] = merged_txt
            body_secs[1]["start"] = body_secs[0]["start"]
            body_secs[0]["role"] = "front_matter"
            sections = [s for s in sections if s is not body_secs[0]]

        # Keep a tiny 1-line heading/preface section (`<= 15` words) merged into the following body section
        # so `_partition_flat_body` doesn't emit a 3-word `Phần 1` alongside a 4,500-word `Phần 2`.
        merged_tiny: list[dict[str, Any]] = []
        for s in sections:
            if (
                merged_tiny
                and s["role"] == "body"
                and len(merged_tiny[-1]["text"].split()) <= 15
                and "\n" not in merged_tiny[-1]["text"].strip()
                and merged_tiny[-1]["role"] in ("body", "front_matter")
                and "mục lục" not in merged_tiny[-1]["title"].lower()
            ):
                prev = merged_tiny[-1]
                s = {**s, "start": prev["start"], "text": f"{prev['text']}\n{s['text']}".strip()}
                merged_tiny[-1] = s
                continue
            merged_tiny.append(s)
        sections = merged_tiny

        # Also merge tiny `Lời nói đầu` front_matter (<= 15w) when _partition_flat_body runs later? handled above!
        # Wait: make sure `_MATTER_HEADING_RE` splits `Lời nói đầu` as `front_matter`, while the next line starts `body`.
        # If `Lời nói đầu` has only 3 words (the heading itself) + prose line glued, keep it cleanly merged only when role == body or front_matter without TOC.

        # Guarantee at least one body section
        body_count = sum(1 for s in sections if s["role"] == "body")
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

        # Collapse lopsided 2-chapter numbered false splits (e.g. `cua-tiem-hanh-phuc`: 332w vs 47,376w
        # without explicit `Chương`/`Phần` headings) into a flat body so `_partition_flat_body` balances chunks.
        body_secs_final = [s for s in sections if s["role"] == "body"]
        if len(body_secs_final) == 2:
            w0, w1 = len(body_secs_final[0]["text"].split()), len(body_secs_final[1]["text"].split())
            tot_2 = max(1, w0 + w1)
            no_explicit_kw = all(_CHAP_NUM_PREFIX_RE.match(s["title"]) is None for s in body_secs_final)
            if no_explicit_kw and (max(w0, w1) / tot_2) >= 0.92 and min(w0, w1) < 600 and tot_2 >= 3000:
                merged_2 = {
                    "title": "Nội dung chính",
                    "role": "body",
                    "start": body_secs_final[0]["start"],
                    "end": body_secs_final[1]["end"],
                    "text": f"{body_secs_final[0]['text']}\n\n{body_secs_final[1]['text']}".strip(),
                }
                non_body_2 = [s for s in sections if s["role"] != "body"]
                sections = (
                    [s for s in non_body_2 if s["start"] < merged_2["start"]]
                    + [merged_2]
                    + [s for s in non_body_2 if s["start"] >= merged_2["start"]]
                )
                body_count = 1

        if body_count >= 2:
            return sections, "chaptered"
        return sections, "flat"

    def _partition_flat_body(self, sections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Partition overly large flat body sections on paragraph or single-newline boundaries."""
        max_sec_words = self.chunk_max_words * 2
        out: list[dict[str, Any]] = []
        part_idx = 1
        for sec in sections:
            words = sec["text"].split()
            if sec["role"] != "body" or len(words) <= max_sec_words:
                out.append(sec)
                continue
            paras = [p.strip() for p in sec["text"].split("\n\n") if p.strip()]
            sep = "\n\n"
            # Only fall back to single-newline splitting when the section is genuinely a large monolithic block
            # (never shatter a tiny 3-6 word heading line like `Chương 1: Toàn bộ câu chuyện`!).
            if len(paras) < 2 and len(words) > max_sec_words:
                nl_paras = [p.strip() for p in sec["text"].split("\n") if p.strip()]
                if len(nl_paras) >= 2:
                    paras = nl_paras
                    sep = "\n"
            if len(paras) < 2:
                paras = split_sentences(sec["text"])
                sep = " "
            # Recursively split any oversized paragraph (e.g. a 47K-word single-newline block after a short `\n\n` intro!)
            expanded_paras: list[str] = []
            for p_item in paras:
                if len(p_item.split()) <= max_sec_words:
                    expanded_paras.append(p_item)
                else:
                    sub_lns = [ln.strip() for ln in p_item.split("\n") if ln.strip()]
                    if len(sub_lns) >= 2:
                        for ln in sub_lns:
                            if len(ln.split()) <= max_sec_words:
                                expanded_paras.append(ln)
                            else:
                                expanded_paras.extend(split_sentences(ln))
                    else:
                        expanded_paras.extend(split_sentences(p_item))
            paras = expanded_paras
            buf: list[str] = []
            buf_w = 0
            cur_start = sec["start"]
            for p in paras:
                pw = len(p.split())
                if buf and buf_w + pw > max_sec_words:
                    chunk_txt = sep.join(buf)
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
                    cur_start = min(sec["end"], cur_start + len(chunk_txt) + len(sep))
                    buf = [p]
                    buf_w = pw
                else:
                    buf.append(p)
                    buf_w += pw
            if buf:
                chunk_txt = sep.join(buf)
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
        """Split a chapter cleanly into `<= chunk_max_words` pieces on paragraph, newline, or sentence boundaries."""
        if len(text.split()) <= self.chunk_max_words:
            return [text.strip()] if text.strip() else []

        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(paras) < 2:
            paras = [p.strip() for p in text.split("\n") if p.strip()]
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

    def _recover_chapters_from_toc(self, norm_text: str, sections: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        """Recover real chapter boundaries on flat books that contain a head or tail TOC block.

        Strict guards prevent mis-splitting catalog/TOC-only books (`206-bai-thuoc`) or arbitrary prose:
        - Requires `>= 4` numbered/listed TOC entries inside the first 15% or last 15% of the book.
        - Requires `>= 60%` of entries (`>= 4` matches) located strictly inside the main body.
        - Requires strictly monotonically increasing body offsets and median chapter gap `>= 250` words.
        """
        text_len = len(norm_text)
        if text_len < 12_000:
            return sections, False
        entry_re = re.compile(
            r"^\s*(?:(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+|[ivxlcdm]+)\s*[:.\-–—]?\s*(.+)|(\d{1,2})\s*[.)]\s+(.+))",
            re.I,
        )
        head_inline_re = re.compile(
            r"(?:(?<=^)|(?<=[\n\r]))\s*(?:mục\s+lục|table\s+of\s+contents)\b[\s:.\-–—]*([^\n]{10,4000})",
            re.I,
        )
        inline_num_item_re = re.compile(
            r"(?:(?<=\s)|^)((\d{1,2})\s*[.)]\s+([\"“][^\"”\n]{2,80}[\"”]|[^0-9\n.!?]{3,60}?))(?=\s+\d{1,2}\s*[.)]\s+|\s+Về\s+tác\s+giả|\s*$)",
        )
        non_chapter_skip = re.compile(
            r"^(?:lời\s+nói\s+đầu|lời\s+cảm\s+ơn|lời\s+giới\s+thiệu|lời\s+tựa|về\s+tác\s+giả|mục\s+lục|phụ\s+lục|tài\s+liệu\s+tham\s+khảo)$",
            re.I,
        )

        def _extract_block_entries(window_text: str, win_offset: int) -> tuple[list[tuple[str, str]], int, int] | None:
            # First check multi-line TOC block (dense consecutive entry lines)
            lines = window_text.splitlines(keepends=True)
            pos = 0
            best_run: list[tuple[int, int, str, str]] = []
            cur_run: list[tuple[int, int, str, str]] = []
            for ln in lines:
                ln_start = win_offset + pos
                ln_end = ln_start + len(ln)
                pos += len(ln)
                st = ln.strip()
                if not st:
                    continue
                m = entry_re.match(st)
                if m and len(st.split()) <= 16:
                    num = (m.group(1) or m.group(3) or "").strip()
                    raw_t = (m.group(2) or m.group(4) or "").strip(" \"“”'.,:;-–—")
                    if raw_t and len(raw_t) >= 3 and not non_chapter_skip.match(raw_t):
                        disp = f"{num}. {raw_t}" if m.group(3) else st[:90]
                        cur_run.append((ln_start, ln_end, disp, raw_t))
                        continue
                if len(cur_run) >= len(best_run):
                    best_run = cur_run
                cur_run = []
            if len(cur_run) >= len(best_run):
                best_run = cur_run
            if len(best_run) >= 4:
                return ([(d, t) for _, _, d, t in best_run], best_run[0][0], best_run[-1][1])

            # Second check single-line tail/head TOC (e.g. `10 CÂU NÓI ... 1. "Tôi đã sai" 2. "Tôi xin lỗi" ...`)
            inline_hits = list(inline_num_item_re.finditer(window_text))
            if len(inline_hits) >= 4:
                # Keep longest contiguous numbered sequence (step 1..2)
                seqs: list[list[re.Match[str]]] = []
                cur_s: list[re.Match[str]] = []
                for hm in inline_hits:
                    n_val = int(hm.group(2))
                    if not cur_s:
                        cur_s = [hm]
                    else:
                        prev_n = int(cur_s[-1].group(2))
                        gap = hm.start() - cur_s[-1].end()
                        if 1 <= n_val - prev_n <= 2 and gap <= 120:
                            cur_s.append(hm)
                        else:
                            if len(cur_s) >= 4:
                                seqs.append(cur_s)
                            cur_s = [hm]
                if len(cur_s) >= 4:
                    seqs.append(cur_s)
                if seqs:
                    best_s = max(seqs, key=len)
                    entries: list[tuple[str, str]] = []
                    for hm in best_s:
                        num = hm.group(2).strip()
                        raw_t = hm.group(3).strip(" \"“”'.,:;-–—")
                        if raw_t and len(raw_t) >= 3 and not non_chapter_skip.match(raw_t):
                            entries.append((f"{num}. {raw_t}", raw_t))
                    if len(entries) >= 4:
                        return (entries, win_offset + best_s[0].start(), win_offset + best_s[-1].end())
            return None

        # Candidate TOC zones: tail 15% first (cleanest signal on flat ebooks), then head 15%
        tail_off = max(0, int(text_len * 0.85))
        head_end = min(text_len, int(text_len * 0.15))
        candidates: list[tuple[str, list[tuple[str, str]], int, int]] = []
        tail_blk = _extract_block_entries(norm_text[tail_off:], tail_off)
        if tail_blk:
            candidates.append(("tail", tail_blk[0], tail_blk[1], tail_blk[2]))
        head_blk = _extract_block_entries(norm_text[:head_end], 0)
        if head_blk:
            candidates.append(("head", head_blk[0], head_blk[1], head_blk[2]))
        if not candidates:
            return sections, False

        def _norm_key(s: str) -> str:
            return re.sub(r"\s+", " ", re.sub(r"[\"“”'.,:;!?()\[\]—–\-]", " ", s.lower())).strip()

        def _find_title_in_body(title_core: str, body_start: int, body_end: int, search_from: int) -> int:
            needle = _norm_key(title_core)
            if len(needle) < 4:
                return -1
            # Prefer quoted or line-start exact occurrence before loose substring match
            esc_words = [re.escape(w) for w in needle.split() if w]
            if not esc_words:
                return -1
            loose_pat = r"\s+".join(esc_words)
            quoted_re = re.compile(r"[\"“”']\s*" + loose_pat + r"\s*[\"“”']", re.I)
            line_re = re.compile(r"(?:^|\n)\s*(?:\d{1,2}\s*[.)]\s+)?" + loose_pat + r"(?=[\s\n.,:;!?\-–—]|$)", re.I)
            seg = norm_text[search_from:body_end]
            m_l = line_re.search(seg)
            if m_l:
                return search_from + m_l.start()
            m_q = quoted_re.search(seg)
            if m_q:
                return search_from + m_q.start()
            # Strict fallback only for multi-word titles (>= 3 words) to avoid matching common phrases
            if len(esc_words) >= 3:
                sub_re = re.compile(r"\b" + loose_pat + r"\b", re.I)
                m_s = sub_re.search(seg)
                if m_s:
                    return search_from + m_s.start()
            return -1

        for zone, entries, toc_s, toc_e in candidates:
            body_s = toc_e if zone == "head" else 0
            body_e = toc_s if zone == "tail" else text_len
            if body_e - body_s < 8_000:
                continue
            matched: list[tuple[int, str]] = []
            cursor = body_s
            for disp_title, core_title in entries:
                hit = _find_title_in_body(core_title, body_s, body_e, cursor)
                if hit >= body_s and (not matched or hit > matched[-1][0] + 200):
                    matched.append((hit, disp_title))
                    cursor = hit + max(20, len(core_title))
            if len(matched) < max(4, int(math.ceil(len(entries) * 0.60))):
                continue
            # Require median gap >= 250 words between consecutive recovered chapters
            gaps = [
                len(norm_text[matched[i][0] : matched[i + 1][0]].split())
                for i in range(len(matched) - 1)
            ]
            gaps.append(len(norm_text[matched[-1][0] : body_e].split()))
            gaps_sorted = sorted(gaps)
            median_gap = gaps_sorted[len(gaps_sorted) // 2]
            if median_gap < 250:
                continue
            # Re-slice cleanly into front_matter (if significant preamble), recovered body chapters, and back_matter (tail TOC)
            new_secs: list[dict[str, Any]] = []
            if zone == "head" and toc_e > 0:
                new_secs.append({
                    "title": "Mục lục",
                    "role": "front_matter",
                    "start": 0,
                    "end": toc_e,
                    "text": norm_text[0:toc_e].strip(),
                })
            preamble_s = body_s
            if matched[0][0] > preamble_s:
                pre_txt = norm_text[preamble_s : matched[0][0]].strip()
                if len(pre_txt.split()) >= 120:
                    new_secs.append({
                        "title": "Lời nói đầu",
                        "role": "front_matter",
                        "start": preamble_s,
                        "end": matched[0][0],
                        "text": pre_txt,
                    })
            for idx_m, (m_pos, m_title) in enumerate(matched):
                nxt_pos = matched[idx_m + 1][0] if (idx_m + 1 < len(matched)) else body_e
                sec_txt = norm_text[m_pos:nxt_pos].strip()
                if sec_txt:
                    new_secs.append({
                        "title": m_title[:90],
                        "role": "body",
                        "start": m_pos,
                        "end": nxt_pos,
                        "text": sec_txt,
                    })
            if zone == "tail" and toc_s < text_len:
                new_secs.append({
                    "title": "Mục lục",
                    "role": "back_matter",
                    "start": toc_s,
                    "end": text_len,
                    "text": norm_text[toc_s:text_len].strip(),
                })
            if sum(1 for s in new_secs if s["role"] == "body") >= 4:
                return new_secs, True
        return sections, False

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
        is_thin = any(bool(s.get("_is_thin")) for s in raw_sections)
        if structure_type == "flat" and not is_thin and len(norm_text.split()) >= 4000:
            recovered_secs, recovered_ok = self._recover_chapters_from_toc(norm_text, raw_sections)
            if recovered_ok:
                raw_sections = recovered_secs
                structure_type = "chaptered"
        body_raw = [s for s in raw_sections if s["role"] == "body"]
        # Keep `_partition_flat_body` from turning a single real `Chương 1` book (even <= 4400w) into `Phần 1/2`
        # AND avoid splitting a 4500w `Lời nói đầu\n...` (`end_toc_book`) into a tiny `Phần 1` + `Phần 2`.
        body_raw = [s for s in raw_sections if s["role"] == "body"]
        for s in raw_sections:
            if s["role"] == "body" and len(s["text"].split()) <= 15 and "\n" not in s["text"].strip():
                s["role"] = "front_matter"
        body_raw = [s for s in raw_sections if s["role"] == "body"]
        if len(body_raw) == 1 and "\n" in body_raw[0]["text"]:
            first_ln_b = body_raw[0]["text"].splitlines()[0].strip()
            if _CHAP_NUM_PREFIX_RE.match(first_ln_b):
                pass
            elif len(body_raw[0]["text"].split()) > self.chunk_max_words * 2 + 400:
                raw_sections = self._partition_flat_body(raw_sections)
        elif structure_type == "flat" or (
            len(body_raw) == 1 and len(body_raw[0]["text"].split()) > self.chunk_max_words * 2 + 400
        ):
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
            sec_text = sec["text"]
            sec_start = sec["start"]
            search_rel = 0
            n_sub = len(sub_texts)
            for s_idx, sub in enumerate(sub_texts):
                cid = f"c{ch_idx:03d}_k{s_idx:03d}"
                sub_len = len(sub)
                # Edition-stable monotonic offset anchored directly inside `sec_text` (no `+2` drift!)
                probe = sub.strip()[:72]
                rel_pos = sec_text.find(probe, search_rel) if probe else -1
                if rel_pos < 0 and probe:
                    probe_short = probe[:28]
                    rel_pos = sec_text.find(probe_short, search_rel) if probe_short else -1
                if rel_pos < 0:
                    rel_pos = min(len(sec_text), search_rel)
                c_start = sec_start + rel_pos
                c_end = min(sec["end"], c_start + sub_len)
                search_rel = min(len(sec_text), rel_pos + sub_len)
                cp_s, cp_e = span_to_pages(c_start, c_end)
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
                        char_start=c_start,
                        char_end=c_end,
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
            is_thin_or_toc_only=is_thin,
        )
        return BookIndex(metadata=meta, chapters=chapters, chunks=chunks)
