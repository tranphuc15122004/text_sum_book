"""Mode 4 Engine: Query-Focused Book Summarization & Hard Abstention (`query`).

Filters 80-90% off-topic content via Vietnamese Contextual BM25/Dense Retrieval,
evaluates evidence via Hybrid Relevance Scorer (`summ-8b` / `HybridThinkMode4`, primary)
or optional Agentic Tool Loop (`agent_server`), enforces a Hard Abstention Gate
(`INSUFFICIENT_EVIDENCE`), and grounds every claim with `[Chương X]` / `[Chương X, tr. Y]` citations.
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable

from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider, split_check_sentences, support_sentences
from src.core.think_protocol import parse_length_request
from src.core.verifier import (
    call_with_retry,
    render_slot_citations,
    strip_leaked_cjk,
    trim_to_complete_sentence,
    verify_and_reanchor_citations,
    verify_summary,
)
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.bm25 import HybridRetriever, VietnameseBM25Index
from src.indexing.models import (
    BookIndex,
    IndexedChunk,
    extract_printed_chapter_number,
    is_intro_or_outro_title,
)
from src.indexing.store import BookIndexStore
from src.indexing.vietnamese import strip_vi_accents, tokenize_vi_search
from src.modes.base import ModeResult

ABSTENTION_MESSAGE = "Cuốn sách không đề cập hoặc không cung cấp đủ thông tin để trả lời câu hỏi này."

_ABSTAIN_RE = re.compile(
    r"(?:^\s*(?:cuốn\s+)?sách\s+không\s+đề\s+cập|^\s*không\s+có\s+thông\s+tin|"
    r"^\s*không\s+tìm\s+thấy\s+trong\s+sách|^\s*tài\s+liệu\s+không\s+nêu|"
    r"^\s*không\s+đủ\s+thông\s+tin|insufficient_evidence)",
    re.I,
)
_SCORE_RE = re.compile(r"SCORE\s*[:：]\s*([0-3])\b", re.I)
_CHAP_CITE_RE = re.compile(r"(\[?\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+)\b[^\]]*\]?)", re.I)
_LEADING_NUM_TITLE_RE = re.compile(r"^\s*(\d{1,2})\s*[.)]\s+\S")
_PAGE_NUM_RE = re.compile(r"(?:\btr\.|\btrang\b|\bp\.)\s*(\d+)", re.I)
_BIBLIO_QUERY_RE = re.compile(
    r"\b(tên\s+sách|tác\s+giả|nhà\s+xuất\s+bản|thông\s+tin\s+xuất\s+bản|xuất\s+bản|năm\s+phát\s+hành|dịch\s+giả|thể\s+loại|isbn)\b",
    re.I,
)
_BIBLIO_CHUNK_KW_RE = re.compile(
    r"\b(tên\s+sách|nguyên\s+tác|tác\s+giả|người\s+dịch|dịch\s+giả|nhà\s+xuất\s+bản|nxb|ngày\s+phát\s+hành|thể\s+loại|isbn)\b",
    re.I,
)
_META_UNANSWERABLE_RE = re.compile(
    r"^\s*(?:câu\s+hỏi\s+)?(?:không\s+có|không\s+nằm|không\s+xuất\s+hiện)\s+trong\s+(?:sách|cuốn\s+sách|tài\s+liệu|văn\s+bản)\s*[?.!…]*\s*$",
    re.I,
)
_WRAPPER_PREFIX_RE = re.compile(
    r"^\s*dựa\s+tuyệt\s+đối\s+vào\s+(?:nội\s+dung\s+)?cuốn\s+sách[^:]{0,260}?:\s*(.+)$",
    re.I | re.S,
)


def _clean_raw_query(query: str) -> str:
    """Strip eval/API instruction wrapper so retrieval & relevance scoring target the real user question."""
    q = (query or "").strip()
    if not q:
        return ""
    m = _WRAPPER_PREFIX_RE.match(q)
    if m:
        inner = m.group(1).strip()
        if inner:
            return inner
    return q


def _is_meta_unanswerable_query(clean_q: str) -> bool:
    """Detect literal empty/meta placeholder probes like `Câu hỏi không có trong sách?`."""
    q = (clean_q or "").strip()
    if not q or len(q.split()) > 10:
        return False
    return bool(_META_UNANSWERABLE_RE.match(q))
_FOREIGN_NAME_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
_YEAR_RE = re.compile(r"\b(1[5-9]\d{2}|20\d{2})\b")
_ENTITY_IGNORE = {
    "viet nam", "trung quoc", "hoa ky", "nhat ban", "han quoc", "phap", "anh", "duc",
    "cuon sach", "tac gia", "nguoi doc", "chuong mot", "chuong hai", "trong sach",
    "machine learning", "deep learning", "deep work", "design thinking", "big data",
    "zero trust", "cloud computing", "data science", "artificial intelligence",
    "agile scrum", "lean startup", "growth hacking", "product market", "soft skills",
    "new york", "los angeles", "san francisco", "silicon valley", "wall street",
}
_HAYSTACK_CACHE: dict[str, str] = {}


def _is_abstention_text(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return True
    if "INSUFFICIENT_EVIDENCE" in s.upper():
        return True
    if _ABSTAIN_RE.search(s):
        return True
    if len(s.split()) <= 45 and re.search(
        r"(không\s+đề\s+cập|không\s+có\s+thông\s+tin|không\s+được\s+nhắc\s+tới|không\s+đủ\s+thông\s+tin)",
        s,
        re.I,
    ):
        return True
    return False


def _book_haystack(book_index: BookIndex) -> str:
    sha = book_index.metadata.content_sha256
    cached = _HAYSTACK_CACHE.get(sha)
    if cached is not None:
        return cached
    hs = strip_vi_accents(
        f"{book_index.metadata.title}\n" + "\n".join(c.text for c in book_index.chunks)
    ).lower()
    if len(_HAYSTACK_CACHE) > 64:
        _HAYSTACK_CACHE.clear()
    _HAYSTACK_CACHE[sha] = hs
    return hs


def _missing_distinctive_entities(query: str, book_index: BookIndex) -> list[str]:
    """Return distinctive foreign multi-word names or 4-digit years completely absent from book text."""
    q = (query or "").strip()
    if not q:
        return []
    candidates: list[str] = []
    for m in _FOREIGN_NAME_RE.finditer(q):
        phrase = m.group(1).strip()
        low_folded = strip_vi_accents(phrase).lower()
        if phrase.isascii() and low_folded not in _ENTITY_IGNORE and len(phrase) >= 6:
            candidates.append(phrase)
    for m in _YEAR_RE.finditer(q):
        candidates.append(m.group(1))
    if not candidates:
        return []

    haystack = _book_haystack(book_index)
    missing: list[str] = []
    for ent in dict.fromkeys(candidates):
        if ent.isdigit():
            if ent not in haystack:
                missing.append(ent)
        else:
            ent_low = ent.lower()
            tokens = ent_low.split()
            surname = tokens[-1] if tokens else ent_low
            # Lower surname threshold to >=4 so `Jobs`, `Marx`, `Kant`, `Cook`, `Jung`, `Ford` don't false-abstain.
            if ent_low not in haystack and not (len(surname) >= 4 and re.search(rf"\b{re.escape(surname)}\b", haystack)):
                missing.append(ent)
    return missing


def _chunk_position_label(ch: IndexedChunk, total_chapters: int, book_index: BookIndex | None = None) -> str:
    if book_index is not None:
        return book_index.chunk_position_label(ch)
    if total_chapters <= 1:
        total_k = max(1, ch.total_chunks_in_chapter)
        if total_k <= 1:
            return "Đầu sách"
        ratio = (ch.chunk_index_in_chapter + 1) / total_k
    else:
        ratio = ch.chapter_id / max(1, total_chapters)
    if ratio <= 0.34:
        return "Đầu sách"
    if ratio <= 0.67:
        return "Giữa sách"
    return "Cuối sách"


def _chunk_citation_tag(
    ch: IndexedChunk,
    *,
    include_pages: bool,
    is_flat: bool = False,
    total_chapters: int = 1,
    book_index: BookIndex | None = None,
    allow_synthetic_part: bool = False,
) -> str:
    """Return truthful citation label without calling `Lời nói đầu`/`Phần mở đầu` `[Chương 1]` or hiding requested `Phần N`."""
    if book_index is not None:
        base = book_index.canonical_chunk_tag(
            ch,
            is_flat=is_flat,
            allow_synthetic_part=allow_synthetic_part,
        )
    else:
        title_low = (ch.chapter_title or "").lower()
        if allow_synthetic_part and re.match(r"^Phần\s+\d+$", (ch.chapter_title or "").strip(), re.I):
            base = ch.chapter_title.strip()
        elif is_flat and ch.section_role == "front_matter":
            base = "Đầu sách"
        elif is_intro_or_outro_title(ch.chapter_title or ""):
            base = ch.chapter_title.split(":")[0].strip()[:36] or "Phần mở đầu"
        elif ch.section_role == "front_matter":
            base = ch.chapter_title.split(":")[0].strip()[:36] or "Lời nói đầu"
        elif ch.section_role == "appendix":
            base = ch.chapter_title.split(":")[0].strip()[:36] or "Phụ lục"
        elif ch.section_role == "back_matter":
            base = ch.chapter_title.split(":")[0].strip()[:36] or "Phần cuối"
        elif is_flat:
            base = _chunk_position_label(ch, total_chapters, book_index=None)
        else:
            printed = extract_printed_chapter_number(ch.chapter_title or "", allow_synthetic_part=False)
            base = f"Chương {printed if printed is not None else ch.chapter_id}"
    return f"{base}, tr. {ch.page_start}" if include_pages else base


def _format_evidence_chunk(
    ch: IndexedChunk,
    include_pages: bool,
    *,
    is_flat: bool = False,
    total_chapters: int = 1,
    book_index: BookIndex | None = None,
    query: str = "",
    max_chars: int = 0,
    allow_synthetic_part: bool = False,
) -> str:
    loc = _chunk_citation_tag(
        ch,
        include_pages=include_pages,
        is_flat=is_flat,
        total_chapters=total_chapters,
        book_index=book_index,
        allow_synthetic_part=allow_synthetic_part,
    )
    body = _select_query_window(query, ch.text, max_chars=max_chars) if (query and max_chars > 0) else ch.text
    if (is_flat and not allow_synthetic_part) or re.match(r"^Phần\s+\d+$", (ch.chapter_title or "").strip(), re.I):
        return f"[{loc}]\n{body}"
    return f"[{loc} — {ch.chapter_title}]\n{body}"


def _select_query_window(query: str, text: str, max_chars: int = 5500) -> str:
    """Select IDF/bigram/number-weighted query-centered evidence window without forcing sentence 0."""
    t = (text or "").strip()
    if len(t) <= max_chars:
        return t
    sents = split_check_sentences(t)
    if not sents:
        return t[:max_chars]
    import math
    from collections import Counter

    q_toks = tokenize_vi_search(query)
    q_uni = {tok for tok in q_toks if not tok.startswith("ascii:") and "_" not in tok}
    q_bi = {tok for tok in q_toks if "_" in tok}
    q_nums = set(re.findall(r"\b\d{2,4}\b", query or ""))
    df: Counter[str] = Counter()
    sent_feats: list[tuple[set[str], set[str], set[str]]] = []
    for s in sents:
        st = tokenize_vi_search(s)
        su = {tok for tok in st if not tok.startswith("ascii:") and "_" not in tok}
        sb = {tok for tok in st if "_" in tok}
        sn = set(re.findall(r"\b\d{2,4}\b", s))
        sent_feats.append((su, sb, sn))
        for tok in (su & q_uni):
            df[tok] += 1
    n_s = max(1, len(sents))
    scored: list[tuple[float, int]] = []
    for i, (su, sb, sn) in enumerate(sent_feats):
        sc = sum(math.log(1.0 + n_s / (1.0 + df[tok])) for tok in (su & q_uni))
        sc += 3.5 * len(sb & q_bi)
        sc += 5.0 * len(sn & q_nums)
        scored.append((sc, i))
    top_idxs = [i for sc, i in sorted(scored, key=lambda x: (-x[0], x[1])) if sc > 0.0][:10]
    chosen: set[int] = set() if top_idxs else {0}
    for i in top_idxs:
        chosen.update(j for j in (i - 1, i, i + 1) if 0 <= j < len(sents))
    out_parts: list[str] = []
    used = 0
    for i in sorted(chosen):
        part = sents[i]
        if used + len(part) > max_chars and out_parts:
            break
        out_parts.append(part)
        used += len(part) + 1
    return " ".join(out_parts) if out_parts else t[:max_chars]


def _pack_balanced_evidence(
    query: str,
    answer: str,
    evidence_chunks: list[IndexedChunk],
    *,
    include_pages: bool,
    is_flat: bool,
    total_chapters: int,
    book_index: BookIndex | None = None,
    max_chars: int = 7200,
) -> str:
    """Pack supporting evidence from EVERY chunk in `evidence_chunks` (never blind `ev_text[:4500]`)."""
    if not evidence_chunks:
        return ""
    per_chunk = max(600, int(max_chars / len(evidence_chunks)))
    blocks: list[str] = []
    probe = f"{query} {answer}"
    for ch in evidence_chunks:
        loc = _chunk_citation_tag(ch, include_pages=include_pages, is_flat=is_flat, total_chapters=total_chapters, book_index=book_index)
        if len(ch.text) <= per_chunk:
            snippet = ch.text
        else:
            sents = split_check_sentences(ch.text)
            sup = support_sentences(probe, sents, k=4, max_chars=per_chunk) if sents else []
            snippet = " ".join(sup) if sup else _select_query_window(probe, ch.text, max_chars=per_chunk)
        blocks.append(f"[{loc}]\n{snippet}")
    return "\n\n".join(blocks)


def _audit_query_citations(
    summary: str,
    evidence_chunks: list[IndexedChunk],
    *,
    include_pages: bool,
    page_count: int,
    is_flat: bool = False,
    total_chapters: int = 1,
    book_index: BookIndex | None = None,
    allow_synthetic_part: bool = False,
) -> tuple[str, list[dict[str, Any]], int]:
    """Strip invalid chapter/page citations using canonical printed chapter numbers (fixes `10CauNoiVanNang` off-by-one)."""
    ord_map = book_index.body_numbered_ordinal_map() if book_index is not None else {}
    allowed_chaps: set[int] = set()
    allowed_parts: set[int] = set()
    for c in evidence_chunks:
        if c.section_role != "body" or is_intro_or_outro_title(c.chapter_title or ""):
            continue
        if allow_synthetic_part:
            m_p = re.match(r"^Phần\s+(\d+)$", (c.chapter_title or "").strip(), re.I)
            if m_p:
                allowed_parts.add(int(m_p.group(1)))
                continue
        printed = extract_printed_chapter_number(c.chapter_title or "", allow_synthetic_part=False)
        if printed is not None:
            allowed_chaps.add(printed)
        elif c.chapter_id in ord_map:
            allowed_chaps.add(ord_map[c.chapter_id])
        else:
            allowed_chaps.add(c.chapter_id)
    removed = 0
    cited_chaps: set[int] = set()

    def _repl(m: re.Match[str]) -> str:
        nonlocal removed
        tok, num = m.group(1), int(m.group(2))
        is_bracketed = tok.lstrip().startswith("[") and tok.rstrip().endswith("]")
        if not is_bracketed:
            return tok
        is_part_tok = bool(re.search(r"\bphần\s+\d+\b", tok, re.I))
        valid_num = (num in allowed_parts) if (allow_synthetic_part and is_part_tok and allowed_parts) else (num in allowed_chaps)
        if not valid_num:
            removed += 1
            return ""
        if include_pages:
            pm = _PAGE_NUM_RE.search(tok)
            if pm and not (1 <= int(pm.group(1)) <= max(1, page_count)):
                removed += 1
                return f"[{'Phần' if is_part_tok else 'Chương'} {num}]"
        cited_chaps.add(num)
        return tok

    def _audit_citation_str(s: str) -> str:
        # Remove angle-bracket hallucinated placeholder around citations like `[<Chương 3>]` -> `[Chương 3]`
        return re.sub(r"\[<([^>\n]{1,40})>\]", r"[\1]", s or "")

    cleaned = _CHAP_CITE_RE.sub(_repl, _audit_citation_str(summary))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()

    if not cited_chaps and evidence_chunks:
        seen_tags: set[str] = set()
        anchors: list[str] = []
        for c in evidence_chunks:
            tag = _chunk_citation_tag(
                c,
                include_pages=include_pages,
                is_flat=is_flat,
                total_chapters=total_chapters,
                book_index=book_index,
                allow_synthetic_part=allow_synthetic_part,
            )
            if tag in seen_tags:
                continue
            seen_tags.add(tag)
            anchors.append(f"[{tag}]")
            if c.section_role == "body" and not is_intro_or_outro_title(c.chapter_title or ""):
                printed_c = extract_printed_chapter_number(c.chapter_title or "", allow_synthetic_part=allow_synthetic_part)
                cited_chaps.add(printed_c if printed_c is not None else ord_map.get(c.chapter_id, c.chapter_id))
            if len(anchors) >= 3:
                break
        if anchors:
            cleaned = f"{cleaned}\n\n*Nguồn đối chiếu: {', '.join(anchors)}*".strip()

    citations = [
        {
            "chapter_id": c.chapter_id,
            "chapter_title": c.chapter_title,
            "label": _chunk_citation_tag(
                c,
                include_pages=include_pages,
                is_flat=is_flat,
                total_chapters=total_chapters,
                book_index=book_index,
                allow_synthetic_part=allow_synthetic_part,
            ),
            "page_start": c.page_start,
            "page_end": c.page_end,
            "chunk_id": c.chunk_id,
        }
        for c in evidence_chunks
        if (
            not cited_chaps
            or c.section_role != "body"
            or extract_printed_chapter_number(c.chapter_title or "", allow_synthetic_part=allow_synthetic_part) in cited_chaps
            or ord_map.get(c.chapter_id, c.chapter_id) in cited_chaps
        )
    ]
    return cleaned, citations, removed


_MULTI_HOP_QUERY_RE = re.compile(
    r"\b(so\s+sánh|khác\s+nhau|từ\s+đầu\s+đến\s+cuối|quá\s+trình|những\s+nguyên\s+nhân|liên\s+hệ|biến\s+đổi|chuyển\s+biến|đối\s+chiếu)\b",
    re.I,
)


def _decompose_multi_hop_query(query: str) -> list[str]:
    """Deterministically split comparative/multi-hop Vietnamese queries into 2 focused sub-queries."""
    q = (query or "").strip()
    m_vs = re.search(r"(.{6,})\s+(?:và|với|so\s+với|khác\s+nhau\s+giữa)\s+(.{6,})", q, re.I)
    if m_vs:
        left = m_vs.group(1).strip(" ,.;:?")
        right = m_vs.group(2).strip(" ,.;:?")
        # Strip leading comparative framing from left
        left_clean = re.sub(r"^(?:hãy\s+)?(?:so\s+sánh|đối\s+chiếu|phân\s+biệt|nêu\s+sự\s+khác\s+nhau\s+giữa)\s+", "", left, flags=re.I).strip()
        if len(left_clean.split()) >= 2 and len(right.split()) >= 2:
            return [left_clean, right]
    # Generic head-to-tail split for process/evolution queries
    return [f"{q} mở đầu bối cảnh nguyên nhân", f"{q} diễn biến kết quả thay đổi"]


class QuerySummarizer:
    """Mode 4 (`query`) targeted retrieval, Agentic/Hybrid synthesis, and Abstention gate."""

    def __init__(
        self,
        client: DualProtocolVLLMClient,
        config: BookSumV3Config,
        store: BookIndexStore | None = None,
        dense_scorer: Callable[[str, list[str]], list[float]] | None = None,
        decider: BookSumDecider | None = None,
    ) -> None:
        self.client = client
        self.config = config
        self.store = store
        self.dense_scorer = dense_scorer
        self.decider = decider

    def _expand_query(self, query: str, call_logs: list[dict[str, Any]]) -> list[str]:
        sys_p = (
            "Phân tích câu hỏi tiếng Việt thành tối đa 3 cụm từ khóa tìm kiếm ngắn gọn (cách nhau bởi dấu xuống dòng) "
            "để tra cứu đúng đoạn văn bản trong sách. Không thêm giải thích."
        )
        try:
            out = self.client.generate_structured(
                sys_p,
                f"Truy vấn: {query}",
                max_tokens=256,
                temperature=0.0,
                neutral_framing=False,
                stage="mode4_query_expand",
                call_logs=call_logs,
            )
            phrases = [
                ln.lstrip("-*0123456789. ").strip()
                for ln in out["text"].splitlines()
                if ln.strip()
            ]
            # Keep only concise search phrases (ignore full-sentence fallback echoes)
            valid = [p for p in phrases if 1 <= len(p.split()) <= 8]
            return [query] + valid[:3]
        except Exception:
            return [query]

    def _retrieve_candidates(
        self,
        query: str,
        book_index: BookIndex,
        bm25_index: VietnameseBM25Index,
        call_logs: list[dict[str, Any]],
        top_k: int = 24,
    ) -> list[IndexedChunk]:
        queries = self._expand_query(query, call_logs)
        retriever = HybridRetriever(
            bm25_index,
            book_index.chunks,
            dense_scorer=self.dense_scorer,
            dense_mode=self.config.dense_mode,
            dense_max_pool=self.config.dense_max_pool,
        )

        score_by_cid: dict[str, float] = {}
        chunk_map: dict[str, IndexedChunk] = {}
        is_biblio_q = bool(_BIBLIO_QUERY_RE.search(query or ""))
        if is_biblio_q and book_index.chunks:
            # Always keep opening metadata/copyright chunks when user asks about title/author/publisher/genre
            for fm_ch in book_index.chunks[:2]:
                chunk_map[fm_ch.chunk_id] = fm_ch
                score_by_cid[fm_ch.chunk_id] = max(score_by_cid.get(fm_ch.chunk_id, 0.0), 9.0)
        for qi, q_str in enumerate(queries):
            weight = 1.0 if qi == 0 else 0.6
            hits = retriever.retrieve(
                q_str,
                top_k=16,
                chapter_cap=3,
                allowed_roles=None if is_biblio_q else {"body", "appendix", "front_matter"},
            )
            for ch, sc in hits:
                # Skip tiny pure-TOC/copyright front_matter chunks unless this is a bibliographic query.
                t_low_fm = (ch.chapter_title or "").lower()
                if (not is_biblio_q) and ch.section_role == "front_matter" and (
                    ch.word_count < 30 or any(k in t_low_fm for k in ("mục lục", "table of contents", "bản quyền"))
                ):
                    continue
                chunk_map[ch.chunk_id] = ch
                score_by_cid[ch.chunk_id] = max(score_by_cid.get(ch.chunk_id, 0.0), sc * weight)

        # Rare-anchor booster: 4-digit years, multi-word capitalized proper names, and rare content bigrams
        # (fixes `10CauNoiVanNang` 2006 preface & `CanVuong` `Trần Kỳ Anh` / `cựu thần` retrieval misses!).
        q_years = list(dict.fromkeys(re.findall(r"\b(?:1[5-9]\d{2}|20\d{2})\b", query or "")))
        q_names = list(dict.fromkeys(m.group(0).strip() for m in re.finditer(
            r"\b[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]"
            r"[a-zà-ỹđ]+(?:\s+[A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ][a-zà-ỹđ]+)+\b",
            query or "",
        )))
        q_raw_bi = [t for t in tokenize_vi_search(query) if "_" in t]
        # Compute doc-frequency of query bigrams across book chunks to isolate rare discriminative bigrams (df <= 3)
        chunk_low_cache = {c.chunk_id: c.text.lower() for c in book_index.chunks if c.word_count >= 10}
        rare_phrases: list[str] = []
        for bi in q_raw_bi[:24]:
            phrase = bi.replace("_", " ")
            hits_c = [cid for cid, txt_l in chunk_low_cache.items() if phrase in txt_l]
            if 1 <= len(hits_c) <= 3:
                rare_phrases.append(phrase)
        for ch in book_index.chunks:
            if ch.chunk_id not in chunk_low_cache:
                continue
            t_low_fm = (ch.chapter_title or "").lower()
            if ch.section_role == "front_matter" and (
                ch.word_count < 30 or any(k in t_low_fm for k in ("mục lục", "table of contents", "bản quyền"))
            ):
                continue
            txt_l = chunk_low_cache[ch.chunk_id]
            boost = 0.0
            for yr in q_years:
                if yr in txt_l:
                    boost += 4.5
            for nm in q_names:
                if nm.lower() in txt_l:
                    boost += 4.5
            for rp in rare_phrases:
                if rp in txt_l:
                    boost += 4.0
            if boost > 0.0:
                chunk_map[ch.chunk_id] = ch
                score_by_cid[ch.chunk_id] = score_by_cid.get(ch.chunk_id, 0.0) + boost

        # Deterministic explicit chapter/position reference booster (`Chương 3`, `Phần 2`, `lời nói đầu`, `chương cuối`)
        q_low = (query or "").lower()
        q_title_toks = {
            t for t in tokenize_vi_search(query)
            if "_" not in t and not t.startswith("ascii:") and len(t) >= 2
            and t not in {"chương", "phần", "hồi", "quyển", "tập", "chapter", "part", "sách", "nội", "dung", "chính", "tác", "giả"}
        }
        if len(q_title_toks) >= 2:
            for ch in book_index.chunks:
                ch_t_low = (ch.chapter_title or "").lower()
                if ch.section_role == "front_matter" and any(k in ch_t_low for k in ("mục lục", "table of contents", "bản quyền")):
                    continue
                t_toks = {
                    t for t in tokenize_vi_search(ch.chapter_title or "")
                    if "_" not in t and not t.startswith("ascii:") and len(t) >= 2
                    and t not in {"chương", "phần", "hồi", "quyển", "tập", "chapter", "part", "sách", "nội", "dung", "chính", "tác", "giả"}
                }
                if len(q_title_toks & t_toks) >= 2:
                    chunk_map[ch.chunk_id] = ch
                    score_by_cid[ch.chunk_id] = score_by_cid.get(ch.chunk_id, 0.0) + 6.0

        boosted_cids: list[str] = []
        target_chap_nums = [int(m.group(1)) for m in re.finditer(r"\b(?:chương|phần|hồi|quyển|chapter|part)\s+(\d+)\b", q_low)]
        if target_chap_nums:
            for ch in book_index.chunks:
                t_low = (ch.chapter_title or "").lower()
                m_t = re.search(r"\b(?:chương|phần|hồi|quyển|chapter|part)\s+(\d+)\b", t_low)
                t_num = int(m_t.group(1)) if m_t else ch.chapter_id
                if t_num in target_chap_nums and ch.chunk_id not in boosted_cids:
                    chunk_map[ch.chunk_id] = ch
                    score_by_cid[ch.chunk_id] = max(score_by_cid.get(ch.chunk_id, 0.0), 10.0)
                    boosted_cids.append(ch.chunk_id)
                    if len(boosted_cids) >= 6:
                        break
        if any(k in q_low for k in ("lời nói đầu", "mở đầu", "giới thiệu", "đầu sách")):
            for ch in book_index.chunks[:2]:
                if ch.chunk_id not in boosted_cids:
                    chunk_map[ch.chunk_id] = ch
                    score_by_cid[ch.chunk_id] = max(score_by_cid.get(ch.chunk_id, 0.0), 8.0)
                    boosted_cids.append(ch.chunk_id)
        if any(k in q_low for k in ("cuối sách", "chương cuối", "kết thúc", "kết luận")):
            for ch in book_index.chunks[-2:]:
                if ch.chunk_id not in boosted_cids:
                    chunk_map[ch.chunk_id] = ch
                    score_by_cid[ch.chunk_id] = max(score_by_cid.get(ch.chunk_id, 0.0), 8.0)
                    boosted_cids.append(ch.chunk_id)

        ranked_ids = sorted(score_by_cid, key=lambda cid: -score_by_cid[cid])[:top_k]
        # Safety fallback (v3.6 Bug A): if body/appendix returned <3 hits (e.g. TOC/preface question
        # or front_matter-heavy book), retry across ALL roles including front_matter/back_matter.
        if len(ranked_ids) < 3:
            for qi, q_str in enumerate(queries):
                weight = 1.0 if qi == 0 else 0.6
                fb_hits = retriever.retrieve(
                    q_str,
                    top_k=12,
                    chapter_cap=3,
                    allowed_roles=None,
                )
                for ch, sc in fb_hits:
                    chunk_map[ch.chunk_id] = ch
                    score_by_cid[ch.chunk_id] = max(score_by_cid.get(ch.chunk_id, 0.0), sc * weight)
            ranked_ids = sorted(score_by_cid, key=lambda cid: -score_by_cid[cid])[:top_k]

        # If still sparse (<4) and book has front_matter/TOC, append first front_matter chunk for grounding.
        if len(ranked_ids) < 4:
            for ch in book_index.chunks:
                if ch.section_role == "front_matter" and ch.chunk_id not in score_by_cid:
                    chunk_map[ch.chunk_id] = ch
                    ranked_ids.append(ch.chunk_id)
                    break

        return [chunk_map[cid] for cid in ranked_ids[:top_k]]

    def _score_relevance(
        self,
        query: str,
        candidates: list[IndexedChunk],
        call_logs: list[dict[str, Any]],
        *,
        is_flat: bool = False,
        total_chapters: int = 1,
        book_index: BookIndex | None = None,
        allow_synthetic_part: bool = False,
        missing_ents: list[str] | None = None,
    ) -> list[IndexedChunk]:
        def _score_one(pair: tuple[int, IndexedChunk]) -> tuple[IndexedChunk, int]:
            idx, ch = pair
            label = _chunk_citation_tag(
                ch,
                include_pages=False,
                is_flat=is_flat,
                total_chapters=total_chapters,
                book_index=book_index,
                allow_synthetic_part=allow_synthetic_part,
            )
            excerpt = _select_query_window(query, ch.text, max_chars=5500)
            sys_p = (
                "Đánh giá xem [ĐOẠN SÁCH] có chứa bằng chứng để trả lời [CÂU HỎI] hay không.\n"
                "Chấm điểm 0-3 (CẨN TRỌNG với câu hỏi bẫy hỏi thực thể/số liệu/sự kiện KHÔNG có trong đoạn):\n"
                "0 = hoàn toàn không liên quan\n"
                "1 = chỉ nhắc lướt từ khóa hoặc lệch đối tượng, KHÔNG góp dữ kiện cho câu hỏi\n"
                "2 = chứa dữ kiện trực tiếp trả lời một phần câu hỏi hoặc đóng góp vào câu hỏi tổng hợp nhiều phần\n"
                "3 = chứa bằng chứng rõ ràng, trả lời trực tiếp trọng tâm câu hỏi\n"
                "Dòng đầu BẮT BUỘC ghi đúng định dạng `SCORE: <0|1|2|3>`, tối đa 1 câu giải thích ngắn."
            )
            user_p = f"[CÂU HỎI]\n{query}\n\n[ĐOẠN SÁCH — {label}]\n{excerpt}"
            out = self.client.generate_structured(
                sys_p,
                user_p,
                max_tokens=768,
                temperature=0.0,
                neutral_framing=False,
                stage=f"mode4_rel_{idx + 1}",
                call_logs=call_logs,
            )
            txt = out["text"].strip()
            m = _SCORE_RE.search(txt)
            if m:
                sc = int(m.group(1))
            else:
                m_any = re.search(r"\b([0-3])\b", txt[:30])
                sc = int(m_any.group(1)) if m_any else 0
            return ch, sc

        rel_cap = max(1, min(16, int(self.config.mode4_rel_top_k)))
        pool = candidates[:rel_cap]
        batch_sz = max(1, int(getattr(self.config, "mode4_listwise_batch_size", 4) or 4))

        if batch_sz > 1 and len(pool) > 1:
            batches = [
                (bi, pool[start : start + batch_sz], start)
                for bi, start in enumerate(range(0, len(pool), batch_sz))
            ]

            def _score_batch(binfo: tuple[int, list[IndexedChunk], int]) -> list[tuple[int, IndexedChunk, int | None]]:
                bi, items, offset = binfo
                per_excerpt_chars = max(900, min(2200, int(6800 / len(items))))
                blocks = []
                for local_i, ch in enumerate(items, 1):
                    label = _chunk_citation_tag(
                        ch,
                        include_pages=False,
                        is_flat=is_flat,
                        total_chapters=total_chapters,
                        book_index=book_index,
                        allow_synthetic_part=allow_synthetic_part,
                    )
                    ex = _select_query_window(query, ch.text, max_chars=per_excerpt_chars)
                    blocks.append(f"### Đoạn {local_i} ({label})\n{ex}")
                sys_p = (
                    "Chấm điểm mức độ chứa bằng chứng cho [CÂU HỎI] trên TỪNG đoạn dưới đây (0-3):\n"
                    "0 = không liên quan | 1 = chỉ nhắc lướt/lệch đối tượng | 2 = trả lời một phần hoặc góp ý cho câu hỏi tổng hợp | 3 = trả lời trực tiếp trọng tâm.\n"
                    "CHỈ trả về đúng từng dòng định dạng `1: <0|1|2|3>`, `2: <0|1|2|3>`, ... "
                    "KHÔNG viết lời mở đầu, tiêu đề hay bất kỳ giải thích nào thêm."
                )
                usr_p = f"[CÂU HỎI]\n{query}\n\n" + "\n\n".join(blocks)
                out = self.client.generate_structured(
                    sys_p,
                    usr_p,
                    max_tokens=1024,
                    temperature=0.0,
                    neutral_framing=False,
                    stage=f"mode4_rel_batch_{bi + 1}",
                    call_logs=call_logs,
                )
                parsed: dict[int, int] = {}
                for ln in (out.get("text") or "").splitlines():
                    m_ln = re.match(r"^\s*(?:đoạn\s*)?(\d+)\s*[:：\-]\s*(?:score\s*[:：]\s*)?([0-3])\b", ln.strip(), re.I)
                    if m_ln:
                        parsed[int(m_ln.group(1))] = int(m_ln.group(2))
                return [(offset + li - 1, items[li - 1], parsed.get(li)) for li in range(1, len(items) + 1)]

            batch_outs = self.client.map_parallel(_score_batch, batches)
            scored_map: dict[int, tuple[IndexedChunk, int]] = {}
            missing_pairs: list[tuple[int, IndexedChunk]] = []
            for bres in batch_outs:
                for g_idx, ch, sc in bres:
                    if sc is None:
                        missing_pairs.append((g_idx, ch))
                    else:
                        scored_map[g_idx] = (ch, sc)
            if missing_pairs:
                fb_outs = self.client.map_parallel(_score_one, missing_pairs)
                for (g_idx, _), pair_res in zip(missing_pairs, fb_outs):
                    scored_map[g_idx] = pair_res
            scored = [scored_map[i] for i in range(len(pool)) if i in scored_map]
        else:
            scored = self.client.map_parallel(_score_one, list(enumerate(pool)))

        kept = [(ch, sc) for ch, sc in scored if sc >= 2]
        if not kept:
            # Soft-relevance rescue: broad cross-book synthesis or short factual yes/no questions
            # may get score=1 before the grounding gate verifies support vs INSUFFICIENT_EVIDENCE.
            soft = [(ch, sc) for ch, sc in scored if sc == 1]
            if len(soft) >= 2:
                kept = soft[:6]
            elif len(soft) == 1:
                q_toks = {t for t in tokenize_vi_search(query) if "_" not in t and not t.startswith("ascii:") and len(t) >= 2}
                c_toks = {t for t in tokenize_vi_search(soft[0][0].text) if "_" not in t and not t.startswith("ascii:") and len(t) >= 2}
                if q_toks and (len(q_toks & c_toks) / len(q_toks)) >= 0.45:
                    kept = soft

        # Pointwise & high-overlap rescue when listwise batching drops valid biblio/quote/targeted chunks to 0
        if not kept and batch_sz > 1 and pool and not missing_ents:
            is_biblio = bool(_BIBLIO_QUERY_RE.search(query or ""))
            q_uni = {t for t in tokenize_vi_search(query) if "_" not in t and not t.startswith("ascii:") and len(t) >= 2}
            q_bi = {t for t in tokenize_vi_search(query) if "_" in t}
            ov_ranked: list[tuple[float, int, IndexedChunk]] = []
            biblio_hits: list[IndexedChunk] = []
            for idx_p, ch in enumerate(pool):
                c_toks_all = tokenize_vi_search(ch.text)
                c_uni = {t for t in c_toks_all if "_" not in t and not t.startswith("ascii:") and len(t) >= 2}
                c_bi = {t for t in c_toks_all if "_" in t}
                ov_ratio = (len(q_uni & c_uni) / len(q_uni)) if q_uni else 0.0
                bi_hits = len(q_bi & c_bi)
                if is_biblio and len(_BIBLIO_CHUNK_KW_RE.findall(ch.text[:2500])) >= 2:
                    biblio_hits.append(ch)
                if ov_ratio >= 0.40 or bi_hits >= 2 or (is_biblio and ch in biblio_hits):
                    ov_ranked.append((ov_ratio + 0.12 * bi_hits, idx_p, ch))
            if biblio_hits:
                kept = [(ch, 2) for ch in biblio_hits[:2]]
            elif ov_ranked:
                ov_ranked.sort(key=lambda x: (-x[0], x[1]))
                retry_pairs = [(idx_p, ch) for _, idx_p, ch in ov_ranked[:3]]
                pw_scored = self.client.map_parallel(_score_one, retry_pairs)
                kept = [(ch, sc) for ch, sc in pw_scored if sc >= 2]
                if not kept:
                    # High-overlap verbatim statement/quote probe rescue -> let synthesis + grounding gate decide
                    top_ov, _, top_ch = ov_ranked[0]
                    if top_ov >= 0.55:
                        kept = [(ch, 1) for _, _, ch in ov_ranked[:2]]

        kept.sort(key=lambda pair: -pair[1])
        return [ch for ch, _ in kept]

    def summarize(
        self,
        book_index: BookIndex,
        bm25_index: VietnameseBM25Index,
        *,
        query: str,
        use_agent: bool | None = None,
        target_words: int | None = None,
        index_cache_hit: bool = False,
    ) -> ModeResult:
        t0 = time.perf_counter()
        call_logs: list[dict[str, Any]] = []
        meta = book_index.metadata
        eff_target_words = int(
            target_words
            if target_words is not None
            else (getattr(self.config, "mode4_default_target_words", 150) or 150)
        )

        clean_query = _clean_raw_query(query)
        if not clean_query:
            return ModeResult(
                mode="query",
                summary=ABSTENTION_MESSAGE,
                status_code="INSUFFICIENT_EVIDENCE",
                book_id=meta.book_id,
                book_sha256=meta.content_sha256,
                genre=meta.genre,
                route="empty_query",
                index_cache_hit=index_cache_hit,
                latency_s=round(time.perf_counter() - t0, 3),
            )

        if _is_meta_unanswerable_query(clean_query):
            return ModeResult(
                mode="query",
                summary=ABSTENTION_MESSAGE,
                status_code="INSUFFICIENT_EVIDENCE",
                book_id=meta.book_id,
                book_sha256=meta.content_sha256,
                genre=meta.genre,
                route="meta_unanswerable_abstain",
                index_cache_hit=index_cache_hit,
                call_logs=call_logs,
                latency_s=round(time.perf_counter() - t0, 3),
                metadata={"n_candidates": 0, "n_llm_calls": 0},
            )

        # Fast deterministic out-of-book trap entity/year guard (~1ms, 0 LLM calls) when enabled.
        missing_ents: list[str] = []
        if self.config.entity_guard_mode != "off":
            missing_ents = _missing_distinctive_entities(clean_query, book_index)
            if missing_ents and self.config.entity_guard_mode == "strict_exact":
                return ModeResult(
                    mode="query",
                    summary=ABSTENTION_MESSAGE,
                    status_code="INSUFFICIENT_EVIDENCE",
                    book_id=meta.book_id,
                    book_sha256=meta.content_sha256,
                    genre=meta.genre,
                    route="entity_abstain",
                    index_cache_hit=index_cache_hit,
                    call_logs=call_logs,
                    latency_s=round(time.perf_counter() - t0, 3),
                    metadata={"missing_entities": missing_ents, "n_candidates": 0, "n_llm_calls": 0},
                )

        candidates = self._retrieve_candidates(clean_query, book_index, bm25_index, call_logs, top_k=24)
        # Conditional 2-Hop Query Decomposition: trigger ONLY when query is comparative/multi-hop
        # AND initial retrieval hits < 2 chapters/zones.
        if candidates and _MULTI_HOP_QUERY_RE.search(clean_query):
            distinct_chaps = {c.chapter_id for c in candidates[:8]}
            distinct_zones = {book_index.chunk_position_label(c) for c in candidates[:8]}
            if len(distinct_chaps) < 2 and len(distinct_zones) < 2:
                seen_cids = {c.chunk_id for c in candidates}
                for sub_q in _decompose_multi_hop_query(clean_query):
                    sub_hits = self._retrieve_candidates(sub_q, book_index, bm25_index, call_logs, top_k=12)
                    for sh in sub_hits:
                        if sh.chunk_id not in seen_cids:
                            candidates.append(sh)
                            seen_cids.add(sh.chunk_id)
                candidates = candidates[:28]
        if not candidates:
            return ModeResult(
                mode="query",
                summary=ABSTENTION_MESSAGE,
                status_code="INSUFFICIENT_EVIDENCE",
                book_id=meta.book_id,
                book_sha256=meta.content_sha256,
                genre=meta.genre,
                route="retrieval_abstain",
                index_cache_hit=index_cache_hit,
                call_logs=call_logs,
                latency_s=round(time.perf_counter() - t0, 3),
                metadata={"n_candidates": 0, "n_llm_calls": len(call_logs)},
            )

        include_pages = (not meta.estimated_page) or (meta.input_format in ("pdf_text", "pdf_scan"))
        is_flat_book = meta.structure_type == "flat"
        allow_synthetic_part = bool(
            is_flat_book and re.search(r"\bphần\s+\d+\b", clean_query, re.I)
        )
        total_chapters_n = max(1, len(book_index.body_chapters or book_index.chapters))
        # Only use agentic tool loop when a dedicated `agent_server` is configured (or explicitly forced).
        agent_enabled = bool(self.config.agent_server) if use_agent is None else (use_agent and bool(self.config.agent_server))
        used_evidence: list[IndexedChunk] = []
        raw_answer = ""
        route = "hybrid_think_mode4"
        support_k = int(getattr(self.config, "decider_support_k", 5) or 5)
        q_nli_verified = False

        if agent_enabled:
            route = "agentic_mode4"
            agent_pool = candidates[:12]
            doc_texts = [
                _format_evidence_chunk(c, include_pages=include_pages, is_flat=is_flat_book, total_chapters=total_chapters_n)
                for c in agent_pool
            ]
            agent_req = (
                f"Trả lời câu hỏi dựa tuyệt đối trên các đoạn sách: {clean_query}\n"
                "Trích dẫn [Chương X] (hoặc [Chương X, tr. Y] nếu có số trang). "
                "Nếu các đoạn KHÔNG chứa thông tin trả lời, nộp INSUFFICIENT_EVIDENCE."
            )
            try:
                ag = self.client.run_agentic(doc_texts, request=agent_req, call_logs=call_logs)
                raw_answer = (ag.get("summary") or "").strip()
                ev_doc_idxs = {int(m.group(1)) for sid in (ag.get("evidence_ids") or []) if (m := re.match(r"d(\d+)_", sid))}
                used_evidence = [agent_pool[i] for i in sorted(ev_doc_idxs) if 0 <= i < len(agent_pool)] or agent_pool[:4]
                if not raw_answer or _is_abstention_text(raw_answer):
                    return ModeResult(
                        mode="query",
                        summary=ABSTENTION_MESSAGE,
                        status_code="INSUFFICIENT_EVIDENCE",
                        book_id=meta.book_id,
                        book_sha256=meta.content_sha256,
                        genre=meta.genre,
                        route="agentic_abstain",
                        index_cache_hit=index_cache_hit,
                        call_logs=call_logs,
                        latency_s=round(time.perf_counter() - t0, 3),
                        metadata={"n_candidates": len(candidates), "agent_calls": ag.get("calls"), "n_llm_calls": len(call_logs)},
                    )
            except Exception:
                route = "hybrid_think_mode4"
                raw_answer = ""

        if not raw_answer:
            relevant = self._score_relevance(
                clean_query,
                candidates,
                call_logs,
                is_flat=is_flat_book,
                total_chapters=total_chapters_n,
                book_index=book_index,
                allow_synthetic_part=allow_synthetic_part,
                missing_ents=missing_ents,
            )
            if not relevant:
                if (
                    not missing_ents
                    and len(candidates) >= 3
                    and (
                        allow_synthetic_part
                        or re.search(
                            r"\b(tổng hợp|so sánh|động cơ|trở ngại|mối liên hệ|vai trò|tổng quan|luận điểm|tình tiết)\b",
                            clean_query,
                            re.I,
                        )
                    )
                ):
                    relevant = candidates[:4]
                else:
                    return ModeResult(
                        mode="query",
                        summary=ABSTENTION_MESSAGE,
                        status_code="INSUFFICIENT_EVIDENCE",
                        book_id=meta.book_id,
                        book_sha256=meta.content_sha256,
                        genre=meta.genre,
                        route="hybrid_think_abstain",
                        index_cache_hit=index_cache_hit,
                        call_logs=call_logs,
                        latency_s=round(time.perf_counter() - t0, 3),
                        metadata={"n_candidates": len(candidates), "n_relevant": 0, "n_llm_calls": len(call_logs)},
                    )

            # Focus on top 5 highest-scoring relevant chunks with opaque slot IDs `[S1]..[S5]`
            # so 8B never swaps chapter/page citations across blocks!
            used_evidence = relevant[:5]
            max_synth_ev_chars = min(9000, max(4000, int((int(self.config.max_model_len) - 1800) * 2.1)))
            per_ev_chars = max(900, min(2200, int(max_synth_ev_chars / max(1, len(used_evidence)))))
            q_slot_ids = [f"S{i_s}" for i_s in range(1, len(used_evidence) + 1)]
            ev_tags = [
                _chunk_citation_tag(
                    c,
                    include_pages=include_pages,
                    is_flat=is_flat_book,
                    total_chapters=total_chapters_n,
                    book_index=book_index,
                    allow_synthetic_part=allow_synthetic_part,
                )
                for c in used_evidence
            ]
            q_slot_to_label = dict(zip(q_slot_ids, ev_tags))
            slot_hint_str = ", ".join(f"[{sid}]" for sid in q_slot_ids)
            ev_text = "\n\n".join(
                f"=== NGUỒN [{sid}] ===\n{_select_query_window(clean_query, c.text, max_chars=per_ev_chars)}"
                for sid, c in zip(q_slot_ids, used_evidence)
            )
            # Cap Vietnamese dense chunks conservatively by `max_model_len` (word ratio ~1.5-2.0 tok/word)
            max_synth_ev_words = max(800, int((int(self.config.max_model_len) - 2000) * 0.45))
            if len(ev_text.split()) > max_synth_ev_words:
                ev_text = " ".join(ev_text.split()[:max_synth_ev_words])
            ev_tags = list(dict.fromkeys(ev_tags))
            concise_w = min(eff_target_words, 160)
            synth_req = (
                f"Chỉ dựa tuyệt đối vào các trích đoạn được cung cấp, trả lời TRỰC TIẾP câu hỏi: '{clean_query}'.\n"
                f"- Câu ĐẦU TIÊN phải trả lời thẳng trọng tâm câu hỏi.\n"
                f"- Nếu câu hỏi là câu hỏi Có/Không về một giả định/thể loại/sự kiện SAI so với sách (không có trong bằng chứng), hãy trả lời rõ `Không` hoặc chỉ ghi `INSUFFICIENT_EVIDENCE` — TUYỆT ĐỐI KHÔNG trích thông tin lạc đề.\n"
                f"- CHỈ giữ dữ kiện phục vụ trực tiếp câu hỏi; TUYỆT ĐỐI KHÔNG tóm tắt lan man nội dung ngoài lề.\n"
                f"- Giữ chính xác tuyệt đối tên nhân vật, đối tượng và mốc thời gian như trong trích đoạn (KHÔNG tự suy đoán hoặc đổi tên nhân vật/đối thủ).\n"
                f"- Cuối MỖI ý chứa dữ kiện, BẮT BUỘC gắn đúng mã nguồn CHỈ từ ({slot_hint_str}) lấy từ CHÍNH khối `=== NGUỒN [Sk] ===` chứa thông tin đó (KHÔNG tự viết `[Chương X]`).\n"
                f"- Độ dài súc tích khoảng 90–{concise_w} từ. Nếu bằng chứng hoàn toàn không đủ để trả lời, chỉ ghi INSUFFICIENT_EVIDENCE."
            )
            out, _ = call_with_retry(
                lambda temp, mtoks: self.client.summarize_think(
                    [ev_text],
                    request=synth_req,
                    style="sach",
                    length_text=f"khoảng {concise_w} từ",
                    temperature=temp,
                    max_tokens=mtoks,
                    stage="mode4_synthesis",
                    call_logs=call_logs,
                ),
                lambda r: verify_summary(
                    r.get("summary", ""),
                    ev_text,
                    mode="query",
                    artifacts=r.get("artifacts"),
                    truncated=bool(r.get("truncated")),
                    max_unsupported=6,
                ),
                base_temperature=self.config.temperature,
                base_max_tokens=min(self.config.max_output_tokens, 1280),
                max_tokens_cap=min(self.config.max_output_tokens, 2048),
                max_attempts=2,
            )
            raw_answer = trim_to_complete_sentence((out.get("summary") or "").strip())
            if not raw_answer or _is_abstention_text(raw_answer):
                return ModeResult(
                    mode="query",
                    summary=ABSTENTION_MESSAGE,
                    status_code="INSUFFICIENT_EVIDENCE",
                    book_id=meta.book_id,
                    book_sha256=meta.content_sha256,
                    genre=meta.genre,
                    route="synthesis_abstain",
                    index_cache_hit=index_cache_hit,
                    call_logs=call_logs,
                    latency_s=round(time.perf_counter() - t0, 3),
                    metadata={"n_candidates": len(candidates), "n_relevant": len(used_evidence), "n_llm_calls": len(call_logs)},
                )

            # 2-Tier Surgical System One Decider Gate (k=5, prevents 1 noisy sentence from killing a whole valid answer).
            if (
                self.decider is not None
                and self.decider.enabled
                and self.config.decider_mode != "off"
                and self.config.decider_mode4_enabled
            ):
                d_res = self.decider.faithful_check_scoped(
                    raw_answer,
                    default_source="\n\n".join(c.text for c in used_evidence),
                    threshold=self.config.decider_faithful_threshold,
                    k=support_k,
                )
                if d_res is not None and d_res.get("low"):
                    n_checked = max(1, int(d_res.get("n") or 1))
                    n_low = len(d_res["low"])
                    mean_p = float(d_res.get("mean", 1.0))
                    low_ratio = n_low / n_checked
                    hard_abstain = (
                        mean_p < float(self.config.decider_mode4_mean_threshold)
                        or (low_ratio >= float(self.config.decider_mode4_low_ratio_threshold) and mean_p < 0.55)
                    )
                    if hard_abstain:
                        return ModeResult(
                            mode="query",
                            summary=ABSTENTION_MESSAGE,
                            status_code="INSUFFICIENT_EVIDENCE",
                            book_id=meta.book_id,
                            book_sha256=meta.content_sha256,
                            genre=meta.genre,
                            route="decider_abstain",
                            index_cache_hit=index_cache_hit,
                            call_logs=call_logs,
                            latency_s=round(time.perf_counter() - t0, 3),
                            metadata={
                                "n_candidates": len(candidates),
                                "n_relevant": len(used_evidence),
                                "decider": d_res,
                                "n_llm_calls": len(call_logs),
                            },
                        )
                    # Tier 2: 1-pass surgical repair of ONLY flagged sentences that have non-empty supporting source
                    bad_claims = {re.sub(r"\s+", " ", (x.get("sentence") or "").strip().lower()) for x in d_res["low"]}
                    repaired_ok = False
                    if any(x.get("support") for x in d_res["low"]):
                        flagged_lines = "\n".join(
                            f"- CÂU: {x.get('sentence', '')} (p={x.get('p_true', 0)})\n  NGUỒN GỐC: {' | '.join(x.get('support') or [])[:600]}"
                            for x in d_res["low"][:5]
                        )
                        rep_sys = (
                            "Bạn là biên tập viên kiểm chứng sự thật. CHỈ sửa lại (hoặc xóa nếu không có trong nguồn) các câu bị đánh dấu "
                            "cho trung thực tuyệt đối với NGUỒN GỐC; giữ nguyên các câu còn lại và nhãn `[...]`. CHỈ trả về câu trả lời đã sửa."
                        )
                        rep_usr = f"[CÂU HỎI]\n{clean_query}\n\n[CÂU TRẢ LỜI HIỆN TẠI]\n{raw_answer}\n\n[CÂU CẦN SỬA & NGUỒN GỐC]\n{flagged_lines}"
                        try:
                            rep_out = self.client.generate_structured(
                                rep_sys,
                                rep_usr,
                                max_tokens=768,
                                temperature=0.0,
                                neutral_framing=False,
                                stage="mode4_decider_repair",
                                call_logs=call_logs,
                            )
                            cand_rep = trim_to_complete_sentence((rep_out.get("text") or "").strip())
                            cand_norm = re.sub(r"\s+", " ", cand_rep.lower())
                            still_has_bad = any(bc and bc in cand_norm for bc in bad_claims)
                            if cand_rep and not _is_abstention_text(cand_rep) and len(cand_rep.split()) >= 20 and not still_has_bad:
                                raw_answer = cand_rep
                                repaired_ok = True
                        except Exception:
                            repaired_ok = False
                    if not repaired_ok:
                        # Fallback surgical pruning: drop only flagged sentences when remaining answer stays coherent (>=20 words)
                        kept_paras: list[str] = []
                        for para in raw_answer.splitlines():
                            p_s = para.strip()
                            if not p_s:
                                kept_paras.append("")
                                continue
                            p_sents = split_check_sentences(p_s)
                            if not p_sents:
                                kept_paras.append(p_s)
                                continue
                            kept_s = [
                                s for s in p_sents
                                if re.sub(r"\s+", " ", s.strip().lower()) not in bad_claims
                            ]
                            if kept_s:
                                kept_paras.append(" ".join(kept_s))
                        pruned = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_paras)).strip()
                        if len(pruned.split()) >= 20:
                            raw_answer = pruned
                        elif mean_p < 0.50:
                            return ModeResult(
                                mode="query",
                                summary=ABSTENTION_MESSAGE,
                                status_code="INSUFFICIENT_EVIDENCE",
                                book_id=meta.book_id,
                                book_sha256=meta.content_sha256,
                                genre=meta.genre,
                                route="decider_abstain",
                                index_cache_hit=index_cache_hit,
                                call_logs=call_logs,
                                latency_s=round(time.perf_counter() - t0, 3),
                                metadata={
                                    "n_candidates": len(candidates),
                                    "n_relevant": len(used_evidence),
                                    "decider": d_res,
                                    "n_llm_calls": len(call_logs),
                                },
                            )

                # Optional Decider-Gated 14B Cascade for Mode 4 synthesis
                if self.config.synth_server and getattr(self.config, "decider_cascade_enabled", False):
                    j_q8 = self.decider.judge_summary(ev_text, raw_answer)
                    accept_thr = float(getattr(self.config, "decider_cascade_accept", 3.8) or 3.8)
                    if j_q8 is not None and j_q8["faithfulness"] < accept_thr:
                        try:
                            out_14 = self.client.summarize_think(
                                [ev_text],
                                request=synth_req,
                                style="sach",
                                length_text=f"khoảng {concise_w} từ",
                                temperature=self.config.temperature,
                                max_tokens=min(self.config.max_output_tokens, 1280),
                                force_synth=True,
                                stage="mode4_synthesis_cascade14b",
                                call_logs=call_logs,
                            )
                            cand_14 = trim_to_complete_sentence((out_14.get("summary") or "").strip())
                            if cand_14 and not _is_abstention_text(cand_14):
                                j_q14 = self.decider.judge_summary(ev_text, cand_14)
                                if j_q14 is not None and j_q14["faithfulness"] > j_q8["faithfulness"]:
                                    raw_answer = cand_14
                        except Exception:
                            pass

            # Dual Grounding Gate: BOTH answers the specific query AND supported by evidence!
            max_grd_chars = min(7200, max(2800, int((int(self.config.max_model_len) - 1800) * 1.4)))
            packed_ev = _pack_balanced_evidence(
                clean_query,
                raw_answer,
                used_evidence,
                include_pages=include_pages,
                is_flat=is_flat_book,
                total_chapters=total_chapters_n,
                book_index=book_index,
                max_chars=max_grd_chars,
            )
            hint_note = (
                f"\nLƯU Ý: Thực thể/năm chưa thấy khớp chính xác trong sách: {', '.join(missing_ents)}."
                if (missing_ents and self.config.entity_guard_mode == "hint_only")
                else ""
            )
            grd_sys = (
                "Bạn là kiểm duyệt viên chống bịa đặt. Kiểm tra HAI tiêu chí độc lập giữa [CÂU HỎI], [CÂU TRẢ LỜI] và [BẰNG CHỨNG]:\n"
                "Dòng 1: `ANSWERS_QUERY: YES` nếu [CÂU TRẢ LỜI] giải quyết trực tiếp đúng câu hỏi cụ thể trong [CÂU HỎI]; "
                "`ANSWERS_QUERY: NO` nếu lạc đề hoặc chỉ tóm lược chung khi câu hỏi không thể trả lời.\n"
                "Dòng 2: `SUPPORTED_BY_EVIDENCE: YES` nếu các ý chính bám sát [BẰNG CHỨNG]; "
                "`SUPPORTED_BY_EVIDENCE: NO` nếu bịa đặt hoặc thực thể/sự kiện chính không có trong [BẰNG CHỨNG].\n"
                "Dòng 3: BẮT BUỘC ghi `VERDICT: SUPPORTED` CHỈ KHI cả hai đều `YES`; ngược lại ghi `VERDICT: INSUFFICIENT_EVIDENCE`."
            )
            grd_usr = f"[CÂU HỎI]\n{clean_query}{hint_note}\n\n[CÂU TRẢ LỜI]\n{raw_answer}\n\n[BẰNG CHỨNG]\n{packed_ev}"
            grd_out = self.client.generate_structured(
                grd_sys,
                grd_usr,
                max_tokens=768,
                temperature=0.0,
                neutral_framing=False,
                stage="mode4_grounding_gate",
                call_logs=call_logs,
            )
            grd_lines = [ln.strip().upper() for ln in (grd_out.get("text") or "").splitlines() if ln.strip()]
            verdict_line = next((ln for ln in reversed(grd_lines) if "VERDICT" in ln), grd_lines[-1] if grd_lines else "")
            answers_no = any(re.search(r"ANSWERS_QUERY\s*[:：]\s*NO\b", ln) for ln in grd_lines)
            supported_no = any(re.search(r"SUPPORTED_BY_EVIDENCE\s*[:：]\s*NO\b", ln) for ln in grd_lines)
            if (
                answers_no
                or supported_no
                or re.search(r"VERDICT\s*[:：]\s*INSUFFICIENT", verdict_line)
                or any(ln.startswith("INSUFFICIENT_EVIDENCE") for ln in grd_lines)
                or verdict_line.startswith("INSUFFICIENT")
            ):
                return ModeResult(
                    mode="query",
                    summary=ABSTENTION_MESSAGE,
                    status_code="INSUFFICIENT_EVIDENCE",
                    book_id=meta.book_id,
                    book_sha256=meta.content_sha256,
                    genre=meta.genre,
                    route="grounding_abstain",
                    index_cache_hit=index_cache_hit,
                    call_logs=call_logs,
                    latency_s=round(time.perf_counter() - t0, 3),
                    metadata={"n_candidates": len(candidates), "n_relevant": len(used_evidence), "n_llm_calls": len(call_logs)},
                )

        ev_joined = "\n\n".join(c.text for c in used_evidence)
        raw_answer = strip_leaked_cjk(raw_answer, ev_joined)
        # Strip hallucinated angle-bracket tags `[<Chương 3>]` -> `[Chương 3]`
        raw_answer = re.sub(r"\[<([^>\n]{1,40})>\]", r"[\1]", raw_answer)

        # Asymmetric NLI citation attribution (`jev-8b-r2`) over isolated slot chunks BEFORE rendering labels
        if (
            self.decider is not None
            and self.decider.enabled
            and self.config.decider_mode != "off"
            and raw_answer
            and used_evidence
        ):
            q_slot_ev_map = {
                f"S{i_s}": _select_query_window(clean_query, c.text, max_chars=2400)
                for i_s, c in enumerate(used_evidence, 1)
            }
            raw_answer, q_nli_stats = self.decider.reanchor_citations_nli(
                raw_answer,
                q_slot_ev_map,
                threshold=max(0.45, float(self.config.decider_faithful_threshold)),
                top_tags_per_sent=max(6, len(q_slot_ev_map)),
                k=support_k,
                preserve_multi_tags=True,
            )
            q_nli_verified = bool(q_nli_stats.get("verified_by_nli"))

        local_slot_map = {
            f"S{i_s}": _chunk_citation_tag(
                c,
                include_pages=include_pages,
                is_flat=is_flat_book,
                total_chapters=total_chapters_n,
                book_index=book_index,
                allow_synthetic_part=allow_synthetic_part,
            )
            for i_s, c in enumerate(used_evidence, 1)
        }
        raw_answer, _, invalid_q_slots = render_slot_citations(raw_answer, local_slot_map)
        q_ev_map: dict[str, str] = {}
        q_tags: list[str] = []
        for c in used_evidence:
            t_lbl = _chunk_citation_tag(
                c,
                include_pages=include_pages,
                is_flat=is_flat_book,
                total_chapters=total_chapters_n,
                book_index=book_index,
                allow_synthetic_part=allow_synthetic_part,
            )
            if t_lbl not in q_tags:
                q_tags.append(t_lbl)
            q_ev_map[t_lbl] = (q_ev_map.get(t_lbl, "") + " " + _select_query_window(clean_query, c.text, max_chars=2200)).strip()
        reanchored_ans, _ = verify_and_reanchor_citations(
            raw_answer,
            q_ev_map,
            allowed_tags=q_tags,
            min_inline_hits=2,
            allow_fallback_footer=True,
            reanchor_existing=(not q_nli_verified),
        )
        grounded_summary, citations, removed_cites = _audit_query_citations(
            reanchored_ans,
            used_evidence,
            include_pages=include_pages,
            page_count=meta.page_count,
            is_flat=is_flat_book,
            total_chapters=total_chapters_n,
            book_index=book_index,
            allow_synthetic_part=allow_synthetic_part,
        )
        # Flat book + explicit `Phần N` query: also expose Luna-compliant `[Đầu/Giữa/Cuối sách]` position tag!
        if (
            is_flat_book
            and allow_synthetic_part
            and re.search(r"\[Phần\s+\d+", grounded_summary, re.I)
            and not re.search(r"\[(?:Đầu|Giữa|Cuối)\s+sách", grounded_summary, re.I)
        ):
            pos_labels = list(dict.fromkeys(book_index.chunk_position_label(c) for c in used_evidence))[:3]
            if pos_labels:
                pos_refs = ", ".join(f"[{pl}]" for pl in pos_labels)
                grounded_summary = f"{grounded_summary}\n\n*Vị trí đối chiếu: {pos_refs}*".strip()
        removed_cites += invalid_q_slots
        ver = verify_summary(
            grounded_summary,
            ev_joined,
            mode="query",
            toc_headings=book_index.toc_headings,
            page_count=meta.page_count if include_pages else None,
            length_spec=parse_length_request(f"khoảng {eff_target_words} từ"),
            max_unsupported=6,
        )
        return ModeResult(
            mode="query",
            summary=grounded_summary,
            status_code="OK" if grounded_summary else "EMPTY_SUMMARY",
            book_id=meta.book_id,
            book_sha256=meta.content_sha256,
            genre=meta.genre,
            route=route,
            index_cache_hit=index_cache_hit,
            target_words=eff_target_words,
            citations=citations,
            verification={"passed": ver.passed, "failed_checks": ver.failed_checks, "details": ver.details},
            call_logs=call_logs,
            latency_s=round(time.perf_counter() - t0, 3),
            metadata={
                "n_candidates": len(candidates),
                "n_relevant": len(used_evidence),
                "phantom_citations_removed": removed_cites,
                "n_llm_calls": len(call_logs),
            },
        )
