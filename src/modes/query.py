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
from src.core.verifier import call_with_retry, trim_to_complete_sentence, verify_summary
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.bm25 import HybridRetriever, VietnameseBM25Index
from src.indexing.models import BookIndex, IndexedChunk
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
_PAGE_NUM_RE = re.compile(r"(?:\btr\.|\btrang\b|\bp\.)\s*(\d+)", re.I)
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


def _chunk_position_label(ch: IndexedChunk, total_chapters: int) -> str:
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
) -> str:
    """Return truthful citation label without calling `Lời nói đầu` or flat books `[Chương 1]`."""
    title_low = (ch.chapter_title or "").lower()
    if ch.section_role == "front_matter" or any(
        k in title_low for k in ("lời nói đầu", "mục lục", "table of contents", "lời tựa", "lời giới thiệu")
    ):
        base = ch.chapter_title.split(":")[0].strip()[:40] or "Lời nói đầu"
    elif ch.section_role == "appendix" or "phụ lục" in title_low:
        base = ch.chapter_title.split(":")[0].strip()[:40] or "Phụ lục"
    elif ch.section_role == "back_matter" or any(
        k in title_low for k in ("tài liệu tham khảo", "lời bạt", "thư mục", "chỉ mục")
    ):
        base = ch.chapter_title.split(":")[0].strip()[:40] or "Phần cuối"
    elif is_flat:
        base = _chunk_position_label(ch, total_chapters)
    else:
        m_c = _CHAP_CITE_RE.search(ch.chapter_title or "")
        base = f"Chương {m_c.group(2)}" if m_c else f"Chương {ch.chapter_id}"
    return f"{base}, tr. {ch.page_start}" if include_pages else base


def _format_evidence_chunk(
    ch: IndexedChunk,
    include_pages: bool,
    *,
    is_flat: bool = False,
    total_chapters: int = 1,
) -> str:
    loc = _chunk_citation_tag(ch, include_pages=include_pages, is_flat=is_flat, total_chapters=total_chapters)
    return f"[{loc} — {ch.chapter_title}]\n{ch.text}"


def _select_query_window(query: str, text: str, max_chars: int = 5500) -> str:
    """Select query-centered evidence window instead of blindly slicing `text[:2500]`."""
    t = (text or "").strip()
    if len(t) <= max_chars:
        return t
    sents = split_check_sentences(t)
    if not sents:
        return t[:max_chars]
    q_toks = set(tokenize_vi_search(query))
    scored: list[tuple[int, int]] = []
    for i, s in enumerate(sents):
        s_toks = set(tokenize_vi_search(s))
        overlap = len(q_toks & s_toks)
        scored.append((overlap, i))
    top_idxs = [i for ov, i in sorted(scored, key=lambda x: (-x[0], x[1])) if ov > 0][:12]
    chosen: set[int] = {0}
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
    max_chars: int = 7200,
) -> str:
    """Pack supporting evidence from EVERY chunk in `evidence_chunks` (never blind `ev_text[:4500]`)."""
    if not evidence_chunks:
        return ""
    per_chunk = max(600, int(max_chars / len(evidence_chunks)))
    blocks: list[str] = []
    probe = f"{query} {answer}"
    for ch in evidence_chunks:
        loc = _chunk_citation_tag(ch, include_pages=include_pages, is_flat=is_flat, total_chapters=total_chapters)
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
) -> tuple[str, list[dict[str, Any]], int]:
    """Strip invalid chapter/page citations and ensure truthful grounded citation anchors."""
    allowed_chaps = {c.chapter_id for c in evidence_chunks if c.section_role == "body"}
    for c in evidence_chunks:
        m_c = _CHAP_CITE_RE.search(c.chapter_title or "")
        if m_c and c.section_role == "body":
            allowed_chaps.add(int(m_c.group(2)))
    removed = 0
    cited_chaps: set[int] = set()

    def _repl(m: re.Match[str]) -> str:
        nonlocal removed
        tok, num = m.group(1), int(m.group(2))
        if num not in allowed_chaps:
            removed += 1
            return ""
        if include_pages:
            pm = _PAGE_NUM_RE.search(tok)
            if pm and not (1 <= int(pm.group(1)) <= max(1, page_count)):
                removed += 1
                return f"[Chương {num}]"
        cited_chaps.add(num)
        return tok

    cleaned = _CHAP_CITE_RE.sub(_repl, summary or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()

    if not cited_chaps and evidence_chunks:
        seen_tags: set[str] = set()
        anchors: list[str] = []
        for c in evidence_chunks:
            tag = _chunk_citation_tag(c, include_pages=include_pages, is_flat=is_flat, total_chapters=total_chapters)
            if tag in seen_tags:
                continue
            seen_tags.add(tag)
            anchors.append(f"[{tag}]")
            if c.section_role == "body":
                cited_chaps.add(c.chapter_id)
            if len(anchors) >= 3:
                break
        if anchors:
            cleaned = f"{cleaned}\n\n*Nguồn đối chiếu: {', '.join(anchors)}*".strip()

    citations = [
        {
            "chapter_id": c.chapter_id,
            "chapter_title": c.chapter_title,
            "label": _chunk_citation_tag(c, include_pages=include_pages, is_flat=is_flat, total_chapters=total_chapters),
            "page_start": c.page_start,
            "page_end": c.page_end,
            "chunk_id": c.chunk_id,
        }
        for c in evidence_chunks
        if (not cited_chaps or c.chapter_id in cited_chaps or c.section_role != "body")
    ]
    return cleaned, citations, removed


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
                max_tokens=120,
                temperature=0.0,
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
        for qi, q_str in enumerate(queries):
            weight = 1.0 if qi == 0 else 0.6
            hits = retriever.retrieve(
                q_str,
                top_k=16,
                chapter_cap=3,
                allowed_roles={"body", "appendix"},
            )
            for ch, sc in hits:
                chunk_map[ch.chunk_id] = ch
                score_by_cid[ch.chunk_id] = max(score_by_cid.get(ch.chunk_id, 0.0), sc * weight)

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
    ) -> list[IndexedChunk]:
        def _score_one(pair: tuple[int, IndexedChunk]) -> tuple[IndexedChunk, int]:
            idx, ch = pair
            label = _chunk_citation_tag(ch, include_pages=False, is_flat=is_flat, total_chapters=total_chapters)
            excerpt = _select_query_window(query, ch.text, max_chars=5500)
            sys_p = (
                "Đánh giá xem [ĐOẠN SÁCH] có chứa bằng chứng trực tiếp để trả lời [CÂU HỎI] hay không.\n"
                "Chấm điểm 0-3 (CẨN TRỌNG với câu hỏi bẫy có từ khóa giống nhưng khác đối tượng/chi tiết):\n"
                "0 = hoàn toàn không liên quan\n"
                "1 = chỉ nhắc lướt từ khóa hoặc cùng chủ đề chung, KHÔNG trả lời được đúng câu hỏi\n"
                "2 = chứa dữ kiện trực tiếp trả lời một phần câu hỏi\n"
                "3 = chứa bằng chứng rõ ràng, trả lời trực tiếp trọng tâm câu hỏi\n"
                "Dòng đầu BẮT BUỘC ghi đúng định dạng `SCORE: <0|1|2|3>`."
            )
            user_p = f"[CÂU HỎI]\n{query}\n\n[ĐOẠN SÁCH — {label}]\n{excerpt}"
            out = self.client.generate_structured(
                sys_p,
                user_p,
                max_tokens=96,
                temperature=0.0,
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
        scored = self.client.map_parallel(_score_one, list(enumerate(candidates[:rel_cap])))
        kept = [(ch, sc) for ch, sc in scored if sc >= 2]
        kept.sort(key=lambda pair: -pair[1])
        return [ch for ch, _ in kept]

    def summarize(
        self,
        book_index: BookIndex,
        bm25_index: VietnameseBM25Index,
        *,
        query: str,
        use_agent: bool | None = None,
        target_words: int = 350,
        index_cache_hit: bool = False,
    ) -> ModeResult:
        t0 = time.perf_counter()
        call_logs: list[dict[str, Any]] = []
        meta = book_index.metadata

        if not (query or "").strip():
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

        # Fast deterministic out-of-book trap entity/year guard (~1ms, 0 LLM calls) when enabled.
        missing_ents: list[str] = []
        if self.config.entity_guard_mode != "off":
            missing_ents = _missing_distinctive_entities(query, book_index)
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

        candidates = self._retrieve_candidates(query, book_index, bm25_index, call_logs, top_k=24)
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
        total_chapters_n = max(1, len(book_index.body_chapters or book_index.chapters))
        # Only use agentic tool loop when a dedicated `agent_server` is configured (or explicitly forced).
        agent_enabled = bool(self.config.agent_server) if use_agent is None else (use_agent and bool(self.config.agent_server))
        used_evidence: list[IndexedChunk] = []
        raw_answer = ""
        route = "hybrid_think_mode4"

        if agent_enabled:
            route = "agentic_mode4"
            agent_pool = candidates[:12]
            doc_texts = [
                _format_evidence_chunk(c, include_pages=include_pages, is_flat=is_flat_book, total_chapters=total_chapters_n)
                for c in agent_pool
            ]
            agent_req = (
                f"Trả lời câu hỏi dựa tuyệt đối trên các đoạn sách: {query}\n"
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
                query,
                candidates,
                call_logs,
                is_flat=is_flat_book,
                total_chapters=total_chapters_n,
            )
            if not relevant:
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

            used_evidence = relevant[:8]
            ev_text = "\n\n".join(
                _format_evidence_chunk(c, include_pages=include_pages, is_flat=is_flat_book, total_chapters=total_chapters_n)
                for c in used_evidence
            )
            cite_hint = "[<Nhãn nguồn>, tr. Y]" if include_pages else "[<Nhãn nguồn>]"
            synth_req = (
                f"Chỉ dựa tuyệt đối vào các trích đoạn được cung cấp, trả lời trực tiếp câu hỏi: '{query}'. "
                f"Loại bỏ nội dung ngoài lề, trích dẫn rõ {cite_hint} theo đúng nhãn nguồn, khoảng {target_words} từ. "
                "Nếu bằng chứng không đủ để trả lời, chỉ ghi INSUFFICIENT_EVIDENCE."
            )
            out, _ = call_with_retry(
                lambda temp, mtoks: self.client.summarize_think(
                    [ev_text],
                    request=synth_req,
                    style="sach",
                    length_text=f"khoảng {target_words} từ",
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
                base_max_tokens=min(self.config.max_output_tokens, 1536),
                max_tokens_cap=min(self.config.max_output_tokens, 2304),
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

            # Selective System One sentence-level entailment gate (1 batched call when configured).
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
                )
                if d_res is not None and d_res["min"] < self.config.decider_faithful_threshold:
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

            # Binary Grounding Gate: balanced packing across ALL `used_evidence` chunks (never blind `ev_text[:4500]`).
            packed_ev = _pack_balanced_evidence(
                query,
                raw_answer,
                used_evidence,
                include_pages=include_pages,
                is_flat=is_flat_book,
                total_chapters=total_chapters_n,
                max_chars=7200,
            )
            hint_note = (
                f"\nLƯU Ý: Thực thể/năm chưa thấy khớp chính xác trong sách: {', '.join(missing_ents)}."
                if (missing_ents and self.config.entity_guard_mode == "hint_only")
                else ""
            )
            grd_sys = (
                "Bạn là kiểm duyệt viên chống bịa đặt. Trước hết hãy tìm đúng câu trong [BẰNG CHỨNG] trả lời trực tiếp [CÂU HỎI].\n"
                "Dòng 1: trích ngắn bằng chứng trực tiếp (hoặc ghi 'KHÔNG CÓ').\n"
                "Dòng 2: nếu bằng chứng KHÔNG trả lời trực tiếp hoặc [CÂU TRẢ LỜI] suy diễn ngoài sách, ghi `INSUFFICIENT_EVIDENCE`; "
                "nếu được chứng minh trực tiếp rõ ràng, ghi `SUPPORTED`."
            )
            grd_usr = f"[CÂU HỎI]\n{query}{hint_note}\n\n[CÂU TRẢ LỜI]\n{raw_answer}\n\n[BẰNG CHỨNG]\n{packed_ev}"
            grd_out = self.client.generate_structured(
                grd_sys,
                grd_usr,
                max_tokens=128,
                temperature=0.0,
                stage="mode4_grounding_gate",
                call_logs=call_logs,
            )
            grd_lines = [ln.strip().upper() for ln in (grd_out.get("text") or "").splitlines() if ln.strip()]
            grd_verdict = grd_lines[-1] if grd_lines else ""
            if any(ln.startswith("INSUFFICIENT_EVIDENCE") for ln in grd_lines) or grd_verdict.startswith("INSUFFICIENT"):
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

        grounded_summary, citations, removed_cites = _audit_query_citations(
            raw_answer,
            used_evidence,
            include_pages=include_pages,
            page_count=meta.page_count,
            is_flat=is_flat_book,
            total_chapters=total_chapters_n,
        )
        ver = verify_summary(
            grounded_summary,
            "\n\n".join(c.text for c in used_evidence),
            mode="query",
            toc_headings=book_index.toc_headings,
            page_count=meta.page_count if include_pages else None,
            length_spec=parse_length_request(f"khoảng {target_words} từ"),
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
            target_words=target_words,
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
