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
from src.core.think_protocol import parse_length_request
from src.core.verifier import verify_summary
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.bm25 import HybridRetriever, VietnameseBM25Index
from src.indexing.models import BookIndex, IndexedChunk
from src.indexing.store import BookIndexStore
from src.modes.base import ModeResult

ABSTENTION_MESSAGE = "Cuốn sách không đề cập hoặc không cung cấp đủ thông tin để trả lời câu hỏi này."

_ABSTAIN_RE = re.compile(
    r"(sách không đề cập|không có thông tin|không được nhắc tới|tài liệu không nêu|"
    r"không đủ thông tin|không thấy đề cập|không tìm thấy trong sách|insufficient_evidence)",
    re.I,
)
_SCORE_RE = re.compile(r"SCORE\s*[:：]\s*([0-3])\b", re.I)
_CHAP_CITE_RE = re.compile(r"(\[?\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+)\b[^\]]*\]?)", re.I)
_PAGE_NUM_RE = re.compile(r"(?:\btr\.|\btrang\b|\bp\.)\s*(\d+)", re.I)


def _format_evidence_chunk(ch: IndexedChunk, include_pages: bool) -> str:
    loc = f"Chương {ch.chapter_id}, tr. {ch.page_start}" if include_pages else f"Chương {ch.chapter_id}"
    return f"[{loc} — {ch.chapter_title}]\n{ch.text}"


def _audit_query_citations(
    summary: str,
    evidence_chunks: list[IndexedChunk],
    *,
    include_pages: bool,
    page_count: int,
) -> tuple[str, list[dict[str, Any]], int]:
    """Strip invalid chapter/page citations and ensure grounded citation anchors."""
    allowed_chaps = {c.chapter_id for c in evidence_chunks}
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
        seen_c: set[int] = set()
        anchors: list[str] = []
        for c in evidence_chunks:
            if c.chapter_id in seen_c:
                continue
            seen_c.add(c.chapter_id)
            cited_chaps.add(c.chapter_id)
            anchors.append(f"[Chương {c.chapter_id}, tr. {c.page_start}]" if include_pages else f"[Chương {c.chapter_id}]")
            if len(anchors) >= 3:
                break
        cleaned = f"{cleaned}\n\n*Nguồn đối chiếu: {', '.join(anchors)}*".strip()

    citations = [
        {
            "chapter_id": c.chapter_id,
            "chapter_title": c.chapter_title,
            "page_start": c.page_start,
            "page_end": c.page_end,
            "chunk_id": c.chunk_id,
        }
        for c in evidence_chunks
        if c.chapter_id in cited_chaps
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
    ) -> None:
        self.client = client
        self.config = config
        self.store = store
        self.dense_scorer = dense_scorer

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
        retriever = HybridRetriever(bm25_index, book_index.chunks, dense_scorer=self.dense_scorer)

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
        return [chunk_map[cid] for cid in ranked_ids]

    def _score_relevance(
        self,
        query: str,
        candidates: list[IndexedChunk],
        call_logs: list[dict[str, Any]],
    ) -> list[IndexedChunk]:
        def _score_one(pair: tuple[int, IndexedChunk]) -> tuple[IndexedChunk, int]:
            idx, ch = pair
            sys_p = (
                "Đánh giá xem [ĐOẠN SÁCH] có chứa bằng chứng trực tiếp để trả lời [CÂU HỎI] hay không.\n"
                "Chấm điểm 0-3 (CẨN TRỌNG với câu hỏi bẫy có từ khóa giống nhưng khác đối tượng/chi tiết):\n"
                "0 = hoàn toàn không liên quan\n"
                "1 = chỉ nhắc lướt từ khóa hoặc cùng chủ đề chung, KHÔNG trả lời được đúng câu hỏi\n"
                "2 = chứa dữ kiện trực tiếp trả lời một phần câu hỏi\n"
                "3 = chứa bằng chứng rõ ràng, trả lời trực tiếp trọng tâm câu hỏi\n"
                "Dòng đầu BẮT BUỘC ghi đúng định dạng `SCORE: <0|1|2|3>`."
            )
            user_p = f"[CÂU HỎI]\n{query}\n\n[ĐOẠN SÁCH — Chương {ch.chapter_id}]\n{ch.text[:2500]}"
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

        scored = self.client.map_parallel(_score_one, list(enumerate(candidates[:16])))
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
        agent_enabled = bool(self.config.agent_server) if use_agent is None else use_agent
        used_evidence: list[IndexedChunk] = []
        raw_answer = ""
        route = "hybrid_think_mode4"

        if agent_enabled:
            route = "agentic_mode4"
            agent_pool = candidates[:12]
            doc_texts = [_format_evidence_chunk(c, include_pages=include_pages) for c in agent_pool]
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
                if not raw_answer or _ABSTAIN_RE.search(raw_answer):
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
                # Fall back cleanly to Hybrid Think scorer if agent endpoint fails
                route = "hybrid_think_mode4"
                raw_answer = ""

        if not raw_answer:
            relevant = self._score_relevance(query, candidates, call_logs)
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
            ev_text = "\n\n".join(_format_evidence_chunk(c, include_pages=include_pages) for c in used_evidence)
            cite_hint = "[Chương X, tr. Y]" if include_pages else "[Chương X]"
            synth_req = (
                f"Chỉ dựa tuyệt đối vào các trích đoạn được cung cấp, trả lời trực tiếp câu hỏi: '{query}'. "
                f"Loại bỏ nội dung ngoài lề, trích dẫn rõ {cite_hint} theo đúng nhãn nguồn, khoảng {target_words} từ. "
                "Nếu bằng chứng không đủ để trả lời, chỉ ghi INSUFFICIENT_EVIDENCE."
            )
            out = self.client.summarize_think(
                [ev_text],
                request=synth_req,
                style="sach",
                length_text=f"khoảng {target_words} từ",
                temperature=self.config.temperature,
                max_tokens=min(self.config.max_output_tokens, 1536),
                stage="mode4_synthesis",
                call_logs=call_logs,
            )
            raw_answer = (out.get("summary") or "").strip()
            if not raw_answer or _ABSTAIN_RE.search(raw_answer):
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

            # Binary Grounding Gate: reject answers that extrapolate or fail to answer the exact question
            grd_sys = (
                "Bạn là kiểm duyệt viên chống bịa đặt. Kiểm tra xem [CÂU TRẢ LỜI] có trả lời ĐÚNG [CÂU HỎI] "
                "dựa TRỰC TIẾP trên [BẰNG CHỨNG] hay đang suy diễn/gán ghép ngoài sách vì sách không đề cập chi tiết đó.\n"
                "Nếu bằng chứng không trả lời trực tiếp câu hỏi hoặc câu trả lời phải suy đoán, chỉ trả lời dòng đầu: `INSUFFICIENT_EVIDENCE`.\n"
                "Nếu được chứng minh trực tiếp rõ ràng, trả lời dòng đầu: `SUPPORTED`."
            )
            grd_usr = f"[CÂU HỎI]\n{query}\n\n[CÂU TRẢ LỜI]\n{raw_answer}\n\n[BẰNG CHỨNG]\n{ev_text[:4500]}"
            grd_out = self.client.generate_structured(
                grd_sys,
                grd_usr,
                max_tokens=64,
                temperature=0.0,
                stage="mode4_grounding_gate",
                call_logs=call_logs,
            )
            grd_first = (grd_out.get("text") or "").strip().splitlines()[0].upper() if (grd_out.get("text") or "").strip() else ""
            if grd_first.startswith("INSUFFICIENT_EVIDENCE"):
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
