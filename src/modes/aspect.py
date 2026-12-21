"""Mode 3 Engine: Thematic / Aspect-Based Book Summarization (`aspect_auto` & `aspect_custom`).

Solves the baseline failure (`Aspect Coverage = 2.10`, `Citation = 2.40`) by:
1. Discovering 4-6 cross-cutting themes (`aspect_auto`) or honoring user `custom_aspects`.
2. Gathering multi-chapter evidence per aspect via Contextual BM25/Dense + `chapter_cap=2`.
3. Synthesizing each aspect independently in parallel (`parallel=8`) like `summarize_legal`.
4. Enforcing a deterministic Citation Grounding Gate so every `[Chương X]` exists in input evidence.
"""
from __future__ import annotations

import re
import time
from typing import Any, Callable

from src.core.config import BookSumV3Config
from src.core.think_protocol import parse_length_request
from src.core.verifier import call_with_retry, trim_to_complete_sentence, verify_summary
from src.core.vllm_adapter import ContextLengthError, DualProtocolVLLMClient
from src.indexing.bm25 import HybridRetriever, VietnameseBM25Index
from src.indexing.models import BookIndex, IndexedChunk
from src.indexing.store import BookIndexStore
from src.modes.base import ModeResult

_DEFAULT_NONFICTION_THEMES = [
    "Tư duy & Luận điểm Cốt lõi",
    "Mô hình & Nguyên tắc Vận hành",
    "Phương pháp & Quy trình Áp dụng Thực tế",
    "Sai lầm Cần tránh & Điều kiện Thành công",
]
_DEFAULT_FICTION_THEMES = [
    "Hệ thống Nhân vật & Động cơ Tâm lý",
    "Bối cảnh Xã hội & Không gian Nghệ thuật",
    "Xung đột Trung tâm & Bước ngoặt Cốt truyện",
    "Thông điệp Tư tưởng & Giá trị Tác phẩm",
]
_LINE_PREFIX_RE = re.compile(r"^\s*(?:[-*•+]|\d+[.)]|#+\s*)\s*")
_CHAP_CITE_RE = re.compile(r"(\[?\b(?:chương|phần|hồi|quyển|chapter|part)\s+(\d+|[ivxlcdm]+)\b[^\]]*\]?)", re.I)
_ROMAN_VAL = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_THEME_KEYWORDS_FICTION = (
    "nhân vật", "tâm lý", "xung đột", "bối cảnh", "chủ đề", "thông điệp", "giá trị", "nghệ thuật",
    "tình yêu", "gia đình", "xã hội", "tình bạn", "trưởng thành", "định mệnh", "bi kịch", "lý tưởng",
    "mâu thuẫn", "quá khứ", "tương lai", "ký ức", "áp lực", "hành trình", "chiến tranh", "đời sống",
    "tự do", "cô đơn", "phản bội", "lòng tham", "hy vọng", "nỗi đau", "khát vọng", "bóng tối",
)
_COMMON_SURNAMES = {
    "nguyễn", "trần", "lê", "phạm", "hoàng", "huỳnh", "phan", "vũ", "võ", "đặng", "bùi", "đỗ", "hồ",
    "ngô", "dương", "lý", "trương", "đào", "đinh", "trịnh", "lương", "tô", "mai", "tạ", "chu", "hà",
}


def _looks_like_bare_character_name(label: str) -> bool:
    """Detect bare 2-4 word Title-Cased personal names (e.g. `Trương Tiêu Tiêu`) without rejecting abstract themes."""
    words = [w.strip(",.;:!?()[]{}") for w in (label or "").split() if w.strip()]
    if not (2 <= len(words) <= 4):
        return False
    low = label.lower()
    if any(kw in low for kw in _THEME_KEYWORDS_FICTION):
        return False
    if not all(w[:1].isupper() and w.isalpha() for w in words):
        return False
    return words[0].lower() in _COMMON_SURNAMES or len(words) == 2


def _chunk_position_label(ch: IndexedChunk, total_chunks: int) -> str:
    """Honest relative position label for flat books lacking real numbered chapters."""
    total = max(1, total_chunks)
    if ch.chunk_index_in_chapter <= 0 and ch.chapter_id <= max(1, total // 3):
        return "Đầu sách"
    ratio = ch.chapter_id / total
    if ratio <= 0.34:
        return "Đầu sách"
    if ratio <= 0.67:
        return "Giữa sách"
    return "Cuối sách"


def _parse_chap_num(token: str) -> int | None:
    tok = (token or "").strip().lower()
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


def _resolve_chunk_chap_num(ch: IndexedChunk, valid_toc_nums: set[int]) -> int:
    m = _CHAP_CITE_RE.search(ch.chapter_title or "")
    if m:
        parsed = _parse_chap_num(m.group(2))
        if parsed is not None and (not valid_toc_nums or parsed in valid_toc_nums):
            return parsed
    if not valid_toc_nums or ch.chapter_id in valid_toc_nums:
        return ch.chapter_id
    return min(valid_toc_nums, key=lambda n: abs(n - ch.chapter_id))


def _format_chunk_for_aspect(
    ch: IndexedChunk,
    include_pages: bool,
    chap_num: int | None = None,
    *,
    is_flat: bool = False,
    total_chapters: int = 1,
) -> str:
    if is_flat and chap_num is None:
        pos = _chunk_position_label(ch, total_chapters)
        loc = f"{pos}, tr. {ch.page_start}" if include_pages else pos
        return f"[{loc}]\n{ch.text}"
    cid = chap_num if chap_num is not None else ch.chapter_id
    loc = f"Chương {cid}, tr. {ch.page_start}" if include_pages else f"Chương {cid}"
    return f"[{loc} — {ch.chapter_title}]\n{ch.text}"


def _ground_section_citations(
    text: str,
    allowed_chaps: set[int],
    valid_toc_nums: set[int],
    *,
    allow_chapter_fallback: bool = True,
) -> tuple[str, int, set[int]]:
    """Strip phantom citations and guarantee every aspect cites only grounded chapters."""
    removed = 0
    valid_pool = allowed_chaps & valid_toc_nums if valid_toc_nums else allowed_chaps
    kept_chaps: set[int] = set()

    def _repl(m: re.Match[str]) -> str:
        nonlocal removed
        full_tok, num_str = m.group(1), m.group(2)
        num = _parse_chap_num(num_str)
        if num is not None and num in valid_pool:
            kept_chaps.add(num)
            return full_tok
        removed += 1
        return ""

    cleaned = _CHAP_CITE_RE.sub(_repl, text or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned).strip()

    if allow_chapter_fallback and valid_pool:
        if not kept_chaps:
            refs = ", ".join(f"[Chương {c}]" for c in sorted(valid_pool)[:4])
            cleaned = f"{cleaned}\n\n*Nguồn đối chiếu: {refs}*".strip()
            kept_chaps = set(sorted(valid_pool)[:4])

    return cleaned, removed, kept_chaps


class AspectSummarizer:
    """Mode 3 (`aspect_auto` & `aspect_custom`) cross-chapter synthesis engine."""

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

    def _extract_auto_themes(
        self,
        book_index: BookIndex,
        l1_cache: dict[str, str],
        call_logs: list[dict[str, Any]],
    ) -> list[str]:
        body_chapters = book_index.body_chapters or book_index.chapters
        genre = book_index.metadata.genre
        # Sample evenly across ALL body chapters (up to 24), preferring L1 notes or middle representative text.
        if len(body_chapters) > 24:
            step = len(body_chapters) / 24
            sampled = [body_chapters[min(len(body_chapters) - 1, int(i * step))] for i in range(24)]
        else:
            sampled = list(body_chapters)
        overview_parts: list[str] = []
        for ch in sampled:
            cached = (l1_cache.get(f"ch_{ch.chapter_id}") or "").strip()
            if cached:
                snippet = " ".join(cached.split()[:90])
            else:
                words = book_index.chapter_text(ch.chapter_id).split()
                mid = max(0, (len(words) // 2) - 45) if len(words) > 220 else 0
                snippet = " ".join(words[mid : mid + 90])
            overview_parts.append(f"- {ch.title}: {snippet}")
        genre_rule = (
            " Với tiểu thuyết/truyện, TUYỆT ĐỐI KHÔNG dùng tên riêng nhân vật đơn lẻ làm tên trụ cột "
            "(phải đặt theo chủ đề, xung đột, tâm lý hoặc giá trị tư tưởng trừu tượng)."
            if genre == "fiction"
            else ""
        )
        sys_p = (
            "Bạn là chuyên gia phân tích cấu trúc sách. Hãy rút trích ĐÚNG 4 đến 6 trụ cột kiến thức/chủ đề "
            "lớn nhất xuyên suốt toàn cuốn sách (phá vỡ ranh giới chương, KHÔNG lặp lại tên 'Chương 1', 'Chương 2'). "
            f"Mỗi dòng viết đúng 1 tên trụ cột ngắn gọn (4–10 từ), đánh số 1., 2., 3., ...{genre_rule}"
        )
        user_p = f"Thể loại: {genre}\n[Tổng quan các phần]\n" + "\n".join(overview_parts)
        out = self.client.generate_structured(
            sys_p,
            user_p,
            max_tokens=300,
            temperature=0.0,
            stage="mode3_auto_themes",
            call_logs=call_logs,
        )
        themes: list[str] = []
        for raw_ln in out["text"].splitlines():
            clean = _LINE_PREFIX_RE.sub("", raw_ln).strip(" *:-")
            if not clean or len(clean.split()) < 2:
                continue
            if re.match(r"^(chương|chapter)\s+\d+$", clean, re.I):
                continue
            if genre == "fiction" and _looks_like_bare_character_name(clean):
                continue
            if clean not in themes:
                themes.append(clean[:90])
            if len(themes) == 6:
                break

        defaults = _DEFAULT_FICTION_THEMES if genre == "fiction" else _DEFAULT_NONFICTION_THEMES
        for d in defaults:
            if len(themes) >= 4:
                break
            if d not in themes:
                themes.append(d)
        return themes[:6]

    def _gather_evidence(
        self,
        aspect: str,
        retriever: HybridRetriever,
        book_index: BookIndex,
    ) -> list[IndexedChunk]:
        hits = retriever.retrieve(
            aspect,
            top_k=8,
            chapter_cap=2,
            allowed_roles={"body"},
        )
        chunks = [ch for ch, _ in hits]
        body_chapters = book_index.body_chapters or book_index.chapters

        # Fallback to opening/representative body chunks when lexical BM25 yields <2 chapters or empty
        seen_ids = {c.chunk_id for c in chunks}
        distinct_chaps = {c.chapter_id for c in chunks}
        if (not chunks or (len(body_chapters) >= 2 and len(distinct_chaps) < 2)) and body_chapters:
            step = max(1, len(body_chapters) // 4)
            for ch in body_chapters[::step]:
                ch_chunks = book_index.chunks_for_chapter(ch.chapter_id)
                if not ch_chunks:
                    continue
                cand = ch_chunks[0]
                if cand.chunk_id not in seen_ids:
                    chunks.append(cand)
                    seen_ids.add(cand.chunk_id)
                    distinct_chaps.add(cand.chapter_id)
                if len(chunks) >= 8:
                    break
        return chunks[:8]

    def summarize(
        self,
        book_index: BookIndex,
        bm25_index: VietnameseBM25Index,
        *,
        custom_aspects: list[str] | None = None,
        target_words: int | None = None,
        index_cache_hit: bool = False,
    ) -> ModeResult:
        t0 = time.perf_counter()
        call_logs: list[dict[str, Any]] = []
        meta = book_index.metadata
        body_chapters = book_index.body_chapters or book_index.chapters
        if not body_chapters:
            return ModeResult(
                mode="aspect_custom" if custom_aspects else "aspect_auto",
                summary="",
                status_code="EMPTY_BOOK",
                book_id=meta.book_id,
                book_sha256=meta.content_sha256,
                genre=meta.genre,
                route="empty",
                index_cache_hit=index_cache_hit,
                latency_s=round(time.perf_counter() - t0, 3),
            )

        mode_label = "aspect_custom" if custom_aspects else "aspect_auto"
        model_key = f"{self.config.think_model}|m2|{self.config.cache_version}"
        l1_cache = self.store.load_l1_cache(meta.content_sha256, model_key) if self.store else {}

        aspects = list(dict.fromkeys(a.strip() for a in (custom_aspects or []) if a.strip()))[:10]
        if not aspects:
            aspects = self._extract_auto_themes(book_index, l1_cache, call_logs)

        total_target = target_words or max(600, min(1400, len(aspects) * 200))
        per_aspect_words = max(120, min(800, int(total_target / max(1, len(aspects)))))
        include_pages = not meta.estimated_page
        retriever = HybridRetriever(
            bm25_index,
            book_index.chunks,
            dense_scorer=self.dense_scorer,
            dense_mode=self.config.dense_mode,
            dense_max_pool=self.config.dense_max_pool,
        )
        is_flat_book = meta.structure_type == "flat"
        valid_toc_nums: set[int] = set()
        if book_index.toc_headings and not is_flat_book:
            for h in book_index.toc_headings:
                m_h = _CHAP_CITE_RE.search(h.get("title", ""))
                if m_h:
                    parsed = _parse_chap_num(m_h.group(2))
                    if parsed is not None:
                        valid_toc_nums.add(parsed)
                elif isinstance(h.get("index"), int):
                    valid_toc_nums.add(h["index"])
        elif is_flat_book and book_index.toc_headings:
            # Regression fix (`quy-trong-thanh-xuan`): on flat books without real numbered chapters,
            # only allow explicitly numbered headings found in the book itself — never synthetic 1..9!
            for h in book_index.toc_headings:
                title_h = str(h.get("title", ""))
                if re.match(r"^Phần\s+\d+$", title_h.strip()):
                    continue
                m_h = _CHAP_CITE_RE.search(title_h)
                if m_h:
                    parsed = _parse_chap_num(m_h.group(2))
                    if parsed is not None:
                        valid_toc_nums.add(parsed)
        total_chapters_n = max(1, len(body_chapters))
        use_honest_flat_labels = is_flat_book and len(valid_toc_nums) < 2

        def synthesize_aspect(pair: tuple[int, str]) -> dict[str, Any]:
            idx, asp = pair
            ev_chunks = self._gather_evidence(asp, retriever, book_index)
            if not ev_chunks:
                return {
                    "aspect": asp,
                    "body": "Không tìm thấy bằng chứng rõ ràng cho khía cạnh này trong sách.",
                    "evidence_chapters": [],
                    "cited_chapters": [],
                    "positions": [],
                    "evidence_chunk_ids": [],
                    "evidence_text": "",
                    "removed": 0,
                }

            if use_honest_flat_labels:
                chunk_cnums = [None for _ in ev_chunks]
                allowed_chaps: set[int] = set()
                ev_text = "\n\n".join(
                    _format_chunk_for_aspect(c, include_pages=include_pages, chap_num=None, is_flat=True, total_chapters=total_chapters_n)
                    for c in ev_chunks
                )
                req = (
                    f"Tổng hợp chuyên sâu khía cạnh '{asp}' bằng cách kết nối luận điểm từ các đoạn đầu, giữa và cuối sách "
                    f"(viết mạch lạc, đi thẳng vào ý chính trước khi nêu vị trí). "
                    f"Sách này KHÔNG chia chương đánh số: TUYỆT ĐỐI KHÔNG bịa `[Chương X]`, hãy ghi rõ vị trí như "
                    f"`[Đầu sách]`, `[Giữa sách]`, `[Cuối sách]`, khoảng {per_aspect_words} từ."
                )
            else:
                chunk_cnums = [_resolve_chunk_chap_num(c, valid_toc_nums) for c in ev_chunks]
                allowed_chaps = set(chunk_cnums)
                ev_text = "\n\n".join(
                    _format_chunk_for_aspect(c, include_pages=include_pages, chap_num=cnum)
                    for c, cnum in zip(ev_chunks, chunk_cnums)
                )
                req = (
                    f"Tổng hợp chuyên sâu khía cạnh '{asp}' bằng cách đối chiếu, tổng hợp luận điểm từ ÍT NHẤT 2 chương khác nhau "
                    f"trong các trích đoạn trên (viết mạch lạc, đi thẳng vào ý chính; không kể lại câu chuyện từ đầu đến cuối). "
                    f"BẮT BUỘC trích dẫn nguồn dạng [Chương X] sau mỗi ý chính theo đúng số chương được cung cấp, khoảng {per_aspect_words} từ."
                )
            def _run_gen(active_ev_text: str, stage_suffix: str) -> dict[str, Any]:
                out_r, _ = call_with_retry(
                    lambda temp, mtoks: self.client.summarize_think(
                        [active_ev_text],
                        request=req,
                        style="sach",
                        length_text=f"khoảng {per_aspect_words} từ",
                        temperature=temp,
                        max_tokens=mtoks,
                        stage=f"mode3_aspect_{idx + 1}{stage_suffix}",
                        call_logs=call_logs,
                    ),
                    lambda r: verify_summary(
                        r.get("summary", ""),
                        active_ev_text,
                        mode=mode_label,
                        artifacts=r.get("artifacts"),
                        truncated=bool(r.get("truncated")),
                        max_unsupported=12,
                    ),
                    base_temperature=self.config.temperature,
                    base_max_tokens=min(self.config.max_output_tokens, 1536),
                    max_tokens_cap=min(self.config.max_output_tokens, 2304),
                    max_attempts=2,
                )
                return out_r

            try:
                out = _run_gen(ev_text, "")
            except ContextLengthError:
                trimmed = "\n\n".join(
                    _format_chunk_for_aspect(
                        c,
                        include_pages=include_pages,
                        chap_num=cnum,
                        is_flat=use_honest_flat_labels,
                        total_chapters=total_chapters_n,
                    )
                    for c, cnum in zip(ev_chunks[:4], chunk_cnums[:4])
                )
                allowed_chaps = set() if use_honest_flat_labels else set(chunk_cnums[:4])
                out = _run_gen(trimmed, "_trim")

            raw_body = trim_to_complete_sentence((out.get("summary") or "").strip())
            # Drop redundant leading aspect title if the model repeated it
            lines = raw_body.splitlines()
            if lines and lines[0].lstrip("#* ").lower().startswith(asp.lower()[:15]):
                raw_body = "\n".join(lines[1:]).strip() or raw_body
            grounded_body, removed_cnt, cited_chaps = _ground_section_citations(
                raw_body,
                allowed_chaps,
                valid_toc_nums,
                allow_chapter_fallback=(not use_honest_flat_labels),
            )
            ev_positions = list(dict.fromkeys(_chunk_position_label(c, total_chapters_n) for c in ev_chunks))
            cited_positions: list[str] = []
            if use_honest_flat_labels:
                for lbl in ("Đầu sách", "Giữa sách", "Cuối sách"):
                    if re.search(rf"\[{re.escape(lbl)}\]", grounded_body, re.I):
                        cited_positions.append(lbl)
                if not cited_positions:
                    pos_tags = [f"[{p}]" for p in ev_positions[:3]]
                    grounded_body = f"{grounded_body}\n\n*Nguồn đối chiếu: {', '.join(pos_tags)}*".strip()
                    cited_positions = list(ev_positions[:3])
            return {
                "aspect": asp,
                "body": grounded_body,
                "evidence_chapters": sorted(allowed_chaps),
                "cited_chapters": sorted(cited_chaps),
                "positions": cited_positions if use_honest_flat_labels else [],
                "evidence_chunk_ids": [c.chunk_id for c in ev_chunks],
                "evidence_text": ev_text,
                "removed": removed_cnt,
            }

        sections_out = self.client.map_parallel(synthesize_aspect, list(enumerate(aspects)))
        final_blocks = [f"## {sec['aspect']}\n{sec['body']}" for sec in sections_out]
        final_summary = "\n\n".join(final_blocks).strip()

        phantom_removed = sum(sec["removed"] for sec in sections_out)
        if use_honest_flat_labels:
            cross_chap_sections = sum(1 for sec in sections_out if len(sec.get("positions") or []) >= 2)
        else:
            cross_chap_sections = sum(1 for sec in sections_out if len(sec["cited_chapters"]) >= 2)
        citations = [
            {
                "aspect": sec["aspect"],
                "chapters": sec["cited_chapters"],
                "positions": sec.get("positions") or [],
                "evidence_chapters": sec["evidence_chapters"],
                "evidence_chunk_ids": sec.get("evidence_chunk_ids") or [],
            }
            for sec in sections_out
        ]

        full_ev_text = "\n\n".join(sec.get("evidence_text") or "" for sec in sections_out) or "\n\n".join(
            book_index.chapter_text(ch.chapter_id) for ch in body_chapters[:6]
        )
        ver = verify_summary(
            final_summary,
            full_ev_text,
            mode=mode_label,
            toc_headings=book_index.toc_headings,
            length_spec=parse_length_request(f"khoảng {total_target} từ"),
            max_unsupported=12,
        )
        return ModeResult(
            mode=mode_label,
            summary=final_summary,
            status_code="OK" if final_summary else "EMPTY_SUMMARY",
            book_id=meta.book_id,
            book_sha256=meta.content_sha256,
            genre=meta.genre,
            route=f"aspect_parallel_{len(aspects)}",
            index_cache_hit=index_cache_hit,
            l1_cache_hit=bool(l1_cache),
            target_words=total_target,
            citations=citations,
            verification={"passed": ver.passed, "failed_checks": ver.failed_checks, "details": ver.details},
            call_logs=call_logs,
            latency_s=round(time.perf_counter() - t0, 3),
            metadata={
                "aspects": aspects,
                "flat_position_mode": use_honest_flat_labels,
                "cross_chapter_sections": cross_chap_sections,
                "cross_chapter_rate": round(cross_chap_sections / max(1, len(sections_out)), 4),
                "phantom_citations_removed": phantom_removed,
                "n_llm_calls": len(call_logs),
            },
        )
