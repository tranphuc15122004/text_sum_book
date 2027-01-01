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
from src.core.decider import BookSumDecider
from src.core.think_protocol import parse_length_request
from src.core.verifier import (
    call_with_retry,
    deduplicate_sentences,
    render_slot_citations,
    strip_leaked_cjk,
    trim_to_complete_sentence,
    verify_and_reanchor_citations,
    verify_summary,
)
from src.core.vllm_adapter import ContextLengthError, DualProtocolVLLMClient
from src.indexing.bm25 import HybridRetriever, VietnameseBM25Index
from src.indexing.models import BookIndex, IndexedChunk, is_intro_or_outro_title
from src.indexing.store import BookIndexStore
from src.indexing.vietnamese import tokenize_vi_search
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
_CHAP_CITE_RE = re.compile(r"(\[?\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+|[ivxlcdm]+)\b[^\]]*\]?)", re.I)
_EXPLICIT_ONLY_CHAP_RE = re.compile(r"\b(?:chương|hồi|quyển|tập|chapter)\s+(\d+|[ivxlcdm]+)\b", re.I)
_PART_HEADING_PREFIX_RE = re.compile(r"^(?:phần|part)\s+(\d+|[ivxlcdm]+)\b", re.I)
_CHAP_OR_PART_PREFIX_STRIP_RE = re.compile(
    r"^(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(?:\d+|[ivxlcdm]+)(?:\s*[:.\-–—]\s*|\s+)(.+)$",
    re.I,
)
_LEADING_NUM_TITLE_RE = re.compile(r"^\s*(\d{1,2})\s*[.)]\s+\S")
_PROMPT_LEAK_RE = re.compile(
    r"(nguyên\s+tắc\s+khách\s+quan|<source_doc|</source_doc|văn\s+bản\s+phân\s+tích|"
    r"thể\s+loại\s+sách|tư\s+duy\s+cốt\s+lõi\s+và\s+hệ\s+thống|</?think>|"
    r"đây\s+là\s+văn\s+bản|tường\s+thuật\s+trung\s+lập|không\s+phán\s+xét)",
    re.I,
)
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


def _chunk_position_label(ch: IndexedChunk, book_index: BookIndex | None = None, total_chunks: int = 1) -> str:
    """Honest relative position label using whole-book page/ordinal position (fixes v3.7 `[Cuối sách]` bug)."""
    if book_index is not None:
        return book_index.chunk_position_label(ch)
    total = max(1, total_chunks)
    if ch.chunk_index_in_chapter <= 0 and ch.chapter_id <= max(1, total // 3):
        return "Đầu sách"
    ratio = ch.chapter_id / total
    if ratio <= 0.34:
        return "Đầu sách"
    if ratio <= 0.67:
        return "Giữa sách"
    return "Cuối sách"


def _select_aspect_window(aspect: str, text: str, max_words: int = 360) -> str:
    """Extract a focused aspect-centered window weighted by rare terms, bigrams, and numbers."""
    words = (text or "").split()
    if len(words) <= max_words:
        return (text or "").strip()
    sents = re.split(r"(?<=[.!?…])\s+", (text or "").strip())
    if len(sents) < 4:
        return " ".join(words[:max_words])
    import math
    from collections import Counter

    q_toks = tokenize_vi_search(aspect)
    q_uni = {t for t in q_toks if not t.startswith("ascii:") and "_" not in t}
    q_bi = {t for t in q_toks if "_" in t}
    q_nums = set(re.findall(r"\b\d{2,4}\b", aspect or ""))
    # Local inverse document frequency across sentences in this chunk
    df = Counter()
    sent_feats: list[tuple[set[str], set[str], set[str]]] = []
    for s in sents:
        st = tokenize_vi_search(s)
        su = {t for t in st if not t.startswith("ascii:") and "_" not in t}
        sb = {t for t in st if "_" in t}
        sn = set(re.findall(r"\b\d{2,4}\b", s))
        sent_feats.append((su, sb, sn))
        for t in (su & q_uni):
            df[t] += 1
    n_s = max(1, len(sents))
    scored = []
    for i, (su, sb, sn) in enumerate(sent_feats):
        sc = sum(math.log(1.0 + n_s / (1.0 + df[t])) for t in (su & q_uni))
        sc += 3.0 * len(sb & q_bi)
        sc += 4.0 * len(sn & q_nums)
        scored.append((sc, i))
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen: set[int] = set()
    for sc, i in scored[:6]:
        if sc <= 0.0:
            break
        chosen.update(j for j in (i - 1, i, i + 1) if 0 <= j < len(sents))
    if not chosen:
        chosen = {0, min(1, len(sents) - 1)}
    out: list[str] = []
    used_w = 0
    for i in sorted(chosen):
        sw = len(sents[i].split())
        if out and used_w + sw > max_words:
            break
        out.append(sents[i])
        used_w += sw
    return " ".join(out) if out else " ".join(words[:max_words])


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


def _resolve_chunk_chap_num(
    ch: IndexedChunk,
    valid_toc_nums: set[int],
    body_ordinal_map: dict[int, int] | None = None,
) -> int:
    m = _EXPLICIT_ONLY_CHAP_RE.search(ch.chapter_title or "")
    if m:
        parsed = _parse_chap_num(m.group(1))
        if parsed is not None and (not valid_toc_nums or parsed in valid_toc_nums):
            return parsed
    m_lead = _LEADING_NUM_TITLE_RE.match(ch.chapter_title or "")
    if m_lead:
        parsed_l = int(m_lead.group(1))
        if not valid_toc_nums or parsed_l in valid_toc_nums:
            return parsed_l
    if body_ordinal_map and ch.chapter_id in body_ordinal_map:
        ord_n = body_ordinal_map[ch.chapter_id]
        if not valid_toc_nums or ord_n in valid_toc_nums:
            return ord_n
    if not valid_toc_nums or ch.chapter_id in valid_toc_nums:
        return ch.chapter_id
    return min(valid_toc_nums, key=lambda n: abs(n - ch.chapter_id))


def _resolve_chunk_tag_and_chap(
    ch: IndexedChunk,
    valid_toc_nums: set[int],
    body_ordinal_map: dict[int, int] | None = None,
    *,
    is_flat: bool = False,
    book_index: BookIndex | None = None,
    total_chapters: int = 1,
) -> tuple[str, int | None]:
    """Return truthful `(tag_label, chapter_num_or_None)` preventing `Phần mở đầu`/`Phần I` -> `Chương 1` collision."""
    if is_flat:
        return _chunk_position_label(ch, book_index=book_index, total_chunks=total_chapters), None
    t_raw = (ch.chapter_title or "").strip()
    if is_intro_or_outro_title(t_raw):
        if book_index is not None:
            return book_index.canonical_chunk_tag(ch, is_flat=False), None
        return t_raw.split(":")[0].strip()[:36] or "Phần mở đầu", None
    if _PART_HEADING_PREFIX_RE.match(t_raw):
        if book_index is not None:
            return book_index.canonical_chunk_tag(ch, is_flat=False), None
        m_p = _PART_HEADING_PREFIX_RE.match(t_raw)
        return f"Phần {m_p.group(1).upper()}" if m_p else "Phần", None
    cnum = _resolve_chunk_chap_num(ch, valid_toc_nums, body_ordinal_map)
    return f"Chương {cnum}", cnum


def _format_chunk_for_aspect(
    ch: IndexedChunk,
    include_pages: bool,
    chap_num: int | None = None,
    *,
    tag_label: str | None = None,
    is_flat: bool = False,
    book_index: BookIndex | None = None,
    total_chapters: int = 1,
    aspect_query: str = "",
    max_words: int = 360,
) -> str:
    body = _select_aspect_window(aspect_query, ch.text, max_words=max_words) if aspect_query else ch.text
    if is_flat and chap_num is None:
        pos = tag_label or _chunk_position_label(ch, book_index=book_index, total_chunks=total_chapters)
        loc = f"{pos}, tr. {ch.page_start}" if include_pages else pos
        return f"=== NGUỒN: [{loc}] ===\n{body}"
    if tag_label and chap_num is None:
        loc = f"{tag_label}, tr. {ch.page_start}" if include_pages else tag_label
        return f"=== NGUỒN: [{loc}] — {ch.chapter_title} ===\n{body}"
    cid = chap_num if chap_num is not None else ch.chapter_id
    loc = f"Chương {cid}, tr. {ch.page_start}" if include_pages else f"Chương {cid}"
    return f"=== NGUỒN: [{loc}] — {ch.chapter_title} ===\n{body}"


def _ground_section_citations(
    text: str,
    allowed_chaps: set[int],
    valid_toc_nums: set[int],
    *,
    allow_chapter_fallback: bool = True,
    evidence_by_chap: dict[int, str] | None = None,
    allowed_tags: list[str] | set[str] | None = None,
) -> tuple[str, int, set[int]]:
    """Strip phantom citations and anchor multi-chapter evidence only when lexically supported."""
    removed = 0
    valid_pool = allowed_chaps & valid_toc_nums if valid_toc_nums else allowed_chaps
    kept_chaps: set[int] = set()
    allowed_tag_keys = {
        re.sub(r"\s+", " ", str(t).strip().lower()).split(",")[0].strip()
        for t in (allowed_tags or ())
        if str(t).strip()
    }

    def _repl(m: re.Match[str]) -> str:
        nonlocal removed
        full_tok, num_str = m.group(1), m.group(2)
        is_bracketed = full_tok.lstrip().startswith("[") and full_tok.rstrip().endswith("]")
        # Never strip bare prose words like "Phần 4" or "Chương 8" outside brackets
        if not is_bracketed:
            return full_tok
        inner_key = re.sub(r"\s+", " ", full_tok.strip("[]").strip().lower()).split(",")[0].strip()
        num = _parse_chap_num(num_str)
        if inner_key in allowed_tag_keys:
            if num is not None and not re.match(r"^(?:phần|part)\b", inner_key):
                kept_chaps.add(num)
            return full_tok
        if re.match(r"^(?:phần|part)\b", inner_key):
            if allowed_tag_keys:
                removed += 1
                return ""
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
        elif len(kept_chaps) < 2 and len(valid_pool) >= 2 and evidence_by_chap:
            # Ground honest cross-chapter references where the body shares >=3 substantive tokens with another chapter's evidence.
            body_toks = {
                t for t in re.findall(r"[0-9a-zA-ZÀ-ỹ]+", cleaned.lower(), re.UNICODE) if len(t) >= 3
            }
            extra_hits: list[tuple[int, int]] = []
            for cand_c in sorted(valid_pool - kept_chaps):
                ev_txt = evidence_by_chap.get(cand_c, "")
                if not ev_txt:
                    continue
                ev_toks = {
                    t for t in re.findall(r"[0-9a-zA-ZÀ-ỹ]+", ev_txt.lower(), re.UNICODE) if len(t) >= 3
                }
                ov = len(body_toks & ev_toks)
                if ov >= 3:
                    extra_hits.append((ov, cand_c))
            extra_hits.sort(key=lambda x: (-x[0], x[1]))
            added = [c for _, c in extra_hits[:2]]
            if added:
                refs = ", ".join(f"[Chương {c}]" for c in added)
                cleaned = f"{cleaned}\n\n*Đối chiếu thêm: {refs}*".strip()
                kept_chaps.update(added)

    return cleaned, removed, kept_chaps


class AspectSummarizer:
    """Mode 3 (`aspect_auto` & `aspect_custom`) cross-chapter synthesis engine."""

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

    def _dedup_themes_by_evidence(
        self,
        candidates: list[str],
        book_index: BookIndex,
        retriever: HybridRetriever | None = None,
        *,
        overlap_threshold: float = 0.40,
        cosine_threshold: float = 0.82,
        max_themes: int = 6,
    ) -> list[str]:
        """Filter overlapping auto-themes using evidence-chunk Jaccard + optional BGE-M3 MMR cosine."""
        if len(candidates) <= 1:
            return candidates
        emb_fn = getattr(self.dense_scorer, "embed", None)
        cand_embs: list[list[float]] = []
        if callable(emb_fn):
            try:
                cand_embs = emb_fn(candidates) or []
            except Exception:
                cand_embs = []

        def _cos(a: list[float], b: list[float]) -> float:
            if not a or not b or len(a) != len(b):
                return 0.0
            return sum(x * y for x, y in zip(a, b))

        ev_sets: list[set[str]] = []
        if retriever is not None:
            for c in candidates:
                hits = retriever.retrieve(c, top_k=4, chapter_cap=2, allowed_roles={"body"})
                ev_sets.append({ch.chunk_id for ch, _ in hits})
        else:
            ev_sets = [set() for _ in candidates]

        kept_idx: list[int] = []
        kept: list[str] = []
        for i, cand in enumerate(candidates):
            is_dup = False
            for j in kept_idx:
                if ev_sets[i] and ev_sets[j]:
                    inter = len(ev_sets[i] & ev_sets[j])
                    union = len(ev_sets[i] | ev_sets[j])
                    if union > 0 and (inter / union) > overlap_threshold:
                        is_dup = True
                        break
                if cand_embs and i < len(cand_embs) and j < len(cand_embs):
                    if _cos(cand_embs[i], cand_embs[j]) > cosine_threshold:
                        is_dup = True
                        break
            if not is_dup:
                kept_idx.append(i)
                kept.append(cand)
            if len(kept) >= max_themes:
                break
        return kept

    def _extract_auto_themes(
        self,
        book_index: BookIndex,
        l1_cache: dict[str, str],
        call_logs: list[dict[str, Any]],
        retriever: HybridRetriever | None = None,
    ) -> list[str]:
        body_chapters = book_index.body_chapters or book_index.chapters
        genre = book_index.metadata.genre
        # Sample evenly across ALL body chapters (up to 24), using balanced opening+middle ~180w snippets (or L1 notes)
        if len(body_chapters) > 24:
            step = len(body_chapters) / 24
            sampled = [body_chapters[min(len(body_chapters) - 1, int(i * step))] for i in range(24)]
        else:
            sampled = list(body_chapters)
        overview_parts: list[str] = []
        for ch in sampled:
            cached = (l1_cache.get(f"ch_{ch.chapter_id}") or "").strip()
            if cached:
                snippet = " ".join(cached.split()[:140])
            else:
                words = book_index.chapter_text(ch.chapter_id).split()
                if len(words) <= 180:
                    snippet = " ".join(words)
                else:
                    head_p = " ".join(words[:90])
                    mid = max(90, (len(words) // 2) - 45)
                    mid_p = " ".join(words[mid : mid + 90])
                    snippet = f"{head_p} ... {mid_p}"
            overview_parts.append(f"- {ch.title}: {snippet}")
        genre_rule = (
            " Với tiểu thuyết/truyện, TUYỆT ĐỐI KHÔNG dùng tên riêng nhân vật đơn lẻ làm tên trụ cột "
            "(phải đặt theo chủ đề, xung đột, tâm lý hoặc giá trị tư tưởng trừu tượng)."
            if genre == "fiction"
            else ""
        )
        sys_p = (
            "Bạn là chuyên gia phân tích cấu trúc sách. Hãy rút trích ĐÚNG 4 đến 6 trụ cột kiến thức/chủ đề "
            "(có thể đề xuất tối đa 8 ứng viên để lọc trùng trực giao), "
            "THỰC SỰ TRỰC GIAO (KHÔNG chồng lấn phạm vi, mỗi trụ cột đại diện cho một mảng nội dung khác nhau), "
            "bao phủ đều đầu–giữa–cuối sách (phá vỡ ranh giới chương). "
            "TUYỆT ĐỐI KHÔNG bắt đầu tên trụ cột bằng 'Chương N', 'Phần N', 'Hồi N' và KHÔNG chép nguyên văn tiêu đề mục lục. "
            f"Mỗi dòng viết đúng 1 tên trụ cột ngắn gọn (4–10 từ), đánh số 1., 2., 3., ...{genre_rule}"
        )
        user_p = f"Thể loại: {genre}\n[Tổng quan các phần]\n" + "\n".join(overview_parts)
        out = self.client.generate_structured(
            sys_p,
            user_p,
            max_tokens=720,
            temperature=0.0,
            neutral_framing=False,
            stage="mode3_auto_themes",
            call_logs=call_logs,
        )
        toc_prefixes = {
            re.sub(r"^\s*(?:chương|phần|hồi|quyển|tập|chapter|part)\s*(?:\d+|[ivxlcdm]+)\s*[:.\-–—]?\s*", "", c.title.strip().lower())[:20]
            for c in body_chapters
            if c.title.strip()
        }
        toc_prefixes.discard("")
        raw_themes: list[str] = []
        deferred_toc_themes: list[str] = []
        for raw_ln in out["text"].splitlines():
            clean = _LINE_PREFIX_RE.sub("", raw_ln).strip(" *:-")
            if not clean or len(clean.split()) < 2 or len(clean.split()) > 14:
                continue
            if _PROMPT_LEAK_RE.search(clean) or "<" in clean or ">" in clean:
                continue
            if clean.endswith((".", "!", "?")) and len(clean.split()) >= 10:
                continue
            if re.match(r"^(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(?:\d+|[ivxlcdm]+)\s*$", clean, re.I):
                continue
            m_strip = _CHAP_OR_PART_PREFIX_STRIP_RE.match(clean)
            had_chap_prefix = False
            if m_strip:
                had_chap_prefix = True
                stripped_t = m_strip.group(1).strip(" *:-.")
                if len(stripped_t.split()) < 3:
                    continue
                clean = stripped_t
            if genre == "fiction" and _looks_like_bare_character_name(clean):
                continue
            is_toc_echo = had_chap_prefix or (len(clean) >= 12 and clean.lower()[:20] in toc_prefixes)
            target_bucket = deferred_toc_themes if is_toc_echo else raw_themes
            if clean not in raw_themes and clean not in deferred_toc_themes:
                target_bucket.append(clean[:90])
            if len(raw_themes) == 8:
                break
        if len(raw_themes) < 4:
            for dt in deferred_toc_themes:
                if len(raw_themes) >= 8:
                    break
                if dt not in raw_themes:
                    raw_themes.append(dt)

        # Evidence-overlap / BGE-M3 MMR deduplication so adjacent pillars never summarize the same chapters
        themes = self._dedup_themes_by_evidence(raw_themes, book_index, retriever=retriever, max_themes=6)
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
        *,
        used_chunk_counts: dict[str, int] | None = None,
        is_flat: bool = False,
        target_k: int = 6,
    ) -> list[IndexedChunk]:
        raw_hits = retriever.retrieve(
            aspect,
            top_k=14,
            chapter_cap=3,
            allowed_roles={"body"},
        )
        # Stronger cross-aspect diversity penalty so adjacent aspects don't repeat identical examples!
        if used_chunk_counts:
            re_ranked = sorted(
                ((ch, sc * (0.45 ** used_chunk_counts.get(ch.chunk_id, 0))) for ch, sc in raw_hits),
                key=lambda x: -x[1],
            )
        else:
            re_ranked = list(raw_hits)

        chunks: list[IndexedChunk] = []
        seen_ids: set[str] = set()
        chap_counts: dict[int, int] = {}
        substantive_hits = [(ch, sc) for ch, sc in re_ranked if ch.word_count >= 40]
        hit_pool = substantive_hits if substantive_hits else re_ranked
        for ch, _ in hit_pool:
            if chap_counts.get(ch.chapter_id, 0) >= 2:
                continue
            chunks.append(ch)
            seen_ids.add(ch.chunk_id)
            chap_counts[ch.chapter_id] = chap_counts.get(ch.chapter_id, 0) + 1
            if len(chunks) >= target_k:
                break

        body_chapters = [c for c in (book_index.body_chapters or book_index.chapters) if c.word_count >= 40] or (book_index.body_chapters or book_index.chapters)
        body_chunks = [c for c in (book_index.body_chunks or book_index.chunks) if c.word_count >= 40] or (book_index.body_chunks or book_index.chunks)
        # Guarantee multi-chapter / multi-zone coverage (prefer >=3 distinct chapters when available)
        if is_flat and len(body_chunks) >= 2:
            distinct_zones = {book_index.chunk_position_label(c) for c in chunks}
            if len(distinct_zones) < 2:
                for cand in (body_chunks[0], body_chunks[len(body_chunks) // 2], body_chunks[-1]):
                    z = book_index.chunk_position_label(cand)
                    if cand.chunk_id not in seen_ids and z not in distinct_zones:
                        chunks.append(cand)
                        seen_ids.add(cand.chunk_id)
                        distinct_zones.add(z)
                        if len(chunks) >= target_k or len(distinct_zones) >= 2:
                            break
        elif body_chapters:
            min_distinct = 3 if len(body_chapters) >= 3 else min(2, len(body_chapters))
            distinct_chaps = {c.chapter_id for c in chunks}
            if not chunks or len(distinct_chaps) < min_distinct:
                step = max(1, len(body_chapters) // 4)
                for ch in body_chapters[::step]:
                    ch_chunks = [ck for ck in book_index.chunks_for_chapter(ch.chapter_id) if ck.word_count >= 40] or book_index.chunks_for_chapter(ch.chapter_id)
                    if not ch_chunks:
                        continue
                    cand = ch_chunks[0]
                    if cand.chunk_id not in seen_ids and cand.chapter_id not in distinct_chaps:
                        chunks.append(cand)
                        seen_ids.add(cand.chunk_id)
                        distinct_chaps.add(cand.chapter_id)
                    if len(chunks) >= target_k:
                        break

        final_chunks = chunks[:target_k]
        if used_chunk_counts is not None:
            for c in final_chunks:
                used_chunk_counts[c.chunk_id] = used_chunk_counts.get(c.chunk_id, 0) + 1
        return final_chunks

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
        retriever = HybridRetriever(
            bm25_index,
            book_index.chunks,
            dense_scorer=self.dense_scorer,
            dense_mode=self.config.dense_mode,
            dense_max_pool=self.config.dense_max_pool,
        )

        aspects = list(dict.fromkeys(a.strip() for a in (custom_aspects or []) if a.strip()))[:10]
        if not aspects:
            aspects = self._extract_auto_themes(book_index, l1_cache, call_logs, retriever=retriever)

        per_asp_cfg = int(getattr(self.config, "mode3_per_aspect_words", 160) or 160)
        total_target = target_words or max(520, min(1100, len(aspects) * per_asp_cfg))
        per_aspect_words = max(120, min(800, int(total_target / max(1, len(aspects)))))
        include_pages = not meta.estimated_page
        is_flat_book = meta.structure_type == "flat"
        body_ordinal_map: dict[int, int] = book_index.body_numbered_ordinal_map()
        valid_toc_nums: set[int] = set()
        has_explicit_chaps = any(
            bool(_EXPLICIT_ONLY_CHAP_RE.search(str(h.get("title", ""))))
            for h in (book_index.toc_headings or [])
            if not is_intro_or_outro_title(str(h.get("title", "")))
        )
        if book_index.toc_headings and not is_flat_book:
            for h in book_index.toc_headings:
                h_title = str(h.get("title", ""))
                if is_intro_or_outro_title(h_title):
                    continue
                if has_explicit_chaps and _PART_HEADING_PREFIX_RE.match(h_title.strip()):
                    continue
                m_h = _EXPLICIT_ONLY_CHAP_RE.search(h_title)
                if m_h:
                    parsed = _parse_chap_num(m_h.group(1))
                    if parsed is not None:
                        valid_toc_nums.add(parsed)
                elif (m_l := _LEADING_NUM_TITLE_RE.match(h_title)):
                    valid_toc_nums.add(int(m_l.group(1)))
                elif not has_explicit_chaps and isinstance(h.get("index"), int):
                    cid_h = int(h["index"])
                    if cid_h in body_ordinal_map:
                        valid_toc_nums.add(body_ordinal_map[cid_h])
        elif is_flat_book and book_index.toc_headings:
            # Regression fix (`quy-trong-thanh-xuan`): on flat books without real numbered chapters,
            # only allow explicitly numbered headings found in the book itself — never synthetic 1..9!
            for h in book_index.toc_headings:
                title_h = str(h.get("title", ""))
                if re.match(r"^Phần\s+\d+$", title_h.strip()):
                    continue
                m_h = _EXPLICIT_ONLY_CHAP_RE.search(title_h)
                if m_h:
                    parsed = _parse_chap_num(m_h.group(1))
                    if parsed is not None:
                        valid_toc_nums.add(parsed)
        total_chapters_n = max(1, len(body_chapters))
        use_honest_flat_labels = is_flat_book and len(valid_toc_nums) < 2

        # Pre-select diverse evidence chunks sequentially (pure local retrieval, <2ms) so aspects stay distinct
        aspect_target_k = 6 if int(self.config.max_model_len) >= 16_000 else 4
        used_chunk_counts: dict[str, int] = {}
        evidence_plan: list[tuple[int, str, list[IndexedChunk]]] = [
            (
                idx,
                asp,
                self._gather_evidence(
                    asp,
                    retriever,
                    book_index,
                    used_chunk_counts=used_chunk_counts,
                    is_flat=use_honest_flat_labels,
                    target_k=aspect_target_k,
                ),
            )
            for idx, asp in enumerate(aspects)
        ]

        def synthesize_aspect(plan_item: tuple[int, str, list[IndexedChunk]]) -> dict[str, Any]:
            idx, asp, ev_chunks = plan_item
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

            win_budget_total = 2600 if int(self.config.max_model_len) >= 16_000 else 1520
            win_words = max(280, min(460, int(win_budget_total / max(1, len(ev_chunks)))))
            siblings = [a for i_a, a in enumerate(aspects) if i_a != idx][:6]
            sibling_note = (
                f" Các khía cạnh khác trong bài ({'; '.join(siblings)}) sẽ được trình bày riêng — KHÔNG lặp lại nội dung hoặc ví dụ trọng tâm của các mục đó."
                if siblings
                else ""
            )
            slot_ids = [f"S{i_s}" for i_s in range(1, len(ev_chunks) + 1)]
            genre_label_note = (
                " Nếu nguồn là tập tản văn/bài viết rời rạc (không có cốt truyện liền mạch), hãy nêu rõ điều đó thay vì gán mạch truyện liên tục."
                " Với nhận định chủ quan hoặc khẳng định khái quát của tác giả, luôn rào đón khách quan ('Theo tác giả...', 'Sách lập luận rằng...')."
            )
            if use_honest_flat_labels:
                chunk_cnums = [None for _ in ev_chunks]
                allowed_chaps: set[int] = set()
                chunk_tags = [_chunk_position_label(c, book_index=book_index, total_chunks=total_chapters_n) for c in ev_chunks]
                uniq_tags = list(dict.fromkeys(chunk_tags))
                slot_to_label = dict(zip(slot_ids, chunk_tags))
                slot_list_str = ", ".join(f"[{sid}]" for sid in slot_ids)
                ev_text = "\n\n".join(
                    f"=== NGUỒN [{sid}] ===\n{_select_aspect_window(asp, c.text, max_words=win_words)}"
                    for sid, c in zip(slot_ids, ev_chunks)
                )
                req = (
                    f"Tổng hợp chuyên sâu khía cạnh '{asp}' bằng cách đối chiếu ÍT NHẤT 2 khối nguồn ({slot_list_str}). "
                    f"CHỈ dùng thông tin viết RÕ RÀNG trong các khối nguồn dưới đây; TUYỆT ĐỐI KHÔNG đưa kiến thức bên ngoài vào, "
                    f"KHÔNG đảo ngược vai trò nhân vật hay nhầm lẫn hai đối tượng đối chiếu (ví dụ Đông y vs Tây y, lịch Julius vs Gregory). "
                    f"BẮT BUỘC chép NGUYÊN VĂN tên nhân vật/tác giả, mốc năm, con số và quy trình/số bước (ví dụ: 3 bước, 5 nguyên tắc) từ [NGUỒN] — KHÔNG tự đổi tên, làm tròn hoặc bịa số bước. "
                    f"Cuối MỖI câu dữ kiện, BẮT BUỘC gắn đúng mã nguồn CHỈ từ danh sách ({slot_list_str}) lấy từ CHÍNH khối `=== NGUỒN [Sk] ===` chứa câu đó (KHÔNG tự viết `[Chương X]`)."
                    f"{genre_label_note}{sibling_note} Độ dài súc tích khoảng {per_aspect_words} từ."
                )
            else:
                tag_pairs = [
                    _resolve_chunk_tag_and_chap(
                        c,
                        valid_toc_nums,
                        body_ordinal_map,
                        is_flat=False,
                        book_index=book_index,
                        total_chapters=total_chapters_n,
                    )
                    for c in ev_chunks
                ]
                chunk_tags = [tg for tg, _ in tag_pairs]
                chunk_cnums = [cn for _, cn in tag_pairs]
                allowed_chaps = {cn for cn in chunk_cnums if cn is not None}
                uniq_tags = list(dict.fromkeys(chunk_tags))
                slot_to_label = dict(zip(slot_ids, chunk_tags))
                slot_list_str = ", ".join(f"[{sid}]" for sid in slot_ids)
                # Opaque slot IDs prevent 8B chapter-number swapping; Python maps `[Sk]` -> canonical `[Chương X]`!
                ev_text = "\n\n".join(
                    f"=== NGUỒN [{sid}] ===\n{_select_aspect_window(asp, c.text, max_words=win_words)}"
                    for sid, c in zip(slot_ids, ev_chunks)
                )
                req = (
                    f"Tổng hợp chuyên sâu khía cạnh '{asp}' từ ÍT NHẤT 2 khối nguồn khác nhau ({slot_list_str}). "
                    f"CHỈ dùng thông tin viết RÕ RÀNG trong các khối nguồn dưới đây; TUYỆT ĐỐI KHÔNG đưa kiến thức bên ngoài vào, "
                    f"KHÔNG đảo ngược vai trò nhân vật hay nhầm lẫn hai đối tượng đối chiếu. "
                    f"BẮT BUỘC chép NGUYÊN VĂN tên nhân vật/tác giả, mốc năm, con số và quy trình/số bước (ví dụ: 3 bước, 5 nguyên tắc) từ [NGUỒN] — KHÔNG tự đổi tên, làm tròn hoặc bịa số bước. "
                    f"Cuối MỖI câu dữ kiện, BẮT BUỘC gắn đúng mã nguồn CHỈ từ danh sách ({slot_list_str}) lấy từ CHÍNH khối `=== NGUỒN [Sk] ===` chứa câu đó (KHÔNG tự viết `[Chương X]`)."
                    f"{genre_label_note}{sibling_note} Độ dài súc tích khoảng {per_aspect_words} từ."
                )
            # Context-safe clamp on Vietnamese dense chunks (prevents ContextLengthError on 8K T4 & huge 32K books)
            max_asp_words = max(800, int((int(self.config.max_model_len) - 2000) * 0.45))
            if len(ev_text.split()) > max_asp_words:
                ev_text = " ".join(ev_text.split()[:max_asp_words])
            def _run_gen(active_ev_text: str, stage_suffix: str, *, force_synth: bool = False) -> dict[str, Any]:
                out_r, _ = call_with_retry(
                    lambda temp, mtoks: self.client.summarize_think(
                        [active_ev_text],
                        request=req,
                        style="sach",
                        length_text=f"khoảng {per_aspect_words} từ",
                        temperature=temp,
                        max_tokens=mtoks,
                        force_synth=force_synth,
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

            direct_mode3 = bool(
                self.config.synth_server
                and getattr(self.config, "decider_cascade_enabled", False)
                and getattr(self.config, "decider_cascade_direct_mode3", False)
            )
            try:
                active_ev_for_cascade = ev_text
                out = _run_gen(ev_text, "_direct14b" if direct_mode3 else "", force_synth=direct_mode3)
            except ContextLengthError:
                trimmed = "\n\n".join(
                    f"=== NGUỒN [{sid}] ===\n{_select_aspect_window(asp, c.text, max_words=280)}"
                    for sid, c in zip(slot_ids[:4], ev_chunks[:4])
                )
                allowed_chaps = set() if use_honest_flat_labels else {cn for cn in chunk_cnums[:4] if cn is not None}
                slot_ids = slot_ids[:4]
                chunk_tags = chunk_tags[:4]
                slot_to_label = dict(zip(slot_ids, chunk_tags))
                uniq_tags = list(dict.fromkeys(chunk_tags))
                active_ev_for_cascade = trimmed
                out = _run_gen(trimmed, "_trim", force_synth=direct_mode3)

            raw_body = trim_to_complete_sentence(
                deduplicate_sentences(strip_leaked_cjk((out.get("summary") or "").strip(), ev_text))
            )
            # Drop redundant leading aspect title if the model repeated it
            lines = raw_body.splitlines()
            if lines and lines[0].lstrip("#* ").lower().startswith(asp.lower()[:15]):
                raw_body = "\n".join(lines[1:]).strip() or raw_body

            # Build BOTH per-slot isolated evidence map (`S1..Sk`, 1-to-1 per chunk!) and merged per-tag map
            slot_ev_map: dict[str, str] = {}
            evidence_map: dict[str, str] = {}
            for sid, c_obj, tag_name in zip(slot_ids, ev_chunks[: len(slot_ids)], chunk_tags):
                snippet_txt = _select_aspect_window(asp, c_obj.text, max_words=win_words)
                slot_ev_map[sid] = snippet_txt
                evidence_map[tag_name] = (evidence_map.get(tag_name, "") + " " + snippet_txt).strip()

            used_slot_syntax = bool(re.search(r"\[\s*S\d+\b", raw_body, re.I))
            active_nli_map = slot_ev_map if used_slot_syntax else evidence_map
            nli_verified = False
            nli_threshold = max(0.45, float(self.config.decider_faithful_threshold))
            support_k = int(getattr(self.config, "decider_support_k", 5) or 5)
            cascaded = direct_mode3

            use_nli_reanchor = bool(
                self.decider is not None
                and self.decider.enabled
                and self.config.decider_mode != "off"
                and raw_body
                and active_nli_map
            )
            if use_nli_reanchor:
                # Asymmetric NLI Verification (`jev-8b-r2`) over ALL isolated slot chunks with k=5 & multi-tag preservation
                nli_body, nli_stats = self.decider.reanchor_citations_nli(
                    raw_body,
                    active_nli_map,
                    threshold=nli_threshold,
                    top_tags_per_sent=max(6, len(active_nli_map)),
                    k=support_k,
                    preserve_multi_tags=True,
                )
                nli_verified = bool(nli_stats.get("verified_by_nli"))
                low_sup = nli_stats.get("low_support") or []

                # Optional Decider-Gated Cascade (`summ-8b` + `jev-8b-r2` -> `summ-14b`) when not already direct 14B
                if (not direct_mode3) and self.config.synth_server and getattr(self.config, "decider_cascade_enabled", False):
                    j_8b = self.decider.judge_summary(active_ev_for_cascade, nli_body)
                    accept_thr = float(getattr(self.config, "decider_cascade_accept", 3.8) or 3.8)
                    need_cascade = (
                        (j_8b is not None and j_8b["core_mean"] < accept_thr)
                        or len(low_sup) >= 2
                    )
                    if need_cascade:
                        try:
                            out_14b = _run_gen(active_ev_for_cascade, "_cascade14b", force_synth=True)
                            cand_14b = trim_to_complete_sentence(
                                deduplicate_sentences(strip_leaked_cjk((out_14b.get("summary") or "").strip(), active_ev_for_cascade))
                            )
                            c_lines = cand_14b.splitlines()
                            if c_lines and c_lines[0].lstrip("#* ").lower().startswith(asp.lower()[:15]):
                                cand_14b = "\n".join(c_lines[1:]).strip() or cand_14b
                            if cand_14b:
                                used_s14 = bool(re.search(r"\[\s*S\d+\b", cand_14b, re.I))
                                map_14 = slot_ev_map if used_s14 else evidence_map
                                nli_14, stats_14 = self.decider.reanchor_citations_nli(
                                    cand_14b,
                                    map_14,
                                    threshold=nli_threshold,
                                    top_tags_per_sent=max(6, len(map_14)),
                                    k=support_k,
                                    preserve_multi_tags=True,
                                )
                                j_14b = self.decider.judge_summary(active_ev_for_cascade, nli_14)
                                low_14 = stats_14.get("low_support") or []
                                pick_14 = False
                                if j_8b is not None and j_14b is not None:
                                    pick_14 = (j_14b["core_mean"] > j_8b["core_mean"]) or (
                                        j_14b["core_mean"] == j_8b["core_mean"] and len(low_14) < len(low_sup)
                                    )
                                elif len(low_14) < len(low_sup):
                                    pick_14 = True
                                if pick_14:
                                    nli_body, nli_stats, low_sup = nli_14, stats_14, low_14
                                    used_slot_syntax = used_s14
                                    active_nli_map = map_14
                                    nli_verified = bool(stats_14.get("verified_by_nli")) or nli_verified
                                    cascaded = True
                        except Exception:
                            pass

                if low_sup:
                    flagged_txt = "\n".join(
                        f"- CÂU: {x['sentence']} (p={x['p_true']})\n  NGUỒN [{x['best_tag']}]: {' | '.join(x.get('support') or [])[:900]}"
                        for x in low_sup[:5]
                    )
                    tag_hint_rep = f"mã nguồn ({', '.join(f'[{s}]' for s in slot_ids)})" if used_slot_syntax else "nhãn `[Nhãn nguồn]`"
                    rep_sys = (
                        "Bạn là biên tập viên kiểm chứng sự thật. Sửa lại hoặc loại bỏ CHỈ các câu bị đánh dấu không được nguồn hỗ trợ, "
                        f"chép nguyên văn tên riêng, năm, con số từ [NGUỒN], giữ nguyên các câu còn lại và {tag_hint_rep}. "
                        "CHỈ trả về đoạn văn bản đã hiệu đính."
                    )
                    rep_usr = f"[BẢN TỔNG HỢP]\n{nli_body}\n\n[CÂU CẦN SỬA & NGUỒN]\n{flagged_txt}"
                    try:
                        rep_out = self.client.generate_structured(
                            rep_sys,
                            rep_usr,
                            max_tokens=1024,
                            temperature=0.0,
                            neutral_framing=False,
                            stage=f"mode3_nli_repair_{idx + 1}",
                            call_logs=call_logs,
                        )
                        repaired = trim_to_complete_sentence(strip_leaked_cjk((rep_out.get("text") or "").strip(), ev_text))
                        if repaired and len(repaired.split()) >= min(18, max(12, int(0.45 * max(1, len(raw_body.split()))))):
                            # Verify-Before-Accept: only keep repair if `low_support` strictly decreases
                            rep_checked, rep_stats = self.decider.reanchor_citations_nli(
                                repaired,
                                active_nli_map,
                                threshold=nli_threshold,
                                top_tags_per_sent=max(6, len(active_nli_map)),
                                k=support_k,
                                preserve_multi_tags=True,
                            )
                            if len(rep_stats.get("low_support") or []) < len(low_sup):
                                nli_body = rep_checked
                                nli_verified = bool(rep_stats.get("verified_by_nli")) or nli_verified
                    except Exception:
                        pass
                raw_body = nli_body
            elif raw_body and ev_text:
                # Offline/T4 fallback (no Decider): 1-pass entity-to-source alignment self-audit
                hdr_fmt = "`=== NGUỒN [Sk] ===`" if used_slot_syntax else "`=== NGUỒN: [...] ===`"
                tag_fmt = f"CHỈ từ ({', '.join(f'[{s}]' for s in slot_ids)})" if used_slot_syntax else "`[Nhãn nguồn]`"
                verify_sys = (
                    "Bạn là biên tập viên kiểm chứng sự thật. Đối chiếu [BẢN TỔNG HỢP] với [NGUỒN GỐC] "
                    f"(mỗi khối bắt đầu bằng {hdr_fmt}). Sửa NGAY hoặc xóa mọi chi tiết:\n"
                    "1. Không có trong [NGUỒN GỐC] (kiến thức ngoài lề hoặc suy diễn).\n"
                    "2. Sai chủ thể/nhân vật/vai trò hoặc đảo ngược quan hệ.\n"
                    "3. Tên nhân vật/tác giả, mốc năm, số liệu hoặc số bước quy trình (ví dụ 3 bước/5 bước) không khớp NGUYÊN VĂN với [NGUỒN GỐC].\n"
                    f"4. Gắn sai mã/nhãn {tag_fmt} so với khối nguồn thực sự chứa chi tiết đó.\n"
                    f"Giữ lại toàn bộ ý đúng (chép nguyên văn tên riêng, năm, con số, quy trình từ [NGUỒN GỐC]), viết mạch lạc khoảng {per_aspect_words} từ, cuối mỗi câu dữ kiện giữ đúng {tag_fmt}. "
                    "CHỈ trả về văn bản đã hiệu đính, không thêm giải thích meta."
                )
                verify_usr = f"[NGUỒN GỐC]\n{ev_text}\n\n[BẢN TỔNG HỢP]\n{raw_body}"
                try:
                    v_out = self.client.generate_structured(
                        verify_sys,
                        verify_usr,
                        max_tokens=1024,
                        temperature=0.0,
                        neutral_framing=False,
                        stage=f"mode3_verify_{idx + 1}",
                        call_logs=call_logs,
                    )
                    audited = trim_to_complete_sentence(strip_leaked_cjk((v_out.get("text") or "").strip(), ev_text))
                    if audited and len(audited.split()) >= min(18, max(12, int(0.45 * max(1, len(raw_body.split()))))):
                        raw_body = audited
                except Exception:
                    pass

            # Deterministically render opaque `[S1]`, `[S2]` slot IDs into canonical labels (`[Chương X]`, `[Phần I]`, `[Đầu sách]`)
            raw_body, _, invalid_slots = render_slot_citations(raw_body, slot_to_label)

            # Guard: when NLI already verified citations, `reanchor_existing=False` prevents lexical overwrite!
            reanchored_body, r_stats = verify_and_reanchor_citations(
                raw_body,
                evidence_map,
                allowed_tags=uniq_tags,
                min_inline_hits=2,
                allow_fallback_footer=True,
                reanchor_existing=(not nli_verified),
            )
            removed_cnt = int(r_stats.get("removed_invalid", 0)) + invalid_slots
            cited_tag_names = list(r_stats.get("cited_tags") or [])
            if use_honest_flat_labels:
                grounded_body = reanchored_body
                cited_chaps: set[int] = set()
                cited_positions = [t for t in ("Đầu sách", "Giữa sách", "Cuối sách") if t in cited_tag_names]
                cited_section_tags = list(cited_positions)
            else:
                # Final safety check strips any residual invalid chapter number not in `valid_toc_nums`
                evidence_by_chap = {
                    int(m.group(1)): txt
                    for t, txt in evidence_map.items()
                    if (m := re.match(r"^Chương\s+(\d+)$", t))
                }
                grounded_body, extra_rm, cited_chaps = _ground_section_citations(
                    reanchored_body,
                    allowed_chaps,
                    valid_toc_nums,
                    allow_chapter_fallback=False,
                    evidence_by_chap=evidence_by_chap,
                    allowed_tags=uniq_tags,
                )
                removed_cnt += extra_rm
                cited_positions = []
                cited_section_tags = sorted({
                    t for t in cited_tag_names
                    if re.match(r"^(?:Chương|Phần)\s+(?:\d+|[IVXLCDM]+)$", t, re.I)
                    and f"[{t}]" in grounded_body
                })
            return {
                "aspect": asp,
                "body": grounded_body,
                "evidence_chapters": sorted(allowed_chaps),
                "cited_chapters": sorted(cited_chaps),
                "cited_section_tags": cited_section_tags,
                "positions": cited_positions if use_honest_flat_labels else [],
                "evidence_chunk_ids": [c.chunk_id for c in ev_chunks],
                "evidence_text": ev_text,
                "removed": removed_cnt,
                "cascaded": cascaded,
            }

        sections_out = self.client.map_parallel(synthesize_aspect, evidence_plan)
        final_blocks = [f"## {sec['aspect']}\n{sec['body']}" for sec in sections_out]
        final_summary = "\n\n".join(final_blocks).strip()

        phantom_removed = sum(sec["removed"] for sec in sections_out)
        if use_honest_flat_labels:
            cross_chap_sections = sum(1 for sec in sections_out if len(sec.get("positions") or []) >= 2)
        else:
            cross_chap_sections = sum(
                1 for sec in sections_out
                if len(sec["cited_chapters"]) >= 2 or len(sec.get("cited_section_tags") or []) >= 2
            )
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
