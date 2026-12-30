"""Lightweight Deterministic & Binary Claim Verification replacing heavy nested JSON Checker."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from src.core.think_policy import retry_attempt_context
from src.core.think_protocol import count_units, length_compliance, split_sentences

if TYPE_CHECKING:
    from src.core.vllm_adapter import DualProtocolVLLMClient

BOILERPLATE_PATTERNS = [
    ("lời cảm ơn", re.compile(r"\blời\s+cảm\s+ơn\b", re.I)),
    ("nhà xuất bản", re.compile(r"\bnhà\s+xuất\s+bản\b", re.I)),
    ("bản quyền", re.compile(r"\bbản\s+quyền\s+(?:thuộc|©)", re.I)),
    ("isbn", re.compile(r"\bisbn\b", re.I)),
    (
        "tải ebook",
        re.compile(
            r"(?:tải\s+ebook|chia\s+sẻ\s+ebook|ebook\s+miễn\s+phí|"
            r"(?:https?://|www\.)?\b(?:sachvui|tve-4u|dtv-ebook|isach\.info|thuviensach\.vn)\b(?:\.[a-z]{2,4})?|"
            r"nguồn\s*:\s*https?://)",
            re.I,
        ),
    ),
]

_CHAP_CITE_RE = re.compile(
    r"\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+)\b",
    re.I,
)
_PAGE_CITE_RE = re.compile(r"(?:\btr\.|\btrang\b|\bp\.)\s*(\d+)", re.I)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_ACRONYM_RE = re.compile(r"\b[A-Z]{2,6}\b")
_COMMON_ACRONYMS = {
    "AI", "API", "PDF", "TXT", "CEO", "CTO", "CFO", "KPI", "GDP", "USD", "VND", "DNA", "OKR", "IT", "HR",
    "UNESCO", "IMF", "WHO", "WTO", "ASEAN", "NATO", "EU", "UN", "WB", "MBA", "ROI", "ROE", "CPA",
    "B2B", "B2C", "NLP", "LLM", "RAG", "NXB", "HCM", "HN", "THPT", "URL", "HTTP", "HTTPS", "HTML", "JSON",
}
_VN_CAPS_NOISE = {"CHUONG", "PHAN", "KHONG", "MUC", "LUC", "DOC", "HOI", "DAP", "LAM", "CACH", "MOI", "TOM", "TAT"}
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3000-\u303f\uff00-\uffef]+")


def count_cjk(text: str) -> int:
    """Count Han/CJK characters leaked into Vietnamese output."""
    return len(CJK_RE.findall(text or ""))


def strip_leaked_cjk(text: str, source_text: str = "") -> str:
    """Remove leaked CJK runs when the source document contains zero CJK characters."""
    if not text or count_cjk(text) == 0:
        return text or ""
    if source_text and count_cjk(source_text) > 0:
        return text
    cleaned = _CJK_RUN_RE.sub(" ", text)
    cleaned = re.sub(r"[ \t]+([,.;:!?%…)\]}»”])", r"\1", cleaned)
    cleaned = re.sub(r"([(\[{«“])[ \t]+", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return "\n".join(ln.rstrip() for ln in cleaned.splitlines()).strip()


_REANCHOR_TAG_INNER_RE = re.compile(
    r"^(?:S\d+|(?:chương|phần|hồi|quyển|tập|chapter|part)\s*(?:\d+|[ivxlcdm]+)|đầu\s+sách|giữa\s+sách|cuối\s+sách|"
    r"phần\s+mở\s+đầu|mở\s+đầu|lời\s+mở\s+đầu|lời\s+nói\s+đầu|lời\s+tựa|lời\s+tác\s+giả|lời\s+giới\s+thiệu|"
    r"bản\s+quyền|kết\s+luận|lời\s+kết|mục\s+lục|phụ\s+lục|phần\s+cuối)(?:\s*,\s*(?:tr\.|trang)\s*\d+)?$",
    re.I,
)
_SLOT_REF_RE = re.compile(r"\[\s*(S\d+(?:\s*[,;]\s*S\d+)*)\s*\]", re.I)


def render_slot_citations(text: str, slot_to_label: dict[str, str]) -> tuple[str, list[str], int]:
    """Deterministically render opaque `[S1]`, `[S1, S2]` slot IDs into canonical labels (`[Chương X]`, `[Đầu sách]`).

    Returns `(rendered_text, used_canonical_labels_in_order, invalid_slots_dropped)`.
    """
    if not text or not slot_to_label:
        return (text or "").strip(), [], 0
    upper_map = {k.upper(): v for k, v in slot_to_label.items()}
    used: list[str] = []
    invalid = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal invalid
        raw_ids = [tok.strip().upper() for tok in re.split(r"[,;]", m.group(1)) if tok.strip()]
        labels: list[str] = []
        for sid in raw_ids:
            lbl = upper_map.get(sid)
            if lbl is None:
                invalid += 1
                continue
            if lbl not in labels:
                labels.append(lbl)
            if lbl not in used:
                used.append(lbl)
        if not labels:
            return ""
        return " ".join(f"[{lb}]" for lb in labels)

    rendered = _SLOT_REF_RE.sub(_repl, text)
    # Deduplicate adjacent identical bracket tags like `[Chương 2] [Chương 2]`
    rendered = re.sub(r"(\[[^\]\n]{2,48}\])(?:\s+\1)+", r"\1", rendered)
    rendered = re.sub(r"[ \t]{2,}", " ", rendered)
    rendered = re.sub(r"\s+([.,;:!?])", r"\1", rendered).strip()
    return rendered, used, invalid
_BRACKET_ANY_RE = re.compile(r"\[([^\]\n]{2,48})\]")
_NO_CITE_SENT_RE = re.compile(
    r"^(?:\*\*|##|\*Nguồn|\*Đối chiếu|Cuốn sách không đề cập|Không tìm thấy|Tài liệu không nêu|INSUFFICIENT_EVIDENCE|"
    r"Tóm lại[,:]|Nhìn chung[,:]|Qua đó[,:]|Có thể thấy[,:]|Như vậy[,:])",
    re.I,
)
_CIT_STOPWORDS = frozenset(
    {
        "và", "là", "của", "có", "trong", "cho", "với", "những", "các", "một", "này", "đó",
        "được", "không", "cũng", "nhưng", "như", "khi", "từ", "về", "để", "đến", "thì", "mà",
        "bị", "vào", "ra", "lên", "xuống", "rất", "đã", "đang", "sẽ", "lại", "nên", "vì",
        "hay", "hoặc", "nhiều", "ít", "mình", "ta", "nó", "họ", "nếu", "chỉ", "hơn", "nhất",
        "theo", "tại", "tác", "giả", "sách", "cuốn", "quyển", "chương", "phần", "đầu", "giữa",
        "cuối", "đoạn", "nhấn", "mạnh", "rằng", "điều", "việc", "cách", "qua", "nhờ", "giúp",
    }
)


def _norm_cite_key(label: str) -> str:
    return re.sub(r"\s+", " ", (label or "").strip().lower()).split(",")[0].strip()


def _content_features(text: str) -> tuple[set[str], set[str]]:
    words = re.findall(r"[0-9a-zA-ZÀ-ỹđ]+", (text or "").lower(), re.UNICODE)
    uni = {w for w in words if len(w) >= 2 and w not in _CIT_STOPWORDS}
    if not uni:
        uni = {w for w in words if len(w) >= 2}
    bi = {f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1) if words[i] not in _CIT_STOPWORDS or words[i + 1] not in _CIT_STOPWORDS}
    return uni, bi


_ANCHOR_FRAMEWORK_RE = re.compile(
    r"(?:\b(?:nguyên\s+lý|định\s+lý|quy\s+tắc|bước|giai\s+đoạn|nguyên\s+tắc|học\s+thuyết|mô\s+hình|công\s+thức|luật)\b"
    r"|^\s*\d{1,2}\s*[.)]\s+[A-ZÀ-ỸĐ]|(?:1[5-9]\d{2}|20\d{2}))",
    re.I,
)
_ENTITY_TOKEN_RE = re.compile(r"\b(?:[A-ZÀ-ỸĐ][a-zà-ỹđ]+(?:\s+[A-ZÀ-ỸĐ][a-zà-ỹđ]+)+|\d{2,4}(?:[.,]\d+)?%?)\b")


def extract_verbatim_anchors(
    source_text: str,
    summary_text: str,
    cited_sents: list[str] | None = None,
    *,
    max_words: int = 260,
) -> list[str]:
    """Build deterministic Extract-S verbatim evidence anchors preserving source facts/lists/dates.

    1. Starts from valid `summ-8b` GRPO `Câu trích: d0_sN` sentences (`cited_sents`).
    2. Supplements with numbered frameworks/principles/dates + highest-overlap support sentences in source order.
    """
    src = (source_text or "").strip()
    if not src:
        return []
    src_sents = [s.strip() for s in split_sentences(src) if len(s.split()) >= 5]
    if not src_sents:
        return []
    norm_to_idx: dict[str, int] = {}
    for i, s in enumerate(src_sents):
        key = re.sub(r"\s+", " ", s.lower())[:120]
        if key not in norm_to_idx:
            norm_to_idx[key] = i

    chosen_idxs: set[int] = set()
    # 1. Exact GRPO Extract-S cited sentences
    for cs in (cited_sents or []):
        ck = re.sub(r"\s+", " ", (cs or "").strip().lower())[:120]
        if ck in norm_to_idx:
            chosen_idxs.add(norm_to_idx[ck])
        elif len(ck) >= 24:
            for k, idx in norm_to_idx.items():
                if ck[:32] in k or k[:32] in ck:
                    chosen_idxs.add(idx)
                    break

    # 2. Supplement with framework/principle/year sentences (up to 4)
    fw_candidates: list[tuple[int, int]] = []
    for i, s in enumerate(src_sents):
        if i in chosen_idxs or len(s.split()) > 65:
            continue
        if _ANCHOR_FRAMEWORK_RE.search(s):
            n_hits = len(re.findall(r"\b\d{1,4}\b", s))
            fw_candidates.append((1 + n_hits, i))
    fw_candidates.sort(key=lambda x: (-x[0], x[1]))
    for _, i in fw_candidates[:4]:
        chosen_idxs.add(i)

    # 3. Supplement with high-overlap support sentences if still sparse
    sum_uni, sum_bi = _content_features(summary_text or "")
    if len(chosen_idxs) < 5 and (sum_uni or sum_bi):
        scored_ov: list[tuple[float, int]] = []
        for i, s in enumerate(src_sents):
            if i in chosen_idxs or len(s.split()) > 75:
                continue
            u, b = _content_features(s)
            sc = len(u & sum_uni) * 1.0 + len(b & sum_bi) * 2.5
            if sc >= 3.0:
                scored_ov.append((sc, i))
        scored_ov.sort(key=lambda x: (-x[0], x[1]))
        for _, i in scored_ov[:5]:
            chosen_idxs.add(i)

    anchors: list[str] = []
    used_w = 0
    for i in sorted(chosen_idxs):
        s = src_sents[i]
        sw = len(s.split())
        if anchors and used_w + sw > max_words:
            break
        if sw <= max_words:
            anchors.append(s)
            used_w += sw
        elif not anchors:
            anchors.append(" ".join(s.split()[:max_words]))
            break
    return anchors


def _clean_malformed_citations(text: str) -> str:
    """Clean backticked, nested/unclosed, or duplicated-period citation artifacts."""
    if not text:
        return text
    tag_kw = r"(?:Chương|Phần|Mục|Đầu sách|Giữa sách|Cuối sách)"
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        ln = line
        ln = re.sub(rf"`(\[{tag_kw}[^\[\]\n]{{0,80}}\])`?", r"\1", ln)
        ln = re.sub(rf"`?\[{tag_kw}[^\[\]\n]{{0,80}}\s*(\[{tag_kw}[^\[\]\n]{{1,40}}\])", r"\1", ln)
        ln = re.sub(rf"`?\[{tag_kw}[^\[\]\n]{{0,80}}(?=[.!?…]*\s*$)", "", ln)
        ln = re.sub(rf"([.!?…])\s+(\[{tag_kw}[^\[\]\n]{{1,40}}\])\s*\1", r" \2\1", ln)
        ln = re.sub(r"[ \t]+([.,;:!?…])", r"\1", ln)
        ln = re.sub(r"[ \t]{2,}", " ", ln).rstrip()
        cleaned_lines.append(ln)
    return "\n".join(cleaned_lines)


def verify_and_reanchor_citations(
    text: str,
    evidence_map: dict[str, str],
    allowed_tags: list[str] | None = None,
    *,
    min_inline_hits: int = 3,
    allow_fallback_footer: bool = True,
    reanchor_existing: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Deterministically verify and re-anchor sentence-level `[Chương X]` / `[Đầu sách]` citations.

    Eliminates the #1 8B failure mode exposed by Luna v2 (citing the wrong chapter or emitting
    blanket unverified footers) with zero extra LLM calls.
    """
    if not (text or "").strip() or not evidence_map:
        return (text or "").strip(), {"reanchored": 0, "added_inline": 0, "removed_invalid": 0, "cited_tags": []}

    text = _clean_malformed_citations(text)
    ordered_tags = list(dict.fromkeys(allowed_tags or list(evidence_map.keys())))
    key_to_canon: dict[str, str] = {}
    feats_by_tag: dict[str, tuple[set[str], set[str], set[str], set[str]]] = {}
    for tag in ordered_tags:
        src = evidence_map.get(tag, "")
        if not src:
            continue
        k = _norm_cite_key(tag)
        key_to_canon[k] = tag
        u, b = _content_features(src)
        nums = set(re.findall(r"\b\d{2,4}(?:[.,]\d+)?\b", src))
        ents = {m.group(0).strip().lower() for m in _ENTITY_TOKEN_RE.finditer(src) if not m.group(0).isdigit() and len(m.group(0).strip()) >= 5}
        feats_by_tag[tag] = (u, b, nums, ents)

    if not feats_by_tag:
        return (text or "").strip(), {"reanchored": 0, "added_inline": 0, "removed_invalid": 0, "cited_tags": []}

    reanchored = 0
    added_inline = 0
    removed_invalid = 0
    cited_tags_ordered: list[str] = []

    def _record(tag: str) -> None:
        if tag not in cited_tags_ordered:
            cited_tags_ordered.append(tag)

    # Local IDF across evidence tags so rare terms/entities outweigh generic book vocabulary
    import math
    from collections import Counter as _Counter
    _n_tags = max(1, len(feats_by_tag))
    _tag_df: _Counter[str] = _Counter()
    for _u, _, _, _ in feats_by_tag.values():
        for _tok in _u:
            _tag_df[_tok] += 1

    def _score_sentence(sent: str) -> dict[str, tuple[float, int]]:
        s_clean = _BRACKET_ANY_RE.sub(" ", sent)
        s_uni, s_bi = _content_features(s_clean)
        s_nums = set(re.findall(r"\b\d{2,4}(?:[.,]\d+)?\b", s_clean))
        s_ents = {m.group(0).strip().lower() for m in _ENTITY_TOKEN_RE.finditer(s_clean) if not m.group(0).isdigit() and len(m.group(0).strip()) >= 5}
        scores: dict[str, tuple[float, int]] = {}
        for tag, (e_uni, e_bi, e_nums, e_ents) in feats_by_tag.items():
            u_inter = s_uni & e_uni
            b_inter = s_bi & e_bi
            n_inter = s_nums & e_nums
            ent_inter = s_ents & e_ents
            idf_u = sum(math.log(1.0 + _n_tags / (1.0 + _tag_df[t])) for t in u_inter)
            raw = idf_u + len(b_inter) * 3.0 + len(n_inter) * 4.5 + len(ent_inter) * 4.0
            # Light length normalization so giant chapters don't win purely by vocabulary size
            denom = max(1.0, (len(e_uni) / 180.0) ** 0.25)
            hits = len(u_inter) + len(b_inter) + len(n_inter) + len(ent_inter)
            scores[tag] = (raw / denom, hits)
        return scores

    # Strip stale footer lines previously emitted before re-verifying
    raw_lines = [ln for ln in text.splitlines() if not re.match(r"^\s*\*(?:Nguồn đối chiếu|Đối chiếu thêm)\s*:", ln, re.I)]
    out_lines: list[str] = []

    for raw_ln in raw_lines:
        ln = raw_ln.strip()
        if not ln:
            out_lines.append("")
            continue
        if re.match(r"^#{1,4}\s+", ln) or re.match(r"^\*\*(?:Dành cho ai|Không dành cho ai):", ln, re.I):
            out_lines.append(ln)
            continue

        sents = split_sentences(ln)
        if not sents:
            out_lines.append(ln)
            continue

        rebuilt_sents: list[str] = []
        for s in sents:
            sc_map = _score_sentence(s)
            ranked = sorted(sc_map.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))
            best_tag, (best_sc, best_hits) = ranked[0]

            # Find all bracket citations in this sentence
            found_matches = list(_BRACKET_ANY_RE.finditer(s))
            cite_matches = [m for m in found_matches if _REANCHOR_TAG_INNER_RE.match(m.group(1).strip())]

            if cite_matches:
                parts: list[str] = []
                last_end = 0
                sent_kept_tags: set[str] = set()
                for m in cite_matches:
                    parts.append(s[last_end : m.start()])
                    inner = m.group(1).strip()
                    ck = _norm_cite_key(inner)
                    canon = key_to_canon.get(ck)
                    if canon is None:
                        removed_invalid += 1
                        last_end = m.end()
                        continue
                    cur_sc, cur_hits = sc_map.get(canon, (0.0, 0))
                    # Only re-anchor when the cited tag has almost ZERO lexical overlap (<=1) while another
                    # tag strongly matches (>=3 hits and >=2.0x score). When `reanchor_existing=False`
                    # (already verified by `jev-8b-r2` NLI), never overwrite valid inline tags lexically.
                    if reanchor_existing:
                        if (
                            best_tag != canon
                            and best_hits >= max(3, min_inline_hits)
                            and cur_hits == 0
                            and best_sc >= max(2.5, 2.0 * max(0.5, cur_sc))
                        ):
                            canon = best_tag
                            inner = best_tag
                            reanchored += 1
                        elif best_tag != canon and cur_hits == 1 and best_hits >= 4 and best_sc >= 2.2 * max(1.0, cur_sc):
                            canon = best_tag
                            inner = best_tag
                            reanchored += 1
                    if canon not in sent_kept_tags:
                        parts.append(f"[{inner}]")
                        sent_kept_tags.add(canon)
                        _record(canon)
                    last_end = m.end()
                parts.append(s[last_end:])
                s_new = "".join(parts)
                s_new = re.sub(r"[ \t]+([.,;:!?])", r"\1", s_new)
                s_new = re.sub(r"[ \t]{2,}", " ", s_new).strip()
                # If all tags were invalid and dropped, attach best supported tag if strong
                if not sent_kept_tags and best_hits >= min_inline_hits and not _NO_CITE_SENT_RE.match(s_new):
                    s_new = _append_inline_tag(s_new, best_tag)
                    _record(best_tag)
                    added_inline += 1
                rebuilt_sents.append(s_new)
            else:
                word_cnt = len(re.findall(r"[0-9a-zA-ZÀ-ỹđ]+", s))
                if word_cnt >= 8 and not _NO_CITE_SENT_RE.match(s) and best_hits >= min_inline_hits:
                    s = _append_inline_tag(s, best_tag)
                    _record(best_tag)
                    added_inline += 1
                rebuilt_sents.append(s)

        out_lines.append(" ".join(rebuilt_sents))

    res = re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip()
    if not cited_tags_ordered and allow_fallback_footer and res:
        # Honest fallback: pick at most the 2 highest-overlap tags across the whole text
        whole_sc = _score_sentence(res)
        top_tags = [t for t, (sc, h) in sorted(whole_sc.items(), key=lambda kv: (-kv[1][0], -kv[1][1])) if h >= 1][:2]
        if not top_tags:
            top_tags = [t for t in ordered_tags if t in feats_by_tag][:1]
        if top_tags:
            refs = ", ".join(f"[{t}]" for t in top_tags)
            res = f"{res}\n\n*Nguồn đối chiếu: {refs}*".strip()
            for t in top_tags:
                _record(t)

    res = _clean_malformed_citations(res)
    return res, {
        "reanchored": reanchored,
        "added_inline": added_inline,
        "removed_invalid": removed_invalid,
        "cited_tags": cited_tags_ordered,
    }


def _append_inline_tag(sentence: str, tag: str) -> str:
    s = (sentence or "").strip()
    m_end = re.search(r"([.!?…]+[\"”)\]]?)$", s)
    if m_end:
        pos = m_end.start()
        return f"{s[:pos].rstrip()} [{tag}]{m_end.group(1)}"
    return f"{s} [{tag}]"


def deduplicate_sentences(text: str, *, jaccard_threshold: float = 0.85) -> str:
    """Remove exact or near-duplicate prose sentences across paragraphs while preserving Markdown headings.

    Uses both bag-of-words Jaccard AND 4-gram Jaccard so templated prose sharing a prefix but expressing
    distinct clauses is preserved while genuine repeated sentences are dropped.
    """
    if not (text or "").strip():
        return (text or "").strip()
    seen_norm: set[str] = set()
    seen_toks: list[tuple[set[str], set[tuple[str, ...]]]] = []
    out_lines: list[str] = []

    def _norm_toks(s: str) -> tuple[str, set[str], set[tuple[str, ...]]]:
        words = re.findall(r"[0-9a-zA-ZÀ-ỹ]+", s.lower(), re.UNICODE)
        g4 = {tuple(words[i : i + 4]) for i in range(len(words) - 3)} if len(words) >= 4 else set()
        return " ".join(words), set(words), g4

    after_heading = False
    for line in text.splitlines():
        raw_ln = line.strip()
        if not raw_ln:
            out_lines.append("")
            continue
        if re.match(r"^#{1,4}\s+", raw_ln):
            out_lines.append(raw_ln)
            after_heading = True
            continue
        # Keep bullet/audience tags intact unless exact duplicate line
        if re.match(r"^\*\*(?:Dành cho ai|Không dành cho ai):", raw_ln, re.I):
            out_lines.append(raw_ln)
            after_heading = False
            continue
        sents = split_sentences(raw_ln)
        if not sents:
            out_lines.append(raw_ln)
            after_heading = False
            continue
        kept: list[str] = []
        for s in sents:
            norm_s, tok_set, g4_set = _norm_toks(s)
            n_words = len(norm_s.split())
            if n_words < 8:
                kept.append(s)
                continue
            if norm_s in seen_norm:
                continue
            is_dup = False
            for prev_set, prev_g4 in seen_toks:
                if not prev_set:
                    continue
                inter = len(tok_set & prev_set)
                if inter == 0:
                    continue
                union = len(tok_set | prev_set)
                tok_j = inter / union if union > 0 else 0.0
                if tok_j >= jaccard_threshold:
                    if not g4_set or not prev_g4:
                        is_dup = True
                        break
                    g_inter = len(g4_set & prev_g4)
                    g_union = len(g4_set | prev_g4)
                    if g_union > 0 and (g_inter / g_union) >= 0.65:
                        is_dup = True
                        break
            if is_dup:
                continue
            seen_norm.add(norm_s)
            seen_toks.append((tok_set, g4_set))
            kept.append(s)
        if not kept and after_heading and sents:
            kept.append(sents[0])
        if kept:
            out_lines.append(" ".join(kept))
            after_heading = False
    res = "\n".join(out_lines)
    res = re.sub(r"\n{3,}", "\n\n", res).strip()
    return res


@dataclass(slots=True)
class VerificationResult:
    passed: bool
    failed_checks: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)


def is_degenerate(text: str) -> bool:
    if re.search(r"(.{1,12}?)\1{15,}", text or "", re.S):
        return True
    toks = (text or "").split()
    if len(toks) >= 60 and (len(set(toks)) / len(toks)) < 0.15:
        return True
    if len(toks) >= 200:
        grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
        if grams and (1.0 - len(set(grams)) / len(grams)) >= 0.65:
            return True
    lines = [ln.strip().lower() for ln in (text or "").splitlines() if len(ln.strip().split()) >= 5]
    if len(lines) >= 6:
        from collections import Counter

        most_common_cnt = Counter(lines).most_common(1)[0][1]
        if most_common_cnt >= 3:
            return True
    sents = [re.sub(r"\s+", " ", s.strip().lower()) for s in split_sentences(text or "") if len(s.split()) >= 8]
    if len(sents) >= 6:
        from collections import Counter

        if Counter(sents).most_common(1)[0][1] >= 4:
            return True
    return False


def calibrate_length_target(
    asked: int,
    target: int,
    got: int,
    *,
    min_ratio: float = 0.5,
    max_ratio: float = 2.0,
) -> int:
    """Proportional length calibration ported from `summ_infer/summ_agent/decoding.py:next_request`."""
    if got <= 0 or target <= 0:
        return max(1, asked)
    ratio = min(max_ratio, max(min_ratio, asked / got))
    return max(1, round(target * ratio))


def trim_to_complete_sentence(text: str, max_drop_ratio: float = 0.30) -> str:
    """Trim a truncated trailing fragment back to the last complete sentence boundary safely."""
    t = (text or "").strip()
    if not t or re.search(r"[.!?…\"”)\]]\s*\*?$", t):
        return t
    matches = list(re.finditer(r"[.!?…](?=[\"”)\]]?(?:\s|$))", t))
    if not matches:
        return t
    last_end = matches[-1].end()
    if last_end < int(len(t) * (1.0 - max_drop_ratio)):
        return t
    trimmed = t[:last_end].strip()
    return trimmed if trimmed else t


def trim_to_sentence_budget(summary: str, target_words: int) -> str:
    """Drop trailing sentences only when it brings word count closer to `target_words`."""
    sents = split_sentences(summary or "")
    if len(sents) <= 1 or target_words <= 0:
        return (summary or "").strip()
    best = (summary or "").strip()
    best_dist = abs(count_units(best, "word") - target_words)
    while len(sents) > 1:
        sents = sents[:-1]
        cand = " ".join(sents).strip()
        dist = abs(count_units(cand, "word") - target_words)
        if dist >= best_dist:
            break
        best, best_dist = cand, dist
    return best


def _attempt_rank(ver: VerificationResult) -> tuple[Any, ...]:
    """Higher tuple is strictly better (ported from `summ_infer/summ_agent/verify.py:rank`)."""
    failed = set(ver.failed_checks)
    len_comp = float(ver.details.get("length_compliance", 1.0))
    unsup_n = len(ver.details.get("unsupported") or [])
    return (
        int("not_degenerate" not in failed and "nonempty" not in failed),
        -len(failed),
        int("not_truncated" not in failed),
        int("clean" not in failed),
        int("language_purity" not in failed),
        int("boilerplate_free" not in failed),
        round(len_comp, 4),
        -unsup_n,
    )


def detect_boilerplate(text: str) -> list[str]:
    return [label for label, pat in BOILERPLATE_PATTERNS if pat.search(text or "")]


def unsupported_items(summary: str, source: str) -> list[str]:
    """Flag numeric values (>=10 or decimals) and rare acronyms absent from source text."""
    src_nfc = unicodedata.normalize("NFC", source or "")
    sum_nfc = unicodedata.normalize("NFC", summary or "")
    src_nums = {re.sub(r"[.,]", "", n) for n in _NUM_RE.findall(src_nfc)}
    bad: list[str] = []
    for n in _NUM_RE.findall(sum_nfc):
        norm_n = re.sub(r"[.,]", "", n)
        if len(norm_n) >= 2 or "." in n or "," in n:
            if n not in src_nfc and norm_n not in src_nums:
                # Skip chapter/page labels formatted as small integers unless large
                if norm_n.isdigit() and int(norm_n) <= 50:
                    continue
                bad.append(n)
    for acr in _ACRONYM_RE.findall(sum_nfc):
        if acr in _COMMON_ACRONYMS or acr in _VN_CAPS_NOISE:
            continue
        if acr not in src_nfc and acr not in bad:
            bad.append(acr)
    return bad


_FOREIGN_ASCII_STOP = frozenset(
    {
        "the", "of", "and", "in", "to", "is", "are", "was", "were", "for", "with", "that", "this",
        "from", "by", "on", "at", "as", "an", "be", "been", "made", "not", "but", "or", "have",
        "has", "had", "will", "would", "can", "could", "which", "who", "when", "where", "into",
        "les", "des", "une", "est", "sont", "dans", "pour", "avec", "sur", "pas", "plus", "qui", "que",
        "par", "nous", "vous", "ils", "elle", "leur", "aux", "cette", "mais", "comme", "tout", "tous",
    }
)
_ASCII_CLAUSE_RE = re.compile(r"\b(?:[a-z]{2,}\s+){2,}[a-z]{2,}\b")


def detect_foreign_clause_leak(text: str, source_text: str = "") -> list[str]:
    """Detect leaked English/French lowercase prose clauses (>=3 words with foreign stopwords) absent from source."""
    if not text:
        return []
    src_low = (source_text or "").lower()
    leaks: list[str] = []
    for m in _ASCII_CLAUSE_RE.finditer(text):
        phrase = m.group(0).strip()
        toks = phrase.split()
        # Require at least 1 unmistakable English/French function word so ASCII Vietnamese/names never false-trigger
        if not any(t in _FOREIGN_ASCII_STOP for t in toks):
            continue
        if len(toks) < 3:
            continue
        if phrase.lower() in src_low:
            continue
        if phrase not in leaks:
            leaks.append(phrase)
    return leaks[:6]


def verify_summary(
    summary: str,
    source_text: str,
    *,
    mode: str = "sequential",
    toc_headings: list[dict[str, Any]] | None = None,
    page_count: int | None = None,
    length_spec: dict[str, Any] | None = None,
    spoiler_keywords: list[str] | None = None,
    artifacts: list[str] | None = None,
    truncated: bool = False,
    max_unsupported: int = 3,
) -> VerificationResult:
    """Fast deterministic gate across all summary modes."""
    text = (summary or "").strip()
    failed: list[str] = []
    details: dict[str, Any] = {}

    if not text:
        failed.append("nonempty")
    if text and is_degenerate(text):
        failed.append("not_degenerate")
    if artifacts:
        details["artifacts"] = artifacts
        failed.append("clean")
    if truncated:
        failed.append("not_truncated")

    cjk_n = count_cjk(text)
    if cjk_n > 0 and count_cjk(source_text) == 0:
        details["cjk_chars"] = cjk_n
        failed.append("language_purity")
    foreign_leaks = detect_foreign_clause_leak(text, source_text)
    if foreign_leaks:
        details["foreign_clause_leaks"] = foreign_leaks
        if "language_purity" not in failed:
            failed.append("language_purity")

    boil = detect_boilerplate(text)
    if boil:
        details["boilerplate"] = boil
        failed.append("boilerplate_free")

    if length_spec and text:
        comp = length_compliance(text, length_spec)
        details["length_compliance"] = comp
        if comp < 0.70:
            failed.append("length")

    if text and source_text:
        unsup = unsupported_items(text, source_text)
        details["unsupported"] = unsup[:8]
        if len(unsup) > max_unsupported:
            failed.append("supported")

    if toc_headings:
        valid_chaps: set[int] = set()
        for h in toc_headings:
            title_h = str(h.get("title") or "")
            m_h = _CHAP_CITE_RE.search(title_h)
            if m_h:
                valid_chaps.add(int(m_h.group(1)))
            elif isinstance(h.get("index"), int):
                valid_chaps.add(int(h["index"]))
        cited = [int(m.group(1)) for m in _CHAP_CITE_RE.finditer(text)]
        bad_chaps = [c for c in cited if valid_chaps and c not in valid_chaps]
        if bad_chaps:
            details["bad_chapters"] = bad_chaps
            failed.append("citations")

    if page_count is not None and page_count > 0:
        cited_pages = [int(m.group(1)) for m in _PAGE_CITE_RE.finditer(text)]
        bad_pages = [p for p in cited_pages if p < 1 or p > page_count]
        if bad_pages:
            details["bad_pages"] = bad_pages
            failed.append("page_range")

    if mode == "intro" and spoiler_keywords:
        low = text.lower()
        hits = [kw for kw in spoiler_keywords if kw and kw.lower() in low]
        if hits:
            details["spoiler_keywords_hit"] = hits
            failed.append("zero_spoiler")

    return VerificationResult(passed=(len(failed) == 0), failed_checks=failed, details=details)


def verify_conclusion_binary(
    client: "DualProtocolVLLMClient",
    summary_tail: str,
    source_tail: str,
    *,
    call_logs: list[dict[str, Any]] | None = None,
) -> tuple[bool | None, str]:
    """Single-turn binary claim check (`SUPPORTED` / `UNSUPPORTED`) on the actual ending of the final chapter."""
    sys_p = (
        "Bạn là chuyên gia đối chiếu tính trung thực. Chỉ dựa vào [NGUỒN CUỐI SÁCH], "
        "hãy kiểm tra xem phần kết luận trong [BẢN TÓM TẮT] có bịa đặt hoặc đảo ngược ý tác giả không. "
        "Trả lời bắt buộc bằng dòng đầu tiên là `SUPPORTED` hoặc `UNSUPPORTED`, kèm 1 câu giải thích ngắn."
    )
    user_p = f"[NGUỒN CUỐI SÁCH]\n{source_tail[-3000:]}\n\n[BẢN TÓM TẮT]\n{summary_tail[-1800:]}"
    out = client.generate_structured(
        sys_p,
        user_p,
        max_tokens=512,
        temperature=0.0,
        neutral_framing=False,
        stage="verify_conclusion",
        call_logs=call_logs,
    )
    resp_text = (out.get("text") or "").strip()
    if not resp_text:
        return None, "inconclusive_empty"
    first_line = resp_text.splitlines()[0].upper()
    if "UNSUPPORTED" in first_line:
        return False, resp_text
    if "SUPPORTED" in first_line:
        return True, resp_text
    return None, f"inconclusive: {resp_text[:120]}"


def call_with_retry(
    generate_fn: Callable[[float, int], dict[str, Any]],
    verify_fn: Callable[[dict[str, Any]], VerificationResult],
    *,
    base_temperature: float = 0.0,
    base_max_tokens: int = 2048,
    max_attempts: int = 2,
    retry_temperature: float = 0.7,
    grow_factor: float = 1.5,
    max_tokens_cap: int | None = None,
    retry_on_length: bool = False,
) -> tuple[dict[str, Any], VerificationResult]:
    """Generate and retry selectively, returning the highest-ranked attempt (never downgrading)."""
    best_res: dict[str, Any] = {}
    best_ver = VerificationResult(passed=False, failed_checks=["uninitialized"])
    best_rank: tuple[Any, ...] | None = None
    temp = base_temperature
    mtoks = base_max_tokens
    retry_triggers = {"not_truncated", "clean", "not_degenerate", "nonempty", "boilerplate_free", "language_purity"}
    if retry_on_length:
        retry_triggers.add("length")

    for attempt_idx in range(1, max(1, max_attempts) + 1):
        with retry_attempt_context(attempt_idx):
            res = generate_fn(temp, mtoks)
        ver = verify_fn(res)
        cur_rank = _attempt_rank(ver)
        if best_rank is None or cur_rank > best_rank:
            best_res, best_ver, best_rank = res, ver, cur_rank
        if ver.passed or not (set(ver.failed_checks) & retry_triggers):
            break
        temp = retry_temperature
        if "not_truncated" in ver.failed_checks:
            next_mtoks = int(mtoks * grow_factor)
            mtoks = min(max_tokens_cap, next_mtoks) if max_tokens_cap else next_mtoks

    return best_res, best_ver
