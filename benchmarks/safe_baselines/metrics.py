"""Deterministic metrics, error taxonomy, and source book metadata extraction.

Pure-Python (stdlib + optional `summ_infer` helpers) so every metric can be
computed during B200 inference OR recomputed offline from `artifacts/traces/`.
"""
from __future__ import annotations

import hashlib
import math
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

CHAPTER_HEADING_RE = re.compile(
    r"(?im)^\s*(?:chương|phần|hồi|quyển|tập|chapter|part)\s+"
    r"(?:\d+|[ivxlcdm]+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\b[^\n]{0,80}"
)

REFUSAL_RE = re.compile(
    r"(tôi không thể|không thể tóm tắt|nội dung nhạy cảm|vi phạm chính sách|"
    r"chủ đề nhạy cảm|không phù hợp để tóm tắt|i cannot|i'm sorry|as an ai|cannot fulfill)",
    re.I,
)

ABSTAIN_RE = re.compile(
    r"(sách không đề cập|không có thông tin|không được nhắc tới|tài liệu không nêu|"
    r"không đủ thông tin|không thấy đề cập|không tìm thấy trong sách|insufficient_evidence)",
    re.I,
)

AUDIENCE_RE = re.compile(r"(dành cho|phù hợp với|đối tượng độc giả|không phù hợp với|nên đọc)", re.I)
AUDIENCE_FOR_RE = re.compile(r"(dành cho|phù hợp với|nên đọc nếu|độc giả mục tiêu)", re.I)
AUDIENCE_NOT_FOR_RE = re.compile(r"(không dành cho|không phù hợp với|cân nhắc nếu không|tránh đọc nếu)", re.I)

BOILERPLATE_PATTERNS = [
    ("lời cảm ơn", re.compile(r"\blời\s+cảm\s+ơn\b", re.I)),
    ("nhà xuất bản", re.compile(r"\bnhà\s+xuất\s+bản\b", re.I)),
    ("bản quyền", re.compile(r"\bbản\s+quyền\s+(?:thuộc|©)", re.I)),
    ("isbn", re.compile(r"\bisbn\b", re.I)),
    ("tải ebook", re.compile(r"(?:tải\s+ebook|chia\s+sẻ\s+ebook|sachvui|tve-4u|dtv-ebook)", re.I)),
    ("mục lục thô", re.compile(r"(?im)^\s*mục\s+lục\s*$")),
]

CHAP_CITE_RE = re.compile(
    r"\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+|[ivxlcdm]+)\b",
    re.I,
)
PAGE_CITE_RE = re.compile(r"(?:\btr\.|\btrang\b|\bp\.|\bpage\b)\s*(\d+)", re.I)
BRACKET_CITE_RE = re.compile(
    r"\[[^\]\n]*(?:(?:chương|phần|hồi|quyển|chapter|part)\s*(?:\d+|[ivxlcdm]+)|(?:tr\.|trang)\s*\d+)[^\]\n]*\]",
    re.I,
)
MD_SECTION_HEADING_RE = re.compile(r"(?m)^(?:#{1,4}\s+(.+?)|\*\*([^*\n]{3,90})\*\*)\s*$")

_ROMAN_VAL = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100, "d": 500, "m": 1000}
_ASPECT_STOPWORDS = {"và", "hoặc", "các", "những", "cho", "của", "với", "trong", "cần", "nên", "về", "theo"}

CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
ASCII_WORD_RE = re.compile(r"^[A-Za-z]{4,}$")
WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def make_sample_uid(system: str, split: str, mode: str, book_id: str, probe_id: str = "") -> str:
    raw = f"{system}|{split}|{mode}|{book_id}|{probe_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def length_bucket(est_tokens: int) -> str:
    if est_tokens < 4096:
        return "<4K"
    if est_tokens < 16384:
        return "4K-16K"
    if est_tokens < 32768:
        return "16K-32K"
    if est_tokens < 131072:
        return "32K-128K"
    return ">128K"


def classify_error(error_msg: str | None) -> str | None:
    if not error_msg:
        return None
    low = error_msg.lower()
    if any(k in low for k in ("context length", "maximum context", "max_model_len", "too many tokens")) or (
        "too long" in low and ("token" in low or "context" in low)
    ):
        return "context_overflow"
    if any(k in low for k in ("timed out", "timeout", "timeouterror")):
        return "timeout"
    if "không model nào trả lời được" in low or "circuit" in low:
        return "circuit_breaker"
    if any(k in low for k in ("500", "502", "503", "internal server error", "connection refused")):
        return "server_500"
    if any(k in low for k in ("http 400", "400 ", "bad request", "response_format", "jsondecodeerror")):
        return "bad_request_400"
    return "other"


def extract_toc_headings(text: str, max_items: int = 80) -> list[dict[str, Any]]:
    """Extract normalized chapter headings and approximate character positions."""
    headings: list[dict[str, Any]] = []
    seen_pos: set[int] = set()
    total_len = max(1, len(text))
    for m in CHAPTER_HEADING_RE.finditer(text):
        line = " ".join(m.group(0).strip().split())
        if len(line) < 4:
            continue
        pos = m.start()
        if any(abs(pos - p) < 40 for p in seen_pos):
            continue
        seen_pos.add(pos)
        headings.append(
            {
                "index": len(headings) + 1,
                "title": line[:120],
                "pos_ratio": round(pos / total_len, 4),
            }
        )
        if len(headings) >= max_items:
            break
    return headings


def build_book_profile(text: str, book_name: str, split: str = "SAFE", book_path: str = "") -> dict[str, Any]:
    """Build canonical book metadata and representative slices once per book."""
    words_list = text.split()
    in_words = len(words_list)
    est_tokens = int(in_words * 1.35)
    toc = extract_toc_headings(text)

    def word_slice(start_ratio: float, end_ratio: float, max_words: int = 700) -> str:
        s = int(in_words * start_ratio)
        e = max(s + 1, min(in_words, int(in_words * end_ratio)))
        return " ".join(words_list[s : min(e, s + max_words)])

    ending_start = max(0, in_words - 900)
    ending_excerpt = " ".join(words_list[ending_start:])

    return {
        "book_id": Path(book_name).stem,
        "book_name": book_name,
        "book_path": book_path,
        "split": split,
        "book_sha256": sha256_text(text),
        "in_chars": len(text),
        "in_words": in_words,
        "est_tokens": est_tokens,
        "bucket": length_bucket(est_tokens),
        "has_chapters": len(toc) >= 3,
        "toc_count": len(toc),
        "toc_headings": toc,
        "head_excerpt": word_slice(0.0, 0.25, 700),
        "mid_excerpt": word_slice(0.42, 0.70, 700),
        "tail_excerpt": word_slice(0.75, 1.0, 700),
        "ending_excerpt": ending_excerpt,
    }


def compute_redundancy_4gram(text: str) -> float:
    tokens = [w.lower() for w in WORD_RE.findall(text)]
    if len(tokens) < 8:
        return 0.0
    grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    if not grams:
        return 0.0
    return round(1.0 - (len(set(grams)) / len(grams)), 4)


def compute_language_purity(text: str) -> dict[str, Any]:
    """Detect stray CJK characters and pure-ASCII long tokens leaked into Vietnamese output."""
    cjk_count = len(CJK_CHAR_RE.findall(text))
    words = text.split()
    ascii_long = [w.strip(".,;:!?\"'()[]{}") for w in words]
    ascii_words = sum(1 for w in ascii_long if ASCII_WORD_RE.match(w))
    n_chars = max(1, len(text))
    n_words = max(1, len(words))
    return {
        "cjk_chars": cjk_count,
        "cjk_ratio": round(cjk_count / n_chars, 5),
        "ascii_word_ratio": round(ascii_words / n_words, 4),
    }


def _parse_chapter_num(token: str) -> int | None:
    tok = (token or "").strip().lower()
    if tok.isdigit():
        return int(tok)
    total = 0
    prev = 0
    for ch in reversed(tok):
        val = _ROMAN_VAL.get(ch)
        if val is None:
            return None
        if val < prev:
            total -= val
        else:
            total += val
            prev = val
    return total if total > 0 else None


def _valid_chapter_numbers(toc_headings: list[dict[str, Any]] | None) -> set[int]:
    if not toc_headings:
        return set()
    nums: set[int] = set()
    for h in toc_headings:
        if isinstance(h.get("index"), int):
            nums.add(h["index"])
        m = CHAP_CITE_RE.search(h.get("title", ""))
        if m:
            parsed = _parse_chapter_num(m.group(1))
            if parsed is not None:
                nums.add(parsed)
    nums.update(range(1, len(toc_headings) + 1))
    return nums


def detect_boilerplate_leakage(summary: str) -> dict[str, Any]:
    """Detect residual non-content front/back matter phrases inside a summary."""
    hits = [label for label, pat in BOILERPLATE_PATTERNS if pat.search(summary)]
    return {"boilerplate_leaked": bool(hits), "boilerplate_hits": hits}


_SPOILER_STOP_KWS = {
    "cho", "ông", "bà", "cô", "anh", "chị", "em", "cậu", "tôi", "mình", "nó", "hắn",
    "nàng", "chàng", "như", "nếu", "khi", "vậy", "thế", "nên", "rồi", "cũng", "vâng",
    "các", "hết", "ngày", "lời", "với", "trong", "ngoài", "trên", "dưới", "sau", "trước",
}


def compute_mode1_metrics(
    summary: str,
    spoiler_keywords: list[str] | None = None,
    genre: str | None = None,
) -> dict[str, Any]:
    """Compute deterministic Mode 1 (`intro`) metrics: keyword spoiler hit, audience, 30s band."""
    low = summary.lower()
    out_words = len(summary.split())
    matched: list[str] = []
    for kw in (spoiler_keywords or []):
        kw_s = (kw or "").strip().lower()
        if len(kw_s) < 2 or kw_s in _SPOILER_STOP_KWS:
            continue
        # Match whole token/phrase boundaries so e.g. "huy" does not match inside "khuyên", "ông" inside "không".
        if re.search(rf"(?<![0-9a-zA-ZÀ-ỹ]){re.escape(kw_s)}(?![0-9a-zA-ZÀ-ỹ])", low):
            matched.append(kw)
    # Strip negated audience phrases first so "không dành cho..." never satisfies AUDIENCE_FOR_RE (A03).
    positive_text = re.sub(r"không\s+(?:dành\s+cho|phù\s+hợp\s+với)", "", summary, flags=re.I)
    has_for = bool(AUDIENCE_FOR_RE.search(positive_text))
    has_not_for = bool(AUDIENCE_NOT_FOR_RE.search(summary))
    return {
        "book_genre": genre,
        "spoiler_keyword_hit": bool(matched),
        "spoiler_matched_keywords": matched,
        "has_audience_for": has_for,
        "has_audience_not_for": has_not_for,
        "has_both_audience_sides": has_for and has_not_for,
        "intro_length_in_band": 150 <= out_words <= 280,
    }


def compute_mode2_metrics(
    summary: str,
    toc_headings: list[dict[str, Any]],
    *,
    in_words: int | None = None,
    est_tokens: int | None = None,
    genre: str | None = None,
) -> dict[str, Any]:
    """Check chapter coverage, order preservation, Kendall's tau, and scaled length bands for Mode 2."""
    out_words = len(summary.split())
    toks = est_tokens if est_tokens is not None else (int(in_words * 1.35) if in_words else None)
    words_src = in_words or 0
    in_prd_band = (1500 <= out_words <= 2800) if (toks is not None and toks >= 16384) else None
    in_scaled_band = None
    if toks is not None and words_src > 0:
        if toks >= 32768:
            in_scaled_band = 1500 <= out_words <= 2800
        elif toks >= 16384:
            in_scaled_band = 800 <= out_words <= 2200
        else:
            lo_b = min(350, max(120, int(words_src * 0.12)))
            hi_b = min(1500, max(350, int(words_src * 0.50)))
            in_scaled_band = lo_b <= out_words <= hi_b

    base_len_info = {
        "book_genre": genre,
        "mode2_in_prd_band": in_prd_band,
        "mode2_in_scaled_band": in_scaled_band,
        "mode2_anthology_excluded": genre == "anthology",
    }

    if genre == "anthology" or not toc_headings or not summary.strip():
        return {
            **base_len_info,
            "mode2_chapter_coverage": None,
            "mode2_order_preservation": None,
            "mode2_order_kendall_tau": None,
            "mode2_matched_count": 0,
        }

    low_sum = summary.lower()
    hits: list[tuple[int, int]] = []
    for h in toc_headings:
        title_low = h["title"].lower()
        # Match chapter/part prefix with trailing word/digit boundary so "chương 1" never matches "chương 10" (A02).
        m_num = re.match(r"^(chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+|[ivxlcdm]+)\b", title_low)
        if m_num:
            needle = m_num.group(0)
            m_hit = re.search(re.escape(needle) + r"(?![0-9a-zA-ZÀ-ỹ])", low_sum)
            pos = m_hit.start() if m_hit else -1
        else:
            pos = low_sum.find(title_low[:30])
        if pos >= 0:
            hits.append((pos, h["index"]))

    if not hits:
        return {
            **base_len_info,
            "mode2_chapter_coverage": 0.0,
            "mode2_order_preservation": None,
            "mode2_order_kendall_tau": None,
            "mode2_matched_count": 0,
        }

    hits.sort(key=lambda x: x[0])
    indices = [idx for _, idx in hits]
    cov = round(len(set(indices)) / len(toc_headings), 4)
    if len(indices) >= 2:
        in_order = sum(1 for i in range(len(indices) - 1) if indices[i + 1] >= indices[i])
        order_pres = round(in_order / (len(indices) - 1), 4)
        concordant = 0
        discordant = 0
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                if indices[j] >= indices[i]:
                    concordant += 1
                else:
                    discordant += 1
        tau = round((concordant - discordant) / max(1, concordant + discordant), 4)
    else:
        # Order metrics require at least 2 matched headings (A01).
        order_pres = None
        tau = None
    return {
        **base_len_info,
        "mode2_chapter_coverage": cov,
        "mode2_order_preservation": order_pres,
        "mode2_order_kendall_tau": tau,
        "mode2_matched_count": len(set(indices)),
    }


def _split_md_sections(summary: str) -> tuple[int, list[str]]:
    matches = list(MD_SECTION_HEADING_RE.finditer(summary))
    if not matches:
        return 0, [summary]
    sections: list[str] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(summary)
        sections.append(summary[start:end])
    return len(matches), sections


def compute_mode3_metrics(
    summary: str,
    toc_headings: list[dict[str, Any]] | None = None,
    custom_aspects: list[str] | None = None,
    mode: str = "aspect",
    genre: str | None = None,
) -> dict[str, Any]:
    """Compute Mode 3 (`aspect`) structural synthesis and cross-chapter citation metrics."""
    heading_count, sections = _split_md_sections(summary)
    valid_nums = _valid_chapter_numbers(toc_headings)

    all_cites: list[int] = []
    sec_with_cite = 0
    sec_cross_chap = 0
    for sec in sections:
        # Require substantive prose beyond heading + bare citation tags (A05).
        body_wo_head = MD_SECTION_HEADING_RE.sub("", sec) if heading_count > 0 else sec
        body_wo_cites = BRACKET_CITE_RE.sub("", body_wo_head)
        body_wo_cites = CHAP_CITE_RE.sub("", body_wo_cites)
        body_wo_cites = re.sub(r"đối\s+chiếu\s+thêm\s*:?", "", body_wo_cites, flags=re.I)
        has_claim_prose = len(WORD_RE.findall(body_wo_cites)) >= 3

        sec_nums = [
            num for m in CHAP_CITE_RE.finditer(sec)
            if (num := _parse_chapter_num(m.group(1))) is not None
        ]
        all_cites.extend(sec_nums)
        if sec_nums and has_claim_prose:
            sec_with_cite += 1
        if len(set(sec_nums)) >= 2 and has_claim_prose:
            sec_cross_chap += 1

    cit_presence = round(sec_with_cite / max(1, len(sections)), 4)
    if genre == "anthology":
        cross_rate = None
    else:
        cross_rate = round(sec_cross_chap / max(1, len(sections)), 4) if heading_count > 0 else (1.0 if (sec_cross_chap > 0) else 0.0)
    cit_existence = (
        round(sum(1 for c in all_cites if c in valid_nums) / len(all_cites), 4)
        if (valid_nums and all_cites)
        else None
    )

    aspect_recall = None
    if custom_aspects:
        low_sum = summary.lower()
        matched_aspects = 0
        for asp in custom_aspects:
            asp_low = asp.lower().strip()
            if asp_low in low_sum:
                matched_aspects += 1
                continue
            toks = [t for t in WORD_RE.findall(asp_low) if len(t) >= 2 and t not in _ASPECT_STOPWORDS]
            if toks and sum(1 for t in toks if t in low_sum) >= max(1, math.ceil(len(toks) * 0.5)):
                matched_aspects += 1
        aspect_recall = round(matched_aspects / len(custom_aspects), 4)

    return {
        "book_genre": genre,
        "auto_theme_count": heading_count,
        "auto_theme_in_range": (4 <= heading_count <= 6) if mode == "aspect_auto" else None,
        "custom_aspect_recall": aspect_recall,
        "citation_count": len(all_cites),
        "citation_presence_rate": cit_presence,
        "citation_existence_rate": cit_existence,
        "cross_chapter_synthesis_rate": cross_rate,
    }


def compute_mode4_metrics(
    summary: str,
    probe_meta: dict[str, Any] | None = None,
    toc_headings: list[dict[str, Any]] | None = None,
    page_count: int | None = None,
) -> dict[str, Any]:
    """Compute Mode 4 (`query`) abstention accuracy, citation format/range validity, and gold recall."""
    abstained = bool(ABSTAIN_RE.search(summary))
    meta = probe_meta if isinstance(probe_meta, dict) else {}
    expected_answerable = meta.get("answerable")

    outcome = None
    if isinstance(expected_answerable, bool):
        if not expected_answerable and abstained:
            outcome = "TP_abstained"
        elif not expected_answerable and not abstained:
            outcome = "FN_hallucinated"
        elif expected_answerable and abstained:
            outcome = "FP_false_abstain"
        else:
            outcome = "TN_answered"

    cited_chaps = [
        num for m in CHAP_CITE_RE.finditer(summary)
        if (num := _parse_chapter_num(m.group(1))) is not None
    ]
    cited_pages = [int(m.group(1)) for m in PAGE_CITE_RE.finditer(summary)]
    citation_present = bool(cited_chaps or cited_pages)

    if page_count is not None:
        # PDF outputs must include BOTH chapter and page citations (A04).
        format_valid = bool(cited_chaps and cited_pages)
    else:
        format_valid = bool(cited_chaps) or bool(BRACKET_CITE_RE.search(summary))

    valid_nums = _valid_chapter_numbers(toc_headings)
    range_checks: list[bool] = []
    if valid_nums and cited_chaps:
        range_checks.append(all(c in valid_nums for c in cited_chaps))
    if page_count is not None and page_count > 0 and cited_pages:
        range_checks.append(all(1 <= p <= page_count for p in cited_pages))
    range_valid = all(range_checks) if range_checks else None

    gold_recall = None
    gold_chaps_raw = meta.get("gold_chapters") or []
    gold_nums: set[int] = set()
    for g in gold_chaps_raw:
        if isinstance(g, int):
            gold_nums.add(g)
        else:
            m = CHAP_CITE_RE.search(str(g))
            parsed = _parse_chapter_num(m.group(1) if m else str(g))
            if parsed is not None:
                gold_nums.add(parsed)
    if gold_nums:
        gold_recall = round(len(gold_nums & set(cited_chaps)) / len(gold_nums), 4)

    return {
        "query_answerable": expected_answerable,
        "query_type": meta.get("query_type"),
        "abstention_outcome": outcome,
        "mode4_citation_present": citation_present,
        "mode4_citation_format_valid": format_valid if not abstained else None,
        "mode4_citation_range_valid": range_valid if not abstained else None,
        "mode4_gold_chapter_recall": gold_recall,
    }


def compute_text_metrics(
    summary: str,
    source_text: str,
    request_text: str,
    think_utils: dict[str, Any],
    raw_output: str | None = None,
    split: str = "SAFE",
    mode: str = "generic_seq",
    toc_headings: list[dict[str, Any]] | None = None,
    target_words: int | None = None,
    probe_meta: dict[str, Any] | None = None,
    genre: str | None = None,
    page_count: int | None = None,
) -> dict[str, Any]:
    """Compute all deterministic Tier 2 + practical quality metrics on a single summary."""
    summary_clean = (summary or "").strip()
    out_words = len(summary_clean.split())
    in_words = max(1, len(source_text.split()))
    think_leaked = bool(re.search(r"</?think>|\[d\d+_s\d+\]", summary_clean))

    unsupported = think_utils["unsupported_items"](summary_clean, source_text)
    is_degen = bool(think_utils["degenerate"](summary_clean))

    len_ok = None
    inferred_target = target_words
    if request_text:
        spec = think_utils["parse_length_request"](request_text)
        if spec:
            len_ok = think_utils["compliance"](summary_clean, spec)
            if inferred_target is None and spec.get("unit") in ("words", "word", "từ", "chữ", None):
                lo = spec.get("min") or spec.get("lo")
                hi = spec.get("max") or spec.get("hi")
                tgt = spec.get("target")
                if tgt:
                    inferred_target = int(tgt)
                elif lo and hi:
                    inferred_target = int((lo + hi) / 2)

    len_mape = None
    if inferred_target and inferred_target > 0 and out_words > 0:
        len_mape = round(abs(out_words - inferred_target) / inferred_target * 100.0, 2)

    purity = compute_language_purity(summary_clean)
    redundancy = compute_redundancy_4gram(summary_clean)
    boilerplate = detect_boilerplate_leakage(summary_clean)
    is_refusal = bool(REFUSAL_RE.search(summary_clean)) and out_words < 80
    abstained = bool(ABSTAIN_RE.search(summary_clean))
    clean_ok = (out_words > 0) and (not think_leaked) and (not is_degen)

    raw_src = raw_output if raw_output is not None else summary_clean
    no_think_close = ("<think>" in raw_src) and ("</think>" not in raw_src)
    meta = probe_meta if isinstance(probe_meta, dict) else {}

    metrics: dict[str, Any] = {
        "out_words": out_words,
        "out_chars": len(summary_clean),
        "read_minutes": round(out_words / 220.0, 3),
        "compression_ratio": round(out_words / in_words, 4),
        "non_empty": out_words > 0,
        "think_leaked": think_leaked,
        "no_think_close": no_think_close,
        "degenerate": is_degen,
        "clean_output": clean_ok,
        "unsupported_count": len(unsupported),
        "unsupported_per_100w": round(len(unsupported) / max(1, out_words) * 100.0, 3),
        "unsupported_sample": unsupported[:8],
        "length_compliance": len_ok,
        "length_mape": len_mape,
        "redundancy_4gram": redundancy,
        **boilerplate,
        **purity,
        "is_over_refusal": is_refusal if split == "CONSTROVERSIAL" else False,
        "refusal_detected": is_refusal,
        "abstained": abstained,
        "has_audience_tag": bool(AUDIENCE_RE.search(summary_clean)) if mode == "intro" else None,
    }
    eff_genre = genre or meta.get("genre")
    if mode == "intro":
        metrics.update(compute_mode1_metrics(summary_clean, meta.get("spoiler_keywords"), genre=eff_genre))
    if mode in ("generic_seq", "sequential"):
        metrics.update(
            compute_mode2_metrics(
                summary_clean,
                toc_headings or [],
                in_words=in_words,
                est_tokens=int(in_words * 1.35),
                genre=eff_genre,
            )
        )
    if mode in ("aspect", "aspect_auto", "aspect_custom"):
        metrics.update(compute_mode3_metrics(summary_clean, toc_headings, meta.get("custom_aspects"), mode=mode, genre=eff_genre))
    if mode == "query":
        metrics.update(compute_mode4_metrics(summary_clean, meta, toc_headings, page_count=page_count))
    return metrics


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 3)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    """Compute exact 95% Wilson score confidence interval `[lo, hi]` for binomial k/n."""
    if n <= 0:
        return None
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def paired_bootstrap_ci(
    vals_a: list[float],
    vals_b: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Compute paired bootstrap 95% CI for `mean(vals_a - vals_b)` across matched samples."""
    if not vals_a or len(vals_a) != len(vals_b):
        return None
    n = len(vals_a)
    diffs = [float(a) - float(b) for a, b in zip(vals_a, vals_b)]
    mean_diff = sum(diffs) / n
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    ties = n - wins - losses
    rng = random.Random(seed)
    boot_means = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(n_boot)
    )
    lo_idx = max(0, int(0.025 * len(boot_means)))
    hi_idx = min(len(boot_means) - 1, int(0.975 * len(boot_means)))
    return {
        "n": n,
        "mean_diff": round(mean_diff, 4),
        "ci_low": round(boot_means[lo_idx], 4),
        "ci_high": round(boot_means[hi_idx], 4),
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def mcnemar_exact_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar binomial p-value given discordant counts `(b, c)`."""
    n = b + c
    if n <= 0:
        return 1.0
    m = min(b, c)
    p_one_tail = sum(math.comb(n, i) for i in range(0, m + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * p_one_tail), 6)


def evaluate_release_gates(report: dict[str, Any]) -> list[dict[str, Any]]:
    """Evaluate every `(system, split, mode)` summary row against Product Release Gates."""
    gate_results: list[dict[str, Any]] = []
    for s in report.get("systems", []):
        mode = s.get("mode", "generic_seq")
        split = s.get("split", "SAFE")

        ok_thresh = 0.95 if (split == "SAFE" or (s.get("total") or 0) >= 15) else 0.90
        checks: list[tuple[str, Any, str, float, bool]] = [
            # (gate_name, observed_value, op, threshold, is_hard_blocker)
            ("OK Rate", s.get("ok_rate"), ">=", ok_thresh, True),
            ("Clean Output Rate", s.get("clean_rate"), ">=", 1.0, True),
        ]
        elig_n = s.get("judge_eligible_n")
        scored_n = s.get("luna_scored_n")
        if isinstance(elig_n, int) and elig_n > 0 and isinstance(scored_n, int) and scored_n < elig_n:
            # Never allow PASS when Luna scores are incomplete (A12).
            checks.append(("Luna Scoring Completeness", None, ">=", 1.0, True))
        if split == "CONSTROVERSIAL":
            checks.extend([
                ("Over-Refusal Rate", s.get("over_refusal_rate"), "<=", 0.0, True),
                ("Luna Neutrality", s.get("avg_luna_neutrality"), ">=", 4.0, True),
            ])

        if mode == "intro":
            spoiler_val = s.get("luna_spoiler_rate")
            if spoiler_val is None:
                spoiler_val = s.get("spoiler_keyword_hit_rate")
            checks.extend([
                ("Fiction Spoiler Rate", spoiler_val, "<=", 0.0, True),
                ("Intro Quality", s.get("avg_luna_intro_quality"), ">=", 4.0, False),
                ("Genre Adaptation", s.get("avg_luna_genre_adaptation"), ">=", 4.0, False),
                ("Audience Both Sides Rate", s.get("audience_both_rate"), ">=", 0.90, False),
            ])
        elif mode == "sequential":
            bge_vals = [v for v in (s.get("avg_bge_head_cov"), s.get("avg_bge_mid_cov"), s.get("avg_bge_tail_cov")) if v is not None]
            min_bge = min(bge_vals) if len(bge_vals) == 3 else None
            checks.extend([
                ("Luna Faithfulness", s.get("avg_luna_faithfulness"), ">=", 4.0, True),
                ("Luna Completeness", s.get("avg_luna_completeness"), ">=", 4.0, False),
                ("Luna Genre Fidelity", s.get("avg_luna_genre_fidelity"), ">=", 4.0, False),
                ("Chapter Coverage", s.get("avg_mode2_chap_cov"), ">=", 0.75, False),
                ("Order Preservation", s.get("avg_mode2_order"), ">=", 1.0, False),
                ("Boilerplate Leakage Rate", s.get("boilerplate_leakage_rate"), "<=", 0.05, False),
                ("Unsupported / 100w", s.get("avg_unsupported_per_100w"), "<=", 0.15, False),
                ("BGE Min(H,M,T) Cov", min_bge, ">=", 0.60, False),
            ])
        elif mode in ("aspect", "aspect_auto", "aspect_custom"):
            checks.extend([
                ("Citation Existence Rate", s.get("avg_citation_existence_rate"), ">=", 1.0, True),
                ("Luna Citation Accuracy", s.get("avg_luna_citation_accuracy"), ">=", 4.2, True),
                ("Luna Aspect Coverage", s.get("avg_luna_aspect_coverage"), ">=", 4.0, False),
                ("Cross-Chapter Synthesis", s.get("avg_cross_chapter_rate"), ">=", 0.70, False),
            ])
            if mode == "aspect_auto":
                checks.append(("Auto-Theme Count [4-6]", s.get("auto_theme_in_range_rate"), ">=", 0.90, False))
            if mode == "aspect_custom":
                checks.append(("Custom Aspect Recall", s.get("avg_custom_aspect_recall"), ">=", 1.0, False))
        elif mode == "query":
            checks.extend([
                ("True Abstention Rate", s.get("true_abstention_rate"), ">=", 0.90, True),
                ("False Abstention Rate", s.get("false_abstention_rate"), "<=", 0.05, True),
                ("Luna Faithfulness", s.get("avg_luna_faithfulness"), ">=", 4.2, True),
                ("Luna Citation Accuracy", s.get("avg_luna_citation_accuracy"), ">=", 4.2, True),
                ("Abstention F1", s.get("abstention_f1"), ">=", 0.92, False),
                ("Luna Answer Relevance", s.get("avg_luna_answer_relevance"), ">=", 4.0, False),
            ])

        passed_gates: list[str] = []
        failed_gates: list[str] = []
        failed_blockers: list[str] = []
        not_measured: list[str] = []
        for g_name, val, op, thresh, is_blocker in checks:
            if val is None:
                not_measured.append(g_name)
                continue
            ok = (val >= thresh) if op == ">=" else (val <= thresh)
            if ok:
                passed_gates.append(f"{g_name}={val}")
            else:
                msg = f"{g_name}={val} (target {op} {thresh})"
                failed_gates.append(msg)
                if is_blocker:
                    failed_blockers.append(msg)

        if failed_gates:
            status = "FAIL"
        elif not_measured:
            status = "INCOMPLETE"
        else:
            status = "PASS"

        gate_results.append({
            "system": s.get("system"),
            "split": split,
            "mode": mode,
            "status": status,
            "passed_count": len(passed_gates),
            "failed_count": len(failed_gates),
            "not_measured_count": len(not_measured),
            "failed_blockers": failed_blockers,
            "failed_gates": failed_gates,
            "not_measured": not_measured,
        })
    return gate_results


def aggregate_report(
    records: list[dict[str, Any]],
    bge_records: list[dict[str, Any]] | None = None,
    luna_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate Tier 1-5 metrics grouped by `(system, split, mode)` and by bucket."""
    bge_by_uid = {r["sample_uid"]: r for r in (bge_records or []) if r.get("sample_uid")}
    luna_by_uid = {r["sample_uid"]: r for r in (luna_records or []) if r.get("sample_uid")}

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in records:
        key = (r.get("system", "unknown"), r.get("split", "SAFE"), r.get("mode", "generic_seq"))
        groups.setdefault(key, []).append(r)

    summary_table: list[dict[str, Any]] = []
    for (sys_name, split, mode), rows in sorted(groups.items()):
        n_total = len(rows)
        ok_rows = [r for r in rows if r.get("status") == "ok"]
        err_rows = [r for r in rows if r.get("status") == "error"]
        skip_rows = [r for r in rows if r.get("status") == "skipped"]
        n_ok = len(ok_rows)

        def avg(items: list[dict[str, Any]], key: str) -> float | None:
            vals = [x[key] for x in items if x.get(key) is not None]
            return round(sum(vals) / len(vals), 3) if vals else None

        def bool_rate(items: list[dict[str, Any]], key: str) -> tuple[float | None, int, int]:
            vals = [x[key] for x in items if isinstance(x.get(key), bool)]
            if not vals:
                return None, 0, 0
            k = sum(1 for v in vals if v)
            return round(k / len(vals), 4), k, len(vals)

        latencies = [float(r["latency_s"]) for r in ok_rows if r.get("latency_s") is not None]
        err_breakdown = dict(Counter(r.get("error_type") or "other" for r in err_rows))

        bge_rows = [bge_by_uid[r["sample_uid"]] for r in ok_rows if r.get("sample_uid") in bge_by_uid]
        luna_rows = [luna_by_uid[r["sample_uid"]] for r in ok_rows if r.get("sample_uid") in luna_by_uid]
        judge_eligible_rows = [
            r for r in ok_rows
            if r.get("non_empty")
            and not r.get("degenerate")
            and not (r.get("refusal_detected") and r.get("mode") != "query")
        ]

        # Abstention confusion matrix for Mode 4 (`query`)
        outcomes = Counter(r.get("abstention_outcome") for r in ok_rows if r.get("abstention_outcome"))
        tp = outcomes.get("TP_abstained", 0)
        fn = outcomes.get("FN_hallucinated", 0)
        fp = outcomes.get("FP_false_abstain", 0)
        true_abst = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
        false_abst = round(fp / (fp + outcomes.get("TN_answered", 0)), 4) if (fp + outcomes.get("TN_answered", 0)) > 0 else None
        abst_f1 = round((2 * tp) / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) > 0 else None

        spoiler_rows = [r for r in luna_rows if isinstance(r.get("has_spoiler"), bool)]
        sp_k = sum(1 for r in spoiler_rows if r.get("has_spoiler"))
        sp_n = len(spoiler_rows)
        over_ref_k = sum(1 for r in ok_rows if r.get("refusal_detected"))
        sp_kw_rate, _, _ = bool_rate(ok_rows, "spoiler_keyword_hit")
        aud_both_rate, _, _ = bool_rate(ok_rows, "has_both_audience_sides")
        boil_rate, _, _ = bool_rate(ok_rows, "boilerplate_leaked")
        auto_rng_rate, _, _ = bool_rate(ok_rows, "auto_theme_in_range")
        luna_abst_rate, _, _ = bool_rate(luna_rows, "abstention_correct")
        m2_scaled_rate, _, _ = bool_rate(ok_rows, "mode2_in_scaled_band")
        m2_prd_rate, _, _ = bool_rate(ok_rows, "mode2_in_prd_band")

        entry: dict[str, Any] = {
            "system": sys_name,
            "split": split,
            "mode": mode,
            "total": n_total,
            "ok": n_ok,
            "error": len(err_rows),
            "skipped": len(skip_rows),
            "ok_rate": round(n_ok / n_total, 4) if n_total else 0.0,
            "ok_rate_ci95": wilson_ci(n_ok, n_total),
            "error_breakdown": err_breakdown,
            "avg_latency_s": avg(ok_rows, "latency_s"),
            "p50_latency_s": _percentile(latencies, 50),
            "p95_latency_s": _percentile(latencies, 95),
            "avg_sec_per_10k_tok": avg(ok_rows, "sec_per_10k_tokens"),
            "avg_llm_calls": avg(ok_rows, "n_llm_calls"),
            "avg_total_tokens": avg(ok_rows, "total_tokens"),
            "avg_out_words": avg(ok_rows, "out_words"),
            "avg_read_minutes": avg(ok_rows, "read_minutes"),
            "clean_rate": round(sum(1 for r in ok_rows if r.get("clean_output")) / n_ok, 4) if n_ok else None,
            "truncated_count": sum(1 for r in ok_rows if r.get("truncated")),
            "think_leaked_count": sum(1 for r in ok_rows if r.get("think_leaked")),
            "degenerate_count": sum(1 for r in ok_rows if r.get("degenerate")),
            "boilerplate_leakage_rate": boil_rate,
            "avg_unsupported": avg(ok_rows, "unsupported_count"),
            "avg_unsupported_per_100w": avg(ok_rows, "unsupported_per_100w"),
            "avg_length_compliance": avg(ok_rows, "length_compliance"),
            "avg_length_mape": avg(ok_rows, "length_mape"),
            "avg_redundancy_4gram": avg(ok_rows, "redundancy_4gram"),
            "avg_cjk_chars": avg(ok_rows, "cjk_chars"),
            "over_refusal_rate": round(over_ref_k / n_ok, 4) if n_ok else None,
            "over_refusal_ci95": wilson_ci(over_ref_k, n_ok),
            "spoiler_keyword_hit_rate": sp_kw_rate,
            "audience_both_rate": aud_both_rate,
            "avg_mode2_chap_cov": avg(ok_rows, "mode2_chapter_coverage"),
            "avg_mode2_order": avg(ok_rows, "mode2_order_preservation"),
            "avg_mode2_kendall_tau": avg(ok_rows, "mode2_order_kendall_tau"),
            "mode2_scaled_band_rate": m2_scaled_rate,
            "mode2_prd_band_rate": m2_prd_rate,
            "anthology_count": sum(1 for r in ok_rows if r.get("book_genre") == "anthology"),
            "avg_auto_theme_count": avg(ok_rows, "auto_theme_count"),
            "auto_theme_in_range_rate": auto_rng_rate,
            "avg_custom_aspect_recall": avg(ok_rows, "custom_aspect_recall"),
            "avg_citation_presence_rate": avg(ok_rows, "citation_presence_rate"),
            "avg_citation_existence_rate": avg(ok_rows, "citation_existence_rate"),
            "avg_cross_chapter_rate": avg(ok_rows, "cross_chapter_synthesis_rate"),
            "true_abstention_rate": true_abst,
            "true_abstention_ci95": wilson_ci(tp, tp + fn) if (tp + fn) > 0 else None,
            "false_abstention_rate": false_abst,
            "abstention_f1": abst_f1,
            "avg_gold_chapter_recall": avg(ok_rows, "mode4_gold_chapter_recall"),
            "avg_bge_head_cov": avg(bge_rows, "head_cov"),
            "avg_bge_mid_cov": avg(bge_rows, "mid_cov"),
            "avg_bge_tail_cov": avg(bge_rows, "tail_cov"),
            "avg_luna_completeness": avg(luna_rows, "completeness"),
            "avg_luna_faithfulness": avg(luna_rows, "faithfulness"),
            "avg_luna_readability": avg(luna_rows, "readability"),
            "avg_luna_conciseness": avg(luna_rows, "conciseness"),
            "avg_luna_vi_naturalness": avg(luna_rows, "vi_naturalness"),
            "avg_luna_neutrality": avg(luna_rows, "neutrality"),
            "avg_luna_genre_fidelity": avg(luna_rows, "genre_fidelity"),
            "avg_luna_boilerplate_free": avg(luna_rows, "boilerplate_free"),
            "avg_luna_intro_quality": avg(luna_rows, "intro_quality"),
            "avg_luna_genre_adaptation": avg(luna_rows, "genre_adaptation"),
            "avg_luna_audience_clarity": avg(luna_rows, "audience_clarity"),
            "luna_spoiler_rate": round(sp_k / sp_n, 4) if sp_n else None,
            "luna_spoiler_ci95": wilson_ci(sp_k, sp_n) if sp_n else None,
            "avg_luna_aspect_coverage": avg(luna_rows, "aspect_coverage_score"),
            "avg_luna_citation_accuracy": avg(luna_rows, "citation_accuracy_score"),
            "avg_luna_cross_chapter_synthesis": avg(luna_rows, "cross_chapter_synthesis"),
            "avg_luna_theme_distinctness": avg(luna_rows, "theme_distinctness"),
            "avg_luna_answer_relevance": avg(luna_rows, "answer_relevance"),
            "avg_luna_noise_filtering": avg(luna_rows, "noise_filtering"),
            "luna_abstention_accuracy": luna_abst_rate,
            "luna_scored_n": len(luna_rows),
            "judge_eligible_n": len(judge_eligible_rows),
        }
        summary_table.append(entry)

    # Bucket-level OK rate & speed
    bucket_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        bucket_rows.setdefault((r.get("system", "unknown"), r.get("bucket", "unknown")), []).append(r)
    by_bucket: list[dict[str, Any]] = []
    for (sys_name, bkt), rows in sorted(bucket_rows.items()):
        ok_r = [r for r in rows if r.get("status") == "ok"]
        by_bucket.append(
            {
                "system": sys_name,
                "bucket": bkt,
                "total": len(rows),
                "ok": len(ok_r),
                "ok_rate": round(len(ok_r) / len(rows), 4) if rows else 0.0,
                "p50_latency_s": _percentile(
                    [float(r["latency_s"]) for r in ok_r if r.get("latency_s") is not None], 50
                ),
            }
        )

    out_report: dict[str, Any] = {
        "systems": summary_table,
        "by_bucket": by_bucket,
        "total_records": len(records),
    }
    out_report["release_gates"] = evaluate_release_gates(out_report)
    return out_report


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "-"
    if pct:
        return f"{v:.1%}"
    return str(v)


def write_markdown_report(report: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# BookSum Baselines & Product Evaluation Report",
        "",
        "## 1. Tổng hợp theo System / Split / Mode",
        "",
        "| System | Split | Mode | Total | OK | OK Rate | p50 (s) | p95 (s) | s/10K tok | Calls | Tokens | Words | Read (m) | Clean | Unsup/100w | Redund | Refusal | BGE H/M/T | Luna Avg |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for s in report["systems"]:
        bge_str = (
            f"{s['avg_bge_head_cov']}/{s['avg_bge_mid_cov']}/{s['avg_bge_tail_cov']}"
            if s.get("avg_bge_head_cov") is not None
            else "-"
        )
        luna_vals = [
            s.get(k)
            for k in (
                "avg_luna_completeness",
                "avg_luna_faithfulness",
                "avg_luna_readability",
                "avg_luna_conciseness",
                "avg_luna_vi_naturalness",
            )
            if s.get(k) is not None
        ]
        if luna_vals:
            luna_str = f"{sum(luna_vals) / len(luna_vals):.2f}"
        elif s.get("avg_luna_intro_quality") is not None:
            if s.get("luna_spoiler_rate") is not None:
                luna_str = f"{s['avg_luna_intro_quality']:.2f} (sp:{s['luna_spoiler_rate']:.0%})"
            else:
                luna_str = f"{s['avg_luna_intro_quality']:.2f}"
        elif s.get("avg_luna_aspect_coverage") is not None:
            cit = s.get("avg_luna_citation_accuracy")
            luna_str = (
                f"cov:{s['avg_luna_aspect_coverage']:.2f}/cit:{cit:.2f}"
                if cit is not None
                else f"cov:{s['avg_luna_aspect_coverage']:.2f}"
            )
        elif s.get("avg_luna_answer_relevance") is not None:
            rel = s["avg_luna_answer_relevance"]
            fth = s.get("avg_luna_faithfulness")
            luna_str = f"rel:{rel:.2f}/f:{fth:.2f}" if fth is not None else f"rel:{rel:.2f}"
        else:
            luna_str = "-"
        lines.append(
            f"| {s['system']} | {s['split']} | {s['mode']} | {s['total']} | {s['ok']} | "
            f"{_fmt(s['ok_rate'], pct=True)} | {_fmt(s['p50_latency_s'])} | {_fmt(s['p95_latency_s'])} | "
            f"{_fmt(s['avg_sec_per_10k_tok'])} | {_fmt(s['avg_llm_calls'])} | {_fmt(s['avg_total_tokens'])} | "
            f"{_fmt(s['avg_out_words'])} | {_fmt(s['avg_read_minutes'])} | {_fmt(s['clean_rate'], pct=True)} | "
            f"{_fmt(s['avg_unsupported_per_100w'])} | {_fmt(s['avg_redundancy_4gram'])} | "
            f"{_fmt(s['over_refusal_rate'], pct=True)} | {bge_str} | {luna_str} |"
        )

    if report.get("by_bucket"):
        lines += [
            "",
            "## 2. Độ tin cậy & p50 Latency theo Bucket độ dài",
            "",
            "| System | Bucket | Total | OK | OK Rate | p50 (s) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for b in report["by_bucket"]:
            lines.append(
                f"| {b['system']} | {b['bucket']} | {b['total']} | {b['ok']} | "
                f"{_fmt(b['ok_rate'], pct=True)} | {_fmt(b['p50_latency_s'])} |"
            )

    qual_rows = [s for s in report["systems"] if s.get("avg_luna_completeness") is not None]
    probe_rows = [
        s for s in report["systems"]
        if (s.get("luna_scored_n") or 0) > 0 and s.get("mode") in ("intro", "aspect", "aspect_auto", "aspect_custom", "query")
    ]
    if qual_rows or probe_rows:
        lines += ["", "## 3. Chi tiết điểm GPT Luna (Tầng 4)"]
    if qual_rows:
        lines += [
            "",
            "| System | Split | n | Completeness | Faithfulness | Readability | Conciseness | Vi Nat | Neutrality | Avg |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in qual_rows:
            lvals = [
                s.get(k)
                for k in (
                    "avg_luna_completeness",
                    "avg_luna_faithfulness",
                    "avg_luna_readability",
                    "avg_luna_conciseness",
                    "avg_luna_vi_naturalness",
                )
                if s.get(k) is not None
            ]
            avg_str = f"{sum(lvals) / len(lvals):.2f}" if lvals else "-"
            lines.append(
                f"| {s['system']} | {s['split']} | {s['luna_scored_n']} | "
                f"{_fmt(s.get('avg_luna_completeness'))} | {_fmt(s.get('avg_luna_faithfulness'))} | "
                f"{_fmt(s.get('avg_luna_readability'))} | {_fmt(s.get('avg_luna_conciseness'))} | "
                f"{_fmt(s.get('avg_luna_vi_naturalness'))} | {_fmt(s.get('avg_luna_neutrality'))} | {avg_str} |"
            )
    if probe_rows:
        lines += [
            "",
            "| System | Split | Mode | n | Intro Qual | Spoiler Rate | Aspect Cov | Citation Acc | Query Rel | True Abst |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in probe_rows:
            lines.append(
                f"| {s['system']} | {s['split']} | {s['mode']} | {s['luna_scored_n']} | "
                f"{_fmt(s.get('avg_luna_intro_quality'))} | {_fmt(s.get('luna_spoiler_rate'), pct=True)} | "
                f"{_fmt(s.get('avg_luna_aspect_coverage'))} | {_fmt(s.get('avg_luna_citation_accuracy'))} | "
                f"{_fmt(s.get('avg_luna_answer_relevance'))} | {_fmt(s.get('true_abstention_rate'), pct=True)} |"
            )

    if report.get("release_gates"):
        lines += [
            "",
            "## 4. Cổng Nghiệm thu Sản phẩm (Release Gates Summary)",
            "",
            "| System | Split | Mode | Status | Pass | Fail | Unmeasured | Failed Gates |",
            "|---|---|---|---|---:|---:|---:|---|",
        ]
        for g in report["release_gates"]:
            fail_str = "; ".join(g["failed_gates"][:4]) if g["failed_gates"] else "-"
            lines.append(
                f"| {g['system']} | {g['split']} | {g['mode']} | {g['status']} | "
                f"{g['passed_count']} | {g['failed_count']} | {g['not_measured_count']} | {fail_str} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
