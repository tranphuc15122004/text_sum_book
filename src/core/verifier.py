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
    out = client.generate_structured(sys_p, user_p, max_tokens=256, temperature=0.0, stage="verify_conclusion", call_logs=call_logs)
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
    retry_triggers = {"not_truncated", "clean", "not_degenerate", "nonempty", "boilerplate_free"}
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
