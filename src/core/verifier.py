"""Lightweight Deterministic & Binary Claim Verification replacing heavy nested JSON Checker."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

from src.core.think_protocol import length_compliance

if TYPE_CHECKING:
    from src.core.vllm_adapter import DualProtocolVLLMClient

BOILERPLATE_PATTERNS = [
    ("lời cảm ơn", re.compile(r"\blời\s+cảm\s+ơn\b", re.I)),
    ("nhà xuất bản", re.compile(r"\bnhà\s+xuất\s+bản\b", re.I)),
    ("bản quyền", re.compile(r"\bbản\s+quyền\s+(?:thuộc|©)", re.I)),
    ("isbn", re.compile(r"\bisbn\b", re.I)),
    ("tải ebook", re.compile(r"(?:tải\s+ebook|chia\s+sẻ\s+ebook|sachvui|tve-4u|dtv-ebook)", re.I)),
]

_CHAP_CITE_RE = re.compile(
    r"\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+)\b",
    re.I,
)
_PAGE_CITE_RE = re.compile(r"(?:\btr\.|\btrang\b|\bp\.)\s*(\d+)", re.I)
_NUM_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")
_ACRONYM_RE = re.compile(r"\b[A-ZĐ]{2,6}\b")
_COMMON_ACRONYMS = {"AI", "API", "PDF", "TXT", "CEO", "KPI", "GDP", "USD", "VND", "DNA", "OKR", "IT", "HR"}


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
    return False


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
        if acr in _COMMON_ACRONYMS:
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
        valid_chaps = {int(h["index"]) for h in toc_headings if isinstance(h.get("index"), int)}
        valid_chaps.update(range(1, len(toc_headings) + 1))
        cited = [int(m.group(1)) for m in _CHAP_CITE_RE.finditer(text)]
        bad_chaps = [c for c in cited if c not in valid_chaps]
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
) -> tuple[bool, str]:
    """Single-turn binary claim check (`SUPPORTED` / `UNSUPPORTED`) on summary conclusion."""
    sys_p = (
        "Bạn là chuyên gia đối chiếu tính trung thực. Chỉ dựa vào [NGUỒN CUỐI SÁCH], "
        "hãy kiểm tra xem phần kết luận trong [BẢN TÓM TẮT] có bịa đặt hoặc đảo ngược ý tác giả không. "
        "Trả lời bắt buộc bằng dòng đầu tiên là `SUPPORTED` hoặc `UNSUPPORTED`, kèm 1 câu giải thích ngắn."
    )
    user_p = f"[NGUỒN CUỐI SÁCH]\n{source_tail[:3000]}\n\n[BẢN TÓM TẮT]\n{summary_tail[-1800:]}"
    out = client.generate_structured(sys_p, user_p, max_tokens=256, temperature=0.0, stage="verify_conclusion", call_logs=call_logs)
    resp_text = out["text"].strip()
    is_supported = not resp_text.upper().startswith("UNSUPPORTED") and ("UNSUPPORTED" not in resp_text.splitlines()[0].upper() if resp_text else True)
    return is_supported, resp_text


def call_with_retry(
    generate_fn: Callable[[float, int], dict[str, Any]],
    verify_fn: Callable[[dict[str, Any]], VerificationResult],
    *,
    base_temperature: float = 0.0,
    base_max_tokens: int = 2048,
    max_attempts: int = 2,
    retry_temperature: float = 0.7,
    grow_factor: float = 1.5,
) -> tuple[dict[str, Any], VerificationResult]:
    """Generate and retry selectively on truncation/artifacts/degeneracy/boilerplate failures."""
    best_res: dict[str, Any] = {}
    best_ver = VerificationResult(passed=False, failed_checks=["uninitialized"])
    temp = base_temperature
    mtoks = base_max_tokens
    retry_triggers = {"not_truncated", "clean", "not_degenerate", "nonempty", "boilerplate_free"}

    for attempt in range(max(1, max_attempts)):
        res = generate_fn(temp, mtoks)
        ver = verify_fn(res)
        best_res, best_ver = res, ver
        if ver.passed or not (set(ver.failed_checks) & retry_triggers):
            break
        temp = retry_temperature
        if "not_truncated" in ver.failed_checks:
            mtoks = int(mtoks * grow_factor)

    return best_res, best_ver
