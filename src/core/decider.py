"""Selective System One Decider client (`/v1/systemone`) — zero external dependencies.

Mirrors the exact request/response schema and `faithful_sent` question contract from
`baselines/summ_infer/summ_agent/decide.py` (`VERSION = "summ-decide-1"`). All network,
timeout, or malformed-response errors gracefully return `None` so callers fall back cleanly.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any

VERSION = "summ-decide-1"

FAITHFUL_SENT_QUESTION: dict[str, str] = {
    "type": "noul",
    "instructions": (
        "Câu tóm tắt chỉ nêu thông tin có trong các câu nguồn và đúng với chúng: không thêm ý, không đổi "
        "số liệu, tên riêng, thời gian, chủ thể, quan hệ hay mức độ khẳng định/phủ định."
    ),
}

_SENT_RE = re.compile(r"(?<=[.!?…])\s+(?=[\"“(\[]?[A-ZÀ-Ỹ0-9Đ])")
_WORD_RE = re.compile(r"\w+", re.U)
_CHAP_CITE_STRIP_RE = re.compile(
    r"\s*\[(?:chương|phần|hồi|quyển|tập|chapter|part)\s+[^\]]{1,40}\]",
    re.I,
)
_MD_HEAD_RE = re.compile(r"^\s*#{1,4}\s+(.+?)\s*$")
_HEAD_NUM_RE = re.compile(r"\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+)\b", re.I)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")


def _toks(text: str) -> list[str]:
    return _WORD_RE.findall(_nfc(text).lower())


def split_check_sentences(text: str) -> list[str]:
    """Split Vietnamese prose into sentences, skipping horizontal rules and pure headings."""
    out: list[str] = []
    for para in re.split(r"\n+", _nfc(text)):
        para = para.strip()
        if not para or set(para) <= set("-_=*.# "):
            continue
        if re.match(r"^(\*\*|#+\s)", para) and len(para) < 120:
            if para.startswith("#") or para.rstrip("*").isupper():
                continue
        if para.startswith("*") and para.endswith("*") and ("nguồn đối chiếu" in para.lower() or "đối chiếu thêm" in para.lower()):
            continue
        para = re.sub(r"^(?:[-*+•]\s+|\d+[.)]\s+)", "", para).strip(" \t*")
        for sent in _SENT_RE.split(para):
            s = sent.strip()
            if s:
                out.append(s)
    return out


def unwrap_lines(text: str) -> str:
    """Rejoin hard-wrapped PDF/print lines while preserving headings and list markers."""
    def _is_heading(line: str) -> bool:
        x = line.strip()
        letters = [c for c in x if c.isalpha()]
        return bool(re.match(r"(?:Chương|Mục|Phần)\s+[\dIVXLC]+\b|Điều\s+\d+[a-zđ]?\.", x)) or (
            len(letters) >= 4 and all(not c.islower() for c in letters)
        )

    lines = _nfc(text).split("\n")
    body = [x.strip() for x in lines if len(x.strip()) >= 20]
    wrapped = len(body) >= 10 and sum(not re.search(r"[.!?…:;\"”)\]]$", x) for x in body) / len(body) >= 0.4
    out: list[str] = []
    for ln in lines:
        t = ln.strip()
        if re.fullmatch(r"\d{1,4}", t):
            continue
        prev = out[-1].strip() if out else ""
        cont = t[:1].islower() or bool(re.match(r"\d+(?:[/,]\d|\s+[a-zà-ỹđ])", t)) or wrapped
        if (
            prev
            and t
            and cont
            and not re.search(r"[.!?…:;\"”)\]]$", prev)
            and not _is_heading(prev)
            and not _is_heading(t)
            and not re.match(r"(?:\d+[.)]|[a-zđ][)]|[-*+•])\s", t)
            and not re.match(r"[(\[]", t)
        ):
            out[-1] = out[-1].rstrip() + " " + t
        else:
            out.append(ln)
    return "\n".join(out)


def support_sentences(
    sentence: str,
    source_sents: list[str],
    *,
    k: int = 3,
    max_chars: int = 1600,
) -> list[str]:
    """Greedy coverage-based evidence sentence selection (numbers weighted 3x, preserves source order)."""
    q = _toks(sentence)
    if not q or not source_sents:
        return []
    qs, qb = set(q), set(zip(q, q[1:]))
    toks = [_toks(x) for x in source_sents]
    weight: dict[Any, float] = {u: (3.0 if any(ch.isdigit() for ch in u) else 1.0) for u in qs}
    weight.update({b: 1.0 for b in qb})
    need = dict(weight)
    total = sum(weight.values()) or 1.0

    def _gain(idx: int) -> float:
        t = toks[idx]
        return sum(need.get(x, 0.0) for x in set(t) | set(zip(t, t[1:])))

    def _take(idx: int) -> None:
        t = toks[idx]
        for x in set(t) | set(zip(t, t[1:])):
            need.pop(x, None)

    chosen: list[int] = []
    while len(chosen) < k:
        best = max(
            (i for i in range(len(toks)) if toks[i] and i not in chosen),
            key=lambda i: (_gain(i), -len(source_sents[i])),
            default=None,
        )
        if best is None:
            break
        g = _gain(best)
        if g <= 0 or (chosen and (g < 1.5 or g / total < 0.05)):
            break
        chosen.append(best)
        _take(best)

    picked: list[int] = []
    used = 0
    for i in chosen:
        if used + len(source_sents[i]) > max_chars and picked:
            continue
        picked.append(i)
        used += len(source_sents[i])
    return [source_sents[i] for i in sorted(picked)]


def strip_inline_citations(sentence: str) -> str:
    """Remove `[Chương X]` / `[Chương X, tr. Y]` labels before NLI check (mirrors `decide.py:claim_of`)."""
    cleaned = _CHAP_CITE_STRIP_RE.sub("", _nfc(sentence).replace("**", "")).strip()
    return cleaned if len(_toks(cleaned)) >= 3 else _nfc(sentence).replace("**", "").strip()


class BookSumDecider:
    """Thread-safe HTTP client for `jev_decide` `/v1/systemone` endpoint."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        timeout: float = 10.0,
        max_parallel: int = 16,
    ) -> None:
        raw_url = (url if url is not None else os.getenv("SUMM_DECIDER_URL", "")).strip()
        if raw_url and not raw_url.rstrip("/").endswith("/v1/systemone"):
            raw_url = raw_url.rstrip("/") + "/v1/systemone"
        self.url: str | None = raw_url or None
        self.api_key = api_key if api_key is not None else os.getenv("SUMM_DECIDER_KEY")
        self.timeout = float(timeout)
        self._sem = threading.BoundedSemaphore(max(1, max_parallel))
        self.stats = {"calls": 0, "errors": 0, "seconds": 0.0}
        self._stats_lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def ask(self, state: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any] | None:
        if not self.url:
            return None
        body = {"state": state, "questions": questions}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.url,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        with self._sem:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                    answers = payload.get("answers") or {}
            except (urllib.error.URLError, OSError, ValueError, TimeoutError):
                with self._stats_lock:
                    self.stats["errors"] += 1
                    self.stats["calls"] += 1
                    self.stats["seconds"] += time.perf_counter() - t0
                return None
            with self._stats_lock:
                self.stats["calls"] += 1
                self.stats["seconds"] += time.perf_counter() - t0
        return answers if all(q in answers for q in questions) else None

    def ask_many(self, items: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any] | None]:
        if not items:
            return []
        if len(items) == 1:
            return [self.ask(*items[0])]
        with ThreadPoolExecutor(max_workers=min(16, len(items))) as pool:
            return list(pool.map(lambda it: self.ask(*it), items))

    def faithful_check_scoped(
        self,
        summary: str,
        *,
        section_sources: dict[int, str] | None = None,
        chapter_titles: dict[int, str] | None = None,
        default_source: str = "",
        threshold: float = 0.5,
        k: int = 3,
        max_sentences: int = 120,
    ) -> dict[str, Any] | None:
        """Check sentence-level faithfulness across Head/Mid/Tail, mapping headings by printed number + title."""
        if not self.enabled or not (summary or "").strip():
            return None

        src_sent_cache: dict[int | None, list[str]] = {}
        # Build lookup from printed chapter number (`Chương N`) and normalized title -> real chapter_id
        printed_to_cid: dict[int, int] = {}
        norm_title_to_cid: dict[str, int] = {}
        if chapter_titles:
            for cid, title in chapter_titles.items():
                t_norm = re.sub(r"\s+", " ", _nfc(title).strip().lower())
                if t_norm:
                    norm_title_to_cid[t_norm] = cid
                m_t = _HEAD_NUM_RE.search(title or "")
                if m_t:
                    printed_to_cid[int(m_t.group(1))] = cid

        def _resolve_heading_cid(heading_text: str) -> int | None:
            if not section_sources:
                return None
            h_norm = re.sub(r"\s+", " ", _nfc(heading_text).strip().lower())
            if h_norm in norm_title_to_cid:
                return norm_title_to_cid[h_norm]
            for t_norm, cid in norm_title_to_cid.items():
                if len(t_norm) >= 6 and (t_norm in h_norm or h_norm in t_norm):
                    return cid
            m_num = _HEAD_NUM_RE.search(heading_text)
            if m_num:
                num = int(m_num.group(1))
                if num in printed_to_cid:
                    return printed_to_cid[num]
                if not chapter_titles and num in section_sources:
                    return num
            return None

        def _get_pool(chap_id: int | None) -> list[str]:
            if chap_id in src_sent_cache:
                return src_sent_cache[chap_id]
            raw = (section_sources or {}).get(chap_id, "") if chap_id is not None else default_source
            sents = split_check_sentences(unwrap_lines(raw)) if raw else []
            src_sent_cache[chap_id] = sents
            return sents

        default_pool = _get_pool(None)
        cur_cid: int | None = None
        all_jobs: list[tuple[str, str, list[str], int | None]] = []
        unmatched: list[dict[str, Any]] = []

        for line in _nfc(summary).splitlines():
            mh = _MD_HEAD_RE.match(line)
            if mh:
                cur_cid = _resolve_heading_cid(mh.group(1))
                continue
            for raw_sent in split_check_sentences(line):
                if len(_toks(raw_sent)) < 4:
                    continue
                claim = strip_inline_citations(raw_sent)
                pool = _get_pool(cur_cid) if (cur_cid is not None and section_sources) else default_pool
                if not pool:
                    pool = default_pool
                sup = support_sentences(claim, pool, k=k)
                if cur_cid is not None and not sup and default_pool:
                    sup = support_sentences(claim, default_pool, k=k)
                if not sup:
                    unmatched.append({"sentence": raw_sent, "claim": claim, "chapter_id": cur_cid})
                    continue
                all_jobs.append((raw_sent, claim, sup, cur_cid))

        if not all_jobs:
            if unmatched:
                return {
                    "min": 0.0,
                    "mean": 0.0,
                    "n": 0,
                    "n_errors": 0,
                    "low": [],
                    "unmatched": unmatched[:20],
                }
            return None

        # Stratified Head / Middle / Tail sampling if summary exceeds max_sentences
        if len(all_jobs) > max_sentences and max_sentences > 0:
            step = len(all_jobs) / max_sentences
            picked_idxs = sorted({min(len(all_jobs) - 1, int(i * step)) for i in range(max_sentences)})
            if (len(all_jobs) - 1) not in picked_idxs:
                picked_idxs[-1] = len(all_jobs) - 1
            jobs = [all_jobs[i] for i in picked_idxs]
        else:
            jobs = all_jobs

        q = {"faithful_sent": FAITHFUL_SENT_QUESTION}
        req_items = [({"câu nguồn": [_nfc(s) for s in sup], "câu tóm tắt": _nfc(claim)}, q) for _, claim, sup, _ in jobs]
        answers = self.ask_many(req_items)
        probs: list[float] = []
        low: list[dict[str, Any]] = []
        n_errors = 0
        for (raw_sent, claim, sup, cid), ans in zip(jobs, answers):
            if not ans or "faithful_sent" not in ans:
                n_errors += 1
                continue
            p = float((ans["faithful_sent"] or {}).get("noul", 0.0))
            probs.append(p)
            if p < threshold:
                low.append(
                    {
                        "sentence": raw_sent,
                        "claim": claim,
                        "p_true": round(p, 4),
                        "chapter_id": cid,
                        "support": sup,
                    }
                )

        if not probs or (n_errors / max(1, len(jobs))) > 0.30:
            return None

        return {
            "min": round(min(probs), 4),
            "mean": round(sum(probs) / len(probs), 4),
            "n": len(probs),
            "n_errors": n_errors,
            "low": low,
            "unmatched": unmatched[:20],
        }
