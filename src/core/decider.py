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

SCORE_1_5 = ["1 - rất kém", "2 - kém", "3 - trung bình", "4 - tốt", "5 - rất tốt"]

FAITHFUL_SENT_QUESTION: dict[str, str] = {
    "type": "noul",
    "instructions": (
        "Câu tóm tắt chỉ nêu thông tin có trong các câu nguồn và đúng với chúng: không thêm ý, không đổi "
        "số liệu, tên riêng, thời gian, chủ thể, quan hệ hay mức độ khẳng định/phủ định."
    ),
}

# Exact Vietnamese schema matching `baselines/summ_infer/summ_agent/decide.py` (`VERSION = "summ-decide-1"`)
JUDGE_QUESTIONS: dict[str, dict[str, Any]] = {
    "coverage": {
        "type": "score",
        "instructions": (
            "Mức đầy đủ: bản tóm tắt nêu đủ các ý chính của văn bản nguồn "
            "(đối chiếu bản tham chiếu nếu có)."
        ),
        "criteria": SCORE_1_5,
    },
    "faithfulness": {
        "type": "score",
        "instructions": (
            "Mức trung thực: mọi thông tin đều đúng với văn bản nguồn, không "
            "bịa, không sai số liệu, tên riêng."
        ),
        "criteria": SCORE_1_5,
    },
    "fluency": {
        "type": "score",
        "instructions": "Mức tự nhiên: tiếng Việt mạch lạc, không lặp.",
        "criteria": SCORE_1_5,
    },
}

_SENT_RE = re.compile(r"(?<=[.!?…])\s+(?=[\"“(\[]?[A-ZÀ-Ỹ0-9Đ])")
_WORD_RE = re.compile(r"\w+", re.U)
_CHAP_CITE_STRIP_RE = re.compile(
    r"\s*\[\s*(?:"
    r"S\d+(?:\s*[,;]\s*S\d+)*"
    r"|(?:chương|phần|hồi|quyển|tập|chapter|part)\s+[^\]]{1,40}"
    r"|(?:đầu|giữa|cuối)\s+sách(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|(?:phần\s+)?mở\s+đầu(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|lời\s+(?:mở\s+đầu|nói\s+đầu|tựa|tác\s+giả|giới\s+thiệu|kết)(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|kết\s+luận(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|mục\s+lục(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|bản\s+quyền(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|phụ\s+lục[^\]]{0,36}"
    r")\s*\]",
    re.I,
)
_ALL_CITE_BRACKET_RE = re.compile(
    r"\s*\[\s*(?:"
    r"S\d+(?:\s*[,;]\s*S\d+)*"
    r"|(?:chương|phần|hồi|quyển|tập|chapter|part)\s*(?:\d+|[ivxlcdm]+)(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|(?:đầu|giữa|cuối)\s+sách(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|(?:phần\s+)?mở\s+đầu(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|lời\s+(?:mở\s+đầu|nói\s+đầu|tựa|tác\s+giả|giới\s+thiệu|kết)(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|kết\s+luận(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|mục\s+lục(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|bản\s+quyền(?:\s*,\s*(?:tr\.|trang)\s*\d+)?"
    r"|phụ\s+lục[^\]]{0,36}"
    r")\s*\]",
    re.I,
)
_PROPER_OR_NUM_RE = re.compile(r"\b(?:[A-ZÀ-ỸĐ][a-zà-ỹđ]+(?:\s+[A-ZÀ-ỸĐ][a-zà-ỹđ]+)*|\d{2,4}(?:[.,]\d+)?)\b")
_MD_HEAD_RE = re.compile(r"^\s*#{1,4}\s+(.+?)\s*$")
_HEAD_NUM_RE = re.compile(r"\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+)\b", re.I)


def _cap_text(text: str, n: int) -> str:
    t = _nfc(text)
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " …"


def score_level(ans: dict[str, Any] | None) -> float | None:
    """Convert `jev-8b-r2` score output (expected index `0..4`) to `1..5` scale."""
    if not ans:
        return None
    try:
        return 1.0 + float(ans.get("score", 0.0))
    except (TypeError, ValueError):
        return None


def split_claims(sentence: str) -> list[str]:
    """Split semicolon-enumerated sentences (`>= 3` clauses) into atomic claims (mirrors `decide.py:claims_of`)."""
    c = strip_inline_citations(sentence)
    parts = [x.strip() for x in re.split(r";\s+", c) if x.strip()]
    if len(parts) < 3:
        return [c]
    lead, first = "", parts[0]
    if ":" in first:
        lead, first = [x.strip() for x in first.split(":", 1)]
    items = [first] + parts[1:]
    out = [(f"{lead}: {it}" if lead else it).rstrip(".") + "." for it in items if len(_toks(it)) >= 3]
    return out or [c]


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
    k: int = 5,
    max_chars: int = 2000,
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
    """Remove `[S1]`, `[S1, S2]`, `[Chương X]`, `[Đầu sách]`, `[Phần mở đầu]` labels before NLI check."""
    raw = _nfc(sentence).replace("**", "")
    cleaned = _CHAP_CITE_STRIP_RE.sub("", raw)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned if len(_toks(cleaned)) >= 3 else raw.strip()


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
        self._http_lock = threading.Lock()
        self._http_client: Any = None
        self._max_parallel = max(1, max_parallel)

    def _get_http_client(self) -> Any:
        if self._http_client is not None:
            return self._http_client
        with self._http_lock:
            if self._http_client is not None:
                return self._http_client
            try:
                import httpx  # type: ignore

                limits = httpx.Limits(
                    max_connections=self._max_parallel * 2,
                    max_keepalive_connections=self._max_parallel,
                )
                self._http_client = httpx.Client(
                    timeout=httpx.Timeout(self.timeout, connect=5.0),
                    limits=limits,
                )
            except ImportError:
                self._http_client = False
            return self._http_client

    def close(self) -> None:
        with self._http_lock:
            client = self._http_client
            self._http_client = None
        if client and client is not False:
            try:
                client.close()
            except Exception:
                pass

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
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        http_client = self._get_http_client()
        t0 = time.perf_counter()
        with self._sem:
            try:
                if http_client and http_client is not False:
                    r = http_client.post(self.url, content=encoded, headers=headers)
                    if r.status_code >= 400:
                        raise OSError(f"HTTP {r.status_code}")
                    payload = r.json()
                    answers = payload.get("answers") or {}
                else:
                    req = urllib.request.Request(
                        self.url,
                        data=encoded,
                        headers=headers,
                        method="POST",
                    )
                    with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                        payload = json.loads(resp.read().decode("utf-8"))
                        answers = payload.get("answers") or {}
            except Exception:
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

    def _build_judge_state(
        self,
        source: str,
        summary: str,
        *,
        style: str | None = None,
        note: str | None = None,
        max_source: int = 12000,
    ) -> dict[str, str]:
        st: dict[str, str] = {"văn bản nguồn": _cap_text(source, max_source)}
        if style:
            st["văn phong yêu cầu"] = _nfc(style)
        if note:
            st["ghi chú"] = _nfc(note).strip()
        st["bản tóm tắt"] = _cap_text(summary, 6000)
        return st

    @staticmethod
    def _parse_judge_answers(ans: dict[str, Any] | None) -> dict[str, Any] | None:
        if not ans:
            return None
        cov = score_level(ans.get("coverage"))
        faith = score_level(ans.get("faithfulness"))
        flu = score_level(ans.get("fluency"))
        if cov is None or faith is None or flu is None:
            return None
        return {
            "coverage": round(cov, 3),
            "faithfulness": round(faith, 3),
            "fluency": round(flu, 3),
            "mean": round((cov + faith + flu) / 3.0, 3),
            "core_mean": round((cov + faith) / 2.0, 3),
        }

    def judge_summary(
        self,
        source: str,
        summary: str,
        *,
        style: str | None = None,
        note: str | None = None,
        max_source: int = 12000,
    ) -> dict[str, Any] | None:
        """Score summary quality (1..5 scale) via trained `jev-8b-r2` `coverage`/`faithfulness`/`fluency`."""
        if not self.enabled or not (source or "").strip() or not (summary or "").strip():
            return None
        st = self._build_judge_state(source, summary, style=style, note=note, max_source=max_source)
        return self._parse_judge_answers(self.ask(st, JUDGE_QUESTIONS))

    def judge_pair(
        self,
        source: str,
        cand_a: str,
        cand_b: str,
        *,
        max_source: int = 12000,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Score two candidate summaries against the same source in a single parallel batch."""
        if not self.enabled or not (source or "").strip():
            return None, None
        st_a = self._build_judge_state(source, cand_a, max_source=max_source)
        st_b = self._build_judge_state(source, cand_b, max_source=max_source)
        outs = self.ask_many([(st_a, JUDGE_QUESTIONS), (st_b, JUDGE_QUESTIONS)])
        if len(outs) < 2:
            return None, None
        return self._parse_judge_answers(outs[0]), self._parse_judge_answers(outs[1])

    def faithful_check_scoped(
        self,
        summary: str,
        *,
        section_sources: dict[int, str] | None = None,
        chapter_titles: dict[int, str] | None = None,
        default_source: str = "",
        threshold: float = 0.5,
        k: int = 5,
        max_sentences: int = 48,
        prioritize_high_risk: bool = True,
    ) -> dict[str, Any] | None:
        """Check sentence-level faithfulness across Head/Mid/Tail with full-book flat fallback.

        Unlike v3.9 (which fell back to only the final 12K chars on flat books), unresolved or
        chapterless sentences search across ALL `section_sources` by fast lexical pre-filtering.
        """
        if not self.enabled or not (summary or "").strip():
            return None

        src_sent_cache: dict[int | None, list[str]] = {}
        sec_tok_cache: dict[int, set[str]] = {}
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

        def _get_sec_toks(chap_id: int) -> set[str]:
            if chap_id not in sec_tok_cache:
                raw = (section_sources or {}).get(chap_id, "")
                sec_tok_cache[chap_id] = {t for t in _toks(raw) if len(t) >= 3}
            return sec_tok_cache[chap_id]

        def _best_global_support(claim: str) -> tuple[list[str], int | None]:
            if section_sources:
                c_toks = {t for t in _toks(claim) if len(t) >= 3}
                ranked_cids = sorted(
                    section_sources.keys(),
                    key=lambda cid: -len(c_toks & _get_sec_toks(cid)),
                )[:2]
                best_sup: list[str] = []
                best_cid: int | None = None
                cand_sents: list[str] = []
                for cid in ranked_cids:
                    if not (c_toks & _get_sec_toks(cid)):
                        continue
                    pool_c = _get_pool(cid)
                    if pool_c:
                        cand_sents.extend(pool_c)
                        if best_cid is None:
                            best_cid = cid
                if cand_sents:
                    best_sup = support_sentences(claim, cand_sents, k=k)
                    if best_sup:
                        return best_sup, best_cid
            if default_pool:
                return support_sentences(claim, default_pool, k=k), None
            return [], None

        def _risk_score(sent: str, idx: int, total: int) -> float:
            sc = 0.0
            if re.search(r"\b\d{2,4}(?:[.,]\d+)?%?\b", sent):
                sc += 3.0
            if re.search(r"\b[A-ZÀ-ỸĐ][a-zà-ỹđ]+\s+[A-ZÀ-ỸĐ][a-zà-ỹđ]+", sent):
                sc += 2.0
            if idx >= max(0, total - 3):
                sc += 2.0
            if idx < 2:
                sc += 1.0
            return sc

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
                for claim in split_claims(raw_sent):
                    sup: list[str] = []
                    resolved_cid = cur_cid
                    if cur_cid is not None and section_sources:
                        pool = _get_pool(cur_cid)
                        sup = support_sentences(claim, pool, k=k) if pool else []
                    if not sup:
                        sup, g_cid = _best_global_support(claim)
                        if resolved_cid is None:
                            resolved_cid = g_cid
                    if not sup:
                        unmatched.append({"sentence": raw_sent, "claim": claim, "chapter_id": resolved_cid})
                        continue
                    all_jobs.append((raw_sent, claim, sup, resolved_cid))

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

        # Prioritize high-risk sentences (numbers/years/entities/conclusion) with stratified H/M/T fill
        if len(all_jobs) > max_sentences and max_sentences > 0:
            if prioritize_high_risk:
                total_j = len(all_jobs)
                scored_idx = sorted(
                    range(total_j),
                    key=lambda i: (-_risk_score(all_jobs[i][0], i, total_j), i),
                )
                risk_take = max(1, int(max_sentences * 0.65))
                picked_set = set(scored_idx[:risk_take])
                rem = max_sentences - len(picked_set)
                if rem > 0:
                    step = total_j / rem
                    for i in range(rem):
                        picked_set.add(min(total_j - 1, int(i * step)))
                picked_idxs = sorted(picked_set)[:max_sentences]
            else:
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

    def reanchor_citations_nli(
        self,
        text: str,
        evidence_map: dict[str, str],
        *,
        threshold: float = 0.45,
        top_tags_per_sent: int = 6,
        reanchor_margin: float = 0.12,
        k: int = 5,
        preserve_multi_tags: bool = True,
    ) -> tuple[str, dict[str, Any]]:
        """Score factual sentences against ALL candidate slots/tags (when <=6) via NLI, preserving multi-source tags."""
        if not self.enabled or not (text or "").strip() or not evidence_map:
            return (text or "").strip(), {"reanchored": 0, "checked": 0, "low_support": [], "cited_tags": [], "verified_by_nli": False}

        tag_sents: dict[str, list[str]] = {}
        tag_toks: dict[str, set[str]] = {}
        tag_proper_toks: dict[str, set[str]] = {}
        norm_to_tag: dict[str, str] = {}
        for tag, raw in evidence_map.items():
            if not (raw or "").strip():
                continue
            tag_sents[tag] = split_check_sentences(unwrap_lines(raw))
            tag_toks[tag] = {t for t in _toks(raw) if len(t) >= 3}
            tag_proper_toks[tag] = {
                m.group(0).strip().lower()
                for m in _PROPER_OR_NUM_RE.finditer(_nfc(raw))
                if len(m.group(0).strip()) >= 2
            }
            norm_to_tag[re.sub(r"\s+", " ", tag.strip().lower()).split(",")[0].strip()] = tag

        if not tag_sents:
            return (text or "").strip(), {"reanchored": 0, "checked": 0, "low_support": [], "cited_tags": [], "verified_by_nli": False}

        def _extract_orig_tags(sent_str: str) -> list[str]:
            found: list[str] = []
            for m_orig in _ALL_CITE_BRACKET_RE.finditer(sent_str):
                inner = m_orig.group(0).strip().strip("[]").strip()
                parts = [p.strip() for p in re.split(r"[,;]", inner) if p.strip()]
                for p in parts:
                    key_o = re.sub(r"\s+", " ", p.lower()).split(",")[0].strip()
                    canon_o = norm_to_tag.get(key_o)
                    if canon_o is None and key_o.upper() in {tg.upper() for tg in tag_sents}:
                        canon_o = next(tg for tg in tag_sents if tg.upper() == key_o.upper())
                    if canon_o is not None and canon_o not in found:
                        found.append(canon_o)
            return found

        lines = _nfc(text).splitlines()
        jobs: list[tuple[int, int, str, str, list[tuple[str, list[str]]], list[str], set[str]]] = []
        line_sents_map: dict[int, list[str]] = {}
        for li, ln in enumerate(lines):
            st = ln.strip()
            if not st or st.startswith("#") or (st.startswith("*") and st.endswith("*")):
                continue
            sents = split_check_sentences(st)
            line_sents_map[li] = sents
            for si, raw_s in enumerate(sents):
                claim = strip_inline_citations(raw_s)
                c_toks = {t for t in _toks(claim) if len(t) >= 3}
                if len(c_toks) < 4:
                    continue
                c_proper = {
                    m.group(0).strip().lower()
                    for m in _PROPER_OR_NUM_RE.finditer(claim)
                    if len(m.group(0).strip()) >= 2
                }
                orig_tags = _extract_orig_tags(raw_s)
                # When evidence map is compact (<= max(6, top_tags_per_sent)), score ALL tags so
                # rare proper names (e.g. `Shirley`/`Vicky` in Ch.9) are never dropped behind generic chapters!
                if len(tag_sents) <= max(6, top_tags_per_sent):
                    ranked_tags = list(tag_sents.keys())
                else:
                    ranked_tags = sorted(
                        tag_sents.keys(),
                        key=lambda tg: -(len(c_toks & tag_toks[tg]) + 3 * len(c_proper & tag_proper_toks[tg])),
                    )[: max(1, top_tags_per_sent)]
                for ot in orig_tags:
                    if ot not in ranked_tags:
                        ranked_tags.append(ot)
                cands: list[tuple[str, list[str]]] = []
                for tg in ranked_tags:
                    sup = support_sentences(claim, tag_sents[tg], k=k)
                    if sup:
                        cands.append((tg, sup))
                if cands:
                    jobs.append((li, si, raw_s, claim, cands, orig_tags, c_toks | c_proper))

        if not jobs:
            return (text or "").strip(), {"reanchored": 0, "checked": 0, "low_support": [], "cited_tags": [], "verified_by_nli": False}

        q = {"faithful_sent": FAITHFUL_SENT_QUESTION}
        req_items: list[tuple[dict[str, Any], dict[str, Any]]] = []
        idx_map: list[tuple[int, str, list[str]]] = []
        for ji, (_, _, _, claim, cands, _, _) in enumerate(jobs):
            for tg, sup in cands:
                req_items.append(({"câu nguồn": [_nfc(s) for s in sup], "câu tóm tắt": _nfc(claim)}, q))
                idx_map.append((ji, tg, sup))

        answers = self.ask_many(req_items)
        by_job: dict[int, dict[str, tuple[float, list[str]]]] = {}
        for (ji, tg, sup), ans in zip(idx_map, answers):
            if not ans or "faithful_sent" not in ans:
                continue
            p = float((ans["faithful_sent"] or {}).get("noul", 0.0))
            by_job.setdefault(ji, {})[tg] = (p, sup)

        reanchored = 0
        cited_tags: list[str] = []
        low_support: list[dict[str, Any]] = []
        any_scored = False
        for ji, (li, si, raw_s, claim, _, orig_tags, claim_feats) in enumerate(jobs):
            tag_scores = by_job.get(ji)
            if not tag_scores:
                continue
            any_scored = True
            ranked_scores = sorted(tag_scores.items(), key=lambda kv: -kv[1][0])
            best_tag, (best_p, best_sup) = ranked_scores[0]
            if best_p < threshold:
                low_support.append(
                    {"sentence": raw_s, "claim": claim, "p_true": round(best_p, 4), "best_tag": best_tag, "support": best_sup}
                )
                continue

            chosen_tags: list[str] = []
            if preserve_multi_tags and len(orig_tags) >= 2:
                kept_orig = [ot for ot in orig_tags if ot in tag_scores and tag_scores[ot][0] >= threshold]
                chosen_tags = kept_orig[:2] if kept_orig else [best_tag]
            elif orig_tags and orig_tags[0] in tag_scores:
                orig_tag = orig_tags[0]
                orig_p, _ = tag_scores[orig_tag]
                orig_feats = tag_toks[orig_tag] | tag_proper_toks[orig_tag]
                best_feats = tag_toks[best_tag] | tag_proper_toks[best_tag]
                orig_ov = len(claim_feats & orig_feats)
                best_ov = len(claim_feats & best_feats)
                eff_margin = 0.03 if (orig_ov == 0 and best_ov >= 2) else reanchor_margin
                if orig_p >= threshold and (best_p - orig_p) < eff_margin:
                    chosen_tags = [orig_tag]
                else:
                    chosen_tags = [best_tag]
            else:
                chosen_tags = [best_tag]

            # Multi-source synthesis enrichment: attach runner-up tag when it covers >=2 distinct claim tokens
            if preserve_multi_tags and len(chosen_tags) == 1 and len(ranked_scores) >= 2:
                primary_tag = chosen_tags[0]
                prim_p = tag_scores[primary_tag][0]
                prim_feats = tag_toks[primary_tag] | tag_proper_toks[primary_tag]
                missing_feats = claim_feats - prim_feats
                if len(missing_feats) >= 2:
                    for sec_tag, (sec_p, _) in ranked_scores:
                        if sec_tag == primary_tag:
                            continue
                        if sec_p < max(threshold + 0.20, prim_p - 0.05):
                            continue
                        sec_feats = tag_toks[sec_tag] | tag_proper_toks[sec_tag]
                        if len(missing_feats & sec_feats) >= 2:
                            chosen_tags.append(sec_tag)
                            break

            tag_suffix = " ".join(f"[{tg}]" for tg in chosen_tags)
            clean_s = _ALL_CITE_BRACKET_RE.sub("", raw_s)
            clean_s = re.sub(r"\s+([.,;:!?])", r"\1", clean_s)
            clean_s = re.sub(r"[ \t]{2,}", " ", clean_s).strip()
            m_end = re.search(r"([.!?…]+[\"”)\]]?)$", clean_s)
            new_s = (
                f"{clean_s[:m_end.start()].rstrip()} {tag_suffix}{m_end.group(1)}"
                if m_end
                else f"{clean_s} {tag_suffix}"
            )
            if new_s != raw_s:
                reanchored += 1
            line_sents_map[li][si] = new_s
            for tg in chosen_tags:
                if tg not in cited_tags:
                    cited_tags.append(tg)

        out_lines: list[str] = []
        for li, ln in enumerate(lines):
            if li in line_sents_map:
                out_lines.append(" ".join(line_sents_map[li]))
            else:
                out_lines.append(ln)
        return "\n".join(out_lines).strip(), {
            "reanchored": reanchored,
            "checked": len(jobs),
            "low_support": low_support,
            "cited_tags": cited_tags,
            "verified_by_nli": any_scored,
        }
