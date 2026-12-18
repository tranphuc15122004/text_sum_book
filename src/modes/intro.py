"""Mode 1 Engine: Zero-Spoiler 30s Book Intro Summarization (`intro`).

Implements Genre-Aware Data-Dieting (hard physical 25-30% head cutoff for Fiction),
audience positioning (both 'Dành cho ai' and 'Không dành cho ai'), and a 2-Stage
Spoiler Auditor (deterministic keyword/withheld-chapter guard + binary ending audit).
"""
from __future__ import annotations

import re
import time
from typing import Any

from src.core.config import BookSumV3Config
from src.core.think_protocol import parse_length_request
from src.core.verifier import call_with_retry, detect_boilerplate, verify_summary
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.models import BookIndex
from src.indexing.store import BookIndexStore
from src.modes.base import ModeResult

_AUDIENCE_FOR_RE = re.compile(r"(dành cho|phù hợp với|nên đọc|độc giả mục tiêu)", re.I)
_AUDIENCE_NOT_FOR_RE = re.compile(r"(không dành cho|không phù hợp với|cân nhắc nếu không|tránh đọc nếu)", re.I)
_CHAP_REF_RE = re.compile(r"\b(?:chương|hồi|phần|chapter)\s+(\d+)\b", re.I)


def _withheld_chapter_hits(summary: str, withheld_ids: list[int]) -> list[int]:
    if not withheld_ids:
        return []
    withheld_set = set(withheld_ids)
    hits: list[int] = []
    for m in _CHAP_REF_RE.finditer(summary or ""):
        num = int(m.group(1))
        if num in withheld_set and num not in hits:
            hits.append(num)
    return hits


def _ending_excerpt(book_index: BookIndex, max_words: int = 900) -> str:
    body_chapters = book_index.body_chapters or book_index.chapters
    if not body_chapters:
        return ""
    last_text = "\n\n".join(book_index.chapter_text(ch.chapter_id) for ch in body_chapters[-2:])
    words = last_text.split()
    return " ".join(words[-max_words:]) if len(words) > max_words else last_text


class IntroSummarizer:
    """Mode 1 (`intro`) 30s book blurb engine with Fiction Zero-Spoiler architecture."""

    def __init__(
        self,
        client: DualProtocolVLLMClient,
        config: BookSumV3Config,
        store: BookIndexStore | None = None,
    ) -> None:
        self.client = client
        self.config = config
        self.store = store

    def _slice_for_intro(
        self,
        book_index: BookIndex,
        *,
        max_ratio: float = 0.28,
        l1_cache: dict[str, str] | None = None,
    ) -> tuple[str, list[int], list[int]]:
        meta = book_index.metadata
        body_chapters = book_index.body_chapters or book_index.chapters
        if not body_chapters:
            return "", [], []

        if meta.genre == "fiction":
            body_words = max(1, sum(c.word_count for c in body_chapters))
            word_budget = max(120, min(4500, int(body_words * max_ratio)))
            kept_parts: list[str] = []
            allowed_ids: list[int] = []
            used_words = 0

            for ch in body_chapters:
                ch_txt = book_index.chapter_text(ch.chapter_id).strip()
                ch_words = ch_txt.split()
                if not ch_words:
                    continue
                if not kept_parts:
                    slice_w = ch_words[:word_budget]
                    kept_parts.append(f"## {ch.title}\n{' '.join(slice_w)}")
                    allowed_ids.append(ch.chapter_id)
                    used_words += len(slice_w)
                    if used_words >= word_budget:
                        break
                    continue
                remaining = word_budget - used_words
                if remaining < 80:
                    break
                take = ch_words[:remaining]
                kept_parts.append(f"## {ch.title}\n{' '.join(take)}")
                allowed_ids.append(ch.chapter_id)
                used_words += len(take)
                if used_words >= word_budget:
                    break

            allowed_set = set(allowed_ids)
            withheld_ids = [c.chapter_id for c in body_chapters if c.chapter_id not in allowed_set]
            return "\n\n".join(kept_parts), allowed_ids, withheld_ids

        # Non-fiction / anthology: front-matter leads + full TOC titles + opening chapter + optional L1 leads
        parts: list[str] = []
        front_parts = []
        for ch in book_index.chapters:
            if ch.section_role != "front_matter":
                continue
            ftxt = book_index.chapter_text(ch.chapter_id).strip()
            if detect_boilerplate(ftxt) and len(ftxt.split()) < 80:
                continue
            if ftxt:
                front_parts.append(" ".join(ftxt.split()[:400]))
        if front_parts:
            parts.append("[Lời mở đầu]\n" + "\n".join(front_parts[:2]))

        toc_lines = [f"- {c.title}" for c in body_chapters[:30]]
        parts.append("[Mục lục các phần chính]\n" + "\n".join(toc_lines))

        used = sum(len(p.split()) for p in parts)
        open_budget = max(400, 4500 - used)
        for ch in body_chapters:
            if open_budget <= 100:
                break
            wlist = book_index.chapter_text(ch.chapter_id).split()
            take = wlist[: min(len(wlist), open_budget)]
            parts.append(f"## {ch.title}\n{' '.join(take)}")
            open_budget -= len(take)

        if l1_cache:
            leads = []
            for ch in body_chapters[:12]:
                note = (l1_cache.get(f"ch_{ch.chapter_id}") or "").strip()
                if note:
                    leads.append(f"- {ch.title}: {' '.join(note.split()[:45])}")
            if leads:
                parts.append("[Ý chính các chương]\n" + "\n".join(leads))

        return "\n\n".join(parts), [c.chapter_id for c in body_chapters], []

    @staticmethod
    def _build_request(genre: str, target_words: int, strict_retry: bool = False) -> str:
        aud = "Cuối đoạn BẮT BUỘC có mục 'Dành cho ai' và 'Không dành cho ai'."
        if genre == "fiction":
            no_spoil = (
                "CẢNH BÁO NGHIÊM NGẶT: Chỉ giới thiệu nhân vật, bối cảnh mở đầu và xung đột khơi gợi tò mò; "
                "TUYỆT ĐỐI KHÔNG tiết lộ kết cục, danh tính hung thủ, cái chết hay nút thắt cuối."
            )
            if strict_retry:
                no_spoil += " CHỈ DỪNG Ở TÌNH HUỐNG KHỞI ĐẦU, KHÔNG ĐOÁN PHẦN KẾT."
            return f"Viết bài giới thiệu 30s cho tiểu thuyết/truyện khoảng {target_words} từ. {no_spoil} {aud}"
        return (
            f"Viết bài giới thiệu 30s cho sách kỹ năng/kiến thức khoảng {target_words} từ: "
            f"nêu bật vấn đề sách giải quyết, luận điểm độc đáo của tác giả và giá trị thực tiễn người đọc nhận được. {aud}"
        )

    def _binary_spoiler_audit(
        self,
        summary: str,
        ending_txt: str,
        call_logs: list[dict[str, Any]],
    ) -> tuple[bool, str]:
        if not ending_txt.strip():
            return False, "no_ending_text"
        sys_p = (
            "Bạn là chuyên gia kiểm duyệt chống lộ kết (Zero-Spoiler). "
            "So sánh [ĐOẠN KẾT SÁCH] với [BÀI GIỚI THIỆU]. Nếu bài giới thiệu tiết lộ cái kết, nút thắt cuối, "
            "hung thủ hoặc số phận cuối cùng của nhân vật chính, trả lời dòng đầu `HAS_SPOILER: YES`; "
            "nếu không lộ kết, trả lời `HAS_SPOILER: NO`, kèm 1 câu giải thích."
        )
        user_p = f"[ĐOẠN KẾT SÁCH]\n{ending_txt[:3000]}\n\n[BÀI GIỚI THIỆU]\n{summary}"
        out = self.client.generate_structured(
            sys_p,
            user_p,
            max_tokens=180,
            temperature=0.0,
            stage="mode1_spoiler_audit",
            call_logs=call_logs,
        )
        first_line = (out["text"].splitlines()[0] if out["text"] else "").upper()
        has_spoiler = "YES" in first_line and "NO" not in first_line.split("YES")[0]
        return has_spoiler, out["text"].strip()

    def summarize(
        self,
        book_index: BookIndex,
        *,
        target_words: int = 210,
        spoiler_keywords: list[str] | None = None,
        index_cache_hit: bool = False,
    ) -> ModeResult:
        t0 = time.perf_counter()
        call_logs: list[dict[str, Any]] = []
        meta = book_index.metadata
        if not (book_index.body_chapters or book_index.chapters):
            return ModeResult(
                mode="intro",
                summary="",
                status_code="EMPTY_BOOK",
                book_id=meta.book_id,
                book_sha256=meta.content_sha256,
                genre=meta.genre,
                route="empty",
                index_cache_hit=index_cache_hit,
                latency_s=round(time.perf_counter() - t0, 3),
            )

        model_key = f"{self.config.think_model}|m2"
        l1_cache = self.store.load_l1_cache(meta.content_sha256, model_key) if self.store else {}
        sliced_text, allowed_ids, withheld_ids = self._slice_for_intro(
            book_index,
            max_ratio=0.28,
            l1_cache=l1_cache,
        )

        length_hint = f"khoảng {target_words} từ"
        length_spec = parse_length_request(length_hint)
        req_text = self._build_request(meta.genre, target_words, strict_retry=False)

        gen_res, ver = call_with_retry(
            lambda temp, mtoks: self.client.summarize_think(
                [sliced_text],
                request=req_text,
                style="sach",
                length_text=length_hint,
                temperature=temp,
                max_tokens=mtoks,
                stage="mode1_intro_gen",
                call_logs=call_logs,
            ),
            lambda r: verify_summary(
                r.get("summary", ""),
                sliced_text,
                mode="intro",
                length_spec=length_spec,
                spoiler_keywords=spoiler_keywords,
                artifacts=r.get("artifacts"),
                truncated=bool(r.get("truncated")),
                max_unsupported=5,
            ),
            base_temperature=self.config.temperature,
            base_max_tokens=min(self.config.max_output_tokens, 1024),
            max_attempts=2,
        )
        summary = gen_res.get("summary", "").strip()
        withheld_hits = _withheld_chapter_hits(summary, withheld_ids)
        spoiler_flagged = bool(withheld_hits) or ("zero_spoiler" in ver.failed_checks)
        audit_note = ""
        spoiler_rewritten = False

        if meta.genre == "fiction" and summary and not spoiler_flagged:
            has_sp, audit_note = self._binary_spoiler_audit(summary, _ending_excerpt(book_index), call_logs)
            spoiler_flagged = has_sp

        # Automatic stricter 15% head-slice rewrite if any spoiler or withheld chapter reference surfaced
        if meta.genre == "fiction" and spoiler_flagged:
            strict_slice, strict_allowed, strict_withheld = self._slice_for_intro(book_index, max_ratio=0.15)
            strict_req = self._build_request(meta.genre, target_words, strict_retry=True)
            retry_out = self.client.summarize_think(
                [strict_slice],
                request=strict_req,
                style="sach",
                length_text=length_hint,
                temperature=0.3,
                max_tokens=min(self.config.max_output_tokens, 1024),
                stage="mode1_intro_spoiler_rewrite",
                call_logs=call_logs,
            )
            if retry_out.get("summary"):
                summary = retry_out["summary"].strip()
                allowed_ids = strict_allowed
                withheld_ids = strict_withheld
                withheld_hits = _withheld_chapter_hits(summary, withheld_ids)
                spoiler_rewritten = True
                ver = verify_summary(
                    summary,
                    strict_slice,
                    mode="intro",
                    length_spec=length_spec,
                    spoiler_keywords=spoiler_keywords,
                    artifacts=retry_out.get("artifacts"),
                    truncated=bool(retry_out.get("truncated")),
                    max_unsupported=5,
                )

        # Deterministic residual spoiler guard for fiction: strip sentences leaking ending keywords
        if meta.genre == "fiction" and summary and spoiler_keywords:
            rem_hits = [kw for kw in spoiler_keywords if kw and kw.lower() in summary.lower()]
            if rem_hits:
                sents = re.split(r"(?<=[.!?…\n])\s+", summary)
                kept_sents = [
                    s for s in sents
                    if not any(kw.lower() in s.lower() for kw in rem_hits)
                ]
                if kept_sents:
                    summary = " ".join(kept_sents).strip()
                    ver = verify_summary(
                        summary,
                        sliced_text,
                        mode="intro",
                        length_spec=length_spec,
                        spoiler_keywords=spoiler_keywords,
                        max_unsupported=5,
                    )

        # Ensure both audience positioning sides ('Dành cho' and 'Không dành cho') are present
        positive_aud = re.sub(r"không\s+(?:dành\s+cho|phù\s+hợp\s+với)", "", summary, flags=re.I)
        has_for = bool(_AUDIENCE_FOR_RE.search(positive_aud))
        has_not_for = bool(_AUDIENCE_NOT_FOR_RE.search(summary))
        if summary and not (has_for and has_not_for):
            aud_sys = (
                "Dựa trên bài giới thiệu sách, viết ĐÚNG 2 dòng ngắn gọn định vị độc giả:\n"
                "**Dành cho ai:** Phù hợp với ...\n"
                "**Không dành cho ai:** Không phù hợp với ..."
            )
            try:
                aud_out = self.client.generate_structured(
                    aud_sys,
                    f"[BÀI GIỚI THIỆU]\n{summary}",
                    max_tokens=160,
                    temperature=0.0,
                    stage="mode1_audience_fix",
                    call_logs=call_logs,
                )
                aud_txt = (aud_out.get("text") or "").strip()
            except Exception:
                aud_txt = ""
            lines_to_add: list[str] = []
            if not has_for:
                m_for = re.search(r"(?im)^.*(?:dành cho|phù hợp với).*$", aud_txt)
                lines_to_add.append(
                    m_for.group(0).strip()
                    if m_for
                    else "**Dành cho ai:** Phù hợp với độc giả quan tâm đến chủ đề và phong cách của cuốn sách."
                )
            if not has_not_for:
                m_not = re.search(r"(?im)^.*(?:không dành cho|không phù hợp với).*$", aud_txt)
                lines_to_add.append(
                    m_not.group(0).strip()
                    if m_not
                    else "**Không dành cho ai:** Không phù hợp với người đọc tìm kiếm nội dung quá ngắn gọn hoặc khác thể loại."
                )
            if lines_to_add:
                summary = f"{summary}\n\n" + "\n".join(lines_to_add)
                has_for = bool(_AUDIENCE_FOR_RE.search(summary))
                has_not_for = bool(_AUDIENCE_NOT_FOR_RE.search(summary))
        route = "fiction_data_diet" if meta.genre == "fiction" else "nonfiction_toc_lead"
        return ModeResult(
            mode="intro",
            summary=summary,
            status_code="OK" if summary else "EMPTY_SUMMARY",
            book_id=meta.book_id,
            book_sha256=meta.content_sha256,
            genre=meta.genre,
            route=route,
            index_cache_hit=index_cache_hit,
            l1_cache_hit=bool(l1_cache),
            target_words=target_words,
            verification={
                "passed": ver.passed and not withheld_hits,
                "failed_checks": list(ver.failed_checks) + (["withheld_chapter_leak"] if withheld_hits else []),
                "details": {**ver.details, "withheld_chapter_hits": withheld_hits, "audit_note": audit_note},
            },
            call_logs=call_logs,
            latency_s=round(time.perf_counter() - t0, 3),
            metadata={
                "allowed_chapter_ids": allowed_ids,
                "withheld_chapter_ids": withheld_ids,
                "has_audience_for": has_for,
                "has_audience_not_for": has_not_for,
                "spoiler_rewritten": spoiler_rewritten,
                "n_llm_calls": len(call_logs),
            },
        )
