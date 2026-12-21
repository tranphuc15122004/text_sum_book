"""Mode 2 Engine: Sequential Book Summarization (`sequential` & `generic_seq`).

Fixes the core bottlenecks measured in `b200_full_8b`:
1. Excludes front/back-matter noise (`front_matter` / `back_matter`) cleanly.
2. Uses 1-call Fast-Path Single-Shot below `fast_path_max_tokens` (<=15K tokens).
3. Uses Chapter-Aware Parallel Pyramid (`parallel=8`) + L1 cache above 15K tokens.
4. Replaces blind `_fit_budget()` truncation with Proportional Chapter-Group Reduce
   + Tail Anchor (reserving the final chapter / conclusion intact).
5. Preserves ascending Markdown chapter headings and runs lightweight binary conclusion check.
"""
from __future__ import annotations

import math
import re
import time
from typing import Any

from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.think_protocol import estimate_tagged_tokens, parse_length_request, strip_artifacts
from src.core.verifier import (
    BOILERPLATE_PATTERNS,
    calibrate_length_target,
    call_with_retry,
    is_degenerate,
    trim_to_complete_sentence,
    verify_conclusion_binary,
    verify_summary,
)
from src.core.vllm_adapter import ContextLengthError, DualProtocolVLLMClient
from src.indexing.models import BookIndex, IndexedChapter
from src.indexing.store import BookIndexStore
from src.modes.base import ModeResult


def _genre_guidance(genre: str) -> str:
    if genre == "fiction":
        return (
            "Thể loại Tiểu thuyết/Truyện: Tóm lược mạch diễn biến sự kiện, sự phát triển tâm lý nhân vật, "
            "các bước ngoặt theo đúng trình tự từ đầu đến cuối và BAO GỒM trọn vẹn cái kết. "
            "Viết liền mạch, giàu ngữ cảnh để đảm bảo độ đầy đủ. "
            "Loại bỏ lời cảm ơn, mục lục và các đoạn dẫn dắt rườm rà."
        )
    if genre == "anthology":
        return (
            "Thể loại Tuyển tập/Hỏi-đáp/Tra cứu: Gom nội dung thành các NHÓM CHỦ ĐỀ theo trình tự sách, "
            "tóm lược kiến thức cốt lõi và phân tích 2–3 ví dụ/mục tiêu biểu ở mỗi nhóm. "
            "TUYỆT ĐỐI KHÔNG chép lại danh sách đánh số mục lục hay liệt kê tiêu đề rời rạc."
        )
    return (
        "Thể loại Sách kỹ năng/Kiến thức/Lịch sử (Non-fiction): Tập trung vào tư duy cốt lõi, hệ thống lập luận, "
        "mô hình/khung lý thuyết và các bước áp dụng thực tế của từng chương. "
        "Gọt bỏ lời cảm ơn, trang bản quyền, mục lục thô và ví dụ lặp lại."
    )


def _format_chapter_block(ch: IndexedChapter, body_text: str) -> str:
    stripped = body_text.strip()
    first_line = stripped.splitlines()[0].strip() if stripped else ""
    if first_line.lower().startswith(ch.title.lower()[:20]):
        return f"## {stripped}" if not first_line.startswith("#") else stripped
    return f"## {ch.title}\n{stripped}"


def _strip_boilerplate(text: str) -> str:
    """Remove residual front/back-matter boilerplate lines/sentences without deleting narrative prose."""
    if not text:
        return ""
    kept_lines: list[str] = []
    for ln in text.splitlines():
        hits = [lbl for lbl, pat in BOILERPLATE_PATTERNS if pat.search(ln)]
        if not hits:
            kept_lines.append(ln)
            continue
        # Only strip lines containing publisher/thanks keywords when they look like true front/back boilerplate
        strong_hit = any(lbl in ("tải ebook", "isbn", "bản quyền") for lbl in hits)
        if strong_hit or len(ln.split()) <= 18:
            sents = re.split(r"(?<=[.!?…])\s+", ln)
            clean_sents = [
                s for s in sents
                if not any(
                    (lbl in ("tải ebook", "isbn", "bản quyền") or len(s.split()) <= 16)
                    and pat.search(s)
                    for lbl, pat in BOILERPLATE_PATTERNS
                )
            ]
            if clean_sents:
                kept_lines.append(" ".join(clean_sents))
        else:
            kept_lines.append(ln)
    return "\n".join(kept_lines).strip()


def _clean_chapter_note_heading(ch_title: str, note: str) -> str:
    text = (note or "").strip()
    lines = text.splitlines()
    if lines and lines[0].lstrip("# ").strip().lower().startswith(ch_title.lower()[:18]):
        lines = lines[1:]
    cleaned = "\n".join(lines).strip()
    return cleaned or text


class SequentialSummarizer:
    """Mode 2 (`sequential`) summarizer built on Shared Core + BookIndexStore."""

    def __init__(
        self,
        client: DualProtocolVLLMClient,
        config: BookSumV3Config,
        store: BookIndexStore | None = None,
        decider: BookSumDecider | None = None,
    ) -> None:
        self.client = client
        self.config = config
        self.store = store
        self.decider = decider

    def _summarize_with_split(
        self,
        text: str,
        *,
        request: str,
        length_text: str | None,
        stage: str,
        call_logs: list[dict[str, Any]],
        depth: int = 0,
        retry_on_length: bool = False,
    ) -> dict[str, Any]:
        """Summarize text with automatic recursive halving if ContextLengthError occurs."""
        length_spec = parse_length_request(length_text) if (retry_on_length and length_text) else None
        try:
            attempt_holder = {"count": 0, "last_words": 0, "asked": length_spec["value"] if (length_spec and length_spec.get("value")) else 0}

            def _gen(temp: float, mtoks: int) -> dict[str, Any]:
                attempt_holder["count"] += 1
                cur_req = request
                cur_len = length_text
                if (
                    retry_on_length
                    and attempt_holder["count"] > 1
                    and length_spec
                    and attempt_holder["last_words"] > 0
                    and attempt_holder["asked"]
                ):
                    target_w = int(length_spec.get("value") or round((length_spec["min"] + length_spec["max"]) / 2))
                    if attempt_holder["last_words"] < int(length_spec["min"] * 0.65):
                        new_w = calibrate_length_target(attempt_holder["asked"], target_w, attempt_holder["last_words"])
                        cur_len = f"khoảng {new_w} từ"
                        cur_req = f"{request} Viết đầy đủ hơn (mục tiêu {cur_len})."
                out = self.client.summarize_think(
                    [text],
                    request=cur_req,
                    style="sach",
                    length_text=cur_len,
                    temperature=temp,
                    max_tokens=mtoks,
                    stage=stage,
                    call_logs=call_logs,
                )
                attempt_holder["last_words"] = len((out.get("summary") or "").split())
                return out

            ver_fn = lambda r: verify_summary(
                r.get("summary", ""),
                text,
                mode="sequential",
                length_spec=length_spec,
                artifacts=r.get("artifacts"),
                truncated=bool(r.get("truncated")),
                max_unsupported=6,
            )
            res, ver = call_with_retry(
                _gen,
                ver_fn,
                base_temperature=self.config.temperature,
                base_max_tokens=min(self.config.max_output_tokens, 2048),
                max_attempts=2,
                retry_on_length=retry_on_length,
            )
            res["verification_failed"] = list(ver.failed_checks)
            return res
        except ContextLengthError:
            words = text.split()
            if depth >= 3 or len(words) < 120:
                raise
            mid = len(words) // 2
            left_txt = " ".join(words[:mid])
            right_txt = " ".join(words[mid:])
            parts = self.client.map_parallel(
                lambda pair: self._summarize_with_split(
                    pair[1],
                    request=request,
                    length_text="khoảng 180 từ",
                    stage=f"{stage}_split{depth + 1}_{pair[0]}",
                    call_logs=call_logs,
                    depth=depth + 1,
                ),
                [(0, left_txt), (1, right_txt)],
            )
            merged = "\n\n".join(p["summary"] for p in parts if p.get("summary"))
            return self._summarize_with_split(
                merged,
                request=request,
                length_text=length_text,
                stage=f"{stage}_merge{depth + 1}",
                call_logs=call_logs,
                depth=depth + 1,
            )

    def summarize(
        self,
        book_index: BookIndex,
        *,
        target_words: int | None = None,
        custom_request: str | None = None,
        index_cache_hit: bool = False,
    ) -> ModeResult:
        t0 = time.perf_counter()
        call_logs: list[dict[str, Any]] = []
        meta = book_index.metadata
        body_chapters = book_index.body_chapters or book_index.chapters
        if not body_chapters:
            return ModeResult(
                mode="sequential",
                summary="",
                status_code="EMPTY_BOOK",
                book_id=meta.book_id,
                book_sha256=meta.content_sha256,
                genre=meta.genre,
                route="empty",
                index_cache_hit=index_cache_hit,
                latency_s=round(time.perf_counter() - t0, 3),
            )

        body_words = sum(c.word_count for c in body_chapters)
        custom_spec = parse_length_request(custom_request) if custom_request else None
        if target_words is not None:
            resolved_target = target_words
            length_hint = (
                custom_request
                if custom_spec
                else f"khoảng {resolved_target} từ"
            )
        elif custom_spec:
            resolved_target = int(custom_spec.get("value") or round((custom_spec["min"] + custom_spec["max"]) / 2))
            length_hint = custom_request or f"khoảng {resolved_target} từ"
        elif meta.est_tokens >= 16_384:
            resolved_target = 2150
            length_hint = "khoảng 1800 đến 2500 từ"
        else:
            resolved_target = max(300, min(1500, int(body_words * 0.25)))
            length_hint = f"khoảng {resolved_target} từ"

        genre_note = _genre_guidance(meta.genre)
        chapter_blocks = [_format_chapter_block(ch, book_index.chapter_text(ch.chapter_id)) for ch in body_chapters]
        full_body_text = "\n\n".join(chapter_blocks)

        l1_cache_hit = False
        route = "fast_path_single_shot"
        final_summary = ""
        last_artifacts: list[str] = []
        last_truncated = False

        # Route 1: Fast-Path Single-Shot below token boundary
        est_prompt_toks = estimate_tagged_tokens([full_body_text])
        if est_prompt_toks <= self.config.fast_path_max_tokens:
            toc_str = ", ".join(ch.title for ch in body_chapters[:80])
            req_text = (
                f"{genre_note} "
                f"Trình bày ĐẦY ĐỦ TẤT CẢ các phần/chương sau bằng tiêu đề Markdown `## <Tên chương>` theo ĐÚNG trình tự, "
                f"không bỏ sót chương nào: {toc_str}. "
                f"Độ dài: {length_hint}."
            )
            try:
                res = self._summarize_with_split(
                    full_body_text,
                    request=req_text,
                    length_text=length_hint,
                    stage="mode2_fast_path",
                    call_logs=call_logs,
                    retry_on_length=(resolved_target >= 400),
                )
                fp_failed = set(res.get("verification_failed") or [])
                fp_len_comp = float(res.get("length_compliance", 1.0))
                severe_length_collapse = (resolved_target >= 400 and fp_len_comp < 0.55)
                if (
                    "not_degenerate" in fp_failed
                    or "not_truncated" in fp_failed
                    or "clean" in fp_failed
                    or severe_length_collapse
                    or not (res.get("summary") or "").strip()
                ):
                    # Never emit a degenerate/truncated/collapsed fast-path output; fall back to pyramid.
                    final_summary = ""
                else:
                    final_summary = res["summary"]
                    last_artifacts = res.get("artifacts") or []
                    last_truncated = bool(res.get("truncated"))
            except ContextLengthError:
                final_summary = ""

        # Route 2: Chapter-Aware Parallel Pyramid + Proportional Group Reduce + Tail Anchor
        if not final_summary:
            route = "chapter_aware_pyramid"
            model_key = f"{self.config.think_model}|m2|{self.config.cache_version}"
            cached_l1 = self.store.load_l1_cache(meta.content_sha256, model_key) if self.store else {}
            notes_by_cid: dict[int, str] = {}
            missing_chapters: list[IndexedChapter] = []
            for ch in body_chapters:
                ck = f"ch_{ch.chapter_id}"
                clean_cached = _strip_boilerplate(strip_artifacts(cached_l1.get(ck, "")))
                if clean_cached.strip() and not is_degenerate(clean_cached):
                    notes_by_cid[ch.chapter_id] = clean_cached
                else:
                    missing_chapters.append(ch)
            l1_cache_hit = bool(body_chapters) and (len(missing_chapters) == 0)

            n_chaps = max(1, len(body_chapters))
            single_chap_multi_chunk = (
                n_chaps == 1 and len(book_index.chunks_for_chapter(body_chapters[0].chapter_id)) > 1
            )

            def _chapter_target_words(ch: IndexedChapter) -> int:
                # Proportional budget without the old 120w floor that bloated 40-chapter books to 4800w+.
                if n_chaps == 1:
                    return resolved_target
                if n_chaps <= 8:
                    weight = ch.word_count / max(1, body_words)
                    return max(180, min(resolved_target, int(resolved_target * weight * 1.30)))
                floor_w = max(45, min(120, int(resolved_target * 0.85 / n_chaps)))
                return max(floor_w, min(420, int(resolved_target / n_chaps * 1.25)))

            def _hierarchical_reduce_notes(
                title: str,
                notes: list[str],
                target_w: int,
                stage_prefix: str,
            ) -> str:
                if len(notes) == 1:
                    return notes[0]
                if len(notes) <= 6:
                    combined = "\n\n".join(notes)
                    out = self._summarize_with_split(
                        f"[{title}]\n{combined}",
                        request=f"{genre_note} Hợp nhất các đoạn thành bản tóm tắt mạch lạc cho {title} khoảng {target_w} từ.",
                        length_text=f"khoảng {target_w} từ",
                        stage=f"{stage_prefix}_reduce",
                        call_logs=call_logs,
                    )
                    return _strip_boilerplate(strip_artifacts(out.get("summary") or ""))

                # Reduce in groups of 3-4, then merge once into cohesive prose (never nest `## Phần` inside a chapter).
                grp_size = 4 if len(notes) >= 12 else 3
                groups = [notes[i : i + grp_size] for i in range(0, len(notes), grp_size)]
                grp_w = max(140, min(420, int(target_w / max(1, len(groups)) * 1.25)))
                reduced_groups = self.client.map_parallel(
                    lambda pair: self._summarize_with_split(
                        f"[{title} - Nhóm {pair[0] + 1}/{len(groups)}]\n" + "\n\n".join(pair[1]),
                        request=f"{genre_note} Hợp nhất mạch lạc các đoạn của nhóm này, khoảng {grp_w} từ.",
                        length_text=f"khoảng {grp_w} từ",
                        stage=f"{stage_prefix}_grp{pair[0] + 1}",
                        call_logs=call_logs,
                    ),
                    list(enumerate(groups)),
                )
                grp_texts = [
                    _strip_boilerplate(strip_artifacts(g.get("summary") or ""))
                    for g in reduced_groups
                    if (g.get("summary") or "").strip()
                ]
                return _hierarchical_reduce_notes(title, grp_texts, target_w, f"{stage_prefix}_m")

            def map_one_chapter(ch: IndexedChapter) -> tuple[int, str]:
                ch_target = _chapter_target_words(ch)
                ch_chunks = book_index.chunks_for_chapter(ch.chapter_id)
                if len(ch_chunks) <= 1:
                    chunk_txt = ch_chunks[0].text if ch_chunks else book_index.chapter_text(ch.chapter_id)
                    req_c = f"[{ch.title}] {genre_note} Tóm tắt trọn ý chính của chương này khoảng {ch_target} từ."
                    out = self._summarize_with_split(
                        f"[{ch.title}]\n{chunk_txt}",
                        request=req_c,
                        length_text=f"khoảng {ch_target} từ",
                        stage=f"mode2_l1_ch{ch.chapter_id}",
                        call_logs=call_logs,
                    )
                    return ch.chapter_id, _strip_boilerplate(strip_artifacts(out["summary"]))

                if single_chap_multi_chunk:
                    # Single-chapter multi-chunk book (e.g. flat novel / anthology): map each chunk
                    # proportionally and assemble sequential `## Phần 1..K` sections without a 420w crush!
                    n_groups = min(8, max(2, math.ceil(len(ch_chunks) / 3)))
                    grp_w = max(200, min(480, int(resolved_target / n_groups * 1.15)))
                    sub_target = max(140, min(320, int(resolved_target / len(ch_chunks) * 1.35)))
                    sub_notes = self.client.map_parallel(
                        lambda pair: self._summarize_with_split(
                            f"[{ch.title} - Đoạn {pair[0] + 1}/{len(ch_chunks)}]\n{pair[1].text}",
                            request=f"{genre_note} Tóm tắt chi tiết cốt lõi đoạn này khoảng {sub_target} từ.",
                            length_text=f"khoảng {sub_target} từ",
                            stage=f"mode2_l1_ch{ch.chapter_id}_p{pair[0] + 1}",
                            call_logs=call_logs,
                        ),
                        list(enumerate(ch_chunks)),
                    )
                    clean_subs = [_strip_boilerplate(strip_artifacts(s.get("summary") or "")) for s in sub_notes]
                    clean_subs = [s for s in clean_subs if s.strip()]
                    if len(clean_subs) <= n_groups:
                        return ch.chapter_id, "\n\n".join(
                            f"## Phần {i + 1}\n{note}" for i, note in enumerate(clean_subs)
                        )
                    bucket_sz = math.ceil(len(clean_subs) / n_groups)
                    buckets = [clean_subs[i : i + bucket_sz] for i in range(0, len(clean_subs), bucket_sz)]
                    grouped = self.client.map_parallel(
                        lambda pair: self._summarize_with_split(
                            f"[{ch.title} - Phần {pair[0] + 1}/{len(buckets)}]\n" + "\n\n".join(pair[1]),
                            request=f"{genre_note} Hợp nhất mạch lạc các đoạn thành phần tóm tắt khoảng {grp_w} từ.",
                            length_text=f"khoảng {grp_w} từ",
                            stage=f"mode2_l2_part{pair[0] + 1}",
                            call_logs=call_logs,
                        ),
                        list(enumerate(buckets)),
                    )
                    return ch.chapter_id, "\n\n".join(
                        f"## Phần {gi + 1}\n{_strip_boilerplate(strip_artifacts(g.get('summary') or ''))}"
                        for gi, g in enumerate(grouped)
                        if (g.get("summary") or "").strip()
                    )

                sub_target = max(120, min(260, int(ch_target / len(ch_chunks) * 1.4)))
                sub_notes = self.client.map_parallel(
                    lambda pair: self._summarize_with_split(
                        f"[{ch.title} - Đoạn {pair[0] + 1}/{len(ch_chunks)}]\n{pair[1].text}",
                        request=f"{genre_note} Tóm tắt chi tiết cốt lõi đoạn này của {ch.title} khoảng {sub_target} từ.",
                        length_text=f"khoảng {sub_target} từ",
                        stage=f"mode2_l1_ch{ch.chapter_id}_p{pair[0] + 1}",
                        call_logs=call_logs,
                    ),
                    list(enumerate(ch_chunks)),
                )
                clean_subs = [_strip_boilerplate(strip_artifacts(s.get("summary") or "")) for s in sub_notes]
                clean_subs = [s for s in clean_subs if s.strip()]
                merged_ch = _hierarchical_reduce_notes(ch.title, clean_subs, ch_target, f"mode2_l1_ch{ch.chapter_id}")
                return ch.chapter_id, merged_ch

            if missing_chapters:
                mapped = self.client.map_parallel(map_one_chapter, missing_chapters)
                new_cache: dict[str, str] = {}
                for cid, note in mapped:
                    notes_by_cid[cid] = note
                    if note.strip() and not is_degenerate(note):
                        new_cache[f"ch_{cid}"] = note
                if self.store and new_cache:
                    self.store.save_l1_cache(meta.content_sha256, model_key, new_cache)

            ordered_items: list[tuple[int, str, str]] = [
                (ch.chapter_id, ch.title, notes_by_cid.get(ch.chapter_id, ""))
                for ch in body_chapters
                if notes_by_cid.get(ch.chapter_id, "").strip()
            ]

            # Proportional Chapter-Group Reduce + Tail Anchor (reserves final chapter intact)
            if len(ordered_items) >= 2:
                non_tail = ordered_items[:-1]
                tail_item: tuple[int, str, str] | None = ordered_items[-1]
            else:
                non_tail = ordered_items
                tail_item = None

            max_reduce_tokens = int(self.config.max_model_len * 0.55)
            l2_round = 0
            while len(non_tail) > 2:
                cand_texts = [f"## {t}\n{n}" for _, t, n in non_tail] + (
                    [f"## {tail_item[1]}\n{tail_item[2]}"] if tail_item else []
                )
                if estimate_tagged_tokens(cand_texts) <= max_reduce_tokens:
                    break
                l2_round += 1
                grp_size = 3 if len(non_tail) >= 9 else 2
                groups = [non_tail[i : i + grp_size] for i in range(0, len(non_tail), grp_size)]
                grp_target = max(300, min(700, int(resolved_target / max(1, len(groups) + (1 if tail_item else 0)))))

                def reduce_group(pair: tuple[int, list[tuple[int, str, str]]]) -> tuple[int, str, str]:
                    g_idx, g_items = pair
                    g_label = f"{g_items[0][1]} — {g_items[-1][1]}" if len(g_items) > 1 else g_items[0][1]
                    g_body = "\n\n".join(f"### {t}\n{_clean_chapter_note_heading(t, n)}" for _, t, n in g_items)
                    out = self._summarize_with_split(
                        g_body,
                        request=(
                            f"Hợp nhất nội dung nhóm chương ({g_label}) theo đúng trình tự, "
                            f"GIỮ NGUYÊN từng tiêu đề con `### <Tên chương>` cho mọi chương trong nhóm (mỗi chương 1–3 câu súc tích), "
                            f"khoảng {grp_target} từ."
                        ),
                        length_text=f"khoảng {grp_target} từ",
                        stage=f"mode2_l2_r{l2_round}_g{g_idx + 1}",
                        call_logs=call_logs,
                    )
                    l2_txt = _strip_boilerplate(strip_artifacts(out.get("summary") or ""))
                    if not l2_txt or is_degenerate(l2_txt):
                        l2_txt = g_body
                    return g_items[0][0], g_label, l2_txt

                non_tail = self.client.map_parallel(reduce_group, list(enumerate(groups)))

            assembled_items = list(non_tail) + ([tail_item] if tail_item else [])

            # Stage L3: Structural Markdown Assembly vs Chapter-Preserving Compression
            if single_chap_multi_chunk and len(assembled_items) == 1:
                only_note = assembled_items[0][2].strip()
                draft_md = only_note if re.search(r"(?m)^##\s+", only_note) else f"## {assembled_items[0][1]}\n{only_note}"
            else:
                structured_sections = [
                    f"## {t}\n{_clean_chapter_note_heading(t, n)}"
                    for _, t, n in assembled_items
                ]
                draft_md = "\n\n".join(structured_sections).strip()
            draft_words = len(draft_md.split())
            if l2_round == 0 and draft_words > 1.35 * resolved_target and 1 < len(assembled_items) <= 45:
                per_chap_cap = max(35, int(resolved_target * 1.15 / len(assembled_items)))

                def _compress_if_needed(item: tuple[int, str, str]) -> tuple[int, str, str]:
                    cid, title, note = item
                    clean_n = _clean_chapter_note_heading(title, note)
                    if len(clean_n.split()) <= int(per_chap_cap * 1.35):
                        return cid, title, clean_n
                    c_out = self._summarize_with_split(
                        f"[{title}]\n{clean_n}",
                        request=f"Cô đọng ý cốt lõi của {title} thật súc tích, không lặp lại ý, khoảng {per_chap_cap} từ.",
                        length_text=f"khoảng {per_chap_cap} từ",
                        stage=f"mode2_l3_cap_ch{cid}",
                        call_logs=call_logs,
                    )
                    return cid, title, _clean_chapter_note_heading(title, c_out.get("summary") or clean_n)

                assembled_items = self.client.map_parallel(_compress_if_needed, assembled_items)
                structured_sections = [f"## {t}\n{n}" for _, t, n in assembled_items]
                draft_md = "\n\n".join(structured_sections).strip()
                draft_words = len(draft_md.split())

            preserve_direct = (
                l2_round == 0
                and len(assembled_items) <= 45
                and draft_words <= 1.55 * resolved_target
            )
            if preserve_direct:
                final_summary = draft_md
            else:
                titles_hint = "; ".join(t for _, t, _ in assembled_items[:40])
                synth_req = (
                    f"{genre_note} Tổng hợp liền mạch thành cấu trúc Markdown theo ĐÚNG trình tự các mục/chương "
                    f"({titles_hint}), bảo toàn đầy đủ tên chương và phần kết của chương cuối. "
                    f"Tránh lặp lại câu chữ giữa các chương. Độ dài: {length_hint}."
                )
                synth_res = self._summarize_with_split(
                    draft_md,
                    request=synth_req,
                    length_text=length_hint,
                    stage="mode2_l3_synthesis",
                    call_logs=call_logs,
                )
                final_summary = synth_res["summary"]
                last_artifacts = synth_res.get("artifacts") or []
                last_truncated = bool(synth_res.get("truncated"))

            # Optional Binary Conclusion Check against the TRUE end of the final body chapter
            if self.config.verify_conclusion and final_summary and tail_item:
                tail_source = book_index.chapter_text(body_chapters[-1].chapter_id)
                supported, explanation = verify_conclusion_binary(
                    self.client,
                    final_summary,
                    tail_source,
                    call_logs=call_logs,
                )
                if supported is False:
                    old_words = len(final_summary.split())
                    old_heads = len(re.findall(r"(?m)^##\s+", final_summary))
                    fix_req = (
                        f"Chỉnh lại đoạn kết của bản tóm tắt sao cho trung thực tuyệt đối với [CHƯƠNG CUỐI], "
                        f"giữ nguyên cấu trúc các chương trước. Độ dài giữ khoảng {resolved_target} từ."
                    )
                    fixed = self._summarize_with_split(
                        f"[BẢN TÓM TẮT HIỆN TẠI]\n{final_summary}\n\n[CHƯƠNG CUỐI: {body_chapters[-1].title}]\n{tail_source[-3500:]}",
                        request=fix_req,
                        length_text=f"khoảng {resolved_target} từ",
                        stage="mode2_conclusion_align",
                        call_logs=call_logs,
                    )
                    cand_fixed = _strip_boilerplate(strip_artifacts(fixed.get("summary") or ""))
                    new_heads = len(re.findall(r"(?m)^##\s+", cand_fixed))
                    if (
                        cand_fixed
                        and not is_degenerate(cand_fixed)
                        and len(cand_fixed.split()) >= int(0.75 * max(1, old_words))
                        and (old_heads <= 1 or new_heads >= max(1, old_heads - 1))
                    ):
                        final_summary = cand_fixed
                        last_artifacts = fixed.get("artifacts") or last_artifacts

        final_summary = trim_to_complete_sentence(_strip_boilerplate(strip_artifacts(final_summary)))
        decider_meta: dict[str, Any] | None = None
        if (
            self.decider is not None
            and self.decider.enabled
            and self.config.decider_mode != "off"
            and final_summary
            and meta.est_tokens >= self.config.decider_mode2_min_tokens
        ):
            # Selective System One check: 1 batched H/M/T pass on >=32K books (0ms on <32K).
            chap_sources = {ch.chapter_id: book_index.chapter_text(ch.chapter_id) for ch in body_chapters}
            chap_titles = {ch.chapter_id: ch.title for ch in body_chapters}
            d_check = self.decider.faithful_check_scoped(
                final_summary,
                section_sources=chap_sources,
                chapter_titles=chap_titles,
                default_source=full_body_text[-12000:],
                threshold=self.config.decider_faithful_threshold,
                max_sentences=self.config.decider_max_sentences,
            )
            if d_check is not None:
                decider_meta = {
                    "min": d_check["min"],
                    "mean": d_check["mean"],
                    "n": d_check["n"],
                    "n_errors": d_check.get("n_errors", 0),
                    "n_low": len(d_check["low"]),
                    "n_unmatched": len(d_check.get("unmatched") or []),
                    "revised": False,
                }
                if d_check["low"]:
                    flagged_lines = []
                    for x in d_check["low"][:6]:
                        sup_txt = " | ".join(x.get("support") or [])[:450]
                        flagged_lines.append(
                            f"- CÂU: {x['sentence']} (p={x['p_true']})\n  NGUỒN GỐC: {sup_txt}"
                        )
                    flagged = "\n".join(flagged_lines)
                    fix_req = (
                        "Rà soát và sửa lại CHỈ các câu dưới đây cho trung thực tuyệt đối với NGUỒN GỐC đi kèm, "
                        "bỏ chi tiết suy diễn/không có nguồn, giữ nguyên cấu trúc Markdown và độ dài các phần khác."
                    )
                    rev = self._summarize_with_split(
                        f"[BẢN TÓM TẮT HIỆN TẠI]\n{final_summary}\n\n[CÂU CẦN KIỂM TRA & NGUỒN GỐC]\n{flagged}",
                        request=fix_req,
                        length_text=f"khoảng {len(final_summary.split())} từ",
                        stage="mode2_decider_fix",
                        call_logs=call_logs,
                    )
                    cand_txt = trim_to_complete_sentence(_strip_boilerplate(strip_artifacts(rev.get("summary") or "")))
                    if (
                        cand_txt
                        and not is_degenerate(cand_txt)
                        and len(cand_txt.split()) >= int(0.75 * len(final_summary.split()))
                    ):
                        final_summary = cand_txt
                        decider_meta["revised"] = True

        spec = parse_length_request(length_hint)
        ver = verify_summary(
            final_summary,
            full_body_text,
            mode="sequential",
            toc_headings=book_index.toc_headings,
            length_spec=spec,
            artifacts=last_artifacts,
            truncated=last_truncated,
            max_unsupported=10,
        )
        return ModeResult(
            mode="sequential",
            summary=final_summary.strip(),
            status_code="OK" if final_summary.strip() else "EMPTY_SUMMARY",
            book_id=meta.book_id,
            book_sha256=meta.content_sha256,
            genre=meta.genre,
            route=route,
            index_cache_hit=index_cache_hit,
            l1_cache_hit=l1_cache_hit,
            target_words=resolved_target,
            verification={"passed": ver.passed, "failed_checks": ver.failed_checks, "details": ver.details},
            call_logs=call_logs,
            latency_s=round(time.perf_counter() - t0, 3),
            metadata={
                "structure_type": meta.structure_type,
                "body_chapters": len(body_chapters),
                "n_llm_calls": len(call_logs),
                **({"decider": decider_meta} if decider_meta is not None else {}),
            },
        )
