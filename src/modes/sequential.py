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

import re
import time
from typing import Any

from src.core.config import BookSumV3Config
from src.core.think_protocol import estimate_tagged_tokens, parse_length_request
from src.core.verifier import BOILERPLATE_PATTERNS, call_with_retry, verify_conclusion_binary, verify_summary
from src.core.vllm_adapter import ContextLengthError, DualProtocolVLLMClient
from src.indexing.models import BookIndex, IndexedChapter
from src.indexing.store import BookIndexStore
from src.modes.base import ModeResult


def _genre_guidance(genre: str) -> str:
    if genre == "fiction":
        return (
            "Thể loại Tiểu thuyết/Truyện: Tóm lược mạch diễn biến sự kiện, sự phát triển tâm lý nhân vật, "
            "các bước ngoặt theo đúng trình tự từ đầu đến cuối và BAO GỒM trọn vẹn cái kết. "
            "Loại bỏ lời cảm ơn, mục lục và các đoạn dẫn dắt rườm rà."
        )
    if genre == "anthology":
        return (
            "Thể loại Tuyển tập/Hỏi-đáp/Tra cứu: Hệ thống hóa các nhóm nội dung và kiến thức tiêu biểu theo trình tự phần, "
            "giữ ý cốt lõi, tránh liệt kê vụn vặt rời rạc."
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
    """Remove residual front/back-matter boilerplate lines/sentences from Mode 2 output."""
    if not text:
        return ""
    kept_lines: list[str] = []
    for ln in text.splitlines():
        if any(pat.search(ln) for _, pat in BOILERPLATE_PATTERNS):
            sents = re.split(r"(?<=[.!?…])\s+", ln)
            clean_sents = [s for s in sents if not any(pat.search(s) for _, pat in BOILERPLATE_PATTERNS)]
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
    ) -> None:
        self.client = client
        self.config = config
        self.store = store

    def _summarize_with_split(
        self,
        text: str,
        *,
        request: str,
        length_text: str | None,
        stage: str,
        call_logs: list[dict[str, Any]],
        depth: int = 0,
    ) -> dict[str, Any]:
        """Summarize text with automatic recursive halving if ContextLengthError occurs."""
        try:
            gen_fn = lambda temp, mtoks: self.client.summarize_think(
                [text],
                request=request,
                style="sach",
                length_text=length_text,
                temperature=temp,
                max_tokens=mtoks,
                stage=stage,
                call_logs=call_logs,
            )
            ver_fn = lambda r: verify_summary(
                r.get("summary", ""),
                text,
                mode="sequential",
                artifacts=r.get("artifacts"),
                truncated=bool(r.get("truncated")),
                max_unsupported=6,
            )
            res, _ = call_with_retry(
                gen_fn,
                ver_fn,
                base_temperature=self.config.temperature,
                base_max_tokens=min(self.config.max_output_tokens, 2048),
                max_attempts=2,
            )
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
        if target_words is not None:
            resolved_target = target_words
            length_hint = (
                custom_request
                if (custom_request and parse_length_request(custom_request))
                else f"khoảng {resolved_target} từ"
            )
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
            toc_str = ", ".join(ch.title for ch in body_chapters[:40])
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
                )
                final_summary = res["summary"]
                last_artifacts = res.get("artifacts") or []
                last_truncated = bool(res.get("truncated"))
            except ContextLengthError:
                final_summary = ""

        # Route 2: Chapter-Aware Parallel Pyramid + Proportional Group Reduce + Tail Anchor
        if not final_summary:
            route = "chapter_aware_pyramid"
            model_key = f"{self.config.think_model}|m2"
            cached_l1 = self.store.load_l1_cache(meta.content_sha256, model_key) if self.store else {}
            notes_by_cid: dict[int, str] = {}
            missing_chapters: list[IndexedChapter] = []
            for ch in body_chapters:
                ck = f"ch_{ch.chapter_id}"
                if ck in cached_l1 and cached_l1[ck].strip():
                    notes_by_cid[ch.chapter_id] = cached_l1[ck]
                else:
                    missing_chapters.append(ch)
            l1_cache_hit = bool(body_chapters) and (len(missing_chapters) == 0)

            per_chap_target = max(120, min(420, int(resolved_target / max(1, len(body_chapters)) * 1.35)))

            def map_one_chapter(ch: IndexedChapter) -> tuple[int, str]:
                ch_chunks = book_index.chunks_for_chapter(ch.chapter_id)
                if len(ch_chunks) <= 1:
                    chunk_txt = ch_chunks[0].text if ch_chunks else book_index.chapter_text(ch.chapter_id)
                    req_c = f"[{ch.title}] {genre_note} Tóm tắt trọn ý chính của chương này khoảng {per_chap_target} từ."
                    out = self._summarize_with_split(
                        f"[{ch.title}]\n{chunk_txt}",
                        request=req_c,
                        length_text=f"khoảng {per_chap_target} từ",
                        stage=f"mode2_l1_ch{ch.chapter_id}",
                        call_logs=call_logs,
                    )
                    return ch.chapter_id, out["summary"]

                sub_target = max(110, min(220, int(per_chap_target / len(ch_chunks) * 1.4)))
                sub_notes = self.client.map_parallel(
                    lambda pair: self._summarize_with_split(
                        f"[{ch.title} - Đoạn {pair[0] + 1}/{len(ch_chunks)}]\n{pair[1].text}",
                        request=f"Tóm tắt chi tiết cốt lõi đoạn này của {ch.title} khoảng {sub_target} từ.",
                        length_text=f"khoảng {sub_target} từ",
                        stage=f"mode2_l1_ch{ch.chapter_id}_p{pair[0] + 1}",
                        call_logs=call_logs,
                    ),
                    list(enumerate(ch_chunks)),
                )
                combined_sub = "\n\n".join(s["summary"] for s in sub_notes if s.get("summary"))
                reduce_ch = self._summarize_with_split(
                    f"[{ch.title}]\n{combined_sub}",
                    request=f"Hợp nhất các đoạn thành bản tóm tắt mạch lạc cho {ch.title} khoảng {per_chap_target} từ.",
                    length_text=f"khoảng {per_chap_target} từ",
                    stage=f"mode2_l1_ch{ch.chapter_id}_reduce",
                    call_logs=call_logs,
                )
                return ch.chapter_id, reduce_ch["summary"]

            if missing_chapters:
                mapped = self.client.map_parallel(map_one_chapter, missing_chapters)
                new_cache: dict[str, str] = {}
                for cid, note in mapped:
                    notes_by_cid[cid] = note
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
                grp_target = max(220, min(650, int(resolved_target / max(1, len(groups) + (1 if tail_item else 0)))))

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
                    return g_items[0][0], g_label, out["summary"]

                non_tail = self.client.map_parallel(reduce_group, list(enumerate(groups)))

            assembled_items = list(non_tail) + ([tail_item] if tail_item else [])

            # Stage L3: Structural Markdown Assembly vs Chapter-Preserving Compression
            structured_sections = [
                f"## {t}\n{_clean_chapter_note_heading(t, n)}"
                for _, t, n in assembled_items
            ]
            draft_md = "\n\n".join(structured_sections).strip()
            draft_words = len(draft_md.split())
            if l2_round == 0 and draft_words > 1.35 * resolved_target and 1 <= len(assembled_items) <= 45:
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

            # Optional Binary Conclusion Check against final body chapter
            if self.config.verify_conclusion and final_summary and tail_item:
                tail_source = book_index.chapter_text(body_chapters[-1].chapter_id)
                supported, explanation = verify_conclusion_binary(
                    self.client,
                    final_summary,
                    tail_source,
                    call_logs=call_logs,
                )
                if not supported:
                    fix_req = (
                        f"Chỉnh lại đoạn kết của bản tóm tắt sao cho trung thực tuyệt đối với [CHƯƠNG CUỐI], "
                        f"giữ nguyên cấu trúc các chương trước. Độ dài giữ khoảng {resolved_target} từ."
                    )
                    fixed = self._summarize_with_split(
                        f"[BẢN TÓM TẮT HIỆN TẠI]\n{final_summary}\n\n[CHƯƠNG CUỐI: {body_chapters[-1].title}]\n{tail_source[:3500]}",
                        request=fix_req,
                        length_text=f"khoảng {resolved_target} từ",
                        stage="mode2_conclusion_align",
                        call_logs=call_logs,
                    )
                    if fixed.get("summary"):
                        final_summary = fixed["summary"]
                        last_artifacts = fixed.get("artifacts") or last_artifacts

        final_summary = _strip_boilerplate(final_summary)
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
            metadata={"structure_type": meta.structure_type, "body_chapters": len(body_chapters), "n_llm_calls": len(call_logs)},
        )
