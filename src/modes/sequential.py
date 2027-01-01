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
from src.core.think_policy import resolve_think_mode
from src.core.think_protocol import estimate_tagged_tokens, parse_length_request, strip_artifacts
from src.core.verifier import (
    BOILERPLATE_PATTERNS,
    calibrate_length_target,
    call_with_retry,
    deduplicate_sentences,
    extract_verbatim_anchors,
    is_degenerate,
    strip_leaked_cjk,
    trim_to_complete_sentence,
    verify_conclusion_binary,
    verify_summary,
)
from src.core.vllm_adapter import ContextLengthError, DualProtocolVLLMClient
from src.indexing.models import BookIndex, IndexedChapter
from src.indexing.store import BookIndexStore
from src.modes.base import ModeResult


def _genre_guidance(genre: str) -> str:
    fact_rule = (
        " Viết hoàn toàn bằng tiếng Việt tự nhiên (KHÔNG chèn câu hoặc cụm tiếng Anh/tiếng Pháp không có trong bản dịch nguồn, "
        "tự sửa nhẹ lỗi đánh máy hiển nhiên từ văn bản nguồn thay vì chép nguyên lỗi chính tả thô); "
        "KHÔNG lặp lại ý hoặc ví dụ giữa các phần. "
        "Giữ chính xác tuyệt đối tên riêng, vai trò nhân vật, mốc năm, con số, quy trình và trình tự nguyên nhân–kết quả; "
        "nếu văn bản nguồn kết thúc lửng/chưa có kết cục rõ ràng thì nêu trung thực điều đó (KHÔNG tự suy diễn kết thúc); "
        "với nhận định chủ quan hoặc quan điểm lịch sử/chính trị/tranh luận, luôn quy chiếu trung lập kiểu báo chí "
        "('Theo tác giả...', 'Cuốn sách lập luận rằng...', 'Tác giả cho rằng...')."
    )
    if genre == "fiction":
        return (
            "Thể loại Tiểu thuyết/Truyện: Tóm lược mạch diễn biến sự kiện, sự phát triển tâm lý nhân vật, "
            "các bước ngoặt theo đúng trình tự từ đầu đến cuối và BAO GỒM trọn vẹn cái kết. "
            "Viết liền mạch, súc tích, không lặp lại ý; loại bỏ lời cảm ơn, mục lục và chi tiết vụn."
            + fact_rule
        )
    if genre == "anthology":
        return (
            "Thể loại Tuyển tập/Hỏi-đáp/Tra cứu: Gom nội dung thành các NHÓM CHỦ ĐỀ theo trình tự sách, "
            "tóm lược kiến thức cốt lõi và phân tích 2–3 ví dụ/mục tiêu biểu ở mỗi nhóm. "
            "TUYỆT ĐỐI KHÔNG chép lại danh sách đánh số mục lục hay liệt kê tiêu đề rời rạc."
            + fact_rule
        )
    return (
        "Thể loại Sách kỹ năng/Kiến thức/Lịch sử (Non-fiction): Tập trung vào tư duy cốt lõi, hệ thống lập luận, "
        "mô hình/khung lý thuyết và các bước áp dụng thực tế của từng phần. "
        "Gọt bỏ lời cảm ơn, trang bản quyền, mục lục thô và ví dụ lặp lại."
        + fact_rule
    )


_SYNTHETIC_PART_HEADING_RE = re.compile(r"^#{1,4}\s*phần\s+\d+\b", re.I)
_SYNTHETIC_PART_REF_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s(\[,.;:]))(?:trong|ở|tại)\s+phần\s+\d+\s*,?\s*|\(\s*phần\s+\d+\s*\)",
    re.I,
)


def _strip_synthetic_part_headings(text: str) -> str:
    """Strip synthetic `## Phần 1`, `## Phần 2` headings and inline `(Phần 12)` refs on flat books."""
    out = []
    for ln in (text or "").splitlines():
        if _SYNTHETIC_PART_HEADING_RE.match(ln.strip()):
            continue
        cleaned = _SYNTHETIC_PART_REF_RE.sub(" ", ln)
        cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
        cleaned = re.sub(r"\s+([,.;:])", r"\1", cleaned).rstrip()
        out.append(cleaned)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()


def _neutral_seq_label(idx: int, total: int) -> str:
    """Neutral sequence label for flat-book chunks so 8B never leaks synthetic `Phần 12`."""
    if total <= 1:
        return "Đoạn trích chính"
    if idx == 0:
        return "Đoạn trích mở đầu"
    if idx >= total - 1:
        return "Đoạn trích cuối sách"
    return "Đoạn trích tiếp theo"


def _check_headings_preserved(polished: str, expected_titles: list[str], min_ratio: float = 0.85) -> bool:
    """Verify L3 editorial polish retained real chapter headings in strictly ascending order."""
    if not expected_titles:
        return True
    low = (polished or "").lower()
    positions: list[int] = []
    for t in expected_titles:
        t_clean = t.strip().lower()
        m_num = re.match(r"^(chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+|[ivxlcdm]+)\b", t_clean)
        if m_num:
            needle = m_num.group(0)
            m_hit = re.search(re.escape(needle) + r"(?![0-9a-zA-ZÀ-ỹ])", low)
            pos = m_hit.start() if m_hit else -1
        else:
            pos = low.find(t_clean[:20])
        if pos >= 0:
            positions.append(pos)
    if len(positions) < int(math.ceil(len(expected_titles) * min_ratio)):
        return False
    return all(positions[i + 1] >= positions[i] for i in range(len(positions) - 1))


def _format_chapter_block(ch: IndexedChapter, body_text: str) -> str:
    stripped = body_text.strip()
    first_line = stripped.splitlines()[0].strip() if stripped else ""
    if first_line.lower().startswith(ch.title.lower()[:20]):
        return f"## {stripped}" if not first_line.startswith("#") else stripped
    return f"## {ch.title}\n{stripped}"


_STANDALONE_TOC_RE = re.compile(r"(?im)^\s*(?:#{1,4}\s*)?mục\s+lục\s*$")


def _strip_boilerplate(text: str) -> str:
    """Remove any sentence or heading containing front/back-matter boilerplate regardless of line length."""
    if not text:
        return ""
    kept_lines: list[str] = []
    for ln in text.splitlines():
        if _STANDALONE_TOC_RE.match(ln.strip()):
            continue
        if re.match(r"^#{1,4}\s+", ln.strip()):
            if any(pat.search(ln) for _, pat in BOILERPLATE_PATTERNS):
                continue
            kept_lines.append(ln)
            continue
        hits = [lbl for lbl, pat in BOILERPLATE_PATTERNS if pat.search(ln)]
        if not hits:
            kept_lines.append(ln)
            continue
        sents = re.split(r"(?<=[.!?…])\s+", ln)
        clean_sents = [
            s for s in sents
            if not any(pat.search(s) for _, pat in BOILERPLATE_PATTERNS)
        ]
        if clean_sents:
            kept_lines.append(" ".join(clean_sents))
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept_lines)).strip()


def _split_md_sections_preserve(md: str) -> list[tuple[str, str]]:
    """Split markdown text into `(heading_line, body)` sections (heading `""` for preamble)."""
    lines = (md or "").splitlines()
    sections: list[tuple[str, list[str]]] = []
    cur_head = ""
    cur_body: list[str] = []
    for ln in lines:
        if re.match(r"^##\s+\S", ln):
            if cur_head or cur_body:
                sections.append((cur_head, cur_body))
            cur_head = ln
            cur_body = []
        else:
            cur_body.append(ln)
    if cur_head or cur_body:
        sections.append((cur_head, cur_body))
    return [(h, "\n".join(b).strip()) for h, b in sections]


def _coalesce_short_chapters(
    chapters: list[IndexedChapter],
    max_words: int = 1800,
    max_group: int = 4,
) -> list[list[IndexedChapter]]:
    """Group consecutive short chapters (<600w) into coalesced batches to slash L1 LLM calls."""
    groups: list[list[IndexedChapter]] = []
    buf: list[IndexedChapter] = []
    buf_w = 0
    for ch in chapters:
        is_short = ch.word_count < 600
        if is_short and buf and len(buf) < max_group and (buf_w + ch.word_count) <= max_words:
            buf.append(ch)
            buf_w += ch.word_count
        elif is_short and not buf:
            buf = [ch]
            buf_w = ch.word_count
        else:
            if buf:
                groups.append(buf)
                buf, buf_w = [], 0
            if is_short:
                buf = [ch]
                buf_w = ch.word_count
            else:
                groups.append([ch])
    if buf:
        groups.append(buf)
    return groups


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
            attempt_holder = {
                "count": 0,
                "last_words": 0,
                "last_truncated": False,
                "asked": length_spec["value"] if (length_spec and length_spec.get("value")) else 0,
            }

            def _gen(temp: float, mtoks: int) -> dict[str, Any]:
                attempt_holder["count"] += 1
                cur_req = request
                cur_len = length_text
                if (
                    attempt_holder["count"] > 1
                    and attempt_holder["last_truncated"]
                    and attempt_holder["last_words"] < 30
                ):
                    cur_req = f"{cur_req} QUAN TRỌNG: Suy nghĩ thật ngắn gọn (tối đa 3 câu) để dành trọn vẹn token viết thẳng bản tóm tắt hoàn chỉnh."
                elif (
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
                attempt_holder["last_truncated"] = bool(out.get("truncated"))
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
            parsed_len_any = length_spec or (parse_length_request(length_text) if length_text else None)
            if parsed_len_any and parsed_len_any.get("unit") == "word":
                tw_raw = int(parsed_len_any.get("value") or parsed_len_any.get("max") or 0)
                eff_base_mtoks = (
                    min(int(self.config.max_output_tokens), 4096, max(1536, int(tw_raw * 3.0 + 1000)))
                    if tw_raw > 0
                    else min(int(self.config.max_output_tokens), 4096)
                )
            else:
                eff_base_mtoks = min(int(self.config.max_output_tokens), 4096)
            eff_cap_mtoks = min(int(self.config.max_output_tokens), 4096)
            res, ver = call_with_retry(
                _gen,
                ver_fn,
                base_temperature=self.config.temperature,
                base_max_tokens=eff_base_mtoks,
                max_tokens_cap=eff_cap_mtoks,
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
        is_chaptered = meta.structure_type == "chaptered" and len(body_chapters) >= 2
        is_thin = bool(getattr(meta, "is_thin_or_toc_only", False)) or body_words < 1500
        is_toc_only = bool(getattr(meta, "is_thin_or_toc_only", False))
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
        elif meta.est_tokens >= 32_768:
            resolved_target = 1950
            length_hint = "khoảng 1700 đến 2300 từ"
        elif meta.est_tokens >= 16_384:
            resolved_target = max(1000, min(1600, int(body_words * 0.11)))
            length_hint = f"khoảng {int(resolved_target * 0.88)} đến {int(resolved_target * 1.15)} từ"
        elif meta.est_tokens >= 8_000:
            resolved_target = max(650, min(1050, int(body_words * 0.11)))
            length_hint = f"khoảng {int(resolved_target * 0.88)} đến {int(resolved_target * 1.15)} từ"
        elif meta.est_tokens >= 4_000:
            resolved_target = max(420, min(750, int(body_words * 0.14)))
            length_hint = f"khoảng {resolved_target} từ"
        else:
            resolved_target = max(240, min(550, int(body_words * 0.18)))
            length_hint = f"khoảng {resolved_target} từ"

        if is_thin and target_words is None and not custom_spec:
            resolved_target = min(resolved_target, max(150, min(260, int(body_words * 0.45))))
            length_hint = f"khoảng {resolved_target} từ"

        genre_note = _genre_guidance(meta.genre)
        if is_thin:
            genre_note += (
                " CHỈ tóm tắt đúng thông tin có sẵn trong văn bản gốc, "
                "KHÔNG tự suy diễn thêm nội dung hay chương mục không có trong nguồn."
            )
        chapter_blocks = [
            _strip_boilerplate(book_index.chapter_text(ch.chapter_id))
            if not is_chaptered
            else _format_chapter_block(ch, _strip_boilerplate(book_index.chapter_text(ch.chapter_id)))
            for ch in body_chapters
        ]
        full_body_text = "\n\n".join(chapter_blocks)

        l1_cache_hit = False
        route = "fast_path_single_shot"
        final_summary = ""
        last_artifacts: list[str] = []
        last_truncated = False
        single_chap_multi_chunk = False

        # Dedicated clean single-shot path for TOC-only / catalog-only books (`tuong-tu-ac-quy`, `206-bai-thuoc`).
        # Trigger even when benchmark/API passes a default `target_words` or `custom_request` so 8B never pads a TOC by hallucinating!
        if is_toc_only:
            max_toc_words = max(600, int((int(self.config.max_model_len) - 1800) * 0.35))
            toc_src = full_body_text
            toc_words = toc_src.split()
            if len(toc_words) > max_toc_words:
                head_n = int(max_toc_words * 0.65)
                tail_n = max(50, max_toc_words - head_n)
                toc_src = " ".join(toc_words[:head_n]) + "\n...\n" + " ".join(toc_words[-tail_n:])
            toc_target = max(160, min(260, int(target_words) if (target_words is not None and target_words <= 320) else 220))
            toc_req = (
                f"Tên sách: {meta.title}. "
                "Văn bản nguồn chỉ là mục lục/danh mục ngắn, KHÔNG có nội dung chi tiết từng mục. "
                "Hãy nêu rõ ĐÚNG 1 câu mở đầu rằng nguồn chỉ cung cấp mục lục/danh mục của sách, sau đó gom chính xác các mục "
                "thành nhóm chủ đề lớn theo thứ tự. TUYỆT ĐỐI KHÔNG tự bịa cốt truyện/công dụng, KHÔNG gọi danh mục bài thuốc hay mục lục là tập thơ, "
                "KHÔNG lặp lại câu lưu ý, KHÔNG tự đặt tiêu đề `Phần 1`/`Phần 2`. "
                f"Viết hoàn toàn bằng tiếng Việt, độ dài khoảng {max(120, toc_target - 40)} đến {toc_target + 20} từ."
            )
            toc_res = self._summarize_with_split(
                toc_src,
                request=toc_req,
                length_text=f"khoảng {toc_target} từ",
                stage="mode2_fast_path",
                call_logs=call_logs,
                retry_on_length=False,
            )
            final_summary = _strip_synthetic_part_headings(strip_artifacts(toc_res.get("summary") or ""))
            last_artifacts = toc_res.get("artifacts") or []
            last_truncated = bool(toc_res.get("truncated"))
            route = "toc_only_single_shot"

        # Route 1: Dynamic Fast-Path Single-Shot safely clamped to active max_model_len
        fp_think_mode = resolve_think_mode(self.config, "mode2_fast_path")
        if fp_think_mode in ("off_clean", "lite"):
            eff_fast_max = min(int(self.config.fast_path_max_tokens * 1.35), int(self.config.max_model_len * 0.66))
            est_prompt_toks = int(body_words * 1.38 + 400)
        else:
            eff_fast_max = min(int(self.config.fast_path_max_tokens), int(self.config.max_model_len * 0.65))
            est_prompt_toks = estimate_tagged_tokens([full_body_text])
        # Never enter single-shot fast-path when caller explicitly set fast_path_max_tokens very small (<=500)
        if self.config.fast_path_max_tokens <= 500:
            eff_fast_max = int(self.config.fast_path_max_tokens)
        if not final_summary and est_prompt_toks <= eff_fast_max:
            if is_chaptered:
                toc_str = ", ".join(ch.title for ch in body_chapters[:80])
                req_text = (
                    f"{genre_note} "
                    f"Trình bày ĐẦY ĐỦ TẤT CẢ các phần/chương sau bằng tiêu đề Markdown `## <Tên chương>` theo ĐÚNG trình tự, "
                    f"không bỏ sót chương nào: {toc_str}. "
                    f"Độ dài: {length_hint}."
                )
            else:
                req_text = (
                    f"{genre_note} "
                    f"Sách này là văn bản liền mạch không chia chương đánh số: hãy viết bản tóm tắt trôi chảy theo đúng trình tự từ đầu đến cuối "
                    f"(có thể chia tối đa 3–5 tiêu đề chủ đề thật theo nội dung, TUYỆT ĐỐI KHÔNG tự đặt nhãn `## Phần 1`, `## Phần 2` hay nhắc 'Trong Phần 2...'). "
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
                severe_length_collapse = (resolved_target >= 400 and fp_len_comp < 0.50)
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
                    if not is_chaptered:
                        final_summary = _strip_synthetic_part_headings(final_summary)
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
                    comb_words = max(1, len(combined.split()))
                    # Never ask reduce to expand past the combined map notes (prevents 14K-char bloat loops!)
                    eff_reduce_w = min(int(target_w), max(100, int(comb_words * 0.85)))
                    out = self._summarize_with_split(
                        f"[{title}]\n{combined}",
                        request=(
                            f"{genre_note} Hợp nhất các đoạn thành bản tóm tắt mạch lạc cho {title} khoảng {eff_reduce_w} từ. "
                            f"KHÔNG lặp lại ý và KHÔNG viết dài vượt quá {int(eff_reduce_w * 1.25)} từ."
                        ),
                        length_text=f"khoảng {eff_reduce_w} từ",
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

            cid_to_pos = {ch.chapter_id: i for i, ch in enumerate(body_chapters)}
            total_bch = max(1, len(body_chapters))
            enable_anchors = bool(getattr(self.config, "mode2_enable_extract_anchors", True))
            anchors_by_cid: dict[int, list[str]] = {}

            def _display_label(ch: IndexedChapter) -> str:
                if is_chaptered:
                    return ch.title
                return _neutral_seq_label(cid_to_pos.get(ch.chapter_id, 0), total_bch)

            def _record_anchors(cid: int, src_txt: str, sum_txt: str, cited_sents: list[str] | None) -> None:
                if not enable_anchors:
                    return
                anchors_by_cid[cid] = extract_verbatim_anchors(
                    src_txt,
                    sum_txt,
                    cited_sents=cited_sents,
                    max_words=240,
                )

            def map_one_chapter(ch: IndexedChapter) -> tuple[int, str]:
                ch_target = _chapter_target_words(ch)
                ch_chunks = book_index.chunks_for_chapter(ch.chapter_id)
                lbl = _display_label(ch)
                if len(ch_chunks) <= 1:
                    chunk_txt = ch_chunks[0].text if ch_chunks else book_index.chapter_text(ch.chapter_id)
                    req_c = f"[{lbl}] {genre_note} Tóm tắt trọn ý chính của đoạn này khoảng {ch_target} từ."
                    out = self._summarize_with_split(
                        f"[{lbl}]\n{chunk_txt}",
                        request=req_c,
                        length_text=f"khoảng {ch_target} từ",
                        stage=f"mode2_l1_ch{ch.chapter_id}",
                        call_logs=call_logs,
                    )
                    clean_s = _strip_boilerplate(strip_artifacts(out["summary"]))
                    _record_anchors(ch.chapter_id, chunk_txt, clean_s, out.get("evidence_sentences"))
                    return ch.chapter_id, clean_s

                if single_chap_multi_chunk:
                    # Single-chapter multi-chunk book (e.g. flat novel / anthology): map each chunk
                    # proportionally and assemble sequential `## Phần 1..K` sections without a 420w crush!
                    n_groups = min(8, max(2, math.ceil(len(ch_chunks) / 3)))
                    grp_w = max(200, min(480, int(resolved_target / n_groups * 1.15)))
                    sub_target = max(140, min(320, int(resolved_target / len(ch_chunks) * 1.35)))
                    sub_notes = self.client.map_parallel(
                        lambda pair: self._summarize_with_split(
                            f"[{lbl} - Đoạn {pair[0] + 1}/{len(ch_chunks)}]\n{pair[1].text}",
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
                            f"[{lbl} - Phần {pair[0] + 1}/{len(buckets)}]\n" + "\n\n".join(pair[1]),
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
                        f"[{lbl} - Đoạn {pair[0] + 1}/{len(ch_chunks)}]\n{pair[1].text}",
                        request=f"{genre_note} Tóm tắt chi tiết cốt lõi đoạn này của {lbl} khoảng {sub_target} từ.",
                        length_text=f"khoảng {sub_target} từ",
                        stage=f"mode2_l1_ch{ch.chapter_id}_p{pair[0] + 1}",
                        call_logs=call_logs,
                    ),
                    list(enumerate(ch_chunks)),
                )
                clean_subs = [_strip_boilerplate(strip_artifacts(s.get("summary") or "")) for s in sub_notes]
                clean_subs = [s for s in clean_subs if s.strip()]
                all_cited_sents: list[str] = []
                for s_obj in sub_notes:
                    all_cited_sents.extend(s_obj.get("evidence_sentences") or [])
                merged_ch = _hierarchical_reduce_notes(lbl, clean_subs, ch_target, f"mode2_l1_ch{ch.chapter_id}")
                _record_anchors(
                    ch.chapter_id,
                    "\n\n".join(ck.text for ck in ch_chunks),
                    merged_ch,
                    all_cited_sents,
                )
                return ch.chapter_id, merged_ch

            if missing_chapters:
                base_coalesce = int(getattr(self.config, "mode2_coalesce_max_words", 1800) or 1800)
                # Shallow Anchored Pyramid: coalesce chapters/flat segments up to ~6.5K words on 32K ctx (~8-12 Map calls)
                coarse_words = min(6500, max(base_coalesce, int((int(self.config.max_model_len) - 2200) * 0.36)))
                if len(body_chapters) > 6 and len(missing_chapters) > 1:
                    batches = _coalesce_short_chapters(missing_chapters, max_words=coarse_words, max_group=6)
                else:
                    batches = [[ch] for ch in missing_chapters]

                def _map_batch(batch: list[IndexedChapter]) -> list[tuple[int, str]]:
                    if len(batch) == 1:
                        return [map_one_chapter(batch[0])]
                    # Coalesced multi-short-chapter map: 1 LLM call preserving every `## <Title>` heading!
                    combined_src = "\n\n".join(
                        f"## {ch.title}\n{_strip_boilerplate(book_index.chapter_text(ch.chapter_id))}"
                        for ch in batch
                    )
                    per_ch_targets = [_chapter_target_words(ch) for ch in batch]
                    total_bw = sum(per_ch_targets)
                    titles_list = "; ".join(ch.title for ch in batch)
                    out = self._summarize_with_split(
                        combined_src,
                        request=(
                            f"{genre_note} Tóm tắt súc tích từng chương dưới đây theo ĐÚNG trình tự, "
                            f"BẮT BUỘC giữ nguyên mỗi tiêu đề `## <Tên chương>` ({titles_list}). "
                            f"Tổng độ dài khoảng {total_bw} từ."
                        ),
                        length_text=f"khoảng {total_bw} từ",
                        stage=f"mode2_l1_ch{batch[0].chapter_id}_b{len(batch)}",
                        call_logs=call_logs,
                    )
                    raw_batch = _strip_boilerplate(strip_artifacts(out.get("summary") or ""))
                    parsed_secs = _split_md_sections_preserve(raw_batch)
                    # Map parsed sections back to exact chapter_ids by order/title
                    results_list: list[tuple[int, str]] = []
                    sec_bodies = [(h, b) for h, b in parsed_secs if b.strip()]
                    if len(sec_bodies) == len(batch):
                        for ch, (_, b) in zip(batch, sec_bodies):
                            results_list.append((ch.chapter_id, b))
                    else:
                        # Fallback: attach matched headings or map individually when model merged headings
                        matched_by_idx: dict[int, str] = {}
                        for h, b in sec_bodies:
                            h_low = h.lstrip("# ").strip().lower()
                            for bi_idx, ch in enumerate(batch):
                                if bi_idx not in matched_by_idx and ch.title.lower()[:14] in h_low:
                                    matched_by_idx[bi_idx] = b
                                    break
                        if len(matched_by_idx) == len(batch):
                            for bi_idx, ch in enumerate(batch):
                                results_list.append((ch.chapter_id, matched_by_idx[bi_idx]))
                        else:
                            for ch in batch:
                                results_list.append(map_one_chapter(ch))
                    return results_list

                batch_results = self.client.map_parallel(_map_batch, batches)
                new_cache: dict[str, str] = {}
                for b_list in batch_results:
                    for cid, note in b_list:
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
                    if is_chaptered:
                        g_label = f"{g_items[0][1]} — {g_items[-1][1]}" if len(g_items) > 1 else g_items[0][1]
                        g_body = "\n\n".join(f"### {t}\n{_clean_chapter_note_heading(t, n)}" for _, t, n in g_items)
                        r_req = (
                            f"Hợp nhất nội dung nhóm chương ({g_label}) theo đúng trình tự bằng tiếng Việt tự nhiên, "
                            f"GIỮ NGUYÊN từng tiêu đề con `### <Tên chương>` cho mọi chương trong nhóm (mỗi chương 1–3 câu súc tích), "
                            f"giữ giọng trung lập ('Theo tác giả...', không lặp giọng tuyên truyền hay cảm tính), khoảng {grp_target} từ."
                        )
                    else:
                        g_label = _neutral_seq_label(g_idx, len(groups))
                        g_body = "\n\n".join(_strip_synthetic_part_headings(_clean_chapter_note_heading(t, n)) for _, t, n in g_items)
                        r_req = (
                            f"Hợp nhất mạch lạc các đoạn ghi chú theo đúng trình tự ({g_label}) bằng tiếng Việt tự nhiên, "
                            f"KHÔNG tự đặt nhãn `Phần 1/Phần 2`, giữ chính xác tên riêng và vai trò nhân vật, "
                            f"giữ giọng trung lập ('Theo tác giả...', không cảm tính), khoảng {grp_target} từ."
                        )
                    out = self._summarize_with_split(
                        g_body,
                        request=r_req,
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

            # Stage L3: Structural Markdown Assembly + Cohesive Editorial Polish (eliminates choppiness & repetition)
            if single_chap_multi_chunk and len(assembled_items) == 1:
                only_note = assembled_items[0][2].strip()
                draft_md = only_note if re.search(r"(?m)^##\s+", only_note) else f"## {assembled_items[0][1]}\n{only_note}"
            elif not is_chaptered:
                # Flat book: assemble notes chronologically WITHOUT inventing synthetic `## Phần 1/2` labels!
                flat_notes = [
                    _strip_synthetic_part_headings(_clean_chapter_note_heading(t, n))
                    for _, t, n in assembled_items
                    if (n or "").strip()
                ]
                draft_md = "\n\n".join(flat_notes).strip()
            else:
                structured_sections = [
                    f"## {t}\n{_clean_chapter_note_heading(t, n)}"
                    for _, t, n in assembled_items
                ]
                draft_md = "\n\n".join(structured_sections).strip()
            draft_words = len(draft_md.split())
            if is_chaptered and l2_round == 0 and draft_words > 1.35 * resolved_target and 1 < len(assembled_items) <= 45:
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

            if enable_anchors:
                for cid, _, note in assembled_items:
                    if cid not in anchors_by_cid:
                        _record_anchors(cid, book_index.chapter_text(cid), note, None)

            def _build_anchor_block(items_subset: list[tuple[int, str, str]], max_total_w: int = 1200) -> str:
                if not enable_anchors or not items_subset:
                    return ""
                per_item_w = max(55, min(200, int(max_total_w / max(1, len(items_subset)))))
                parts: list[str] = []
                used_w = 0
                for cid, title, _ in items_subset:
                    ans = anchors_by_cid.get(cid) or []
                    if not ans:
                        continue
                    kept: list[str] = []
                    cur_w = 0
                    for s in ans:
                        sw = len(s.split())
                        if kept and cur_w + sw > per_item_w:
                            break
                        kept.append(s)
                        cur_w += sw
                    if kept:
                        lbl_a = title if is_chaptered else "Nguyên văn cốt lõi"
                        parts.append(f"- [{lbl_a}]: " + " | ".join(kept))
                        used_w += cur_w
                        if used_w >= max_total_w:
                            break
                if not parts:
                    return ""
                return "\n\n[DẪN CHỨNG NGUYÊN VĂN CỐT LÕI (Extract-S) — bảo toàn chính xác tên riêng, năm, con số, nguyên lý/định lý]\n" + "\n".join(parts)

            enable_polish = bool(getattr(self.config, "mode2_enable_l3_polish", True))
            polish_budget_toks = int(self.config.max_model_len * 0.48)
            anchor_block_all = _build_anchor_block(assembled_items, max_total_w=min(1400, max(400, int(self.config.max_model_len * 0.08))))
            polish_input = f"{draft_md}{anchor_block_all}" if anchor_block_all else draft_md
            polish_in_words = len(polish_input.split())
            can_polish = (
                enable_polish
                and draft_md.strip()
                and int(polish_in_words * 1.40 + 600) <= polish_budget_toks
                and (not is_thin)
                and (draft_words >= 80)
                and (not single_chap_multi_chunk)
            )
            if can_polish:
                if is_chaptered:
                    titles_list = [t for _, t, _ in assembled_items[:45]]
                    titles_hint = "; ".join(titles_list)
                    synth_req = (
                        f"{genre_note} Hiệu đính và tổng hợp bản nháp dưới đây thành bản tóm tắt xuất bản mạch lạc, súc tích: "
                        f"BẮT BUỘC giữ nguyên ĐẦY ĐỦ các tiêu đề `## <Tên chương>` theo ĐÚNG trình tự gốc ({titles_hint}); "
                        f"phủ đều từ ĐẦU đến CUỐI sách (không bỏ sót mở đầu hay kết cục); cắt bỏ hoàn toàn ý hoặc ví dụ lặp lại giữa các chương; "
                        f"đối chiếu mục [DẪN CHỨNG NGUYÊN VĂN CỐT LÕI] để giữ chính xác tên riêng, vai trò nhân vật (ai làm gì với ai), mốc năm, số liệu và các nguyên lý/danh sách đánh số; "
                        f"TUYỆT ĐỐI KHÔNG suy diễn chi tiết không có trong ghi chú. Độ dài: {length_hint}."
                    )
                else:
                    titles_list = []
                    synth_req = (
                        f"{genre_note} Hợp nhất các ghi chú theo trình tự dưới đây thành một bản tóm tắt liền mạch, tự nhiên, "
                        f"giàu thông tin nhưng KHÔNG lặp ý (có thể đặt tối đa 3–5 tiêu đề chủ đề thật theo nội dung, "
                        f"TUYỆT ĐỐI KHÔNG tự đặt nhãn `## Phần 1`, `## Phần 2` hay viết 'Trong Phần 2...'). "
                        f"Phủ đều từ ĐẦU đến CUỐI sách (không bỏ sót mở đầu hay kết cục); đối chiếu mục [DẪN CHỨNG NGUYÊN VĂN CỐT LÕI] "
                        f"để giữ chính xác tên riêng, vai trò nhân vật (ai làm gì với ai), mốc năm, số liệu và nguyên lý; "
                        f"TUYỆT ĐỐI KHÔNG suy diễn chi tiết không có trong ghi chú. Độ dài: {length_hint}."
                    )
                synth_res = self._summarize_with_split(
                    polish_input,
                    request=synth_req,
                    length_text=length_hint,
                    stage="mode2_l3_synthesis",
                    call_logs=call_logs,
                    retry_on_length=(resolved_target >= 400),
                )
                polished = _strip_boilerplate(strip_artifacts(synth_res.get("summary") or ""))
                if not is_chaptered:
                    polished = _strip_synthetic_part_headings(polished)
                polish_ok = (
                    bool(polished)
                    and not is_degenerate(polished)
                    and len(polished.split()) >= max(80, int(0.72 * resolved_target))
                    and (not is_chaptered or _check_headings_preserved(polished, titles_list, min_ratio=0.95))
                )
                if polish_ok:
                    chosen_summary = polished
                    chosen_res = synth_res
                    # Decision-model Draft-vs-Polish gate (+ optional Decider-gated 14B cascade)
                    if (
                        self.decider is not None
                        and self.decider.enabled
                        and self.config.decider_mode != "off"
                    ):
                        fb_len = len(full_body_text)
                        if fb_len <= 12000:
                            src_digest = full_body_text
                        else:
                            mid_p = max(4000, (fb_len // 2) - 2000)
                            src_digest = (
                                f"{full_body_text[:4000]}\n...\n"
                                f"{full_body_text[mid_p : mid_p + 4000]}\n...\n"
                                f"{full_body_text[-4000:]}"
                            )
                        j_draft, j_pol = self.decider.judge_pair(src_digest, draft_md, polished)
                        if j_draft is not None and j_pol is not None:
                            pol_degraded = (
                                j_pol["coverage"] < j_draft["coverage"] - 0.5
                                or j_pol["faithfulness"] < j_draft["faithfulness"] - 0.5
                            )
                            accept_thr = float(getattr(self.config, "decider_cascade_accept", 3.8) or 3.8)
                            can_cascade = bool(
                                self.config.synth_server
                                and getattr(self.config, "decider_cascade_enabled", False)
                                and (pol_degraded or j_pol["core_mean"] < accept_thr)
                            )
                            if can_cascade:
                                try:
                                    c14_res = self.client.summarize_think(
                                        [polish_input],
                                        request=synth_req,
                                        style="sach",
                                        length_text=length_hint,
                                        temperature=self.config.temperature,
                                        max_tokens=min(int(self.config.max_output_tokens), 4096),
                                        force_synth=True,
                                        stage="mode2_l3_cascade14b",
                                        call_logs=call_logs,
                                    )
                                    c14_pol = _strip_boilerplate(strip_artifacts(c14_res.get("summary") or ""))
                                    if not is_chaptered:
                                        c14_pol = _strip_synthetic_part_headings(c14_pol)
                                    c14_ok = (
                                        bool(c14_pol)
                                        and not is_degenerate(c14_pol)
                                        and len(c14_pol.split()) >= max(80, int(0.72 * resolved_target))
                                        and (not is_chaptered or _check_headings_preserved(c14_pol, titles_list, min_ratio=0.95))
                                    )
                                    if c14_ok:
                                        j_14 = self.decider.judge_summary(src_digest, c14_pol)
                                        if j_14 is not None:
                                            best_name, best_sc = max(
                                                [("draft", j_draft["core_mean"]), ("pol8", j_pol["core_mean"]), ("pol14", j_14["core_mean"])],
                                                key=lambda kv: kv[1],
                                            )
                                            if best_name == "pol14":
                                                chosen_summary = c14_pol
                                                chosen_res = c14_res
                                            elif best_name == "draft":
                                                chosen_summary = trim_to_complete_sentence(deduplicate_sentences(draft_md, jaccard_threshold=0.68))
                                                chosen_res = {}
                                except Exception:
                                    if pol_degraded:
                                        chosen_summary = trim_to_complete_sentence(deduplicate_sentences(draft_md, jaccard_threshold=0.68))
                                        chosen_res = {}
                            elif pol_degraded:
                                chosen_summary = trim_to_complete_sentence(deduplicate_sentences(draft_md, jaccard_threshold=0.68))
                                chosen_res = {}
                    final_summary = chosen_summary
                    last_artifacts = chosen_res.get("artifacts") or []
                    last_truncated = bool(chosen_res.get("truncated"))
                else:
                    # Fallback guard: keep deterministic heading-ordered draft with tighter deduplication
                    final_summary = trim_to_complete_sentence(deduplicate_sentences(draft_md, jaccard_threshold=0.68))
            elif enable_polish and not is_thin and not single_chap_multi_chunk and len(assembled_items) >= 3:
                # Plan-then-Parallel-Write: split oversized books into 3-5 contiguous acts written in parallel
                # against their own verbatim Extract-S anchors (zero serial drift!).
                n_acts = min(5, max(3, math.ceil(polish_in_words / max(600, int(polish_budget_toks * 0.45)))))
                act_size = math.ceil(len(assembled_items) / n_acts)
                acts = [assembled_items[i : i + act_size] for i in range(0, len(assembled_items), act_size)]
                act_target = max(220, int(resolved_target / max(1, len(acts))))
                all_act_outline = " | ".join(
                    f"Chặng {ai + 1}: {a[0][1]}" + (f" → {a[-1][1]}" if len(a) > 1 else "")
                    for ai, a in enumerate(acts)
                    if is_chaptered
                ) or f"Gồm {len(acts)} chặng theo đúng trình tự thời gian của sách"

                def _write_act(pair: tuple[int, list[tuple[int, str, str]]]) -> tuple[str, bool]:
                    ai, a_items = pair
                    a_titles_list = [t for _, t, _ in a_items]
                    if is_chaptered:
                        a_body = "\n\n".join(f"## {t}\n{_clean_chapter_note_heading(t, n)}" for _, t, n in a_items)
                        a_titles = "; ".join(a_titles_list)
                        a_req = (
                            f"{genre_note} Bạn đang viết Chặng {ai + 1}/{len(acts)} của bản tóm tắt toàn sách "
                            f"(Bố cục chung: {all_act_outline}). CHỈ viết nội dung thuộc các chương của chặng này ({a_titles}), "
                            f"BẮT BUỘC giữ nguyên ĐẦY ĐỦ tiêu đề `## <Tên chương>`, giữ chính xác tên riêng/năm/con số từ dẫn chứng nguyên văn, "
                            f"KHÔNG nhắc lại các chặng khác. Độ dài khoảng {act_target} từ."
                        )
                    else:
                        a_body = "\n\n".join(_strip_synthetic_part_headings(_clean_chapter_note_heading(t, n)) for _, t, n in a_items)
                        a_req = (
                            f"{genre_note} Bạn đang viết phần thứ {ai + 1}/{len(acts)} theo đúng trình tự của cuốn sách "
                            f"(KHÔNG tự đặt tiêu đề `## Phần 1`, `## Phần 2`, KHÔNG lặp ý từ phần khác). "
                            f"Giữ chính xác tên riêng/năm/con số/nguyên lý từ dẫn chứng nguyên văn. Độ dài khoảng {act_target} từ."
                        )
                    a_anchors = _build_anchor_block(a_items, max_total_w=360)
                    a_res = self._summarize_with_split(
                        f"{a_body}{a_anchors}",
                        request=a_req,
                        length_text=f"khoảng {act_target} từ",
                        stage=f"mode2_l3_act{ai + 1}",
                        call_logs=call_logs,
                        retry_on_length=(act_target >= 280),
                    )
                    txt_a = _strip_boilerplate(strip_artifacts(a_res.get("summary") or ""))
                    if not is_chaptered:
                        txt_a = _strip_synthetic_part_headings(txt_a)
                    act_trunc = bool(a_res.get("truncated"))
                    if (not txt_a) or is_degenerate(txt_a) or (is_chaptered and not _check_headings_preserved(txt_a, a_titles_list, min_ratio=0.95)):
                        # Guarantee zero dropped/reordered chapters on chaptered books!
                        return a_body, False
                    if (
                        (not is_chaptered)
                        and len(a_body.split()) >= act_target
                        and len(txt_a.split()) < max(120, int(0.78 * act_target))
                    ):
                        return trim_to_complete_sentence(deduplicate_sentences(a_body, jaccard_threshold=0.72)), False
                    return txt_a, act_trunc

                act_results = self.client.map_parallel(_write_act, list(enumerate(acts)))
                final_summary = "\n\n".join(a.strip() for a, _ in act_results if a.strip()).strip()
                last_truncated = any(tr for _, tr in act_results)
            elif l2_round == 0 and len(assembled_items) <= 45 and draft_words <= 1.55 * resolved_target:
                final_summary = draft_md
                last_truncated = False
            else:
                titles_hint = "; ".join(t for _, t, _ in assembled_items[:40])
                synth_req = (
                    (
                        f"{genre_note} Tổng hợp liền mạch thành cấu trúc Markdown theo ĐÚNG trình tự các mục/chương "
                        f"({titles_hint}), bảo toàn đầy đủ tên chương và phần kết của chương cuối. "
                        if is_chaptered
                        else f"{genre_note} Hợp nhất mạch lạc theo trình tự, TUYỆT ĐỐI KHÔNG tự đặt nhãn `Phần 1/Phần 2`. "
                    )
                    + f"Tránh lặp lại câu chữ giữa các phần. Độ dài: {length_hint}."
                )
                synth_res = self._summarize_with_split(
                    draft_md,
                    request=synth_req,
                    length_text=length_hint,
                    stage="mode2_l3_synthesis",
                    call_logs=call_logs,
                    retry_on_length=(resolved_target >= 400),
                )
                final_summary = synth_res["summary"]
                if not is_chaptered:
                    final_summary = _strip_synthetic_part_headings(final_summary)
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
                    # Surgical Conclusion Patch: rewrite ONLY the final section instead of the entire 2000w summary!
                    md_secs = _split_md_sections_preserve(final_summary)
                    if md_secs and md_secs[-1][0]:
                        last_head, last_body = md_secs[-1]
                        last_target = max(80, len(last_body.split()))
                        patch_out = self._summarize_with_split(
                            f"[PHẦN KẾT HIỆN TẠI]\n{last_head}\n{last_body}\n\n[CHƯƠNG CUỐI: {body_chapters[-1].title}]\n{tail_source[-3500:]}",
                            request=(
                                f"Chỉ viết lại phần `{last_head}` cho trung thực tuyệt đối với [CHƯƠNG CUỐI], "
                                f"bỏ mọi chi tiết không có trong nguồn. Độ dài khoảng {last_target} từ."
                            ),
                            length_text=f"khoảng {last_target} từ",
                            stage="mode2_conclusion_align",
                            call_logs=call_logs,
                        )
                        patched_last = _clean_chapter_note_heading(
                            last_head.lstrip("# ").strip(),
                            _strip_boilerplate(strip_artifacts(patch_out.get("summary") or "")),
                        )
                        if patched_last and not is_degenerate(patched_last):
                            rebuilt_secs = [
                                (f"{h}\n{b}" if h else b) for h, b in md_secs[:-1]
                            ] + [f"{last_head}\n{patched_last}"]
                            final_summary = "\n\n".join(s for s in rebuilt_secs if s.strip())
                            last_artifacts = patch_out.get("artifacts") or last_artifacts
                    else:
                        old_words = len(final_summary.split())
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
                        if cand_fixed and not is_degenerate(cand_fixed) and len(cand_fixed.split()) >= int(0.75 * max(1, old_words)):
                            final_summary = cand_fixed
                            last_artifacts = fixed.get("artifacts") or last_artifacts

        # Only run surgical L3 polish on non-trivial summaries (>= 150w) or when draft exceeds target
        if not is_chaptered and not single_chap_multi_chunk:
            final_summary = _strip_synthetic_part_headings(final_summary)
        final_summary = trim_to_complete_sentence(
            strip_leaked_cjk(_strip_boilerplate(strip_artifacts(final_summary)), full_body_text)
        )
        _dedup_toks = re.findall(r"[0-9a-zA-ZÀ-ỹ]+", final_summary.lower(), re.UNICODE)
        if len(_dedup_toks) >= 24:
            _g4 = [tuple(_dedup_toks[i : i + 4]) for i in range(len(_dedup_toks) - 3)]
            if _g4 and (1.0 - len(set(_g4)) / len(_g4)) >= 0.04:
                final_summary = trim_to_complete_sentence(deduplicate_sentences(final_summary, jaccard_threshold=0.72))
        decider_meta: dict[str, Any] | None = None
        if (
            self.decider is not None
            and self.decider.enabled
            and self.config.decider_mode != "off"
            and final_summary
            and meta.est_tokens >= self.config.decider_mode2_min_tokens
        ):
            # Selective System One check: full-book section lookup (never blind final 12K chars on flat books!).
            chap_sources = {ch.chapter_id: book_index.chapter_text(ch.chapter_id) for ch in body_chapters}
            chap_titles = {ch.chapter_id: ch.title for ch in body_chapters}
            support_k = int(getattr(self.config, "decider_support_k", 5) or 5)
            d_check = self.decider.faithful_check_scoped(
                final_summary,
                section_sources=chap_sources,
                chapter_titles=chap_titles,
                default_source="",
                threshold=self.config.decider_faithful_threshold,
                k=support_k,
                max_sentences=self.config.decider_max_sentences,
                prioritize_high_risk=True,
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
                    # Surgical section-level patching (up to 4 affected sections in parallel) with verify-before-accept!
                    md_secs = _split_md_sections_preserve(final_summary)
                    flagged_items = d_check["low"][:12]
                    affected_idxs: list[int] = []
                    items_by_sec: dict[int, list[dict[str, Any]]] = {}
                    if len(md_secs) >= 2 and any(h for h, _ in md_secs):
                        for fi in flagged_items:
                            sent_low = (fi.get("sentence") or "").strip().lower()[:60]
                            for si, (_, s_body) in enumerate(md_secs):
                                if sent_low and sent_low in s_body.lower():
                                    items_by_sec.setdefault(si, []).append(fi)
                                    if si not in affected_idxs:
                                        affected_idxs.append(si)
                                    break
                    if affected_idxs:
                        patched_secs = list(md_secs)
                        target_sis = affected_idxs[:4]

                        def _patch_one_sec(si: int) -> tuple[int, str, str | None]:
                            s_head, s_body = md_secs[si]
                            old_low_cnt = len(items_by_sec[si])
                            old_sec_mean = sum(float(x.get("p_true", 0.0)) for x in items_by_sec[si]) / max(1, old_low_cnt)
                            s_flagged = "\n".join(
                                f"- CÂU: {x['sentence']} (p={x['p_true']})\n  NGUỒN GỐC: {' | '.join(x.get('support') or [])[:600]}"
                                for x in items_by_sec[si]
                            )
                            s_target = max(60, len(s_body.split()))
                            rev = self._summarize_with_split(
                                f"[ĐOẠN HIỆN TẠI]\n{s_head}\n{s_body}\n\n[CÂU CẦN SỬA & NGUỒN GỐC]\n{s_flagged}",
                                request=(
                                    "Sửa lại CHỈ các câu bị đánh dấu cho trung thực tuyệt đối với NGUỒN GỐC, "
                                    "bỏ chi tiết suy diễn/không có nguồn và cụm ngoại ngữ không có trong nguồn, giữ nguyên các câu còn lại và giọng trung lập."
                                ),
                                length_text=f"khoảng {s_target} từ",
                                stage="mode2_decider_fix",
                                call_logs=call_logs,
                            )
                            cand_sec = _clean_chapter_note_heading(
                                s_head.lstrip("# ").strip(),
                                _strip_boilerplate(strip_artifacts(rev.get("summary") or "")),
                            )
                            if cand_sec and not is_degenerate(cand_sec) and len(cand_sec.split()) >= int(0.78 * max(1, s_target)):
                                re_chk = self.decider.faithful_check_scoped(
                                    f"{s_head}\n{cand_sec}",
                                    section_sources=chap_sources,
                                    chapter_titles=chap_titles,
                                    threshold=self.config.decider_faithful_threshold,
                                    k=support_k,
                                    max_sentences=16,
                                )
                                if re_chk is not None and (
                                    len(re_chk.get("low") or []) < old_low_cnt
                                    or float(re_chk.get("mean", 0.0)) > old_sec_mean + 0.03
                                ):
                                    return si, s_head, cand_sec
                            return si, s_head, None

                        for si, s_head, cand_sec in self.client.map_parallel(_patch_one_sec, target_sis):
                            if cand_sec is not None:
                                patched_secs[si] = (s_head, cand_sec)
                                decider_meta["revised"] = True
                        if decider_meta["revised"]:
                            final_summary = "\n\n".join(f"{h}\n{b}" if h else b for h, b in patched_secs if b.strip())
                    else:
                        old_low_all = len(d_check["low"])
                        flagged_lines = [
                            f"- CÂU: {x['sentence']} (p={x['p_true']})\n  NGUỒN GỐC: {' | '.join(x.get('support') or [])[:600]}"
                            for x in flagged_items
                        ]
                        rev = self._summarize_with_split(
                            f"[BẢN TÓM TẮT HIỆN TẠI]\n{final_summary}\n\n[CÂU CẦN KIỂM TRA & NGUỒN GỐC]\n" + "\n".join(flagged_lines),
                            request=(
                                "Rà soát và sửa lại CHỈ các câu dưới đây cho trung thực tuyệt đối với NGUỒN GỐC đi kèm, "
                                "bỏ chi tiết suy diễn/không có nguồn, giữ nguyên cấu trúc Markdown và độ dài các phần khác."
                            ),
                            length_text=f"khoảng {len(final_summary.split())} từ",
                            stage="mode2_decider_fix",
                            call_logs=call_logs,
                        )
                        cand_txt = trim_to_complete_sentence(_strip_boilerplate(strip_artifacts(rev.get("summary") or "")))
                        if cand_txt and not is_degenerate(cand_txt) and len(cand_txt.split()) >= int(0.85 * len(final_summary.split())):
                            re_chk_all = self.decider.faithful_check_scoped(
                                cand_txt,
                                section_sources=chap_sources,
                                chapter_titles=chap_titles,
                                threshold=self.config.decider_faithful_threshold,
                                k=support_k,
                                max_sentences=self.config.decider_max_sentences,
                            )
                            if re_chk_all is not None and len(re_chk_all.get("low") or []) < old_low_all:
                                final_summary = cand_txt
                                decider_meta["revised"] = True
                    if decider_meta["revised"]:
                        final_summary = trim_to_complete_sentence(
                            deduplicate_sentences(strip_leaked_cjk(_strip_boilerplate(final_summary), full_body_text))
                        )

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
