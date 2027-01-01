"""Regression tests for BookSum v4.4 harness technical-ceiling fixes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.verifier import verify_conclusion_binary
from src.indexing.bm25 import VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.models import BookIndex, BookMetadata, IndexedChapter, IndexedChunk
from src.modes.aspect import AspectSummarizer, _ground_section_citations
from src.modes.intro import (
    IntroSummarizer,
    _detect_ending_phrase_overlap,
    _is_lazy_negated_audience,
    _strip_audience_lines,
)
from src.modes.query import QuerySummarizer, _audit_query_citations
from src.modes.sequential import SequentialSummarizer


def test_mode1_cascade14b_keeps_audience_and_checks_spoiler() -> None:
    seen_stages: list[str] = []

    class Cascade14IntroClient:
        def summarize_think(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
            st = kwargs.get("stage", "")
            seen_stages.append(st)
            if st == "mode1_intro_cascade14b":
                # 14B returns a good summary that OMITTED the 2 audience lines!
                return {
                    "summary": (
                        "Cuốn sách mở ra bối cảnh phòng thí nghiệm kỳ quái của cô bé Franny và chú chó Igor "
                        "khi chuẩn bị cho buổi trình bày sở thích cá nhân ở lớp học. " * 4
                    ).strip(),
                    "artifacts": [],
                    "truncated": False,
                }
            return {
                "summary": (
                    "Bản nháp 8B giới thiệu sơ lược về Franny và dự án khoa học ở trường. " * 4
                    + "\n\n**Dành cho ai:** Độc giả nhỏ tuổi thích truyện hài.\n"
                    + "**Không dành cho ai:** Người tìm sách giáo khoa kỹ thuật."
                ),
                "artifacts": [],
                "truncated": False,
            }

        def generate_structured(self, sys_p: str, usr_p: str, **kwargs: Any) -> dict[str, Any]:
            st = kwargs.get("stage", "")
            seen_stages.append(st)
            if st == "mode1_spoiler_audit":
                return {"text": "HAS_SPOILER: NO\nKhông tiết lộ kết cục."}
            if st == "mode1_audience_fix":
                return {
                    "text": (
                        "**Dành cho ai:** Bạn đọc trẻ yêu thích truyện thiếu nhi hài hước và sáng tạo.\n"
                        "**Không dành cho ai:** Người muốn tìm tài liệu hướng dẫn kỹ năng quản trị nghiêm túc."
                    )
                }
            return {"text": ""}

    d = BookSumDecider(url="http://mock-decider")
    d.faithful_check_scoped = lambda txt, **kw: {"min": 0.9, "mean": 0.9, "n": 3, "low": [], "unmatched": []}  # type: ignore[method-assign]
    d.judge_summary = lambda src, sm, **kw: (  # type: ignore[method-assign]
        {"coverage": 4.4, "faithfulness": 4.5, "fluency": 4.4, "mean": 4.43, "core_mean": 4.45}
        if "phòng thí nghiệm kỳ quái" in sm
        else {"coverage": 3.2, "faithfulness": 3.3, "fluency": 3.4, "mean": 3.3, "core_mean": 3.25}
    )

    cfg = BookSumV3Config(
        synth_server="http://localhost:8114",
        synth_model="summ-14b",
        decider_url="http://mock-decider",
        decider_cascade_enabled=True,
        decider_cascade_accept=3.8,
    )
    txt = (
        "CHƯƠNG 1. NHÀ CỦA FRANNY\n" + ("Gia đình Stein sống trong ngôi nhà màu hồng và Franny có phòng thí nghiệm riêng. " * 25)
        + "\n\nCHƯƠNG 2. KẾT THÚC\n" + ("Lũ trẻ phối hợp ăn ý cùng nhau trong buổi triển lãm. " * 25)
    )
    bi = BookIndexer().index_text(txt, book_id="fic", title="Franny")
    bi.metadata.genre = "fiction"
    res = IntroSummarizer(Cascade14IntroClient(), cfg, decider=d).summarize(bi)  # type: ignore[arg-type]
    assert res.metadata["has_audience_for"] is True
    assert res.metadata["has_audience_not_for"] is True
    assert "**Dành cho ai:**" in res.summary
    assert "**Không dành cho ai:**" in res.summary
    # `mode1_spoiler_audit` must have run again on `cand_14`!
    assert seen_stages.count("mode1_spoiler_audit") >= 2
    assert res.metadata["decider"]["cascaded"] is True


def test_mode1_skips_spurious_repair_on_audience_lines_and_catches_flashforward() -> None:
    seen_stages: list[str] = []

    class NoRepairClient:
        def summarize_think(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
            seen_stages.append(kwargs.get("stage", ""))
            return {
                "summary": (
                    "Tác phẩm phân tích nguyên tắc quản trị thời gian và tập trung vào ưu tiên cốt lõi trong công việc. " * 4
                    + "\n\n**Dành cho ai:** Người làm quản lý muốn cải thiện hiệu suất.\n"
                    + "**Không dành cho ai:** Người đọc tìm tiểu thuyết giải trí thuần túy."
                ),
                "artifacts": [],
                "truncated": False,
            }

        def generate_structured(self, sys_p: str, usr_p: str, **kwargs: Any) -> dict[str, Any]:
            seen_stages.append(kwargs.get("stage", ""))
            return {"text": ""}

    # Verify `_strip_audience_lines` excludes meta audience lines before NLI check
    checked_inputs: list[str] = []
    d = BookSumDecider(url="http://mock-decider")

    def fake_fc(txt: str, **kw: Any) -> dict[str, Any]:
        checked_inputs.append(txt)
        return {"min": 0.88, "mean": 0.90, "n": 4, "low": [], "unmatched": []}

    d.faithful_check_scoped = fake_fc  # type: ignore[method-assign]
    d.judge_summary = lambda src, sm, **kw: {"coverage": 4.2, "faithfulness": 4.3, "fluency": 4.2, "mean": 4.23, "core_mean": 4.25}  # type: ignore[method-assign]

    bi = BookIndexer().index_text("Quản trị thời gian hiệu quả giúp tập trung vào việc quan trọng. " * 60, book_id="nf", title="Quản Trị")
    IntroSummarizer(NoRepairClient(), BookSumV3Config(decider_url="http://mock-decider"), decider=d).summarize(bi)  # type: ignore[arg-type]
    assert checked_inputs and "**Không dành cho ai:**" not in checked_inputs[0]
    assert "mode1_decider_repair" not in seen_stages

    # Verify lazy negation detector & flash-forward prologue skip + paraphrased ending overlap
    assert _is_lazy_negated_audience(
        "**Dành cho ai:** độc giả trẻ yêu thích khoa học viễn tưởng và tình huống hài hước",
        "**Không dành cho ai:** người không thích truyện khoa học viễn tưởng hoặc không muốn đọc câu chuyện hài hước",
    ) is True
    assert _is_lazy_negated_audience(
        "**Dành cho ai:** độc giả trẻ yêu thích truyện hài",
        "**Không dành cho ai:** người tìm tài liệu hướng dẫn kỹ năng quản trị",
    ) is False

    ff_txt = (
        "17. NÀO, VÀO BẾP THÔI! Sau khi điệu nhảy của Erin nghiền nát robot thành mảnh vụn, Franny hàn thành lò nướng bánh. " * 4
        + "\nBản quyền tiếng Việt © 2012 Alpha\n"
        + "1. NHÀ CỦA FRANNY\n"
        + ("Gia đình Stein sống trong ngôi nhà màu hồng và Franny có phòng thí nghiệm ở tầng áp mái. " * 30)
        + "\n\n16. TRẬN CHIẾN CUỐI\n"
        + ("Erin vũ công Ai Len đạp dồn dập lên con robot khiến nó bị san bằng và vỡ vụn hoàn toàn. " * 15)
    )
    bi_ff = BookIndexer().index_text(ff_txt, book_id="ff", title="Franny")
    bi_ff.metadata.genre = "fiction"
    sliced_ff, _, _ = IntroSummarizer(NoRepairClient(), BookSumV3Config())._slice_for_intro(bi_ff)  # type: ignore[arg-type]
    assert "17. NÀO" not in sliced_ff
    assert "NHÀ CỦA FRANNY" in sliced_ff

    ending_tail = "Erin nói nốt và như vũ công Ai Len đạp dồn dập lên con robot khiến nó bị san bằng và vỡ vụn."
    spoiled_paraphrase = "Sau khi điệu nhảy của Erin nghiền nát robot, Franny hàn lại thành chiếc lò nướng bánh."
    assert _detect_ending_phrase_overlap(spoiled_paraphrase, ending_tail)


def test_mode3_preserves_part_citations_and_direct_14b_option() -> None:
    text = "Tác giả trình bày phương pháp OKRs [Phần 1], [Phần 2] và [Chương 4], nhưng bỏ [Chương 99] và giữ Phần 5 trong văn xuôi."
    grounded, removed, chaps = _ground_section_citations(
        text,
        allowed_chaps={4},
        valid_toc_nums={3, 4, 5},
        allow_chapter_fallback=False,
        allowed_tags={"Phần 1", "Phần 2", "Chương 4"},
    )
    assert "[Phần 1]" in grounded and "[Phần 2]" in grounded and "[Chương 4]" in grounded
    assert "[Chương 99]" not in grounded
    assert "Phần 5 trong văn xuôi" in grounded
    assert removed == 1
    assert chaps == {4}

    # Direct Mode 3 routes straight to synth_server (`force_synth=True`) without wasting an 8B draft
    calls: list[tuple[str, bool]] = []

    class DirectMode3Stub:
        def summarize_think(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
            calls.append((kwargs.get("stage", ""), bool(kwargs.get("force_synth"))))
            return {"summary": "Tổng hợp trực tiếp 14B chính xác [S1] [S2].", "artifacts": [], "truncated": False}

        def generate_structured(self, sys_p: str, usr_p: str, **kwargs: Any) -> dict[str, Any]:
            return {"text": ""}

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    cfg = BookSumV3Config(
        synth_server="http://localhost:8114",
        synth_model="summ-14b",
        decider_cascade_enabled=True,
        decider_cascade_direct_mode3=True,
    )
    txt = (
        "PHẦN 1: MỞ ĐẦU OKRS\n" + ("Mục tiêu cam kết và mục tiêu nguyện vọng định hướng đội ngũ. " * 25)
        + "\n\nPHẦN 2: THỰC THI\n" + ("Đo lường định kỳ và minh bạch giúp tổ chức tập trung. " * 25)
    )
    bi = BookIndexer().index_text(txt, book_id="okrs", title="Làm Điều Quan Trọng")
    bm25 = VietnameseBM25Index.build(bi.chunks)
    res = AspectSummarizer(DirectMode3Stub(), cfg).summarize(bi, bm25, custom_aspects=["Vận hành OKRs"])  # type: ignore[arg-type]
    assert calls == [("mode3_aspect_1_direct14b", True)]
    assert "[Phần 1]" in res.summary and "[Phần 2]" in res.summary


def test_mode4_and_verifier_max_tokens_and_prose_preservation() -> None:
    meta = BookMetadata(
        book_id="flat_p",
        title="Viết và đọc tiểu thuyết",
        content_sha256="f" * 64,
        page_count=100,
        total_words=12000,
        est_tokens=16200,
        genre="non_fiction",
        structure_type="flat",
    )
    ch2 = IndexedChapter(chapter_id=2, title="Phần 2", section_role="body", page_start=20, page_end=40, word_count=4000)
    ck2 = IndexedChunk(chunk_id="c2", chapter_id=2, chapter_title="Phần 2", chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=20, page_end=40, text="Tác giả phân tích vai trò của chi tiết trong tiểu thuyết.")
    bi = BookIndex(metadata=meta, chapters=[ch2], chunks=[ck2])

    # Unbracketed "Trong Phần 4, ..." in prose must NOT be stripped into "Trong. ..."
    cleaned, _, removed = _audit_query_citations(
        "Trong Phần 4, tác giả mở rộng ý về chi tiết [Phần 2]. Còn [Phần 9] bị loại.",
        [ck2],
        include_pages=False,
        page_count=100,
        is_flat=True,
        book_index=bi,
        allow_synthetic_part=True,
    )
    assert "Trong Phần 4, tác giả" in cleaned
    assert "[Phần 2]" in cleaned
    assert "[Phần 9]" not in cleaned
    assert removed == 1

    # Verify raised max_tokens across `mode4_rel_batch`, `mode4_rel_*`, `mode4_grounding_gate`, and `verify_conclusion`
    seen_mtoks: dict[str, int] = {}

    class TokenCapProbeClient:
        def generate_structured(self, sys_p: str, usr_p: str, **kwargs: Any) -> dict[str, Any]:
            st = kwargs.get("stage", "")
            seen_mtoks[st] = int(kwargs.get("max_tokens") or 0)
            if st == "mode4_query_expand":
                return {"text": "chi tiết tiểu thuyết"}
            if st.startswith("mode4_rel_batch"):
                return {"text": "1: 2"}
            if st == "mode4_grounding_gate":
                return {"text": "ANSWERS_QUERY: YES\nSUPPORTED_BY_EVIDENCE: YES\nVERDICT: SUPPORTED"}
            if st == "verify_conclusion":
                return {"text": "SUPPORTED\nKhớp với nguồn."}
            return {"text": "SCORE: 2"}

        def summarize_think(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
            return {"summary": "Tác giả nhấn mạnh vai trò của chi tiết [S1].", "artifacts": [], "truncated": False}

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    bi_q = BookIndexer().index_text(
        "CHƯƠNG 1\n" + ("Tác giả phân tích chi tiết trong tiểu thuyết hiện đại. " * 30)
        + "\n\nCHƯƠNG 2\n" + ("Tính thành thực quyết định sức sống của nhân vật. " * 30),
        book_id="q_tok",
        title="Tiểu Thuyết",
    )
    bm25_q = VietnameseBM25Index.build(bi_q.chunks)
    QuerySummarizer(TokenCapProbeClient(), BookSumV3Config()).summarize(  # type: ignore[arg-type]
        bi_q, bm25_q, query="Chi tiết đóng vai trò gì trong tiểu thuyết?"
    )
    verify_conclusion_binary(TokenCapProbeClient(), "Kết luận", "Nguồn cuối")  # type: ignore[arg-type]
    assert seen_mtoks.get("mode4_rel_batch_1", 0) >= 1024
    assert seen_mtoks.get("mode4_grounding_gate", 0) >= 768
    assert seen_mtoks.get("verify_conclusion", 0) >= 768


def test_mode2_bucket_length_and_reduce_clamp() -> None:
    seen_targets: dict[str, str] = {}

    class SeqProbeClient:
        def summarize_think(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
            st = kwargs.get("stage", "")
            lt = kwargs.get("length_text") or ""
            seen_targets[st] = lt
            if st == "mode2_fast_path":
                # Return a clean ~760-word non-degenerate summary for a 10K-word / 14K-token book
                topics = [
                    "lập ngân sách", "quỹ dự phòng", "kiểm soát nợ", "tiết kiệm tự động", "chi tiêu thiết yếu",
                    "đầu tư dài hạn", "bảo hiểm rủi ro", "mục tiêu giáo dục", "thu nhập thụ động", "kỷ luật tài chính",
                ]
                verbs = ["xây dựng", "củng cố", "tối ưu", "theo dõi", "phân bổ", "đánh giá", "cân đối", "bảo vệ"]
                sents = [
                    f"Nguyên tắc {i} khuyên gia đình {verbs[i % len(verbs)]} kế hoạch {topics[i % len(topics)]} "
                    f"nhằm đạt mức an toàn số {100 + i} trong giai đoạn {2020 + (i % 6)}."
                    for i in range(1, 38)
                ]
                return {"summary": " ".join(sents), "artifacts": [], "truncated": False}
            return {
                "summary": " ".join(
                    f"Điểm {i} phân tích thói quen tài chính và cách phân bổ chi tiêu hợp lý."
                    for i in range(1, 10)
                ),
                "artifacts": [],
                "truncated": False,
            }

        def generate_structured(self, *a: Any, **kw: Any) -> dict[str, Any]:
            return {"text": "SUPPORTED\nKhớp."}

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    # 10,350-word (~13,972 est_tokens, 4K-16K bucket) must get target <= 1100 (not 1600+!)
    txt_14k = " ".join(
        f"Bài học {i} về tài chính gia đình nhấn mạnh sự minh bạch, lập ngân sách và dự phòng rủi ro hợp lý."
        for i in range(1, 450)
    )
    bi_14k = BookIndexer().index_text(txt_14k, book_id="fam", title="Tiền Của Gia Đình")
    assert 8_000 <= bi_14k.metadata.est_tokens < 16_384
    res = SequentialSummarizer(SeqProbeClient(), BookSumV3Config(verify_conclusion=False)).summarize(bi_14k)  # type: ignore[arg-type]
    assert res.target_words is not None and 650 <= res.target_words <= 1100
    assert res.route == "fast_path_single_shot"

    # Verify `_hierarchical_reduce_notes` clamps reduce target below combined note words (no bloat loop)
    multi_txt = (
        "CHƯƠNG 1: QUẢN LÝ CHI TIÊU\n"
        + " ".join(f"Phần {i} về ngân sách cá nhân và tích lũy dài hạn cho gia đình." for i in range(1, 280))
        + "\n\nCHƯƠNG 2: ĐẦU TƯ AN TOÀN\n"
        + " ".join(f"Phần {i} về quỹ dự phòng khẩn cấp và kiểm soát nợ xấu." for i in range(1, 280))
    )
    bi_multi = BookIndexer(chunk_max_words=1800).index_text(multi_txt, book_id="fam_pyr", title="Tiền Gia Đình")
    seen_targets.clear()
    res_pyr = SequentialSummarizer(
        SeqProbeClient(), BookSumV3Config(verify_conclusion=False, fast_path_max_tokens=400)
    ).summarize(bi_multi)  # type: ignore[arg-type]
    assert res_pyr.route == "chapter_aware_pyramid"
    reduce_lt = [v for k, v in seen_targets.items() if k.endswith("_reduce")]
    assert reduce_lt, f"Expected reduce calls in {seen_targets}"
    for lt in reduce_lt:
        # Combined 3*144w = ~432w -> must clamp to <= ~0.85 * 432 = 367w, NOT ch_target (~598w)!
        num = int("".join(ch for ch in lt if ch.isdigit()) or "0")
        assert 0 < num <= 420, f"Reduce target bloated: {lt}"


def test_clean_eval_bundle_and_ceiling_bracket_helpers(tmp_path: Path) -> None:
    from benchmarks.safe_baselines.clean_eval_bundle import build_clean_bundle
    from scripts.bracket_harness_ceiling import _bootstrap_ci

    raw_dir = tmp_path / "judge_bundle" / "raw_books"
    raw_dir.mkdir(parents=True)
    book_txt = (
        "CHƯƠNG 1: KHỞI ĐẦU\n" + ("Kỷ luật cá nhân tạo nền tảng cho thành công bền vững lâu dài. " * 30)
        + "\n\nCHƯƠNG 2: THỰC HÀNH\n" + ("Mỗi ngày cần thực hiện ba bước rà soát mục tiêu rõ ràng. " * 30)
    )
    (raw_dir / "b1.txt").write_text(book_txt, encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "version": "v1",
                "books": [
                    {"book_id": "b1", "genre": "fiction", "toc_count": 0, "toc_headings": []},
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "probes.json").write_text(
        json.dumps(
            {
                "version": "v1",
                "books": {
                    "b1": {
                        "genre": "fiction",
                        "queries": [
                            {"id": "q1", "answerable": True, "question": "Ba bước rà soát là gì?"},
                            {"id": "q3_unanswerable", "answerable": False, "question": "Kỷ luật cá nhân tạo nền tảng cho thành công bền vững lâu dài"},
                        ],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    summary = build_clean_bundle(tmp_path)
    assert len(summary["genre_synced"]) == 1
    assert summary["genre_synced"][0]["new"] == "non_fiction"
    assert len(summary["toc_synced"]) == 1
    assert summary["toc_synced"][0]["new_toc"] == 2
    assert len(summary["removed_leaked_unanswerable"]) == 1

    obs, lo, hi = _bootstrap_ci([1.0, 0.0, 1.0, -1.0], ["b1", "b1", "b2", "b3"])
    assert -100.0 <= lo <= obs <= hi <= 100.0
