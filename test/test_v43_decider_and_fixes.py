"""Regression tests for BookSum v4.3: Decision-Model (`jev-8b-r2`) upgrades, Decider-gated 14B cascade, and v4.2 forensic fixes."""
from __future__ import annotations

import inspect
from typing import Any

from src.core.config import BookSumV3Config
from src.core.decider import (
    JUDGE_QUESTIONS,
    SCORE_1_5,
    BookSumDecider,
    strip_inline_citations,
)
from src.core.verifier import verify_and_reanchor_citations
from src.indexing.bm25 import VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.models import BookIndex, BookMetadata, IndexedChapter, IndexedChunk
from src.modes.aspect import AspectSummarizer, _resolve_chunk_tag_and_chap
from src.modes.intro import IntroSummarizer, _detect_ending_phrase_overlap
from src.modes.query import QuerySummarizer, _clean_raw_query, _is_meta_unanswerable_query
from src.modes.sequential import SequentialSummarizer


def test_strip_inline_citations_cleans_slots_and_zone_labels() -> None:
    assert "[S1]" not in strip_inline_citations("Tác giả nhấn mạnh vai trò kỷ luật [S1].")
    assert "[S1, S2]" not in strip_inline_citations("Tư duy định hình hành động [S1, S2].")
    assert "[Đầu sách]" not in strip_inline_citations("Mở đầu câu chuyện diễn ra tại làng quê [Đầu sách].")
    assert "[Phần mở đầu]" not in strip_inline_citations("Cuốn sách đặt ra ba câu hỏi lớn [Phần mở đầu].")
    assert "[Chương 3, tr. 12]" not in strip_inline_citations("Tỷ lệ thất bại lên đến 72% [Chương 3, tr. 12].")
    # Preserve exact claim content
    cleaned = strip_inline_citations("Tỷ lệ thất bại là 72% [S1, S2] [Chương 3].")
    assert cleaned == "Tỷ lệ thất bại là 72%."


def test_decider_judge_schema_matches_summ_decide_contract() -> None:
    assert SCORE_1_5 == ["1 - rất kém", "2 - kém", "3 - trung bình", "4 - tốt", "5 - rất tốt"]
    assert set(JUDGE_QUESTIONS.keys()) == {"coverage", "faithfulness", "fluency"}
    assert JUDGE_QUESTIONS["coverage"]["type"] == "score"
    assert JUDGE_QUESTIONS["faithfulness"]["type"] == "score"
    assert JUDGE_QUESTIONS["fluency"]["type"] == "score"

    d = BookSumDecider(url="http://mock-decider")
    seen_states: list[dict[str, Any]] = []

    def fake_ask(state: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]:
        seen_states.append(state)
        assert questions == JUDGE_QUESTIONS
        return {
            "coverage": {"type": "score", "score": 3.0},
            "faithfulness": {"type": "score", "score": 2.5},
            "fluency": {"type": "score", "score": 3.5},
        }

    d.ask = fake_ask  # type: ignore[method-assign]
    res = d.judge_summary("Nguồn gốc đầy đủ.", "Bản tóm tắt.")
    assert res is not None
    assert res["coverage"] == 4.0
    assert res["faithfulness"] == 3.5
    assert res["fluency"] == 4.5
    assert res["core_mean"] == 3.75
    assert "văn bản nguồn" in seen_states[0] and "bản tóm tắt" in seen_states[0]

    # Parallel judge_pair
    d.ask_many = lambda items: [fake_ask(s, q) for s, q in items]  # type: ignore[method-assign]
    ja, jb = d.judge_pair("Nguồn", "A", "B")
    assert ja is not None and jb is not None

    # Graceful None fallback when endpoint unavailable
    d_off = BookSumDecider(url="")
    assert d_off.judge_summary("Nguồn", "Tóm tắt") is None


def test_reanchor_nli_strips_slots_scores_all_and_preserves_multi_tags() -> None:
    d = BookSumDecider(url="http://mock-decider")
    seen_claims: list[str] = []
    seen_k_tags: set[str] = set()

    def fake_ask_many(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
        outs = []
        for state, _ in items:
            seen_claims.append(state["câu tóm tắt"])
            src = " ".join(state["câu nguồn"])
            for i in range(1, 6):
                if f"slot {i}" in src.lower():
                    seen_k_tags.add(f"S{i}")
            # Both S1 and S5 genuinely support the compound claim
            p = 0.85 if ("shirley" in src.lower() or "vicky" in src.lower()) else 0.15
            outs.append({"faithful_sent": {"type": "noul", "noul": p}})
        return outs

    d.ask_many = fake_ask_many  # type: ignore[method-assign]
    ev_map = {
        "S1": "Slot 1 nói về Shirley đối mặt với việc thu hẹp quy mô công ty trong giai đoạn khó khăn.",
        "S2": "Slot 2 mô tả khái niệm chung về lo lắng công việc không có tên nhân vật.",
        "S3": "Slot 3 bàn về thói quen sinh hoạt hàng ngày của nhân viên văn phòng.",
        "S4": "Slot 4 đề cập đến quản lý thời gian hiệu quả hơn.",
        "S5": "Slot 5 kể về Vicky giữ thái độ tích cực và chuyển năng lượng sang tìm việc mới.",
    }
    txt = "Shirley lo lắng khi công ty thu hẹp còn Vicky giữ thái độ tích cực tìm việc mới [S1, S5]."
    out_txt, stats = d.reanchor_citations_nli(txt, ev_map, threshold=0.45, k=5, preserve_multi_tags=True)
    # `[S1, S5]` was cleanly stripped before sending to `jev-8b-r2`
    assert all("[S1" not in c and "[S5" not in c for c in seen_claims)
    # All overlapping slots (S1, S2, S5) were scored; generic S2 never crowded out S5!
    assert {"S1", "S2", "S5"} <= seen_k_tags
    # Both supported tags preserved for cross-chapter synthesis
    assert "[S1]" in out_txt and "[S5]" in out_txt
    assert stats["verified_by_nli"] is True


def test_verify_and_reanchor_non_destructive_when_nli_verified() -> None:
    ev_map = {
        "Chương 1": "Khởi nguồn tư tưởng kỷ luật tự thân và cách rèn luyện thói quen buổi sáng.",
        "Chương 2": "Phân tích chi tiết về mục tiêu dài hạn và kiên trì bền bỉ trong công việc và cuộc sống.",
    }
    # Sentence has stronger lexical overlap with Chương 2, but NLI already verified Chương 1
    txt = "Mục tiêu dài hạn đòi hỏi sự kiên trì bền bỉ trong công việc [Chương 1]."
    kept_txt, _ = verify_and_reanchor_citations(txt, ev_map, reanchor_existing=False, min_inline_hits=2)
    assert "[Chương 1]" in kept_txt and "[Chương 2]" not in kept_txt

    # Phantom tag `[Chương 99]` is still removed even when `reanchor_existing=False`
    txt_bad = "Nội dung kỷ luật thói quen buổi sáng [Chương 99]."
    clean_txt, stats = verify_and_reanchor_citations(txt_bad, ev_map, reanchor_existing=False, min_inline_hits=2)
    assert "[Chương 99]" not in clean_txt
    assert stats["removed_invalid"] == 1


def test_indexer_keeps_explicit_ch17_directive_and_collapses_lopsided_split() -> None:
    body_para = ("Chiến lược bán hàng hiệu quả đòi hỏi chuẩn bị kỹ lưỡng và lắng nghe nhu cầu khách hàng. " * 25).strip()
    sales_txt = (
        f"CHƯƠNG 16. Xử lý những lời chê bai một cách hiệu quả\n\n{body_para}\n\n"
        f"CHƯƠNG 17. Đề nghị khách hàng đưa ra quyết định\n\n{body_para}\n\n"
        f"CHƯƠNG 18. Cung cấp dịch vụ khách hàng tuyệt vời\n\n{body_para}\n"
    )
    bi_sales = BookIndexer().index_text(sales_txt, book_id="sales", title="Thuật Bán Hàng")
    titles = [c.title for c in bi_sales.body_chapters]
    assert any("CHƯƠNG 17" in t for t in titles), f"CHƯƠNG 17 dropped: {titles}"

    # Lopsided 2-section numbered split (e.g. `cua-tiem-hanh-phuc`: 280w vs 5000w, no explicit `Chương`/`Phần`)
    short_sec = ("Hạnh phúc gia đình vốn đa chiều và bắt đầu từ sự lắng nghe. " * 20).strip()
    huge_sec = ("Mỗi người có một cách nhìn riêng về công việc, tình bạn và sự bình yên nội tâm. " * 320).strip()
    lopsided_txt = f"02. Những gam màu hạnh phúc\n\n{short_sec}\n\n06. Hạnh phúc gia đình\n\n{huge_sec}\n"
    bi_lop = BookIndexer().index_text(lopsided_txt, book_id="happy", title="Cửa Tiệm Hạnh Phúc")
    assert bi_lop.metadata.structure_type == "flat"
    assert len(bi_lop.body_chapters) >= 2 or bi_lop.body_chapters[0].title == "Nội dung chính"


def test_mode3_part_never_collides_with_chapter_and_themes_strip_chapter_prefix() -> None:
    meta = BookMetadata(
        book_id="pricing",
        title="Định Giá Thông Minh",
        content_sha256="e" * 64,
        page_count=100,
        total_words=10000,
        est_tokens=13500,
        genre="non_fiction",
        structure_type="chaptered",
    )
    ch_p1 = IndexedChapter(chapter_id=1, title="Phần I: Vấn đề khai thác lợi nhuận", section_role="body", word_count=300)
    ch_c1 = IndexedChapter(chapter_id=2, title="Chương 1: Các nhà sáng tạo lãng phí", section_role="body", word_count=4800)
    ch_p2 = IndexedChapter(chapter_id=3, title="Phần 2: Duy trì", section_role="body", word_count=4900)
    ck_p1 = IndexedChunk(chunk_id="c1", chapter_id=1, chapter_title=ch_p1.title, chunk_index_in_chapter=0, total_chunks_in_chapter=1, word_count=300, text="Tổng quan phần một.")
    ck_c1 = IndexedChunk(chunk_id="c2", chapter_id=2, chapter_title=ch_c1.title, chunk_index_in_chapter=0, total_chunks_in_chapter=1, word_count=4800, text="Nội dung chương một.")
    ck_p2 = IndexedChunk(chunk_id="c3", chapter_id=3, chapter_title=ch_p2.title, chunk_index_in_chapter=0, total_chunks_in_chapter=1, word_count=4900, text="Nội dung phần hai.")
    bi = BookIndex(metadata=meta, chapters=[ch_p1, ch_c1, ch_p2], chunks=[ck_p1, ck_c1, ck_p2])

    t_p1, n_p1 = _resolve_chunk_tag_and_chap(ck_p1, {1}, bi.body_numbered_ordinal_map(), book_index=bi)
    t_c1, n_c1 = _resolve_chunk_tag_and_chap(ck_c1, {1}, bi.body_numbered_ordinal_map(), book_index=bi)
    t_p2, n_p2 = _resolve_chunk_tag_and_chap(ck_p2, {1}, bi.body_numbered_ordinal_map(), book_index=bi)
    assert t_p1 == "Phần I" and n_p1 is None
    assert t_c1 == "Chương 1" and n_c1 == 1
    assert t_p2 == "Phần 2" and n_p2 is None

    # `_extract_auto_themes` strips `Chương 1:` prefixes so literal TOC headings never become aspects
    class ThemeStub:
        def generate_structured(self, sys_p: str, usr_p: str, **kwargs: Any) -> dict[str, Any]:
            return {
                "text": (
                    "1. Khai thác lợi nhuận từ đổi mới sáng tạo\n"
                    "2. Xác định thiện chí chi trả của khách hàng\n"
                    "3. Chiến lược phân khúc thị trường linh hoạt\n"
                    "4. Duy trì kỷ luật nguyên giá trong dài hạn\n"
                    "5. Chương 1: Các nhà sáng tạo lãng phí\n"
                )
            }

    asp = AspectSummarizer(ThemeStub(), BookSumV3Config())  # type: ignore[arg-type]
    themes = asp._extract_auto_themes(bi, {}, [])
    assert not any(t.lower().startswith("chương ") for t in themes), f"Chapter prefix leaked: {themes}"
    assert len(themes) == 4


def test_mode3_decider_gated_14b_cascade_triggers_only_below_threshold() -> None:
    calls_log: list[tuple[str, bool]] = []

    class CascadeStub:
        def summarize_think(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
            fs = bool(kwargs.get("force_synth"))
            calls_log.append((kwargs.get("stage", ""), fs))
            if fs:
                return {"summary": "Bản tổng hợp 14B chất lượng cao và trung thực hơn nhiều [S1] [S2].", "artifacts": [], "truncated": False}
            return {"summary": "Bản nháp 8B hơi ngắn và thiếu ý đối chiếu [S1].", "artifacts": [], "truncated": False}

        def generate_structured(self, sys_p: str, usr_p: str, **kwargs: Any) -> dict[str, Any]:
            return {"text": ""}

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    d = BookSumDecider(url="http://mock-decider")
    d.reanchor_citations_nli = lambda text, ev, **kw: (text, {"reanchored": 0, "checked": 1, "low_support": [], "cited_tags": ["S1"], "verified_by_nli": True})  # type: ignore[method-assign]
    d.judge_summary = lambda src, sm, **kw: (  # type: ignore[method-assign]
        {"coverage": 4.5, "faithfulness": 4.6, "fluency": 4.5, "mean": 4.53, "core_mean": 4.55}
        if "14B" in sm
        else {"coverage": 2.8, "faithfulness": 3.0, "fluency": 3.2, "mean": 3.0, "core_mean": 2.9}
    )

    cfg = BookSumV3Config(
        synth_server="http://localhost:8114",
        synth_model="summ-14b",
        decider_url="http://mock-decider",
        decider_cascade_enabled=True,
        decider_cascade_accept=3.8,
    )
    txt = (
        "CHƯƠNG 1: KHỞI ĐẦU\n" + ("Kỷ luật cá nhân là nền tảng thành công bền vững. " * 25)
        + "\n\nCHƯƠNG 2: PHÁT TRIỂN\n" + ("Đội nhóm mạnh cần mục tiêu rõ ràng và phản hồi liên tục. " * 25)
    )
    bi = BookIndexer().index_text(txt, book_id="casc", title="Cascade Test")
    bm25 = VietnameseBM25Index.build(bi.chunks)
    res = AspectSummarizer(CascadeStub(), cfg, decider=d).summarize(bi, bm25, custom_aspects=["Kỷ luật và đội nhóm"])  # type: ignore[arg-type]
    assert ("mode3_aspect_1", False) in calls_log
    assert ("mode3_aspect_1_cascade14b", True) in calls_log
    assert "14B" in res.summary


def test_mode4_wrapper_strip_meta_abstain_dual_gate_and_flat_pos() -> None:
    raw = (
        "Dựa tuyệt đối vào nội dung cuốn sách, lọc bỏ phần ngoài lề để trả lời truy vấn và "
        "trích dẫn rõ [Chương X] (hoặc [Chương X, tr. Y] nếu có số trang); nếu sách không đề cập "
        "hãy nói rõ không có thông tin (INSUFFICIENT_EVIDENCE): Câu hỏi không có trong sách?"
    )
    cleaned = _clean_raw_query(raw)
    assert cleaned == "Câu hỏi không có trong sách?"
    assert _is_meta_unanswerable_query(cleaned) is True
    assert _is_meta_unanswerable_query("Tên sách, tác giả và NXB là gì?") is False

    # End-to-end meta-unanswerable abstains in 0 LLM calls
    class FailIfCalled:
        def generate_structured(self, *a: Any, **kw: Any) -> dict[str, Any]:
            raise AssertionError("Should abstain deterministically before LLM calls")

    bi = BookIndexer().index_text("Một cuốn sách mẫu về quản trị thời gian. " * 40, book_id="m4", title="Quản trị")
    bm25 = VietnameseBM25Index.build(bi.chunks)
    res_meta = QuerySummarizer(FailIfCalled(), BookSumV3Config()).summarize(bi, bm25, query=raw)  # type: ignore[arg-type]
    assert res_meta.status_code == "INSUFFICIENT_EVIDENCE"
    assert res_meta.route == "meta_unanswerable_abstain"

    # Dual grounding gate abstains when ANSWERS_QUERY: NO
    class DualGateStub:
        def generate_structured(self, sys_p: str, usr_p: str, **kwargs: Any) -> dict[str, Any]:
            st = kwargs.get("stage", "")
            if st == "mode4_query_expand":
                return {"text": "lịch sử nghệ thuật"}
            if st.startswith("mode4_rel_batch"):
                return {"text": "1: 2\n2: 0"}
            if st == "mode4_grounding_gate":
                return {"text": "ANSWERS_QUERY: NO\nSUPPORTED_BY_EVIDENCE: YES\nVERDICT: INSUFFICIENT_EVIDENCE"}
            return {"text": "SCORE: 2"}

        def summarize_think(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
            return {"summary": "Sách nói về đồng hồ nguyên tử và đo thời gian [S1].", "artifacts": [], "truncated": False}

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    res_dual = QuerySummarizer(DualGateStub(), BookSumV3Config()).summarize(  # type: ignore[arg-type]
        bi, bm25, query="Cuốn sách này có nói về lịch sử nghệ thuật không?"
    )
    assert res_dual.status_code == "INSUFFICIENT_EVIDENCE"
    assert res_dual.route == "grounding_abstain"


def test_mode1_ending_overlap_guard_and_decider_wiring() -> None:
    ending = (
        "Sau trận chiến cuối cùng, điệu nhảy của Erin nghiền nát robot và "
        "Franny biến xác nó thành chiếc lò nướng bánh quy tốt nhất thế giới."
    )
    spoiled_intro = "Trong phòng thí nghiệm, sau khi Erin nghiền nát robot, Franny hàn lại thành chiếc lò nướng bánh."
    safe_intro = "Trong phòng thí nghiệm kỳ quái, Franny và chú chó Igor chuẩn bị dự án mới cho buổi thuyết trình ở lớp."
    hits = _detect_ending_phrase_overlap(spoiled_intro, ending)
    assert hits, "Expected ending resolution phrases to be flagged"
    assert not _detect_ending_phrase_overlap(safe_intro, ending)

    # Ensure `decider` is wired into IntroSummarizer across pipeline, worker, and run_eval
    assert "decider" in inspect.signature(IntroSummarizer.__init__).parameters
    from pathlib import Path

    assert "IntroSummarizer(vllm, cfg, store=idx_store, decider=comps.decider)" in Path("src/pipeline.py").read_text()
    assert "AspectSummarizer(" in Path("src/pipeline.py").read_text() and "decider=comps.decider" in Path("src/pipeline.py").read_text()
    assert "IntroSummarizer(self.client, self.config, store=self.store, decider=self.decider)" in Path("src/api/worker.py").read_text()
    assert "IntroSummarizer(client, cfg, store=mode_store, decider=comps.decider)" in Path("benchmarks/safe_baselines/run_eval.py").read_text()


def test_mode2_decider_fix_rejects_unimproved_or_collapsed_patch() -> None:
    class BadPatchStub:
        def summarize_think(self, texts: list[str], **kwargs: Any) -> dict[str, Any]:
            st = kwargs.get("stage", "")
            if st == "mode2_decider_fix":
                # Returns a shortened patch that still has the same error count
                return {"summary": "Đoạn sửa bị cắt ngắn quá mức.", "artifacts": [], "truncated": False}
            long_body = (
                "## Chương 1\n" + ("Đây là nội dung chi tiết chương một về kỷ luật và phương pháp học tập hiệu quả. " * 12)
                + "\n\n## Chương 2\n" + ("Đây là nội dung chi tiết chương hai về hợp tác đội nhóm và phản hồi tích cực. " * 12)
            )
            return {"summary": long_body, "artifacts": [], "truncated": False}

        def generate_structured(self, *a: Any, **kw: Any) -> dict[str, Any]:
            return {"text": "SUPPORTED\nKết luận khớp với nguồn."}

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    d = BookSumDecider(url="http://mock-decider")
    d.faithful_check_scoped = lambda *a, **kw: {  # type: ignore[method-assign]
        "min": 0.3, "mean": 0.72, "n": 4, "n_errors": 0,
        "low": [{"sentence": "Đây là nội dung chi tiết chương một về kỷ luật và phương pháp học tập hiệu quả.", "p_true": 0.3, "support": ["src"]}],
        "unmatched": [],
    }
    d.judge_pair = lambda *a, **kw: (None, None)  # type: ignore[method-assign]

    txt = (
        "CHƯƠNG 1: KỶ LUẬT\n" + ("Kỷ luật và phương pháp học tập hiệu quả trong cuộc sống. " * 25)
        + "\n\nCHƯƠNG 2: HỢP TÁC\n" + ("Hợp tác đội nhóm và phản hồi tích cực mang lại kết quả. " * 25)
    )
    bi = BookIndexer().index_text(txt, book_id="m2fix", title="Mode 2 Fix")
    cfg = BookSumV3Config(decider_url="http://mock-decider", decider_mode2_min_tokens=100, verify_conclusion=False)
    res = SequentialSummarizer(BadPatchStub(), cfg, decider=d).summarize(bi)  # type: ignore[arg-type]
    assert res.metadata["decider"]["revised"] is False
    assert "Đoạn sửa bị cắt ngắn" not in res.summary


def test_vllm_adapter_cascade_routing_and_model_call_log() -> None:
    from src.core.vllm_adapter import DualProtocolVLLMClient

    routed: list[tuple[str, str]] = []

    def fake_transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        routed.append((url, payload["model"]))
        return {
            "choices": [{"message": {"content": "Tóm tắt thử nghiệm."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        }

    cfg = BookSumV3Config(
        think_server="http://think-8b:8180",
        think_model="summ-8b",
        synth_server="http://synth-14b:8114",
        synth_model="summ-14b",
        decider_cascade_enabled=True,
        decider_cascade_accept=3.8,
    )
    client = DualProtocolVLLMClient(cfg, transport=fake_transport)
    logs: list[dict[str, Any]] = []
    client.summarize_think(["Văn bản nguồn."], request="Tóm tắt", stage="mode3_aspect_1", call_logs=logs)
    client.summarize_think(["Văn bản nguồn."], request="Tóm tắt", stage="mode3_aspect_1_cascade14b", force_synth=True, call_logs=logs)
    client.summarize_think(["Văn bản nguồn."], request="Tóm tắt", stage="mode2_l3_synthesis", call_logs=logs)

    # With decider_cascade_enabled=True, initial mode2_l3_* / mode3_aspect_* stay on 8B; only force_synth hits 14B!
    assert routed == [
        ("http://think-8b:8180/v1/chat/completions", "summ-8b"),
        ("http://synth-14b:8114/v1/chat/completions", "summ-14b"),
        ("http://think-8b:8180/v1/chat/completions", "summ-8b"),
    ]
    assert [entry["model"] for entry in logs] == ["summ-8b", "summ-14b", "summ-8b"]


def test_run_eval_and_summarize_cascade_support(tmp_path: Any) -> None:
    import json
    from pathlib import Path
    import subprocess
    import sys

    run_eval_src = Path("benchmarks/safe_baselines/run_eval.py").read_text(encoding="utf-8")
    assert '"--v3-decider-cascade"' in run_eval_src
    assert '"--v3-decider-cascade-accept"' in run_eval_src
    assert "decider_cascade_enabled=cascade_active" in run_eval_src
    assert 'base_cache_ver = "v4.4-hybrid" if cascade_active else "v4.4"' in run_eval_src

    suite_src = Path("benchmarks/safe_baselines/run_b200_suite.sh").read_text(encoding="utf-8")
    assert "--v3-decider-cascade" in suite_src
    assert "--v3-cache-version" in suite_src

    arm_b = tmp_path / "arm_b"
    (arm_b / "artifacts" / "traces").mkdir(parents=True)
    (arm_b / "run_meta.json").write_text(
        json.dumps(
            {
                "args": {
                    "v3_synth_server": "http://localhost:8114",
                    "v3_synth_model": "summ-14b",
                    "decider_url": "http://localhost:8305",
                    "v3_decider_cascade": True,
                    "v3_decider_cascade_accept": 3.8,
                    "v3_cache_version": "v4.3-hybrid",
                }
            }
        ),
        encoding="utf-8",
    )
    (arm_b / "results.jsonl").write_text(
        json.dumps({"mode": "aspect_auto", "book_id": "b1", "status": "ok", "latency_s": 12.5, "artifacts": []}) + "\n",
        encoding="utf-8",
    )
    (arm_b / "artifacts" / "traces" / "t1.json").write_text(
        json.dumps(
            {
                "mode": "aspect_auto",
                "book_id": "b1",
                "call_logs": [
                    {"model": "summ-8b", "stage": "mode3_aspect_1", "total_tokens": 1000, "truncated": False},
                    {"model": "summ-14b", "stage": "mode3_aspect_1_cascade14b", "total_tokens": 1400, "truncated": False},
                ],
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "summary.json"
    proc = subprocess.run(
        [sys.executable, "-B", "benchmarks/safe_baselines/summarize_cascade.py", "--arm-b", str(arm_b), "--json-out", str(out_json)],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["total_calls"] == 2
    assert data["by_model_calls"] == {"summ-8b": 1, "summ-14b": 1}
    assert data["by_model_tokens"] == {"summ-8b": 1000, "summ-14b": 1400}
    assert data["cascade_stages"] == {"mode3_aspect_1_cascade14b": 1}
    assert "Cascade escalations (*_cascade14b): 1" in proc.stdout

