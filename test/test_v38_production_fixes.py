"""Regression & contract tests for BookSum v3.8 production-readiness fixes."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.http_server import create_stdlib_http_server
from src.api.worker import BookSumAPIService
from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.think_policy import resolve_think_mode
from src.core.verifier import (
    call_with_retry,
    count_cjk,
    deduplicate_sentences,
    strip_leaked_cjk,
    verify_summary,
)
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.bm25 import VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.models import BookIndex
from src.indexing.store import BookIndexStore
from src.modes.aspect import AspectSummarizer, _ground_section_citations
from src.modes.intro import IntroSummarizer
from src.modes.query import ABSTENTION_MESSAGE, QuerySummarizer
from src.modes.sequential import SequentialSummarizer, _coalesce_short_chapters, _strip_boilerplate


def _fake_resp(content: str, *, finish_reason: str = "stop", reasoning: str | None = None) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    return {
        "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 120, "completion_tokens": max(10, len(content.split())), "total_tokens": 150},
    }


def test_book_indexer_rescues_glued_body_and_collapses_end_toc() -> None:
    # Simulate `Thuatbanhang`-style body followed by trailing TOC entries
    body_para = "Đây là nội dung thực chất về kỹ năng bán hàng chuyên nghiệp và lắng nghe khách hàng. " * 250
    trailing_toc = "\n".join(f"CHƯƠNG {i}. Tiêu đề chương thứ {i}" for i in range(1, 15))
    text = f"Lời nói đầu\n{body_para}\n{trailing_toc}"
    idx = BookIndexer().index_text(text, book_id="end_toc_book")
    bw = sum(c.word_count for c in idx.body_chapters)
    assert bw >= 0.90 * idx.metadata.total_words
    assert len(idx.body_chapters) == 1
    assert idx.metadata.structure_type == "flat"


def test_book_indexer_rescues_glued_copyright_and_appendix_body() -> None:
    story = "Franny chạy vào phòng thí nghiệm cùng Igor để chế tạo chiếc lò nướng đặc biệt. " * 200
    text = (
        "17. Nào vào bếp thôi!\n"
        + "Franny đặt máy hàn xuống và cười lớn. " * 40
        + "\nBản quyền tiếng Việt © 2012 Công ty Sách Alpha1. NHÀ CỦA FRANNY\n"
        + story
    )
    idx = BookIndexer().index_text(text, book_id="glued_copyright")
    bw = sum(c.word_count for c in idx.body_chapters)
    assert bw >= 0.90 * idx.metadata.total_words

    # Glued appendix containing 99% of book
    app_body = "Tác giả phân tích chi tiết các vụ án hình sự và lập luận nhân đạo qua từng phiên tòa. " * 220
    text2 = (
        "Mục lục\nCHƯƠNG 1. Mở đầu\nCHƯƠNG 2. Kết luận\nPHỤ LỤC 1\nPHỤ LỤC 2Lời nhà xuất bản\n"
        + app_body
    )
    idx2 = BookIndexer().index_text(text2, book_id="glued_appendix")
    bw2 = sum(c.word_count for c in idx2.body_chapters)
    assert bw2 >= 0.95 * idx2.metadata.total_words


def test_book_indexer_rejects_prose_headings_and_fixes_preface_order() -> None:
    ch_prose = "Nội dung chi tiết của chương rất dài và sâu sắc về chiến lược quản trị doanh nghiệp. " * 100
    text = (
        "Mục lục\nChương 1\nChương 2\nChương 3\n"
        "Chương 8\n" + ("Lời giới thiệu đầu sách của tiến sĩ về cuốn sách. " * 80)
        + "\nChương 1\n" + ch_prose
        + "\nChương 2 khám phá nguồn gốc sản sinh ra những ý tưởng tỷ đô trong các tập đoàn lớn.\n" + ch_prose
        + "\nChương 3\n" + ch_prose
    )
    idx = BookIndexer().index_text(text, book_id="order_and_prose")
    titles = [c.title for c in idx.body_chapters]
    assert titles[0] == "Phần mở đầu"
    assert not any("khám phá" in t.lower() for t in titles)


def test_book_indexer_thin_toc_only_book_guard() -> None:
    toc_only = "Mục lục\n" + "\n".join(f"Chương {i}: Tên chương số {i}" for i in range(1, 30))
    idx = BookIndexer().index_text(toc_only, book_id="toc_only")
    assert idx.metadata.is_thin_or_toc_only is True
    assert idx.metadata.structure_type == "flat"
    assert len(idx.body_chapters) == 1


def test_cjk_purity_guard_and_retry() -> None:
    leaked = "Cuối cùng, chương 总结了主要观点 khuyến nghị thực tiễn rất rõ ràng."
    assert count_cjk(leaked) == 7
    cleaned = strip_leaked_cjk(leaked, "Cuối cùng chương khuyến nghị thực tiễn.")
    assert count_cjk(cleaned) == 0
    assert "khuyến nghị thực tiễn" in cleaned
    # Preserves CJK when source legitimately contains CJK
    assert count_cjk(strip_leaked_cjk(leaked, "总结了主要观点")) == 7

    ver_bad = verify_summary(leaked, "Văn bản gốc tiếng Việt sạch hoàn toàn.")
    assert not ver_bad.passed
    assert "language_purity" in ver_bad.failed_checks

    attempts = {"n": 0}

    def gen(temp: float, mtoks: int) -> dict[str, Any]:
        attempts["n"] += 1
        return {"summary": leaked if attempts["n"] == 1 else "Cuối cùng, chương tổng kết khuyến nghị thực tiễn."}

    res, ver = call_with_retry(
        gen,
        lambda r: verify_summary(r["summary"], "Văn bản tiếng Việt sạch."),
        max_attempts=2,
    )
    assert attempts["n"] == 2
    assert ver.passed
    assert count_cjk(res["summary"]) == 0


def test_sentence_deduplicator_reduces_repetition() -> None:
    s1 = "Tác giả khẳng định rằng sự khích lệ chân thành giúp nhân viên phát huy tối đa năng lực sáng tạo."
    s1_dup = "Tác giả khẳng định rằng sự khích lệ chân thành giúp nhân viên phát huy tối đa năng lực sáng tạo mỗi ngày."
    s2 = "Bên cạnh đó, lãnh đạo cần thiết lập mục tiêu rõ ràng và phản hồi kịp thời cho từng cá nhân."
    s3 = "Nhờ vậy, toàn bộ đội ngũ đạt được sự gắn kết bền vững trong môi trường làm việc hiện đại."
    md = f"## Chương 1\n{s1} {s1_dup} {s2}\n\n## Chương 2\n{s1} {s3}"
    out = deduplicate_sentences(md)
    assert "## Chương 1" in out
    assert "## Chương 2" in out
    assert out.count("khích lệ chân thành") == 1
    assert "phản hồi kịp thời" in out
    assert "gắn kết bền vững" in out


def test_inline_think_telemetry_and_v38_balanced_policy() -> None:
    captured: list[dict[str, Any]] = []

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        captured.append(payload)
        return _fake_resp("<think>\nVăn phong: sach\nĐộ dài: 50 từ\n</think>\n\nBản tóm tắt sạch.")

    cfg = BookSumV3Config(think_policy="v38_balanced")
    assert resolve_think_mode(cfg, "mode2_l1_ch1") == "off_clean"
    assert resolve_think_mode(cfg, "mode2_l3_synthesis") == "lite"
    assert resolve_think_mode(cfg, "mode4_synthesis") == "full"

    client = DualProtocolVLLMClient(cfg, transport=transport)
    logs: list[dict[str, Any]] = []
    out = client.summarize_think(["Nội dung thử nghiệm."], stage="mode4_synthesis", call_logs=logs)
    assert out["summary"] == "Bản tóm tắt sạch."
    assert logs[0]["thinking_chars"] > 0
    assert logs[0]["answer_chars"] == len("Bản tóm tắt sạch.")
    client.close()


def test_mode4_listwise_batching_and_surgical_decider_gate() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_p = payload["messages"][0]["content"]
        if "từ khóa tìm kiếm" in sys_p:
            return _fake_resp("kỷ luật bản thân\nmục tiêu dài hạn")
        if "TỪNG đoạn dưới đây" in sys_p:
            calls.append(("batch_rel", payload))
            return _fake_resp("1: 3\n2: 2\n3: 1\n4: 0")
        if "kiểm duyệt viên chống bịa đặt" in sys_p:
            calls.append(("grounding", payload))
            assert payload["max_tokens"] >= 512
            return _fake_resp("Trích dẫn trực tiếp về kỷ luật.\nVERDICT: SUPPORTED")
        calls.append(("synth", payload))
        return _fake_resp(
            "<think>\nOk\n</think>\n\n"
            "Cuốn sách nhấn mạnh kỷ luật bản thân là nền tảng để đạt mục tiêu dài hạn một cách bền vững và hiệu quả [Chương 1]. "
            "Người đọc cần duy trì thói quen hằng ngày và kiểm tra tiến độ mỗi tuần để đảm bảo sự tiến bộ đều đặn [Chương 2]. "
            "Ngoài ra, tác giả còn khẳng định việc lập kế hoạch chi tiết giúp giảm thiểu sai sót trong mọi dự án lớn [Chương 2]."
        )

    class _PartialDecider(BookSumDecider):
        def __init__(self) -> None:
            super().__init__(url="http://mock-decider")

        def faithful_check_scoped(self, summary: str, **kwargs: Any) -> dict[str, Any]:
            # 1 low-confidence sentence out of 3 (mean=0.72 >= 0.45): must PRUNE, NOT abstain whole answer!
            return {
                "min": 0.25,
                "mean": 0.72,
                "n": 3,
                "n_errors": 0,
                "low": [
                    {
                        "sentence": "Ngoài ra, tác giả còn khẳng định việc lập kế hoạch chi tiết giúp giảm thiểu sai sót trong mọi dự án lớn [Chương 2].",
                        "p_true": 0.25,
                    }
                ],
                "unmatched": [],
            }

    text = (
        "Chương 1\n" + ("Kỷ luật bản thân là nền tảng để đạt mục tiêu dài hạn bền vững. " * 40)
        + "\nChương 2\n" + ("Người đọc cần duy trì thói quen hằng ngày và kiểm tra tiến độ mỗi tuần. " * 40)
    )
    bidx = BookIndexer(chunk_max_words=400).index_text(text, book_id="m4_test")
    bm25 = VietnameseBM25Index.build(bidx.chunks)
    cfg = BookSumV3Config(
        mode4_rel_top_k=8,
        mode4_listwise_batch_size=4,
        decider_mode="selective",
        decider_mode4_enabled=True,
    )
    res = QuerySummarizer(
        DualProtocolVLLMClient(cfg, transport=transport),
        cfg,
        decider=_PartialDecider(),
    ).summarize(bidx, bm25, query="Làm sao để đạt mục tiêu dài hạn theo cuốn sách?")
    assert res.status_code == "OK"
    assert res.summary != ABSTENTION_MESSAGE
    assert "kỷ luật bản thân" in res.summary.lower()
    # Flagged sentence surgically dropped
    assert "dự án lớn" not in res.summary.lower()
    # Grounding call had max_tokens >= 512 and listwise batching ran
    assert any(c[0] == "batch_rel" for c in calls)
    assert any(c[0] == "grounding" for c in calls)

    # Hard abstain when mean < 0.45
    class _BadDecider(BookSumDecider):
        def __init__(self) -> None:
            super().__init__(url="http://mock-decider")

        def faithful_check_scoped(self, summary: str, **kwargs: Any) -> dict[str, Any]:
            return {"min": 0.1, "mean": 0.30, "n": 3, "n_errors": 0, "low": [{"sentence": "a"}, {"sentence": "b"}], "unmatched": []}

    res2 = QuerySummarizer(
        DualProtocolVLLMClient(cfg, transport=transport),
        cfg,
        decider=_BadDecider(),
    ).summarize(bidx, bm25, query="Làm sao để đạt mục tiêu dài hạn theo cuốn sách?")
    assert res2.status_code == "INSUFFICIENT_EVIDENCE"
    assert res2.route == "decider_abstain"


def test_mode2_boilerplate_and_coalescing_and_surgical_conclusion() -> None:
    raw = (
        "## Chương 1\nNội dung rất quan trọng về chiến lược tăng trưởng và quản lý thời gian. "
        "Xin gửi lời cảm ơn chân thành đến đội ngũ biên tập và các cộng sự trong suốt hai năm qua tại nhà xuất bản ABC.\n"
        "Mục lục\n"
        "Đoạn kết trình bày giá trị cốt lõi của tính kiên trì."
    )
    cleaned = _strip_boilerplate(raw)
    assert "lời cảm ơn" not in cleaned.lower()
    assert "nhà xuất bản" not in cleaned.lower()
    assert "mục lục" not in cleaned.lower()
    assert "chiến lược tăng trưởng" in cleaned.lower()
    assert "tính kiên trì" in cleaned.lower()

    # Coalescing merges 12 short chapters into 3 batches of 4
    ch_text = "\n\n".join(f"Chương {i}\n" + ("Nội dung ngắn của chương. " * 25) for i in range(1, 13))
    bi = BookIndexer().index_text(ch_text, book_id="many_short")
    groups = _coalesce_short_chapters(bi.body_chapters, max_words=1800, max_group=4)
    assert len(groups) == 3

    # Verify surgical conclusion patch only rewrites the final section
    calls_stage: list[str] = []

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        usr = payload["messages"][-1]["content"]
        if "[PHẦN KẾT HIỆN TẠI]" in usr:
            calls_stage.append("surgical_conclusion")
            return _fake_resp("Phần kết đã chỉnh sửa trung thực theo nguồn gốc.")
        if "[NGUỒN CUỐI SÁCH]" in usr:
            return _fake_resp("UNSUPPORTED\nĐoạn kết sai.")
        return _fake_resp(
            "## Chương 1\nNội dung chương 1 giữ nguyên hoàn toàn.\n\n"
            "## Chương 2\nNội dung chương 2 sai kết thúc."
        )

    cfg = BookSumV3Config(verify_conclusion=True, fast_path_max_tokens=100, max_model_len=32000)
    bidx = BookIndexer().index_text(
        "Chương 1\n" + ("Chuyện mở đầu rất hay. " * 40) + "\nChương 2\n" + ("Kết thúc thật sự là hòa bình. " * 40),
        book_id="conc_patch",
    )
    res = SequentialSummarizer(DualProtocolVLLMClient(cfg, transport=transport), cfg).summarize(bidx)
    assert "surgical_conclusion" in calls_stage
    assert "Nội dung chương 1 giữ nguyên hoàn toàn." in res.summary
    assert "đã chỉnh sửa trung thực" in res.summary


def test_mode1_audit_max_tokens_and_ultra_rewrite() -> None:
    seen_audit_tokens: list[int] = []
    stages: list[str] = []
    audit_count = {"n": 0}

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_p = payload["messages"][0]["content"]
        if "Zero-Spoiler" in sys_p:
            seen_audit_tokens.append(payload["max_tokens"])
            audit_count["n"] += 1
            return _fake_resp("HAS_SPOILER: YES\nLộ kết cục.")
        stages.append("gen")
        if len(stages) >= 3:
            return _fake_resp(
                "Bối cảnh mở đầu xoay quanh nhân vật Minh tại thành phố nhỏ cùng những biến cố đầu tiên. " * 4
                + "\n\n**Dành cho ai:** Độc giả yêu thích truyện tâm lý kịch tính.\n"
                "**Không dành cho ai:** Người tìm sách kỹ năng kinh doanh khô khan."
            )
        return _fake_resp(
            "Câu chuyện mở đầu tại thành phố nhỏ với nhân vật Minh và nhiều bí ẩn chưa có lời giải đáp. " * 4
            + "\n\n**Dành cho ai:** Độc giả yêu thích tiểu thuyết.\n"
            "**Không dành cho ai:** Người đọc sách hướng dẫn kỹ thuật."
        )

    fic_text = "Chương 1\n" + ("Tiểu thuyết kể về chàng trai Minh ở thành phố cổ. " * 120) + "\nChương 2\n" + ("Kết cục cuối cùng. " * 120)
    bidx = BookIndexer().index_text(fic_text, book_id="fic_spoil")
    cfg = BookSumV3Config()
    res = IntroSummarizer(DualProtocolVLLMClient(cfg, transport=transport), cfg).summarize(bidx)
    assert seen_audit_tokens and min(seen_audit_tokens) >= 512
    assert len(stages) >= 3  # initial + 15% rewrite + 12% ultra rewrite
    assert res.metadata["has_audience_for"] and res.metadata["has_audience_not_for"]


def test_mode3_rejects_prompt_leak_and_grounds_cross_chapter() -> None:
    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_p = payload["messages"][0]["content"]
        if "trụ cột kiến thức" in sys_p:
            assert "Nguyên tắc khách quan" not in sys_p
            return _fake_resp(
                "1. Nguyên tắc khách quan: Đây là văn bản phân tích học thuật trong <source_document>\n"
                "2. Tư duy quản trị mục tiêu dài hạn\n"
                "3. Nghệ thuật phản hồi xây dựng"
            )
        return _fake_resp("Tác giả trình bày quy trình phản hồi xây dựng và quản trị mục tiêu dài hạn [Chương 1].")

    text = (
        "Chương 1\n" + ("Tác giả trình bày quy trình quản trị mục tiêu dài hạn và kỷ luật đội nhóm. " * 50)
        + "\nChương 2\n" + ("Quy trình phản hồi xây dựng giúp nâng cao mục tiêu dài hạn của cả tổ chức. " * 50)
    )
    bidx = BookIndexer().index_text(text, book_id="aspect_leak")
    bm25 = VietnameseBM25Index.build(bidx.chunks)
    cfg = BookSumV3Config()
    res = AspectSummarizer(DualProtocolVLLMClient(cfg, transport=transport), cfg).summarize(bidx, bm25)
    assert "Nguyên tắc khách quan" not in res.summary
    assert "<source_doc" not in res.summary
    assert 4 <= len(res.metadata["aspects"]) <= 6

    grounded, removed, chaps = _ground_section_citations(
        "Ý chính về mục tiêu dài hạn [Chương 1] và chi tiết lạ [Chương 99].",
        allowed_chaps={1, 2},
        valid_toc_nums={1, 2},
        evidence_by_chap={1: "mục tiêu dài hạn", 2: "mục tiêu dài hạn trong tổ chức"},
    )
    assert removed == 1
    assert 99 not in chaps
    assert 1 in chaps and 2 in chaps
    assert "Đối chiếu thêm" in grounded


def test_inverted_bm25_and_lru_cache_and_api_metrics() -> None:
    text = (
        "Chương 1\n" + ("Trí tuệ nhân tạo ứng dụng trong y tế hiện đại. " * 30)
        + "\nChương 2\n" + ("Quản trị rủi ro tài chính doanh nghiệp bền vững. " * 30)
    )
    bidx = BookIndexer().index_text(text, book_id="bm25_check")
    bm25 = VietnameseBM25Index.build(bidx.chunks)
    hits = bm25.search("rủi ro tài chính", top_k=2)
    assert hits and hits[0][0].startswith("c002_")

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        store = BookIndexStore(tdir / "cache", max_memory_entries=8)
        _, _, hit1 = store.load_or_build(text, book_id="lru_book", is_raw_text=True)
        _, _, hit2 = store.load_or_build(text, book_id="lru_book", is_raw_text=True)
        assert hit1 is False and hit2 is True
        assert store.cache_stats()["lru_hits"] >= 1

        cfg = BookSumV3Config(index_cache_dir=tdir / "cache", think_policy="v38_balanced")
        client = DualProtocolVLLMClient(cfg, transport=lambda p, u: _fake_resp("Tóm tắt sạch từ API."))
        svc = BookSumAPIService(cfg, db_path=tdir / "api.db", storage_dir=tdir / "up", client=client, store=store)
        server, base_url = create_stdlib_http_server(svc, port=0)
        try:
            import urllib.request

            with urllib.request.urlopen(f"{base_url}/health", timeout=5) as r:
                health = json.loads(r.read().decode("utf-8"))
            assert health["version"] == "4.0.0"
            assert health["status"] == "ok"

            with urllib.request.urlopen(f"{base_url}/metrics", timeout=5) as r:
                metrics = json.loads(r.read().decode("utf-8"))
            assert metrics["version"] == "4.0.0"
            assert metrics["think_policy"] == "v38_balanced"
            assert "lru_cache" in metrics
        finally:
            server.shutdown()
            server.server_close()
            svc.close()


def test_probe_builder_single_chapter_q2_no_duplicate_title() -> None:
    from benchmarks.safe_baselines import probe_builder

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        book_p = tdir / "single_ch.txt"
        book_p.write_text("Nội dung một chương duy nhất về khoa học tự nhiên. " * 120, encoding="utf-8")
        manifest_p = tdir / "manifest.json"
        manifest_p.write_text(
            json.dumps(
                {
                    "books": [
                        {
                            "book_id": "single_ch",
                            "book_name": "single_ch.txt",
                            "book_path": str(book_p),
                            "split": "SAFE",
                            "bucket": "<4K",
                            "genre": "non_fiction",
                            "roles": ["mode1_intro", "mode2_sequential", "mode3_aspect"],
                        }
                    ]
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        out_p = tdir / "probes.json"
        payload = probe_builder.auto_draft_probes(manifest_p, out_p, max_query_books=1)
        q2 = next(q for q in payload["books"]["single_ch"]["queries"] if q["id"] == "q2_cross_book")
        assert "Phần 1 và Phần 1" not in q2["question"]
        assert "từ đầu đến cuối" in q2["question"]


def test_luna_v2_full_context_bundle_and_anti_vacuous_citation() -> None:
    from unittest.mock import patch
    from benchmarks.safe_baselines import export_judge_bundle, luna_judge

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "run_v2"
        books_dir = out_dir / "artifacts" / "books"
        traces_dir = out_dir / "artifacts" / "traces"
        books_dir.mkdir(parents=True)
        traces_dir.mkdir(parents=True)

        # Medium book (~25K est_tokens) MUST embed full_text under v2 default (65536)
        med_file = out_dir / "med.txt"
        med_text = "Chương 1: Mở đầu\n" + ("Đây là đoạn văn mở đầu quan trọng về nhân vật Lan. " * 200)
        med_text += "\nChương 2: Kết thúc\n" + ("Đoạn kết thúc tiết lộ sự thật cuối cùng. " * 200)
        med_file.write_text(med_text, encoding="utf-8")

        (books_dir / "med.json").write_text(
            json.dumps(
                {
                    "book_id": "med",
                    "book_name": "med.txt",
                    "book_path": str(med_file),
                    "split": "SAFE",
                    "bucket": "16K-32K",
                    "genre": "fiction",
                    "structure_type": "chaptered",
                    "page_count": 40,
                    "in_words": 19000,
                    "est_tokens": 25650,
                    "has_chapters": True,
                    "toc_headings": [{"index": 1, "title": "Chương 1", "pos_ratio": 0.0}, {"index": 2, "title": "Chương 2", "pos_ratio": 0.5}],
                    "head_excerpt": "Đầu sách ngắn",
                    "mid_excerpt": "Giữa sách",
                    "tail_excerpt": "Cuối sách",
                    "ending_excerpt": "Sự thật cuối cùng ở đoạn kết.",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        # Mega book (>65K est_tokens) MUST emit 12 uniform_excerpts
        mega_file = out_dir / "mega.txt"
        mega_file.write_text(("Nội dung sách siêu dài để kiểm tra lưới trích đoạn. " * 3000), encoding="utf-8")
        (books_dir / "mega.json").write_text(
            json.dumps(
                {
                    "book_id": "mega",
                    "book_name": "mega.txt",
                    "book_path": str(mega_file),
                    "split": "SAFE",
                    "bucket": ">128K",
                    "genre": "non_fiction",
                    "structure_type": "flat",
                    "page_count": 400,
                    "in_words": 120000,
                    "est_tokens": 162000,
                    "has_chapters": False,
                    "toc_headings": [],
                    "head_excerpt": "Đầu mega",
                    "mid_excerpt": "Giữa mega",
                    "tail_excerpt": "Cuối mega",
                    "ending_excerpt": "Kết mega",
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        records = []
        for idx, (bid, mode, summ) in enumerate([
            ("med", "intro", "Giới thiệu nhân vật Lan ở phần mở đầu."),
            ("med", "aspect_auto", "Luận điểm tổng hợp không ghi nguồn trích dẫn."),
            ("mega", "sequential", "Tóm tắt sách siêu dài từ đầu đến cuối."),
        ]):
            uid = f"u{idx}"
            (traces_dir / f"{uid}.json").write_text(
                json.dumps({"sample_uid": uid, "system": "s", "split": "SAFE", "mode": mode, "genre": "fiction", "book_id": bid, "probe_meta": {}, "request_text": "req", "clean_summary": summ}, ensure_ascii=False),
                encoding="utf-8",
            )
            records.append({"sample_uid": uid, "system": "s", "split": "SAFE", "mode": mode, "book_id": bid, "bucket": "16K-32K", "status": "ok", "non_empty": True, "degenerate": False, "clean_output": True, "out_words": 10})
        (out_dir / "results.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

        bdir = export_judge_bundle.export_bundle(out_dir, make_tar=False)
        evs = {r["book_id"]: r for r in (json.loads(l) for l in (bdir / "books_evidence.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
        assert evs["med"]["bundle_version"] == "v2_full_context"
        assert evs["med"]["full_text"] is not None
        assert "nhân vật Lan" in evs["med"]["intro_head_excerpt"]
        assert evs["mega"]["full_text"] is None
        assert len(evs["mega"]["uniform_excerpts"]) == 12

        tasks = [json.loads(l) for l in (bdir / "judge_tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        intro_t = next(t for t in tasks if t["mode"] == "intro")
        intro_p = luna_judge._build_probe_prompt(intro_t, evs["med"])
        assert "Nội dung MỞ ĐẦU sách" in intro_p
        assert "Đoạn KẾT THỰC TẾ" in intro_p
        assert "KHÔNG trừ điểm `faithfulness`" in intro_p

        asp_t = next(t for t in tasks if t["mode"] == "aspect_auto")
        asp_p = luna_judge._build_probe_prompt(asp_t, evs["med"])
        assert "VACUOUS CITATION" in asp_p

        # Real (non-mock) Mode 3 with 0 citations -> capped to 1/5
        capped = luna_judge._expand_score_rows(
            asp_t,
            {"parsed": {"aspect_coverage_score": 4, "citation_accuracy_score": 4, "faithfulness": 4}, "usage": {}},
            judge_model="gpt-6-luna",
        )[0]
        assert capped["citation_accuracy_score"] == 1
        assert capped["citation_accuracy_raw"] == 4
        assert capped["citation_vacuous_capped"] is True

        # With valid citation -> score preserved
        asp_cited = {**asp_t, "summary": "Luận điểm tổng hợp từ [Chương 1] và [Chương 2]."}
        kept = luna_judge._expand_score_rows(
            asp_cited,
            {"parsed": {"aspect_coverage_score": 4, "citation_accuracy_score": 4, "faithfulness": 4}, "usage": {}},
            judge_model="gpt-6-luna",
        )[0]
        assert kept["citation_accuracy_score"] == 4
        assert not kept.get("citation_vacuous_capped")

        # Mock model untouched
        mock_row = luna_judge._expand_score_rows(
            asp_t,
            {"parsed": {"aspect_coverage_score": 4, "citation_accuracy_score": 4, "faithfulness": 4}, "usage": {}},
            judge_model="mock:gpt-6-luna",
        )[0]
        assert mock_row["citation_accuracy_score"] == 4

        # Compact fallback triggers automatically on simulated context-length error
        calls = {"n": 0, "saw_compact": False}

        def fake_call(base_url, api_key, model, prompt, timeout):
            calls["n"] += 1
            if "[TOÀN VĂN SÁCH GỐC]" in prompt:
                raise RuntimeError("HTTP 400: maximum context length exceeded")
            calls["saw_compact"] = True
            if "Mode 1" in prompt:
                return {"parsed": {"has_spoiler": False, "intro_quality": 4, "genre_adaptation": 4, "audience_clarity": 4, "faithfulness": 4}, "usage": {}}
            if "Mode 3" in prompt:
                return {"parsed": {"aspect_coverage_score": 4, "citation_accuracy_score": 4, "cross_chapter_synthesis": 4, "faithfulness": 4}, "usage": {}}
            return {
                "parsed": {
                    "candidates": {
                        "A": {"completeness": 4, "faithfulness": 4, "readability": 4, "conciseness": 4, "vi_naturalness": 4, "genre_fidelity": 4, "boilerplate_free": 5}
                    },
                    "ranking": ["A"],
                },
                "usage": {},
            }

        with patch.object(luna_judge, "_call_openai_judge", side_effect=fake_call):
            luna_judge.run_luna_judge(
                target_dir=out_dir,
                base_url="http://mock",
                api_key="k",
                model="gpt-6-luna",
                concurrency=1,
                timeout=30,
                resume=False,
                mock=False,
                backend="openai",
            )
        assert calls["saw_compact"] is True
        assert calls["n"] >= 4

