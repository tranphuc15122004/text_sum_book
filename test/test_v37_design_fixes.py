"""Comprehensive regression tests for BookSum v3.7 optimal design improvements."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from src.api.worker import BookSumAPIService, PayloadTooLargeError, UnsupportedDocumentError
from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.runtime_factory import build_runtime_components
from src.core.think_protocol import detokenize, parse_length_request, parse_think_output, strip_artifacts
from src.core.verifier import trim_to_complete_sentence, unsupported_items, verify_conclusion_binary
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.bm25 import HybridRetriever, VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.store import BookIndexStore
from src.modes.aspect import AspectSummarizer
from src.modes.intro import IntroSummarizer
from src.modes.query import QuerySummarizer, _pack_balanced_evidence, _select_query_window
from src.modes.sequential import SequentialSummarizer


def _prose(prefix: str, n: int) -> str:
    return " ".join(
        f"{prefix} câu {i} phân tích kế hoạch tài chính dài hạn và chiến lược phát triển bền vững."
        for i in range(1, n + 1)
    )


def _mock_decider_server(prob_fn: Any) -> tuple[HTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            p = prob_fn(body)
            if p is None:
                self.send_response(500)
                self.end_headers()
                return
            answers = {qid: {"noul": p} for qid in (body.get("questions") or {})}
            raw = json.dumps({"answers": answers}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_runtime_factory_respects_ablation_flags() -> None:
    cfg = BookSumV3Config(decider_url="http://127.0.0.1:8300", decider_mode="off", dense_mode="off")
    comps = build_runtime_components(cfg)
    assert comps.decider is None
    assert comps.dense_scorer is None
    assert comps.ocr_adapter is None

    cfg_on = BookSumV3Config(decider_url="http://127.0.0.1:8300", decider_mode="selective", dense_mode="off")
    comps_on = build_runtime_components(cfg_on)
    assert comps_on.decider is not None and comps_on.decider.enabled


def test_think_protocol_unclosed_think_safe_detokenize_and_length_parser() -> None:
    parsed = parse_think_output("<think>\nVăn phong: sach\nĐang suy nghĩ nội bộ dở dang...")
    assert parsed["has_unclosed_think"] is True
    assert parsed["summary"] == ""

    s = "Xem tại https://example.com/my_page_name hoặc biến user_id_map và `api_key_v2`."
    detok = detokenize(s)
    assert "https://example.com/my_page_name" in detok
    assert "`api_key_v2`" in detok
    assert "user_id_map" in detok

    assert parse_length_request("Tóm tắt 5 câu chuyện tiêu biểu") is None
    assert parse_length_request("Giải thích 10 từ khóa quan trọng") is None
    assert parse_length_request("khoảng 250 từ")["value"] == 250

    intro_meta = "**Độ dài:** 300 trang\n\nCuốn sách bàn về quản trị hiện đại."
    assert "**Độ dài:** 300 trang" in strip_artifacts(intro_meta)


def test_verifier_tail_slice_fail_closed_and_complete_sentence_trim() -> None:
    seen_prompts: list[str] = []

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        seen_prompts.append(payload["messages"][-1]["content"])
        return {"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}

    cfg = BookSumV3Config()
    client = DualProtocolVLLMClient(cfg, transport=transport)
    long_tail = "MARKER_DAU_CHUONG " + ("PHAN_GIUA " * 600) + " KET_CUC_THAT_SU_CUOI_SACH."
    supported, note = verify_conclusion_binary(client, "Bản tóm tắt cuối.", long_tail)
    assert supported is None
    assert "inconclusive" in note
    assert "KET_CUC_THAT_SU_CUOI_SACH" in seen_prompts[0]
    assert "MARKER_DAU_CHUONG" not in seen_prompts[0]

    assert (
        trim_to_complete_sentence(
            "Câu một rất rõ ràng và đầy đủ thông tin. "
            "Câu hai phân tích thêm nhiều ví dụ thực tiễn quan trọng. Đoạn cắt"
        )
        == "Câu một rất rõ ràng và đầy đủ thông tin. Câu hai phân tích thêm nhiều ví dụ thực tiễn quan trọng."
    )
    assert "UNESCO" not in unsupported_items("Tổ chức UNESCO hỗ trợ dự án.", "Dự án giáo dục.")
    assert "CHUONG" not in unsupported_items("CHUONG mở đầu.", "Mở đầu sách.")


def test_decider_v2_heading_map_stratified_and_partial_tolerance() -> None:
    calls = {"n": 0}

    def prob_fn(body: dict[str, Any]) -> float | None:
        calls["n"] += 1
        # Fail 1 sentence out of many to prove partial tolerance
        if calls["n"] == 2:
            return None
        return 0.30 if "bịa đặt" in body["state"]["câu tóm tắt"].lower() else 0.90

    srv, url = _mock_decider_server(prob_fn)
    try:
        dec = BookSumDecider(url=url, timeout=5.0)
        summary = (
            "## Chương 1: Khởi đầu\n"
            "Nhân vật chính làm việc tại thành phố lớn với nhiều khó khăn.\n"
            "Một câu bịa đặt không đúng với nguồn gốc của chương một này.\n"
            "Cuộc sống hằng ngày tại thành phố có nhiều khó khăn.\n\n"
            "## Chương 2: Kết thúc\n"
            "Cuối cùng câu chuyện khép lại bằng sự đoàn tụ gia đình ấm áp.\n"
            "Xyzzy qqqq wwww zzzz kkkk mmmm."
        )
        # Note chapter_id is shifted by +1 due to front_matter at chapter_id=1
        res = dec.faithful_check_scoped(
            summary,
            section_sources={
                1: "Mục lục và lời cảm ơn của nhà xuất bản.",
                2: "Nhân vật chính làm việc tại thành phố lớn với nhiều khó khăn hằng ngày.",
                3: "Cuối cùng câu chuyện khép lại bằng sự đoàn tụ gia đình ấm áp tại quê nhà.",
            },
            chapter_titles={2: "Chương 1: Khởi đầu", 3: "Chương 2: Kết thúc"},
            threshold=0.5,
            max_sentences=120,
        )
        assert res is not None
        assert res["n_errors"] == 1
        assert res["n"] >= 2
        assert len(res["unmatched"]) >= 1
        if res["low"]:
            assert "support" in res["low"][0] and res["low"][0]["support"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_store_cp1252_hash_full_bm25_and_schema_v2(tmp_path: Path) -> None:
    cp_file = tmp_path / "vn_cp1252.txt"
    cp_text = "Lời nói đầu\nTài liệu giới thiệu mục tiêu tiết kiệm.\n\nChương 1: Ngân sách\n" + _prose("Ngân sách", 20)
    cp_text += "\n\nTài liệu tham khảo\nDanh sách nguồn tham khảo học thuật quan trọng."
    cp_file.write_bytes(cp_text.encode("cp1252", errors="replace"))

    store = BookIndexStore(tmp_path / "cache")
    bidx1, bm25_1, hit1 = store.load_or_build(cp_file, book_id="cp_book")
    bidx2, bm25_2, hit2 = store.load_or_build(cp_file, book_id="cp_book")
    assert hit1 is False and hit2 is True
    assert bidx1.schema_version == 2 and bidx2.schema_version == 2
    # Full BM25 must find back_matter when allowed_roles=None
    fb_hits = bm25_2.search("tham khảo học thuật", top_k=5, allowed_roles=None)
    assert fb_hits


def test_hybrid_retriever_rescue_preserves_bm25_and_rescues_semantic() -> None:
    chunks = BookIndexer().index_text(
        "Chương 1: Táo và cam\nVườn cây ăn quả có nhiều táo đỏ và cam ngọt trong mùa thu.\n\n"
        "Chương 2: Vũ trụ\nCác thiên hà xoay quanh hố đen siêu khối lượng ở trung tâm.",
        book_id="rescue_test",
    ).chunks
    bm25 = VietnameseBM25Index.build(chunks)

    # Strong lexical query should NOT even invoke dense scorer in rescue mode
    dense_called = {"n": 0}

    def dense_fn(q: str, texts: list[str]) -> list[float]:
        dense_called["n"] += 1
        return [0.95 if "hố đen" in t else 0.01 for t in texts]

    ret = HybridRetriever(bm25, chunks, dense_scorer=dense_fn, dense_mode="rescue")
    hits_lex = ret.retrieve("táo đỏ cam ngọt", top_k=2, allowed_roles={"body"})
    assert hits_lex and "táo đỏ" in hits_lex[0][0].text

    hits_sem = ret.retrieve("vật lý thiên văn", top_k=2, allowed_roles={"body"})
    assert dense_called["n"] >= 1
    assert hits_sem and "hố đen" in hits_sem[0][0].text


def test_mode4_query_window_balanced_packing_honest_cites_and_retry(tmp_path: Path) -> None:
    # Answer buried far past char 2500
    chunk_text = ("Đoạn mở đầu không liên quan nhiều đến câu hỏi trọng tâm. " * 110) + (
        "Quỹ dự phòng khẩn cấp cần tương đương sáu tháng chi tiêu thiết yếu để bảo vệ gia đình."
    )
    win = _select_query_window("quỹ dự phòng khẩn cấp mấy tháng", chunk_text, max_chars=2000)
    assert "sáu tháng chi tiêu" in win

    # Balanced packing includes evidence from chunk #3 even when chunks #1-#2 are huge
    book = (
        "Lời nói đầu\nHướng dẫn chi tiêu gia đình ba quỹ thiết yếu.\n\n"
        + "Chương 1: Khởi đầu\n" + ("Nội dung dài chương một. " * 400)
        + "\n\nChương 2: Giữa\n" + ("Nội dung dài chương hai. " * 400)
        + "\n\nChương 3: Kết\nBí mật cuối cùng nằm ở quỹ học tập trọn đời."
    )
    bidx, bm25, _ = BookIndexStore(tmp_path / "idx").load_or_build(book, book_id="m4_bal", is_raw_text=True)
    packed = _pack_balanced_evidence(
        "quỹ học tập",
        "quỹ học tập trọn đời",
        bidx.chunks[-3:],
        include_pages=False,
        is_flat=False,
        total_chapters=len(bidx.body_chapters),
        max_chars=3000,
    )
    assert "quỹ học tập trọn đời" in packed

    # Honest citation label for front_matter (`Lời nói đầu`, NOT `[Chương 1]`)
    attempts = {"synth": 0}

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "từ khóa tìm kiếm" in sys_txt:
            return {"choices": [{"message": {"content": "ba quỹ thiết yếu\nchi tiêu gia đình"}, "finish_reason": "stop"}]}
        if "Chấm điểm 0-3" in sys_txt:
            return {"choices": [{"message": {"content": "SCORE: 3"}, "finish_reason": "stop"}]}
        if "kiểm duyệt viên chống bịa đặt" in sys_txt:
            return {"choices": [{"message": {"content": "ba quỹ thiết yếu\nSUPPORTED"}, "finish_reason": "stop"}]}
        attempts["synth"] += 1
        if attempts["synth"] == 1:
            return {
                "choices": [{"message": {"content": "<think>\nVăn phong: sach\nĐộ dài: 100 từ\nCâu trích: d0_s0\n</think>\nCâu trả lời bị cắt"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            }
        return {
            "choices": [{"message": {"content": "<think>\nVăn phong: sach\nĐộ dài: 100 từ\nCâu trích: d0_s0\n</think>\nSách hướng dẫn chia ba quỹ thiết yếu."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
        }

    fm_only = "Lời nói đầu\nHướng dẫn chi tiêu gia đình ba quỹ thiết yếu rất rõ ràng."
    fm_idx, fm_bm25, _ = BookIndexStore(tmp_path / "idx2").load_or_build(fm_only, book_id="fm_only", is_raw_text=True)
    cfg = BookSumV3Config(index_cache_dir=tmp_path / "idx2")
    res = QuerySummarizer(DualProtocolVLLMClient(cfg, transport=transport), cfg).summarize(
        fm_idx, fm_bm25, query="Cách chia ba quỹ thiết yếu như thế nào?"
    )
    assert res.status_code == "OK"
    assert attempts["synth"] == 2  # Retried after truncation!
    assert "Lời nói đầu" in res.summary
    assert "[Chương 1]" not in res.summary


def test_mode3_flat_schema_parity_and_retry(tmp_path: Path) -> None:
    calls = {"gen": 0}

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "rút trích ĐÚNG 4 đến 6 trụ cột" in sys_txt:
            return {"choices": [{"message": {"content": "1. Tự Do Cá Nhân\n2. Mâu thuẫn thế hệ trong đô thị"}, "finish_reason": "stop"}]}
        calls["gen"] += 1
        if calls["gen"] == 1:
            return {"choices": [{"message": {"content": "<think>\nVăn phong: sach\nĐộ dài: 100 từ\nCâu trích: d0_s0\n</think>\nĐoạn cắt"}, "finish_reason": "length"}]}
        return {
            "choices": [{"message": {"content": "<think>\nVăn phong: sach\nĐộ dài: 100 từ\nCâu trích: d0_s0\n</think>\nTác phẩm phân tích mâu thuẫn rõ nét ở [Đầu sách] và [Cuối sách]."}, "finish_reason": "stop"}]
        }

    cfg = BookSumV3Config(chunk_max_words=400, index_cache_dir=tmp_path / "idx")
    flat_novel = "Tiểu thuyết về những người trẻ sống trong đô thị.\n" + " ".join(
        f"Nàng tiểu thuyết gia và chàng thám tử bước qua con phố {i} trong đêm mưa đầy bí ẩn."
        for i in range(1, 181)
    )
    bidx, bm25, _ = BookIndexStore(cfg.index_cache_dir).load_or_build(flat_novel, book_id="flat_nov", is_raw_text=True)
    assert bidx.metadata.genre == "fiction"

    res = AspectSummarizer(DualProtocolVLLMClient(cfg, transport=transport), cfg).summarize(bidx, bm25)
    assert "Tự Do Cá Nhân" in res.metadata["aspects"]
    assert res.metadata["flat_position_mode"] is True
    assert all(c["positions"] for c in res.citations)
    assert all(c["evidence_chunk_ids"] for c in res.citations)
    assert res.metadata["cross_chapter_sections"] >= 1


def test_mode2_respects_custom_request_and_no_nested_phan(tmp_path: Path) -> None:
    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        return {
            "choices": [{"message": {"content": "<think>\nVăn phong: sach\nĐộ dài: 120 từ\nCâu trích: d0_s0\n</think>\n" + _prose("Tóm tắt", 6)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 80, "total_tokens": 200},
        }

    cfg = BookSumV3Config(fast_path_max_tokens=100, chunk_max_words=400, index_cache_dir=tmp_path / "idx", verify_conclusion=False)
    book = (
        "Chương 1: Mở đầu\n" + _prose("Chương một", 160)
        + "\n\nChương 2: Kết thúc\n" + _prose("Chương hai", 20)
    )
    bidx, _, _ = BookIndexStore(cfg.index_cache_dir).load_or_build(
        book, book_id="m2_multi", indexer=BookIndexer(chunk_max_words=400), is_raw_text=True
    )
    res = SequentialSummarizer(DualProtocolVLLMClient(cfg, transport=transport), cfg, store=BookIndexStore(cfg.index_cache_dir)).summarize(
        bidx, target_words=None, custom_request="tóm tắt khoảng 500 từ"
    )
    assert res.target_words == 500
    assert "## Phần 1" not in res.summary


def test_api_worker_rejects_empty_oversize_and_invalid_modes(tmp_path: Path) -> None:
    cfg = BookSumV3Config(index_cache_dir=tmp_path / "idx", max_upload_bytes=128)
    svc = BookSumAPIService(cfg, db_path=tmp_path / "api.db", storage_dir=tmp_path / "uploads")
    try:
        with pytest.raises(ValueError):
            svc.upload_book("empty.txt", b"")
        with pytest.raises(PayloadTooLargeError):
            svc.upload_book("big.txt", b"a" * 512)
        with pytest.raises(ValueError):
            svc.submit_jobs(book_ids=["x"], mode="query", query="")
        with pytest.raises(ValueError):
            svc.submit_jobs(book_ids=["x"], mode="aspect_custom", custom_aspects=[])
        # Simulate stuck job recovery
        bid, jobs = svc.db.create_batch_and_jobs(book_ids=["b1"], mode="intro", params={})
        svc.db.update_job(jobs[0]["job_id"], status="summarizing")
        assert svc.db.recover_stuck_jobs() == 1
        assert svc.db.get_job(jobs[0]["job_id"])["status_code"] == "SERVER_RESTARTED"
    finally:
        svc.close()


def test_mode1_fail_closed_and_reaudit(tmp_path: Path) -> None:
    stages: list[str] = []

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "kiểm duyệt chống lộ kết" in sys_txt:
            stages.append("audit")
            # First audit empty (inconclusive -> fail-closed rewrite!), second audit clean NO
            return {"choices": [{"message": {"content": "" if len(stages) == 1 else "HAS_SPOILER: NO\nAn toàn."}, "finish_reason": "stop"}]}
        if "định vị độc giả" in sys_txt:
            return {"choices": [{"message": {"content": "**Dành cho ai:** Độc giả yêu truyện trinh thám cổ điển.\n**Không dành cho ai:** Người đọc chỉ thích tài liệu kỹ thuật."}, "finish_reason": "stop"}]}
        return {"choices": [{"message": {"content": "<think>\nVăn phong: sach\nĐộ dài: 180 từ\nCâu trích: d0_s0\n</think>\n" + _prose("Câu chuyện mở đầu tại biệt thự", 14)}, "finish_reason": "stop"}]}

    cfg = BookSumV3Config(index_cache_dir=tmp_path / "idx")
    fic = "Tiểu thuyết về cuộc điều tra bí ẩn.\nChương 1: Đêm mưa\n" + " ".join(
        f"Nàng bước vào biệt thự cổ {i} cùng chàng thám tử giữa đêm mưa đầy bí ẩn."
        for i in range(1, 41)
    )
    bidx, _, _ = BookIndexStore(cfg.index_cache_dir).load_or_build(fic, book_id="m1_fc", is_raw_text=True)
    res = IntroSummarizer(DualProtocolVLLMClient(cfg, transport=transport), cfg).summarize(bidx, target_words=180)
    assert res.metadata["audit_inconclusive"] is True
    assert res.metadata["spoiler_rewritten"] is True
    assert res.metadata["spoiler_audit_after_rewrite"] is False
    assert len(stages) == 2
