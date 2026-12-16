"""Offline unit & integration tests for BookSum v3.5 Shared Core (src/core) and Indexing (src/indexing)."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from src.core.config import BookSumV3Config
from src.core.think_protocol import (
    NEUTRAL_ANALYST_NOTE,
    build_think_messages,
    detokenize,
    length_compliance,
    parse_length_request,
    parse_think_output,
    render_numbered_docs,
    split_sentences,
    strip_artifacts,
)
from src.core.verifier import (
    call_with_retry,
    detect_boilerplate,
    is_degenerate,
    unsupported_items,
    verify_conclusion_binary,
    verify_summary,
)
from src.core.vllm_adapter import ContextLengthError, DualProtocolVLLMClient
from src.indexing.bm25 import HybridRetriever, VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.store import BookIndexStore
from src.indexing.vietnamese import VN_LOWER_CHARS, VN_UPPER_CHARS, normalize_vietnamese_text, tokenize_vi_search


def test_config_yaml_loading(tmp_path: Path) -> None:
    b200_cfg = BookSumV3Config.from_yaml(Path("configs/b200_vllm.yaml"))
    assert b200_cfg.think_model == "summ-8b"
    assert b200_cfg.max_concurrency == 8
    assert b200_cfg.fast_path_max_tokens == 15_000
    assert b200_cfg.enable_thinking is True

    t4_cfg = BookSumV3Config.from_yaml(Path("configs/t4_dev.yaml"))
    assert t4_cfg.max_concurrency == 1
    assert t4_cfg.enable_thinking is False


def test_think_protocol_sentences_tags_and_cleanup() -> None:
    text = "PGS. TS. Nguyễn Văn A công bố nghiên cứu mới. Kết quả đạt 95% độ chính xác tại TP. HCM."
    sents = split_sentences(text)
    assert len(sents) == 2

    rendered, docs = render_numbered_docs([text])
    assert "[d0_s0]" in rendered and "[d0_s1]" in rendered
    assert len(docs[0]["sentences"]) == 2

    msgs, spec = build_think_messages([text], request="khoảng 20 từ", neutral_framing=True)
    assert NEUTRAL_ANALYST_NOTE in msgs[0]["content"]
    assert "<source_document>" in msgs[1]["content"]
    assert spec is not None and spec["min"] == 17 and spec["max"] == 23

    harmony_raw = (
        "<|channel|>analysis<|message|>Văn phong: sach\nĐộ dài: 20 từ\nCâu trích: d0_s0, d0_s1"
        "<|end|><|start|>assistant<|channel|>final<|message|>[d0_s0] Nghiên cứu đạt 95 % tại Hà_Nội ."
    )
    parsed = parse_think_output(harmony_raw)
    assert parsed["has_think"] is True
    assert parsed["evidence_ids"] == ["d0_s0", "d0_s1"]
    cleaned = detokenize(strip_artifacts(parsed["summary"]))
    assert "[d0_s0]" not in cleaned
    assert "Hà Nội." in cleaned

    req_range = parse_length_request("từ 1800 đến 2500 từ")
    assert req_range is not None and req_range["min"] == 1800 and req_range["max"] == 2500
    assert length_compliance(" ".join(["từ"] * 2000), req_range) == 1.0


def test_vllm_adapter_parallel_overflow_and_agentic_loop() -> None:
    seen_payloads: list[dict[str, Any]] = []
    agent_step = {"n": 0}

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        seen_payloads.append(payload)
        if payload.get("tools"):
            agent_step["n"] += 1
            step = agent_step["n"]
            if step == 1:
                tc = {"id": "c1", "function": {"name": "search", "arguments": json.dumps({"query": "nguyên tắc"})}}
                return {"choices": [{"message": {"content": "", "tool_calls": [tc]}, "finish_reason": "tool_calls"}], "usage": {"total_tokens": 30}}
            if step == 2:
                tc = {"id": "c2", "function": {"name": "read_document", "arguments": json.dumps({"doc_id": "d0", "start": 0, "count": 5})}}
                return {"choices": [{"message": {"content": "", "tool_calls": [tc]}, "finish_reason": "tool_calls"}], "usage": {"total_tokens": 30}}
            if step == 3:
                tc = {"id": "c3", "function": {"name": "mark_evidence", "arguments": json.dumps({"sentence_ids": "d0_s0"})}}
                return {"choices": [{"message": {"content": "", "tool_calls": [tc]}, "finish_reason": "tool_calls"}], "usage": {"total_tokens": 20}}
            tc = {"id": "c4", "function": {"name": "submit_summary", "arguments": json.dumps({"summary": "Tóm tắt agentic chính xác [d0_s0]."})}}
            return {"choices": [{"message": {"content": "", "tool_calls": [tc]}, "finish_reason": "tool_calls"}], "usage": {"total_tokens": 25}}

        content = str(payload["messages"][-1]["content"])
        if "__OVERFLOW__" in content:
            raise ContextLengthError("maximum context length exceeded")
        return {
            "choices": [
                {
                    "message": {
                        "content": "<think>\nVăn phong: sach\nĐộ dài: 50 từ\nCâu trích: d0_s0\n</think>\nĐầu ra sạch: "
                        + content[:20].replace("\n", " "),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 15, "total_tokens": 35},
        }

    cfg = BookSumV3Config(max_concurrency=4, temperature=0.0, enable_thinking=True)
    client = DualProtocolVLLMClient(cfg, transport=transport)

    # Parallel mapping preserves order
    out_order = client.map_parallel(lambda x: x * 10, [1, 2, 3, 4])
    assert out_order == [10, 20, 30, 40]

    # Think protocol parameters match greedy training spec
    logs: list[dict[str, Any]] = []
    res = client.summarize_think(["Văn bản kiểm thử nguyên tắc số 1."], stage="unit_think", call_logs=logs)
    assert "Đầu ra sạch:" in res["summary"]
    assert seen_payloads[-1]["top_p"] == 1.0 and seen_payloads[-1]["top_k"] == -1
    assert seen_payloads[-1]["chat_template_kwargs"]["enable_thinking"] is True
    assert len(logs) == 1

    # Overflow raises ContextLengthError cleanly
    with pytest.raises(ContextLengthError):
        client.summarize_think(["__OVERFLOW__ nội dung quá dài"])

    # Agentic 4-tool loop completes cleanly
    ag = client.run_agentic(["Nguyên tắc cốt lõi là minh bạch. Dữ kiện bổ sung."], request="Tìm nguyên tắc")
    assert ag["submitted"] is True
    assert ag["calls"] == ["search", "read_document", "mark_evidence", "submit_summary"]
    assert ag["evidence_ids"] == ["d0_s0"]
    assert "Tóm tắt agentic chính xác" in ag["summary"]


def test_verifier_and_binary_conclusion_check() -> None:
    assert is_degenerate("abc " * 70) is True
    assert detect_boilerplate("Lời cảm ơn nhà xuất bản đã hỗ trợ.") == ["lời cảm ơn", "nhà xuất bản"]
    unsup = unsupported_items("Doanh thu 9999 tỷ USD tại XYZCorp.", "Doanh thu năm ngoái tăng trưởng ổn định.")
    assert "9999" in unsup and "XYZCorp" not in unsup  # XYZCorp is mixed-case; all-caps acronym check:
    unsup2 = unsupported_items("Tổ chức QWERTY công bố 8888.", "Văn bản không có chữ viết tắt này.")
    assert "QWERTY" in unsup2 and "8888" in unsup2

    ver = verify_summary(
        "Nội dung ở Chương 99 vượt ngoài mục lục.",
        "Chương 1: Mở đầu.",
        toc_headings=[{"index": 1, "title": "Chương 1"}],
        page_count=10,
    )
    assert ver.passed is False and "citations" in ver.failed_checks

    # Binary conclusion verifier
    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        return {"choices": [{"message": {"content": "UNSUPPORTED\nĐảo ngược kết luận tác giả."}, "finish_reason": "stop"}]}

    client = DualProtocolVLLMClient(BookSumV3Config(), transport=transport)
    ok, msg = verify_conclusion_binary(client, "Kết luận A.", "Nguồn kết luận B.")
    assert ok is False and "UNSUPPORTED" in msg

    # call_with_retry retries on truncated output
    calls = {"c": 0}

    def gen_fn(temp: float, mtoks: int) -> dict[str, Any]:
        calls["c"] += 1
        return {"summary": "OK" if calls["c"] == 2 else "Bị cắt", "truncated": calls["c"] == 1, "artifacts": []}

    best_r, best_v = call_with_retry(
        gen_fn,
        lambda r: verify_summary(r["summary"], "OK", truncated=r["truncated"]),
        max_attempts=2,
    )
    assert calls["c"] == 2 and best_v.passed and best_r["summary"] == "OK"


def test_vietnamese_normalization_and_unicode_safety() -> None:
    # Check disjoint lower/upper char sets (regression check against Python [A-ZÀ-Ỹ] trap)
    assert not (set(VN_UPPER_CHARS) & set(VN_LOWER_CHARS))
    raw = "\ufeff<p>Mục lụcKhông Đời Nào!</p>\n<br>Câu một kết thúc.Chương 1: Mở đầu\nDòng kết thúc.Chữ mới"
    normed = normalize_vietnamese_text(raw)
    assert "<p>" not in normed and "<br>" not in normed
    assert "Mục lục\nKhông Đời Nào!" in normed
    assert "kết thúc.\nChương 1: Mở đầu" in normed
    assert "kết thúc. Chữ mới" in normed

    toks = tokenize_vi_search("Quản trị rủi ro tài chính")
    assert "quản_trị" in toks and "ascii:quan" in toks


def test_book_indexer_guards_bm25_and_sha256_store(tmp_path: Path) -> None:
    # Book with early non-dotted TOC repeating chapter headings + front matter + body chapters + back matter + oversized chapter
    ch1_body = " ".join(["Chiến lược kinh doanh và mô hình phân tích dữ liệu thực tế."] * 60)
    ch2_body = " ".join(["Phân bổ nguồn lực tài chính dài hạn trong doanh nghiệp."] * 250)  # > chunk_max_words=450 test
    ch3_body = " ".join(["Tổng kết mô hình quản trị hiện đại và bài học áp dụng."] * 50)
    book_txt = (
        "Mục lục\nChương 1: Tư duy nền tảng\nChương 2: Triển khai thực tế\nChương 3: Kết luận\n\n"
        "Lời cảm ơn\nCảm ơn bạn đọc đã tải ebook miễn phí.\n\n"
        f"Chương 1: Tư duy nền tảng\n{ch1_body}\n\n"
        f"Chương 2: Triển khai thực tế\n{ch2_body}\n\n"
        f"Chương 3: Kết luận\n{ch3_body}\n\n"
        "Tài liệu tham khảo\nDanh mục sách tham khảo 1, 2, 3."
    )
    book_file = tmp_path / "chien-luoc-kinh-doanh.txt"
    book_file.write_text(book_txt, encoding="utf-8")

    store = BookIndexStore(tmp_path / "cache")
    idxer = BookIndexer(chunk_max_words=450)
    bidx, bm25, hit1 = store.load_or_build(book_file, indexer=idxer)
    assert hit1 is False
    assert bidx.metadata.genre == "non_fiction"
    assert bidx.metadata.structure_type == "chaptered"
    # TOC + Lời cảm ơn -> front_matter; Tài liệu tham khảo -> back_matter; Ch1..3 -> body
    roles = [(c.title, c.section_role) for c in bidx.chapters]
    assert len(bidx.body_chapters) == 3, f"Unexpected roles: {roles}"
    assert any(c.section_role == "front_matter" for c in bidx.chapters)
    assert any(c.section_role == "back_matter" for c in bidx.chapters)
    # Oversized Chapter 2 must have been split into >1 sub-chunks
    ch2_chunks = bidx.chunks_for_chapter(bidx.body_chapters[1].chapter_id)
    assert len(ch2_chunks) >= 2
    assert ch2_chunks[0].contextual_header.startswith("[Sách:")

    # BM25 searches accented + unaccented Vietnamese properly & obeys chapter_cap
    hits = bm25.search("phân bổ nguồn lực tài chính", top_k=3, chapter_cap=1)
    assert hits and hits[0][0].startswith(ch2_chunks[0].chunk_id[:4])

    # HybridRetriever check
    ret = HybridRetriever(bm25, bidx.chunks)
    r_hits = ret.retrieve("chiến lược kinh doanh", top_k=2, chapter_cap=1)
    assert len(r_hits) >= 1

    # Second call hits SHA-256 cache
    bidx2, _, hit2 = store.load_or_build(book_file, indexer=idxer)
    assert hit2 is True and bidx2.metadata.content_sha256 == bidx.metadata.content_sha256

    # L1 cache persistence
    store.save_l1_cache(bidx.metadata.content_sha256, "summ-8b|m2", {"ch_3": "Note chương 1"})
    assert store.load_l1_cache(bidx.metadata.content_sha256, "summ-8b|m2")["ch_3"] == "Note chương 1"

    # Anthology numbered-list guard: 30 short numbered Q&A lines must stay anthology/flat, NOT 30 fake chapters
    quiz_txt = "\n\n".join(f"{i}. Câu hỏi đố vui số {i} là gì?\nĐáp án ngắn gọn số {i}." for i in range(1, 35))
    quiz_idx = idxer.index_text(quiz_txt, book_id="666-cau-do-dan-gian")
    assert quiz_idx.metadata.genre == "anthology"
    assert quiz_idx.metadata.structure_type == "flat"
