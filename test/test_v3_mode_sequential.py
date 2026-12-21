"""Offline unit & integration tests for BookSum v3.5 Mode 2 (`sequential`), facade & eval runner."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from src.core.config import BookSumV3Config
from src.core.vllm_adapter import ContextLengthError, DualProtocolVLLMClient
from src.indexing.indexer import BookIndexer
from src.indexing.store import BookIndexStore
from src.modes.sequential import SequentialSummarizer
from src.pipeline import summarize_book_v3

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = REPO_ROOT / "benchmarks" / "safe_baselines"
SUMM_INFER_DIR = REPO_ROOT / "baselines" / "summ_infer"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))
if str(SUMM_INFER_DIR) not in sys.path:
    sys.path.insert(0, str(SUMM_INFER_DIR))

import run_eval  # noqa: E402
from summ_agent.length_control import compliance, parse_length_request  # noqa: E402
from summ_agent.persona import unsupported_items  # noqa: E402
from summ_agent.verify import degenerate  # noqa: E402

THINK_UTILS = {
    "compliance": compliance,
    "parse_length_request": parse_length_request,
    "unsupported_items": unsupported_items,
    "degenerate": degenerate,
}


def _make_chaptered_book(n_chapters: int = 4, words_per_ch: int = 120, include_boilerplate: bool = True) -> str:
    parts = []
    if include_boilerplate:
        parts.append("Lời cảm ơn\nXin gửi lời cảm ơn tới nhà xuất bản và bạn đọc.")
    for c in range(1, n_chapters + 1):
        body = " ".join([f"Luận điểm trọng tâm chương {c} về quản trị chiến lược thực tiễn."] * (words_per_ch // 12 + 1))
        parts.append(f"Chương {c}: Nội dung chương {c}\n{body}")
    if include_boilerplate:
        parts.append("Tài liệu tham khảo\nTham khảo các công trình nghiên cứu kinh điển.")
    return "\n\n".join(parts)


def test_mode2_fast_path_single_shot(tmp_path: Path) -> None:
    calls = {"n": 0}

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        calls["n"] += 1
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "<think>\nVăn phong: sach\nĐộ dài: khoảng 300 từ\nCâu trích: d0_s0\n</think>\n"
                            "## Chương 1: Nội dung chương 1\nTóm tắt trọng tâm chương 1.\n\n"
                            "## Chương 2: Nội dung chương 2\nTóm tắt trọng tâm chương 2 và kết luận."
                        )
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 500, "completion_tokens": 80, "total_tokens": 580},
        }

    cfg = BookSumV3Config(fast_path_max_tokens=15_000, index_cache_dir=tmp_path / "cache", verify_conclusion=True)
    client = DualProtocolVLLMClient(cfg, transport=transport)
    book_path = tmp_path / "short_book.txt"
    book_path.write_text(_make_chaptered_book(n_chapters=2, words_per_ch=120), encoding="utf-8")

    res = summarize_book_v3(book_path, mode="sequential", config=cfg, client=client, target_words=300)
    assert res.route == "fast_path_single_shot"
    assert calls["n"] == 1
    assert "Chương 1" in res.summary and "Chương 2" in res.summary
    assert "boilerplate_free" not in res.verification["failed_checks"]


def test_mode2_pyramid_cache_overflow_tail_anchor_and_binary_verify(tmp_path: Path) -> None:
    call_stages: list[str] = []
    overflow_triggered = {"done": False}
    verify_calls = {"n": 0}

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][-1]["content"]

        if "kiểm tra xem phần kết luận" in sys_txt:
            verify_calls["n"] += 1
            if verify_calls["n"] == 1:
                return {"choices": [{"message": {"content": "UNSUPPORTED\nThiếu ý kết luận chương cuối."}, "finish_reason": "stop"}]}
            return {"choices": [{"message": {"content": "SUPPORTED\nKhớp hoàn toàn với chương cuối."}, "finish_reason": "stop"}]}

        # Force 1 ContextLengthError on Chapter 2 first attempt to exercise recursive split-and-merge
        if "Chương 2:" in usr_txt and not overflow_triggered["done"] and "Hợp nhất các đoạn" not in usr_txt:
            overflow_triggered["done"] = True
            raise ContextLengthError("mock HTTP 400 context overflow")

        call_stages.append(usr_txt[:40])
        if "Tóm tắt liền mạch" in usr_txt or "Tổng hợp liền mạch" in usr_txt or "Chỉnh lại đoạn kết" in usr_txt:
            body = "\n\n".join(
                f"## Chương {i}: Nội dung chương {i}\n" + " ".join(["Nội dung phân tích cốt lõi."] * 40)
                for i in range(1, 5)
            )
        else:
            body = " ".join(
                f"Tóm tắt chương phần {k} bảo toàn luận điểm chính về chiến lược và ví dụ trọng tâm số {k}."
                for k in range(1, 15)
            )
        return {
            "choices": [
                {
                    "message": {
                        "content": f"<think>\nVăn phong: sach\nĐộ dài: 120 từ\nCâu trích: d0_s0\n</think>\n{body}"
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280},
        }

    # Set fast_path_max_tokens low so Chapter-Aware Parallel Pyramid runs cleanly on 4-chapter book
    cfg = BookSumV3Config(
        max_concurrency=4,
        fast_path_max_tokens=100,
        chunk_max_words=150,
        max_model_len=800,  # Triggers L2 chapter-group reduce + Tail Anchor check
        index_cache_dir=tmp_path / "idx_cache",
        verify_conclusion=True,
    )
    client = DualProtocolVLLMClient(cfg, transport=transport)
    store = BookIndexStore(cfg.index_cache_dir)
    book_txt = _make_chaptered_book(n_chapters=4, words_per_ch=180, include_boilerplate=True)
    bidx, _, hit1 = store.load_or_build(book_txt, book_id="long_biz", indexer=BookIndexer(chunk_max_words=150), is_raw_text=True)
    assert hit1 is False

    engine = SequentialSummarizer(client, cfg, store=store)
    res1 = engine.summarize(bidx, target_words=400, index_cache_hit=hit1)
    assert res1.route == "chapter_aware_pyramid"
    assert overflow_triggered["done"] is True
    assert res1.status_code == "OK"
    assert res1.l1_cache_hit is False
    # Verify all 4 chapter headings appear in ascending order and front/back matter did not leak
    pos = [res1.summary.find(f"Chương {i}") for i in range(1, 5)]
    assert all(p >= 0 for p in pos) and pos == sorted(pos)
    assert "nhà xuất bản" not in res1.summary.lower()

    # Second run on same book must hit L1 cache and reduce total LLM calls
    calls_run1 = len(res1.call_logs)
    bidx2, _, hit2 = store.load_or_build(book_txt, book_id="long_biz", is_raw_text=True)
    res2 = engine.summarize(bidx2, target_words=400, index_cache_hit=hit2)
    assert hit2 is True and res2.l1_cache_hit is True
    assert len(res2.call_logs) < calls_run1


def test_run_eval_booksum_v3_integration(tmp_path: Path) -> None:
    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "kiểm tra xem phần kết luận" in sys_txt:
            return {"choices": [{"message": {"content": "SUPPORTED\nChính xác."}, "finish_reason": "stop"}]}
        return {
            "choices": [
                {
                    "message": {
                        "content": "<think>\nVăn phong: sach\nĐộ dài: 250 từ\nCâu trích: d0_s0\n</think>\n"
                        + " ".join(
                            f"Luận điểm {i} bàn về {'tài chính' if i % 3 == 0 else ('nhân sự' if i % 3 == 1 else 'sản phẩm')} giúp tăng hiệu quả doanh nghiệp bước {i * 2}."
                            for i in range(1, 22)
                        )
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 60, "total_tokens": 160},
        }

    out_dir = tmp_path / "eval_v3"
    book_text = _make_chaptered_book(n_chapters=3, words_per_ch=100, include_boilerplate=False)
    tasks = [
        {
            "split": "SAFE",
            "mode": "sequential",
            "book_id": "b_test",
            "book_name": "b_test.txt",
            "book_sha256": "abc123",
            "bucket": "<4K",
            "genre": "non_fiction",
            "page_count": None,
            "in_words": len(book_text.split()),
            "est_tokens": int(len(book_text.split()) * 1.35),
            "toc_headings": [{"index": i, "title": f"Chương {i}"} for i in range(1, 4)],
            "text": book_text,
            "request_text": "Tóm tắt theo trình tự khoảng 300 từ",
            "target_words": 300,
            "probe_id": "",
            "probe_meta": {},
        },
        {
            "split": "SAFE",
            "mode": "intro",
            "book_id": "b_test",
            "book_name": "b_test.txt",
            "book_sha256": "abc123",
            "bucket": "<4K",
            "genre": "non_fiction",
            "page_count": None,
            "in_words": len(book_text.split()),
            "est_tokens": int(len(book_text.split()) * 1.35),
            "toc_headings": [],
            "text": book_text,
            "request_text": "intro",
            "target_words": 200,
            "probe_id": "",
            "probe_meta": {},
        },
    ]
    written: list[dict[str, Any]] = []
    recs = run_eval.run_booksum_v3(
        tasks=tasks,
        server="http://mock:8180",
        model="summ-8b",
        max_tokens=1024,
        temperature=0.0,
        enable_thinking=True,
        timeout=60,
        max_concurrency=2,
        out_dir=out_dir,
        think_utils=THINK_UTILS,
        done_keys=set(),
        record_writer=written.append,
        transport=transport,
    )
    assert len(recs) == 2 and len(written) == 2
    assert recs[0]["status"] == "ok" and recs[0]["v3_route"] == "fast_path_single_shot"
    assert recs[1]["status"] == "ok" and recs[1]["v3_route"] == "nonfiction_toc_lead"
    uid0 = recs[0]["sample_uid"]
    trace_file = out_dir / "artifacts" / "traces" / f"{uid0}.json"
    assert trace_file.exists()
    trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
    assert "v3_verification" in trace_data and "v3_metadata" in trace_data
