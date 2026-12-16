"""Offline end-to-end tests for BookSum v3.5 REST API + SQLite WAL + Multi-Book Batch."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from src.api.http_server import create_stdlib_http_server
from src.api.worker import BookSumAPIService
from src.core.config import BookSumV3Config
from src.core.vllm_adapter import DualProtocolVLLMClient

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = REPO_ROOT / "benchmarks" / "safe_baselines"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import api_acceptance_test  # noqa: E402


def _mock_transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
    sys_txt = payload["messages"][0]["content"]
    usr_txt = payload["messages"][-1]["content"]
    if "rút trích ĐÚNG 4 đến 6 trụ cột" in sys_txt:
        return {"choices": [{"message": {"content": "1. Tư duy\n2. Thực hành\n3. Rủi ro\n4. Tổng kết"}, "finish_reason": "stop"}]}
    if "tối đa 3 cụm từ khóa" in sys_txt:
        if "__UNANSWERABLE__" in usr_txt:
            return {"choices": [{"message": {"content": "Kubernetes\nDevOps"}, "finish_reason": "stop"}]}
        return {"choices": [{"message": {"content": "nội dung chính\nchương 1"}, "finish_reason": "stop"}]}
    if "Chấm điểm 0-3" in sys_txt:
        if "__UNANSWERABLE__" in usr_txt:
            return {"choices": [{"message": {"content": "SCORE: 0\nKhông có trong sách."}, "finish_reason": "stop"}]}
        return {"choices": [{"message": {"content": "SCORE: 3\nTrực tiếp trả lời."}, "finish_reason": "stop"}]}
    if "kiểm tra xem phần kết luận" in sys_txt:
        return {"choices": [{"message": {"content": "SUPPORTED\nĐúng với nguồn."}, "finish_reason": "stop"}]}
    if "kiểm duyệt chống lộ kết" in sys_txt:
        return {"choices": [{"message": {"content": "HAS_SPOILER: NO\nKhông lộ kết."}, "finish_reason": "stop"}]}

    # Include unique snippet prefix from <source_document> so each batch book gets a distinct independent summary
    doc_part = usr_txt.split("<source_document>", 1)[-1].strip()
    snippet = " ".join(doc_part.splitlines()[:3])[:160]
    if "tr. " in usr_txt:
        body = f"Tài liệu PDF nêu nội dung trọng tâm tại [Chương 1, tr. 1]. Ngữ cảnh: {snippet}"
    else:
        body = f"Tóm tắt độc lập cho tài liệu tại [Chương 1]. Ngữ cảnh: {snippet}"
    return {
        "choices": [{"message": {"content": f"<think>\nVăn phong: sach\nĐộ dài: 80 từ\nCâu trích: d0_s0\n</think>\n{body}"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 90, "completion_tokens": 45, "total_tokens": 135},
    }


def test_real_api_service_passes_all_7_acceptance_checks(tmp_path: Path) -> None:
    cfg = BookSumV3Config(
        max_concurrency=4,
        agent_server=None,
        index_cache_dir=tmp_path / "index_cache",
        verify_conclusion=False,
    )
    client = DualProtocolVLLMClient(cfg, transport=_mock_transport)
    service = BookSumAPIService(
        cfg,
        db_path=tmp_path / "booksum.db",
        storage_dir=tmp_path / "uploads",
        client=client,
    )
    srv, url = create_stdlib_http_server(service)
    try:
        res = api_acceptance_test.run_api_acceptance(url, concurrency=4)
        assert res["passed"] is True, f"Real API acceptance failed: {res['checks']}"
        assert len(res["checks"]) == 7

        # Verify sync endpoint & sha256 upload deduplication
        sync_res = service.summarize_sync(
            filename="sync_test.txt",
            raw_bytes="Chương 1: Mở đầu\nNguyên tắc quản lý hiệu quả và kỷ luật. ".encode("utf-8") * 5,
            mode="intro",
        )
        assert sync_res["status"] == "completed" and sync_res["summary"]

        dup = service.upload_book(
            filename="sync_test_dup.txt",
            raw_bytes="Chương 1: Mở đầu\nNguyên tắc quản lý hiệu quả và kỷ luật. ".encode("utf-8") * 5,
        )
        assert dup["index_cache_hit"] is True and dup["book_id"] == sync_res["book_id"]
    finally:
        srv.shutdown()
        srv.server_close()
        service.close()


def test_api_server_cli_help_and_b200_yaml() -> None:
    import subprocess
    import sys

    cfg = BookSumV3Config.from_yaml(Path(__file__).resolve().parents[1] / "configs" / "b200_vllm.yaml")
    assert cfg.think_server == "http://localhost:8180"
    assert cfg.agent_server == "http://localhost:8181"
    proc = subprocess.run([sys.executable, "-m", "src.api.server", "--help"], capture_output=True, text=True, check=True)
    assert "--config" in proc.stdout and "--backend" in proc.stdout
