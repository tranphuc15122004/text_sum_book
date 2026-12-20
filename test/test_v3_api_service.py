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


def _build_minimal_pdf(page_texts: list[str]) -> bytes:
    """Create a valid multi-page text-layer PDF using pure Python (no external assets required)."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_id = add_obj(b"<< /Type /Catalog /Pages 2 0 R >>")
    assert catalog_id == 1
    pages_placeholder_id = add_obj(b"")  # 2 0 obj
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: list[int] = []
    for txt in page_texts:
        safe = txt.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({safe}) Tj ET".encode("latin-1", errors="replace")
        content_id = add_obj(b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n" + stream + b"\nendstream")
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_placeholder_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_placeholder_id - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")

    buf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, obj in enumerate(objects, 1):
        offsets.append(len(buf))
        buf.extend(f"{idx} 0 obj\n".encode("ascii"))
        buf.extend(obj)
        buf.extend(b"\nendobj\n")
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))
    buf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("ascii"))
    return bytes(buf)


def test_real_api_service_passes_all_7_acceptance_checks(tmp_path: Path) -> None:
    text_pdf = tmp_path / "sample_text.pdf"
    text_pdf.write_bytes(
        _build_minimal_pdf(
            [
                "Chuong 1: Khoi dau. Noi dung chinh duoc de cap o trang 1 voi cac nguyen tac quan ly.",
                "Chuong 2: Thuc hanh. Cac vi du minh hoa va bai hoc thuc te nam o trang 2.",
            ]
        )
    )
    scan_pdf = tmp_path / "sample_scan.pdf"
    scan_pdf.write_bytes(_build_minimal_pdf(["", ""]))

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
        res = api_acceptance_test.run_api_acceptance(
            url,
            text_pdf_path=text_pdf,
            scan_pdf_path=scan_pdf,
            concurrency=4,
        )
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
    assert cfg.think_model == "summ-8b"
    assert cfg.agent_server is None
    assert cfg.agent_model is None
    proc = subprocess.run([sys.executable, "-m", "src.api.server", "--help"], capture_output=True, text=True, check=True)
    assert "--config" in proc.stdout and "--backend" in proc.stdout


def test_api_acceptance_requires_real_ocr_adapter(tmp_path: Path) -> None:
    """A scanned PDF must be processed by an OCR adapter when OCR is required."""
    text_pdf = tmp_path / 'text.pdf'
    text_pdf.write_bytes(_build_minimal_pdf(['Chuong 1 Noi dung chinh duoc de cap tai trang 1 voi nhieu thong tin cua cuon sach.']))
    scan_pdf = tmp_path / 'scan.pdf'
    scan_pdf.write_bytes(_build_minimal_pdf(['', '']))

    class FakeOCR:
        def __init__(self) -> None:
            self.calls = 0

        def extract_markdown(self, path: Path) -> list[str]:
            self.calls += 1
            return ['Chương 1: Nội dung gốc được nhận dạng từ trang quét.'] * 2

    adapter = FakeOCR()
    cfg = BookSumV3Config(max_concurrency=4, index_cache_dir=tmp_path / 'index', verify_conclusion=False)
    service = BookSumAPIService(cfg, db_path=tmp_path / 'books.db', storage_dir=tmp_path / 'uploads',
                                client=DualProtocolVLLMClient(cfg, transport=_mock_transport), ocr_adapter=adapter)
    server, url = create_stdlib_http_server(service)
    try:
        result = api_acceptance_test.run_api_acceptance(url, text_pdf_path=text_pdf, scan_pdf_path=scan_pdf,
                                                        require_ocr=True)
        assert result['passed'], result['checks']
        assert adapter.calls == 1
    finally:
        server.shutdown()
        server.server_close()
        service.close()


def test_scan_without_ocr_does_not_claim_ocr_was_applied(tmp_path: Path) -> None:
    cfg = BookSumV3Config(index_cache_dir=tmp_path / 'index')
    service = BookSumAPIService(cfg, db_path=tmp_path / 'books.db', storage_dir=tmp_path / 'uploads')
    try:
        result = service.upload_book('scan.pdf', _build_minimal_pdf(['', '']))
        assert result['input_format'] == 'pdf_scan'
        assert result['ocr_applied'] is False
        assert result['word_count'] == 0
    finally:
        service.close()


def test_configured_ocr_adapter_errors_are_not_replaced_by_placeholder(tmp_path: Path) -> None:
    class FailingOCR:
        def extract_markdown(self, path: Path) -> list[str]:
            raise RuntimeError('OCR failed')

    cfg = BookSumV3Config(index_cache_dir=tmp_path / 'index')
    service = BookSumAPIService(cfg, db_path=tmp_path / 'books.db', storage_dir=tmp_path / 'uploads', ocr_adapter=FailingOCR())
    try:
        import pytest
        with pytest.raises(RuntimeError, match='OCR failed'):
            service.upload_book('scan.pdf', _build_minimal_pdf(['', '']))
    finally:
        service.close()


def test_server_configuration_connects_marker_adapter(tmp_path: Path) -> None:
    marker = tmp_path / 'marker_single'
    marker.write_text('''#!/usr/bin/env python3
import pathlib, sys
out = pathlib.Path(sys.argv[sys.argv.index('--output_dir') + 1])
(out / 'result.md').write_text('{0}' + '-' * 40 + '\\nChương 1: Nội dung từ bản quét.\\n', encoding='utf-8')
''', encoding='utf-8')
    marker.chmod(0o755)
    cfg = BookSumV3Config(index_cache_dir=tmp_path / 'index', ocr_executable=str(marker))
    service = BookSumAPIService(cfg, db_path=tmp_path / 'books.db', storage_dir=tmp_path / 'uploads')
    try:
        result = service.upload_book('scan.pdf', _build_minimal_pdf(['']))
        assert result['ocr_applied'] is True
        assert result['word_count'] > 0
    finally:
        service.close()
