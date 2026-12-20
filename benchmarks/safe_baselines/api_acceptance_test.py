#!/usr/bin/env python3
"""End-to-End REST API, PDF/OCR, Multi-Book Batch, and Cache Acceptance Suite.

Validates the BookSum product REST API contract (`POST /api/v1/books/upload`,
`POST /api/v1/jobs`, `GET /api/v1/jobs/{job_id}`, `GET /api/v1/batches/{batch_id}`,
`GET /health`) using pure Python stdlib. Pass `--self-test` to verify the harness
against an embedded mock server offline.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEXT_PDF = REPO_ROOT / "data" / "sample" / "general_fiction" / "medium_jekyll_and_hyde" / "source.pdf"
DEFAULT_SCAN_PDF = REPO_ROOT / "data" / "sample" / "ocr_test" / "scanned_math_excerpt" / "source.pdf"


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: int = 60) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, {"error": body}


def _poll_job(base_url: str, job_id: str, timeout_s: float = 60.0) -> dict[str, Any]:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        code, data = _http_json("GET", f"{base_url.rstrip('/')}/api/v1/jobs/{job_id}")
        if code != 200:
            raise RuntimeError(f"GET /api/v1/jobs/{job_id} returned HTTP {code}: {data}")
        if data.get("status") in ("completed", "done", "ok", "failed", "error"):
            return data
        time.sleep(0.05)
    raise TimeoutError(f"Timed out polling job {job_id}")


def _build_minimal_text_pdf() -> bytes:
    """Build a valid 2-page PDF with real text streams when data/sample is absent."""
    objects = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R 6 0 R] /Count 2 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
    ]
    s1 = b"BT /F1 12 Tf 72 720 Td (Chuong 1: Nguyen tac quan ly tai chinh co ban va dau tu hieu qua.) Tj ET"
    objects.append(b"4 0 obj\n<< /Length " + str(len(s1)).encode() + b" >>\nstream\n" + s1 + b"\nendstream\nendobj\n")
    objects.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objects.append(b"6 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 7 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n")
    s2 = b"BT /F1 12 Tf 72 720 Td (Chuong 2: Chien luoc thuc hanh kiem thu chat luong san pham.) Tj ET"
    objects.append(b"7 0 obj\n<< /Length " + str(len(s2)).encode() + b" >>\nstream\n" + s2 + b"\nendstream\nendobj\n")
    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(buf))
        buf.extend(obj)
    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode())
    buf.extend(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    return bytes(buf)


def run_api_acceptance(
    base_url: str,
    text_pdf_path: Path = DEFAULT_TEXT_PDF,
    scan_pdf_path: Path = DEFAULT_SCAN_PDF,
    concurrency: int = 4,
    require_ocr: bool = False,
) -> dict[str, Any]:
    """Execute all 7 product API & batch acceptance checks against `base_url`."""
    base = base_url.rstrip("/")
    checks: list[dict[str, Any]] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"check": name, "passed": ok, "detail": detail})

    # 1. Health check
    st, hdata = _http_json("GET", f"{base}/health")
    record("1_health", st == 200, f"status={st}, payload={hdata}")

    # 2. Single TXT upload + Mode 2 sequential job
    sample_txt = (
        "Chương 1: Khởi đầu\nNguyên tắc đầu tiên là tập trung vào giá trị thực tế.\n\n"
        "Chương 2: Thực hành\nQuy trình kiểm thử giúp đảm bảo chất lượng."
    )
    st, up_txt = _http_json(
        "POST",
        f"{base}/api/v1/books/upload",
        {"filename": "sample_book.txt", "content_b64": base64.b64encode(sample_txt.encode("utf-8")).decode("ascii")},
    )
    txt_bid = up_txt.get("book_id")
    st_j, job_resp = _http_json("POST", f"{base}/api/v1/jobs", {"book_ids": [txt_bid], "mode": "sequential"})
    jid = (job_resp.get("jobs") or [{}])[0].get("job_id")
    j_res = _poll_job(base, jid) if jid else {}
    record(
        "2_single_txt_sequential",
        st in (200, 201) and st_j in (200, 202) and bool(j_res.get("summary")),
        f"book_id={txt_bid}, job_id={jid}, len={len((j_res.get('summary') or '').split())}w",
    )

    # 3. PDF text-layer upload + Mode 4 page citation [Chương X, tr. Y]
    pdf_bytes = text_pdf_path.read_bytes() if text_pdf_path.exists() else _build_minimal_text_pdf()
    st_p, up_pdf = _http_json(
        "POST",
        f"{base}/api/v1/books/upload",
        {"filename": text_pdf_path.name, "content_b64": base64.b64encode(pdf_bytes).decode("ascii")},
    )
    pdf_bid = up_pdf.get("book_id")
    _, pdf_job_resp = _http_json(
        "POST",
        f"{base}/api/v1/jobs",
        {"book_ids": [pdf_bid], "mode": "query", "query": "Nội dung chính được đề cập ở trang nào?"},
    )
    pdf_jid = (pdf_job_resp.get("jobs") or [{}])[0].get("job_id")
    pdf_res = _poll_job(base, pdf_jid) if pdf_jid else {}
    pdf_sum = pdf_res.get("summary") or ""
    has_page_cite = ("tr." in pdf_sum.lower()) or ("trang" in pdf_sum.lower())
    record(
        "3_pdf_text_page_citation",
        st_p in (200, 201) and bool(pdf_sum) and has_page_cite,
        f"book_id={pdf_bid}, page_count={up_pdf.get('page_count')}, has_page_cite={has_page_cite}",
    )

    # 4. Scanned PDF OCR fallback handling (A10: verify ocr_applied and controlled job execution)
    has_scan_file = scan_pdf_path.exists()
    scan_bytes = scan_pdf_path.read_bytes() if has_scan_file else b"%PDF-1.4\n%%EOF"
    scan_fname = scan_pdf_path.name if has_scan_file else "fallback_scan.pdf"
    st_s, up_scan = _http_json(
        "POST",
        f"{base}/api/v1/books/upload",
        {"filename": scan_fname, "content_b64": base64.b64encode(scan_bytes).decode("ascii")},
    )
    ocr_applied = bool(up_scan.get("ocr_applied"))
    scan_job_ok = False
    scan_job_status = None
    if st_s in (200, 201) and up_scan.get("book_id"):
        _, scan_job_resp = _http_json(
            "POST",
            f"{base}/api/v1/jobs",
            {"book_ids": [up_scan["book_id"]], "mode": "sequential"},
        )
        scan_jid = (scan_job_resp.get("jobs") or [{}])[0].get("job_id")
        scan_res = _poll_job(base, scan_jid) if scan_jid else {}
        scan_job_status = scan_res.get("status_code")
        scan_job_ok = bool((scan_res.get("summary") or "").strip())
        if up_scan.get("word_count") == 0 and scan_job_status == "EMPTY_BOOK" and not require_ocr:
            ocr_ok = True
        else:
            ocr_ok = ocr_applied and scan_job_ok and (not require_ocr or (up_scan.get("word_count") or 0) > 0)
    else:
        ocr_ok = (st_s == 422) and not require_ocr
    record(
        "4_pdf_scan_ocr_handling",
        ocr_ok,
        f"status={st_s}, ocr_applied={ocr_applied}, scan_job_ok={scan_job_ok}, job_status={scan_job_status}, payload={up_scan}",
    )

    # 5. Multi-book Batch (`K=3` books) + BookIndex SHA-256 cache reuse on repeat request
    batch_books = []
    for idx in range(3):
        txt_k = f"Chương 1: Sách {idx + 1}\nNội dung độc lập hoàn toàn cho cuốn sách số {idx + 1}."
        _, up_k = _http_json(
            "POST",
            f"{base}/api/v1/books/upload",
            {"filename": f"batch_{idx + 1}.txt", "content_b64": base64.b64encode(txt_k.encode("utf-8")).decode("ascii")},
        )
        batch_books.append(up_k.get("book_id"))
    _, batch_resp = _http_json("POST", f"{base}/api/v1/jobs", {"book_ids": batch_books, "mode": "intro"})
    batch_id = batch_resp.get("batch_id")
    _, b_status = _http_json("GET", f"{base}/api/v1/batches/{batch_id}")
    jobs_list = b_status.get("jobs") or []
    summaries_set = { _poll_job(base, j["job_id"]).get("summary", "") for j in jobs_list if j.get("job_id") }

    # Second query on book 0 must hit cached BookIndex
    _, repeat_job = _http_json("POST", f"{base}/api/v1/jobs", {"book_ids": [batch_books[0]], "mode": "aspect_auto"})
    rep_res = _poll_job(base, (repeat_job.get("jobs") or [{}])[0].get("job_id"))
    cache_ok = bool(rep_res.get("index_cache_hit"))
    record(
        "5_multibook_batch_and_cache",
        len(jobs_list) == 3 and len(summaries_set) == 3 and cache_ok,
        f"batch_id={batch_id}, independent_outputs={len(summaries_set)}/3, cache_hit={cache_ok}",
    )

    # 6. Mode 4 Unanswerable -> INSUFFICIENT_EVIDENCE contract
    _, q_unsup = _http_json(
        "POST",
        f"{base}/api/v1/jobs",
        {"book_ids": [txt_bid], "mode": "query", "query": "__UNANSWERABLE__ Kubernetes 2026 là gì?"},
    )
    unsup_res = _poll_job(base, (q_unsup.get("jobs") or [{}])[0].get("job_id"))
    insuff_ok = unsup_res.get("status_code") == "INSUFFICIENT_EVIDENCE" or "không đề cập" in (unsup_res.get("summary") or "").lower()
    record(
        "6_mode4_insufficient_evidence",
        insuff_ok,
        f"status_code={unsup_res.get('status_code')}",
    )

    # 7. Concurrent requests stability
    def _one_req(i: int) -> bool:
        _, jr = _http_json("POST", f"{base}/api/v1/jobs", {"book_ids": [txt_bid], "mode": "intro"})
        jid_i = (jr.get("jobs") or [{}])[0].get("job_id")
        res_i = _poll_job(base, jid_i) if jid_i else {}
        return bool(res_i.get("summary"))

    with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        conc_ok = list(pool.map(_one_req, range(concurrency)))
    record(
        "7_concurrent_requests",
        all(conc_ok) and len(conc_ok) == concurrency,
        f"{sum(1 for x in conc_ok if x)}/{concurrency} succeeded",
    )

    passed_all = all(c["passed"] for c in checks)
    return {"passed": passed_all, "checks": checks}


def _start_mock_api_server() -> tuple[ThreadingHTTPServer, str]:
    """In-memory mock REST server implementing the BookSum API contract for `--self-test`."""
    state: dict[str, Any] = {
        "books": {},
        "index_hashes": set(),
        "jobs": {},
        "batches": {},
        "lock": threading.Lock(),
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {"status": "ok", "service": "booksum-mock"})
                return
            if self.path.startswith("/api/v1/jobs/"):
                jid = self.path.split("/")[-1]
                job = state["jobs"].get(jid)
                if not job:
                    self._send(404, {"error": "job not found"})
                    return
                self._send(200, job)
                return
            if self.path.startswith("/api/v1/batches/"):
                bid = self.path.split("/")[-1]
                jids = state["batches"].get(bid)
                if jids is None:
                    self._send(404, {"error": "batch not found"})
                    return
                self._send(200, {"batch_id": bid, "jobs": [state["jobs"][j] for j in jids]})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}
            if self.path == "/api/v1/books/upload":
                raw = base64.b64decode(body.get("content_b64") or "")
                sha = hashlib.sha256(raw).hexdigest()
                fname = body.get("filename", "book.txt")
                is_pdf = fname.lower().endswith(".pdf")
                scan_sha = hashlib.sha256(DEFAULT_SCAN_PDF.read_bytes()).hexdigest() if DEFAULT_SCAN_PDF.exists() else None
                is_scan = (
                    ("scan" in fname.lower())
                    or (raw.startswith(b"%PDF") and len(raw) < 250)
                    or (scan_sha is not None and sha == scan_sha)
                )
                with state["lock"]:
                    bid = f"book_{len(state['books']) + 1}"
                    state["books"][bid] = {"book_id": bid, "filename": fname, "sha256": sha, "is_pdf": is_pdf, "is_scan": is_scan}
                self._send(201, {
                    "book_id": bid,
                    "sha256": sha,
                    "input_format": "pdf_scan" if is_scan else ("pdf_text" if is_pdf else "txt"),
                    "page_count": 4 if is_pdf else None,
                    "ocr_applied": is_scan,
                })
                return

            if self.path == "/api/v1/jobs":
                book_ids = body.get("book_ids") or []
                mode = body.get("mode", "sequential")
                query = body.get("query", "")
                created: list[dict[str, Any]] = []
                with state["lock"]:
                    batch_id = f"batch_{len(state['batches']) + 1}"
                    jids = []
                    for bid in book_ids:
                        bmeta = state["books"][bid]
                        sha = bmeta["sha256"]
                        cache_hit = sha in state["index_hashes"]
                        state["index_hashes"].add(sha)
                        jid = f"job_{len(state['jobs']) + 1}"
                        if mode == "query" and "__UNANSWERABLE__" in query:
                            summary = "Sách không đề cập đến thông tin bạn vừa hỏi."
                            status_code = "INSUFFICIENT_EVIDENCE"
                        elif mode == "query" and bmeta["is_pdf"]:
                            summary = f"Nội dung chính của {bmeta['filename']} được nêu ở [Chương 1, tr. 2]."
                            status_code = "OK"
                        else:
                            summary = f"Tóm tắt ({mode}) độc lập cho {bmeta['filename']} ({bid})."
                            status_code = "OK"
                        job_obj = {
                            "job_id": jid,
                            "book_id": bid,
                            "mode": mode,
                            "status": "completed",
                            "status_code": status_code,
                            "index_cache_hit": cache_hit,
                            "summary": summary,
                        }
                        state["jobs"][jid] = job_obj
                        jids.append(jid)
                        created.append({"job_id": jid, "book_id": bid})
                    state["batches"][batch_id] = jids
                self._send(202, {"batch_id": batch_id, "jobs": created})
                return
            self._send(404, {"error": "not found"})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000", help="BookSum REST API base URL")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--require-ocr", action="store_true", help="Fail check #4 unless ocr_applied=True and scan job succeeds")
    ap.add_argument("--text-pdf", type=Path, default=DEFAULT_TEXT_PDF)
    ap.add_argument("--scan-pdf", type=Path, default=DEFAULT_SCAN_PDF)
    ap.add_argument("--self-test", action="store_true", help="Run against embedded mock server offline")
    args = ap.parse_args()

    srv = None
    url = args.base_url
    if args.self_test:
        srv, url = _start_mock_api_server()
    try:
        if args.require_ocr and not args.scan_pdf.is_file():
            ap.error("--require-ocr requires an existing scanned PDF")
        res = run_api_acceptance(url, text_pdf_path=args.text_pdf, scan_pdf_path=args.scan_pdf,
                                 concurrency=args.concurrency, require_ocr=args.require_ocr)
        for c in res["checks"]:
            tag = "PASS" if c["passed"] else "FAIL"
            print(f"[{tag}] {c['check']}: {c['detail']}")
        if not res["passed"]:
            sys.exit(1)
    finally:
        if srv is not None:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    main()
