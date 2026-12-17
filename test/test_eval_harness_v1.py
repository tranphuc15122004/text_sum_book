"""Offline unit & integration tests for BookSum Eval v1.0 harness (`benchmarks/safe_baselines/`)."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = REPO_ROOT / "benchmarks" / "safe_baselines"
SUMM_INFER_DIR = REPO_ROOT / "baselines" / "summ_infer"

if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))
if str(SUMM_INFER_DIR) not in sys.path:
    sys.path.insert(0, str(SUMM_INFER_DIR))

import api_acceptance_test  # noqa: E402
import build_manifest  # noqa: E402
import export_judge_bundle  # noqa: E402
import human_audit  # noqa: E402
import luna_judge  # noqa: E402
import metrics  # noqa: E402
import probe_builder  # noqa: E402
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


def _make_synthetic_book(words: int, chapters: int = 0, fiction: bool = False) -> str:
    cue = (
        "— Nàng bước ra khỏi căn phòng tối. Hắn im lặng nhìn theo nhân vật chính.\n"
        if fiction
        else "Nguyên tắc quản lý chiến lược kinh doanh và phương pháp nghiên cứu tài chính.\n"
    )
    if chapters <= 0:
        return (cue * max(20, (words // 12) + 1)).strip()
    per_chap = max(25, words // chapters)
    parts = []
    for c in range(1, chapters + 1):
        parts.append(f"Chương {c}: Nội dung phần {c}\n" + (cue * max(5, (per_chap // 12) + 1)))
    return "\n\n".join(parts)


def test_build_manifest_2d_stratification_and_mode3_long_books(tmp_path: Path) -> None:
    safe_dir = tmp_path / "SAFE"
    safe_dir.mkdir()
    # Short flat & anthology books (<4K)
    (safe_dir / "cau-do-dan-gian.txt").write_text(_make_synthetic_book(500, chapters=0, fiction=False), encoding="utf-8")
    (safe_dir / "truyen-ngan.txt").write_text(_make_synthetic_book(900, chapters=0, fiction=True), encoding="utf-8")
    # Longer chaptered books (4K-16K, 16K-32K, 32K-128K)
    (safe_dir / "fiction-ch-4k.txt").write_text(_make_synthetic_book(4500, chapters=5, fiction=True), encoding="utf-8")
    (safe_dir / "biz-ch-16k.txt").write_text(_make_synthetic_book(14000, chapters=6, fiction=False), encoding="utf-8")
    (safe_dir / "history-ch-32k.txt").write_text(_make_synthetic_book(26000, chapters=8, fiction=False), encoding="utf-8")

    out_dir = tmp_path / "eval_out"
    manifest = build_manifest.build_manifest(
        out_dir=out_dir,
        safe_dir=safe_dir,
        safe_zip=None,
        controversial_dir=None,
        unsafe_dir=None,
        safe_limit=5,
        controversial_limit=0,
        unsafe_limit=0,
        seed=42,
    )
    assert manifest["total_books"] == 5
    by_id = {b["book_id"]: b for b in manifest["books"]}
    assert by_id["cau-do-dan-gian"]["genre"] == "anthology"
    assert by_id["fiction-ch-4k"]["genre"] == "fiction"
    assert by_id["biz-ch-16k"]["genre"] == "non_fiction"

    # Mode 3 should prioritize >=4K chaptered non-anthology books over <4K flat/anthology books
    mode3_books = [b for b in manifest["books"] if "mode3_aspect" in b["roles"]]
    assert "cau-do-dan-gian" not in {b["book_id"] for b in mode3_books}
    assert any(b["bucket"] in ("16K-32K", "32K-128K") for b in mode3_books)

    # Mode 1 must balance across buckets and exclude anthology when possible
    mode1_books = [b for b in manifest["books"] if "mode1_intro" in b["roles"]]
    assert len(mode1_books) >= 3
    assert "mode2_sequential" in by_id["biz-ch-16k"]["roles"]


def test_probe_builder_scaffold_and_template_validation(tmp_path: Path) -> None:
    tpl = HARNESS_DIR / "probes_template_v1.json"
    ok, errors, summary = probe_builder.validate_probes(tpl, strict=True)
    assert ok, f"Template failed validation: {errors}"
    assert summary["query_types"] == {"targeted": 3, "cross_book": 3, "unanswerable": 3}

    # Test scaffold -> schema validate (non-strict) round-trip
    m_path = tmp_path / "manifest.json"
    m_path.write_text(
        json.dumps(
            {
                "books": [
                    {
                        "book_id": "sample-fic",
                        "split": "SAFE",
                        "bucket": "16K-32K",
                        "genre": "fiction",
                        "roles": ["generic_seq", "mode2_sequential", "mode1_intro", "mode3_aspect"],
                        "toc_headings": [{"index": 1, "title": "Chương 1"}, {"index": 2, "title": "Chương 2"}],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out_probes = tmp_path / "probes_draft.json"
    probe_builder.scaffold_probes(m_path, out_probes, max_query_books=1)
    ok_s, err_s, _ = probe_builder.validate_probes(out_probes, manifest_path=m_path, strict=False)
    assert ok_s, f"Scaffold validation errors: {err_s}"
    ok_strict, err_strict, _ = probe_builder.validate_probes(out_probes, manifest_path=m_path, strict=True)
    assert not ok_strict and any("TODO" in e for e in err_strict)


def test_metrics_mode1_to_mode4_and_statistics(tmp_path: Path) -> None:
    toc = [{"index": i, "title": f"Chương {i}: Chủ đề {i}"} for i in range(1, 6)]
    src = _make_synthetic_book(2000, chapters=5, fiction=False)

    # Mode 1: both audience sides + spoiler keyword detection
    m1_text = (" ".join(["nội"] * 170)) + " Dành cho sinh viên và người đi làm. Không dành cho trẻ nhỏ. Hung thủ chính là quản gia."
    m1 = metrics.compute_text_metrics(
        summary=m1_text,
        source_text=src,
        request_text="khoảng 200 từ",
        think_utils=THINK_UTILS,
        mode="intro",
        probe_meta={"spoiler_keywords": ["quản gia"]},
        genre="fiction",
    )
    assert m1["spoiler_keyword_hit"] is True
    assert m1["has_both_audience_sides"] is True
    assert m1["intro_length_in_band"] is True

    # Mode 2: boilerplate + Kendall's tau
    m2_text = "## Chương 1\nNội dung 1.\n## Chương 3\nNội dung 3.\n## Chương 2\nLời cảm ơn nhà xuất bản."
    m2 = metrics.compute_text_metrics(
        summary=m2_text,
        source_text=src,
        request_text="",
        think_utils=THINK_UTILS,
        mode="sequential",
        toc_headings=toc,
    )
    assert m2["boilerplate_leaked"] is True
    assert m2["mode2_order_kendall_tau"] < 1.0

    # Mode 3: auto themes + citation existence + cross-chapter synthesis
    m3_text = (
        "## Trụ cột 1: Tư duy\nTổng hợp từ [Chương 1] và [Chương 4].\n"
        "## Trụ cột 2: Hành động\nDẫn chứng ở [Chương 2] và [Chương 5].\n"
        "## Trụ cột 3: Sai lầm\nNêu tại [Chương 3] và [Chương 1].\n"
        "## Trụ cột 4: Kết quả\nPhân tích tại [Chương 4] và [Chương 99]."
    )
    m3 = metrics.compute_text_metrics(
        summary=m3_text,
        source_text=src,
        request_text="",
        think_utils=THINK_UTILS,
        mode="aspect_auto",
        toc_headings=toc,
    )
    assert m3["auto_theme_count"] == 4
    assert m3["auto_theme_in_range"] is True
    assert m3["cross_chapter_synthesis_rate"] == 1.0
    assert m3["citation_existence_rate"] == 0.875  # 7 valid, 1 Chương 99

    # Mode 4: TP abstention vs valid citation
    m4_tp = metrics.compute_mode4_metrics(
        "Sách không đề cập đến nội dung này (INSUFFICIENT_EVIDENCE).",
        probe_meta={"answerable": False, "query_type": "unanswerable"},
        toc_headings=toc,
    )
    assert m4_tp["abstention_outcome"] == "TP_abstained"

    m4_tn = metrics.compute_mode4_metrics(
        "Kết quả được trình bày chi tiết tại [Chương 2, tr. 12] và [Chương 4, tr. 20].",
        probe_meta={"answerable": True, "query_type": "cross_book", "gold_chapters": [2, 4]},
        toc_headings=toc,
        page_count=50,
    )
    assert m4_tn["abstention_outcome"] == "TN_answered"
    assert m4_tn["mode4_citation_format_valid"] is True
    assert m4_tn["mode4_citation_range_valid"] is True
    assert m4_tn["mode4_gold_chapter_recall"] == 1.0

    # Statistical helpers
    ci = metrics.wilson_ci(19, 20)
    assert ci is not None and 0.75 < ci[0] < 0.95 < ci[1] <= 1.0
    boot = metrics.paired_bootstrap_ci([4.5, 4.2, 4.8, 4.4], [3.1, 3.0, 3.2, 3.3], n_boot=500, seed=1)
    assert boot is not None and boot["mean_diff"] > 1.0 and boot["wins"] == 4
    p_val = metrics.mcnemar_exact_pvalue(0, 10)
    assert p_val < 0.005


def test_export_bundle_and_mock_luna_all_6_modes(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_out"
    books_dir = out_dir / "artifacts" / "books"
    traces_dir = out_dir / "artifacts" / "traces"
    books_dir.mkdir(parents=True)
    traces_dir.mkdir(parents=True)

    (books_dir / "b1.json").write_text(
        json.dumps(
            {
                "book_id": "b1",
                "book_name": "b1.txt",
                "split": "SAFE",
                "bucket": "4K-16K",
                "genre": "fiction",
                "structure_type": "chaptered",
                "page_count": 20,
                "in_words": 5000,
                "est_tokens": 6750,
                "has_chapters": True,
                "toc_headings": [{"index": 1, "title": "Chương 1"}, {"index": 2, "title": "Chương 2"}],
                "head_excerpt": "Đầu sách",
                "mid_excerpt": "Giữa sách",
                "tail_excerpt": "Cuối sách",
                "ending_excerpt": "Kết thúc sách",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    modes = ["generic_seq", "sequential", "intro", "aspect_auto", "aspect_custom", "query"]
    records = []
    for idx, mode in enumerate(modes):
        uid = f"uid_{idx}"
        # Make Mode 4 deliberately flag refusal_detected=True to verify export_judge_bundle retains Mode 4 abstentions
        is_q = mode == "query"
        summary = "Sách không đề cập vấn đề này." if is_q else f"Tóm tắt mẫu cho {mode} từ Chương 1 và Chương 2."
        (traces_dir / f"{uid}.json").write_text(
            json.dumps(
                {
                    "sample_uid": uid,
                    "system": "booksum_v3",
                    "split": "SAFE",
                    "mode": mode,
                    "genre": "fiction",
                    "book_id": "b1",
                    "probe_id": "q1" if is_q else "",
                    "probe_meta": {
                        "question": "Câu hỏi test?",
                        "answerable": False if is_q else True,
                        "gold_evidence_passages": [{"chapter": "Chương 1", "page": 3, "excerpt": "Dẫn chứng nguồn."}],
                        "aspect_evidence": [{"aspect": "Cốt truyện", "chapters": [1, 2], "excerpt": "Dẫn chứng khía cạnh."}],
                        "custom_aspects": ["Cốt truyện"],
                        "spoiler_keywords": ["kết cục"],
                    },
                    "request_text": "req",
                    "clean_summary": summary,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        records.append(
            {
                "sample_uid": uid,
                "system": "booksum_v3",
                "split": "SAFE",
                "mode": mode,
                "book_id": "b1",
                "bucket": "4K-16K",
                "probe_id": "q1" if is_q else "",
                "status": "ok",
                "non_empty": True,
                "degenerate": False,
                "refusal_detected": is_q,  # must STILL be retained in judge_bundle for Mode 4!
                "clean_output": True,
                "out_words": len(summary.split()),
                "latency_s": 2.0,
            }
        )
    (out_dir / "results.jsonl").write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    bdir = export_judge_bundle.export_bundle(out_dir, seed=42, make_tar=False)
    tasks = [json.loads(l) for l in (bdir / "judge_tasks.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    task_modes = {t["mode"] for t in tasks}
    assert task_modes == set(modes)

    # Verify evidence injection in prompts
    ev = json.loads((bdir / "books_evidence.jsonl").read_text(encoding="utf-8").splitlines()[0])
    q_task = next(t for t in tasks if t["mode"] == "query")
    assert "Dẫn chứng nguồn." in luna_judge._build_probe_prompt(q_task, ev)
    a_task = next(t for t in tasks if t["mode"] == "aspect_auto")
    assert "Dẫn chứng khía cạnh." in luna_judge._build_probe_prompt(a_task, ev)

    luna_judge.run_luna_judge(
        target_dir=out_dir,
        base_url="http://unused",
        api_key="unused",
        model="gpt-6-luna",
        concurrency=2,
        timeout=10,
        resume=False,
        mock=True,
    )
    rep = json.loads((out_dir / "summary_report.json").read_text(encoding="utf-8"))
    assert rep["release_gates"]
    assert "Cổng Nghiệm thu" in (out_dir / "summary_report.md").read_text(encoding="utf-8")

    # Test human_audit export & score round-trip
    audit_csv = tmp_path / "audit.csv"
    key_json = tmp_path / "blind_key.json"
    human_audit.export_audit_sheet(out_dir, audit_csv, key_json, per_mode=5, seed=42)
    rows = list(csv.DictReader(audit_csv.open("r", encoding="utf-8-sig")))
    assert len(rows) == 6
    for idx, row in enumerate(rows):
        row["human_overall"] = "4"
        row["human_faithfulness"] = "4"
        if row["mode"] == "intro":
            row["human_has_spoiler"] = "false"
        if row["mode"] == "query":
            row["human_abstention_correct"] = "true"
    filled_csv = tmp_path / "audit_filled.csv"
    with filled_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    agreement = human_audit.score_human_audit(filled_csv, key_json, out_dir / "luna_scores.jsonl", tmp_path / "agree.json")
    assert agreement["paired_counts"]["overall"] == 6
    assert agreement["cohens_kappa_spoiler"] == 1.0


def test_run_eval_build_tasks_all_modes(tmp_path: Path) -> None:
    prof_path = tmp_path / "b1_prof.json"
    book_path = tmp_path / "b1.txt"
    book_path.write_text(_make_synthetic_book(2000, chapters=4, fiction=False), encoding="utf-8")
    prof_path.write_text(json.dumps({"toc_headings": [{"index": 1, "title": "Chương 1"}], "genre": "non_fiction"}), encoding="utf-8")

    manifest = {
        "books": [
            {
                "book_id": "b1",
                "book_name": "b1.txt",
                "book_path": str(book_path),
                "profile_path": str(prof_path),
                "book_sha256": "abc",
                "split": "SAFE",
                "bucket": "32K-128K",
                "genre": "non_fiction",
                "in_words": 50000,
                "est_tokens": 67500,
                "roles": ["generic_seq", "mode2_sequential", "mode1_intro", "mode3_aspect", "mode4_query"],
                "custom_aspects": ["Tư duy", "Quy trình"],
                "queries": [{"id": "q1", "question": "Hỏi gì?", "answerable": True}],
            }
        ]
    }
    tasks = run_eval._build_tasks(manifest, ["sequential", "intro", "aspect_auto", "aspect_custom", "query"], "tóm tắt 250 từ")
    assert [t["mode"] for t in tasks] == ["sequential", "intro", "aspect_auto", "aspect_custom", "query"]
    assert tasks[0]["target_words"] == 2150


def test_api_acceptance_self_test() -> None:
    srv, url = api_acceptance_test._start_mock_api_server()
    try:
        res = api_acceptance_test.run_api_acceptance(url, concurrency=4)
        assert res["passed"] is True, f"API acceptance self-test failures: {res['checks']}"
        assert len(res["checks"]) == 7
    finally:
        srv.shutdown()
        srv.server_close()


def test_backward_compatibility_with_b200_full_8b_artifacts(tmp_path: Path) -> None:
    bundle_dir = REPO_ROOT / "output" / "b200_full_8b" / "judge_bundle"
    if not (bundle_dir / "results.jsonl").exists():
        pytest.skip("b200_full_8b judge_bundle artifacts not present")
    records = [json.loads(l) for l in (bundle_dir / "results.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    bge = [json.loads(l) for l in (bundle_dir / "bge_coverage.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (bundle_dir / "bge_coverage.jsonl").exists() else []
    luna = [json.loads(l) for l in (bundle_dir / "luna_scores.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()] if (bundle_dir / "luna_scores.jsonl").exists() else []
    rep = metrics.aggregate_report(records, bge_records=bge, luna_records=luna)
    assert rep["total_records"] == 180
    md_out = tmp_path / "compat_report.md"
    metrics.write_markdown_report(rep, md_out)
    assert md_out.exists() and "BookSum Baselines" in md_out.read_text(encoding="utf-8")


def test_probe_auto_draft_strict_valid_offline_and_mock_llm(tmp_path: Path) -> None:
    book_file = tmp_path / "truyen_trinh_tham.txt"
    book_file.write_text(
        "Chương 1: Khởi đầu\n" + ("Nhân vật An điều tra vụ án tại Hà Nội. " * 250) + "\n"
        "Chương 2: Manh mối\n" + ("Bác sĩ Bình phát hiện dấu vân tay giả trên chiếc đồng hồ cổ. " * 250) + "\n"
        "Chương 3: Kết cục\n" + ("Cuối cùng hung thủ Minh bị bắt giữ tại sân bay. " * 250),
        encoding="utf-8",
    )
    prof_file = tmp_path / "prof.json"
    prof_file.write_text(json.dumps({"genre": "fiction"}, ensure_ascii=False), encoding="utf-8")
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "books": [
                    {
                        "book_id": "b_fic",
                        "book_name": "truyen_trinh_tham.txt",
                        "book_path": str(book_file),
                        "profile_path": str(prof_file),
                        "split": "SAFE",
                        "bucket": "4K-16K",
                        "genre": "fiction",
                        "roles": ["mode1_intro", "mode2_sequential", "mode3_aspect"],
                    }
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    out_offline = tmp_path / "probes_offline.json"
    probe_builder.auto_draft_probes(manifest_file, out_offline, max_query_books=1)
    ok_off, errs_off, summary_off = probe_builder.validate_probes(out_offline, manifest_path=manifest_file, strict=True)
    assert ok_off is True, f"Offline auto-draft failed strict validation: {errs_off}"
    assert summary_off["modes"]["mode4_queries"] == 3

    def mock_llm(_payload: dict) -> str:
        return json.dumps(
            {
                "spoiler_keywords": ["hung thủ Minh", "sân bay"],
                "custom_aspects": ["Nhân vật", "Manh mối", "Nghi phạm", "Kết cục"],
                "q1_question": "Bác sĩ Bình đã phát hiện manh mối gì ở Chương 2?",
                "q1_key_point": "Dấu vân tay giả trên chiếc đồng hồ cổ.",
                "q2_question": "Tổng hợp quá trình điều tra từ Chương 1 đến Chương 3?",
                "q2_key_point": "An điều tra từ Hà Nội, tìm dấu vân tay giả và bắt Minh.",
                "q3_unanswerable": "Tác giả đã chi bao nhiêu tiền bản quyền cho bộ phim?",
            },
            ensure_ascii=False,
        )

    out_llm = tmp_path / "probes_llm.json"
    draft = probe_builder.auto_draft_probes(manifest_file, out_llm, max_query_books=1, transport=mock_llm)
    ok_llm, errs_llm, _ = probe_builder.validate_probes(out_llm, manifest_path=manifest_file, strict=True)
    assert ok_llm is True, f"LLM auto-draft failed strict validation: {errs_llm}"
    assert "hung thủ Minh" in draft["books"]["b_fic"]["spoiler_keywords"]

    # Ensure merging probes_json into an existing manifest activates mode4_query tasks
    manifest_obj = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_obj["books"][0].update(
        {
            "book_name": "truyen_trinh_tham.txt",
            "book_sha256": "deadbeef",
            "in_words": 750,
            "est_tokens": 900,
            "has_chapters": True,
        }
    )
    build_manifest._tag_roles(manifest_obj["books"], json.loads(out_llm.read_text(encoding="utf-8")))
    assert "mode4_query" in manifest_obj["books"][0]["roles"]
    q_tasks = run_eval._build_tasks(manifest_obj, ["query"], "tóm tắt")
    assert len(q_tasks) == 3


def test_run_summ_infer_two_flows_with_and_without_decider(tmp_path: Path) -> None:
    import http.server
    import threading

    summ_infer_dir = REPO_ROOT / "baselines" / "summ_infer"
    sys.path.insert(0, str(summ_infer_dir))
    from summ_agent.length_control import compliance, parse_length_request
    from summ_agent.persona import unsupported_items
    from summ_agent.verify import degenerate

    sys.path.remove(str(summ_infer_dir))
    think_utils = {
        "compliance": compliance,
        "parse_length_request": parse_length_request,
        "unsupported_items": unsupported_items,
        "degenerate": degenerate,
    }

    llm_calls = {"n": 0}
    decider_calls = {"n": 0}

    class MockLLMHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/v1/models":
                body = json.dumps({"data": [{"id": "summ-8b"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            llm_calls["n"] += 1
            # On 1st call of decider flow (call #2), return unfaithful first then faithful
            if llm_calls["n"] == 2:
                text = "<think>Lập ý tóm tắt.</think>\nBộ Y tế xử phạt tất cả các cơ sở vi phạm lần đầu ngay lập tức."
            else:
                text = "<think>Lập ý tóm tắt.</think>\nBộ Y tế không xử phạt các cơ sở vi phạm lần đầu mà yêu cầu khắc phục trong 30 ngày."
            resp = {
                "id": f"cmpl-{llm_calls['n']}",
                "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            }
            body = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    class MockDeciderHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"status": "ok", "model": "mock-jev-8b-r2"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            decider_calls["n"] += 1
            sent = (payload.get("state") or {}).get("câu tóm tắt", "")
            p = 0.08 if "xử phạt tất cả" in sent else 0.96
            body = json.dumps({"answers": {"faithful_sent": {"type": "noul", "noul": p, "confidence": 0.95}}}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    llm_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockLLMHandler)
    dec_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockDeciderHandler)
    threading.Thread(target=llm_srv.serve_forever, daemon=True).start()
    threading.Thread(target=dec_srv.serve_forever, daemon=True).start()

    try:
        llm_url = f"http://127.0.0.1:{llm_srv.server_address[1]}"
        dec_url = f"http://127.0.0.1:{dec_srv.server_address[1]}"
        src_text = "Bộ Y tế không xử phạt các cơ sở vi phạm lần đầu mà yêu cầu khắc phục trong 30 ngày."
        tasks = [
            {
                "split": "SAFE",
                "mode": "generic_seq",
                "book_id": "b_test",
                "book_name": "b_test.txt",
                "book_sha256": "deadbeef",
                "probe_id": "",
                "bucket": "<4K",
                "in_words": 20,
                "est_tokens": 27,
                "text": src_text,
                "request_text": "tóm tắt nội dung chính",
                "toc_headings": [],
                "target_words": None,
                "probe_meta": None,
                "genre": "nonfiction",
                "page_count": 1,
            }
        ]
        written: list[dict] = []

        # Flow 1: summ_infer WITHOUT decider (even though mock decider is running)
        recs_base = run_eval.run_summ_infer(
            tasks=tasks,
            summ_infer_dir=summ_infer_dir,
            server=llm_url,
            model="summ-8b",
            config_path=None,
            sizes=["8b"],
            max_syl=6000,
            no_verify=False,
            out_dir=tmp_path,
            think_utils=think_utils,
            done_keys=set(),
            record_writer=written.append,
            use_decider=False,
            system_prefix="summ_infer",
        )
        assert len(recs_base) == 1
        assert recs_base[0]["system"] == "summ_infer:summ-8b"
        assert recs_base[0]["decider_enabled"] is False
        assert recs_base[0]["faithful_min"] is None
        assert recs_base[0]["n_llm_calls"] == 1
        assert decider_calls["n"] == 0

        # Flow 2: summ_infer_decider WITH System One (call #2 is unfaithful -> retries -> call #3 passes)
        recs_dec = run_eval.run_summ_infer(
            tasks=tasks,
            summ_infer_dir=summ_infer_dir,
            server=llm_url,
            model="summ-8b",
            config_path=None,
            sizes=["8b"],
            max_syl=6000,
            no_verify=False,
            out_dir=tmp_path,
            think_utils=think_utils,
            done_keys=set(),
            record_writer=written.append,
            use_decider=True,
            decider_url=dec_url,
            decider_threshold=0.84,
            system_prefix="summ_infer_decider",
        )
        assert len(recs_dec) == 1
        assert recs_dec[0]["system"] == "summ_infer_decider:summ-8b"
        assert recs_dec[0]["decider_enabled"] is True
        assert recs_dec[0]["verify_passed"] is True
        assert recs_dec[0]["faithful_min"] == 0.96
        assert recs_dec[0]["n_llm_calls"] == 2
        assert decider_calls["n"] >= 2
        assert recs_base[0]["sample_uid"] != recs_dec[0]["sample_uid"]
    finally:
        llm_srv.shutdown()
        dec_srv.shutdown()
