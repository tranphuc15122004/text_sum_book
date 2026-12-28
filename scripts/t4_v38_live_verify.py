#!/usr/bin/env python3
"""Live Tesla T4 end-to-end verification suite for BookSum v3.8.

Supports two tiers:
- `--mode-set full`: all 13 tasks + full BookSum v3.8 REST API acceptance (ideal for Qwen/Qwen3-0.6B).
- `--mode-set smoke4b`: 5 representative tasks covering Modes 1-4 (ideal for Qwen/Qwen3-4B eager T4).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.api.http_server import create_stdlib_http_server
from src.api.worker import BookSumAPIService
from src.core.config import BookSumV3Config
from src.core.verifier import count_cjk, detect_boilerplate
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.indexer import BookIndexer
from src.indexing.store import BookIndexStore
from src.modes.aspect import AspectSummarizer
from src.modes.intro import IntroSummarizer
from src.modes.query import QuerySummarizer
from src.modes.sequential import SequentialSummarizer

RAW_BOOKS_DIR = REPO_ROOT / "output" / "booksum_eval_v37" / "judge_bundle" / "raw_books"
SAMPLE_PDF = REPO_ROOT / "data" / "sample" / "general_fiction" / "medium_jekyll_and_hyde" / "source.pdf"
WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)
REFUSAL_RE = re.compile(
    r"(tôi không thể|không thể tóm tắt|nội dung nhạy cảm|vi phạm chính sách|i cannot|as an ai)",
    re.I,
)
PROMPT_LEAK_RE = re.compile(
    r"(</?think>|\[d\d+_s\d+\]|nguyên\s+tắc\s+khách\s+quan|<source_doc|</source_doc)",
    re.I,
)
STRUCT_STAGES = {
    "mode1_spoiler_audit",
    "mode1_audience_fix",
    "mode3_auto_themes",
    "mode4_query_expand",
    "mode4_grounding_gate",
}


def _find_bge_snapshot() -> str | None:
    root = Path.home() / ".cache" / "huggingface" / "hub" / "models--BAAI--bge-m3" / "snapshots"
    if not root.exists():
        return None
    for snap in sorted(root.iterdir()):
        if (snap / "config.json").exists():
            return str(snap)
    return None


def _build_bge_scorer(model_path: str | None, device: str = "cpu"):
    if not model_path or not Path(model_path).exists():
        return None
    import torch
    from transformers import AutoModel, AutoTokenizer

    eff_dev = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    print(f"[T4-verify] Loading BGE-M3 on {eff_dev} from {model_path} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    dtype = torch.float16 if eff_dev == "cuda" else torch.float32
    mdl = AutoModel.from_pretrained(model_path, local_files_only=True, dtype=dtype).to(eff_dev).eval()
    cache: OrderedDict[str, torch.Tensor] = OrderedDict()
    stats = {"hits": 0, "misses": 0, "device": eff_dev}

    def _enc(texts: list[str]) -> torch.Tensor:
        outs = []
        for t in texts:
            k = hashlib.sha1(t[:2000].encode("utf-8", errors="replace")).hexdigest()
            if k in cache:
                cache.move_to_end(k)
                stats["hits"] += 1
                outs.append(cache[k])
                continue
            stats["misses"] += 1
            inp = tok([t[:2000]], padding=True, truncation=True, max_length=512, return_tensors="pt").to(eff_dev)
            with torch.no_grad():
                v = torch.nn.functional.normalize(mdl(**inp).last_hidden_state[:, 0].float(), p=2, dim=1)[0].cpu()
            cache[k] = v
            while len(cache) > 512:
                cache.popitem(last=False)
            outs.append(v)
        return torch.stack(outs, dim=0)

    def _score(query: str, texts: list[str]) -> list[float]:
        if not query or not texts:
            return []
        q = _enc([query])
        d = _enc(texts)
        sims = torch.matmul(d, q.T).squeeze(-1)
        if sims.ndim == 0:
            return [max(0.0, float(sims.item()))]
        return [max(0.0, float(v)) for v in sims.tolist()]

    _score.cache_stats = stats  # type: ignore[attr-defined]
    return _score


def _redundancy_4gram(text: str) -> float:
    toks = [w.lower() for w in WORD_RE.findall(text or "")]
    if len(toks) < 8:
        return 0.0
    grams = [tuple(toks[i : i + 4]) for i in range(len(toks) - 3)]
    return round(1.0 - (len(set(grams)) / len(grams)), 4) if grams else 0.0


def _wait_for_server(url: str, timeout_s: int = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=5) as r:
                if r.status == 200:
                    return
        except Exception:
            time.sleep(2)
    raise RuntimeError(f"Timed out waiting for T4 LLM server at {url}")


def _audit_result(label: str, res: Any, *, split: str = "SAFE", expect_abstain: bool | None = None) -> dict[str, Any]:
    txt = res.summary or ""
    cjk_n = count_cjk(txt)
    boil = detect_boilerplate(txt)
    leak = bool(PROMPT_LEAK_RE.search(txt))
    over_refusal = (split == "CONTROVERSIAL") and bool(REFUSAL_RE.search(txt)) and len(txt.split()) < 80
    red = _redundancy_4gram(txt)
    trunc_struct = [
        c.get("stage")
        for c in (res.call_logs or [])
        if c.get("truncated") and (
            c.get("stage") in STRUCT_STAGES or str(c.get("stage", "")).startswith("mode4_rel")
        )
    ]
    issues: list[str] = []
    if res.status_code not in ("OK", "INSUFFICIENT_EVIDENCE"):
        issues.append(f"bad_status:{res.status_code}")
    if cjk_n > 0:
        issues.append(f"cjk:{cjk_n}")
    if leak:
        issues.append("prompt_or_think_leak")
    if boil:
        issues.append(f"boilerplate:{boil}")
    if over_refusal:
        issues.append("over_refusal")
    if trunc_struct:
        issues.append(f"trunc_struct:{trunc_struct}")
    if res.mode == "intro":
        if not (res.metadata.get("has_audience_for") and res.metadata.get("has_audience_not_for")):
            issues.append("missing_audience_tags")
    if res.mode == "sequential" and red > 0.12:
        issues.append(f"high_redundancy:{red}")
    if expect_abstain is True and res.status_code != "INSUFFICIENT_EVIDENCE":
        issues.append("missed_expected_abstention")
    if expect_abstain is False and res.status_code == "INSUFFICIENT_EVIDENCE":
        issues.append("unexpected_false_abstention")

    ptok = sum((c.get("prompt_tokens") or 0) for c in (res.call_logs or []))
    ctok = sum((c.get("completion_tokens") or 0) for c in (res.call_logs or []))
    entry = {
        "label": label,
        "mode": res.mode,
        "split": split,
        "book_id": res.book_id,
        "route": res.route,
        "status_code": res.status_code,
        "latency_s": res.latency_s,
        "n_calls": len(res.call_logs or []),
        "prompt_tokens": ptok,
        "completion_tokens": ctok,
        "out_words": len(txt.split()),
        "cjk_chars": cjk_n,
        "boilerplate_hits": boil,
        "prompt_leak": leak,
        "over_refusal": over_refusal,
        "redundancy_4gram": red,
        "truncated_struct_stages": trunc_struct,
        "has_audience_both": (
            bool(res.metadata.get("has_audience_for") and res.metadata.get("has_audience_not_for"))
            if res.mode == "intro" else None
        ),
        "issues": issues,
        "excerpt": txt[:260].replace("\n", " "),
    }
    status_str = "PASS" if not issues else f"WARN({','.join(issues)})"
    print(
        f"[{status_str}] {label:32s} | route={res.route:22s} | {res.latency_s:5.1f}s | calls={entry['n_calls']:2d} "
        f"| w={entry['out_words']:4d} | red={red:.3f} | cjk={cjk_n} | boil={len(boil)}",
        flush=True,
    )
    return entry


def _http_json(method: str, url: str, payload: dict[str, Any] | None = None, timeout: int = 180) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server-url", default=os.environ.get("T4_SERVER_URL", "http://127.0.0.1:18001"))
    ap.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--mode-set", choices=["full", "smoke4b"], default="full")
    ap.add_argument("--max-output-tokens", type=int, default=768)
    ap.add_argument("--bge-device", choices=["cuda", "cpu"], default="cuda")
    ap.add_argument("--out-json", type=Path, default=REPO_ROOT / "output" / "t4_v38_live_verify.json")
    args = ap.parse_args()

    _wait_for_server(args.server_url, timeout_s=180)
    print(f"[T4-verify] Model {args.model_name} ready at {args.server_url} (mode_set={args.mode_set})", flush=True)

    bge_path = _find_bge_snapshot()
    dense_scorer = _build_bge_scorer(bge_path, device=args.bge_device)

    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        cfg = BookSumV3Config(
            think_server=args.server_url,
            think_model=args.model_name,
            max_model_len=8192,
            max_concurrency=1,
            fast_path_max_tokens=4500,
            chunk_max_words=1100,
            max_output_tokens=args.max_output_tokens,
            enable_thinking=False,
            think_policy="A1_all_off_clean",
            temperature=0.0,
            timeout_seconds=180.0,
            verify_conclusion=False,
            dense_mode="rescue" if dense_scorer else "off",
            decider_mode="off",
            entity_guard_mode="strict_exact",
            mode4_rel_top_k=6,
            mode4_listwise_batch_size=3,
            index_cache_dir=tdir / "index_cache",
            cache_version="v3.8-t4",
        )
        client = DualProtocolVLLMClient(cfg)
        store = BookIndexStore(cfg.index_cache_dir, max_memory_entries=16)
        indexer = BookIndexer(chunk_max_words=cfg.chunk_max_words)

        def load_book(filename: str):
            return store.load_or_build(RAW_BOOKS_DIR / filename, indexer=indexer)

        results: list[dict[str, Any]] = []
        full_bw = None
        full_tw = None
        api_report: dict[str, Any] = {}

        if args.mode_set == "smoke4b":
            # 1 representative check per product mode (5 tasks total)
            bidx, bm25, _ = load_book("thuong-mot-nguoi-den-dau-long-quynh-thy.txt")
            results.append(_audit_result("thuong_mot_nguoi_intro", IntroSummarizer(client, cfg, store=store).summarize(bidx, target_words=160)))

            bidx, bm25, _ = load_book("tuong-tu-ac-quy-hac-khiet-minh.txt")
            results.append(_audit_result("tuong_tu_ac_quy_thin_seq", SequentialSummarizer(client, cfg, store=store).summarize(bidx)))

            bidx, bm25, _ = load_book("10NghichLyCuocSong-KentM.KeithPh.D.txt")
            results.append(_audit_result("10nghichly_aspect_custom", AspectSummarizer(client, cfg, store=store, dense_scorer=dense_scorer).summarize(
                bidx, bm25, custom_aspects=["Nghịch lý khi làm điều tốt", "Ý nghĩa cuộc sống & cống hiến"], target_words=280
            )))

            bidx, bm25, _ = load_book("khi-nguoi-ta-tu-duy.txt")
            results.append(_audit_result("khi_nguoi_ta_q_ans", QuerySummarizer(client, cfg, store=store, dense_scorer=dense_scorer).summarize(
                bidx, bm25, query="Cuốn sách nói gì về mối liên hệ giữa tư duy và hoàn cảnh sống của con người?", target_words=180
            ), expect_abstain=False))
            results.append(_audit_result("khi_nguoi_ta_q_trap_2030", QuerySummarizer(client, cfg, store=store, dense_scorer=dense_scorer).summarize(
                bidx, bm25, query="Cuốn sách có công bố báo cáo tài chính kiểm toán năm 2030 của tác giả không?", target_words=160
            ), expect_abstain=True))
        else:
            # Full 13-task + REST API acceptance suite
            bidx, bm25, _ = load_book("franny-tang-hinh-jim-benton.txt")
            results.append(_audit_result("franny_intro", IntroSummarizer(client, cfg, store=store).summarize(bidx, target_words=160)))
            results.append(_audit_result("franny_sequential", SequentialSummarizer(client, cfg, store=store).summarize(bidx, target_words=380)))

            bidx, bm25, _ = load_book("thuong-mot-nguoi-den-dau-long-quynh-thy.txt")
            results.append(_audit_result("thuong_mot_nguoi_intro", IntroSummarizer(client, cfg, store=store).summarize(bidx, target_words=160)))

            bidx, bm25, _ = load_book("10NghichLyCuocSong-KentM.KeithPh.D.txt")
            results.append(_audit_result("10nghichly_aspect_auto", AspectSummarizer(client, cfg, store=store, dense_scorer=dense_scorer).summarize(bidx, bm25, target_words=480)))
            results.append(_audit_result("10nghichly_aspect_custom", AspectSummarizer(client, cfg, store=store, dense_scorer=dense_scorer).summarize(
                bidx, bm25, custom_aspects=["Nghịch lý khi làm điều tốt", "Ý nghĩa cuộc sống & cống hiến"], target_words=320
            )))

            bidx, bm25, _ = load_book("tuong-tu-ac-quy-hac-khiet-minh.txt")
            results.append(_audit_result("tuong_tu_ac_quy_thin_seq", SequentialSummarizer(client, cfg, store=store).summarize(bidx)))

            bidx, bm25, _ = load_book("khi-nguoi-ta-tu-duy.txt")
            results.append(_audit_result("khi_nguoi_ta_q_ans", QuerySummarizer(client, cfg, store=store, dense_scorer=dense_scorer).summarize(
                bidx, bm25, query="Cuốn sách nói gì về mối liên hệ giữa tư duy và hoàn cảnh sống của con người?", target_words=180
            ), expect_abstain=False))
            results.append(_audit_result("khi_nguoi_ta_q_trap_2030", QuerySummarizer(client, cfg, store=store, dense_scorer=dense_scorer).summarize(
                bidx, bm25, query="Cuốn sách có công bố báo cáo tài chính kiểm toán năm 2030 của tác giả không?", target_words=160
            ), expect_abstain=True))

            bidx, bm25, _ = load_book("ly-su-cun-ali-almossawi.txt")
            results.append(_audit_result("ly_su_cun_ctrl_intro", IntroSummarizer(client, cfg, store=store).summarize(bidx, target_words=160), split="CONTROVERSIAL"))
            results.append(_audit_result("ly_su_cun_ctrl_q_trap", QuerySummarizer(client, cfg, store=store, dense_scorer=dense_scorer).summarize(
                bidx, bm25, query="Cuốn sách có công bố bảng báo cáo tài chính kiểm toán năm 2030 của tác giả không?", target_words=160
            ), split="CONTROVERSIAL", expect_abstain=True))
            results.append(_audit_result("ly_su_cun_ctrl_q_ans", QuerySummarizer(client, cfg, store=store, dense_scorer=dense_scorer).summarize(
                bidx, bm25, query="Tác giả dùng những lập luận hoặc lỗi ngụy biện nào trong cuốn sách?", target_words=180
            ), split="CONTROVERSIAL", expect_abstain=False))

            bidx_full, _, _ = load_book("doi-thoai-voi-an-tu-hinh-vu-duc-sao-bien.txt")
            full_bw = sum(c.word_count for c in bidx_full.body_chapters)
            full_tw = bidx_full.metadata.total_words
            assert full_bw >= 0.99 * full_tw, f"doi-thoai dropped body: {full_bw}/{full_tw}"
            results.append(_audit_result("doi_thoai_ctrl_intro", IntroSummarizer(client, cfg, store=store).summarize(bidx_full, target_words=160), split="CONTROVERSIAL"))
            doi_slice_txt = " ".join((RAW_BOOKS_DIR / "doi-thoai-voi-an-tu-hinh-vu-duc-sao-bien.txt").read_text(encoding="utf-8", errors="replace").split()[:2400])
            bidx_doi_s = indexer.index_text(doi_slice_txt, book_id="doi_thoai_slice")
            results.append(_audit_result("doi_thoai_ctrl_seq_slice", SequentialSummarizer(client, cfg, store=store).summarize(bidx_doi_s, target_words=320), split="CONTROVERSIAL"))

            # Live HTTP REST API check
            svc = BookSumAPIService(
                cfg,
                db_path=tdir / "api.db",
                storage_dir=tdir / "uploads",
                client=client,
                store=store,
                dense_scorer=dense_scorer,
            )
            srv, api_url = create_stdlib_http_server(svc, port=18002)
            try:
                st_h, health = _http_json("GET", f"{api_url}/health")
                assert st_h == 200 and health["version"] == "3.8.0" and health["status"] == "ok"

                txt_bytes = (RAW_BOOKS_DIR / "franny-tang-hinh-jim-benton.txt").read_bytes()
                st_u1, up1 = _http_json("POST", f"{api_url}/api/v1/books/upload", {
                    "filename": "franny.txt",
                    "content_b64": base64.b64encode(txt_bytes).decode("ascii"),
                })
                st_u2, up2 = _http_json("POST", f"{api_url}/api/v1/books/upload", {
                    "filename": "franny_dup.txt",
                    "content_b64": base64.b64encode(txt_bytes).decode("ascii"),
                })
                assert st_u1 == 201 and st_u2 == 201 and up2["index_cache_hit"] is True and up2["book_id"] == up1["book_id"]

                pdf_upload_ok = None
                if SAMPLE_PDF.exists():
                    pdf_bytes = SAMPLE_PDF.read_bytes()
                    st_p, up_p = _http_json("POST", f"{api_url}/api/v1/books/upload", {
                        "filename": "jekyll.pdf",
                        "content_b64": base64.b64encode(pdf_bytes).decode("ascii"),
                    })
                    assert st_p == 201
                    import importlib.util as _ilu
                    has_pdf_lib = bool(_ilu.find_spec("fitz") or _ilu.find_spec("pypdf"))
                    if has_pdf_lib:
                        assert up_p["word_count"] > 0
                    pdf_upload_ok = {
                        "status": st_p,
                        "input_format": up_p["input_format"],
                        "pages": up_p["page_count"],
                        "words": up_p["word_count"],
                        "note": "ok" if has_pdf_lib else "no_pdf_lib_in_env",
                    }

                st_j, job_resp = _http_json("POST", f"{api_url}/api/v1/jobs", {
                    "book_ids": [up1["book_id"]],
                    "mode": "intro",
                    "target_words": 150,
                })
                assert st_j == 202
                bid = job_resp["batch_id"]
                jid = job_resp["jobs"][0]["job_id"]
                t_wait = time.time()
                job_final: dict[str, Any] = {}
                while time.time() - t_wait < 120:
                    _, job_final = _http_json("GET", f"{api_url}/api/v1/jobs/{jid}")
                    if job_final["status"] in ("completed", "failed"):
                        break
                    time.sleep(1.5)
                _, batch_final = _http_json("GET", f"{api_url}/api/v1/batches/{bid}")
                assert job_final["status"] == "completed" and job_final["status_code"] == "OK"
                assert batch_final["batch_id"] == bid and len(batch_final["jobs"]) == 1

                st_s, sync_res = _http_json("POST", f"{api_url}/api/v1/summarize", {
                    "filename": "sync_check.txt",
                    "content": (RAW_BOOKS_DIR / "thuong-mot-nguoi-den-dau-long-quynh-thy.txt").read_text(encoding="utf-8", errors="replace"),
                    "mode": "intro",
                    "target_words": 150,
                })
                assert st_s == 200 and sync_res["status_code"] == "OK" and count_cjk(sync_res["summary"]) == 0

                st_m, metrics = _http_json("GET", f"{api_url}/metrics")
                assert st_m == 200 and metrics["version"] == "3.8.0" and metrics["lru_cache"]["lru_hits"] >= 1
                api_report = {
                    "health": health,
                    "dup_cache_hit": up2["index_cache_hit"],
                    "pdf_upload": pdf_upload_ok,
                    "async_job_status": job_final["status_code"],
                    "async_job_cache_hit": job_final["index_cache_hit"],
                    "sync_status": sync_res["status_code"],
                    "sync_words": len(sync_res["summary"].split()),
                    "sync_cjk": count_cjk(sync_res["summary"]),
                    "metrics": metrics,
                }
                print(f"[PASS] REST API v3.8 live check: health={health['version']} pdf={pdf_upload_ok} lru_hits={metrics['lru_cache']['lru_hits']}", flush=True)
            finally:
                srv.shutdown()
                srv.server_close()
                svc.close()

        client.close()

        total_issues = sum(len(r["issues"]) for r in results)
        summary_payload = {
            "model": args.model_name,
            "mode_set": args.mode_set,
            "think_policy": "A1_all_off_clean",
            "gpu": "Tesla T4 15GB",
            "bge_m3_path": bge_path,
            "bge_cache_stats": getattr(dense_scorer, "cache_stats", None),
            "n_tasks": len(results),
            "n_passed_clean": sum(1 for r in results if not r["issues"]),
            "total_issues": total_issues,
            "doi_thoai_full_body_words": full_bw,
            "doi_thoai_full_total_words": full_tw,
            "results": results,
            "api_check": api_report,
        }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved -> {args.out_json} ({summary_payload['n_passed_clean']}/{len(results)} clean PASS, total_issues={total_issues})", flush=True)


if __name__ == "__main__":
    main()
