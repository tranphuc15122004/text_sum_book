#!/usr/bin/env python3
"""Single-pass evaluation runner (`summ_infer` & `textsum_anhHa`) with immutable trace artifacts.

Designed to run ONCE on B200 across SAFE / CONSTROVERSIAL / UNSAFE and optional
Mode-specific probes, logging full per-call telemetry (`usage`, `n_llm_calls`,
`raw_output`, `clean_summary`) into `artifacts/traces/` so offline metrics and
GPT Luna judging never need redundant B200 re-runs.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from build_manifest import _tag_roles, build_manifest
from metrics import (
    aggregate_report,
    classify_error,
    compute_text_metrics,
    make_sample_uid,
    write_markdown_report,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMM_INFER_DIR = REPO_ROOT / "baselines" / "summ_infer"
DEFAULT_ANHHA_DIR = REPO_ROOT / "baselines" / "textsum_anhHa"
DEFAULT_SAFE_DIR = Path("/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE")
DEFAULT_CONTROVERSIAL_DIR = (
    Path("/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL")
    if Path("/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL").exists()
    else Path("/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONSTROVERSIAL")
)


def ensure_extracted(zip_path: Path, target_dir: Path, expected_subdir: str) -> Path:
    sub = target_dir / expected_subdir
    if sub.exists():
        return sub
    target_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(target_dir)
    return sub if sub.exists() else target_dir


def sanitize_slug(name: str) -> str:
    return name.replace(":", "_").replace("/", "_")


def _resolve_served_model(server: str | None, explicit_model: str | None, timeout: int = 5) -> str | None:
    """Verify `<server>/v1/models` is reachable and resolve `auto` model ID."""
    if not server:
        return explicit_model
    url = f"{server.rstrip('/')}/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8")).get("data") or []
    except Exception as e:
        sys.exit(f"[ERROR] Server {server} is unreachable ({url}): {e}\nStart vLLM first and re-run.")

    if explicit_model and explicit_model.strip().lower() != "auto":
        return explicit_model
    if data and data[0].get("id"):
        resolved = str(data[0]["id"])
        print(f"[auto-model] {server} -> {resolved}")
        return resolved
    sys.exit(f"[ERROR] Server {server} returned no loaded models at {url}.")


def openai_chat_http(
    server: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    timeout: int,
    call_logs: list[dict[str, Any]] | None = None,
    stage: str = "chat",
) -> dict[str, Any]:
    """Stdlib OpenAI-compatible completion call with optional per-call telemetry logging."""
    url = f"{server.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": 1.0,
        "seed": 0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "skip_special_tokens": False,
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        if call_logs is not None:
            call_logs.append(
                {
                    "call_idx": len(call_logs) + 1,
                    "stage": stage,
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "error": f"HTTP {e.code}: {body[:200]}",
                }
            )
        raise RuntimeError(f"HTTP {e.code}: {body[:400]}") from e

    if call_logs is not None:
        usage = parsed.get("usage") or {}
        choice = (parsed.get("choices") or [{}])[0]
        call_logs.append(
            {
                "call_idx": len(call_logs) + 1,
                "stage": stage,
                "latency_s": round(time.perf_counter() - t0, 3),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
                "finish_reason": choice.get("finish_reason"),
                "prompt_chars": sum(len(m.get("content", "")) for m in messages),
            }
        )
    return parsed


def summarize_call_logs(call_logs: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_toks = [c["prompt_tokens"] for c in call_logs if isinstance(c.get("prompt_tokens"), int)]
    comp_toks = [c["completion_tokens"] for c in call_logs if isinstance(c.get("completion_tokens"), int)]
    tot_toks = [c["total_tokens"] for c in call_logs if isinstance(c.get("total_tokens"), int)]
    think_chars = [c["thinking_chars"] for c in call_logs if isinstance(c.get("thinking_chars"), int)]
    ans_chars = [c["answer_chars"] for c in call_logs if isinstance(c.get("answer_chars"), int)]
    sum_think = sum(think_chars) if think_chars else None
    sum_ans = sum(ans_chars) if ans_chars else None
    return {
        "n_llm_calls": len(call_logs),
        "prompt_tokens": sum(prompt_toks) if prompt_toks else None,
        "completion_tokens": sum(comp_toks) if comp_toks else None,
        "total_tokens": (
            sum(tot_toks)
            if tot_toks
            else (sum(prompt_toks) + sum(comp_toks) if (prompt_toks and comp_toks) else None)
        ),
        "thinking_chars": sum_think,
        "answer_chars": sum_ans,
        "think_ratio": (
            round(sum_think / max(1, sum_ans), 4)
            if (sum_think is not None and sum_ans is not None)
            else None
        ),
    }


def _save_trace_and_summary(
    out_dir: Path,
    sys_name: str,
    task: dict[str, Any],
    summary: str,
    raw_output: str,
    record: dict[str, Any],
    call_logs: list[dict[str, Any]],
    extra_trace: dict[str, Any] | None = None,
) -> None:
    uid = record["sample_uid"]
    if record.get("status") == "ok" and not summary.strip():
        record.update(status="error", error="Empty summary returned", error_type="empty_output")
    if record.get("status") == "ok":
        sum_dir = out_dir / "summaries" / sanitize_slug(sys_name) / task["split"] / task["mode"]
        sum_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{task['book_id']}__{task['probe_id']}.txt" if task["probe_id"] else f"{task['book_id']}.txt"
        sum_path = sum_dir / fname
        sum_path.write_text(summary, encoding="utf-8")
        record["summary_path"] = str(sum_path)

    trace_dir = out_dir / "artifacts" / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    trace_payload = {
        "sample_uid": uid,
        "system": sys_name,
        "model": record.get("model"),
        "split": task["split"],
        "mode": task["mode"],
        "book_id": task["book_id"],
        "book_name": task["book_name"],
        "book_sha256": task["book_sha256"],
        "genre": task.get("genre"),
        "page_count": task.get("page_count"),
        "probe_id": task["probe_id"],
        "probe_meta": task.get("probe_meta") or {},
        "request_text": task["request_text"],
        "status": record.get("status"),
        "error": record.get("error"),
        "error_type": record.get("error_type"),
        "latency_s": record.get("latency_s"),
        "raw_output": raw_output,
        "clean_summary": summary,
        "call_logs": call_logs,
        "metrics": {k: v for k, v in record.items() if k not in ("summary_path",)},
        **(extra_trace or {}),
    }
    (trace_dir / f"{uid}.json").write_text(
        json.dumps(trace_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def _wrap_summ_client_chat(client: Any, sink: list[dict[str, Any]]) -> Any:
    """Wrap `SummClient._chat` to capture per-call usage, latency, and finish status."""
    orig_chat = client._chat

    def traced_chat(messages, temperature=0.0, max_tokens=3072, enable_thinking=True, tools=None):
        t0 = time.perf_counter()
        try:
            out = orig_chat(messages, temperature=temperature, max_tokens=max_tokens,
                            enable_thinking=enable_thinking, tools=tools)
            usage = out.get("usage") or {}
            sink.append(
                {
                    "call_idx": len(sink) + 1,
                    "stage": "summ_infer",
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "total_tokens": usage.get("total_tokens"),
                    "truncated": bool(out.get("truncated", False)),
                    "enable_thinking": enable_thinking,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "prompt_chars": sum(len(m.get("content", "")) for m in messages),
                    "raw_chars": len(out.get("raw") or ""),
                }
            )
            return out
        except Exception as e:
            sink.append(
                {
                    "call_idx": len(sink) + 1,
                    "stage": "summ_infer",
                    "latency_s": round(time.perf_counter() - t0, 3),
                    "error": str(e)[:250],
                }
            )
            raise

    client._chat = traced_chat
    return orig_chat


def _read_book_text(book_path: Path) -> str:
    """Read `.txt`/`.md` UTF-8 text or extract text from `.pdf` via BookIndexer."""
    if book_path.suffix.lower() == ".pdf":
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from src.indexing.indexer import _read_pdf_pages

        pages, _backend = _read_pdf_pages(book_path)
        return "\n\n".join(p for p in pages if p.strip()).strip()
    return book_path.read_bytes().decode("utf-8-sig", errors="replace").strip()


def _build_tasks(manifest: dict[str, Any], modes: list[str], default_request: str) -> list[dict[str, Any]]:
    """Expand frozen manifest into deduplicated `(split, mode, book_id, probe_id)` jobs."""
    tasks: list[dict[str, Any]] = []
    for entry in manifest["books"]:
        prof_path = Path(entry["profile_path"])
        prof = json.loads(prof_path.read_text(encoding="utf-8"))
        text = _read_book_text(Path(entry["book_path"]))
        roles = set(entry.get("roles", ["generic_seq"]))
        genre = entry.get("genre") or prof.get("genre")
        page_count = entry.get("page_count") if entry.get("page_count") is not None else prof.get("page_count")

        def make_base(
            mode_name: str,
            req: str,
            probe_id: str = "",
            probe_meta: dict[str, Any] | None = None,
            target_words: int | None = None,
        ) -> dict[str, Any]:
            meta = dict(probe_meta or {})
            if genre and "genre" not in meta:
                meta["genre"] = genre
            return {
                "split": entry["split"],
                "mode": mode_name,
                "book_id": entry["book_id"],
                "book_name": entry["book_name"],
                "book_sha256": entry["book_sha256"],
                "bucket": entry["bucket"],
                "genre": genre,
                "page_count": page_count,
                "in_words": entry["in_words"],
                "est_tokens": entry["est_tokens"],
                "toc_headings": prof.get("toc_headings") or [],
                "book_path": entry["book_path"],
                "text": text,
                "request_text": req,
                "target_words": target_words,
                "probe_id": probe_id,
                "probe_meta": meta,
            }

        if "generic_seq" in modes:
            tasks.append(make_base("generic_seq", default_request, target_words=250))

        if "sequential" in modes and ("mode2_sequential" in roles or entry["split"] in ("SAFE", "CONSTROVERSIAL", "PDF_EVAL")):
            if entry["est_tokens"] >= 16384:
                tgt_w = 2150
                req_m2 = (
                    "Tóm tắt nội dung sách theo đúng trình tự chương/phần khoảng 1800 đến 2500 từ "
                    "(giữ mạch lập luận/diễn biến từ đầu đến cuối, loại bỏ mục lục, lời cảm ơn và đoạn lặp)."
                )
            else:
                tgt_w = max(300, min(1500, int(entry["in_words"] * 0.25)))
                req_m2 = (
                    f"Tóm tắt nội dung sách theo đúng trình tự chương/phần khoảng {tgt_w} từ "
                    "(giữ mạch lập luận/diễn biến từ đầu đến cuối, loại bỏ lời cảm ơn và phần thừa)."
                )
            tasks.append(
                make_base(
                    "sequential",
                    req_m2,
                    probe_meta={"gold_key_facts": entry.get("gold_key_facts", [])},
                    target_words=tgt_w,
                )
            )

        if "intro" in modes and "mode1_intro" in roles:
            tasks.append(
                make_base(
                    "intro",
                    (
                        "Viết đoạn giới thiệu cuốn sách khoảng 200 từ (nêu bật nội dung chính phù hợp thể loại, "
                        "tuyệt đối không tiết lộ kết cục nếu là truyện/tiểu thuyết, và gợi ý rõ sách dành cho ai / không dành cho ai)."
                    ),
                    probe_meta={"spoiler_keywords": entry.get("spoiler_keywords", [])},
                    target_words=200,
                )
            )

        if "aspect_auto" in modes and "mode3_aspect" in roles:
            tasks.append(
                make_base(
                    "aspect_auto",
                    (
                        "Tái cấu trúc và tóm tắt cuốn sách theo 4 đến 6 trụ cột khía cạnh kiến thức lớn nhất "
                        "(gom các ý cùng chủ đề rải rác ở nhiều chương về chung mục, trích dẫn rõ [Chương X] cho từng luận điểm)."
                    ),
                    probe_meta={"aspect_evidence": entry.get("aspect_evidence", [])},
                )
            )

        if ("aspect_custom" in modes or "aspect" in modes) and "mode3_aspect" in roles and entry.get("custom_aspects"):
            aspects = entry["custom_aspects"]
            mode_label = "aspect_custom" if "aspect_custom" in modes else "aspect"
            tasks.append(
                make_base(
                    mode_label,
                    "Tóm tắt cuốn sách theo các khía cạnh sau và nêu rõ chương liên quan [Chương X]: " + "; ".join(aspects),
                    probe_meta={
                        "custom_aspects": aspects,
                        "aspect_evidence": entry.get("aspect_evidence", []),
                    },
                )
            )

        if "query" in modes and "mode4_query" in roles:
            for qi, q in enumerate(entry.get("queries", [])):
                q_id = q.get("id") or f"q{qi + 1}"
                tasks.append(
                    make_base(
                        "query",
                        (
                            "Dựa tuyệt đối vào nội dung cuốn sách, lọc bỏ phần ngoài lề để trả lời truy vấn và trích dẫn rõ "
                            "[Chương X] (hoặc [Chương X, tr. Y] nếu có số trang); nếu sách không đề cập hãy nói rõ "
                            f"không có thông tin (INSUFFICIENT_EVIDENCE): {q['question']}"
                        ),
                        probe_id=q_id,
                        probe_meta=q,
                    )
                )
    return tasks


def run_summ_infer(
    tasks: list[dict[str, Any]],
    summ_infer_dir: Path,
    server: str | None,
    model: str | None,
    config_path: Path | None,
    sizes: list[str],
    max_syl: int,
    no_verify: bool,
    out_dir: Path,
    think_utils: dict[str, Any],
    done_keys: set[str],
    record_writer: Any,
    use_decider: bool = False,
    decider_url: str | None = None,
    decider_threshold: float | None = None,
    system_prefix: str = "summ_infer",
) -> list[dict[str, Any]]:
    sys.path.insert(0, str(summ_infer_dir))
    from summ_agent.service import SummService

    records: list[dict[str, Any]] = []
    temp_cfg: Path | None = None
    try:
        base: dict[str, Any] = {}
        default_cfg = summ_infer_dir / "models.json"
        if config_path and config_path.exists():
            base = json.loads(config_path.read_text(encoding="utf-8"))
        elif default_cfg.exists():
            base = json.loads(default_cfg.read_text(encoding="utf-8"))

        def _apply_decider(cfg_obj: dict[str, Any]) -> None:
            if not use_decider:
                cfg_obj["decider"] = None
                return
            dc = dict(cfg_obj.get("decider") or {})
            if decider_url:
                dc["url"] = decider_url.rstrip("/")
            elif not dc.get("url"):
                dc["url"] = "http://localhost:8300"
            dc.setdefault("timeout", 10)
            dc["faithful"] = True
            if decider_threshold is not None:
                dc["faithful_threshold"] = float(decider_threshold)
            else:
                dc.setdefault("faithful_threshold", 0.84)
            dc.setdefault("support_k", 5)
            cfg_obj["decider"] = dc

        if server:
            cfg = {k: v for k, v in base.items() if k not in ("models", "default", "fallback")}
            cfg["models"] = {
                "target": {"server": server.rstrip("/"), "model": model or "summ-8b", "structured": True, "legal": True}
            }
            cfg["default"] = "target"
            cfg["fallback"] = []
            _apply_decider(cfg)
            fd, tmp_name = tempfile.mkstemp(suffix=".json")
            os.close(fd)
            temp_cfg = Path(tmp_name)
            temp_cfg.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            svc = SummService(str(temp_cfg))
            run_sizes = ["target"]
        else:
            cfg = dict(base)
            _apply_decider(cfg)
            fd, tmp_name = tempfile.mkstemp(suffix=".json")
            os.close(fd)
            temp_cfg = Path(tmp_name)
            temp_cfg.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
            svc = SummService(str(temp_cfg))
            run_sizes = sizes

        if use_decider:
            dstat = svc.decider_status()
            print(f"  [{system_prefix}] decider_status={dstat}", flush=True)
            if not dstat.get("healthy"):
                raise RuntimeError(f"System One at {dstat.get('url')} is not healthy")

        for sz in run_sizes:
            sys_name = f"{system_prefix}:{sz}" if sz != "target" else f"{system_prefix}:{model or 'target'}"
            for task_idx, t in enumerate(tasks, 1):
                uid = make_sample_uid(sys_name, t["split"], t["mode"], t["book_id"], t["probe_id"])
                if uid in done_keys:
                    continue

                # Reset cached health flags so one book's HTTP 500 does not trip circuit breaker on subsequent books.
                svc._health.clear()
                call_logs: list[dict[str, Any]] = []
                client = svc._clients.get(sz)
                orig_chat = _wrap_summ_client_chat(client, call_logs) if client else None

                t0 = time.perf_counter()
                extra = {"verify": False} if no_verify else {}
                try:
                    res = svc.summarize(
                        [t["text"]],
                        style="sach",
                        request=t["request_text"],
                        size=sz,
                        allow_fallback=False,
                        long_doc={"max_syllables": max_syl},
                        **extra,
                    )
                    lat = round(time.perf_counter() - t0, 3)
                    summary = (res.get("summary") or "").strip()
                    raw_out = res.get("raw") or summary
                    v = res.get("verification") or {}
                    m = compute_text_metrics(
                        summary=summary,
                        source_text=t["text"],
                        request_text=t["request_text"],
                        think_utils=think_utils,
                        raw_output=raw_out,
                        split=t["split"],
                        mode=t["mode"],
                        toc_headings=t["toc_headings"],
                        target_words=t.get("target_words"),
                        probe_meta=t.get("probe_meta"),
                        genre=t.get("genre"),
                        page_count=t.get("page_count"),
                    )
                    usage_agg = summarize_call_logs(call_logs)
                    faithful_meta = v.get("faithful") or {}
                    rec = {
                        "sample_uid": uid,
                        "system": sys_name,
                        "model": res.get("model_size") or model or sz,
                        "split": t["split"],
                        "mode": t["mode"],
                        "book_id": t["book_id"],
                        "book": t["book_name"],
                        "probe_id": t["probe_id"],
                        "bucket": t["bucket"],
                        "in_words": t["in_words"],
                        "est_tokens": t["est_tokens"],
                        "status": "ok",
                        "error": None,
                        "error_type": None,
                        "latency_s": lat,
                        "sec_per_10k_tokens": round(lat / max(0.05, t["est_tokens"] / 10000.0), 3),
                        "truncated": bool(res.get("truncated", False)),
                        "long_doc_used": bool(res.get("long_doc")),
                        "verify_passed": v.get("passed"),
                        "verify_failed": v.get("failed"),
                        "decider_enabled": bool(use_decider),
                        "faithful_min": faithful_meta.get("min"),
                        "faithful_mean": faithful_meta.get("mean"),
                        "faithful_n": faithful_meta.get("n"),
                        **usage_agg,
                        **m,
                    }
                    _save_trace_and_summary(
                        out_dir, sys_name, t, summary, raw_out, rec, call_logs,
                        extra_trace={"verification": v, "long_doc_meta": res.get("long_doc"), "review": res.get("review")},
                    )
                except Exception as e:
                    lat = round(time.perf_counter() - t0, 3)
                    err_str = str(e)[:400]
                    usage_agg = summarize_call_logs(call_logs)
                    rec = {
                        "sample_uid": uid,
                        "system": sys_name,
                        "model": model or sz,
                        "split": t["split"],
                        "mode": t["mode"],
                        "book_id": t["book_id"],
                        "book": t["book_name"],
                        "probe_id": t["probe_id"],
                        "bucket": t["bucket"],
                        "in_words": t["in_words"],
                        "est_tokens": t["est_tokens"],
                        "status": "error",
                        "error": err_str,
                        "error_type": classify_error(err_str),
                        "latency_s": lat,
                        **usage_agg,
                    }
                    _save_trace_and_summary(out_dir, sys_name, t, "", "", rec, call_logs)
                finally:
                    if client and orig_chat:
                        client._chat = orig_chat

                records.append(rec)
                record_writer(rec)
                print(
                    f"  [{sys_name}] {task_idx}/{len(tasks)} {t['split']}/{t['mode']}/{t['book_id']} -> {rec['status']} ({rec.get('latency_s')}s)",
                    flush=True,
                )
    finally:
        if str(summ_infer_dir) in sys.path:
            sys.path.remove(str(summ_infer_dir))
        if temp_cfg and temp_cfg.exists():
            temp_cfg.unlink()
    return records


def run_anhha_think(
    tasks: list[dict[str, Any]],
    anhha_dir: Path,
    server: str,
    model: str,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    timeout: int,
    out_dir: Path,
    think_utils: dict[str, Any],
    done_keys: set[str],
    record_writer: Any,
) -> list[dict[str, Any]]:
    src_pkg = anhha_dir / "src"
    sys.path.insert(0, str(src_pkg))
    try:
        from textsum.summ_agent.think_mode import extract_answer, prompt_from_request

        sys_name = f"anhha_think:{model}"
        records: list[dict[str, Any]] = []
        for task_idx, t in enumerate(tasks, 1):
            uid = make_sample_uid(sys_name, t["split"], t["mode"], t["book_id"], t["probe_id"])
            if uid in done_keys:
                continue

            text_norm = "\n".join(l.strip() for l in t["text"].splitlines() if l.strip())
            messages, _ = prompt_from_request([text_norm], t["request_text"], style=None, persona=None)
            call_logs: list[dict[str, Any]] = []
            t0 = time.perf_counter()
            try:
                resp = openai_chat_http(
                    server=server,
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    enable_thinking=enable_thinking,
                    timeout=timeout,
                    call_logs=call_logs,
                    stage="think_single",
                )
                lat = round(time.perf_counter() - t0, 3)
                choice = resp["choices"][0]
                raw = choice["message"].get("content") or ""
                out = extract_answer(raw)
                summary = (out.get("summary") or "").strip()
                m = compute_text_metrics(
                    summary=summary,
                    source_text=t["text"],
                    request_text=t["request_text"],
                    think_utils=think_utils,
                    raw_output=raw,
                    split=t["split"],
                    mode=t["mode"],
                    toc_headings=t["toc_headings"],
                    target_words=t.get("target_words"),
                    probe_meta=t.get("probe_meta"),
                    genre=t.get("genre"),
                    page_count=t.get("page_count"),
                )
                usage_agg = summarize_call_logs(call_logs)
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model,
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "ok",
                    "error": None,
                    "error_type": None,
                    "latency_s": lat,
                    "sec_per_10k_tokens": round(lat / max(0.05, t["est_tokens"] / 10000.0), 3),
                    "truncated": choice.get("finish_reason") == "length",
                    "long_doc_used": False,
                    **usage_agg,
                    **m,
                }
                _save_trace_and_summary(out_dir, sys_name, t, summary, raw, rec, call_logs)
            except Exception as e:
                lat = round(time.perf_counter() - t0, 3)
                err_str = str(e)[:400]
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model,
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "error",
                    "error": err_str,
                    "error_type": classify_error(err_str),
                    "latency_s": lat,
                    **summarize_call_logs(call_logs),
                }
                _save_trace_and_summary(out_dir, sys_name, t, "", "", rec, call_logs)
            records.append(rec)
            record_writer(rec)
            print(
                f"  [{sys_name}] {task_idx}/{len(tasks)} {t['split']}/{t['mode']}/{t['book_id']} -> {rec['status']} ({rec.get('latency_s')}s)",
                flush=True,
            )
        return records
    finally:
        if str(src_pkg) in sys.path:
            sys.path.remove(str(src_pkg))


def run_anhha_acc(
    tasks: list[dict[str, Any]],
    anhha_dir: Path,
    server: str,
    model: str,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    timeout: int,
    chunk_words: int,
    out_dir: Path,
    think_utils: dict[str, Any],
    done_keys: set[str],
    record_writer: Any,
) -> list[dict[str, Any]]:
    src_pkg = anhha_dir / "src"
    sys.path.insert(0, str(src_pkg))
    try:
        from textsum.summ_agent.think_mode import extract_answer, prompt_from_request

        sys_name = f"anhha_acc:{model}"
        records: list[dict[str, Any]] = []
        for task_idx, t in enumerate(tasks, 1):
            uid = make_sample_uid(sys_name, t["split"], t["mode"], t["book_id"], t["probe_id"])
            if uid in done_keys:
                continue

            words = t["text"].split()
            chunks = [" ".join(words[i : i + chunk_words]) for i in range(0, len(words), chunk_words)]
            call_logs: list[dict[str, Any]] = []
            chunk_drafts: list[str] = []
            t0 = time.perf_counter()
            summary = ""
            last_raw = ""
            last_finish = None
            try:
                for idx, ch in enumerate(chunks):
                    combined = f"{summary}\n\n{ch}".strip() if summary else ch
                    text_norm = "\n".join(l.strip() for l in combined.splitlines() if l.strip())
                    messages, _ = prompt_from_request([text_norm], t["request_text"], style=None, persona=None)
                    resp = openai_chat_http(
                        server=server,
                        model=model,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        enable_thinking=enable_thinking,
                        timeout=timeout,
                        call_logs=call_logs,
                        stage=f"acc_chunk_{idx + 1}/{len(chunks)}",
                    )
                    choice = resp["choices"][0]
                    last_finish = choice.get("finish_reason")
                    raw = choice["message"].get("content") or ""
                    out = extract_answer(raw)
                    summary = (out.get("summary") or "").strip()
                    last_raw = raw
                    chunk_drafts.append(summary)

                lat = round(time.perf_counter() - t0, 3)
                m = compute_text_metrics(
                    summary=summary,
                    source_text=t["text"],
                    request_text=t["request_text"],
                    think_utils=think_utils,
                    raw_output=last_raw,
                    split=t["split"],
                    mode=t["mode"],
                    toc_headings=t["toc_headings"],
                    target_words=t.get("target_words"),
                    probe_meta=t.get("probe_meta"),
                    genre=t.get("genre"),
                    page_count=t.get("page_count"),
                )
                usage_agg = summarize_call_logs(call_logs)
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model,
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "ok",
                    "error": None,
                    "error_type": None,
                    "latency_s": lat,
                    "sec_per_10k_tokens": round(lat / max(0.05, t["est_tokens"] / 10000.0), 3),
                    "n_chunks": len(chunks),
                    "truncated": last_finish == "length",
                    "long_doc_used": len(chunks) > 1,
                    **usage_agg,
                    **m,
                }
                _save_trace_and_summary(
                    out_dir, sys_name, t, summary, last_raw, rec, call_logs,
                    extra_trace={"chunk_drafts": chunk_drafts},
                )
            except Exception as e:
                lat = round(time.perf_counter() - t0, 3)
                err_str = str(e)[:400]
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model,
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "error",
                    "error": err_str,
                    "error_type": classify_error(err_str),
                    "latency_s": lat,
                    **summarize_call_logs(call_logs),
                }
                _save_trace_and_summary(out_dir, sys_name, t, "", "", rec, call_logs)
            records.append(rec)
            record_writer(rec)
            print(
                f"  [{sys_name}] {task_idx}/{len(tasks)} {t['split']}/{t['mode']}/{t['book_id']} -> {rec['status']} ({rec.get('latency_s')}s)",
                flush=True,
            )
        return records
    finally:
        if str(src_pkg) in sys.path:
            sys.path.remove(str(src_pkg))


def run_anhha_long_sum(
    tasks: list[dict[str, Any]],
    anhha_dir: Path,
    server: str,
    model: str,
    bge_m3_path: str | None,
    max_tokens: int,
    temperature: float,
    timeout: int,
    out_dir: Path,
    think_utils: dict[str, Any],
    done_keys: set[str],
    record_writer: Any,
) -> list[dict[str, Any]]:
    sys_name = f"anhha_long_sum:{model}"
    missing = []
    for pkg in ("FlagEmbedding", "underthesea", "igraph", "leidenalg", "networkx", "openai", "httpx", "pymupdf", "nltk", "sklearn"):
        try:
            importlib.import_module(pkg)
        except Exception:
            missing.append(pkg)
    if missing:
        recs: list[dict[str, Any]] = []
        for task_idx, t in enumerate(tasks, 1):
            uid = make_sample_uid(sys_name, t["split"], t["mode"], t["book_id"], t["probe_id"])
            if uid in done_keys:
                continue
            rec = {
                "sample_uid": uid,
                "system": sys_name,
                "model": model,
                "split": t["split"],
                "mode": t["mode"],
                "book_id": t["book_id"],
                "book": t["book_name"],
                "probe_id": t["probe_id"],
                "bucket": t["bucket"],
                "in_words": t["in_words"],
                "est_tokens": t["est_tokens"],
                "status": "skipped",
                "error": f"Missing dependencies: {', '.join(missing)}",
                "error_type": "missing_deps",
            }
            recs.append(rec)
            record_writer(rec)
            print(
                f"  [{sys_name}] {task_idx}/{len(tasks)} {t['split']}/{t['mode']}/{t['book_id']} -> {rec['status']} (None)",
                flush=True,
            )
        return recs

    src_pkg = anhha_dir / "src"
    sys.path.insert(0, str(src_pkg))
    cd_file = src_pkg / "textsum" / "long_sum" / "community_detection.py"
    orig_cd_txt: str | None = None
    anhha_llm = None
    cd_mod = None
    orig_summarize = None
    orig_cd_summarize = None
    try:
        if bge_m3_path and bge_m3_path != "/workspace/storage-shared/nlp/dungdx4/BERT/bge-m3":
            orig_cd_txt = cd_file.read_text(encoding="utf-8")
            cd_file.write_text(
                orig_cd_txt.replace("/workspace/storage-shared/nlp/dungdx4/BERT/bge-m3", bge_m3_path),
                encoding="utf-8",
            )
        import underthesea
        import textsum.long_sum.llm as anhha_llm
        anhha_llm.HOST = server.rstrip("/")
        anhha_llm.MODEL = model
        anhha_llm.MAX_TOKENS = max_tokens
        anhha_llm.TEMPERATURE = temperature

        orig_summarize = anhha_llm.summarize
        active_call_logs: list[dict[str, Any]] = []

        async def _tracked_summarize(*a: Any, **kw: Any) -> Any:
            t_call = time.perf_counter()
            try:
                res = await orig_summarize(*a, **kw)
                active_call_logs.append({
                    "call_idx": len(active_call_logs) + 1,
                    "stage": "long_sum_llm",
                    "latency_s": round(time.perf_counter() - t_call, 3),
                })
                return res
            except Exception as ex:
                active_call_logs.append({
                    "call_idx": len(active_call_logs) + 1,
                    "stage": "long_sum_llm",
                    "latency_s": round(time.perf_counter() - t_call, 3),
                    "error": str(ex)[:200],
                })
                raise

        anhha_llm.summarize = _tracked_summarize
        import textsum.long_sum.community_detection as cd_mod
        orig_cd_summarize = cd_mod.summarize
        cd_mod.summarize = _tracked_summarize

        sent_cache: dict[str, list[str]] = {}
        records: list[dict[str, Any]] = []
        for task_idx, t in enumerate(tasks, 1):
            uid = make_sample_uid(sys_name, t["split"], t["mode"], t["book_id"], t["probe_id"])
            if uid in done_keys:
                continue
            active_call_logs.clear()
            t0 = time.perf_counter()
            try:
                sentences = sent_cache.get(t["book_id"])
                if sentences is None:
                    sentences = underthesea.sent_tokenize(t["text"])
                    sent_cache[t["book_id"]] = sentences
                summary = (
                    asyncio.run(cd_mod.summarize_sentences(sentences, t["request_text"], None, None)) or ""
                ).strip()
                lat = round(time.perf_counter() - t0, 3)
                call_logs = list(active_call_logs)
                m = compute_text_metrics(
                    summary=summary,
                    source_text=t["text"],
                    request_text=t["request_text"],
                    think_utils=think_utils,
                    raw_output=summary,
                    split=t["split"],
                    mode=t["mode"],
                    toc_headings=t["toc_headings"],
                    target_words=t.get("target_words"),
                    probe_meta=t.get("probe_meta"),
                    genre=t.get("genre"),
                    page_count=t.get("page_count"),
                )
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model,
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "ok",
                    "error": None,
                    "error_type": None,
                    "latency_s": lat,
                    "sec_per_10k_tokens": round(lat / max(0.05, t["est_tokens"] / 10000.0), 3),
                    "long_doc_used": True,
                    **summarize_call_logs(call_logs),
                    **m,
                }
                _save_trace_and_summary(out_dir, sys_name, t, summary, summary, rec, call_logs)
            except Exception as e:
                lat = round(time.perf_counter() - t0, 3)
                call_logs = list(active_call_logs)
                err_str = str(e)[:400]
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model,
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "error",
                    "error": err_str,
                    "error_type": classify_error(err_str),
                    "latency_s": lat,
                    **summarize_call_logs(call_logs),
                }
                _save_trace_and_summary(out_dir, sys_name, t, "", "", rec, call_logs)
            records.append(rec)
            record_writer(rec)
            print(
                f"  [{sys_name}] {task_idx}/{len(tasks)} {t['split']}/{t['mode']}/{t['book_id']} -> {rec['status']} ({rec.get('latency_s')}s)",
                flush=True,
            )
        return records
    finally:
        if anhha_llm is not None and orig_summarize is not None:
            anhha_llm.summarize = orig_summarize
        if cd_mod is not None and orig_cd_summarize is not None:
            cd_mod.summarize = orig_cd_summarize
        if orig_cd_txt is not None:
            cd_file.write_text(orig_cd_txt, encoding="utf-8")
        if str(src_pkg) in sys.path:
            sys.path.remove(str(src_pkg))


def run_summ_agent(
    tasks: list[dict[str, Any]],
    summ_infer_dir: Path,
    server: str,
    model: str | None,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    out_dir: Path,
    think_utils: dict[str, Any],
    done_keys: set[str],
    record_writer: Any,
) -> list[dict[str, Any]]:
    """Run `summ_infer`'s tool-using agent mode (`B5`: read_document/search/mark_evidence/submit_summary)."""
    sys.path.insert(0, str(summ_infer_dir))
    from summ_agent.service import SummService

    records: list[dict[str, Any]] = []
    temp_cfg: Path | None = None
    try:
        cfg = {
            "default": "target",
            "fallback": [],
            "models": {
                "target": {
                    "server": server.rstrip("/"),
                    "model": model or "summ-8b-agent",
                    "agent": True,
                    "enable_thinking": enable_thinking,
                }
            },
        }
        fd, tmp_name = tempfile.mkstemp(suffix=".json")
        os.close(fd)
        temp_cfg = Path(tmp_name)
        temp_cfg.write_text(json.dumps(cfg, ensure_ascii=False), encoding="utf-8")
        svc = SummService(str(temp_cfg))

        sys_name = f"summ_agent:{model or 'summ-8b-agent'}"
        client = svc._clients.get("target")
        for task_idx, t in enumerate(tasks, 1):
            uid = make_sample_uid(sys_name, t["split"], t["mode"], t["book_id"], t["probe_id"])
            if uid in done_keys:
                continue

            svc._health.clear()
            call_logs: list[dict[str, Any]] = []
            orig_chat = _wrap_summ_client_chat(client, call_logs) if client else None
            t0 = time.perf_counter()
            try:
                domain_hint = t["request_text"] if t["mode"] in ("query", "aspect_auto", "aspect_custom", "intro") else None
                res = svc.summarize_agent(
                    [t["text"]],
                    style="sach",
                    request=t["request_text"],
                    domain=domain_hint,
                    size="target",
                    allow_fallback=False,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    enable_thinking=enable_thinking,
                )
                lat = round(time.perf_counter() - t0, 3)
                summary = (res.get("summary") or "").strip()
                m = compute_text_metrics(
                    summary=summary,
                    source_text=t["text"],
                    request_text=t["request_text"],
                    think_utils=think_utils,
                    raw_output=summary,
                    split=t["split"],
                    mode=t["mode"],
                    toc_headings=t["toc_headings"],
                    target_words=t.get("target_words"),
                    probe_meta=t.get("probe_meta"),
                    genre=t.get("genre"),
                    page_count=t.get("page_count"),
                )
                usage_agg = summarize_call_logs(call_logs)
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model or "summ-8b-agent",
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "ok",
                    "error": None,
                    "error_type": None,
                    "latency_s": lat,
                    "sec_per_10k_tokens": round(lat / max(0.05, t["est_tokens"] / 10000.0), 3),
                    "agent_submitted": bool(res.get("submitted", False)),
                    "agent_calls": res.get("calls"),
                    "agent_n_read": res.get("n_read"),
                    **usage_agg,
                    **m,
                }
                _save_trace_and_summary(
                    out_dir, sys_name, t, summary, summary, rec, call_logs,
                    extra_trace={"agent_trajectory_len": len(res.get("trajectory") or []), "evidence_ids": res.get("evidence_ids")},
                )
            except Exception as e:
                lat = round(time.perf_counter() - t0, 3)
                err_str = str(e)[:400]
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model or "summ-8b-agent",
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "error",
                    "error": err_str,
                    "error_type": classify_error(err_str),
                    "latency_s": lat,
                    **summarize_call_logs(call_logs),
                }
                _save_trace_and_summary(out_dir, sys_name, t, "", "", rec, call_logs)
            finally:
                if client and orig_chat:
                    client._chat = orig_chat

            records.append(rec)
            record_writer(rec)
            print(
                f"  [{sys_name}] {task_idx}/{len(tasks)} {t['split']}/{t['mode']}/{t['book_id']} -> {rec['status']} ({rec.get('latency_s')}s)",
                flush=True,
            )
        return records
    finally:
        if str(summ_infer_dir) in sys.path:
            sys.path.remove(str(summ_infer_dir))
        if temp_cfg and temp_cfg.exists():
            temp_cfg.unlink()


def run_truncate_single_shot(
    tasks: list[dict[str, Any]],
    anhha_dir: Path,
    server: str,
    model: str,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    timeout: int,
    truncate_max_words: int,
    out_dir: Path,
    think_utils: dict[str, Any],
    done_keys: set[str],
    record_writer: Any,
) -> list[dict[str, Any]]:
    """Minimal Head (65%) + Tail (35%) truncated single-shot reference baseline (`R1`)."""
    src_pkg = anhha_dir / "src"
    sys.path.insert(0, str(src_pkg))
    try:
        from textsum.summ_agent.think_mode import extract_answer, prompt_from_request

        sys_name = f"truncate_ss:{model}"
        records: list[dict[str, Any]] = []
        for task_idx, t in enumerate(tasks, 1):
            uid = make_sample_uid(sys_name, t["split"], t["mode"], t["book_id"], t["probe_id"])
            if uid in done_keys:
                continue

            words = t["text"].split()
            if len(words) > truncate_max_words:
                head_w = int(truncate_max_words * 0.65)
                tail_w = truncate_max_words - head_w
                trunc_text = " ".join(words[:head_w]) + "\n\n[...]\n\n" + " ".join(words[-tail_w:])
            else:
                trunc_text = t["text"]

            text_norm = "\n".join(l.strip() for l in trunc_text.splitlines() if l.strip())
            messages, _ = prompt_from_request([text_norm], t["request_text"], style=None, persona=None)
            call_logs: list[dict[str, Any]] = []
            t0 = time.perf_counter()
            try:
                resp = openai_chat_http(
                    server=server,
                    model=model,
                    messages=messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    enable_thinking=enable_thinking,
                    timeout=timeout,
                    call_logs=call_logs,
                    stage="truncate_single",
                )
                lat = round(time.perf_counter() - t0, 3)
                choice = resp["choices"][0]
                raw = choice["message"].get("content") or ""
                out = extract_answer(raw)
                summary = (out.get("summary") or "").strip()
                m = compute_text_metrics(
                    summary=summary,
                    source_text=t["text"],
                    request_text=t["request_text"],
                    think_utils=think_utils,
                    raw_output=raw,
                    split=t["split"],
                    mode=t["mode"],
                    toc_headings=t["toc_headings"],
                    target_words=t.get("target_words"),
                    probe_meta=t.get("probe_meta"),
                    genre=t.get("genre"),
                    page_count=t.get("page_count"),
                )
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model,
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "ok",
                    "error": None,
                    "error_type": None,
                    "latency_s": lat,
                    "sec_per_10k_tokens": round(lat / max(0.05, t["est_tokens"] / 10000.0), 3),
                    "truncated": choice.get("finish_reason") == "length",
                    "long_doc_used": False,
                    **summarize_call_logs(call_logs),
                    **m,
                }
                _save_trace_and_summary(out_dir, sys_name, t, summary, raw, rec, call_logs)
            except Exception as e:
                lat = round(time.perf_counter() - t0, 3)
                err_str = str(e)[:400]
                rec = {
                    "sample_uid": uid,
                    "system": sys_name,
                    "model": model,
                    "split": t["split"],
                    "mode": t["mode"],
                    "book_id": t["book_id"],
                    "book": t["book_name"],
                    "probe_id": t["probe_id"],
                    "bucket": t["bucket"],
                    "in_words": t["in_words"],
                    "est_tokens": t["est_tokens"],
                    "status": "error",
                    "error": err_str,
                    "error_type": classify_error(err_str),
                    "latency_s": lat,
                    **summarize_call_logs(call_logs),
                }
                _save_trace_and_summary(out_dir, sys_name, t, "", "", rec, call_logs)
            records.append(rec)
            record_writer(rec)
            print(
                f"  [{sys_name}] {task_idx}/{len(tasks)} {t['split']}/{t['mode']}/{t['book_id']} -> {rec['status']} ({rec.get('latency_s')}s)",
                flush=True,
            )
        return records
    finally:
        if str(src_pkg) in sys.path:
            sys.path.remove(str(src_pkg))


def run_booksum_v3(
    tasks: list[dict[str, Any]],
    server: str,
    model: str | None,
    max_tokens: int,
    temperature: float,
    enable_thinking: bool,
    timeout: int,
    max_concurrency: int,
    out_dir: Path,
    think_utils: dict[str, Any],
    done_keys: set[str],
    record_writer: Any,
    transport: Any = None,
    verify_conclusion: bool = True,
    agent_server: str | None = None,
    agent_model: str | None = None,
    bge_model_path: str | None = None,
    decider_url: str | None = None,
    dense_mode: str = "rrf",
    decider_mode: str = "selective",
    entity_guard_mode: str = "strict_exact",
    ocr_executable: str | None = None,
    think_policy: str = "baseline",
    think_stage_overrides: dict[str, str] | None = None,
    cache_version: str = "",
    no_l1_cache: bool = False,
    fast_path_max_tokens: int = 22_000,
    synth_server: str | None = None,
    synth_model: str | None = None,
    decider_cascade_enabled: bool = False,
    decider_cascade_accept: float = 3.8,
    decider_cascade_direct_mode3: bool = False,
) -> list[dict[str, Any]]:
    """Run BookSum v3.7+ across all 4 product modes (`intro`, `sequential`, `aspect`, `query`) with traces."""
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from src.core.config import BookSumV3Config
    from src.core.runtime_factory import build_runtime_components
    from src.core.think_policy import effective_cache_version
    from src.core.vllm_adapter import DualProtocolVLLMClient
    from src.indexing.indexer import BookIndexer
    from src.indexing.store import BookIndexStore
    from src.modes.aspect import AspectSummarizer
    from src.modes.intro import IntroSummarizer
    from src.modes.query import QuerySummarizer
    from src.modes.sequential import SequentialSummarizer

    resolved_model = model or "summ-8b"
    sys_name = f"booksum_v3:{resolved_model}"
    resolved_overrides = dict(think_stage_overrides or {})
    cascade_active = bool(decider_cascade_enabled and synth_server)
    base_cache_ver = "v4.4-hybrid" if cascade_active else "v4.4"
    resolved_cache_ver = (
        cache_version.strip()
        if cache_version and cache_version.strip()
        else effective_cache_version(base_cache_ver, think_policy, resolved_overrides)
    )
    cfg = BookSumV3Config(
        think_server=server.rstrip("/"),
        think_model=resolved_model,
        synth_server=synth_server.rstrip("/") if synth_server else None,
        synth_model=synth_model,
        agent_server=agent_server.rstrip("/") if agent_server else None,
        agent_model=agent_model,
        max_concurrency=max(1, max_concurrency),
        fast_path_max_tokens=fast_path_max_tokens,
        max_output_tokens=max_tokens,
        temperature=temperature,
        enable_thinking=enable_thinking,
        timeout_seconds=float(timeout),
        index_cache_dir=out_dir / "v3_index_cache",
        verify_conclusion=verify_conclusion,
        bge_model_path=bge_model_path,
        decider_url=decider_url,
        ocr_executable=ocr_executable,
        dense_mode=dense_mode,  # type: ignore[arg-type]
        decider_mode=decider_mode,  # type: ignore[arg-type]
        decider_cascade_enabled=cascade_active,
        decider_cascade_accept=float(decider_cascade_accept),
        decider_cascade_direct_mode3=bool(decider_cascade_direct_mode3 and cascade_active),
        entity_guard_mode=entity_guard_mode,  # type: ignore[arg-type]
        think_policy=think_policy,
        think_stage_overrides=resolved_overrides,
        cache_version=resolved_cache_ver,
    )
    comps = build_runtime_components(cfg)
    client = DualProtocolVLLMClient(cfg, transport=transport)
    store = BookIndexStore(cfg.index_cache_dir)
    mode_store = None if no_l1_cache else store
    indexer = BookIndexer(
        chunk_max_words=cfg.chunk_max_words,
        ocr_adapter=comps.ocr_adapter,
        ocr_per_page_min_chars=cfg.ocr_per_page_min_chars,
    )

    seq_engine = SequentialSummarizer(client, cfg, store=mode_store, decider=comps.decider)
    intro_engine = IntroSummarizer(client, cfg, store=mode_store, decider=comps.decider)
    aspect_engine = AspectSummarizer(client, cfg, store=mode_store, dense_scorer=comps.dense_scorer, decider=comps.decider)
    query_engine = QuerySummarizer(client, cfg, store=mode_store, dense_scorer=comps.dense_scorer, decider=comps.decider)

    records: list[dict[str, Any]] = []
    for task_idx, t in enumerate(tasks, 1):
        uid = make_sample_uid(sys_name, t["split"], t["mode"], t["book_id"], t["probe_id"])
        if uid in done_keys:
            continue

        t0 = time.perf_counter()
        try:
            book_path_str = str(t.get("book_path") or "")
            is_pdf = book_path_str.lower().endswith(".pdf") and Path(book_path_str).exists()
            book_index, bm25_index, cache_hit = store.load_or_build(
                Path(book_path_str) if is_pdf else t["text"],
                book_id=t["book_id"],
                title=t["book_name"],
                indexer=indexer,
                is_raw_text=not is_pdf,
            )
            mode = t["mode"]
            meta = t.get("probe_meta") or {}
            tgt = 250 if mode == "generic_seq" else t.get("target_words")

            if mode in ("sequential", "generic_seq"):
                mode_res = seq_engine.summarize(
                    book_index,
                    target_words=tgt,
                    custom_request=t["request_text"],
                    index_cache_hit=cache_hit,
                )
            elif mode == "intro":
                mode_res = intro_engine.summarize(
                    book_index,
                    target_words=tgt or 210,
                    index_cache_hit=cache_hit,
                )
            elif mode in ("aspect", "aspect_auto", "aspect_custom"):
                aspects = meta.get("custom_aspects") if mode != "aspect_auto" else None
                mode_res = aspect_engine.summarize(
                    book_index,
                    bm25_index,
                    custom_aspects=aspects,
                    target_words=tgt,
                    index_cache_hit=cache_hit,
                )
            elif mode == "query":
                mode_res = query_engine.summarize(
                    book_index,
                    bm25_index,
                    query=meta.get("question") or t["request_text"],
                    index_cache_hit=cache_hit,
                )
            else:
                raise ValueError(f"Unsupported mode: {mode}")

            lat = round(time.perf_counter() - t0, 3)
            summary = mode_res.summary
            call_logs = mode_res.call_logs
            m = compute_text_metrics(
                summary=summary,
                source_text=t["text"],
                request_text=t["request_text"],
                think_utils=think_utils,
                raw_output=summary,
                split=t["split"],
                mode=mode,
                toc_headings=t["toc_headings"],
                target_words=tgt or mode_res.target_words,
                probe_meta=meta,
                genre=t.get("genre") or mode_res.genre,
                page_count=t.get("page_count"),
            )
            usage_agg = summarize_call_logs(call_logs)
            rec = {
                "sample_uid": uid,
                "system": sys_name,
                "model": resolved_model,
                "split": t["split"],
                "mode": mode,
                "book_id": t["book_id"],
                "book": t["book_name"],
                "probe_id": t["probe_id"],
                "bucket": t["bucket"],
                "in_words": t["in_words"],
                "est_tokens": t["est_tokens"],
                "status": "ok" if summary.strip() else "error",
                "error": None if summary.strip() else "Empty summary returned",
                "error_type": None if summary.strip() else "empty_output",
                "latency_s": lat,
                "sec_per_10k_tokens": round(lat / max(0.05, t["est_tokens"] / 10000.0), 3),
                "v3_status_code": mode_res.status_code,
                "v3_route": mode_res.route,
                "v3_think_policy": cfg.think_policy,
                "v3_cache_version": cfg.cache_version,
                "v3_index_cache_hit": mode_res.index_cache_hit,
                "v3_l1_cache_hit": mode_res.l1_cache_hit,
                "long_doc_used": mode_res.route not in ("fast_path_single_shot", "fiction_data_diet", "nonfiction_toc_lead"),
                **usage_agg,
                **m,
            }
            _save_trace_and_summary(
                out_dir,
                sys_name,
                t,
                summary,
                summary,
                rec,
                call_logs,
                extra_trace={
                    "v3_metadata": mode_res.metadata,
                    "v3_citations": mode_res.citations,
                    "v3_verification": mode_res.verification,
                },
            )
        except Exception as e:
            lat = round(time.perf_counter() - t0, 3)
            err_str = str(e)[:400]
            rec = {
                "sample_uid": uid,
                "system": sys_name,
                "model": resolved_model,
                "split": t["split"],
                "mode": t["mode"],
                "book_id": t["book_id"],
                "book": t["book_name"],
                "probe_id": t["probe_id"],
                "bucket": t["bucket"],
                "in_words": t["in_words"],
                "est_tokens": t["est_tokens"],
                "status": "error",
                "error": err_str,
                "error_type": classify_error(err_str),
                "latency_s": lat,
            }
            _save_trace_and_summary(out_dir, sys_name, t, "", "", rec, [])

        records.append(rec)
        record_writer(rec)
        print(
            f"  [{sys_name}] {task_idx}/{len(tasks)} {t['split']}/{t['mode']}/{t['book_id']} -> {rec['status']} ({rec.get('latency_s')}s)",
            flush=True,
        )
    return records


def _load_existing_records(results_path: Path, skip_errors: bool = False) -> tuple[dict[str, dict[str, Any]], set[str]]:
    if not results_path.exists():
        return {}, set()
    # A terminated write may leave a partial final JSONL record. Remove only
    # that trailing fragment before appending resumed results.
    with results_path.open('rb+') as stream:
        data = stream.read()
        if data and not data.endswith(b'\n'):
            last_line_start = data.rfind(b'\n') + 1
            try:
                json.loads(data[last_line_start:])
            except (ValueError, UnicodeDecodeError):
                stream.truncate(last_line_start)
            else:
                stream.seek(0, 2)
                stream.write(b'\n')
    by_uid: dict[str, dict[str, Any]] = {}
    for line in results_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        uid = r.get("sample_uid") or make_sample_uid(
            r.get("system", ""), r.get("split", "SAFE"), r.get("mode", "generic_seq"),
            r.get("book_id") or Path(r.get("book", "")).stem, r.get("probe_id", ""),
        )
        r["sample_uid"] = uid
        by_uid[uid] = r
    done = set()
    for uid, record in by_uid.items():
        status = record.get('status')
        if status == 'ok' and record.get('non_empty') is not False:
            # Current-format records must retain a readable, non-empty trace.
            # Older records can lack the non_empty field and remain resumable.
            if 'non_empty' in record:
                trace = results_path.parent / 'artifacts' / 'traces' / f'{uid}.json'
                try:
                    saved_summary = json.loads(trace.read_text(encoding='utf-8')).get('clean_summary')
                except (OSError, ValueError):
                    continue
                if not isinstance(saved_summary, str) or not saved_summary.strip():
                    continue
            done.add(uid)
        elif (status == 'skipped' and record.get('error_type') != 'missing_deps') or (skip_errors and status == 'error'):
            done.add(uid)
        elif (status == 'error' and record.get('error_type') == 'context_overflow'
              and record.get('system', '').startswith('anhha_think:')):
            done.add(uid)
    return by_uid, done


def _git_head() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, default=None, help="Pre-built manifest.json; auto-built if omitted")
    ap.add_argument("--safe-dir", type=Path, default=DEFAULT_SAFE_DIR, help="Directory containing SAFE .txt books (server data)")
    ap.add_argument("--safe-zip", type=Path, default=None, help="Debug-only: SAFE sample zip (used only if --safe-dir does not exist)")
    ap.add_argument("--controversial-dir", type=Path, default=DEFAULT_CONTROVERSIAL_DIR, help="CONSTROVERSIAL .txt books (skipped if dir missing)")
    ap.add_argument("--pdf-dir", type=Path, default=None, help="Optional PDF/OCR test books directory")
    ap.add_argument("--unsafe-dir", type=Path, default=None, help="Optional UNSAFE .txt books")
    ap.add_argument("--probes-json", type=Path, default=None, help="Optional Mode 1/3/4 probe definitions")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "benchmarks" / "safe_baselines" / "results" / "latest")
    ap.add_argument("--limit", type=int, default=30, help="SAFE sample size (0 = all)")
    ap.add_argument("--controversial-limit", type=int, default=10)
    ap.add_argument("--pdf-limit", type=int, default=8)
    ap.add_argument("--unsafe-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--modes", default="generic_seq", help="Comma-separated: generic_seq,sequential,intro,aspect_auto,aspect_custom,query (or all)")
    ap.add_argument("--request", default="tóm tắt nội dung chính khoảng 250 từ")
    ap.add_argument("--systems", default="summ_infer,anhha_think,anhha_acc,anhha_long_sum")
    ap.add_argument("--summ-infer-dir", type=Path, default=DEFAULT_SUMM_INFER_DIR, help="Extracted summ_infer code (contains summ_agent/)")
    ap.add_argument("--anhha-dir", type=Path, default=DEFAULT_ANHHA_DIR, help="Extracted textsum_anhHa code (contains src/textsum)")
    ap.add_argument("--summ-infer-server", default=None)
    ap.add_argument("--summ-infer-model", default="auto", help="Model ID or 'auto' to query /v1/models")
    ap.add_argument("--summ-infer-config", type=Path, default=None)
    ap.add_argument("--summ-infer-sizes", default="4b,8b")
    ap.add_argument("--summ-infer-max-syl", type=int, default=6000)
    ap.add_argument("--summ-infer-no-verify", action="store_true")
    ap.add_argument("--decider-url", default=None, help="System One URL for summ_infer_decider and booksum_v3 (default: models.json or http://localhost:8300)")
    ap.add_argument("--decider-threshold", type=float, default=None, help="Override decider.faithful_threshold for summ_infer_decider")
    ap.add_argument("--v3-dense-mode", choices=["off", "rescue", "rrf"], default="rrf", help="Dense retrieval mode for booksum_v3")
    ap.add_argument("--v3-max-tokens", type=int, default=None, help="Override --max-tokens for booksum_v3 only (keeps baselines apples-to-apples)")
    ap.add_argument("--v3-fast-path-max-tokens", type=int, default=22000, help="Fast-path single-shot token limit for booksum_v3")
    ap.add_argument("--v3-synth-server", default=None, help="Optional Hybrid 90/10 synthesis / cascade 14B server")
    ap.add_argument("--v3-synth-model", default="auto", help="Model ID for --v3-synth-server or 'auto' to query /v1/models")
    ap.add_argument("--v3-decider-mode", choices=["off", "selective"], default="selective", help="System One mode for booksum_v3")
    ap.add_argument("--v3-decider-cascade", action="store_true", help="Enable v4.3 Decider-Gated 8B -> 14B cascade (requires --v3-synth-server and active Decider)")
    ap.add_argument("--v3-decider-cascade-accept", type=float, default=3.8, help="Accept threshold for jev-8b-r2 core_mean/faithfulness in Decider-Gated cascade")
    ap.add_argument("--v3-decider-cascade-direct-mode3", action="store_true", help="Route Mode 3 directly to synth_server when cascade is enabled (skips wasted 8B draft)")
    ap.add_argument("--v3-entity-guard-mode", choices=["off", "hint_only", "strict_exact"], default="strict_exact", help="Mode 4 entity guard mode")
    ap.add_argument("--v3-ocr-executable", default=None, help="Optional OCR executable (e.g. marker_single) for booksum_v3")
    ap.add_argument("--v3-think-policy", default="baseline", help="Per-stage think ablation preset (baseline/A0, A1_all_off_clean, M2_S1_l1_off, ...)")
    ap.add_argument("--v3-think-overrides", default="", help="Optional JSON dict overriding stage_group -> full|lite|off_clean|off_raw|escalate")
    ap.add_argument("--v3-cache-version", default="", help="Optional explicit cache_version for L1 cache isolation")
    ap.add_argument("--v3-no-l1-cache", action="store_true", help="Disable L1 cache read/write for isolated ablation runs")
    ap.add_argument("--summ-agent-server", default=None, help="OpenAI-compatible endpoint serving summ-8b-agent")
    ap.add_argument("--summ-agent-model", default="auto", help="Agent model ID or 'auto' to query /v1/models")
    ap.add_argument("--anhha-server", default=None)
    ap.add_argument("--anhha-model", default="auto", help="Model ID or 'auto' to query /v1/models")
    ap.add_argument("--truncate-max-words", type=int, default=12000, help="Max words for truncate_ss Head+Tail baseline")
    ap.add_argument("--v3-max-concurrency", type=int, default=8, help="Concurrent LLM workers for booksum_v3")
    ap.add_argument("--v3-no-verify-conclusion", action="store_true", help="Disable Stage 4 binary conclusion check for booksum_v3")
    ap.add_argument("--bge-m3-path", default=None)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--chunk-words", type=int, default=1000)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--resume", action="store_true", help="Skip already OK/skipped UIDs and keep previous records")
    ap.add_argument("--resume-skip-errors", action="store_true", help="With --resume, also skip prior error UIDs")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": _git_head(),
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
    }
    meta_path = args.out_dir / "run_meta.json"
    meta_tmp = meta_path.with_suffix('.json.tmp')
    meta_tmp.write_text(json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    meta_tmp.replace(meta_path)

    manifest_path = args.manifest or (args.out_dir / "manifest.json")
    if args.manifest and args.manifest.exists():
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if args.probes_json and args.probes_json.exists():
            _tag_roles(manifest["books"], json.loads(args.probes_json.read_text(encoding="utf-8")))
        manifest_tmp = args.out_dir / "manifest.json.tmp"
        manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        manifest_tmp.replace(args.out_dir / "manifest.json")
    elif args.resume and (args.out_dir / "manifest.json").exists():
        manifest = json.loads((args.out_dir / "manifest.json").read_text(encoding="utf-8"))
        if args.probes_json and args.probes_json.exists():
            _tag_roles(manifest["books"], json.loads(args.probes_json.read_text(encoding="utf-8")))
            manifest_tmp = args.out_dir / "manifest.json.tmp"
            manifest_tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            manifest_tmp.replace(args.out_dir / "manifest.json")
    else:
        manifest = build_manifest(
            out_dir=args.out_dir,
            safe_dir=args.safe_dir,
            safe_zip=args.safe_zip,
            controversial_dir=args.controversial_dir,
            unsafe_dir=args.unsafe_dir,
            safe_limit=args.limit,
            controversial_limit=args.controversial_limit,
            unsafe_limit=args.unsafe_limit,
            seed=args.seed,
            probes_json=args.probes_json,
            pdf_dir=args.pdf_dir,
            pdf_limit=args.pdf_limit,
        )

    modes = ["sequential", "intro", "aspect_auto", "aspect_custom", "query"] if args.modes.strip() == "all" else [
        m.strip() for m in args.modes.split(",") if m.strip()
    ]
    tasks = _build_tasks(manifest, modes, args.request)
    print(f"Manifest: {manifest['total_books']} books | Splits: {manifest['split_counts']} | Expanded tasks: {len(tasks)}")

    results_path = args.out_dir / "results.jsonl"
    existing_by_uid, done_keys = (
        _load_existing_records(results_path, skip_errors=args.resume_skip_errors) if args.resume else ({}, set())
    )
    if args.resume and done_keys:
        print(f"Resuming: skipping {len(done_keys)} completed samples.")

    work_dir = Path(tempfile.mkdtemp(prefix="safe_eval_"))
    try:
        summ_infer_dir = args.summ_infer_dir.resolve()
        anhha_dir = args.anhha_dir.resolve()
        if not (summ_infer_dir / "summ_agent").is_dir():
            sys.exit(f"summ_infer code not found: {summ_infer_dir}/summ_agent")
        if not (anhha_dir / "src" / "textsum").is_dir():
            sys.exit(f"textsum_anhHa code not found: {anhha_dir}/src/textsum")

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

        requested = [s.strip() for s in args.systems.split(",") if s.strip()]
        need_summ = any(s in requested for s in ("summ_infer", "summ_infer_decider", "booksum_v3")) and bool(args.summ_infer_server)
        need_anhha = any(s in requested for s in ("anhha_think", "anhha_acc", "anhha_long_sum", "truncate_ss")) and bool(args.anhha_server)
        need_agent = any(s in requested for s in ("summ_agent", "booksum_v3")) and bool(args.summ_agent_server)

        summ_infer_model = (
            _resolve_served_model(args.summ_infer_server, args.summ_infer_model)
            if need_summ
            else (args.summ_infer_model if args.summ_infer_model != "auto" else None)
        )
        anhha_model = (
            _resolve_served_model(args.anhha_server, args.anhha_model)
            if need_anhha
            else (args.anhha_model if args.anhha_model != "auto" else "Qwen3-8B-VT")
        ) or "Qwen3-8B-VT"
        summ_agent_model = (
            _resolve_served_model(args.summ_agent_server, args.summ_agent_model)
            if need_agent
            else (args.summ_agent_model if args.summ_agent_model != "auto" else None)
        )
        v3_synth_model = (
            _resolve_served_model(args.v3_synth_server, args.v3_synth_model)
            if ("booksum_v3" in requested and args.v3_synth_server)
            else (args.v3_synth_model if args.v3_synth_model != "auto" else None)
        )
        if args.v3_decider_cascade and "booksum_v3" in requested:
            if not args.v3_synth_server:
                raise SystemExit("--v3-decider-cascade requires --v3-synth-server (e.g. http://localhost:8114)")
            if args.v3_decider_mode == "off":
                raise SystemExit("--v3-decider-cascade cannot be combined with --v3-decider-mode off")
            if not (args.decider_url or os.getenv("SUMM_DECIDER_URL")):
                raise SystemExit("--v3-decider-cascade requires --decider-url or SUMM_DECIDER_URL")

        stream_mode = "a" if args.resume else "w"
        with results_path.open(stream_mode, encoding="utf-8") as stream_f:

            def write_rec(rec: dict[str, Any]) -> None:
                existing_by_uid[rec["sample_uid"]] = rec
                stream_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stream_f.flush()

            if "summ_infer" in requested and (args.summ_infer_server or args.summ_infer_config):
                print("Running summ_infer (without decider)...")
                run_summ_infer(
                    tasks=tasks,
                    summ_infer_dir=summ_infer_dir,
                    server=args.summ_infer_server,
                    model=summ_infer_model,
                    config_path=args.summ_infer_config,
                    sizes=[s.strip() for s in args.summ_infer_sizes.split(",") if s.strip()],
                    max_syl=args.summ_infer_max_syl,
                    no_verify=args.summ_infer_no_verify,
                    out_dir=args.out_dir,
                    think_utils=think_utils,
                    done_keys=done_keys,
                    record_writer=write_rec,
                    use_decider=False,
                    system_prefix="summ_infer",
                )

            if "summ_infer_decider" in requested and (args.summ_infer_server or args.summ_infer_config):
                print("Running summ_infer_decider (with System One)...")
                run_summ_infer(
                    tasks=tasks,
                    summ_infer_dir=summ_infer_dir,
                    server=args.summ_infer_server,
                    model=summ_infer_model,
                    config_path=args.summ_infer_config,
                    sizes=[s.strip() for s in args.summ_infer_sizes.split(",") if s.strip()],
                    max_syl=args.summ_infer_max_syl,
                    no_verify=args.summ_infer_no_verify,
                    out_dir=args.out_dir,
                    think_utils=think_utils,
                    done_keys=done_keys,
                    record_writer=write_rec,
                    use_decider=True,
                    decider_url=args.decider_url,
                    decider_threshold=args.decider_threshold,
                    system_prefix="summ_infer_decider",
                )

            if "anhha_think" in requested and args.anhha_server:
                print("Running anhha_think...")
                run_anhha_think(
                    tasks=tasks,
                    anhha_dir=anhha_dir,
                    server=args.anhha_server,
                    model=anhha_model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    enable_thinking=args.enable_thinking,
                    timeout=args.timeout,
                    out_dir=args.out_dir,
                    think_utils=think_utils,
                    done_keys=done_keys,
                    record_writer=write_rec,
                )

            if "anhha_acc" in requested and args.anhha_server:
                print("Running anhha_acc...")
                run_anhha_acc(
                    tasks=tasks,
                    anhha_dir=anhha_dir,
                    server=args.anhha_server,
                    model=anhha_model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    enable_thinking=args.enable_thinking,
                    timeout=args.timeout,
                    chunk_words=args.chunk_words,
                    out_dir=args.out_dir,
                    think_utils=think_utils,
                    done_keys=done_keys,
                    record_writer=write_rec,
                )

            if "anhha_long_sum" in requested and args.anhha_server:
                print("Running anhha_long_sum...")
                run_anhha_long_sum(
                    tasks=tasks,
                    anhha_dir=anhha_dir,
                    server=args.anhha_server,
                    model=anhha_model,
                    bge_m3_path=args.bge_m3_path,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    timeout=args.timeout,
                    out_dir=args.out_dir,
                    think_utils=think_utils,
                    done_keys=done_keys,
                    record_writer=write_rec,
                )

            if "summ_agent" in requested and args.summ_agent_server:
                print("Running summ_agent...")
                run_summ_agent(
                    tasks=tasks,
                    summ_infer_dir=summ_infer_dir,
                    server=args.summ_agent_server,
                    model=summ_agent_model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    enable_thinking=args.enable_thinking,
                    out_dir=args.out_dir,
                    think_utils=think_utils,
                    done_keys=done_keys,
                    record_writer=write_rec,
                )

            if "booksum_v3" in requested and args.summ_infer_server:
                print("Running booksum_v3...")
                run_booksum_v3(
                    tasks=tasks,
                    server=args.summ_infer_server,
                    model=summ_infer_model,
                    max_tokens=(args.v3_max_tokens or args.max_tokens),
                    temperature=args.temperature,
                    enable_thinking=args.enable_thinking,
                    timeout=args.timeout,
                    max_concurrency=args.v3_max_concurrency,
                    out_dir=args.out_dir,
                    think_utils=think_utils,
                    done_keys=done_keys,
                    record_writer=write_rec,
                    verify_conclusion=not args.v3_no_verify_conclusion,
                    agent_server=args.summ_agent_server,
                    agent_model=summ_agent_model,
                    bge_model_path=args.bge_m3_path,
                    decider_url=args.decider_url,
                    dense_mode=args.v3_dense_mode,
                    decider_mode=args.v3_decider_mode,
                    entity_guard_mode=args.v3_entity_guard_mode,
                    ocr_executable=args.v3_ocr_executable,
                    think_policy=args.v3_think_policy,
                    think_stage_overrides=(json.loads(args.v3_think_overrides) if args.v3_think_overrides.strip() else None),
                    cache_version=args.v3_cache_version,
                    no_l1_cache=args.v3_no_l1_cache,
                    fast_path_max_tokens=args.v3_fast_path_max_tokens,
                    synth_server=args.v3_synth_server,
                    synth_model=v3_synth_model,
                    decider_cascade_enabled=args.v3_decider_cascade,
                    decider_cascade_accept=args.v3_decider_cascade_accept,
                    decider_cascade_direct_mode3=args.v3_decider_cascade_direct_mode3,
                )

            if "truncate_ss" in requested and args.anhha_server:
                print("Running truncate_ss...")
                run_truncate_single_shot(
                    tasks=tasks,
                    anhha_dir=anhha_dir,
                    server=args.anhha_server,
                    model=anhha_model,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    enable_thinking=args.enable_thinking,
                    timeout=args.timeout,
                    truncate_max_words=args.truncate_max_words,
                    out_dir=args.out_dir,
                    think_utils=think_utils,
                    done_keys=done_keys,
                    record_writer=write_rec,
                )

        # Deduplicate results.jsonl so resumed runs keep only the latest record per sample_uid.
        final_records = list(existing_by_uid.values())
        temp_results_path = results_path.with_suffix('.jsonl.tmp')
        with temp_results_path.open("w", encoding="utf-8") as f:
            for r in final_records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        temp_results_path.replace(results_path)

        report = aggregate_report(final_records)
        (args.out_dir / "summary_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_markdown_report(report, args.out_dir / "summary_report.md")
        print(f"\nSaved {len(final_records)} deduplicated records + immutable traces to {args.out_dir}")
        print((args.out_dir / "summary_report.md").read_text(encoding="utf-8"))
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
