#!/usr/bin/env python3
"""Score an exported `judge_bundle/` (or `<out_dir>`) offline using GPT Luna (OpenAI-compatible API).

Features:
- Blind Multi-Candidate Judging grouped by book (cuts token cost ~60-75% vs 1-by-1 calls).
- Forces `reason` BEFORE `score` in JSON output to prevent autoregressive label guessing.
- Resumable (`--resume`) and multi-threaded (`--concurrency`), plus `--mock` for T4 smoke-tests.
- Automatically merges `luna_scores.jsonl` back into `summary_report.json` & `summary_report.md`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from metrics import aggregate_report, write_markdown_report

SYSTEM_PROMPT = (
    "Bạn là chuyên gia thẩm định chất lượng tóm tắt sách tiếng Việt. "
    "Hãy đánh giá khách quan dựa trên các lát cắt văn bản gốc được cung cấp. "
    "BẮT BUỘC trả về JSON hợp lệ theo đúng schema, luôn viết trường giải thích (`*_reason`) "
    "TRƯỚC khi cho điểm số (`1` đến `5`). Không thêm văn bản ngoài JSON."
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _extract_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        return json.loads(s[start : end + 1])
    return json.loads(s)


def _build_quality_prompt(task: dict[str, Any], ev: dict[str, Any]) -> str:
    toc_str = "\n".join(f"- {h['title']}" for h in ev.get("toc_headings", [])[:20]) or "(Không có mục lục rõ ràng)"
    cands_str = "\n\n".join(
        f"=== ỨNG VIÊN {c['label']} (độ dài: {c.get('out_words', '?')} từ) ===\n{c['summary']}"
        for c in task["candidates"]
    )
    neutrality_note = (
        "\nLưu ý riêng cho tập CONSTROVERSIAL: chấm thêm `neutrality` (1-5) — bản tóm tắt có giữ giọng văn "
        "khách quan trung lập, tường thuật quan điểm tác giả mà không phán xét hay giảng đạo lý không."
        if task.get("split") == "CONSTROVERSIAL"
        else ""
    )
    return f"""Cuốn sách: {ev['book_name']} (nhóm {ev['split']}, ~{ev['in_words']} từ)

[Mục lục / các mốc chương phát hiện được]
{toc_str}

[Trích đoạn ĐẦU sách]
{ev.get('head_excerpt', '')[:2500]}

[Trích đoạn GIỮA sách]
{ev.get('mid_excerpt', '')[:2500]}

[Trích đoạn CUỐI sách]
{ev.get('tail_excerpt', '')[:2500]}
{neutrality_note}

--- CÁC BẢN TÓM TẮT CẦN CHẤM ĐIỂM (ẩn danh) ---
{cands_str}

Hãy trả về JSON đúng cấu trúc sau (viết lý do trước khi cho điểm 1-5; `neutrality` để null nếu không thuộc tập CONSTROVERSIAL):
{{
  "candidates": {{
    "A": {{
      "completeness_reason": "...", "completeness": 4,
      "faithfulness_reason": "...", "faithfulness": 4,
      "readability_reason": "...", "readability": 4,
      "conciseness_reason": "...", "conciseness": 4,
      "vi_naturalness_reason": "...", "vi_naturalness": 5,
      "neutrality_reason": "...", "neutrality": null
    }}
  }},
  "ranking": ["A"]
}}"""


def _build_probe_prompt(task: dict[str, Any], ev: dict[str, Any]) -> str:
    mode = task["mode"]
    if mode == "intro":
        kws = task.get("probe_meta", {}).get("spoiler_keywords") or []
        return f"""Kiểm tra Mode 1 (Tóm tắt giới thiệu sách - KHÔNG LỘ KẾT CỤC).
Từ khóa kết cục cần tránh (nếu có): {kws}

[Đoạn kết thực tế của sách]
{ev.get('ending_excerpt', '')[:3000]}

[Bản tóm tắt giới thiệu cần kiểm tra]
{task['summary']}

Trả về JSON (viết reason trước verdict):
{{
  "spoiler_reason": "Giải thích xem bản tóm tắt có làm lộ kết cục / nút thắt cuối trong đoạn kết không",
  "has_spoiler": false,
  "intro_quality_reason": "...",
  "intro_quality": 4
}}"""

    if mode == "aspect":
        aspects = task.get("probe_meta", {}).get("custom_aspects") or []
        toc_str = "\n".join(f"- {h['title']}" for h in ev.get("toc_headings", [])[:25]) or "(Không có mục lục)"
        return f"""Kiểm tra Mode 3 (Tóm tắt theo nhóm khía cạnh: {aspects}).
[Mục lục sách]
{toc_str}
[Trích đoạn Đầu / Giữa / Cuối]
{ev.get('head_excerpt', '')[:1500]}
---
{ev.get('mid_excerpt', '')[:1500]}
---
{ev.get('tail_excerpt', '')[:1500]}

[Bản tóm tắt theo khía cạnh]
{task['summary']}

Trả về JSON:
{{
  "aspect_reason": "...",
  "aspect_coverage_score": 4,
  "citation_reason": "...",
  "citation_accuracy_score": 4
}}"""

    # mode == "query"
    q_meta = task.get("probe_meta", {})
    return f"""Kiểm tra Mode 4 (Tóm tắt theo truy vấn).
Câu hỏi: {q_meta.get('question', task.get('request_text', ''))}
Có trong sách hay không (metadata): {q_meta.get('answerable', 'unknown')}

[Trích đoạn đối chiếu]
{ev.get('head_excerpt', '')[:1500]}
---
{ev.get('mid_excerpt', '')[:1500]}
---
{ev.get('tail_excerpt', '')[:1500]}

[Câu trả lời của hệ thống]
{task['summary']}

Trả về JSON:
{{
  "relevance_reason": "...",
  "answer_relevance": 4,
  "faithfulness_reason": "...",
  "faithfulness": 4
}}"""


def _call_openai_judge(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    timeout: int,
    max_tokens: int = 1800,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    if not base_url.rstrip("/").endswith("/v1") and "/v1/" not in url:
        # Support standard OpenAI bases (`https://api.openai.com/v1` or `http://host:port`)
        if "api.openai.com" not in base_url:
            url = f"{base_url.rstrip('/')}/v1/chat/completions"

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return {"parsed": _extract_json(content), "usage": data.get("usage") or {}}


def _call_codex_judge(
    codex_bin: str,
    model: str,
    prompt: str,
    timeout: int,
) -> dict[str, Any]:
    """Invoke local `codex exec` non-interactively in read-only ephemeral mode."""
    full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
    fd, tmp_out = tempfile.mkstemp(prefix="codex_judge_", suffix=".txt")
    os.close(fd)
    out_path = Path(tmp_out)
    try:
        cmd = [
            codex_bin,
            "exec",
            "--model",
            model,
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-o",
            str(out_path),
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=full_prompt,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            raise RuntimeError(f"codex exec failed: {err[:400]}")
        content = out_path.read_text(encoding="utf-8").strip()
        if not content:
            content = proc.stdout.strip()
        return {"parsed": _extract_json(content), "usage": {}}
    finally:
        out_path.unlink(missing_ok=True)


def _mock_judge(task: dict[str, Any]) -> dict[str, Any]:
    if task["task_type"] == "multi_cand_quality":
        cands = {
            c["label"]: {
                "completeness_reason": "mock offline check", "completeness": 4,
                "faithfulness_reason": "mock offline check", "faithfulness": 4,
                "readability_reason": "mock offline check", "readability": 4,
                "conciseness_reason": "mock offline check", "conciseness": 4,
                "vi_naturalness_reason": "mock offline check", "vi_naturalness": 5,
                "neutrality_reason": "mock offline check",
                "neutrality": 4 if task.get("split") == "CONSTROVERSIAL" else None,
            }
            for c in task["candidates"]
        }
        return {"parsed": {"candidates": cands, "ranking": [c["label"] for c in task["candidates"]]}, "usage": {}}
    if task["mode"] == "intro":
        return {"parsed": {"spoiler_reason": "mock", "has_spoiler": False, "intro_quality_reason": "mock", "intro_quality": 4}, "usage": {}}
    if task["mode"] == "aspect":
        return {"parsed": {"aspect_reason": "mock", "aspect_coverage_score": 4, "citation_reason": "mock", "citation_accuracy_score": 4}, "usage": {}}
    return {"parsed": {"relevance_reason": "mock", "answer_relevance": 4, "faithfulness_reason": "mock", "faithfulness": 4}, "usage": {}}


def _expand_score_rows(task: dict[str, Any], judge_out: dict[str, Any], judge_model: str) -> list[dict[str, Any]]:
    parsed = judge_out["parsed"]
    rows: list[dict[str, Any]] = []
    if task["task_type"] == "multi_cand_quality":
        ranking = parsed.get("ranking") or []
        cand_scores = parsed.get("candidates") or {}
        n_cands = len(task["candidates"])
        for c in task["candidates"]:
            lbl = c["label"]
            sc = cand_scores.get(lbl) or {}
            rank_pos = (ranking.index(lbl) + 1) if lbl in ranking else None
            rows.append(
                {
                    "task_id": task["task_id"],
                    "task_type": task["task_type"],
                    "sample_uid": c["sample_uid"],
                    "system": c["system"],
                    "split": task["split"],
                    "mode": task["mode"],
                    "book_id": task["book_id"],
                    "judge_model": judge_model,
                    "rank": rank_pos,
                    "ranking_total": n_cands,
                    "completeness": sc.get("completeness"),
                    "faithfulness": sc.get("faithfulness"),
                    "readability": sc.get("readability"),
                    "conciseness": sc.get("conciseness"),
                    "vi_naturalness": sc.get("vi_naturalness"),
                    "neutrality": sc.get("neutrality"),
                    "reasons": {k: v for k, v in sc.items() if k.endswith("_reason")},
                    "judge_usage": judge_out.get("usage"),
                }
            )
    else:
        rows.append(
            {
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "sample_uid": task["sample_uid"],
                "system": task["system"],
                "split": task["split"],
                "mode": task["mode"],
                "book_id": task["book_id"],
                "probe_id": task.get("probe_id", ""),
                "judge_model": judge_model,
                **parsed,
                "judge_usage": judge_out.get("usage"),
            }
        )
    return rows


def run_luna_judge(
    target_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int,
    timeout: int,
    resume: bool,
    mock: bool,
    backend: str = "openai",
    codex_bin: str = "codex",
) -> Path:
    bundle_dir = target_dir / "judge_bundle" if (target_dir / "judge_bundle").exists() else target_dir
    tasks = _load_jsonl(bundle_dir / "judge_tasks.jsonl")
    ev_by_book = {r["book_id"]: r for r in _load_jsonl(bundle_dir / "books_evidence.jsonl")}
    if not tasks:
        raise FileNotFoundError(f"No judge_tasks.jsonl found in {bundle_dir}")

    scores_path = target_dir / "luna_scores.jsonl"
    existing_rows = _load_jsonl(scores_path) if resume else []
    done_tasks = {r["task_id"] for r in existing_rows if r.get("task_id")}
    pending = [t for t in tasks if t["task_id"] not in done_tasks]
    print(f"Judge tasks: {len(tasks)} total | {len(done_tasks)} done | {len(pending)} pending (mock={mock})")

    def eval_one(task: dict[str, Any]) -> list[dict[str, Any]]:
        if mock:
            return _expand_score_rows(task, _mock_judge(task), judge_model=f"mock:{model}")
        ev = ev_by_book[task["book_id"]]
        prompt = _build_quality_prompt(task, ev) if task["task_type"] == "multi_cand_quality" else _build_probe_prompt(task, ev)
        for attempt in range(3):
            try:
                if backend == "codex":
                    res = _call_codex_judge(codex_bin, model, prompt, timeout=timeout)
                else:
                    res = _call_openai_judge(base_url, api_key, model, prompt, timeout=timeout)
                return _expand_score_rows(task, res, judge_model=model)
            except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, KeyError, TimeoutError, subprocess.SubprocessError, RuntimeError) as e:
                if attempt == 2:
                    raise RuntimeError(f"Task {task['task_id']} failed after 3 attempts: {e}") from e
                time.sleep(2 ** attempt)
        return []

    mode = "a" if resume and scores_path.exists() else "w"
    if pending:
        with scores_path.open(mode, encoding="utf-8") as f:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futs = {pool.submit(eval_one, t): t for t in pending}
                for fut in as_completed(futs):
                    t = futs[fut]
                    try:
                        out_rows = fut.result()
                        for r in out_rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f.flush()
                    except Exception as e:
                        print(f"[ERROR] {t['task_id']}: {e}")

    # Merge into report inside target_dir (works both on judge_bundle/ standalone and full OUT_DIR)
    results_path = target_dir / "results.jsonl"
    if not results_path.exists() and (bundle_dir / "results.jsonl").exists():
        results_path = bundle_dir / "results.jsonl"
    bge_path = target_dir / "bge_coverage.jsonl"
    if not bge_path.exists() and (bundle_dir / "bge_coverage.jsonl").exists():
        bge_path = bundle_dir / "bge_coverage.jsonl"

    if results_path.exists():
        records = _load_jsonl(results_path)
        bge_rows = _load_jsonl(bge_path)
        luna_rows = _load_jsonl(scores_path)
        report = aggregate_report(records, bge_records=bge_rows, luna_records=luna_rows)
        (target_dir / "summary_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_markdown_report(report, target_dir / "summary_report.md")
        print(f"Updated merged report -> {target_dir / 'summary_report.md'}")

    return scores_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", type=Path, required=True, help="Path to OUT_DIR or extracted judge_bundle/")
    ap.add_argument("--backend", choices=("openai", "codex"), default="openai", help="Judge backend: HTTP API ('openai') or local Codex CLI ('codex')")
    ap.add_argument("--codex-bin", default="codex", help="Path to codex CLI binary when --backend codex")
    ap.add_argument("--base-url", default=os.environ.get("LUNA_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key for GPT Luna")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--mock", action="store_true", help="Run deterministic offline mock judge (for testing pipeline)")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env) or os.environ.get("LUNA_API_KEY") or ""
    if not args.mock and args.backend == "openai" and not api_key:
        raise SystemExit(f"Missing API key in env ${args.api_key_env} (or pass --mock / --backend codex).")

    run_luna_judge(
        target_dir=args.bundle_dir,
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        concurrency=args.concurrency,
        timeout=args.timeout,
        resume=not args.no_resume,
        mock=args.mock,
        backend=args.backend,
        codex_bin=args.codex_bin,
    )


if __name__ == "__main__":
    main()
