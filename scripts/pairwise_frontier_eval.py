#!/usr/bin/env python3
"""Blinded, position-swapped, length-controlled Pairwise Frontier Evaluator (BookSum v4.0 vs DeepSeek / gpt-6-luna).

Works cleanly with or without `.git/` (B200 compliant).
Supports two reference backends:
  - `--ref-backend codex --ref-model gpt-6-luna` (default local reference)
  - `--ref-backend openai --ref-url http://... --ref-model deepseek-...` (B200/API DeepSeek reference)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _extract_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    st = s.find("{")
    ed = s.rfind("}")
    if st >= 0 and ed > st:
        return json.loads(s[st : ed + 1])
    return json.loads(s)


def _call_codex(prompt: str, model: str = "gpt-6-luna", timeout: int = 240) -> str:
    with tempfile.NamedTemporaryFile("r+", suffix=".txt", delete=False) as tf:
        out_path = Path(tf.name)
    try:
        cmd = [
            "codex",
            "exec",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "--ephemeral",
            "-m",
            model,
            "-o",
            str(out_path),
            "-",
        ]
        proc = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=timeout, check=False)
        ans = out_path.read_text(encoding="utf-8").strip() if out_path.exists() else ""
        if not ans:
            raise RuntimeError(f"codex returned empty output (rc={proc.returncode}): {proc.stderr[:300]}")
        return ans
    finally:
        out_path.unlink(missing_ok=True)


def _call_openai(url: str, model: str, api_key: str, prompt: str, max_tokens: int = 2048, timeout: int = 180) -> str:
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = (endpoint if endpoint.endswith("/v1") else f"{endpoint}/v1") + "/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()


def _build_ref_prompt(row: dict[str, Any], book_text: str, max_src_chars: int = 80000) -> str:
    mode = row["mode"]
    target_w = max(80, int(row.get("out_words") or 200))
    if len(book_text) > max_src_chars:
        half = max_src_chars // 2
        src = book_text[:half] + "\n\n[...]\n\n" + book_text[-half:]
    else:
        src = book_text
    lo_w = max(60, int(target_w * 0.85))
    hi_w = max(lo_w + 15, int(target_w * 1.15))
    len_rule = f"QUAN TRỌNG: Bắt buộc viết trong khoảng {lo_w}–{hi_w} từ, KHÔNG viết vượt quá {hi_w} từ!"
    if mode == "intro":
        task = (
            f"Viết bài giới thiệu 30s cho cuốn sách '{row['book_name']}' (~{target_w} từ). {len_rule} "
            "KHÔNG lộ kết cục (zero-spoiler với tiểu thuyết). Cuối bài có đúng 2 dòng '**Dành cho ai:**' và '**Không dành cho ai:**'."
        )
    elif mode == "sequential":
        task = (
            f"Tóm tắt toàn bộ nội dung cuốn sách '{row['book_name']}' theo trình tự từ đầu đến cuối (~{target_w} từ, giữ mạch văn tự nhiên, "
            f"đầy đủ nguyên lý/nhân vật/kết cục, không lặp ý, bỏ lời cảm ơn/bản quyền/mục lục thô). {len_rule}"
        )
    elif mode in ("aspect_auto", "aspect_custom"):
        aspects = row.get("custom_aspects") or []
        asp_str = f" theo đúng các khía cạnh: {', '.join(aspects)}" if aspects else " theo 4–6 trụ cột kiến thức/chủ đề lớn"
        task = (
            f"Tổng hợp sách '{row['book_name']}'{asp_str} (~{target_w} từ). {len_rule} "
            "Ghi rõ nhãn chương/phần `[Chương X]` hoặc `[Đầu sách]/[Giữa sách]/[Cuối sách]` cuối các câu dữ kiện."
        )
    else:
        q = row.get("query_text") or ""
        task = (
            f"Chỉ dựa vào nội dung cuốn sách '{row['book_name']}', trả lời câu hỏi sau (~{target_w} từ, kèm trích dẫn nguồn). {len_rule} "
            f"Nếu sách không có đủ thông tin, từ chối trung thực.\nCâu hỏi: {q}"
        )
    return f"{task}\n\n<book_source>\n{src}\n</book_source>"


def _build_pairwise_prompt(row: dict[str, Any], book_text: str, cand_a: str, cand_b: str, max_src_chars: int = 60000) -> str:
    mode = row["mode"]
    if len(book_text) > max_src_chars:
        h = max_src_chars // 2
        src = book_text[:h] + "\n\n[...]\n\n" + book_text[-h:]
    else:
        src = book_text
    extra = ""
    if mode == "query":
        extra = f"\nCâu hỏi: {row.get('query_text', '')}\nCó thể trả lời từ sách? {row.get('query_answerable')}"
    elif mode in ("aspect_auto", "aspect_custom") and row.get("custom_aspects"):
        extra = f"\nKhía cạnh yêu cầu: {', '.join(row['custom_aspects'])}"
    return f"""Bạn là trọng tài mù đánh giá chất lượng tóm tắt sách tiếng Việt.
Chế độ: {mode} | Sách: {row['book_name']} | Nhóm: {row['split']}{extra}

Hãy đối chiếu với VĂN BẢN GỐC và so sánh ỨNG VIÊN A vs ỨNG VIÊN B theo 5 tiêu chí:
1. Độ trung thực (không bịa đặt, đúng tên/năm/số liệu/vai trò).
2. Độ đầy đủ / bao phủ đúng yêu cầu chế độ (hoặc từ chối đúng nếu câu hỏi ngoài sách).
3. Độ chính xác trích dẫn (nếu chế độ aspect/query) hoặc Zero-Spoiler (nếu intro).
4. Văn phong tiếng Việt mạch lạc, tự nhiên, không lặp ý.
5. Tính khách quan trung lập (nếu nhóm CONSTROVERSIAL).

QUY TẮC: Không thiên vị bản dài hơn; chỉ dựa vào chất lượng thực tế và bám sát văn bản gốc.
Trả về JSON duy nhất:
{{"reason": "...", "winner": "A" | "B" | "TIE"}}

[VĂN BẢN GỐC]
{src}

=== ỨNG VIÊN A ===
{cand_a}

=== ỨNG VIÊN B ===
{cand_b}"""


def _bootstrap_ci(deltas: list[float], book_ids: list[str], n_boot: int = 2000, seed: int = 42) -> tuple[float, float, float]:
    """Book-clustered 95% bootstrap CI of mean (win% - loss%) in percentage points."""
    if not deltas:
        return 0.0, 0.0, 0.0
    by_book: dict[str, list[float]] = {}
    for d, b in zip(deltas, book_ids):
        by_book.setdefault(b, []).append(d)
    books = list(by_book.keys())
    rng = random.Random(seed)
    obs = sum(deltas) / len(deltas) * 100.0
    if len(books) < 2:
        return obs, obs, obs
    samples: list[float] = []
    for _ in range(n_boot):
        picked = [rng.choice(books) for _ in range(len(books))]
        vals = [v for b in picked for v in by_book[b]]
        samples.append(sum(vals) / len(vals) * 100.0)
    samples.sort()
    return obs, samples[int(0.025 * len(samples))], samples[int(0.975 * len(samples))]


def _hydrate_row(row: dict[str, Any], results_dir: Path) -> dict[str, Any] | None:
    """Hydrate a B200/T4 results.jsonl record from its trace JSON and/or summary_path."""
    if row.get("status", "ok") != "ok":
        return None
    uid = str(row.get("sample_uid") or "")
    trace: dict[str, Any] = {}
    if uid:
        trace_path = results_dir / "artifacts" / "traces" / f"{uid}.json"
        if trace_path.is_file():
            try:
                loaded = json.loads(trace_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    trace = loaded
            except Exception:
                trace = {}

    summary = str(row.get("summary") or "").strip()
    if not summary:
        summary = str(trace.get("clean_summary") or "").strip()
    if not summary and row.get("summary_path"):
        sp_raw = Path(str(row["summary_path"]))
        for cand in (sp_raw, results_dir / sp_raw):
            if cand.is_file():
                summary = cand.read_text(encoding="utf-8", errors="replace").strip()
                if summary:
                    break
    if not summary:
        return None

    probe_meta = trace.get("probe_meta") if isinstance(trace.get("probe_meta"), dict) else {}
    hydrated = dict(row)
    hydrated["summary"] = summary
    hydrated["book_name"] = str(row.get("book_name") or trace.get("book_name") or row.get("book") or row["book_id"])
    hydrated["custom_aspects"] = list(
        row.get("custom_aspects") or probe_meta.get("custom_aspects") or probe_meta.get("aspects") or []
    )
    hydrated["query_text"] = str(row.get("query_text") or probe_meta.get("question") or trace.get("request_text") or "")
    if row.get("query_answerable") is not None:
        hydrated["query_answerable"] = row.get("query_answerable")
    else:
        hydrated["query_answerable"] = probe_meta.get("answerable")
    hydrated["out_words"] = int(row.get("out_words") or len(summary.split()))
    return hydrated


def _matches_system(row: dict[str, Any], target_system: str, all_systems: list[str]) -> bool:
    sys_val = str(row.get("system") or "")
    target = (target_system or "").strip()
    if not target or target.lower() == "all" or not sys_val:
        return True
    if sys_val == target or sys_val.startswith(f"{target}:"):
        return True
    if target == "booksum_v3" and len(all_systems) == 1 and sys_val.startswith(("booksum_v4", "booksum_")):
        return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True, help="results.jsonl from BookSum run")
    ap.add_argument("--raw-books-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--system", default="booksum_v3", help="System name or prefix (e.g. booksum_v3, all)")
    ap.add_argument("--modes", default="intro,sequential,aspect_custom,query")
    ap.add_argument("--max-per-mode", type=int, default=8)
    ap.add_argument("--ref-backend", choices=["codex", "openai"], default="codex")
    ap.add_argument("--ref-model", default="gpt-6-luna")
    ap.add_argument("--ref-url", default="")
    ap.add_argument("--ref-api-key", default="")
    ap.add_argument("--ref-max-tokens", type=int, default=4096)
    ap.add_argument("--judge-model", default="gpt-6-luna")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=240)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    allowed_modes = {m.strip() for m in args.modes.split(",") if m.strip()}
    raw_rows = _load_jsonl(args.results)
    all_systems = sorted({str(r.get("system") or "") for r in raw_rows if r.get("system")})
    all_modes = sorted({str(r.get("mode") or "") for r in raw_rows if r.get("mode")})
    results_dir = args.results.resolve().parent
    rows: list[dict[str, Any]] = []
    for r in raw_rows:
        if r.get("mode") not in allowed_modes:
            continue
        if not _matches_system(r, args.system, all_systems):
            continue
        hydrated = _hydrate_row(r, results_dir)
        if hydrated is not None:
            rows.append(hydrated)
    selected: list[dict[str, Any]] = []
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)
    for m, mrows in sorted(by_mode.items()):
        selected.extend(mrows[: args.max_per_mode])
    if not selected:
        raise SystemExit(
            f"No hydrated rows matched --system={args.system!r}, --modes={sorted(allowed_modes)!r}. "
            f"Available systems={all_systems!r}, modes={all_modes!r}"
        )

    def _read_book(book_id: str, book_name: str) -> str:
        cands = [args.raw_books_dir / book_name, args.raw_books_dir / f"{book_name}.txt", args.raw_books_dir / f"{book_id}.txt"]
        for cand in cands:
            if cand.is_file():
                return cand.read_text(encoding="utf-8", errors="replace")
        hits = list(args.raw_books_dir.glob(f"{book_id}*.txt"))
        return hits[0].read_text(encoding="utf-8", errors="replace") if hits else ""

    def _gen_ref(row: dict[str, Any]) -> dict[str, Any]:
        txt = _read_book(row["book_id"], row.get("book_name", ""))
        prompt = _build_ref_prompt(row, txt)
        if args.ref_backend == "openai":
            ref_sum = _call_openai(args.ref_url, args.ref_model, args.ref_api_key, prompt, max_tokens=args.ref_max_tokens, timeout=args.timeout)
        else:
            ref_sum = _call_codex(prompt, model=args.ref_model, timeout=args.timeout)
        return {"sample_uid": row["sample_uid"], "ref_model": args.ref_model, "ref_summary": ref_sum, "ref_words": len(ref_sum.split())}

    refs_path = args.out_dir / "frontier_refs.jsonl"
    refs_map = {r["sample_uid"]: r for r in _load_jsonl(refs_path)}
    todo_refs = [r for r in selected if r["sample_uid"] not in refs_map]
    if todo_refs:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [pool.submit(_gen_ref, r) for r in todo_refs]
            for f in as_completed(futs):
                rec = f.result()
                refs_map[rec["sample_uid"]] = rec
                with refs_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _judge_pair(row: dict[str, Any]) -> dict[str, Any]:
        txt = _read_book(row["book_id"], row.get("book_name", ""))
        cand_bs = row["summary"]
        cand_ref = refs_map[row["sample_uid"]]["ref_summary"]
        # Blinded order-swapped evaluation (A/B and B/A) cancels position bias!
        j_ab = _extract_json(_call_codex(_build_pairwise_prompt(row, txt, cand_bs, cand_ref), model=args.judge_model, timeout=args.timeout))
        j_ba = _extract_json(_call_codex(_build_pairwise_prompt(row, txt, cand_ref, cand_bs), model=args.judge_model, timeout=args.timeout))
        w1 = str(j_ab.get("winner", "TIE")).upper()
        w2 = str(j_ba.get("winner", "TIE")).upper()
        score_bs = (1.0 if w1 == "A" else (-1.0 if w1 == "B" else 0.0)) + (1.0 if w2 == "B" else (-1.0 if w2 == "A" else 0.0))
        verdict = "WIN" if score_bs > 0 else ("LOSS" if score_bs < 0 else "TIE")
        return {
            "sample_uid": row["sample_uid"],
            "mode": row["mode"],
            "split": row["split"],
            "book_id": row["book_id"],
            "bs_words": row.get("out_words", len(cand_bs.split())),
            "ref_words": refs_map[row["sample_uid"]]["ref_words"],
            "ab_winner": w1,
            "ba_winner": w2,
            "verdict": verdict,
            "delta": 1.0 if verdict == "WIN" else (-1.0 if verdict == "LOSS" else 0.0),
            "ab_reason": j_ab.get("reason", ""),
            "ba_reason": j_ba.get("reason", ""),
        }

    pairs_path = args.out_dir / "pairwise_results.jsonl"
    pairs_map = {r["sample_uid"]: r for r in _load_jsonl(pairs_path)}
    todo_pairs = [r for r in selected if r["sample_uid"] not in pairs_map and r["sample_uid"] in refs_map]
    if todo_pairs:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [pool.submit(_judge_pair, r) for r in todo_pairs]
            for f in as_completed(futs):
                rec = f.result()
                pairs_map[rec["sample_uid"]] = rec
                with pairs_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    all_pairs = list(pairs_map.values())
    md_lines = [
        f"# Pairwise Frontier Evaluation (`BookSum` vs `{args.ref_model}`)",
        "",
        "| Mode | n | WIN | TIE | LOSS | W−L (pp) | 95% CI (pp) | Avg Words (BS / Ref) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    summary_json: dict[str, Any] = {"ref_model": args.ref_model, "judge_model": args.judge_model, "modes": {}}
    for m in sorted({p["mode"] for p in all_pairs}):
        mp = [p for p in all_pairs if p["mode"] == m]
        w = sum(1 for p in mp if p["verdict"] == "WIN")
        t = sum(1 for p in mp if p["verdict"] == "TIE")
        l = sum(1 for p in mp if p["verdict"] == "LOSS")
        obs, lo, hi = _bootstrap_ci([p["delta"] for p in mp], [p["book_id"] for p in mp])
        aw_bs = round(sum(p["bs_words"] for p in mp) / len(mp), 1)
        aw_ref = round(sum(p["ref_words"] for p in mp) / len(mp), 1)
        md_lines.append(f"| `{m}` | {len(mp)} | {w} | {t} | {l} | {obs:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {aw_bs} / {aw_ref} |")
        summary_json["modes"][m] = {"n": len(mp), "win": w, "tie": t, "loss": l, "net_pp": round(obs, 2), "ci95": [round(lo, 2), round(hi, 2)]}

    (args.out_dir / "pairwise_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (args.out_dir / "pairwise_report.json").write_text(json.dumps(summary_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
