#!/usr/bin/env python3
"""Ceiling-Bracketing Evaluation Suite for BookSum Harness.

Provides three deterministic diagnostic protocols to measure the exact upper-bound
technical ceiling of the BookSum harness without confounding pointwise judge drift:
  1. `full-context`: Single-pass full-book summary (8B or 14B) on books fitting inside
     `max_book_tokens` (e.g. <= 50K tokens, ~30/40 books), quantifying pure harness loss/gain.
  2. `best-of-k`: Generate K=4..8 sampled candidates (`temp=0.4`) via an endpoint, score with
     `BookSumDecider`, and record both `best_decider` and `all_candidates` for Oracle selection.
  3. `pairwise-ab`: Blinded, position-swapped (`AB` + `BA`) pairwise evaluation comparing any
     two `results.jsonl` runs (`--results-a` vs `--results-b`) with book-clustered 95% bootstrap CI.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import tempfile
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


def _call_openai(
    url: str,
    model: str,
    api_key: str,
    prompt: str,
    *,
    temperature: float = 0.0,
    max_tokens: int = 3072,
    timeout: int = 240,
) -> str:
    endpoint = url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = (endpoint if endpoint.endswith("/v1") else f"{endpoint}/v1") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = str(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    if "</think>" in raw:
        raw = raw.split("</think>", 1)[1].strip()
    return raw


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


def _hydrate_map(results_path: Path) -> dict[tuple[str, str, str, str], dict[str, Any]]:
    """Index hydrated records by `(split, mode, book_id, probe_id)`."""
    results_dir = results_path.resolve().parent
    out: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in _load_jsonl(results_path):
        if row.get("status", "ok") != "ok":
            continue
        uid = str(row.get("sample_uid") or "")
        trace: dict[str, Any] = {}
        if uid:
            tp = results_dir / "artifacts" / "traces" / f"{uid}.json"
            if tp.is_file():
                try:
                    trace = json.loads(tp.read_text(encoding="utf-8"))
                except Exception:
                    trace = {}
        summary = str(row.get("summary") or trace.get("clean_summary") or "").strip()
        if not summary and row.get("summary_path"):
            sp = Path(str(row["summary_path"]))
            for cand in (sp, results_dir / sp):
                if cand.is_file():
                    summary = cand.read_text(encoding="utf-8", errors="replace").strip()
                    if summary:
                        break
        if not summary:
            continue
        probe_meta = trace.get("probe_meta") if isinstance(trace.get("probe_meta"), dict) else {}
        rec = dict(row)
        rec["summary"] = summary
        rec["book_name"] = str(row.get("book_name") or trace.get("book_name") or row.get("book") or row["book_id"])
        rec["custom_aspects"] = list(row.get("custom_aspects") or probe_meta.get("custom_aspects") or probe_meta.get("aspects") or [])
        rec["query_text"] = str(row.get("query_text") or probe_meta.get("question") or trace.get("request_text") or "")
        rec["query_answerable"] = row.get("query_answerable") if row.get("query_answerable") is not None else probe_meta.get("answerable")
        rec["out_words"] = int(row.get("out_words") or len(summary.split()))
        key = (str(rec.get("split") or ""), str(rec["mode"]), str(rec["book_id"]), str(rec.get("probe_id") or ""))
        out[key] = rec
    return out


def _read_book(raw_books_dir: Path, book_id: str, book_name: str) -> str:
    for cand in (raw_books_dir / f"{book_id}.txt", raw_books_dir / book_name, raw_books_dir / f"{book_name}.txt"):
        if cand.is_file():
            txt = cand.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                return txt
    hits = list(raw_books_dir.glob(f"{book_id}*.txt"))
    if hits:
        txt = hits[0].read_text(encoding="utf-8", errors="replace").strip()
        if txt:
            return txt
    raise FileNotFoundError(
        f"Book text not found for book_id={book_id!r}, book_name={book_name!r} in {raw_books_dir} "
        "(hint: use <run_dir>/judge_bundle/raw_books, NOT <run_dir>/artifacts/books)."
    )


def _build_full_context_prompt(row: dict[str, Any], book_text: str) -> str:
    mode = row["mode"]
    target_w = max(120, int(row.get("out_words") or 210))
    if mode == "intro":
        task = (
            f"Viết bài giới thiệu 30s cho cuốn sách '{row['book_name']}' (~{target_w} từ). "
            "KHÔNG lộ kết cục (zero-spoiler với tiểu thuyết). Cuối bài có đúng 2 dòng '**Dành cho ai:**' và '**Không dành cho ai:**'."
        )
    elif mode == "sequential":
        task = (
            f"Tóm tắt toàn bộ nội dung cuốn sách '{row['book_name']}' theo đúng trình tự từ đầu đến cuối (~{target_w} từ), "
            "giữ trung thực tên riêng, số liệu, vai trò nhân vật, bỏ lời cảm ơn/bản quyền/mục lục thô."
        )
    elif mode in ("aspect_auto", "aspect_custom"):
        aspects = row.get("custom_aspects") or []
        asp_str = f" theo các khía cạnh: {', '.join(aspects)}" if aspects else " theo 4–6 trụ cột chủ đề lớn"
        task = (
            f"Tổng hợp sách '{row['book_name']}'{asp_str} (~{target_w} từ). "
            "Gắn nhãn `[Chương X]` / `[Phần X]` hoặc `[Đầu sách]` / `[Giữa sách]` / `[Cuối sách]` cuối các câu dữ kiện."
        )
    else:
        task = (
            f"Chỉ dựa vào nội dung cuốn sách '{row['book_name']}', trả lời ngắn gọn và chính xác câu hỏi sau (~{target_w} từ, kèm trích dẫn). "
            "Nếu sách không có thông tin, trả lời không có đủ thông tin (INSUFFICIENT_EVIDENCE).\n"
            f"Câu hỏi: {row.get('query_text', '')}"
        )
    return f"{task}\n\n<book_source>\n{book_text}\n</book_source>"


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
3. Độ chính xác trích dẫn (nếu aspect/query) hoặc Zero-Spoiler (nếu intro).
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


def cmd_full_context(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_map = _hydrate_map(args.results)
    allowed_modes = {m.strip() for m in args.modes.split(",") if m.strip()}
    selected: list[dict[str, Any]] = []
    for key, rec in sorted(rows_map.items()):
        if rec["mode"] not in allowed_modes:
            continue
        est_toks = int(rec.get("est_tokens") or 0)
        if est_toks <= args.max_book_tokens:
            selected.append(rec)

    out_path = args.out_dir / "full_context_results.jsonl"
    done_uids = {r["sample_uid"] for r in _load_jsonl(out_path)}
    todo = [r for r in selected if r["sample_uid"] not in done_uids]

    def _run_one(rec: dict[str, Any]) -> dict[str, Any]:
        txt = _read_book(args.raw_books_dir, rec["book_id"], rec["book_name"])
        prompt = _build_full_context_prompt(rec, txt)
        summary = _call_openai(
            args.server,
            args.model,
            args.api_key,
            prompt,
            temperature=0.0,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
        out_rec = dict(rec)
        out_rec["system"] = f"full_context:{args.model}"
        out_rec["summary"] = summary
        out_rec["out_words"] = len(summary.split())
        return out_rec

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [pool.submit(_run_one, r) for r in todo]
            for f in as_completed(futs):
                rec = f.result()
                with out_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Full-context complete: {len(selected)} eligible tasks (<= {args.max_book_tokens} tokens) -> {out_path}")


def cmd_best_of_k(args: argparse.Namespace) -> None:
    """Sample K full-context/direct candidates (`temp > 0`) and rank them with `BookSumDecider` for Oracle comparison."""
    from src.core.decider import BookSumDecider

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows_map = _hydrate_map(args.results)
    allowed_modes = {m.strip() for m in args.modes.split(",") if m.strip()}
    selected = [
        rec for _, rec in sorted(rows_map.items())
        if rec["mode"] in allowed_modes and int(rec.get("est_tokens") or 0) <= args.max_book_tokens
    ][: args.max_samples]

    decider = BookSumDecider(url=args.decider_url) if args.decider_url else None
    out_path = args.out_dir / "best_of_k_candidates.jsonl"

    def _sample_one(rec: dict[str, Any]) -> dict[str, Any]:
        txt = _read_book(args.raw_books_dir, rec["book_id"], rec["book_name"])
        prompt = _build_full_context_prompt(rec, txt)
        cands: list[dict[str, Any]] = []
        for ki in range(args.k):
            temp = 0.0 if ki == 0 else args.temperature
            ans = _call_openai(
                args.server,
                args.model,
                args.api_key,
                prompt,
                temperature=temp,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            j_score = decider.judge_summary(txt[:16000], ans) if (decider and decider.enabled) else None
            cands.append({"idx": ki, "temperature": temp, "summary": ans, "words": len(ans.split()), "decider_judge": j_score})
        best_dec = max(cands, key=lambda c: float((c.get("decider_judge") or {}).get("core_mean", 0.0)))
        return {
            "sample_uid": rec["sample_uid"],
            "split": rec["split"],
            "mode": rec["mode"],
            "book_id": rec["book_id"],
            "probe_id": rec["probe_id"],
            "baseline_summary": rec["summary"],
            "best_decider_idx": best_dec["idx"],
            "candidates": cands,
        }

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        futs = [pool.submit(_sample_one, r) for r in selected]
        with out_path.open("w", encoding="utf-8") as fh:
            for f in as_completed(futs):
                fh.write(json.dumps(f.result(), ensure_ascii=False) + "\n")
    print(f"Best-of-{args.k} complete: {len(selected)} samples -> {out_path}")


def cmd_pairwise_ab(args: argparse.Namespace) -> None:
    """Compare two runs (`--results-a` vs `--results-b`) with blinded AB/BA swapping (zero pointwise drift!)."""
    args.out_dir.mkdir(parents=True, exist_ok=True)
    map_a = _hydrate_map(args.results_a)
    map_b = _hydrate_map(args.results_b)
    allowed_modes = {m.strip() for m in args.modes.split(",") if m.strip()}

    common_keys = sorted(k for k in (set(map_a.keys()) & set(map_b.keys())) if k[1] in allowed_modes)
    pairs_to_judge: list[tuple[tuple[str, str, str, str], dict[str, Any], dict[str, Any]]] = []
    skipped_identical = 0
    for k in common_keys:
        ra, rb = map_a[k], map_b[k]
        if ra["summary"].strip() == rb["summary"].strip() and not args.include_identical:
            skipped_identical += 1
            continue
        pairs_to_judge.append((k, ra, rb))
    if args.max_per_mode > 0:
        by_m: dict[str, list[Any]] = {}
        for item in pairs_to_judge:
            by_m.setdefault(item[0][1], []).append(item)
        pairs_to_judge = [x for m in sorted(by_m) for x in by_m[m][: args.max_per_mode]]

    out_jsonl = args.out_dir / "pairwise_ab_results.jsonl"
    done_keys = {
        (r["split"], r["mode"], r["book_id"], r["probe_id"])
        for r in _load_jsonl(out_jsonl)
    }
    todo = [item for item in pairs_to_judge if item[0] not in done_keys]

    def _judge(item: tuple[tuple[str, str, str, str], dict[str, Any], dict[str, Any]]) -> dict[str, Any]:
        k, ra, rb = item
        if ra["summary"].strip() == rb["summary"].strip():
            return {
                "split": k[0], "mode": k[1], "book_id": k[2], "probe_id": k[3],
                "a_words": ra["out_words"], "b_words": rb["out_words"],
                "ab_winner": "TIE", "ba_winner": "TIE", "verdict": "TIE", "delta": 0.0,
                "ab_reason": "byte-identical", "ba_reason": "byte-identical",
            }
        txt = _read_book(args.raw_books_dir, ra["book_id"], ra["book_name"])
        p_ab = _build_pairwise_prompt(ra, txt, ra["summary"], rb["summary"])
        p_ba = _build_pairwise_prompt(ra, txt, rb["summary"], ra["summary"])
        if args.judge_backend == "openai":
            j_ab = _extract_json(_call_openai(args.judge_url, args.judge_model, args.judge_api_key, p_ab, timeout=args.timeout))
            j_ba = _extract_json(_call_openai(args.judge_url, args.judge_model, args.judge_api_key, p_ba, timeout=args.timeout))
        else:
            j_ab = _extract_json(_call_codex(p_ab, model=args.judge_model, timeout=args.timeout))
            j_ba = _extract_json(_call_codex(p_ba, model=args.judge_model, timeout=args.timeout))
        w1 = str(j_ab.get("winner", "TIE")).upper()
        w2 = str(j_ba.get("winner", "TIE")).upper()
        # Net score from perspective of Arm B beating Arm A (`WIN` = B wins, `LOSS` = A wins)
        score_b = (1.0 if w1 == "B" else (-1.0 if w1 == "A" else 0.0)) + (1.0 if w2 == "A" else (-1.0 if w2 == "B" else 0.0))
        verdict = "WIN" if score_b > 0 else ("LOSS" if score_b < 0 else "TIE")
        return {
            "split": k[0], "mode": k[1], "book_id": k[2], "probe_id": k[3],
            "a_words": ra["out_words"], "b_words": rb["out_words"],
            "ab_winner": w1, "ba_winner": w2, "verdict": verdict,
            "delta": 1.0 if verdict == "WIN" else (-1.0 if verdict == "LOSS" else 0.0),
            "ab_reason": j_ab.get("reason", ""), "ba_reason": j_ba.get("reason", ""),
        }

    if todo:
        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            futs = [pool.submit(_judge, it) for it in todo]
            for f in as_completed(futs):
                rec = f.result()
                with out_jsonl.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    all_recs = _load_jsonl(out_jsonl)
    lines = [
        f"# Blinded AB/BA Pairwise Ceiling Check (`{args.label_b}` vs `{args.label_a}`)",
        "",
        f"Skipped byte-identical pairs: `{skipped_identical}` | Judge: `{args.judge_model}`",
        "",
        "| Mode | n | B WIN | TIE | B LOSS | Net B−A (pp) | 95% CI (pp) | Avg Words (A / B) |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    summary: dict[str, Any] = {"label_a": args.label_a, "label_b": args.label_b, "skipped_identical": skipped_identical, "modes": {}}
    for m in sorted({r["mode"] for r in all_recs}):
        mp = [r for r in all_recs if r["mode"] == m]
        w = sum(1 for r in mp if r["verdict"] == "WIN")
        t = sum(1 for r in mp if r["verdict"] == "TIE")
        l = sum(1 for r in mp if r["verdict"] == "LOSS")
        obs, lo, hi = _bootstrap_ci([r["delta"] for r in mp], [r["book_id"] for r in mp])
        aw_a = round(sum(r["a_words"] for r in mp) / len(mp), 1)
        aw_b = round(sum(r["b_words"] for r in mp) / len(mp), 1)
        lines.append(f"| `{m}` | {len(mp)} | {w} | {t} | {l} | {obs:+.1f} | [{lo:+.1f}, {hi:+.1f}] | {aw_a} / {aw_b} |")
        summary["modes"][m] = {"n": len(mp), "b_win": w, "tie": t, "b_loss": l, "net_pp": round(obs, 2), "ci95": [round(lo, 2), round(hi, 2)]}

    (args.out_dir / "pairwise_ab_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out_dir / "pairwise_ab_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description="BookSum harness ceiling-bracketing suite.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fc = sub.add_parser("full-context", help="Run full-context single-pass baseline on <=50K token books")
    p_fc.add_argument("--results", type=Path, required=True)
    p_fc.add_argument("--raw-books-dir", type=Path, required=True)
    p_fc.add_argument("--out-dir", type=Path, required=True)
    p_fc.add_argument("--server", required=True)
    p_fc.add_argument("--model", default="summ-8b")
    p_fc.add_argument("--api-key", default="EMPTY")
    p_fc.add_argument("--modes", default="intro,sequential,aspect_auto,aspect_custom,query")
    p_fc.add_argument("--max-book-tokens", type=int, default=50000)
    p_fc.add_argument("--max-tokens", type=int, default=3072)
    p_fc.add_argument("--concurrency", type=int, default=4)
    p_fc.add_argument("--timeout", type=int, default=240)

    p_bk = sub.add_parser("best-of-k", help="Sample K candidates and score with BookSumDecider for Oracle upper-bound check")
    p_bk.add_argument("--results", type=Path, required=True)
    p_bk.add_argument("--raw-books-dir", type=Path, required=True)
    p_bk.add_argument("--out-dir", type=Path, required=True)
    p_bk.add_argument("--server", required=True)
    p_bk.add_argument("--model", default="summ-8b")
    p_bk.add_argument("--api-key", default="EMPTY")
    p_bk.add_argument("--decider-url", default="")
    p_bk.add_argument("--modes", default="sequential,aspect_auto")
    p_bk.add_argument("--k", type=int, default=4)
    p_bk.add_argument("--temperature", type=float, default=0.4)
    p_bk.add_argument("--max-book-tokens", type=int, default=50000)
    p_bk.add_argument("--max-samples", type=int, default=15)
    p_bk.add_argument("--max-tokens", type=int, default=3072)
    p_bk.add_argument("--concurrency", type=int, default=4)
    p_bk.add_argument("--timeout", type=int, default=240)

    p_pw = sub.add_parser("pairwise-ab", help="Blinded AB/BA pairwise check between two runs (zero judge drift)")
    p_pw.add_argument("--results-a", type=Path, required=True)
    p_pw.add_argument("--results-b", type=Path, required=True)
    p_pw.add_argument("--raw-books-dir", type=Path, required=True)
    p_pw.add_argument("--out-dir", type=Path, required=True)
    p_pw.add_argument("--label-a", default="Arm A")
    p_pw.add_argument("--label-b", default="Arm B")
    p_pw.add_argument("--modes", default="intro,sequential,aspect_auto,aspect_custom,query")
    p_pw.add_argument("--max-per-mode", type=int, default=0)
    p_pw.add_argument("--include-identical", action="store_true")
    p_pw.add_argument("--judge-backend", choices=["codex", "openai"], default="codex")
    p_pw.add_argument("--judge-model", default="gpt-6-luna")
    p_pw.add_argument("--judge-url", default="")
    p_pw.add_argument("--judge-api-key", default="EMPTY")
    p_pw.add_argument("--concurrency", type=int, default=4)
    p_pw.add_argument("--timeout", type=int, default=240)

    args = ap.parse_args()
    if args.cmd == "full-context":
        cmd_full_context(args)
    elif args.cmd == "best-of-k":
        cmd_best_of_k(args)
    elif args.cmd == "pairwise-ab":
        cmd_pairwise_ab(args)


if __name__ == "__main__":
    main()
