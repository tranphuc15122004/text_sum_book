#!/usr/bin/env python3
"""Summarize BookSum v4.3 Arm B Decider-Gated Cascade (`8B + jev-8b-r2 -> 14B`) vs optional Arm A."""
from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, math.ceil(p * len(s)) - 1))
    return round(s[idx], 3)


def _summarize_dir(out_dir: Path) -> dict[str, Any]:
    meta = _load_json(out_dir / "run_meta.json")
    args = meta.get("args") or {}
    results = _load_jsonl(out_dir / "results.jsonl")
    summary_json = _load_json(out_dir / "summary_report.json")
    raw_gates = summary_json.get("release_gates") or []
    gate_passed: int | None = None
    gate_failed: int | None = None
    gate_nm: int | None = None
    if isinstance(raw_gates, list) and raw_gates:
        v3_gates = [g for g in raw_gates if isinstance(g, dict) and str(g.get("system") or "").startswith("booksum_v3")]
        if v3_gates:
            gate_passed = sum(int(g.get("passed_count") or 0) for g in v3_gates)
            gate_failed = sum(int(g.get("failed_count") or 0) for g in v3_gates)
            gate_nm = sum(int(g.get("not_measured_count") or 0) for g in v3_gates)
    elif isinstance(raw_gates, dict) and raw_gates:
        gate_passed = raw_gates.get("passed_count")
        gate_failed = raw_gates.get("failed_count")
        gate_nm = raw_gates.get("not_measured_count")

    by_model_calls: collections.Counter[str] = collections.Counter()
    by_model_tokens: collections.Counter[str] = collections.Counter()
    cascade_stages: collections.Counter[str] = collections.Counter()
    cascade_books_by_mode: dict[str, set[str]] = collections.defaultdict(set)
    runs_by_mode: collections.Counter[str] = collections.Counter()
    trunc_calls = 0
    total_calls = 0
    total_tokens = 0
    lats_by_mode: dict[str, list[float]] = collections.defaultdict(list)
    ok_count = 0
    clean_count = 0

    for r in results:
        if r.get("status") == "ok":
            ok_count += 1
        if r.get("clean_output") or (not r.get("artifacts") and not r.get("cjk_leaked")):
            clean_count += 1
        mode = str(r.get("mode") or "unknown")
        book_id = str(r.get("book_id") or "")
        runs_by_mode[mode] += 1
        if r.get("latency_s") is not None:
            lats_by_mode[mode].append(float(r["latency_s"]))

    traces_dir = out_dir / "artifacts" / "traces"
    if traces_dir.is_dir():
        for tp in sorted(traces_dir.glob("*.json")):
            tr = _load_json(tp)
            mode = str(tr.get("mode") or "unknown")
            book_id = str(tr.get("book_id") or tp.stem)
            for c in tr.get("call_logs") or []:
                total_calls += 1
                toks = int(c.get("total_tokens") or 0)
                total_tokens += toks
                if c.get("truncated"):
                    trunc_calls += 1
                st = str(c.get("stage") or "")
                mdl = str(c.get("model") or ("cascade14b_inferred" if "cascade14b" in st else "default"))
                by_model_calls[mdl] += 1
                by_model_tokens[mdl] += toks
                if "cascade14b" in st:
                    cascade_stages[st] += 1
                    cascade_books_by_mode[mode].add(book_id)

    luna_rows = _load_jsonl(out_dir / "luna_scores.jsonl")
    luna_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for row in luna_rows:
        if not str(row.get("system") or "booksum_v3").startswith("booksum_v3"):
            continue
        key = (
            str(row.get("split") or ""),
            str(row.get("mode") or ""),
            str(row.get("book_id") or ""),
            str(row.get("probe_id") or ""),
        )
        luna_by_key[key] = row

    return {
        "out_dir": str(out_dir),
        "args": {
            "v3_synth_server": args.get("v3_synth_server"),
            "v3_synth_model": args.get("v3_synth_model"),
            "decider_url": args.get("decider_url"),
            "v3_decider_cascade": args.get("v3_decider_cascade"),
            "v3_decider_cascade_accept": args.get("v3_decider_cascade_accept"),
            "v3_cache_version": args.get("v3_cache_version"),
        },
        "n_runs": len(results),
        "ok_count": ok_count,
        "clean_count": clean_count,
        "total_calls": total_calls,
        "total_tokens": total_tokens,
        "trunc_calls": trunc_calls,
        "by_model_calls": dict(by_model_calls),
        "by_model_tokens": dict(by_model_tokens),
        "cascade_stages": dict(cascade_stages),
        "cascade_runs_by_mode": {m: len(s) for m, s in sorted(cascade_books_by_mode.items())},
        "runs_by_mode": dict(runs_by_mode),
        "lat_p50_p95": {
            m: (_percentile(v, 0.5), _percentile(v, 0.95)) for m, v in sorted(lats_by_mode.items())
        },
        "gates": {
            "passed": gate_passed,
            "failed": gate_failed,
            "not_measured": gate_nm,
        },
        "luna_by_key": luna_by_key,
    }


def _mean_delta(a_map: dict[Any, dict[str, Any]], b_map: dict[Any, dict[str, Any]], mode: str, field: str) -> tuple[int, float | None, float | None]:
    vals_a: list[float] = []
    vals_b: list[float] = []
    for k, rb in b_map.items():
        if k[1] != mode or k not in a_map:
            continue
        ra = a_map[k]
        va, vb = ra.get(field), rb.get(field)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            vals_a.append(float(va))
            vals_b.append(float(vb))
    if not vals_a:
        return 0, None, None
    return len(vals_a), sum(vals_a) / len(vals_a), sum(vals_b) / len(vals_b)


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize Arm B Decider-Gated Cascade run vs optional Arm A.")
    ap.add_argument("--arm-b", type=Path, required=True, help="Path to Arm B cascade results directory")
    ap.add_argument("--arm-a", type=Path, default=None, help="Optional path to Arm A (8B-only) results directory")
    ap.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    sb = _summarize_dir(args.arm_b)
    print(f"=== Arm B Cascade Summary: {sb['out_dir']} ===")
    print(
        f"Config: synth={sb['args']['v3_synth_server']} ({sb['args']['v3_synth_model']}), "
        f"decider={sb['args']['decider_url']}, "
        f"cascade={sb['args']['v3_decider_cascade']} (accept={sb['args']['v3_decider_cascade_accept']}), "
        f"cache_ver={sb['args']['v3_cache_version'] or '(default)'}"
    )
    print(
        f"Runs: {sb['ok_count']}/{sb['n_runs']} ok | Calls: {sb['total_calls']} | "
        f"Tokens: {sb['total_tokens']:,} | Truncated: {sb['trunc_calls']} "
        f"({(100.0 * sb['trunc_calls'] / max(1, sb['total_calls'])):.2f}%)"
    )
    if sb["gates"]["passed"] is not None:
        print(
            f"Release Gates: PASS={sb['gates']['passed']} FAIL={sb['gates']['failed']} "
            f"N/M={sb['gates']['not_measured']}"
        )
    print("Calls / Tokens by model:")
    for mdl, n_calls in sorted(sb["by_model_calls"].items(), key=lambda kv: -kv[1]):
        toks = sb["by_model_tokens"].get(mdl, 0)
        print(f"  {mdl}: {n_calls} calls ({100.0 * n_calls / max(1, sb['total_calls']):.1f}%), {toks:,} tokens")
    total_casc = sum(sb["cascade_stages"].values())
    print(f"Cascade escalations (*_cascade14b): {total_casc}")
    for st, cnt in sorted(sb["cascade_stages"].items(), key=lambda kv: -kv[1]):
        print(f"  {st}: {cnt}")
    if sb["cascade_runs_by_mode"]:
        print("Books/runs escalated by mode:")
        for m, cnt in sb["cascade_runs_by_mode"].items():
            print(f"  {m}: {cnt}/{sb['runs_by_mode'].get(m, 0)}")
    print("Latency p50 / p95 (s):")
    for m, (p50, p95) in sb["lat_p50_p95"].items():
        print(f"  {m}: p50={p50}s | p95={p95}s")

    if args.arm_a and args.arm_a.is_dir():
        sa = _summarize_dir(args.arm_a)
        print(f"\n=== Paired Comparison vs Arm A: {sa['out_dir']} ===")
        print(
            f"Delta Tokens: {sb['total_tokens'] - sa['total_tokens']:+,} "
            f"({sa['total_tokens']:,} -> {sb['total_tokens']:,})"
        )
        print(
            f"Delta Calls:  {sb['total_calls'] - sa['total_calls']:+d} "
            f"({sa['total_calls']} -> {sb['total_calls']})"
        )
        print(
            f"Delta Trunc:  {sb['trunc_calls'] - sa['trunc_calls']:+d} "
            f"({sa['trunc_calls']} -> {sb['trunc_calls']})"
        )
        if sa["gates"]["passed"] is not None and sb["gates"]["passed"] is not None:
            print(f"Delta Gates:  {sb['gates']['passed'] - sa['gates']['passed']:+d} ({sa['gates']['passed']} -> {sb['gates']['passed']})")
        if sa["luna_by_key"] and sb["luna_by_key"]:
            print("Paired Luna v2 means (Arm A -> Arm B):")
            for mode, fields in (
                ("sequential", ("completeness", "faithfulness", "conciseness", "readability", "vi_naturalness", "genre_fidelity")),
                ("intro", ("intro_quality", "faithfulness", "genre_adaptation", "audience_clarity")),
                ("aspect_auto", ("faithfulness", "aspect_coverage_score", "citation_accuracy_score", "cross_chapter_synthesis", "theme_distinctness")),
                ("aspect_custom", ("faithfulness", "aspect_coverage_score", "citation_accuracy_score", "cross_chapter_synthesis", "theme_distinctness")),
                ("query", ("answer_relevance", "faithfulness", "citation_accuracy_score", "noise_filtering")),
            ):
                for fld in fields:
                    n, ma, mb = _mean_delta(sa["luna_by_key"], sb["luna_by_key"], mode, fld)
                    if n and ma is not None and mb is not None:
                        print(f"  {mode}.{fld} (n={n}): {ma:.3f} -> {mb:.3f} ({mb - ma:+.3f})")
        else:
            print("Luna v2 scores not yet present for both arms; run judge_local.sh to compare quality.")

    if args.json_out:
        payload = {k: v for k, v in sb.items() if k != "luna_by_key"}
        args.json_out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
