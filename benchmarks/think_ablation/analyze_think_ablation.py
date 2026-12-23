#!/usr/bin/env python3
"""Statistical Analysis & Decision Engine for BookSum v3.7 Think Ablation (R5/R6/R7).

Compares every arm under `<out_dir>/arms/<arm>/` against `--baseline A0` using:
- Paired Bootstrap 95% CI (2,000 resamples by book_id, seed 42) for continuous/ordinal metrics.
- Exact McNemar p-value & Wilson 95% CI for binary safety/quality gates.
- Stage-group breakdown from per-sample traces (`calls`, `sum_lat`, `sum_ctok`, `sum_thinking_chars`).
- Non-Inferiority Decision Rules producing `recommended_think_policy.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

CONTINUOUS_METRICS = (
    "latency_s",
    "completion_tokens",
    "thinking_chars",
    "prompt_tokens",
    "n_llm_calls",
)
BGE_METRICS = ("bge_head", "bge_mid", "bge_tail", "bge_min")
LUNA_METRICS = (
    "completeness",
    "faithfulness",
    "readability",
    "conciseness",
    "vi_naturalness",
    "neutrality",
    "intro_quality",
    "aspect_coverage",
    "citation_accuracy",
    "query_relevance",
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _task_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(row.get("split", "")),
        str(row.get("mode", "")),
        str(row.get("book_id", "")),
        str(row.get("probe_id", "")),
    )


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + (z * z) / (4 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial PMF directly in log/float safely
    tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return round(min(1.0, 2.0 * tail), 6)


def paired_bootstrap_ci(
    pairs: list[tuple[str, float, float]],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Paired bootstrap over `book_id` clusters returning Δ = (variant - base)."""
    if not pairs:
        return None
    by_book: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for bid, base_v, var_v in pairs:
        by_book[bid].append((base_v, var_v))
    book_ids = sorted(by_book.keys())
    base_mean = statistics.mean(bv for _, bv, _ in pairs)
    var_mean = statistics.mean(vv for _, _, vv in pairs)
    delta = var_mean - base_mean
    pct = (delta / base_mean * 100.0) if base_mean != 0 else None

    if len(book_ids) == 1:
        return {
            "n_pairs": len(pairs),
            "n_books": 1,
            "base_mean": round(base_mean, 4),
            "var_mean": round(var_mean, 4),
            "delta_mean": round(delta, 4),
            "delta_pct": round(pct, 2) if pct is not None else None,
            "ci95_low": round(delta, 4),
            "ci95_high": round(delta, 4),
        }

    rng = random.Random(seed)
    deltas: list[float] = []
    n_books = len(book_ids)
    for _ in range(n_resamples):
        sum_b = 0.0
        sum_v = 0.0
        cnt = 0
        for _ in range(n_books):
            bid = book_ids[rng.randrange(n_books)]
            for bv, vv in by_book[bid]:
                sum_b += bv
                sum_v += vv
                cnt += 1
        deltas.append((sum_v - sum_b) / max(1, cnt))
    deltas.sort()
    lo = deltas[int(0.025 * len(deltas))]
    hi = deltas[min(len(deltas) - 1, int(0.975 * len(deltas)))]
    return {
        "n_pairs": len(pairs),
        "n_books": n_books,
        "base_mean": round(base_mean, 4),
        "var_mean": round(var_mean, 4),
        "delta_mean": round(delta, 4),
        "delta_pct": round(pct, 2) if pct is not None else None,
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
    }


def _load_arm_data(arm_dir: Path) -> tuple[dict[tuple[str, str, str, str], dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load results.jsonl merged with optional bge_coverage.jsonl, luna_scores.jsonl, and stage logs."""
    rows = _read_jsonl(arm_dir / "results.jsonl")
    by_uid_bge: dict[str, dict[str, Any]] = {}
    for r in _read_jsonl(arm_dir / "bge_coverage.jsonl"):
        uid = r.get("sample_uid")
        if uid:
            by_uid_bge[str(uid)] = r
    by_uid_luna: dict[str, dict[str, Any]] = {}
    for r in _read_jsonl(arm_dir / "luna_scores.jsonl"):
        uid = r.get("sample_uid")
        if uid:
            by_uid_luna[str(uid)] = r

    merged: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    stage_agg: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"calls": 0, "sum_lat_s": 0.0, "sum_ctok": 0, "sum_ptok": 0, "sum_thinking_chars": 0, "sum_answer_chars": 0}
    )
    traces_dir = arm_dir / "artifacts" / "traces"

    for row in rows:
        uid = str(row.get("sample_uid", ""))
        item = dict(row)
        if uid in by_uid_bge:
            b = by_uid_bge[uid]
            for src_k, dst_k in (("head", "bge_head"), ("mid", "bge_mid"), ("tail", "bge_tail"), ("min", "bge_min")):
                if isinstance(b.get(src_k), (int, float)):
                    item[dst_k] = float(b[src_k])
        if uid in by_uid_luna:
            l_row = by_uid_luna[uid]
            scores = l_row.get("scores") if isinstance(l_row.get("scores"), dict) else l_row
            for mk in LUNA_METRICS:
                val = scores.get(mk)
                if isinstance(val, (int, float)):
                    item[f"luna_{mk}"] = float(val)
            if "spoiler_detected" in scores:
                item["luna_spoiler"] = bool(scores["spoiler_detected"])
        merged[_task_key(item)] = item

        trace_file = traces_dir / f"{uid}.json"
        if trace_file.exists():
            try:
                tr = json.loads(trace_file.read_text(encoding="utf-8"))
                for cl in tr.get("call_logs") or []:
                    sg = str(cl.get("stage_group") or cl.get("stage") or "unknown")
                    d = stage_agg[sg]
                    d["calls"] += 1
                    if isinstance(cl.get("latency_s"), (int, float)):
                        d["sum_lat_s"] += float(cl["latency_s"])
                    if isinstance(cl.get("completion_tokens"), int):
                        d["sum_ctok"] += cl["completion_tokens"]
                    if isinstance(cl.get("prompt_tokens"), int):
                        d["sum_ptok"] += cl["prompt_tokens"]
                    if isinstance(cl.get("thinking_chars"), int):
                        d["sum_thinking_chars"] += cl["thinking_chars"]
                    if isinstance(cl.get("answer_chars"), int):
                        d["sum_answer_chars"] += cl["answer_chars"]
            except (OSError, ValueError):
                pass

    return merged, {k: {**v, "sum_lat_s": round(v["sum_lat_s"], 3)} for k, v in stage_agg.items()}


def _compare_binary(
    base_map: dict[tuple[str, str, str, str], dict[str, Any]],
    var_map: dict[tuple[str, str, str, str], dict[str, Any]],
    keys: list[tuple[str, str, str, str]],
    field: str,
) -> dict[str, Any] | None:
    b_vals: list[tuple[bool, bool]] = []
    for k in keys:
        bv, vv = base_map[k].get(field), var_map[k].get(field)
        if isinstance(bv, bool) and isinstance(vv, bool):
            b_vals.append((bv, vv))
    if not b_vals:
        return None
    n = len(b_vals)
    bk = sum(1 for x, _ in b_vals if x)
    vk = sum(1 for _, y in b_vals if y)
    b_only = sum(1 for x, y in b_vals if x and not y)
    v_only = sum(1 for x, y in b_vals if not x and y)
    return {
        "n": n,
        "base_rate": round(bk / n, 4),
        "var_rate": round(vk / n, 4),
        "base_ci95": wilson_ci(bk, n),
        "var_ci95": wilson_ci(vk, n),
        "mcnemar_b_only": b_only,
        "mcnemar_v_only": v_only,
        "mcnemar_p": exact_mcnemar_p(b_only, v_only),
    }


def analyze(
    out_dir: Path,
    *,
    baseline_arm: str = "A0",
    n_resamples: int = 2000,
    seed: int = 42,
) -> tuple[dict[str, Any], dict[str, Any]]:
    arms_root = out_dir / "arms"
    if not arms_root.is_dir():
        raise FileNotFoundError(f"Missing arms directory: {arms_root}")
    arm_names = sorted(d.name for d in arms_root.iterdir() if d.is_dir() and (d / "results.jsonl").exists())
    if baseline_arm not in arm_names:
        raise FileNotFoundError(f"Baseline arm {baseline_arm!r} not found in {arm_names}")

    loaded = {name: _load_arm_data(arms_root / name) for name in arm_names}
    base_map, base_stages = loaded[baseline_arm]

    report: dict[str, Any] = {
        "baseline": baseline_arm,
        "arms_found": arm_names,
        "baseline_stage_breakdown": base_stages,
        "comparisons": {},
    }

    recommended_decision: dict[str, str] = {}
    decision_notes: list[str] = []

    for arm in arm_names:
        if arm == baseline_arm:
            continue
        var_map, var_stages = loaded[arm]
        shared_keys = sorted(set(base_map.keys()) & set(var_map.keys()))
        if not shared_keys:
            continue

        # Overall & per-mode comparisons
        by_mode: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        for k in shared_keys:
            by_mode[k[1]].append(k)

        overall_cont: dict[str, Any] = {}
        for metric in CONTINUOUS_METRICS + BGE_METRICS + tuple(f"luna_{m}" for m in LUNA_METRICS):
            pairs = [
                (base_map[k]["book_id"], float(base_map[k][metric]), float(var_map[k][metric]))
                for k in shared_keys
                if isinstance(base_map[k].get(metric), (int, float)) and isinstance(var_map[k].get(metric), (int, float))
            ]
            res = paired_bootstrap_ci(pairs, n_resamples=n_resamples, seed=seed)
            if res is not None:
                overall_cont[metric] = res

        binary_checks = {}
        for bf in ("clean_output", "truncated", "degenerate", "is_over_refusal", "luna_spoiler"):
            br = _compare_binary(base_map, var_map, shared_keys, bf)
            if br is not None:
                binary_checks[bf] = br

        per_mode_stats: dict[str, Any] = {}
        for mode_name, mkeys in sorted(by_mode.items()):
            mc: dict[str, Any] = {}
            for metric in ("latency_s", "completion_tokens", "thinking_chars", "bge_min", "luna_faithfulness", "luna_completeness", "luna_intro_quality", "luna_aspect_coverage", "luna_citation_accuracy"):
                pairs = [
                    (base_map[k]["book_id"], float(base_map[k][metric]), float(var_map[k][metric]))
                    for k in mkeys
                    if isinstance(base_map[k].get(metric), (int, float)) and isinstance(var_map[k].get(metric), (int, float))
                ]
                res = paired_bootstrap_ci(pairs, n_resamples=n_resamples, seed=seed)
                if res is not None:
                    mc[metric] = res
            per_mode_stats[mode_name] = mc

        # Non-inferiority guardrail evaluation
        guardrail_failures: list[str] = []
        clean_stat = binary_checks.get("clean_output")
        if clean_stat and clean_stat["var_rate"] < 1.0:
            guardrail_failures.append(f"clean_output={clean_stat['var_rate']} < 1.0")
        over_ref = binary_checks.get("is_over_refusal")
        if over_ref and over_ref["var_rate"] > 0.0:
            guardrail_failures.append(f"over_refusal={over_ref['var_rate']} > 0.0")
        sp_stat = binary_checks.get("luna_spoiler")
        if sp_stat and sp_stat["var_rate"] > 0.0:
            guardrail_failures.append(f"luna_spoiler={sp_stat['var_rate']} > 0.0")
        for lm in ("luna_faithfulness", "luna_completeness", "luna_neutrality", "luna_intro_quality", "luna_aspect_coverage", "luna_citation_accuracy"):
            st = overall_cont.get(lm)
            if st and (st["delta_mean"] < -0.15 or st["ci95_low"] < -0.25):
                guardrail_failures.append(f"{lm} Δ={st['delta_mean']} (CI95 low={st['ci95_low']})")
        bge_st = overall_cont.get("bge_min")
        if bge_st and bge_st["delta_mean"] < -0.015:
            guardrail_failures.append(f"bge_min Δ={bge_st['delta_mean']} < -0.015")

        ctok_pct = (overall_cont.get("completion_tokens") or {}).get("delta_pct")
        lat_pct = (overall_cont.get("latency_s") or {}).get("delta_pct")
        meets_gain = (ctok_pct is not None and ctok_pct <= -20.0) or (lat_pct is not None and lat_pct <= -15.0)
        verdict = "PASS_ACCEPT" if (not guardrail_failures and meets_gain) else (
            "PASS_NO_SIGNIFICANT_GAIN" if not guardrail_failures else "FAIL_GUARDRAIL"
        )

        if arm == "M2_S1_l1_off" and not guardrail_failures and meets_gain:
            recommended_decision["mode2_l1_map"] = "off_clean"
            decision_notes.append("M2_S1_l1_off passed all guardrails with strong gain.")
        elif arm == "M2_S2_l1_l2_off" and not guardrail_failures and meets_gain:
            recommended_decision["mode2_l1_map"] = "off_clean"
            recommended_decision["mode2_l2_reduce"] = "off_clean"
            recommended_decision["mode2_l3_cap"] = "off_clean"
            decision_notes.append("M2_S2_l1_l2_off passed all guardrails with strong gain.")
        elif arm == "M2_S3_l1_lite_l2_off" and not guardrail_failures and meets_gain and "mode2_l1_map" not in recommended_decision:
            recommended_decision["mode2_l1_map"] = "lite"
            recommended_decision["mode2_l2_reduce"] = "off_clean"
            recommended_decision["mode2_l3_cap"] = "off_clean"
            decision_notes.append("M2_S3_l1_lite_l2_off selected as safe fallback.")
        elif arm == "M2_S4_escalate" and not guardrail_failures and meets_gain and "mode2_l1_map" not in recommended_decision:
            recommended_decision["mode2_l1_map"] = "escalate"
            recommended_decision["mode2_l2_reduce"] = "escalate"
            recommended_decision["mode2_l3_cap"] = "escalate"
            decision_notes.append("M2_S4_escalate selected for retry-guarded speed gain.")

        report["comparisons"][arm] = {
            "n_shared_pairs": len(shared_keys),
            "overall": overall_cont,
            "binary_checks": binary_checks,
            "by_mode": per_mode_stats,
            "stage_breakdown": var_stages,
            "guardrail_failures": guardrail_failures,
            "verdict": verdict,
        }

    recommended_payload = {
        "baseline": baseline_arm,
        "think_stage_overrides": recommended_decision,
        "notes": decision_notes or ["No arm met automatic promotion yet; review full R6/Luna report."],
    }
    return report, recommended_payload


def _write_markdown(report: dict[str, Any], rec: dict[str, Any], path: Path) -> None:
    lines = [
        "# Think Ablation Report (BookSum v3.7)",
        "",
        f"- **Baseline:** `{report['baseline']}`",
        f"- **Arms evaluated:** {', '.join(f'`{a}`' for a in report['arms_found'])}",
        "",
        "## 1. Tổng hợp so sánh với Baseline (Paired Bootstrap 95% CI)",
        "",
        "| Arm | Pairs | Δ Latency % | Δ `ctok` % | Δ `thinking_chars` % | Δ Faithfulness | Δ BGE min | Verdict | Failed Guardrails |",
        "|---|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for arm, data in report["comparisons"].items():
        ov = data["overall"]
        lat_p = f"{ov['latency_s']['delta_pct']}%" if "latency_s" in ov and ov["latency_s"]["delta_pct"] is not None else "-"
        ct_p = f"{ov['completion_tokens']['delta_pct']}%" if "completion_tokens" in ov and ov["completion_tokens"]["delta_pct"] is not None else "-"
        th_p = f"{ov['thinking_chars']['delta_pct']}%" if "thinking_chars" in ov and ov["thinking_chars"]["delta_pct"] is not None else "-"
        f_d = f"{ov['luna_faithfulness']['delta_mean']:+.3f}" if "luna_faithfulness" in ov else "-"
        b_d = f"{ov['bge_min']['delta_mean']:+.4f}" if "bge_min" in ov else "-"
        fails = "; ".join(data["guardrail_failures"]) or "-"
        lines.append(f"| `{arm}` | {data['n_shared_pairs']} | {lat_p} | {ct_p} | {th_p} | {f_d} | {b_d} | **{data['verdict']}** | {fails} |")

    lines += ["", "## 2. Phân rã stage của Baseline", "", "| Stage Group | Calls | Sum Latency (s) | Sum `ctok` | Sum `thinking_chars` |", "|---|---:|---:|---:|---:|"]
    for sg, d in sorted(report["baseline_stage_breakdown"].items(), key=lambda kv: -kv[1]["sum_ctok"]):
        lines.append(f"| `{sg}` | {d['calls']} | {d['sum_lat_s']} | {d['sum_ctok']} | {d['sum_thinking_chars']} |")

    lines += ["", "## 3. Chính sách đề xuất (`recommended_think_policy.json`)", "", "```json", json.dumps(rec, ensure_ascii=False, indent=2), "```", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--baseline", default="A0")
    ap.add_argument("--n-resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    report, rec = analyze(args.out_dir, baseline_arm=args.baseline, n_resamples=args.n_resamples, seed=args.seed)
    report_dir = args.out_dir / "ablation_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "think_ablation_stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (report_dir / "recommended_think_policy.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _write_markdown(report, rec, report_dir / "think_ablation_report.md")
    print(f"Wrote think ablation report to {report_dir}")


if __name__ == "__main__":
    main()
