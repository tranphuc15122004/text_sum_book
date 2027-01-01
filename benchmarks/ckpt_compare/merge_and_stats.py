#!/usr/bin/env python3
"""Merge and statistically compare any 2 checkpoint runs from `run_compare_2ckpt.sh`.

Pure Python stdlib (no scipy/pandas required on B200; safe outside `.git/`).
Produces:
  - `results.jsonl`, `artifacts/traces/`, `manifest.json`, `run_meta.json`, `arena_meta.json`
    (compatible with existing `bge_coverage.py`, `recompute_metrics.py`, `export_judge_bundle.py`,
     and `benchmarks/ckpt_arena/analyze_ckpt_arena.py`)
  - `compare_stats.json` (Wilson 95% CIs, exact two-sided McNemar p-values,
    book-clustered paired bootstrap 95% CIs + Holm-Bonferroni correction,
    perf-block p50/p95 + GPU VRAM summary, Track A ceiling summary, Go/No-Go matrix)
  - `compare_report.md` (human-readable Vietnamese/English executive report)
  - `blind_booksum_ab.jsonl` (position-swapped AB/BA pairs for blind judging / human audit)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import shutil
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
HARNESS = ROOT / "benchmarks" / "safe_baselines"
if str(HARNESS) not in sys.path:
    sys.path.insert(0, str(HARNESS))

from validate_run import validate_results

QUALITY_MODES = ("sequential", "intro", "aspect_auto", "aspect_custom", "query")
PERF_MODES = ("intro", "sequential", "aspect_auto", "query")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pair_key(r: dict[str, Any]) -> tuple[str, str, str]:
    return (str(r.get("book_id")), str(r.get("mode")), str(r.get("probe_id") or ""))


def pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float, float] | None:
    """Return `(rate, lo, hi)` Wilson 95% score CI."""
    if n <= 0:
        return None
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = (z / d) * math.sqrt((p * (1.0 - p) / n) + (z * z / (4.0 * n * n)))
    return (p, max(0.0, c - h), min(1.0, c + h))


def _log_binom_pmf(k: int, n: int) -> float:
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) - n * math.log(2.0)


def mcnemar_exact(a_only: int, b_only: int) -> float:
    """Exact two-sided McNemar p-value via log-space binomial sum (no overflow)."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    m = min(a_only, b_only)
    tail = sum(math.exp(_log_binom_pmf(i, n)) for i in range(m + 1))
    return min(1.0, 2.0 * tail)


def book_clustered_bootstrap_ci(
    deltas: list[float],
    book_ids: list[str],
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, Any] | None:
    """Paired bootstrap 95% CI of mean(B - A) resampled at book cluster level."""
    if not deltas:
        return None
    by_book: dict[str, list[float]] = defaultdict(list)
    for d, bid in zip(deltas, book_ids):
        by_book[bid].append(d)
    books = sorted(by_book.keys())
    n_books = len(books)
    point = statistics.mean(deltas)
    if n_books < 2:
        return {"mean_diff_b_minus_a": round(point, 4), "ci_lo": round(point, 4), "ci_hi": round(point, 4), "n_pairs": len(deltas), "n_books": n_books, "p_two_sided": 1.0}
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(n_boot):
        samp: list[float] = []
        for _ in range(n_books):
            samp.extend(by_book[rng.choice(books)])
        boots.append(sum(samp) / len(samp))
    boots.sort()
    lo = boots[int(0.025 * (n_boot - 1))]
    hi = boots[int(0.975 * (n_boot - 1))]
    p_le = sum(1 for x in boots if x <= 0.0) / n_boot
    p_ge = sum(1 for x in boots if x >= 0.0) / n_boot
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "mean_diff_b_minus_a": round(point, 4),
        "ci_lo": round(lo, 4),
        "ci_hi": round(hi, 4),
        "n_pairs": len(deltas),
        "n_books": n_books,
        "p_two_sided": round(p_two, 4),
    }


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    if not pvals:
        return {}
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    running_max = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, p * (m - i))
        running_max = max(running_max, adj)
        out[k] = round(running_max, 4)
    return out


def _as_float(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)) and math.isfinite(v):
        return float(v)
    return None


def _is_clean(r: dict[str, Any]) -> bool:
    if r.get("status") != "ok":
        return False
    if r.get("degenerate") or r.get("empty_output"):
        return False
    if "clean" in r and isinstance(r["clean"], bool):
        return r["clean"]
    return not bool(r.get("has_artifacts"))


def _has_cjk(r: dict[str, Any], trace_dir: Path | None) -> bool:
    if isinstance(r.get("cjk_chars"), (int, float)):
        return r["cjk_chars"] > 0
    if isinstance(r.get("cjk_count"), (int, float)):
        return r["cjk_count"] > 0
    if trace_dir is not None:
        tf = trace_dir / f"{r.get('sample_uid')}.json"
        if tf.is_file():
            try:
                td = json.loads(tf.read_text(encoding="utf-8"))
                txt = str(td.get("clean_summary") or "")
                return bool(CJK_RE.search(txt))
            except Exception:
                pass
    return False


def _trace_summary(trace_dir: Path, uid: str) -> str:
    tf = trace_dir / f"{uid}.json"
    if not tf.is_file():
        return ""
    try:
        return str(json.loads(tf.read_text(encoding="utf-8")).get("clean_summary") or "")
    except Exception:
        return ""


def _parse_gpu_vram(csv_path: Path) -> tuple[float | None, float | None]:
    if not csv_path.is_file():
        return (None, None)
    vals: list[float] = []
    with csv_path.open("r", encoding="utf-8", errors="replace") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if not header:
            return (None, None)
        idx = next((i for i, h in enumerate(header) if "memory.used" in h.lower()), None)
        if idx is None:
            return (None, None)
        for row in reader:
            if idx >= len(row):
                continue
            m = re.search(r"([0-9]+(?:\.[0-9]+)?)", row[idx])
            if m:
                vals.append(float(m.group(1)))
    if not vals:
        return (None, None)
    return (round(statistics.mean(vals), 1), round(max(vals), 1))


def summarize_perf(out: Path, model_id: str, rounds: int) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for c in (1, 8):
        by_mode: dict[str, list[float]] = defaultdict(list)
        all_lats: list[float] = []
        vram_peaks: list[float] = []
        for rno in range(1, rounds + 1):
            pdir = out / "perf" / model_id / f"c{c}_r{rno}"
            for row in load_jsonl(pdir / "results.jsonl"):
                if row.get("status") == "ok" and _as_float(row.get("latency_s")) is not None:
                    lat = float(row["latency_s"])
                    by_mode[str(row.get("mode"))].append(lat)
                    all_lats.append(lat)
            _, peak = _parse_gpu_vram(pdir / "gpu_monitor.csv")
            if peak is not None:
                vram_peaks.append(peak)
        res[f"c{c}"] = {
            "n_ok": len(all_lats),
            "p50_s": round(pct(all_lats, 0.50), 2) if all_lats else None,
            "p95_s": round(pct(all_lats, 0.95), 2) if all_lats else None,
            "by_mode_p50_p95": {
                m: {"p50_s": round(pct(xs, 0.50), 2), "p95_s": round(pct(xs, 0.95), 2), "n": len(xs)}
                for m, xs in sorted(by_mode.items())
            },
            "gpu_vram_peak_mib": round(max(vram_peaks), 1) if vram_peaks else None,
        }
    return res


def merge_runs(out: Path, skip_validate: bool = False, allow_incomplete: bool = False) -> dict[str, Any]:
    cfg = json.loads((out / "compare_config.json").read_text(encoding="utf-8"))
    model_a = cfg["model_a"]
    model_b = cfg["model_b"]
    profile = cfg["profile"]
    manifest = out / ("smoke_subset/smoke_subset.json" if profile == "smoke" else "manifest_base.json")
    perf_manifest = out / "perf_subset/perf_subset.json"
    rounds = 1 if profile == "smoke" else int(cfg.get("perf_rounds", 2))

    traces_out = out / "artifacts" / "traces"
    traces_out.mkdir(parents=True, exist_ok=True)
    merged_lines: list[str] = []
    meta_models: list[dict[str, Any]] = []

    for m in (model_a, model_b):
        mid = m["id"]
        mdir = out / "checkpoints" / mid
        if not allow_incomplete and not (mdir / ".done").is_file():
            raise ValueError(f"Checkpoint run not completed: {mid} ({mdir / '.done'} missing)")
        qdir = mdir / "quality"
        if not (qdir / "results.jsonl").is_file():
            raise ValueError(f"Missing quality results: {qdir / 'results.jsonl'}")
        if not skip_validate and not allow_incomplete:
            validate_results(qdir, manifest, [f"booksum_v3:{mid}"], list(QUALITY_MODES), exact=True)
        for rno in range(1, rounds + 1):
            for c in (1, 8):
                pdir = out / "perf" / mid / f"c{c}_r{rno}"
                if not pdir.is_dir():
                    continue
                if not allow_incomplete and not (pdir / ".done").is_file():
                    raise ValueError(f"Incomplete perf block: {pdir}")
                if not skip_validate and not allow_incomplete:
                    validate_results(pdir, perf_manifest, [f"booksum_v3:{mid}"], list(PERF_MODES), exact=True)
        merged_lines.extend(ln for ln in (qdir / "results.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
        if (qdir / "artifacts" / "traces").is_dir():
            shutil.copytree(qdir / "artifacts" / "traces", traces_out, dirs_exist_ok=True)
        meta_models.append(m)

    (out / "results.jsonl").write_text("\n".join(merged_lines) + "\n", encoding="utf-8")
    shutil.copy2(manifest, out / "manifest.json")
    if (out / "base_run_meta.json").is_file():
        shutil.copy2(out / "base_run_meta.json", out / "run_meta.json")
    arena_meta = {
        "models": [m["id"] for m in meta_models],
        "model_specs": meta_models,
        "measurement": "warm served endpoints",
        "decider_mode": cfg.get("decider_mode", "off"),
        "profile": profile,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    (out / "arena_meta.json").write_text(json.dumps(arena_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Merged {len(merged_lines)} records across {[m['id'] for m in meta_models]} -> {out / 'results.jsonl'}")
    return cfg


def build_stats_and_report(out: Path) -> None:
    cfg = json.loads((out / "compare_config.json").read_text(encoding="utf-8"))
    a_info, b_info = cfg["model_a"], cfg["model_b"]
    a_lbl, b_lbl = a_info["label"], b_info["label"]
    a_id, b_id = a_info["id"], b_info["id"]
    profile = cfg["profile"]
    rounds = 1 if profile == "smoke" else int(cfg.get("perf_rounds", 2))

    rows = load_jsonl(out / "results.jsonl")
    traces_dir = out / "artifacts" / "traces"
    bge_rows = {r["sample_uid"]: r for r in load_jsonl(out / "bge_coverage.jsonl")}

    a_map = {pair_key(r): r for r in rows if r.get("system") == f"booksum_v3:{a_id}"}
    b_map = {pair_key(r): r for r in rows if r.get("system") == f"booksum_v3:{b_id}"}
    matched_keys = sorted(set(a_map) & set(b_map))
    if not matched_keys:
        raise ValueError(f"No matched pairs found between {a_id} and {b_id}")

    # Binary metrics + Wilson CIs + exact McNemar
    binary_defs = {
        "ok": lambda r: r.get("status") == "ok",
        "clean": _is_clean,
        "truncated": lambda r: bool(r.get("truncated")),
        "degenerate": lambda r: bool(r.get("degenerate")),
        "cjk_hit": lambda r: _has_cjk(r, traces_dir),
    }
    binary_stats: dict[str, Any] = {}
    raw_pvals: dict[str, float] = {}
    for name, fn in binary_defs.items():
        n = len(matched_keys)
        ka = kb = a_only = b_only = 0
        for k in matched_keys:
            va, vb = bool(fn(a_map[k])), bool(fn(b_map[k]))
            ka += int(va)
            kb += int(vb)
            if va and not vb:
                a_only += 1
            elif vb and not va:
                b_only += 1
        wa, wb = wilson_ci(ka, n), wilson_ci(kb, n)
        pval = mcnemar_exact(a_only, b_only)
        raw_pvals[f"bin_{name}"] = pval
        binary_stats[name] = {
            "n": n,
            a_lbl: {"k": ka, "rate": round(wa[0], 4), "ci_lo": round(wa[1], 4), "ci_hi": round(wa[2], 4)},
            b_lbl: {"k": kb, "rate": round(wb[0], 4), "ci_lo": round(wb[1], 4), "ci_hi": round(wb[2], 4)},
            "delta_b_minus_a": round(wb[0] - wa[0], 4),
            "discordant_a_only": a_only,
            "discordant_b_only": b_only,
            "mcnemar_p": round(pval, 4),
        }

    # Continuous paired metrics (book-clustered bootstrap 95% CI)
    cont_defs: list[tuple[str, Any]] = [
        ("latency_s", lambda r: _as_float(r.get("latency_s"))),
        ("total_tokens", lambda r: _as_float(r.get("total_tokens"))),
        ("out_words", lambda r: _as_float(r.get("out_words"))),
        ("length_mape", lambda r: _as_float(r.get("length_mape") if r.get("length_mape") is not None else r.get("length_rel_err"))),
    ]
    cont_stats: dict[str, Any] = {}
    for name, fn in cont_defs:
        xs_a: list[float] = []
        xs_b: list[float] = []
        deltas: list[float] = []
        bids: list[str] = []
        for k in matched_keys:
            va, vb = fn(a_map[k]), fn(b_map[k])
            if va is None or vb is None:
                continue
            xs_a.append(va)
            xs_b.append(vb)
            deltas.append(vb - va)
            bids.append(k[0])
        if deltas:
            ci = book_clustered_bootstrap_ci(deltas, bids)
            raw_pvals[f"cont_{name}"] = ci["p_two_sided"]
            cont_stats[name] = {
                a_lbl: round(statistics.mean(xs_a), 3),
                b_lbl: round(statistics.mean(xs_b), 3),
                **ci,
            }

    # BGE coverage paired deltas (Mode 2 sequential)
    bge_stats: dict[str, Any] = {}
    for field in ("head_cov", "mid_cov", "tail_cov", "min_section_cov"):
        xs_a, xs_b, deltas, bids = [], [], [], []
        for k in matched_keys:
            ra, rb = a_map[k], b_map[k]
            ba, bb = bge_rows.get(ra.get("sample_uid")), bge_rows.get(rb.get("sample_uid"))
            if not ba or not bb:
                continue
            va, vb = _as_float(ba.get(field)), _as_float(bb.get(field))
            if va is None or vb is None:
                continue
            xs_a.append(va)
            xs_b.append(vb)
            deltas.append(vb - va)
            bids.append(k[0])
        if deltas:
            ci = book_clustered_bootstrap_ci(deltas, bids)
            raw_pvals[f"bge_{field}"] = ci["p_two_sided"]
            bge_stats[field] = {
                a_lbl: round(statistics.mean(xs_a), 4),
                b_lbl: round(statistics.mean(xs_b), 4),
                **ci,
            }

    holm = holm_adjust(raw_pvals)

    # Per-mode latency & token breakdown
    by_mode: dict[str, Any] = {}
    for mode in sorted({k[1] for k in matched_keys}):
        mkeys = [k for k in matched_keys if k[1] == mode]
        la = [float(a_map[k]["latency_s"]) for k in mkeys if _as_float(a_map[k].get("latency_s")) is not None]
        lb = [float(b_map[k]["latency_s"]) for k in mkeys if _as_float(b_map[k].get("latency_s")) is not None]
        ta = [int(a_map[k]["truncated"]) for k in mkeys if a_map[k].get("truncated") is not None]
        tb = [int(b_map[k]["truncated"]) for k in mkeys if b_map[k].get("truncated") is not None]
        by_mode[mode] = {
            "n_pairs": len(mkeys),
            f"{a_lbl}_p50_s": round(pct(la, 0.50), 2) if la else None,
            f"{a_lbl}_p95_s": round(pct(la, 0.95), 2) if la else None,
            f"{b_lbl}_p50_s": round(pct(lb, 0.50), 2) if lb else None,
            f"{b_lbl}_p95_s": round(pct(lb, 0.95), 2) if lb else None,
            f"{a_lbl}_trunc_rate": round(sum(ta) / len(ta), 4) if ta else None,
            f"{b_lbl}_trunc_rate": round(sum(tb) / len(tb), 4) if tb else None,
        }

    # Perf block summaries
    perf_summary = {
        a_lbl: summarize_perf(out, a_id, rounds),
        b_lbl: summarize_perf(out, b_id, rounds),
    }

    # Optional Track A probe summary
    probe_summary = None
    probe_file = out / "probe" / "summary.json"
    if probe_file.is_file():
        probe_summary = json.loads(probe_file.read_text(encoding="utf-8"))

    # Blind AB/BA pairwise bundle for Track D semantic judging / human audit
    rng = random.Random(42)
    blind_path = out / "blind_booksum_ab.jsonl"
    n_pairs_written = 0
    with blind_path.open("w", encoding="utf-8") as bf:
        for k in matched_keys:
            ra, rb = a_map[k], b_map[k]
            if ra.get("status") != "ok" or rb.get("status") != "ok":
                continue
            sa = _trace_summary(traces_dir, str(ra.get("sample_uid")))
            sb = _trace_summary(traces_dir, str(rb.get("sample_uid")))
            if not sa or not sb:
                continue
            for order in ("AB", "BA"):
                rec = {
                    "pair_id": f"{k[0]}__{k[1]}__{k[2] or 'main'}__{order}",
                    "book_id": k[0],
                    "book": ra.get("book"),
                    "split": ra.get("split"),
                    "mode": k[1],
                    "probe_id": k[2],
                    "order": order,
                    "nonce": rng.randint(1000, 9999),
                    "response_A": sa if order == "AB" else sb,
                    "response_B": sb if order == "AB" else sa,
                    "map_A": a_lbl if order == "AB" else b_lbl,
                    "map_B": b_lbl if order == "AB" else a_lbl,
                }
                bf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_pairs_written += 1

    # Automated Go/No-Go checklist for candidate B vs baseline A
    gates = {
        "ok_rate_ge_95": binary_stats["ok"][b_lbl]["rate"] >= 0.95,
        "clean_rate_ge_98": binary_stats["clean"][b_lbl]["rate"] >= 0.98,
        "truncation_le_2pct": binary_stats["truncated"][b_lbl]["rate"] <= 0.02,
        "no_severe_cjk_regression": binary_stats["cjk_hit"]["delta_b_minus_a"] <= 0.03,
        "no_severe_bge_min_cov_drop": (bge_stats.get("min_section_cov", {}).get("mean_diff_b_minus_a", 0.0) >= -0.02),
    }
    passed_gates = sum(1 for v in gates.values() if v)
    verdict = "GO (đạt toàn bộ gate tự động)" if passed_gates == len(gates) else (
        "CONDITIONAL (cần xem kỹ judge AB/BA & mục rớt)" if passed_gates >= len(gates) - 1 else "NO-GO (chưa đạt ngưỡng chất lượng/ổn định)"
    )

    stats = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "profile": profile,
        "decider_mode": cfg.get("decider_mode", "off"),
        "baseline_a": a_info,
        "candidate_b": b_info,
        "matched_pairs": len(matched_keys),
        "binary_metrics": binary_stats,
        "continuous_metrics": cont_stats,
        "bge_coverage": bge_stats,
        "holm_adjusted_p": holm,
        "by_mode": by_mode,
        "perf_summary": perf_summary,
        "probe_summary_present": probe_summary is not None,
        "blind_ab_records": n_pairs_written,
        "decision_gates": gates,
        "verdict_auto_only": verdict,
    }
    (out / "compare_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Render Markdown Report
    md: list[str] = [
        f"# Báo cáo So sánh Toàn diện 2 Checkpoint: `{a_lbl}` (A) vs `{b_lbl}` (B)",
        "",
        f"- **Generated (UTC):** `{stats['generated_utc']}` · **Profile:** `{profile}` · **Decider:** `{stats['decider_mode']}`",
        f"- **Baseline A (`{a_lbl}`):** model `{a_id}` · `enable_thinking={a_info.get('enable_thinking')}` · `{a_info.get('url')}`",
        f"- **Candidate B (`{b_lbl}`):** model `{b_id}` · `enable_thinking={b_info.get('enable_thinking')}` · `{b_info.get('url')}`",
        f"- **Cặp đối chiếu ghép đôi:** `{len(matched_keys)}` samples · **Blind AB/BA:** `{n_pairs_written}` records (`blind_booksum_ab.jsonl`)",
        f"- **Kết luận tự động (chưa gồm Judge ngữ nghĩa):** **{verdict}**",
        "",
    ]

    if probe_summary:
        md += [
            "## 1. Track A — Trần Kỹ thuật (`probe_model_ceilings.py`)",
            "",
            "| Chỉ số | " + " | ".join(f"`{s['label']}`" for s in probe_summary["summaries"]) + " |",
            "|---|" + "|".join("---:" for _ in probe_summary["summaries"]) + "|",
            "| **OVERALL** | " + " | ".join(f"**{s['overall_passed']}/{s['overall_total']} ({s['overall_pass_rate']*100:.1f}%)**" for s in probe_summary["summaries"]) + " |",
        ]
        pdims = sorted({d for s in probe_summary["summaries"] for d in s["dimensions"]})
        for d in pdims:
            cells = []
            for s in probe_summary["summaries"]:
                inf = s["dimensions"].get(d)
                cells.append(f"{inf['passed']}/{inf['total']} ({inf['pass_rate']*100:.0f}%)" if inf else "—")
            md.append(f"| `{d}` | " + " | ".join(cells) + " |")
        md.append("")

    md += [
        "## 2. Track B — Pipeline BookSum: Chỉ số Nhị phân (Wilson 95% CI + Exact McNemar)",
        "",
        f"| Chỉ số | `{a_lbl}` (95% CI) | `{b_lbl}` (95% CI) | Δ (B − A) | A-only / B-only | p (McNemar) | p_holm |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, info in binary_stats.items():
        va, vb = info[a_lbl], info[b_lbl]
        md.append(
            f"| `{name}` | {va['rate']*100:.1f}% [{va['ci_lo']*100:.1f}–{va['ci_hi']*100:.1f}] "
            f"| {vb['rate']*100:.1f}% [{vb['ci_lo']*100:.1f}–{vb['ci_hi']*100:.1f}] "
            f"| {info['delta_b_minus_a']*100:+.1f}pp | {info['discordant_a_only']} / {info['discordant_b_only']} "
            f"| {info['mcnemar_p']:.4f} | {holm.get(f'bin_{name}', 1.0):.4f} |"
        )

    md += [
        "",
        "## 3. Track B — Chi phí Token, Độ trễ & Độ dài (Book-Clustered Bootstrap 95% CI)",
        "",
        f"| Chỉ số | `{a_lbl}` (mean) | `{b_lbl}` (mean) | Δ (B − A) [95% CI] | p_boot | p_holm |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, info in cont_stats.items():
        md.append(
            f"| `{name}` | {info[a_lbl]:.3f} | {info[b_lbl]:.3f} "
            f"| {info['mean_diff_b_minus_a']:+.3f} [{info['ci_lo']:+.3f}, {info['ci_hi']:+.3f}] "
            f"| {info['p_two_sided']:.4f} | {holm.get(f'cont_{name}', 1.0):.4f} |"
        )

    if bge_stats:
        md += [
            "",
            "## 4. Độ bao phủ Ngữ nghĩa BGE-M3 (Mode 2 Sequential)",
            "",
            f"| Chỉ số | `{a_lbl}` | `{b_lbl}` | Δ (B − A) [95% CI] | p_boot | p_holm |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for field, info in bge_stats.items():
            md.append(
                f"| `{field}` | {info[a_lbl]:.4f} | {info[b_lbl]:.4f} "
                f"| {info['mean_diff_b_minus_a']:+.4f} [{info['ci_lo']:+.4f}, {info['ci_hi']:+.4f}] "
                f"| {info['p_two_sided']:.4f} | {holm.get(f'bge_{field}', 1.0):.4f} |"
            )

    md += [
        "",
        "## 5. Phân rã theo Mode (Track B Quality Run)",
        "",
        f"| Mode | n | `{a_lbl}` p50/p95 | `{b_lbl}` p50/p95 | `{a_lbl}` trunc | `{b_lbl}` trunc |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, info in by_mode.items():
        md.append(
            f"| `{mode}` | {info['n_pairs']} "
            f"| {info[f'{a_lbl}_p50_s']}s / {info[f'{a_lbl}_p95_s']}s "
            f"| {info[f'{b_lbl}_p50_s']}s / {info[f'{b_lbl}_p95_s']}s "
            f"| {info[f'{a_lbl}_trunc_rate']} | {info[f'{b_lbl}_trunc_rate']} |"
        )

    md += [
        "",
        "## 6. Track C — Khối Perf có Kiểm soát (Warm-up riêng, GPU telemetry)",
        "",
        f"| Concurrency | `{a_lbl}` p50/p95 (VRAM peak) | `{b_lbl}` p50/p95 (VRAM peak) |",
        "|---|---:|---:|",
    ]
    for ckey in ("c1", "c8"):
        pa = perf_summary[a_lbl].get(ckey, {})
        pb = perf_summary[b_lbl].get(ckey, {})
        if not pa.get("n_ok") and not pb.get("n_ok"):
            continue
        md.append(
            f"| `{ckey}` | {pa.get('p50_s')}s / {pa.get('p95_s')}s ({pa.get('gpu_vram_peak_mib')} MiB) "
            f"| {pb.get('p50_s')}s / {pb.get('p95_s')}s ({pb.get('gpu_vram_peak_mib')} MiB) |"
        )

    md += [
        "",
        "## 7. Ma trận Quyết định Tự động (Candidate B vs Baseline A)",
        "",
        "| Gate | Trạng thái |",
        "|---|---|",
    ]
    for gk, gv in gates.items():
        md.append(f"| `{gk}` | {'PASS' if gv else 'FAIL'} |")
    md += [
        "",
        "> **Bước kế tiếp để chốt kết luận ngữ nghĩa:** chấm `judge_bundle/judge_tasks.jsonl` (Luna pointwise + human audit) hoặc `blind_booksum_ab.jsonl` (pairwise `AB/BA` hoán đổi vị trí) trước khi chuyển production.",
        "",
    ]

    (out / "compare_report.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote compare_stats.json, compare_report.md, and {n_pairs_written} blind AB/BA records -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    pm = sub.add_parser("merge", help="Merge checkpoint quality runs into arena-compatible layout")
    pm.add_argument("--out-dir", type=Path, required=True)
    pm.add_argument("--skip-validate", action="store_true")
    pm.add_argument("--allow-incomplete", action="store_true", help="Merge partial runs missing .done (still requires quality/results.jsonl)")
    pr = sub.add_parser("report", help="Compute paired statistics & render compare_report.md")
    pr.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    out = args.out_dir.resolve()
    if args.cmd == "merge":
        merge_runs(out, skip_validate=args.skip_validate, allow_incomplete=args.allow_incomplete)
    else:
        build_stats_and_report(out)


if __name__ == "__main__":
    main()
