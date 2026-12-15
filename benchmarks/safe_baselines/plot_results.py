#!/usr/bin/env python3
"""Plot multi-tier BookSum baseline evaluation charts from summary_report.json / results.jsonl."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BUCKET_ORDER = ["<4K", "4K-16K", "16K-32K", "32K-128K", ">128K"]
PALETTE = ["#2563EB", "#D97706", "#059669", "#DC2626", "#7C3AED", "#0891B2"]


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _short_sys(name: str) -> str:
    return name.split(":")[0] if ":" in name else name


def plot_bucket_reliability_latency(report: dict[str, Any], out_path: Path) -> None:
    buckets_rows = report.get("by_bucket") or []
    if not buckets_rows:
        return
    systems = sorted({r["system"] for r in buckets_rows})
    idx = {(r["system"], r["bucket"]): r for r in buckets_rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    x = np.arange(len(BUCKET_ORDER))
    width = 0.8 / max(1, len(systems))

    for i, sys_name in enumerate(systems):
        color = PALETTE[i % len(PALETTE)]
        offset = (i - (len(systems) - 1) / 2) * width
        ok_rates = [100.0 * (idx.get((sys_name, b), {}).get("ok_rate") or 0.0) for b in BUCKET_ORDER]
        ax1.bar(x + offset, ok_rates, width=width, label=_short_sys(sys_name), color=color, alpha=0.9)

        lat_x, lat_y = [], []
        for j, b in enumerate(BUCKET_ORDER):
            val = idx.get((sys_name, b), {}).get("p50_latency_s")
            if val is not None:
                lat_x.append(j)
                lat_y.append(val)
        if lat_x:
            ax2.plot(lat_x, lat_y, marker="o", linewidth=2, label=_short_sys(sys_name), color=color)

    ax1.set_xticks(x)
    ax1.set_xticklabels(BUCKET_ORDER)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("OK Rate (%)")
    ax1.set_title("Reliability by Book Length Bucket")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=False, fontsize=9)

    ax2.set_xticks(x)
    ax2.set_xticklabels(BUCKET_ORDER)
    ax2.set_ylabel("p50 Latency (seconds)")
    ax2.set_title("p50 Latency by Book Length Bucket")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_bge_hmt(report: dict[str, Any], out_path: Path) -> None:
    rows = [r for r in (report.get("systems") or []) if r.get("avg_bge_head_cov") is not None]
    if not rows:
        return

    labels = [f"{_short_sys(r['system'])}\n({r['split']}/{r['mode']})" for r in rows]
    head = [r["avg_bge_head_cov"] for r in rows]
    mid = [r["avg_bge_mid_cov"] for r in rows]
    tail = [r["avg_bge_tail_cov"] for r in rows]

    x = np.arange(len(labels))
    w = 0.25
    fig, ax = plt.subplots(figsize=(max(7, len(labels) * 2.1), 4.8), dpi=160)
    b1 = ax.bar(x - w, head, width=w, label="Head", color="#2563EB")
    b2 = ax.bar(x, mid, width=w, label="Middle", color="#059669")
    b3 = ax.bar(x + w, tail, width=w, label="Tail", color="#D97706")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.01, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Cosine Similarity (BGE-M3)")
    ax.set_title("Head / Middle / Tail Semantic Coverage")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_luna_dimensions(report: dict[str, Any], out_path: Path) -> None:
    rows = [r for r in (report.get("systems") or []) if (r.get("luna_scored_n") or 0) > 0]
    if not rows:
        return

    dims = [
        ("avg_luna_completeness", "Completeness"),
        ("avg_luna_faithfulness", "Faithfulness"),
        ("avg_luna_readability", "Readability"),
        ("avg_luna_conciseness", "Conciseness"),
        ("avg_luna_vi_naturalness", "Vi Naturalness"),
    ]
    if any(r.get("avg_luna_neutrality") is not None for r in rows):
        dims.append(("avg_luna_neutrality", "Neutrality"))

    x = np.arange(len(dims))
    w = 0.8 / max(1, len(rows))
    fig, ax = plt.subplots(figsize=(10, 5), dpi=160)

    for i, r in enumerate(rows):
        color = PALETTE[i % len(PALETTE)]
        offset = (i - (len(rows) - 1) / 2) * w
        vals = [r.get(k) or 0.0 for k, _ in dims]
        lbl = f"{_short_sys(r['system'])} ({r['split']}/{r['mode']}, n={r['luna_scored_n']})"
        bars = ax.bar(x + offset, vals, width=w, label=lbl, color=color, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=8)

    ax.axhline(3.0, color="#9CA3AF", linestyle=":", linewidth=1)
    ax.axhline(4.0, color="#6B7280", linestyle="--", linewidth=1)
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in dims], fontsize=9.5)
    ax.set_ylim(0, 5.4)
    ax.set_ylabel("GPT Luna Score (1 - 5)")
    ax.set_title("Tier-4 LLM-as-a-Judge Quality Breakdown")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(frameon=False, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_tradeoff(report: dict[str, Any], out_path: Path) -> None:
    rows = [
        r for r in (report.get("systems") or [])
        if r.get("p50_latency_s") is not None and (r.get("luna_scored_n") or 0) > 0
    ]
    if not rows:
        return

    fig, ax = plt.subplots(figsize=(7.5, 5), dpi=160)
    for i, r in enumerate(rows):
        vals = [
            r.get(k) for k in (
                "avg_luna_completeness",
                "avg_luna_faithfulness",
                "avg_luna_readability",
                "avg_luna_conciseness",
                "avg_luna_vi_naturalness",
            ) if r.get(k) is not None
        ]
        if not vals:
            continue
        luna_avg = sum(vals) / len(vals)
        lat = r["p50_latency_s"]
        ok_rate = r.get("ok_rate") or 0.0
        color = PALETTE[i % len(PALETTE)]
        ax.scatter(lat, luna_avg, s=180 + 420 * ok_rate, color=color, alpha=0.85, edgecolors="black", linewidth=0.8)
        ax.annotate(
            f"{_short_sys(r['system'])} ({r['mode']})\nOK={ok_rate*100:.0f}%, Luna={luna_avg:.2f}",
            (lat, luna_avg),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=8.5,
        )

    ax.set_xlabel("p50 Latency (s) — lower is better")
    ax.set_ylabel("Luna Avg Score (1–5) — higher is better")
    ax.set_title("Quality vs. Latency Tradeoff (bubble size = OK Rate)")
    ax.set_ylim(1.5, 5.0)
    ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, required=True, help="Directory containing summary_report.json (e.g. out-dir or judge_bundle)")
    ap.add_argument("--plots-dir", type=Path, default=None, help="Output directory for PNG charts (default: <dir>/plots)")
    args = ap.parse_args()

    report_path = args.dir / "summary_report.json"
    if not report_path.exists():
        raise FileNotFoundError(f"Missing {report_path}. Run recompute_metrics.py or luna_judge.py first.")
    report = _load_json(report_path)

    plots_dir = args.plots_dir or (args.dir / "plots")
    plots_dir.mkdir(parents=True, exist_ok=True)

    outputs: list[Path] = []
    for fname, fn in (
        ("01_reliability_latency_by_bucket.png", plot_bucket_reliability_latency),
        ("02_bge_coverage_hmt.png", plot_bge_hmt),
        ("03_luna_dimensions.png", plot_luna_dimensions),
        ("04_quality_vs_latency_tradeoff.png", plot_tradeoff),
    ):
        p = plots_dir / fname
        fn(report, p)
        if p.exists():
            outputs.append(p)

    print(f"Generated {len(outputs)} charts in {plots_dir}:")
    for p in outputs:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
