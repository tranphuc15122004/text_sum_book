#!/usr/bin/env python3
"""Plot comprehensive 4-tier BookSum baseline evaluation charts (10 figures)."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BUCKET_ORDER = ["<4K", "4K-16K", "16K-32K", "32K-128K", ">128K"]
MODE_ORDER = ["generic_seq", "intro", "aspect", "query"]
PALETTE = ["#2563EB", "#D97706", "#059669", "#DC2626", "#7C3AED", "#0891B2"]

SYS_COLORS = {
    "anhha_acc": "#2563EB",
    "anhha_think": "#D97706",
    "summ_infer": "#059669",
    "summ_infer_decider": "#0D9488",
    "anhha_long_sum": "#DC2626",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _short_sys(name: str) -> str:
    return name.split(":")[0] if ":" in name else name


def _sys_color(name: str, fallback_idx: int = 0) -> str:
    return SYS_COLORS.get(_short_sys(name), PALETTE[fallback_idx % len(PALETTE)])


def _ranked_offsets(val_map: dict[tuple[str, Any], float], keys_x: list[Any], systems: list[str]) -> dict[tuple[str, Any], tuple[int, int]]:
    out: dict[tuple[str, Any], tuple[int, int]] = {}
    for xk in keys_x:
        peers = sorted([(val_map[(s, xk)], s) for s in systems if (s, xk) in val_map], key=lambda item: (item[0], item[1]))
        n = len(peers)
        for rank, (_, s) in enumerate(peers):
            if n == 1:
                out[(s, xk)] = (0, 8)
            elif rank == n - 1:
                out[(s, xk)] = (0, 9)
            elif rank == 0:
                out[(s, xk)] = (0, -14)
            else:
                out[(s, xk)] = (16, 2)
    return out


# 1. Reliability & p50 Latency by Bucket
def plot_01_reliability_latency(report: dict[str, Any], out_path: Path) -> None:
    buckets_rows = report.get("by_bucket") or []
    if not buckets_rows:
        return
    systems = sorted({r["system"] for r in buckets_rows})
    idx = {(r["system"], r["bucket"]): r for r in buckets_rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.3), dpi=160)
    x = np.arange(len(BUCKET_ORDER))
    width = 0.8 / max(1, len(systems))

    lat_map: dict[tuple[str, Any], float] = {}
    for s in systems:
        for b in BUCKET_ORDER:
            v = idx.get((s, b), {}).get("p50_latency_s")
            if v is not None:
                lat_map[(s, b)] = v
    lat_offs = _ranked_offsets(lat_map, BUCKET_ORDER, systems)

    for i, sys_name in enumerate(systems):
        color = _sys_color(sys_name, i)
        offset = (i - (len(systems) - 1) / 2) * width
        ok_rates = [100.0 * (idx.get((sys_name, b), {}).get("ok_rate") or 0.0) for b in BUCKET_ORDER]
        bars = ax1.bar(x + offset, ok_rates, width=width, label=_short_sys(sys_name), color=color, alpha=0.9)
        for bar, val in zip(bars, ok_rates):
            if val > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.0f}", ha="center", va="bottom", fontsize=7.2)

        lx, ly, lb = [], [], []
        for j, b in enumerate(BUCKET_ORDER):
            if (sys_name, b) in lat_map:
                lx.append(j)
                ly.append(lat_map[(sys_name, b)])
                lb.append(b)
        if lx:
            ax2.plot(lx, ly, marker="o", linewidth=2.2, label=_short_sys(sys_name), color=color)
            for px, py, b in zip(lx, ly, lb):
                xo, yo = lat_offs[(sys_name, b)]
                ax2.annotate(f"{py:.1f}s", (px, py), textcoords="offset points", xytext=(xo, yo), ha="center", fontsize=7.8, color=color)

    ax1.set_xticks(x)
    ax1.set_xticklabels(BUCKET_ORDER)
    ax1.set_ylim(0, 128)
    ax1.set_ylabel("OK Rate (%)")
    ax1.set_title("Tier 1: Reliability by Length Bucket (All Modes)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=min(4, len(systems)))

    ax2.set_xticks(x)
    ax2.set_xticklabels(BUCKET_ORDER)
    ax2.set_xlim(-0.45, len(BUCKET_ORDER) - 0.55)
    y_top = ax2.get_ylim()[1]
    ax2.set_ylim(-max(18.0, y_top * 0.08), y_top * 1.15)
    ax2.set_ylabel("p50 Latency (seconds)")
    ax2.set_title("Tier 1: p50 Latency by Length Bucket")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 2. Efficiency: Calls, Speed (s/10K tok), p50 vs p95
def plot_02_efficiency(report: dict[str, Any], out_path: Path) -> None:
    rows = [r for r in (report.get("systems") or []) if (r.get("ok") or 0) > 0]
    if not rows:
        return
    systems = sorted({r["system"] for r in rows})
    modes = [m for m in MODE_ORDER if any(r["mode"] == m for r in rows)]
    idx = {(r["system"], r["mode"]): r for r in rows}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16, 4.8), dpi=160)
    x = np.arange(len(modes))
    w = 0.78 / max(1, len(systems))

    for i, s in enumerate(systems):
        c = _sys_color(s, i)
        off = (i - (len(systems) - 1) / 2) * w
        calls = [idx.get((s, m), {}).get("avg_llm_calls") or 0.0 for m in modes]
        spd = [idx.get((s, m), {}).get("avg_sec_per_10k_tok") or 0.0 for m in modes]
        b1 = ax1.bar(x + off, calls, width=w, label=_short_sys(s), color=c, alpha=0.9)
        b2 = ax2.bar(x + off, spd, width=w, label=_short_sys(s), color=c, alpha=0.9)
        for bar, v in zip(b1, calls):
            if v > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)
        for bar, v in zip(b2, spd):
            if v > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(modes)
    ax1.set_ylim(0, max([r.get("avg_llm_calls") or 0 for r in rows] + [10]) * 1.2)
    ax1.set_ylabel("Mean LLM Calls / Book")
    ax1.set_title("LLM Call Volume by System & Mode")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    ax2.set_xticks(x)
    ax2.set_xticklabels(modes)
    ax2.set_ylim(0, max([r.get("avg_sec_per_10k_tok") or 0 for r in rows] + [10]) * 1.2)
    ax2.set_ylabel("Seconds / 10K Input Tokens")
    ax2.set_title("Processing Speed (lower is faster)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    gen_rows = [r for r in rows if r["mode"] in ("generic_seq", "sequential") and r.get("p50_latency_s") is not None]
    if gen_rows:
        gx = np.arange(len(gen_rows))
        gw = 0.34
        p50 = [r["p50_latency_s"] for r in gen_rows]
        p95 = [r.get("p95_latency_s") or 0.0 for r in gen_rows]
        b50 = ax3.bar(gx - gw / 2, p50, width=gw, label="p50 Latency", color="#2563EB", alpha=0.9)
        b95 = ax3.bar(gx + gw / 2, p95, width=gw, label="p95 Latency", color="#DC2626", alpha=0.9)
        for bars in (b50, b95):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax3.text(bar.get_x() + bar.get_width() / 2, h + 6, f"{h:.1f}s", ha="center", va="bottom", fontsize=7.8)
        ax3.set_xticks(gx)
        ax3.set_xticklabels([f"{_short_sys(r['system'])}\n(n={r['ok']})" for r in gen_rows], fontsize=8.5)
        ax3.set_ylim(0, max(p95 + [50]) * 1.18)
        ax3.set_ylabel("Latency (seconds)")
        ax3.set_title("Tail Latency: p50 vs p95 (generic_seq)")
        ax3.grid(axis="y", linestyle="--", alpha=0.4)
        ax3.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 3. Tier 2 Deterministic Quality & Compliance (2x2 grid)
def plot_03_tier2_deterministic(report: dict[str, Any], out_path: Path) -> None:
    gen = sorted(
        [r for r in (report.get("systems") or []) if r.get("mode") in ("generic_seq", "sequential") and (r.get("ok") or 0) > 0],
        key=lambda r: _short_sys(r["system"]),
    )
    if not gen:
        return

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    ax11, ax12 = axes[0]
    ax21, ax22 = axes[1]

    labels = [f"{_short_sys(r['system'])}\n(n={r['ok']})" for r in gen]
    x = np.arange(len(gen))
    w = 0.34

    # Top-left: Clean vs Think Leaked (%)
    clean_pct = [100.0 * (r.get("clean_rate") or 0.0) for r in gen]
    leaked_pct = [100.0 * (r.get("think_leaked_count") or 0) / max(1, r["ok"]) for r in gen]
    for bars in (
        ax11.bar(x - w / 2, clean_pct, width=w, label="Clean Output (%)", color="#059669"),
        ax11.bar(x + w / 2, leaked_pct, width=w, label="Think Leaked (%)", color="#DC2626"),
    ):
        for bar in bars:
            h = bar.get_height()
            ax11.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.2)
    ax11.set_xticks(x)
    ax11.set_xticklabels(labels, fontsize=8.8)
    ax11.set_ylim(0, 122)
    ax11.set_ylabel("Percentage (%)")
    ax11.set_title("Output Hygiene: Clean vs <think> Tag Leakage (generic_seq)")
    ax11.grid(axis="y", linestyle="--", alpha=0.4)
    ax11.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)

    # Top-right: Length Compliance & MAPE (generic_seq + intro)
    len_rows = [r for r in (report.get("systems") or []) if r.get("avg_length_compliance") is not None]
    lx = np.arange(len(len_rows))
    comp_pct = [100.0 * (r["avg_length_compliance"] or 0.0) for r in len_rows]
    mape = [r.get("avg_length_mape") or 0.0 for r in len_rows]
    b_c = ax12.bar(lx - w / 2, comp_pct, width=w, label="Length Compliance (%)", color="#2563EB")
    b_m = ax12.bar(lx + w / 2, mape, width=w, label="Length MAPE (%)", color="#D97706")
    for bars in (b_c, b_m):
        for bar in bars:
            h = bar.get_height()
            ax12.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax12.set_xticks(lx)
    ax12.set_xticklabels([f"{_short_sys(r['system'])}\n({r['mode']})" for r in len_rows], fontsize=8.0)
    ax12.set_ylim(0, 122)
    ax12.set_ylabel("Percentage (%)")
    ax12.set_title("Length Control: Compliance vs Mean Error (MAPE)")
    ax12.grid(axis="y", linestyle="--", alpha=0.4)
    ax12.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)

    # Bottom-left: Redundancy & Unsupported / 100w
    red = [r.get("avg_redundancy_4gram") or 0.0 for r in gen]
    unsup = [r.get("avg_unsupported_per_100w") or 0.0 for r in gen]
    for bars in (
        ax21.bar(x - w / 2, red, width=w, label="4-gram Redundancy", color="#7C3AED"),
        ax21.bar(x + w / 2, unsup, width=w, label="Unsupported / 100 words", color="#D97706"),
    ):
        for bar in bars:
            h = bar.get_height()
            ax21.text(bar.get_x() + bar.get_width() / 2, h + 0.002, f"{h:.3f}", ha="center", va="bottom", fontsize=8.0)
    ax21.set_xticks(x)
    ax21.set_xticklabels(labels, fontsize=8.8)
    ax21.set_ylim(0, max(red + unsup + [0.05]) * 1.32)
    ax21.set_ylabel("Rate / Density (lower is better)")
    ax21.set_title("Deterministic Artifacts: Redundancy & Unsupported Entities")
    ax21.grid(axis="y", linestyle="--", alpha=0.4)
    ax21.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Bottom-right: Mode 2 Chapter Coverage & Order Preservation
    chap = [100.0 * (r.get("avg_mode2_chap_cov") or 0.0) for r in gen]
    order = [100.0 * (r.get("avg_mode2_order") or 0.0) if r.get("avg_mode2_order") is not None else 0.0 for r in gen]
    for bars in (
        ax22.bar(x - w / 2, chap, width=w, label="Chapter Coverage (%)", color="#0891B2"),
        ax22.bar(x + w / 2, order, width=w, label="Order Preservation (%)", color="#059669"),
    ):
        for bar in bars:
            h = bar.get_height()
            ax22.text(bar.get_x() + bar.get_width() / 2, h + 2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0)
    ax22.set_xticks(x)
    ax22.set_xticklabels(labels, fontsize=8.8)
    ax22.set_ylim(0, 122)
    ax22.set_ylabel("Percentage (%)")
    ax22.set_title("Book Structure Alignment (Mode 2 TOC Books)")
    ax22.grid(axis="y", linestyle="--", alpha=0.4)
    ax22.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 4. Tier 3: BGE-M3 H/M/T Overall + Middle & Tail by Bucket
def plot_04_bge_hmt(report: dict[str, Any], data_dir: Path, out_path: Path) -> None:
    rows = sorted(
        [r for r in (report.get("systems") or []) if r.get("avg_bge_head_cov") is not None and r.get("mode") in ("generic_seq", "sequential")],
        key=lambda r: _short_sys(r["system"]),
    )
    if not rows:
        return

    bge_rows = _load_jsonl(data_dir / "bge_coverage.jsonl")
    res_rows = _load_jsonl(data_dir / "results.jsonl")
    uid_info = {r.get("sample_uid"): r for r in res_rows if r.get("sample_uid")}

    bkt_grp: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    systems_bge: set[str] = set()
    for row in bge_rows:
        rec = uid_info.get(row.get("sample_uid"))
        if not rec or rec.get("mode") not in ("generic_seq", "sequential"):
            continue
        systems_bge.add(rec["system"])
        bkt_grp[(rec["system"], rec["bucket"])].append(row)
    systems_sorted = sorted(systems_bge)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)

    # Panel 1: Overall H/M/T
    labels = [f"{_short_sys(r['system'])}\n(n={r['ok']})" for r in rows]
    x = np.arange(len(labels))
    w = 0.25
    for bars in (
        ax1.bar(x - w, [r["avg_bge_head_cov"] for r in rows], width=w, label="Head (0-33%)", color="#2563EB"),
        ax1.bar(x, [r["avg_bge_mid_cov"] for r in rows], width=w, label="Middle (33-66%)", color="#059669"),
        ax1.bar(x + w, [r["avg_bge_tail_cov"] for r in rows], width=w, label="Tail (66-100%)", color="#D97706"),
    ):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=7.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.8)
    ax1.set_ylim(0, 0.92)
    ax1.set_ylabel("BGE-M3 Cosine Similarity")
    ax1.set_title("Overall Head / Middle / Tail Coverage")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Panel 2 & 3: Middle and Tail by Length Bucket
    bx = np.arange(len(BUCKET_ORDER))
    mid_map, tail_map = {}, {}
    for s in systems_sorted:
        for bkt in BUCKET_ORDER:
            sub = bkt_grp.get((s, bkt), [])
            if sub:
                mid_map[(s, bkt)] = sum(r["mid_cov"] for r in sub) / len(sub)
                tail_map[(s, bkt)] = sum(r["tail_cov"] for r in sub) / len(sub)
    mid_offs = _ranked_offsets(mid_map, BUCKET_ORDER, systems_sorted)
    tail_offs = _ranked_offsets(tail_map, BUCKET_ORDER, systems_sorted)

    for ax, vmap, offs, title in (
        (ax2, mid_map, mid_offs, "Middle (33-66%) Coverage by Length"),
        (ax3, tail_map, tail_offs, "Tail (66-100%) Coverage by Length"),
    ):
        for i, s in enumerate(systems_sorted):
            c = _sys_color(s, i)
            px, py, pb = [], [], []
            for j, bkt in enumerate(BUCKET_ORDER):
                if (s, bkt) in vmap:
                    px.append(j)
                    py.append(vmap[(s, bkt)])
                    pb.append(bkt)
            if px:
                ax.plot(px, py, marker="o", linewidth=2, label=_short_sys(s), color=c)
                for jx, jy, bkt in zip(px, py, pb):
                    xo, yo = offs[(s, bkt)]
                    ax.annotate(f"{jy:.3f}", (jx, jy), textcoords="offset points", xytext=(xo, yo), ha="center", fontsize=7.5, color=c)
        ax.set_xticks(bx)
        ax.set_xticklabels(BUCKET_ORDER, fontsize=8.5)
        ax.set_xlim(-0.45, len(BUCKET_ORDER) - 0.55)
        ax.set_ylim(0.45, 0.84)
        ax.set_ylabel("BGE-M3 Cosine Similarity")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=False, fontsize=8.2, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 5. Tier 4: GPT-6 Luna 5-Dimension Bar + Radar
def plot_05_luna_dimensions(report: dict[str, Any], out_path: Path) -> None:
    rows = sorted(
        [r for r in (report.get("systems") or []) if r.get("avg_luna_completeness") is not None],
        key=lambda r: _short_sys(r["system"]),
    )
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

    fig = plt.figure(figsize=(14.5, 5.2), dpi=160)
    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2, polar=True)

    x = np.arange(len(dims))
    w = 0.78 / max(1, len(rows))
    for i, r in enumerate(rows):
        color = _sys_color(r["system"], i)
        offset = (i - (len(rows) - 1) / 2) * w
        vals = [r.get(k) or 0.0 for k, _ in dims]
        lbl = f"{_short_sys(r['system'])} (n={r['luna_scored_n']})"
        bars = ax1.bar(x + offset, vals, width=w, label=lbl, color=color, alpha=0.9)
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.06, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)

    ax1.axhline(3.0, color="#9CA3AF", linestyle=":", linewidth=1)
    ax1.axhline(4.0, color="#6B7280", linestyle="--", linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels([label for _, label in dims], fontsize=9)
    ax1.set_ylim(0, 5.45)
    ax1.set_ylabel("GPT-6 Luna Score (1 - 5)")
    ax1.set_title("Tier-4 Quality Breakdown (generic_seq)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper center", ncol=len(rows))

    # Radar chart
    angles = np.linspace(0, 2 * np.pi, len(dims), endpoint=False).tolist()
    angles_closed = angles + angles[:1]
    for i, r in enumerate(rows):
        color = _sys_color(r["system"], i)
        vals = [r.get(k) or 0.0 for k, _ in dims]
        vals_closed = vals + vals[:1]
        ax2.plot(angles_closed, vals_closed, linewidth=2.2, color=color, label=f"{_short_sys(r['system'])} (n={r['luna_scored_n']})")
        ax2.fill(angles_closed, vals_closed, color=color, alpha=0.14)

    ax2.set_xticks(angles)
    ax2.set_xticklabels([label for _, label in dims], fontsize=9)
    ax2.tick_params(axis="x", pad=12)
    ax2.set_ylim(0, 5.0)
    ax2.set_yticks([1, 2, 3, 4, 5])
    ax2.set_yticklabels(["1", "2", "3", "4", "5"], fontsize=7.5, color="#6B7280")
    ax2.set_title("5-Dimension Quality Profile (Radar)", pad=18)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=len(rows))

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 6. Tier 4: Faithfulness & Completeness by Length Bucket
def plot_06_luna_by_bucket(data_dir: Path, out_path: Path) -> None:
    luna_rows = _load_jsonl(data_dir / "luna_scores.jsonl")
    results_rows = _load_jsonl(data_dir / "results.jsonl")
    if not luna_rows or not results_rows:
        return

    uid_to_bucket = {r.get("sample_uid"): r.get("bucket") for r in results_rows if r.get("sample_uid")}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    systems_set: set[str] = set()
    for s in luna_rows:
        if s.get("mode") not in ("generic_seq", "sequential"):
            continue
        if s.get("faithfulness") is None and s.get("completeness") is None:
            continue
        bkt = uid_to_bucket.get(s.get("sample_uid"))
        if not bkt:
            continue
        systems_set.add(s["system"])
        grouped[(s["system"], bkt)].append(s)

    systems = sorted(systems_set, key=_short_sys)
    if not systems:
        return

    f_map, c_map = {}, {}
    for s in systems:
        for bkt in BUCKET_ORDER:
            sub = grouped.get((s, bkt), [])
            fl = [r["faithfulness"] for r in sub if r.get("faithfulness") is not None]
            cl = [r["completeness"] for r in sub if r.get("completeness") is not None]
            if fl:
                f_map[(s, bkt)] = sum(fl) / len(fl)
            if cl:
                c_map[(s, bkt)] = sum(cl) / len(cl)
    f_offs = _ranked_offsets(f_map, BUCKET_ORDER, systems)
    c_offs = _ranked_offsets(c_map, BUCKET_ORDER, systems)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=160)
    x = np.arange(len(BUCKET_ORDER))

    for ax, vmap, offs, marker, title in (
        (ax1, f_map, f_offs, "o", "Faithfulness by Length Bucket (generic_seq, n=6/bucket)"),
        (ax2, c_map, c_offs, "s", "Completeness by Length Bucket (generic_seq, n=6/bucket)"),
    ):
        for i, s in enumerate(systems):
            c = _sys_color(s, i)
            px, py, pb = [], [], []
            for j, bkt in enumerate(BUCKET_ORDER):
                if (s, bkt) in vmap:
                    px.append(j)
                    py.append(vmap[(s, bkt)])
                    pb.append(bkt)
            if px:
                ax.plot(px, py, marker=marker, linewidth=2.2, label=_short_sys(s), color=c)
                for jx, jy, bkt in zip(px, py, pb):
                    xo, yo = offs[(s, bkt)]
                    ax.annotate(f"{jy:.2f}", (jx, jy), textcoords="offset points", xytext=(xo, yo), ha="center", fontsize=8, color=c)
        ax.axhline(3.0, color="#9CA3AF", linestyle=":", linewidth=1)
        ax.axhline(4.0, color="#6B7280", linestyle="--", linewidth=1)
        ax.set_xticks(x)
        ax.set_xticklabels(BUCKET_ORDER)
        ax.set_xlim(-0.45, len(BUCKET_ORDER) - 0.55)
        ax.set_ylim(1.2, 5.2)
        ax.set_ylabel("GPT-6 Luna Score (1 - 5)")
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(frameon=False, fontsize=8.5, loc="lower left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 7. Win-rate / Rank & Faithfulness Histogram (generic_seq)
def plot_07_winrate_and_distributions(data_dir: Path, out_path: Path) -> None:
    luna_rows = _load_jsonl(data_dir / "luna_scores.jsonl")
    gen = [r for r in luna_rows if r.get("mode") in ("generic_seq", "sequential") and r.get("faithfulness") is not None]
    if not gen:
        return

    systems = sorted({r["system"] for r in gen}, key=_short_sys)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=160)

    # Left: Stacked rank distribution (%) + Mean Rank
    y = np.arange(len(systems))
    r1_pct, r2_pct, r3_pct, means = [], [], [], []
    for s in systems:
        sub = [r for r in gen if r["system"] == s and r.get("rank") is not None]
        n = max(1, len(sub))
        r1 = sum(1 for r in sub if r["rank"] == 1) / n * 100.0
        r2 = sum(1 for r in sub if r["rank"] == 2) / n * 100.0
        r3 = sum(1 for r in sub if (r["rank"] or 0) >= 3) / n * 100.0
        r1_pct.append(r1)
        r2_pct.append(r2)
        r3_pct.append(r3)
        means.append(sum(r["rank"] for r in sub) / n)

    ax1.barh(y, r1_pct, height=0.52, label="Rank #1 (Best)", color="#059669", alpha=0.9)
    ax1.barh(y, r2_pct, left=r1_pct, height=0.52, label="Rank #2", color="#2563EB", alpha=0.85)
    left3 = [a + b for a, b in zip(r1_pct, r2_pct)]
    ax1.barh(y, r3_pct, left=left3, height=0.52, label="Rank #3", color="#DC2626", alpha=0.85)

    for i, (a, b, c, mr) in enumerate(zip(r1_pct, r2_pct, r3_pct, means)):
        if a >= 10:
            ax1.text(a / 2, i, f"{a:.0f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        if b >= 10:
            ax1.text(a + b / 2, i, f"{b:.0f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        if c >= 10:
            ax1.text(a + b + c / 2, i, f"{c:.0f}%", va="center", ha="center", color="white", fontsize=8.5, fontweight="bold")
        ax1.text(102, i, f"mean={mr:.2f}", va="center", ha="left", fontsize=8.5)

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{_short_sys(s)}\n(n={sum(1 for r in gen if r['system']==s)})" for s in systems], fontsize=9)
    ax1.set_xlim(0, 125)
    ax1.set_xlabel("Share of Judged Books (%)")
    ax1.set_title("Blind Pairwise Ranking Share (generic_seq)")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=3)

    # Right: Faithfulness Score 1..5 distribution (%)
    scores_x = np.arange(1, 6)
    w = 0.78 / max(1, len(systems))
    max_pct = 0.0
    for i, s in enumerate(systems):
        sub = [r["faithfulness"] for r in gen if r["system"] == s]
        n = max(1, len(sub))
        pcts = [sub.count(k) / n * 100.0 for k in scores_x]
        max_pct = max(max_pct, max(pcts))
        off = (i - (len(systems) - 1) / 2) * w
        bars = ax2.bar(scores_x + off, pcts, width=w, label=_short_sys(s), color=_sys_color(s, i), alpha=0.9)
        for bar, v in zip(bars, pcts):
            if v > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.6)

    ax2.set_xticks(scores_x)
    ax2.set_xticklabels([f"Score {k}" for k in scores_x])
    ax2.set_ylim(0, max(60.0, max_pct * 1.22))
    ax2.set_ylabel("Percentage of Summaries (%)")
    ax2.set_title("Faithfulness Score Distribution (1 to 5)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 8. Product Modes (intro, aspect, output word lengths)
def plot_08_product_modes(report: dict[str, Any], out_path: Path) -> None:
    intro_rows = sorted([r for r in (report.get("systems") or []) if r.get("mode") == "intro" and r.get("avg_luna_intro_quality") is not None], key=lambda r: _short_sys(r["system"]))
    aspect_rows = sorted([r for r in (report.get("systems") or []) if r.get("mode") == "aspect" and r.get("avg_luna_aspect_coverage") is not None], key=lambda r: _short_sys(r["system"]))
    word_rows = [r for r in (report.get("systems") or []) if r.get("avg_out_words") is not None]
    if not intro_rows and not aspect_rows:
        return

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=160)

    if intro_rows:
        labels = [f"{_short_sys(r['system'])}\n(n={r['luna_scored_n']}, OK={r['ok_rate']*100:.0f}%)" for r in intro_rows]
        vals = [r["avg_luna_intro_quality"] for r in intro_rows]
        spoilers = [r.get("luna_spoiler_rate") for r in intro_rows]
        x = np.arange(len(labels))
        bars = ax1.bar(x, vals, width=0.5, color=[_sys_color(r["system"], i) for i, r in enumerate(intro_rows)], alpha=0.9)
        for bar, val, sp in zip(bars, vals, spoilers):
            sp_txt = f"spoiler: {sp*100:.0f}%" if sp is not None else "spoiler: -"
            ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}\n({sp_txt})", ha="center", va="bottom", fontsize=8.2)
        ax1.axhline(3.0, color="#9CA3AF", linestyle=":", linewidth=1)
        ax1.axhline(4.0, color="#6B7280", linestyle="--", linewidth=1)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8.5)
        ax1.set_ylim(0, 5.5)
        ax1.set_ylabel("Intro Quality (1 - 5)")
        ax1.set_title("Mode 1 (intro): Quality & Spoiler Rate")
        ax1.grid(axis="y", linestyle="--", alpha=0.4)

    if aspect_rows:
        labels = [f"{_short_sys(r['system'])}\n(n={r['luna_scored_n']})" for r in aspect_rows]
        cov = [r["avg_luna_aspect_coverage"] for r in aspect_rows]
        cit = [r.get("avg_luna_citation_accuracy") or 0.0 for r in aspect_rows]
        x = np.arange(len(labels))
        w = 0.34
        for bars in (
            ax2.bar(x - w / 2, cov, width=w, label="Aspect Coverage", color="#2563EB", alpha=0.9),
            ax2.bar(x + w / 2, cit, width=w, label="Citation Accuracy", color="#059669", alpha=0.9),
        ):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2)
        ax2.axhline(3.0, color="#9CA3AF", linestyle=":", linewidth=1)
        ax2.axhline(4.0, color="#6B7280", linestyle="--", linewidth=1)
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels, fontsize=8.5)
        ax2.set_ylim(0, 5.5)
        ax2.set_ylabel("GPT-6 Luna Score (1 - 5)")
        ax2.set_title("Mode 3 (aspect): Coverage & Citations")
        ax2.grid(axis="y", linestyle="--", alpha=0.4)
        ax2.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Panel 3: Avg Output Words across modes
    systems_w = sorted({r["system"] for r in word_rows}, key=_short_sys)
    modes_w = [m for m in MODE_ORDER if any(r["mode"] == m for r in word_rows)]
    w_idx = {(r["system"], r["mode"]): r["avg_out_words"] for r in word_rows}
    wx = np.arange(len(modes_w))
    ww = 0.78 / max(1, len(systems_w))
    for i, s in enumerate(systems_w):
        vals = [w_idx.get((s, m), 0.0) for m in modes_w]
        off = (i - (len(systems_w) - 1) / 2) * ww
        bars = ax3.bar(wx + off, vals, width=ww, label=_short_sys(s), color=_sys_color(s, i), alpha=0.9)
        for bar, v in zip(bars, vals):
            if v > 0:
                ax3.text(bar.get_x() + bar.get_width() / 2, v + 12, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6)
    ax3.set_xticks(wx)
    ax3.set_xticklabels(modes_w)
    ax3.set_ylim(0, max([r["avg_out_words"] for r in word_rows] + [300]) * 1.18)
    ax3.set_ylabel("Average Output Words")
    ax3.set_title("Output Length Across Modes (words)")
    ax3.grid(axis="y", linestyle="--", alpha=0.4)
    ax3.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 9. Pareto Quality vs Latency & Calls Tradeoff
def plot_09_tradeoff(report: dict[str, Any], out_path: Path) -> None:
    rows = [
        r for r in (report.get("systems") or [])
        if r.get("mode") in ("generic_seq", "sequential")
        and r.get("p50_latency_s") is not None
        and r.get("avg_luna_completeness") is not None
    ]
    if not rows:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=160)
    rows_sorted = sorted(rows, key=lambda item: item["p50_latency_s"])
    lats = [r["p50_latency_s"] for r in rows_sorted]
    calls = [r.get("avg_llm_calls") or 1.0 for r in rows_sorted]
    span_lat = max(10.0, max(lats) - min(lats))
    span_calls = max(5.0, max(calls) - min(calls))

    for i, r in enumerate(rows_sorted):
        vals = [r.get(k) for k in ("avg_luna_completeness", "avg_luna_faithfulness", "avg_luna_readability", "avg_luna_conciseness", "avg_luna_vi_naturalness") if r.get(k) is not None]
        luna_avg = sum(vals) / len(vals)
        faith = r.get("avg_luna_faithfulness") or 0.0
        lat = r["p50_latency_s"]
        ncall = r.get("avg_llm_calls") or 1.0
        ok_rate = r.get("ok_rate") or 0.0
        color = _sys_color(r["system"], i)

        # Panel 1: Latency vs Luna Avg
        ax1.scatter(lat, luna_avg, s=180 + 420 * ok_rate, color=color, alpha=0.88, edgecolors="black", linewidth=0.9)
        if lat > min(lats) + 0.65 * span_lat:
            dx, dy, ha = -18, 18, "right"
        elif i == 0:
            dx, dy, ha = 18, 24, "left"
        else:
            dx, dy, ha = 22, -30, "left"
        ax1.annotate(
            f"{_short_sys(r['system'])}\nOK={ok_rate*100:.0f}%, p50={lat:.1f}s, Luna={luna_avg:.2f}",
            (lat, luna_avg),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=8.2,
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.92, "edgecolor": "#E5E7EB"},
        )

        # Panel 2: LLM Calls vs Faithfulness
        ax2.scatter(ncall, faith, s=180 + 420 * ok_rate, color=color, alpha=0.88, edgecolors="black", linewidth=0.9)
        if ncall > min(calls) + 0.65 * span_calls:
            dx2, dy2, ha2 = -18, 22, "right"
        elif ncall < 5:
            dx2, dy2, ha2 = 16, 22, "left"
        else:
            dx2, dy2, ha2 = 18, -28, "left"
        ax2.annotate(
            f"{_short_sys(r['system'])}\nOK={ok_rate*100:.0f}%, calls={ncall:.1f}, Faith={faith:.2f}",
            (ncall, faith),
            textcoords="offset points",
            xytext=(dx2, dy2),
            ha=ha2,
            fontsize=8.2,
            arrowprops={"arrowstyle": "-", "color": "#9CA3AF", "lw": 0.9},
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "alpha": 0.92, "edgecolor": "#E5E7EB"},
        )

    ax1.set_xlim(max(-2.0, min(lats) - 0.15 * span_lat), max(lats) + 0.25 * span_lat)
    ax1.set_ylim(2.0, 4.5)
    ax1.set_xlabel("p50 Latency (s) — lower is better")
    ax1.set_ylabel("Luna Avg Score (1–5) — higher is better")
    ax1.set_title("Quality vs. Latency Tradeoff (bubble = OK Rate)")
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2.set_xlim(max(-2.0, min(calls) - 0.15 * span_calls), max(calls) + 0.22 * span_calls)
    ax2.set_ylim(2.3, 3.6)
    ax2.set_xlabel("Avg LLM Calls / Book — lower is cheaper")
    ax2.set_ylabel("Faithfulness Score (1–5) — higher is better")
    ax2.set_title("Faithfulness vs. Call Cost (bubble = OK Rate)")
    ax2.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 10. Error & Defect Breakdown Matrix
def plot_10_errors_and_defects(data_dir: Path, out_path: Path) -> None:
    res_rows = _load_jsonl(data_dir / "results.jsonl")
    luna_rows = _load_jsonl(data_dir / "luna_scores.jsonl")
    if not res_rows:
        return

    systems = sorted({r["system"] for r in res_rows}, key=_short_sys)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=160)

    # Left: Heatmap of Failure counts (System x Bucket)
    mat = np.zeros((len(systems), len(BUCKET_ORDER)), dtype=int)
    notes: dict[tuple[int, int], str] = {}
    for i, s in enumerate(systems):
        for j, b in enumerate(BUCKET_ORDER):
            sub = [r for r in res_rows if r["system"] == s and r.get("bucket") == b]
            errs = [r for r in sub if r.get("status") != "ok"]
            mat[i, j] = len(errs)
            if errs:
                top_et = Counter(r.get("error_type") or "error" for r in errs).most_common(1)[0][0]
                short_et = "overflow" if top_et == "context_overflow" else ("sig_bug" if "summarize_sentences" in str(errs[0].get("error", "")) else top_et)
                notes[(i, j)] = f"{len(errs)}/{len(sub)}\n({short_et})"
            else:
                notes[(i, j)] = f"0/{len(sub)}"

    im = ax1.imshow(mat, cmap="Reds", aspect="auto", vmin=0, vmax=max(1, int(mat.max())))
    for i in range(len(systems)):
        for j in range(len(BUCKET_ORDER)):
            val = mat[i, j]
            txt_col = "white" if val > mat.max() * 0.55 and mat.max() > 0 else "#111827"
            ax1.text(j, i, notes[(i, j)], ha="center", va="center", color=txt_col, fontsize=8.2)
    ax1.set_xticks(np.arange(len(BUCKET_ORDER)))
    ax1.set_xticklabels(BUCKET_ORDER)
    ax1.set_yticks(np.arange(len(systems)))
    ax1.set_yticklabels([_short_sys(s) for s in systems], fontsize=9)
    ax1.set_title("Runtime Errors by System & Length Bucket (180 runs)")
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04, label="Failed Runs")

    # Right: Defect breakdown inside OK runs
    defects: list[tuple[str, int, str]] = []
    for s in systems:
        ok_r = [r for r in res_rows if r["system"] == s and r.get("status") == "ok"]
        if not ok_r:
            continue
        short = _short_sys(s)
        c_col = _sys_color(s)
        leaked = sum(1 for r in ok_r if r.get("think_leaked"))
        trunc = sum(1 for r in ok_r if r.get("truncated"))
        vfail = sum(1 for r in ok_r if r.get("verify_passed") is False)
        spoil = sum(1 for l in luna_rows if l.get("system") == s and l.get("mode") == "intro" and l.get("has_spoiler") is True)
        if leaked:
            defects.append((f"{short}: <think> leaked", leaked, c_col))
        if spoil:
            defects.append((f"{short}: intro spoiler", spoil, c_col))
        if vfail:
            defects.append((f"{short}: verify failed", vfail, c_col))
        if trunc:
            defects.append((f"{short}: truncated (max_tok)", trunc, c_col))

    defects.sort(key=lambda x: x[1])
    if defects:
        dy = np.arange(len(defects))
        vals = [d[1] for d in defects]
        cols = [d[2] for d in defects]
        bars = ax2.barh(dy, vals, height=0.58, color=cols, alpha=0.88)
        for bar, v in zip(bars, vals):
            ax2.text(v + 0.6, bar.get_y() + bar.get_height() / 2, str(v), va="center", ha="left", fontsize=8.5)
        ax2.set_yticks(dy)
        ax2.set_yticklabels([d[0] for d in defects], fontsize=8.8)
        ax2.set_xlim(0, max(vals) * 1.15)
        ax2.set_xlabel("Count Among OK Summaries")
        ax2.set_title("Quality & Hygiene Defects inside OK Outputs")
        ax2.grid(axis="x", linestyle="--", alpha=0.4)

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
    # Remove legacy numbered PNGs from older plot_results versions to avoid stale artifacts
    for old_png in plots_dir.glob("*.png"):
        old_png.unlink()

    outputs: list[Path] = []
    for fname, fn in (
        ("01_reliability_latency_by_bucket.png", lambda p: plot_01_reliability_latency(report, p)),
        ("02_efficiency_calls_tokens_speed.png", lambda p: plot_02_efficiency(report, p)),
        ("03_tier2_deterministic_quality.png", lambda p: plot_03_tier2_deterministic(report, p)),
        ("04_bge_coverage_hmt.png", lambda p: plot_04_bge_hmt(report, args.dir, p)),
        ("05_luna_generic_seq_dimensions.png", lambda p: plot_05_luna_dimensions(report, p)),
        ("06_luna_by_bucket.png", lambda p: plot_06_luna_by_bucket(args.dir, p)),
        ("07_luna_winrate_and_distributions.png", lambda p: plot_07_winrate_and_distributions(args.dir, p)),
        ("08_product_modes_intro_aspect.png", lambda p: plot_08_product_modes(report, p)),
        ("09_quality_vs_latency_tradeoff.png", lambda p: plot_09_tradeoff(report, p)),
        ("10_error_and_failure_matrix.png", lambda p: plot_10_errors_and_defects(args.dir, p)),
    ):
        p = plots_dir / fname
        fn(p)
        if p.exists():
            outputs.append(p)

    print(f"Generated {len(outputs)} charts in {plots_dir}:")
    for p in outputs:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
