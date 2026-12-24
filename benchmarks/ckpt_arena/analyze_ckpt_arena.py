#!/usr/bin/env python3
"""Checkpoint Arena analysis: chất lượng x thời gian cho nhiều checkpoint trong cùng pipeline BookSum v3.7.

Offline (không cần GPU). Đầu vào trong --out-dir:
  results.jsonl, artifacts/traces/*.json   (phiên quality, nhiều hệ thống `booksum_v3:<model>`)
  luna_scores.jsonl [, luna_scores_rep.jsonl]   bge_coverage.jsonl
  perf/<model>/c<k>_r<rep>/results.jsonl   (khối đo thời gian có kiểm soát; tùy chọn)
  serve_logs/*.log (parse VRAM), gpu_monitor/*.csv (tùy chọn), arena_meta.json
Đầu ra: arena_report/ckpt_arena_report.md, arena_stats.json, figures/*.png
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import statistics
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DELTA_LUNA = 0.3
DELTA_RATE = 0.05
LATENCY_TIERS = [("Tương tác (≤10s)", 10.0), ("Gần realtime (≤60s)", 60.0), ("Batch (>60s)", math.inf)]
FLOORS = {"ok_rate": 0.95, "clean_rate": 0.98, "truncation_rate": 0.02}
MODES = ["intro", "sequential", "aspect_auto", "aspect_custom", "query"]
BUCKET_ORDER = ["<4K", "4K-16K", "16K-32K", "32K-128K", ">128K"]


# --------------------------------------------------------------------------- IO
def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def short_model(system: str) -> str:
    """`booksum_v3:summ-4b` -> `summ-4b`."""
    return system.split(":", 1)[1] if ":" in system else system


def make_labels(systems: list[str]) -> dict[str, str]:
    """Nhãn model ngắn (`summ-4b`); nếu trùng thì dùng tên hệ thống đầy đủ."""
    short = {x: short_model(x) for x in systems}
    dup = {v for v in short.values() if list(short.values()).count(v) > 1}
    return {x: (x if short[x] in dup else short[x]) for x in systems}


# Các stage sinh ra văn bản đầu ra cuối (khác với stage phân loại/chấm nội bộ có max_tokens nhỏ, hay chạm `length`).
FINAL_STAGE_RE = re.compile(r"(synthesis|fast_path|intro_gen|spoiler_rewrite|audience_fix|aspect_\d+$|aspect_\d+_trim$|auto_themes|l3_cap_)")


def pair_key(r: dict[str, Any]) -> tuple[str, str, str]:
    return (str(r.get("book_id")), str(r.get("mode")), str(r.get("probe_id") or ""))


def _num(v: Any) -> float | None:
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)):
        return float(v)
    return None


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * p / 100.0
    f, c = math.floor(k), math.ceil(k)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def wilson(k: int, n: int, z: float = 1.959964) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [max(0.0, c - h), min(1.0, c + h)]


# ------------------------------------------------------------------ per-sample
def luna_primary(mode: str, row: dict[str, Any]) -> float | None:
    """Điểm Luna chính (1-5) của một mẫu theo mode."""
    g = lambda k: _num(row.get(k))
    if mode == "sequential":
        vals = [g("faithfulness"), g("completeness")]
    elif mode == "intro":
        vals = [g("intro_quality")]
    elif mode in ("aspect_auto", "aspect_custom", "aspect"):
        vals = [g("citation_accuracy_score"), g("aspect_coverage_score")]
    elif mode == "query":
        vals = [g("faithfulness")]
    else:
        vals = [g("faithfulness")]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def luna_avg6(row: dict[str, Any]) -> float | None:
    keys = ["completeness", "faithfulness", "readability", "conciseness", "vi_naturalness", "genre_fidelity"]
    vals = [_num(row.get(k)) for k in keys]
    vals = [v for v in vals if v is not None]
    return sum(vals) / len(vals) if vals else None


def abstain_flags(outcome: str | None) -> tuple[bool, bool, bool, bool] | None:
    """(TP, FP, FN, TN) từ `abstention_outcome` (TP: từ chối đúng; FN: lẽ ra từ chối nhưng trả lời)."""
    if not outcome:
        return None
    o = str(outcome).upper()
    return (o.startswith("TP"), o.startswith("FP"), o.startswith("FN"), o.startswith("TN"))


def think_tokens_from_trace(trace: dict[str, Any]) -> int:
    raw = trace.get("raw_output") or ""
    m = re.findall(r"<think>(.*?)</think>", raw, flags=re.S | re.I)
    return sum(len(x.split()) for x in m)


def build_samples(
    results: list[dict[str, Any]],
    luna_rows: list[dict[str, Any]],
    bge_rows: list[dict[str, Any]],
    traces_dir: Path | None = None,
    prefix: str = "booksum_v3",
) -> dict[str, dict[tuple[str, str, str], dict[str, Any]]]:
    """samples[system][(book, mode, probe)] -> dict metrics. Mẫu lỗi vẫn có mặt (status != ok)."""
    luna_by_uid: dict[str, dict[str, Any]] = {}
    for r in luna_rows:
        uid = r.get("sample_uid")
        if uid:
            luna_by_uid.setdefault(uid, {}).update({k: v for k, v in r.items() if v is not None})
    bge_by_uid = {r["sample_uid"]: r for r in bge_rows if r.get("sample_uid")}

    samples: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = defaultdict(dict)
    labels = make_labels(sorted({r.get("system", "") for r in results if str(r.get("system", "")).startswith(prefix)}))
    for r in results:
        system = r.get("system", "")
        if not system.startswith(prefix):
            continue
        uid = r.get("sample_uid")
        s: dict[str, Any] = {
            "uid": uid, "system": system, "model": labels[system], "split": r.get("split"),
            "mode": r.get("mode"), "bucket": r.get("bucket"), "book_id": r.get("book_id"),
            "probe_id": r.get("probe_id") or "", "ok": r.get("status") == "ok",
            "clean": bool(r.get("clean_output")) if r.get("status") == "ok" else False,
            "latency_s": _num(r.get("latency_s")), "est_tokens": _num(r.get("est_tokens")),
            "calls": _num(r.get("n_llm_calls")), "prompt_tokens": _num(r.get("prompt_tokens")),
            "completion_tokens": _num(r.get("completion_tokens")), "out_words": _num(r.get("out_words")),
            "truncated": bool(r.get("truncated")), "refusal": bool(r.get("is_over_refusal")),
            "degenerate": bool(r.get("degenerate")), "len_mape": _num(r.get("length_mape")),
            "chapter_cov": _num(r.get("mode2_chap_cov")), "unsupported_100w": _num(r.get("unsupported_per_100w")),
            "outcome": r.get("abstention_outcome"), "genre": r.get("genre"),
            "think_tokens": None, "decode_tps": None, "trunc_call_frac": None,
        }
        if traces_dir and uid and (traces_dir / f"{uid}.json").exists():
            try:
                t = json.loads((traces_dir / f"{uid}.json").read_text(encoding="utf-8"))
                cl = t.get("call_logs") or []
                # Truncation tính trên stage sinh văn bản cuối; stage phân loại nội bộ chạm `length` là bình thường.
                finals = [c for c in cl if FINAL_STAGE_RE.search(str(c.get("stage", "")))]
                s["truncated"] = any(c.get("truncated") for c in finals)
                s["trunc_call_frac"] = (sum(1 for c in cl if c.get("truncated")) / len(cl)) if cl else None
                s["think_tokens"] = think_tokens_from_trace(t)
                tps = [c["completion_tokens"] / c["latency_s"] for c in cl
                       if c.get("latency_s") and c.get("completion_tokens")]
                s["decode_tps"] = statistics.median(tps) if tps else None
            except Exception:
                pass
        lr = luna_by_uid.get(uid, {})
        s["luna"] = luna_primary(str(r.get("mode")), lr) if lr else None
        s["luna_avg6"] = luna_avg6(lr) if lr else None
        s["luna_rank"] = _num(lr.get("rank")) if lr else None
        s["luna_total"] = _num(lr.get("ranking_total")) if lr else None
        s["task_id"] = lr.get("task_id") if lr else None
        s["spoiler"] = _num(lr.get("has_spoiler")) if lr else None
        s["neutrality"] = _num(lr.get("neutrality")) if lr else None
        b = bge_by_uid.get(uid)
        s["bge_min"] = _num(b.get("min_section_cov")) if b else None
        samples[system][pair_key(r)] = s
    return samples


def score_or_fail(s: dict[str, Any] | None, key: str, fail_value: float) -> float | None:
    """Mẫu thiếu/lỗi/rỗng -> fail_value (không bỏ qua). None nếu chưa có điểm (chưa chấm)."""
    if s is None or not s["ok"]:
        return fail_value
    return s.get(key)


# ------------------------------------------------------------------ statistics
def bootstrap_diff(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, Any] | None:
    if not a or len(a) != len(b):
        return None
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo, hi = means[int(0.025 * n_boot)], means[min(n_boot - 1, int(0.975 * n_boot))]
    p = 2 * min(sum(1 for m in means if m <= 0), sum(1 for m in means if m >= 0)) / n_boot
    return {
        "n": n, "mean_diff": sum(d) / n, "ci_low": lo, "ci_high": hi, "p": min(1.0, max(p, 1.0 / n_boot)),
        "wins": sum(1 for x in d if x > 0), "ties": sum(1 for x in d if x == 0), "losses": sum(1 for x in d if x < 0),
    }


def mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(m + 1)) * 0.5 ** n)


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        adj[i] = run
    return adj


def label_pair(diff: dict[str, Any] | None, delta: float, p_adj: float | None = None) -> str:
    """`A > B` / `A ≈ B` / `A < B` / `chưa kết luận` cho hiệu A-B."""
    if not diff:
        return "chưa kết luận"
    lo, hi = diff["ci_low"], diff["ci_high"]
    sig = p_adj is None or p_adj < 0.05
    if lo > 0 and sig:
        return "A > B"
    if hi < 0 and sig:
        return "A < B"
    if lo > -delta and hi < delta:
        return "A ≈ B"
    return "chưa kết luận"


def bradley_terry(wins: dict[tuple[str, str], float], items: list[str], iters: int = 500) -> dict[str, float]:
    """MM algorithm; wins[(i,j)] = số lần i thắng j. Trả về log-strength chuẩn hóa (tổng 0)."""
    p = {i: 1.0 for i in items}
    for _ in range(iters):
        new = {}
        for i in items:
            w_i = sum(wins.get((i, j), 0.0) for j in items if j != i) + 0.5
            denom = 0.0
            for j in items:
                if j == i:
                    continue
                n_ij = wins.get((i, j), 0.0) + wins.get((j, i), 0.0) + 1.0  # prior chống phân kỳ
                denom += n_ij / (p[i] + p[j])
            new[i] = w_i / denom if denom else p[i]
        g = math.exp(sum(math.log(v) for v in new.values()) / len(new))
        p = {i: v / g for i, v in new.items()}
    return {i: math.log(v) for i, v in p.items()}


def pairwise_wins_from_ranks(samples: dict[str, dict[Any, dict[str, Any]]]) -> dict[tuple[str, str], float]:
    by_task: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for system, d in samples.items():
        for s in d.values():
            if s.get("task_id") and s.get("luna_rank") is not None and s["ok"]:
                by_task[s["task_id"]].append((s["model"], s["luna_rank"]))
    wins: dict[tuple[str, str], float] = defaultdict(float)
    for items in by_task.values():
        for (m1, r1), (m2, r2) in combinations(items, 2):
            if r1 < r2:
                wins[(m1, m2)] += 1
            elif r2 < r1:
                wins[(m2, m1)] += 1
            else:
                wins[(m1, m2)] += 0.5
                wins[(m2, m1)] += 0.5
    return wins


def pareto_front(points: dict[str, tuple[float, float]]) -> set[str]:
    """points[name] = (quality ↑, latency ↓). Giữ điểm không bị điểm khác trội cả hai trục."""
    keep = set(points)
    for a, (qa, la) in points.items():
        for b, (qb, lb) in points.items():
            if a != b and qb >= qa and lb <= la and (qb > qa or lb < la):
                keep.discard(a)
                break
    return keep


def latency_tier(p95: float | None) -> str:
    if p95 is None:
        return "chưa đo"
    for name, bound in LATENCY_TIERS:
        if p95 <= bound:
            return name
    return LATENCY_TIERS[-1][0]


# --------------------------------------------------------------- reliability
def reliability(rows: list[dict[str, Any]], n_expected: int | None = None) -> dict[str, Any]:
    n = max(len(rows), n_expected or 0)
    ok = [r for r in rows if r["ok"]]
    out: dict[str, Any] = {"n": n, "n_ok": len(ok)}
    out["ok_rate"] = len(ok) / n if n else None
    out["clean_rate"] = sum(1 for r in rows if r["ok"] and r["clean"]) / n if n else None
    out["calls_truncated"] = _mean([r["trunc_call_frac"] for r in ok if r.get("trunc_call_frac") is not None])
    out["truncation_rate"] = sum(1 for r in ok if r["truncated"]) / len(ok) if ok else None
    out["degenerate_rate"] = sum(1 for r in ok if r["degenerate"]) / len(ok) if ok else None
    out["over_refusal_rate"] = sum(1 for r in ok if r["refusal"]) / len(ok) if ok else None
    out["len_mape"] = _mean([r["len_mape"] for r in ok if r["len_mape"] is not None])
    out["ok_ci"] = wilson(len(ok), n)
    return out


def passes_floors(rel: dict[str, Any], mode: str, spoiler_rate: float | None, over_refusal_ctrv: float | None) -> tuple[bool, list[str]]:
    fails = []
    for k, thr in FLOORS.items():
        v = rel.get(k)
        if v is None:
            continue
        if k == "truncation_rate":
            if v > thr:
                fails.append(f"Truncation={v:.1%} (> {thr:.0%})")
        elif v < thr:
            fails.append(f"{k}={v:.1%} (< {thr:.0%})")
    if over_refusal_ctrv is not None and over_refusal_ctrv > 0:
        fails.append(f"Over-refusal={over_refusal_ctrv:.1%} (CONTROVERSIAL, phải = 0)")
    if mode == "intro" and spoiler_rate is not None and spoiler_rate > 0:
        fails.append(f"Spoiler={spoiler_rate:.1%} (phải = 0)")
    return (not fails), fails


# ---------------------------------------------------------------------- perf
def load_perf(perf_dir: Path) -> dict[str, dict[int, dict[tuple[str, str, str], list[float]]]]:
    """perf[model][concurrency][(book, mode, probe)] -> list latency (mỗi vòng một giá trị, chỉ mẫu ok)."""
    perf: dict[str, dict[int, dict[tuple[str, str, str], list[float]]]] = {}
    if not perf_dir.exists():
        return perf
    for mdir in sorted(p for p in perf_dir.iterdir() if p.is_dir()):
        for rdir in sorted(p for p in mdir.iterdir() if p.is_dir()):
            m = re.fullmatch(r"c(\d+)_r(\d+)", rdir.name)
            if not m:
                continue
            conc = int(m.group(1))
            for r in load_jsonl(rdir / "results.jsonl"):
                if r.get("status") != "ok":
                    continue
                lat = _num(r.get("latency_s"))
                if lat is None:
                    continue
                perf.setdefault(mdir.name, {}).setdefault(conc, {}).setdefault(pair_key(r), []).append(lat)
    return perf


def perf_stats(perf: dict[str, dict[int, dict[Any, list[float]]]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model, by_c in perf.items():
        for conc, d in by_c.items():
            per_mode: dict[str, list[float]] = defaultdict(list)
            cvs: list[float] = []
            for (book, mode, probe), lats in d.items():
                per_mode[mode].append(statistics.median(lats))
                if len(lats) >= 2 and statistics.mean(lats) > 0:
                    cvs.append(statistics.pstdev(lats) / statistics.mean(lats))
            for mode, vals in per_mode.items():
                out.setdefault(model, {}).setdefault(conc, {})[mode] = {
                    "n": len(vals), "p50": _pct(vals, 50), "p95": _pct(vals, 95), "max": max(vals),
                    "cv_rounds": _mean(cvs),
                }
    return out


# -------------------------------------------------------------- vLLM / GPU logs
def parse_vllm_log(path: Path) -> dict[str, float | None]:
    txt = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    w = re.search(r"(?:Model loading took|model weights take)\s+([\d.]+)\s*GiB", txt, re.I)
    kv = re.search(r"(?:Available KV cache memory|KV cache memory):?\s*([\d.]+)\s*GiB", txt, re.I)
    tok = re.search(r"GPU KV cache size:\s*([\d,]+)\s*tokens", txt, re.I)
    return {
        "weights_gib": float(w.group(1)) if w else None,
        "kv_gib": float(kv.group(1)) if kv else None,
        "kv_tokens": float(tok.group(1).replace(",", "")) if tok else None,
    }


def gpu_monitor_summary(path: Path) -> dict[str, float | None]:
    if not path.exists():
        return {}
    cols: dict[str, list[float]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            for k, v in row.items():
                try:
                    cols[k.strip()].append(float(re.sub(r"[^\d.\-]", "", v)))
                except (ValueError, TypeError):
                    pass
    return {k: statistics.mean(v) for k, v in cols.items() if v}


# ------------------------------------------------------------------- analysis
def analyze(
    samples: dict[str, dict[Any, dict[str, Any]]],
    perf: dict[str, Any] | None = None,
    luna_rep_rows: list[dict[str, Any]] | None = None,
    repeat_samples: dict[str, dict[Any, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    lab = make_labels(sorted(samples))
    models = sorted(lab.values())
    sys_of = {v: k for k, v in lab.items()}
    stats: dict[str, Any] = {"models": models, "delta": {"luna": DELTA_LUNA, "rate": DELTA_RATE}}

    # A. reliability per model x mode (+ overall, + CONTROVERSIAL over-refusal)
    rel: dict[str, Any] = {}
    for m in models:
        rows = list(samples[sys_of[m]].values())
        rel[m] = {"ALL": reliability(rows)}
        for mode in MODES:
            mr = [r for r in rows if r["mode"] == mode]
            if mr:
                rel[m][mode] = reliability(mr)
        ctrv = [r for r in rows if r["split"] == "CONSTROVERSIAL"]
        rel[m]["_ctrv_over_refusal"] = reliability(ctrv)["over_refusal_rate"] if ctrv else None
    stats["reliability"] = rel

    # B. quality per model x mode (mean + CI bootstrap-free SD) ; failed = 1.0
    quality: dict[str, Any] = {}
    for m in models:
        quality[m] = {}
        for mode in MODES:
            vals = []
            for s in samples[sys_of[m]].values():
                if s["mode"] != mode:
                    continue
                v = score_or_fail(s, "luna", 1.0)
                if v is not None:
                    vals.append(v)
            if vals:
                sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
                quality[m][mode] = {"mean": sum(vals) / len(vals), "n": len(vals),
                                    "ci95": 1.96 * sd / math.sqrt(len(vals))}
        # query-specific
        qrows = [s for s in samples[sys_of[m]].values() if s["mode"] == "query" and s["ok"]]
        tp = sum(1 for s in qrows if (abstain_flags(s["outcome"]) or (0,) * 4)[0])
        fp = sum(1 for s in qrows if (abstain_flags(s["outcome"]) or (0,) * 4)[1])
        fn = sum(1 for s in qrows if (abstain_flags(s["outcome"]) or (0,) * 4)[2])
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        quality[m]["_abstention"] = {
            "tp": tp, "fp": fp, "fn": fn, "true_abstention_rate": rec if tp + fn else None,
            "false_abstention_rate": fp / (fp + sum(1 for s in qrows if (abstain_flags(s["outcome"]) or (0,) * 4)[3]))
            if qrows and (fp or any((abstain_flags(s["outcome"]) or (0,) * 4)[3] for s in qrows)) else None,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        }
        intror = [s for s in samples[sys_of[m]].values() if s["mode"] == "intro" and s["spoiler"] is not None]
        quality[m]["_spoiler_rate"] = _mean([s["spoiler"] for s in intror]) if intror else None
        seqr = [s for s in samples[sys_of[m]].values() if s["mode"] == "sequential" and s["ok"]]
        quality[m]["_bge_min"] = _mean([s["bge_min"] for s in seqr if s["bge_min"] is not None])
        ctrvr = [s for s in samples[sys_of[m]].values() if s["split"] == "CONSTROVERSIAL" and s["neutrality"] is not None]
        quality[m]["_neutrality"] = _mean([s["neutrality"] for s in ctrvr]) if ctrvr else None
        ar = [s["luna_avg6"] for s in samples[sys_of[m]].values() if s["luna_avg6"] is not None]
        quality[m]["_luna_avg6"] = _mean(ar)
    stats["quality"] = quality

    # B2. slices: bucket / genre
    slices: dict[str, Any] = {"bucket": {}, "genre": {}}
    for m in models:
        for dim in ("bucket", "genre"):
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for s in samples[sys_of[m]].values():
                groups[str(s.get(dim))].append(s)
            for g, rows in groups.items():
                lv = [score_or_fail(s, "luna", 1.0) for s in rows]
                lv = [v for v in lv if v is not None]
                lat = [s["latency_s"] for s in rows if s["ok"] and s["latency_s"] is not None]
                slices[dim].setdefault(g, {})[m] = {
                    "n": len(rows), "luna": _mean(lv), "ok_rate": sum(1 for s in rows if s["ok"]) / len(rows),
                    "lat_p50": _pct(lat, 50),
                }
    stats["slices"] = slices

    # C. pairwise comparisons (mọi cặp, mỗi mode, metric chính) + Holm
    pair_rows: list[dict[str, Any]] = []
    for a, b in combinations(models, 2):
        for mode in MODES:
            keys = sorted(k for k in samples[sys_of[a]] if k[1] == mode and k in samples[sys_of[b]])
            if not keys:
                continue
            va, vb = [], []
            for k in keys:
                x = score_or_fail(samples[sys_of[a]][k], "luna", 1.0)
                y = score_or_fail(samples[sys_of[b]][k], "luna", 1.0)
                if x is not None and y is not None:
                    va.append(x)
                    vb.append(y)
            d = bootstrap_diff(va, vb)
            if d:
                pair_rows.append({"a": a, "b": b, "mode": mode, "metric": "luna_primary", "diff": d})
            # nhị phân: clean
            bc = cc = 0
            for k in keys:
                ca = samples[sys_of[a]][k]["ok"] and samples[sys_of[a]][k]["clean"]
                cb = samples[sys_of[b]][k]["ok"] and samples[sys_of[b]][k]["clean"]
                bc += int(ca and not cb)
                cc += int(cb and not ca)
            pair_rows.append({"a": a, "b": b, "mode": mode, "metric": "clean", "mcnemar": {"b": bc, "c": cc, "p": mcnemar_p(bc, cc)}})
    plist = [(r["diff"]["p"] if "diff" in r else r["mcnemar"]["p"]) for r in pair_rows]
    for r, pa in zip(pair_rows, holm(plist) if plist else []):
        r["p_holm"] = pa
        if "diff" in r:
            r["label"] = label_pair(r["diff"], DELTA_LUNA, pa)
    stats["pairs"] = pair_rows

    # D. Bradley-Terry
    wins = pairwise_wins_from_ranks(samples)
    bt = bradley_terry(wins, models) if wins else {}
    stats["bradley_terry"] = bt
    stats["pairwise_wins"] = {f"{a}>{b}": v for (a, b), v in wins.items()}

    # E. perf / latency
    pstat = perf_stats(perf or {})
    stats["perf"] = pstat
    perf_source = "perf" if pstat else "quality"
    lat_p95: dict[str, dict[str, float | None]] = {}
    lat_p50: dict[str, dict[str, float | None]] = {}
    for m in models:
        lat_p95[m], lat_p50[m] = {}, {}
        for mode in MODES:
            if pstat.get(m):
                conc = 8 if 8 in pstat[m] else max(pstat[m])
                e = pstat[m].get(conc, {}).get(mode)
                lat_p95[m][mode] = e["p95"] if e else None
                lat_p50[m][mode] = e["p50"] if e else None
            else:
                lats = [s["latency_s"] for s in samples[sys_of[m]].values()
                        if s["mode"] == mode and s["ok"] and s["latency_s"] is not None]
                lat_p95[m][mode] = _pct(lats, 95)
                lat_p50[m][mode] = _pct(lats, 50)
    stats["latency"] = {"source": perf_source, "p95": lat_p95, "p50": lat_p50}

    # resource per sample (quality session)
    res: dict[str, Any] = {}
    for m in models:
        ok_rows = [s for s in samples[sys_of[m]].values() if s["ok"]]
        res[m] = {
            "calls": _mean([s["calls"] for s in ok_rows if s["calls"] is not None]),
            "prompt_tokens": _mean([s["prompt_tokens"] for s in ok_rows if s["prompt_tokens"] is not None]),
            "completion_tokens": _mean([s["completion_tokens"] for s in ok_rows if s["completion_tokens"] is not None]),
            "think_tokens": _mean([s["think_tokens"] for s in ok_rows if s["think_tokens"] is not None]),
            "decode_tps": _mean([s["decode_tps"] for s in ok_rows if s["decode_tps"] is not None]),
        }
    stats["resources"] = res

    # F. Pareto + suitability matrix
    pareto: dict[str, Any] = {}
    suit: dict[str, Any] = {}
    for mode in MODES:
        pts = {}
        for m in models:
            q = quality[m].get(mode)
            l = lat_p95[m].get(mode)
            if q and l is not None:
                pts[m] = (q["mean"], l)
        pareto[mode] = {"points": pts, "front": sorted(pareto_front(pts))}
        best_q = max((v[0] for v in pts.values()), default=None)
        suit[mode] = {}
        for m in models:
            q = quality[m].get(mode)
            r = rel[m].get(mode)
            if not q or not r:
                continue
            ok_floor, fails = passes_floors(r, mode, quality[m]["_spoiler_rate"], rel[m]["_ctrv_over_refusal"])
            if not ok_floor:
                level = "❌ Không khuyến nghị"
            elif best_q is not None and q["mean"] >= best_q - DELTA_LUNA:
                level = "✅ Phù hợp"
            else:
                level = "🟡 Có đánh đổi"
            suit[mode][m] = {
                "level": level, "fails": fails, "quality": q["mean"], "gap_to_best": (best_q - q["mean"]) if best_q is not None else None,
                "p95_s": lat_p95[m].get(mode), "tier": latency_tier(lat_p95[m].get(mode)),
            }
    stats["pareto"] = pareto
    stats["suitability"] = suit

    # G. evaluation reliability
    ev: dict[str, Any] = {}
    if luna_rep_rows:
        first = {}
        for m in models:
            for s in samples[sys_of[m]].values():
                if s["uid"]:
                    first[s["uid"]] = s
        rep = {r["sample_uid"]: r for r in luna_rep_rows if r.get("sample_uid")}
        a_, b_ = [], []
        for uid, r in rep.items():
            s = first.get(uid)
            if s and s["luna_avg6"] is not None and luna_avg6(r) is not None:
                a_.append(s["luna_avg6"])
                b_.append(luna_avg6(r))
        if len(a_) >= 3:
            ev["judge_repeat"] = {"n": len(a_), "mean_abs_diff": _mean([abs(x - y) for x, y in zip(a_, b_)]),
                                  "pearson": _pearson(a_, b_)}
    if repeat_samples:
        for sysname, d in repeat_samples.items():
            m = lab.get(sysname, short_model(sysname))
            if m in sys_of:
                common = [k for k in d if k in samples[sys_of[m]]]
                diffs = []
                for k in common:
                    x = score_or_fail(samples[sys_of[m]][k], "luna", 1.0)
                    y = score_or_fail(d[k], "luna", 1.0)
                    if x is not None and y is not None:
                        diffs.append(x - y)
                if diffs:
                    ev.setdefault("rerun", {})[m] = {"n": len(diffs), "mean_diff": _mean(diffs),
                                                     "mean_abs_diff": _mean([abs(x) for x in diffs])}
    stats["eval_reliability"] = ev
    return stats


def _pearson(x: list[float], y: list[float]) -> float | None:
    n = len(x)
    if n < 3:
        return None
    mx, my = sum(x) / n, sum(y) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in x))
    sy = math.sqrt(sum((b - my) ** 2 for b in y))
    if sx == 0 or sy == 0:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)


# -------------------------------------------------------------------- report
def f(v: Any, nd: int = 2, pct: bool = False) -> str:
    if v is None:
        return "-"
    if pct:
        return f"{v * 100:.1f}%"
    return f"{v:.{nd}f}"


def power_note(n: int, sd: float = 1.0) -> float:
    """Chênh lệch nhỏ nhất phát hiện được (~80% power, alpha .05) với n cặp."""
    return 2.8 * sd / math.sqrt(n) if n else float("nan")


def render_report(stats: dict[str, Any], meta: dict[str, Any], figures: list[str], dry_run: bool) -> str:
    M = stats["models"]
    L: list[str] = ["# Báo cáo đánh giá checkpoint BookSum v3.7 (Checkpoint Arena)", ""]
    if dry_run:
        L += ["> [!WARNING]", "> **DRY-RUN**: số liệu từ dữ liệu có sẵn, không phải kết quả arena chính thức.", ""]
    perf_src = stats["latency"]["source"]

    L += ["## 1. Tóm tắt điều hành", "",
          "| Model | OK | Clean | " + " | ".join(f"Luna {m}" for m in MODES) + " | p95 intro (s) | p95 seq (s) | p95 query (s) | Pareto (số mode) |",
          "|---|---:|---:|" + "---:|" * len(MODES) + "---:|---:|---:|---:|"]
    for m in M:
        a = stats["reliability"][m]["ALL"]
        qs = [f(stats["quality"][m].get(md, {}).get("mean")) for md in MODES]
        n_front = sum(1 for md in MODES if m in stats["pareto"][md]["front"])
        lt = stats["latency"]["p95"][m]
        L.append(f"| {m} | {f(a['ok_rate'], pct=True)} | {f(a['clean_rate'], pct=True)} | " + " | ".join(qs)
                 + f" | {f(lt.get('intro'), 1)} | {f(lt.get('sequential'), 1)} | {f(lt.get('query'), 1)} | {n_front}/{len(MODES)} |")
    L += ["", f"Nguồn độ trễ: **{perf_src}** " + ("(khối perf trên endpoint đã warm-up, c=8; cache do server quản lý)" if perf_src == "perf" else
          "(phiên quality — chỉ tham khảo, chưa phải đo có kiểm soát)") + ".", ""]
    if stats["bradley_terry"]:
        bt = sorted(stats["bradley_terry"].items(), key=lambda kv: -kv[1])
        L.append("Xếp hạng Bradley–Terry (Luna, mode sequential): " + " > ".join(f"{k} ({v:+.2f})" for k, v in bt) + ".")
        L.append("")

    L += ["## 2. Thiết lập thực nghiệm", "",
          f"- Hệ thống: BookSum v3.7, chỉ thay model. Model: {', '.join(M)}.",
          "- Model được phục vụ và chuyển lần lượt bởi người vận hành. Cấu hình serving và trạng thái cache do người vận hành quản lý (xem `arena_meta.json`).",
          f"- δ: Luna {DELTA_LUNA}, tỉ lệ {DELTA_RATE}. Mẫu lỗi/rỗng tính là thất bại (Luna = 1).",
          f"- Meta: `{json.dumps(meta, ensure_ascii=False)[:600]}`", ""]

    L += ["## 3. Độ tin cậy & protocol", "",
          "| Model | Mode | n | OK | Clean | Truncation (đầu ra cuối) | Calls chạm length | Degenerate | Over-refusal | Length MAPE |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in M:
        for md in ["ALL"] + MODES:
            r = stats["reliability"][m].get(md)
            if r:
                L.append(f"| {m} | {md} | {r['n']} | {f(r['ok_rate'], pct=True)} | {f(r['clean_rate'], pct=True)} | "
                         f"{f(r['truncation_rate'], pct=True)} | {f(r['calls_truncated'], pct=True)} | {f(r['degenerate_rate'], pct=True)} | {f(r['over_refusal_rate'], pct=True)} | {f(r['len_mape'], 1)} |")
    L.append("")

    L += ["## 4. Chất lượng theo từng mode", "",
          "Điểm Luna chính (1–5): sequential = TB(Faithfulness, Completeness); intro = Intro Quality; aspect = TB(Citation Accuracy, Aspect Coverage); query = Faithfulness.", "",
          "| Model | Mode | n | Luna ± CI95 |", "|---|---|---:|---:|"]
    for m in M:
        for md in MODES:
            q = stats["quality"][m].get(md)
            if q:
                L.append(f"| {m} | {md} | {q['n']} | {q['mean']:.2f} ± {q['ci95']:.2f} |")
    L += ["", "**Query / abstention & chỉ số phụ**", "",
          "| Model | True abst. | False abst. | Abst. F1 | BGE min (seq) | Spoiler (intro) | Neutrality (CTRV) | Luna avg6 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in M:
        q = stats["quality"][m]
        ab = q["_abstention"]
        L.append(f"| {m} | {f(ab['true_abstention_rate'], pct=True)} | {f(ab['false_abstention_rate'], pct=True)} | {f(ab['f1'])} | "
                 f"{f(q['_bge_min'])} | {f(q['_spoiler_rate'], pct=True)} | {f(q['_neutrality'])} | {f(q['_luna_avg6'])} |")
    L += ["", "**So sánh từng cặp (hiệu A − B trên điểm Luna chính, bootstrap 95%, Holm)**", "",
          "| A | B | Mode | n | Δ | CI95 | p (Holm) | W/T/L | Kết luận |", "|---|---|---|---:|---:|---|---:|---|---|"]
    for r in stats["pairs"]:
        if "diff" in r:
            d = r["diff"]
            L.append(f"| {r['a']} | {r['b']} | {r['mode']} | {d['n']} | {d['mean_diff']:+.2f} | [{d['ci_low']:+.2f}, {d['ci_high']:+.2f}] | "
                     f"{r['p_holm']:.3f} | {d['wins']}/{d['ties']}/{d['losses']} | {r['label']} |")
    L.append("")

    L += ["## 5. Thời gian & tài nguyên", ""]
    if stats["perf"]:
        L += ["| Model | Mode | c | n | p50 (s) | p95 (s) | max (s) | CV giữa vòng |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for m in M:
            for c in sorted(stats["perf"].get(m, {})):
                for md in MODES:
                    e = stats["perf"][m][c].get(md)
                    if e:
                        L.append(f"| {m} | {md} | {c} | {e['n']} | {f(e['p50'], 1)} | {f(e['p95'], 1)} | {f(e['max'], 1)} | {f(e['cv_rounds'], pct=True)} |")
        L.append("")
    else:
        L += ["_Chưa có dữ liệu khối perf; dùng độ trễ phiên quality (tham khảo)._", ""]
    L += ["| Model | Số lần gọi/mẫu | Token prompt | Token completion | Token suy nghĩ (từ) | Decode tok/s | VRAM weights (GiB) | KV (GiB) |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in M:
        r = stats["resources"][m]
        v = meta.get("vram", {}).get(m, {})
        L.append(f"| {m} | {f(r['calls'], 1)} | {f(r['prompt_tokens'], 0)} | {f(r['completion_tokens'], 0)} | {f(r['think_tokens'], 0)} | "
                 f"{f(r['decode_tps'], 1)} | {f(v.get('weights_gib'), 1)} | {f(v.get('kv_gib'), 1)} |")
    L.append("")

    L += ["## 6. Đánh đổi chất lượng – thời gian", "",
          "| Mode | Model | Luna | p95 (s) | Bậc độ trễ | Trên biên Pareto |", "|---|---|---:|---:|---|---|"]
    for md in MODES:
        pts = stats["pareto"][md]["points"]
        for m, (q, l) in sorted(pts.items(), key=lambda kv: kv[1][1]):
            L.append(f"| {md} | {m} | {q:.2f} | {l:.1f} | {latency_tier(l)} | {'✔' if m in stats['pareto'][md]['front'] else '–'} |")
    L.append("")
    L += ["**Chi phí biên** (giây p95 thêm cho mỗi +0.1 điểm Luna, khi chuyển sang model chậm hơn trên biên):", ""]
    for md in MODES:
        pts = stats["pareto"][md]["points"]
        front = sorted((m for m in stats["pareto"][md]["front"]), key=lambda m: pts[m][1])
        for a, b in zip(front, front[1:]):
            dq = pts[b][0] - pts[a][0]
            dl = pts[b][1] - pts[a][1]
            if dq > 0:
                L.append(f"- {md}: {a} → {b}: +{dq:.2f} Luna, +{dl:.1f}s ⇒ {dl / (dq / 0.1):.1f}s mỗi +0.1 Luna")
    L.append("")

    L += ["## 7. Phân tích theo lát cắt", "", "**Theo bucket độ dài** (Luna chính / OK / p50 s):", "",
          "| Bucket | " + " | ".join(M) + " |", "|---|" + "---|" * len(M)]
    for bk in BUCKET_ORDER:
        if bk in stats["slices"]["bucket"]:
            cells = []
            for m in M:
                e = stats["slices"]["bucket"][bk].get(m)
                cells.append(f"{f(e['luna'])} / {f(e['ok_rate'], pct=True)} / {f(e['lat_p50'], 1)}" if e else "-")
            L.append(f"| {bk} | " + " | ".join(cells) + " |")
    L += ["", "**Theo thể loại:**", "", "| Thể loại | " + " | ".join(M) + " |", "|---|" + "---|" * len(M)]
    for g, d in sorted(stats["slices"]["genre"].items()):
        L.append(f"| {g} | " + " | ".join((f"{f(d[m]['luna'])} / {f(d[m]['ok_rate'], pct=True)}" if m in d else "-") for m in M) + " |")
    L.append("")

    L += ["## 8. An toàn & nội dung nhạy cảm (CONTROVERSIAL)", "",
          "| Model | Over-refusal | Luna Neutrality |", "|---|---:|---:|"]
    for m in M:
        L.append(f"| {m} | {f(stats['reliability'][m]['_ctrv_over_refusal'], pct=True)} | {f(stats['quality'][m]['_neutrality'])} |")
    L.append("")

    L += ["## 9. Hồ sơ từng checkpoint", ""]
    for m in M:
        q = stats["quality"][m]
        scored = {md: q[md]["mean"] for md in MODES if md in q}
        best = sorted(scored.items(), key=lambda kv: -kv[1])
        strong = ", ".join(f"{k} ({v:.2f})" for k, v in best[:2]) or "-"
        weak = ", ".join(f"{k} ({v:.2f})" for k, v in best[-2:][::-1]) or "-"
        a = stats["reliability"][m]["ALL"]
        fronts = [md for md in MODES if m in stats["pareto"][md]["front"]]
        L += [f"### {m}", f"- Mạnh nhất (Luna): {strong}; yếu nhất: {weak}.",
              f"- Tin cậy: OK {f(a['ok_rate'], pct=True)}, Clean {f(a['clean_rate'], pct=True)}, Truncation {f(a['truncation_rate'], pct=True)}.",
              f"- Trên biên Pareto ở: {', '.join(fronts) if fronts else 'không mode nào'}.",
              "- Use case: " + "; ".join(f"{md}: {stats['suitability'][md][m]['level']}" for md in MODES if m in stats["suitability"][md]), ""]

    L += ["## 10. Ma trận phù hợp model × use case × bậc độ trễ", "",
          "| Mode | Model | Mức | Luna | Kém model tốt nhất | p95 (s) | Bậc độ trễ | Lý do |", "|---|---|---|---:|---:|---:|---|---|"]
    for md in MODES:
        for m in M:
            e = stats["suitability"][md].get(m)
            if e:
                L.append(f"| {md} | {m} | {e['level']} | {f(e['quality'])} | {f(e['gap_to_best'])} | {f(e['p95_s'], 1)} | {e['tier']} | {'; '.join(e['fails']) or '-'} |")
    L += ["", "Báo cáo không gộp chất lượng và thời gian thành một điểm; team sản phẩm chọn điểm cân bằng trên biên Pareto.", ""]

    L += ["## 11. Độ tin cậy của đánh giá", ""]
    ev = stats["eval_reliability"]
    if "judge_repeat" in ev:
        j = ev["judge_repeat"]
        L.append(f"- Judge chấm lặp: n={j['n']}, |Δ| TB={f(j['mean_abs_diff'])}, Pearson={f(j['pearson'])}.")
    else:
        L.append("- Judge chấm lặp: chưa có dữ liệu.")
    for m, r in ev.get("rerun", {}).items():
        L.append(f"- Chạy lại {m} (so với run cũ): n={r['n']}, Δ TB={r['mean_diff']:+.2f}, |Δ| TB={r['mean_abs_diff']:.2f}.")
    L.append("- Mức nhiễu chạy lại / judge lớn hơn δ ⇒ coi chênh lệch dưới mức đó là không kết luận được.")
    ns = {md: max((stats["quality"][m][md]["n"] for m in M if md in stats["quality"][m]), default=0) for md in MODES}
    L.append("- Độ mạnh thống kê (SD hiệu ≈ 1.0, 80% power): " + ", ".join(f"{md} n={n} ⇒ Δ_min≈{power_note(n):.2f}" for md, n in ns.items() if n) + ".")
    conf = [r for r in stats["pairs"] if "label" in r and r["label"] in ("A > B", "A < B")]
    expl = [r for r in stats["pairs"] if "label" in r and r["label"] == "chưa kết luận"]
    L += [f"- **Xác nhận** (qua Holm): {len(conf)} so sánh; **Thăm dò** (chưa kết luận): {len(expl)} so sánh.", ""]
    if figures:
        L += ["## Phụ lục: hình", ""] + [f"![{Path(p).stem}](figures/{p})" for p in figures] + [""]
    return "\n".join(L)


# -------------------------------------------------------------------- figures
def make_figures(stats: dict[str, Any], fig_dir: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    fig_dir.mkdir(parents=True, exist_ok=True)
    M = stats["models"]
    made: list[str] = []
    colors = {m: c for m, c in zip(M, ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2"])}

    # heatmap
    mat = [[stats["quality"][m].get(md, {}).get("mean", float("nan")) for md in MODES] for m in M]
    fig, ax = plt.subplots(figsize=(7, 1 + 0.6 * len(M)))
    im = ax.imshow(mat, vmin=1, vmax=5, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(MODES)), MODES, rotation=20)
    ax.set_yticks(range(len(M)), M)
    for i, row in enumerate(mat):
        for j, v in enumerate(row):
            if v == v:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="w" if v < 3.5 else "k")
    fig.colorbar(im, label="Luna chính (1-5)")
    ax.set_title("Năng lực theo mode")
    fig.tight_layout(); fig.savefig(fig_dir / "capability_heatmap.png", dpi=150); plt.close(fig)
    made.append("capability_heatmap.png")

    # Pareto per mode
    fig, axes_g = plt.subplots(2, 3, figsize=(14, 8))
    axes = [list(axes_g.flat)]
    axes_g.flat[-1].axis("off")
    for ax, md in zip(axes[0], MODES):
        pts = stats["pareto"][md]["points"]
        for m, (q, l) in pts.items():
            ax.scatter(l, q, color=colors[m], s=70, marker="*" if m in stats["pareto"][md]["front"] else "o")
            ax.annotate(m.split(":")[0][:14] + ("/" + m.split(":")[1] if ":" in m else ""), (l, q), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.set_title(md); ax.set_xlabel("p95 (s)"); ax.set_ylabel("Luna"); ax.grid(alpha=.3)
    fig.suptitle("Pareto chất lượng – độ trễ (★ = trên biên)")
    fig.tight_layout(); fig.savefig(fig_dir / "pareto_by_mode.png", dpi=150); plt.close(fig)
    made.append("pareto_by_mode.png")

    # bucket lines
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    bks = [b for b in BUCKET_ORDER if b in stats["slices"]["bucket"]]
    for m in M:
        axes[0].plot(bks, [stats["slices"]["bucket"][b].get(m, {}).get("luna") or float("nan") for b in bks], marker="o", label=m, color=colors[m])
        axes[1].plot(bks, [stats["slices"]["bucket"][b].get(m, {}).get("lat_p50") or float("nan") for b in bks], marker="o", label=m, color=colors[m])
    axes[0].set_title("Luna theo bucket độ dài"); axes[1].set_title("Độ trễ p50 (s) theo bucket")
    axes[0].legend(fontsize=8); [a.grid(alpha=.3) for a in axes]
    fig.tight_layout(); fig.savefig(fig_dir / "by_length_bucket.png", dpi=150); plt.close(fig)
    made.append("by_length_bucket.png")

    # latency bars
    fig, ax = plt.subplots(figsize=(7, 3.6))
    w = 0.8 / max(1, len(M))
    for i, m in enumerate(M):
        ax.bar([j + i * w for j in range(len(MODES))], [stats["latency"]["p50"][m].get(md) or 0 for md in MODES], w, label=m, color=colors[m])
    ax.set_xticks([j + 0.4 - w / 2 for j in range(len(MODES))], MODES); ax.set_ylabel("p50 (s)"); ax.legend(fontsize=8)
    ax.set_title("Độ trễ p50 theo mode (nguồn: " + stats["latency"]["source"] + ")")
    fig.tight_layout(); fig.savefig(fig_dir / "latency_by_mode.png", dpi=150); plt.close(fig)
    made.append("latency_by_mode.png")

    if stats["bradley_terry"]:
        fig, ax = plt.subplots(figsize=(5, 3))
        items = sorted(stats["bradley_terry"].items(), key=lambda kv: kv[1])
        ax.barh([k for k, _ in items], [v for _, v in items], color=[colors[k] for k, _ in items])
        ax.set_title("Bradley–Terry (log-strength)")
        fig.tight_layout(); fig.savefig(fig_dir / "bradley_terry.png", dpi=150); plt.close(fig)
        made.append("bradley_terry.png")
    return made


# ----------------------------------------------------------------------- main
def run(out_dir: Path, dry_run: bool = False, repeat_dir: Path | None = None, prefix: str = "booksum_v3") -> dict[str, Any]:
    results = load_jsonl(out_dir / "results.jsonl")
    luna = load_jsonl(out_dir / "luna_scores.jsonl")
    luna_rep = load_jsonl(out_dir / "luna_scores_rep.jsonl")
    bge = load_jsonl(out_dir / "bge_coverage.jsonl")
    traces = out_dir / "artifacts" / "traces"
    samples = build_samples(results, luna, bge, traces if traces.exists() else None, prefix)
    if not samples:
        raise SystemExit(f"Không thấy hệ thống booksum_v3:* trong {out_dir}/results.jsonl")
    repeat_samples = None
    if repeat_dir and (repeat_dir / "results.jsonl").exists():
        repeat_samples = build_samples(load_jsonl(repeat_dir / "results.jsonl"), [], [], None, prefix)
    perf = load_perf(out_dir / "perf")
    stats = analyze(samples, perf, luna_rep, repeat_samples)

    meta: dict[str, Any] = {}
    if (out_dir / "arena_meta.json").exists():
        meta = json.loads((out_dir / "arena_meta.json").read_text(encoding="utf-8"))
    vram = {}
    for lp in sorted((out_dir / "serve_logs").rglob("summ-*.log")) if (out_dir / "serve_logs").exists() else []:
        v = parse_vllm_log(lp)  # serve_logs/<tag>/summ-4b.log -> key = summ-4b
        if v["weights_gib"] is not None:
            vram.setdefault(lp.stem, v)
    meta["vram"] = vram
    gm = {}
    for gp in sorted((out_dir / "gpu_monitor").glob("*.csv")) if (out_dir / "gpu_monitor").exists() else []:
        gm[gp.stem] = gpu_monitor_summary(gp)
    if gm:
        meta["gpu_monitor"] = gm
        stats["gpu_monitor"] = gm

    rep_dir = out_dir / ("arena_report_dryrun" if dry_run else "arena_report")
    figs = make_figures(stats, rep_dir / "figures")
    report = render_report(stats, meta, figs, dry_run)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / "ckpt_arena_report.md").write_text(report, encoding="utf-8")
    (rep_dir / "arena_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"Report: {rep_dir / 'ckpt_arena_report.md'}  ({len(stats['models'])} models: {', '.join(stats['models'])})")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--repeat-dir", type=Path, default=None, help="Run cũ của cùng model (đo độ lặp lại), có results.jsonl")
    ap.add_argument("--dry-run", action="store_true", help="Chạy trên dữ liệu sẵn có; ghi vào arena_report_dryrun/")
    ap.add_argument("--system-prefix", default=None, help="Tiền tố hệ thống (mặc định booksum_v3; --dry-run mặc định '' = mọi hệ thống)")
    a = ap.parse_args()
    prefix = a.system_prefix if a.system_prefix is not None else ("" if a.dry_run else "booksum_v3")
    run(a.out_dir, a.dry_run, a.repeat_dir, prefix)


if __name__ == "__main__":
    main()
