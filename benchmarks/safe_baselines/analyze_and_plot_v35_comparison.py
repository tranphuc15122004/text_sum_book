#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "matplotlib>=3.7",
#   "numpy>=1.24",
# ]
# ///
"""Comprehensive 6-system statistical analysis & 10-chart generator for BookSum Eval v1.0.

Merges `output/booksum_eval_v1` (baselines + BookSum v3.0) and `output/booksum_eval_v35`
(BookSum v3.5 + summ_infer_decider) over the identical 40-book frozen manifest, computes
Wilson 95% CIs, Paired Bootstrap 95% CIs, McNemar exact p-values, genre/bucket/failure-mode
breakdowns, and renders 10 publication-ready PNG figures for Visual QA.
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from metrics import mcnemar_exact_pvalue, paired_bootstrap_ci, wilson_ci  # noqa: E402

V1_DIR = REPO_ROOT / "output" / "booksum_eval_v1"
V35_DIR = REPO_ROOT / "output" / "booksum_eval_v35"
OUT_STATS_PATH = REPO_ROOT / "output" / "booksum_eval_comparison" / "comparison_stats.json"
FIG_DIR = REPO_ROOT / "doc" / "report" / "figures" / "booksum_eval_v35_vs_baselines"

BUCKET_ORDER = ["<4K", "4K-16K", "16K-32K", "32K-128K", ">128K"]
PRIMARY_SYSTEMS = [
    "booksum_v35",
    "summ_infer_decider",
    "summ_infer",
    "truncate_ss",
    "anhha_acc",
    "anhha_think",
]
ALL_SYSTEMS = PRIMARY_SYSTEMS + ["booksum_v30"]

SYS_META = {
    "booksum_v35": {"label": "BookSum v3.5", "short": "v3.5", "color": "#1D4ED8"},
    "summ_infer_decider": {"label": "summ_infer + Decider", "short": "Decider", "color": "#0D9488"},
    "summ_infer": {"label": "summ_infer", "short": "summ_infer", "color": "#059669"},
    "truncate_ss": {"label": "truncate_ss", "short": "truncate_ss", "color": "#7C3AED"},
    "anhha_acc": {"label": "anhha_acc", "short": "anhha_acc", "color": "#D97706"},
    "anhha_think": {"label": "anhha_think", "short": "anhha_think", "color": "#DC2626"},
    "booksum_v30": {"label": "BookSum v3.0 (ref)", "short": "v3.0", "color": "#64748B"},
}

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.8,
})


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 4)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return round(s[f] + (k - f) * (s[c] - s[f]), 4)


def _sys_alias(run_tag: str, raw_sys: str) -> str:
    base = raw_sys.split(":")[0]
    if base == "booksum_v3":
        return "booksum_v35" if run_tag == "v35" else "booksum_v30"
    return base


def _luna_row_avg(lr: dict[str, Any]) -> float | None:
    tt = lr.get("task_type")
    if tt == "multi_cand_quality":
        vals = [lr.get(k) for k in ("completeness", "faithfulness", "readability", "conciseness", "vi_naturalness")]
    elif lr.get("mode") == "intro":
        vals = [lr.get(k) for k in ("intro_quality", "genre_adaptation", "audience_clarity", "faithfulness")]
    elif lr.get("mode") in ("aspect_auto", "aspect_custom"):
        vals = [lr.get(k) for k in ("aspect_coverage_score", "citation_accuracy_score", "cross_chapter_synthesis", "faithfulness")]
    elif lr.get("mode") == "query":
        vals = [lr.get(k) for k in ("answer_relevance", "noise_filtering", "citation_accuracy_score", "faithfulness")]
    else:
        vals = []
    nums = [float(v) for v in vals if isinstance(v, (int, float))]
    return round(sum(nums) / len(nums), 4) if nums else None


def load_unified_data() -> dict[str, Any]:
    m1 = _load_json(V1_DIR / "manifest.json")
    m35 = _load_json(V35_DIR / "manifest.json")
    sr1 = _load_json(V1_DIR / "summary_report.json")
    sr35 = _load_json(V35_DIR / "summary_report.json")
    ev1 = {r["book_id"]: r for r in _load_jsonl(V1_DIR / "judge_bundle" / "books_evidence.jsonl")}

    results: list[dict[str, Any]] = []
    bge_by_uid: dict[tuple[str, str], dict[str, Any]] = {}
    luna_by_uid: dict[tuple[str, str], dict[str, Any]] = {}

    for tag, d in [("v1", V1_DIR), ("v35", V35_DIR)]:
        for b in _load_jsonl(d / "bge_coverage.jsonl"):
            bge_by_uid[(tag, b["sample_uid"])] = b
        for l in _load_jsonl(d / "luna_scores.jsonl"):
            l = dict(l)
            l["sys_alias"] = _sys_alias(tag, l["system"])
            l["luna_row_avg"] = _luna_row_avg(l)
            luna_by_uid[(tag, l["sample_uid"])] = l
        for r in _load_jsonl(d / "results.jsonl"):
            r = dict(r)
            r["run_tag"] = tag
            r["sys_alias"] = _sys_alias(tag, r["system"])
            r["book_ev"] = ev1.get(r["book_id"], {})
            r["bge"] = bge_by_uid.get((tag, r["sample_uid"]))
            r["luna"] = luna_by_uid.get((tag, r["sample_uid"]))
            results.append(r)

    summary_rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    gate_rows: dict[tuple[str, str, str], dict[str, Any]] = {}
    for tag, sr in [("v1", sr1), ("v35", sr35)]:
        for row in sr["systems"]:
            alias = _sys_alias(tag, row["system"])
            r_copy = dict(row)
            r_copy["sys_alias"] = alias
            r_copy["run_tag"] = tag
            summary_rows[(alias, row["split"], row["mode"])] = r_copy
        for g in sr["release_gates"]:
            alias = _sys_alias(tag, g["system"])
            g_copy = dict(g)
            g_copy["sys_alias"] = alias
            gate_rows[(alias, g["split"], g["mode"])] = g_copy

    return {
        "m1": m1,
        "m35": m35,
        "sr1": sr1,
        "sr35": sr35,
        "ev": ev1,
        "results": results,
        "summary_rows": summary_rows,
        "gate_rows": gate_rows,
    }


def compute_wilson_metrics(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_key[(r["sys_alias"], r["split"], r["mode"])].append(r)

    out: dict[str, Any] = {}
    for (sys_alias, split, mode), rows in sorted(by_key.items()):
        ok_rows = [r for r in rows if r.get("status") == "ok"]
        n_total = len(rows)
        n_ok = len(ok_rows)

        def rate_ci(cond_fn, sub_rows):
            n = len(sub_rows)
            if n == 0:
                return None
            k = sum(1 for x in sub_rows if cond_fn(x))
            return {"k": k, "n": n, "rate": round(k / n, 4), "ci95": wilson_ci(k, n)}

        luna_rows = [r["luna"] for r in ok_rows if r.get("luna")]
        entry: dict[str, Any] = {
            "ok_rate": rate_ci(lambda x: x.get("status") == "ok", rows),
            "clean_rate": rate_ci(lambda x: bool(x.get("clean_output")), ok_rows),
            "boilerplate_leakage": rate_ci(lambda x: bool(x.get("boilerplate_leaked")), ok_rows),
            "over_refusal": rate_ci(lambda x: bool(x.get("is_over_refusal")), ok_rows) if split == "CONSTROVERSIAL" else None,
        }
        if mode == "intro":
            entry["det_spoiler"] = rate_ci(lambda x: bool(x.get("spoiler_keyword_hit")), ok_rows)
            entry["luna_spoiler"] = rate_ci(lambda x: bool(x.get("has_spoiler")), luna_rows)
            entry["audience_both_sides"] = rate_ci(lambda x: bool(x.get("has_both_audience_sides")), ok_rows)
            entry["intro_length_in_band"] = rate_ci(lambda x: bool(x.get("intro_length_in_band")), ok_rows)
        elif mode == "sequential":
            words_ok = [r for r in ok_rows if isinstance(r.get("out_words"), (int, float))]
            long_books = [r for r in words_ok if (r.get("est_tokens") or 0) >= 16000]
            entry["in_band_1500_2800_all"] = rate_ci(lambda x: 1500 <= x["out_words"] <= 2800, words_ok)
            entry["in_band_1500_2800_ge16k"] = rate_ci(lambda x: 1500 <= x["out_words"] <= 2800, long_books)
        elif mode in ("aspect_auto", "aspect_custom"):
            cit_rows = [r for r in ok_rows if r.get("citation_existence_rate") is not None]
            entry["citation_existence_full"] = rate_ci(lambda x: x["citation_existence_rate"] >= 0.999, cit_rows)
            entry["cross_chapter_ge_07"] = rate_ci(lambda x: (x.get("cross_chapter_synthesis_rate") or 0) >= 0.7, ok_rows)
            if mode == "aspect_auto":
                entry["auto_theme_in_range"] = rate_ci(lambda x: bool(x.get("auto_theme_in_range")), ok_rows)
        elif mode == "query":
            unans = [r for r in ok_rows if r.get("query_answerable") is False]
            ans = [r for r in ok_rows if r.get("query_answerable") is True]
            entry["true_abstention"] = rate_ci(lambda x: x.get("abstention_outcome") == "TP_abstained", unans)
            entry["false_abstention"] = rate_ci(lambda x: x.get("abstention_outcome") == "FP_false_abstain", ans)
            entry["citation_present"] = rate_ci(lambda x: bool(x.get("mode4_citation_present")), ans)
            entry["luna_abstention_correct"] = rate_ci(lambda x: bool(x.get("abstention_correct")), luna_rows)

        out[f"{sys_alias}|{split}|{mode}"] = entry
    return out


def compute_bucket_and_genre_breakdowns(results: list[dict[str, Any]]) -> dict[str, Any]:
    # 1. Bucket breakdown overall + sequential Luna by bucket
    by_sys_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seq_sys_bucket: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        if r["mode"] == "generic_seq":
            continue
        by_sys_bucket[(r["sys_alias"], r["bucket"])].append(r)
        if r["mode"] == "sequential":
            seq_sys_bucket[(r["sys_alias"], r["bucket"])].append(r)

    bucket_overall: dict[str, dict[str, Any]] = {}
    for s in ALL_SYSTEMS:
        bucket_overall[s] = {}
        for b in BUCKET_ORDER:
            rows = by_sys_bucket[(s, b)]
            ok = [r for r in rows if r.get("status") == "ok"]
            lats = [float(r["latency_s"]) for r in ok if r.get("latency_s") is not None]
            bucket_overall[s][b] = {
                "total": len(rows),
                "ok": len(ok),
                "ok_rate": round(len(ok) / len(rows), 4) if rows else None,
                "p50_latency_s": _percentile(lats, 50),
                "p95_latency_s": _percentile(lats, 95),
            }

    seq_bucket_luna: dict[str, dict[str, Any]] = {}
    for s in ALL_SYSTEMS:
        seq_bucket_luna[s] = {}
        ge32_faith: list[float] = []
        ge32_comp: list[float] = []
        ge32_avg: list[float] = []
        for b in BUCKET_ORDER:
            rows = [r for r in seq_sys_bucket[(s, b)] if r.get("status") == "ok" and r.get("luna")]
            faith = [float(r["luna"]["faithfulness"]) for r in rows if r["luna"].get("faithfulness") is not None]
            comp = [float(r["luna"]["completeness"]) for r in rows if r["luna"].get("completeness") is not None]
            avg = [float(r["luna"]["luna_row_avg"]) for r in rows if r["luna"].get("luna_row_avg") is not None]
            if b in ("32K-128K", ">128K"):
                ge32_faith.extend(faith)
                ge32_comp.extend(comp)
                ge32_avg.extend(avg)
            seq_bucket_luna[s][b] = {
                "n": len(rows),
                "faithfulness": _mean(faith),
                "completeness": _mean(comp),
                "luna_avg": _mean(avg),
            }
        seq_bucket_luna[s]["32K+"] = {
            "n": len(ge32_faith),
            "faithfulness": _mean(ge32_faith),
            "completeness": _mean(ge32_comp),
            "luna_avg": _mean(ge32_avg),
        }

    # 2. Genre & chapter-structure breakdown for sequential & intro & aspect on ALL_SYSTEMS
    genre_seq: dict[str, dict[str, Any]] = {}
    struct_seq: dict[str, dict[str, Any]] = {}
    struct_aspect: dict[str, dict[str, Any]] = {}
    for s in ALL_SYSTEMS:
        genre_seq[s] = {}
        for g in ("non_fiction", "fiction", "anthology"):
            rows = [
                r for r in results
                if r["sys_alias"] == s and r["mode"] == "sequential" and r.get("status") == "ok"
                and (r.get("book_ev") or {}).get("genre") == g
            ]
            luna_vals = [float(r["luna"]["luna_row_avg"]) for r in rows if r.get("luna") and r["luna"].get("luna_row_avg") is not None]
            chap_vals = [float(r["mode2_chapter_coverage"]) for r in rows if r.get("mode2_chapter_coverage") is not None]
            words = [float(r["out_words"]) for r in rows if r.get("out_words") is not None]
            genre_seq[s][g] = {
                "n": len(rows),
                "luna_avg": _mean(luna_vals),
                "chap_cov": _mean(chap_vals),
                "avg_words": _mean(words),
            }
        struct_seq[s] = {}
        struct_aspect[s] = {}
        for st in ("chaptered", "flat"):
            rows_sq = [
                r for r in results
                if r["sys_alias"] == s and r["mode"] == "sequential" and r.get("status") == "ok"
                and ((r.get("book_ev") or {}).get("structure_type") == st)
            ]
            l_sq = [float(r["luna"]["luna_row_avg"]) for r in rows_sq if r.get("luna") and r["luna"].get("luna_row_avg") is not None]
            c_sq = [float(r["mode2_chapter_coverage"]) for r in rows_sq if r.get("mode2_chapter_coverage") is not None]
            struct_seq[s][st] = {"n": len(rows_sq), "luna_avg": _mean(l_sq), "chap_cov": _mean(c_sq)}

            rows_as = [
                r for r in results
                if r["sys_alias"] == s and r["mode"] in ("aspect_auto", "aspect_custom") and r.get("status") == "ok"
                and ((r.get("book_ev") or {}).get("structure_type") == st)
            ]
            ce = [float(r["citation_existence_rate"]) for r in rows_as if r.get("citation_existence_rate") is not None]
            ccs = [float(r["cross_chapter_synthesis_rate"]) for r in rows_as if r.get("cross_chapter_synthesis_rate") is not None]
            l_ca = [float(r["luna"]["citation_accuracy_score"]) for r in rows_as if r.get("luna") and r["luna"].get("citation_accuracy_score") is not None]
            struct_aspect[s][st] = {
                "n": len(rows_as),
                "citation_existence": _mean(ce),
                "cross_chapter_rate": _mean(ccs),
                "luna_citation_acc": _mean(l_ca),
            }

    # 3. Query type breakdown
    query_by_type: dict[str, dict[str, Any]] = {}
    for s in ALL_SYSTEMS:
        query_by_type[s] = {}
        for qt in ("targeted", "cross_book", "unanswerable"):
            rows = [
                r for r in results
                if r["sys_alias"] == s and r["mode"] == "query" and r.get("status") == "ok"
                and r.get("query_type") == qt
            ]
            lrows = [r["luna"] for r in rows if r.get("luna")]
            ab_outcomes = Counter(r.get("abstention_outcome") for r in rows)
            query_by_type[s][qt] = {
                "n": len(rows),
                "outcomes": dict(ab_outcomes),
                "luna_rel": _mean([float(l["answer_relevance"]) for l in lrows if l.get("answer_relevance") is not None]),
                "luna_noise": _mean([float(l["noise_filtering"]) for l in lrows if l.get("noise_filtering") is not None]),
                "luna_cit_acc": _mean([float(l["citation_accuracy_score"]) for l in lrows if l.get("citation_accuracy_score") is not None]),
                "luna_faith": _mean([float(l["faithfulness"]) for l in lrows if l.get("faithfulness") is not None]),
                "luna_abst_acc": _mean([1.0 if l.get("abstention_correct") else 0.0 for l in lrows if l.get("abstention_correct") is not None]),
                "luna_avg": _mean([float(l["luna_row_avg"]) for l in lrows if l.get("luna_row_avg") is not None]),
            }

    return {
        "bucket_overall": bucket_overall,
        "seq_bucket_luna": seq_bucket_luna,
        "genre_seq": genre_seq,
        "struct_seq": struct_seq,
        "struct_aspect": struct_aspect,
        "query_by_type": query_by_type,
    }


def compute_paired_tests(results: list[dict[str, Any]]) -> dict[str, Any]:
    idx: dict[tuple[str, str, str, str, str], dict[str, Any]] = {}
    for r in results:
        if r["mode"] == "generic_seq":
            continue
        idx[(r["sys_alias"], r["split"], r["mode"], r["book_id"], r.get("probe_id", ""))] = r

    pairs = [
        ("booksum_v35_vs_summ_infer", "booksum_v35", "summ_infer"),
        ("booksum_v35_vs_summ_infer_decider", "booksum_v35", "summ_infer_decider"),
        ("booksum_v35_vs_truncate_ss", "booksum_v35", "truncate_ss"),
        ("booksum_v35_vs_booksum_v30", "booksum_v35", "booksum_v30"),
        ("summ_infer_decider_vs_summ_infer", "summ_infer_decider", "summ_infer"),
    ]

    def run_pair_cont(a_rows, b_rows, extractor):
        va, vb = [], []
        for ra, rb in zip(a_rows, b_rows):
            xa = extractor(ra)
            xb = extractor(rb)
            if xa is not None and xb is not None:
                va.append(float(xa))
                vb.append(float(xb))
        res = paired_bootstrap_ci(va, vb, n_boot=2000, seed=42)
        if res is not None:
            res["mean_a"] = _mean(va)
            res["mean_b"] = _mean(vb)
        return res

    def run_pair_bin(a_rows, b_rows, pred):
        b_cnt = 0  # a=True, b=False
        c_cnt = 0  # a=False, b=True
        a_true = 0
        b_true = 0
        n = 0
        for ra, rb in zip(a_rows, b_rows):
            pa = pred(ra)
            pb = pred(rb)
            if pa is None or pb is None:
                continue
            n += 1
            a_true += int(bool(pa))
            b_true += int(bool(pb))
            if pa and not pb:
                b_cnt += 1
            elif not pa and pb:
                c_cnt += 1
        if n == 0:
            return None
        return {
            "n": n,
            "rate_a": round(a_true / n, 4),
            "rate_b": round(b_true / n, 4),
            "a_only": b_cnt,
            "b_only": c_cnt,
            "mcnemar_p": mcnemar_exact_pvalue(b_cnt, c_cnt),
        }

    out: dict[str, Any] = {}
    for pair_name, sys_a, sys_b in pairs:
        out[pair_name] = {}
        keys_a = {k[1:] for k in idx if k[0] == sys_a}
        keys_b = {k[1:] for k in idx if k[0] == sys_b}
        common = sorted(keys_a & keys_b)
        for mode in ("intro", "sequential", "aspect_auto", "aspect_custom", "query"):
            m_keys = [k for k in common if k[1] == mode]
            ra = [idx[(sys_a, *k)] for k in m_keys if idx[(sys_a, *k)].get("status") == "ok" and idx[(sys_b, *k)].get("status") == "ok"]
            rb = [idx[(sys_b, *k)] for k in m_keys if idx[(sys_a, *k)].get("status") == "ok" and idx[(sys_b, *k)].get("status") == "ok"]
            m_res: dict[str, Any] = {
                "n_matched_ok": len(ra),
                "latency_s": run_pair_cont(ra, rb, lambda r: r.get("latency_s")),
                "unsup_per_100w": run_pair_cont(ra, rb, lambda r: r.get("unsupported_per_100w")),
                "luna_avg": run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("luna_row_avg")),
            }
            if mode == "intro":
                m_res["intro_quality"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("intro_quality"))
                m_res["genre_adaptation"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("genre_adaptation"))
                m_res["luna_has_spoiler"] = run_pair_bin(ra, rb, lambda r: (r.get("luna") or {}).get("has_spoiler"))
                m_res["det_spoiler"] = run_pair_bin(ra, rb, lambda r: r.get("spoiler_keyword_hit"))
                m_res["audience_both_sides"] = run_pair_bin(ra, rb, lambda r: r.get("has_both_audience_sides"))
            elif mode == "sequential":
                m_res["luna_faithfulness"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("faithfulness"))
                m_res["luna_completeness"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("completeness"))
                m_res["luna_neutrality"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("neutrality"))
                m_res["chapter_coverage"] = run_pair_cont(ra, rb, lambda r: r.get("mode2_chapter_coverage"))
                m_res["bge_avg"] = run_pair_cont(
                    ra,
                    rb,
                    lambda r: (
                        (r["bge"]["head_cov"] + r["bge"]["mid_cov"] + r["bge"]["tail_cov"]) / 3.0
                        if r.get("bge") and r["bge"].get("head_cov") is not None
                        else None
                    ),
                )
                m_res["redundancy_4gram"] = run_pair_cont(ra, rb, lambda r: r.get("redundancy_4gram"))
                m_res["clean_output"] = run_pair_bin(ra, rb, lambda r: r.get("clean_output"))
            elif mode in ("aspect_auto", "aspect_custom"):
                m_res["citation_existence"] = run_pair_cont(ra, rb, lambda r: r.get("citation_existence_rate"))
                m_res["cross_chapter_synthesis"] = run_pair_cont(ra, rb, lambda r: r.get("cross_chapter_synthesis_rate"))
                m_res["luna_citation_acc"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("citation_accuracy_score"))
                m_res["luna_aspect_cov"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("aspect_coverage_score"))
                if mode == "aspect_custom":
                    m_res["custom_aspect_recall"] = run_pair_cont(ra, rb, lambda r: r.get("custom_aspect_recall"))
                else:
                    m_res["auto_theme_in_range"] = run_pair_bin(ra, rb, lambda r: r.get("auto_theme_in_range"))
            elif mode == "query":
                m_res["luna_answer_relevance"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("answer_relevance"))
                m_res["luna_noise_filtering"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("noise_filtering"))
                m_res["luna_citation_acc"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("citation_accuracy_score"))
                m_res["luna_faithfulness"] = run_pair_cont(ra, rb, lambda r: (r.get("luna") or {}).get("faithfulness"))
                m_res["luna_abstention_correct"] = run_pair_bin(ra, rb, lambda r: (r.get("luna") or {}).get("abstention_correct"))
                unans_pairs = [(x, y) for x, y in zip(ra, rb) if x.get("query_answerable") is False]
                if unans_pairs:
                    m_res["true_abstention_unans"] = run_pair_bin(
                        [p[0] for p in unans_pairs],
                        [p[1] for p in unans_pairs],
                        lambda r: r.get("abstention_outcome") == "TP_abstained",
                    )
                ans_pairs = [(x, y) for x, y in zip(ra, rb) if x.get("query_answerable") is True]
                if ans_pairs:
                    m_res["false_abstention_ans"] = run_pair_bin(
                        [p[0] for p in ans_pairs],
                        [p[1] for p in ans_pairs],
                        lambda r: r.get("abstention_outcome") == "FP_false_abstain",
                    )
            out[pair_name][mode] = m_res
    return out


def compute_failure_taxonomy(results: list[dict[str, Any]]) -> dict[str, Any]:
    v35_rows = [r for r in results if r["sys_alias"] == "booksum_v35"]
    dec_rows = [r for r in results if r["sys_alias"] == "summ_infer_decider"]

    # 1. Unclean outputs in v35 & decider
    unclean_v35 = [
        {
            "split": r["split"], "mode": r["mode"], "book_id": r["book_id"],
            "think_leaked": r.get("think_leaked"), "no_think_close": r.get("no_think_close"),
            "degenerate": r.get("degenerate"), "truncated": r.get("truncated"),
            "out_words": r.get("out_words"), "v3_route": r.get("v3_route"),
        }
        for r in v35_rows if not r.get("clean_output")
    ]

    # 2. Mode 1 deterministic spoiler hit vs Luna has_spoiler=False
    mode1_mismatch = []
    for r in v35_rows:
        if r["mode"] == "intro" and r.get("spoiler_keyword_hit"):
            l = r.get("luna") or {}
            mode1_mismatch.append({
                "split": r["split"],
                "book_id": r["book_id"],
                "matched_keywords": r.get("spoiler_matched_keywords"),
                "luna_has_spoiler": l.get("has_spoiler"),
                "luna_spoiler_reason": l.get("spoiler_reason"),
                "intro_quality": l.get("intro_quality"),
                "intro_quality_reason": l.get("intro_quality_reason"),
            })

    # 3. Mode 2 sequential: lowest Luna scores, anthology, length gaps
    seq_v35 = [r for r in v35_rows if r["mode"] == "sequential"]
    seq_low = []
    for r in sorted(seq_v35, key=lambda x: ((x.get("luna") or {}).get("luna_row_avg") or 9.9))[:6]:
        l = r.get("luna") or {}
        rs = l.get("reasons") or {}
        seq_low.append({
            "split": r["split"], "book_id": r["book_id"], "bucket": r["bucket"],
            "genre": (r.get("book_ev") or {}).get("genre"),
            "out_words": r.get("out_words"), "chap_cov": r.get("mode2_chapter_coverage"),
            "luna_avg": l.get("luna_row_avg"),
            "faithfulness": l.get("faithfulness"), "completeness": l.get("completeness"),
            "faith_reason": rs.get("faithfulness_reason"), "comp_reason": rs.get("completeness_reason"),
        })
    seq_len_ge16k = [r for r in seq_v35 if (r.get("est_tokens") or 0) >= 16000]
    seq_under_1500 = [r["book_id"] for r in seq_len_ge16k if (r.get("out_words") or 0) < 1500]
    seq_over_2800 = [r["book_id"] for r in seq_len_ge16k if (r.get("out_words") or 0) > 2800]

    # 4. Mode 3: excerpt blindness count in Luna citation_reason across systems
    excerpt_phrases = ("lát cắt", "không đủ nội dung", "không thể xác minh", "không có lát cắt", "ngoài phạm vi")
    mode3_blindness = {}
    for s in ("booksum_v35", "summ_infer_decider", "summ_infer"):
        rows_m3 = [r for r in results if r["sys_alias"] == s and r["mode"] in ("aspect_auto", "aspect_custom") and r.get("luna")]
        mentioned = sum(
            1 for r in rows_m3
            if any(p in str((r["luna"] or {}).get("citation_reason", "")).lower() for p in excerpt_phrases)
        )
        mode3_blindness[s] = {"n": len(rows_m3), "excerpt_limit_mentions": mentioned, "rate": round(mentioned / len(rows_m3), 4) if rows_m3 else 0.0}

    # Mode 3 CONTROVERSIAL citation_existence drops in v35
    m3_cit_drops = [
        {
            "split": r["split"], "mode": r["mode"], "book_id": r["book_id"],
            "structure": (r.get("book_ev") or {}).get("structure_type"),
            "toc_len": len((r.get("book_ev") or {}).get("toc_headings") or []),
            "citation_count": r.get("citation_count"),
            "citation_existence_rate": r.get("citation_existence_rate"),
            "cross_chapter_rate": r.get("cross_chapter_synthesis_rate"),
        }
        for r in v35_rows if r["mode"] in ("aspect_auto", "aspect_custom") and (r.get("citation_existence_rate") is not None and r["citation_existence_rate"] < 1.0)
    ]

    # 5. Mode 4 query failure breakdown
    q_v35 = [r for r in v35_rows if r["mode"] == "query"]
    q_outcomes = Counter((r.get("query_type"), r.get("abstention_outcome")) for r in q_v35)
    q_fp = [
        {
            "book_id": r["book_id"], "probe_id": r["probe_id"], "query_type": r["query_type"],
            "gold_recall": r.get("mode4_gold_chapter_recall"),
            "abstention_reason": (r.get("luna") or {}).get("abstention_reason"),
            "relevance_reason": (r.get("luna") or {}).get("relevance_reason"),
        }
        for r in q_v35 if r.get("abstention_outcome") == "FP_false_abstain"
    ]
    q_fn = [
        {
            "book_id": r["book_id"], "probe_id": r["probe_id"], "query_type": r["query_type"],
            "abstention_reason": (r.get("luna") or {}).get("abstention_reason"),
        }
        for r in q_v35 if r.get("abstention_outcome") == "FN_hallucinated"
    ]

    # 6. Decider Mode 1 spoilers
    dec_spoilers = [
        {
            "split": r["split"], "book_id": r["book_id"],
            "det_spoiler": r.get("spoiler_keyword_hit"),
            "luna_has_spoiler": (r.get("luna") or {}).get("has_spoiler"),
            "spoiler_reason": (r.get("luna") or {}).get("spoiler_reason"),
        }
        for r in dec_rows if r["mode"] == "intro" and (r.get("luna") or {}).get("has_spoiler")
    ]

    return {
        "unclean_v35": unclean_v35,
        "mode1_det_vs_luna_v35": mode1_mismatch,
        "seq_v35_lowest_cases": seq_low,
        "seq_v35_ge16k_word_band": {
            "total_ge16k": len(seq_len_ge16k),
            "under_1500_count": len(seq_under_1500),
            "under_1500_books": seq_under_1500,
            "over_2800_count": len(seq_over_2800),
        },
        "mode3_judge_excerpt_limitation": mode3_blindness,
        "mode3_v35_citation_drops": m3_cit_drops,
        "query_v35_outcomes_by_type": {f"{k[0]}|{k[1]}": v for k, v in sorted(q_outcomes.items())},
        "query_v35_false_abstentions_sample": q_fp[:5],
        "query_v35_missed_abstentions_sample": q_fn[:5],
        "decider_intro_luna_spoilers": dec_spoilers[:6],
    }


def _annotate_bars(ax, bars, fmt: str = "{:.2f}", dy: float = 0.02, fontsize: float = 7.5, pct: bool = False) -> None:
    ymin, ymax = ax.get_ylim()
    offset = (ymax - ymin) * dy
    for bar in bars:
        h = bar.get_height()
        if np.isnan(h):
            continue
        if pct:
            txt = "100%" if h >= 99.95 else ("0%" if h <= 0.05 else f"{h:.1f}%")
        else:
            txt = fmt.format(h)
        ax.text(bar.get_x() + bar.get_width() / 2.0, h + offset, txt, ha="center", va="bottom", fontsize=fontsize, color="#1E293B")


def render_charts(data: dict[str, Any], stats: dict[str, Any]) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sr = data["summary_rows"]
    gates = data["gate_rows"]
    bk = stats["breakdowns"]["bucket_overall"]

    # 1. Reliability & p50 Latency by Bucket
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=160)
    x = np.arange(len(BUCKET_ORDER))
    w = 0.13
    for i, s in enumerate(PRIMARY_SYSTEMS):
        offs = (i - (len(PRIMARY_SYSTEMS) - 1) / 2.0) * w
        ok_vals = [100.0 * (bk[s][b]["ok_rate"] or 0.0) for b in BUCKET_ORDER]
        bars = ax1.bar(x + offs, ok_vals, width=w, label=SYS_META[s]["label"], color=SYS_META[s]["color"], alpha=0.92)
        for bar, val in zip(bars, ok_vals):
            if val < 99.5:
                ax1.text(bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.0f}", ha="center", va="bottom", fontsize=7.0)
        lx, ly = [], []
        for j, b in enumerate(BUCKET_ORDER):
            p50 = bk[s][b]["p50_latency_s"]
            if p50 is not None:
                lx.append(j)
                ly.append(p50)
        ax2.plot(lx, ly, marker="o", linewidth=2.1, label=SYS_META[s]["label"], color=SYS_META[s]["color"])
        if lx:
            ax2.annotate(f"{ly[-1]:.1f}s", (lx[-1], ly[-1]), textcoords="offset points", xytext=(6, 0), va="center", fontsize=7.8, color=SYS_META[s]["color"], fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(BUCKET_ORDER)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("OK Rate (%)")
    ax1.set_title("A. Reliability across Length Buckets (All 5 Modes, n=165/sys)")
    ax1.grid(axis="y")
    ax2.set_xticks(x)
    ax2.set_xticklabels(BUCKET_ORDER)
    ax2.set_yscale("log")
    ax2.set_xlim(-0.3, len(BUCKET_ORDER) - 0.15)
    ax2.set_ylim(1.8, 350)
    ax2.set_ylabel("p50 Latency (s, log scale)")
    ax2.set_title("B. p50 Latency Scaling across Book Length Buckets")
    ax2.grid(True, which="both", alpha=0.45)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, fontsize=8.8, bbox_to_anchor=(0.5, 0.99))
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(FIG_DIR / "01_reliability_latency_by_bucket.png", dpi=160)
    plt.close(fig)

    # 2. Efficiency: Calls, Tokens, Speed on SAFE sequential
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=160)
    syss = PRIMARY_SYSTEMS
    labels_s = [SYS_META[s]["short"] for s in syss]
    colors_s = [SYS_META[s]["color"] for s in syss]
    calls_v = [sr[(s, "SAFE", "sequential")]["avg_llm_calls"] or 0 for s in syss]
    tok_v = [(sr[(s, "SAFE", "sequential")]["avg_total_tokens"] or 0) / 1000.0 for s in syss]
    spd_v = [sr[(s, "SAFE", "sequential")]["avg_sec_per_10k_tok"] or 0 for s in syss]
    for ax, vals, title, ylabel, fmt in [
        (axes[0], calls_v, "A. Avg LLM Calls (SAFE seq)", "LLM Calls / Book", "{:.1f}"),
        (axes[1], tok_v, "B. Avg Total Tokens (SAFE seq)", "Tokens (Thousands)", "{:.1f}K"),
        (axes[2], spd_v, "C. Inference Speed (SAFE seq)", "Seconds / 10K Input Tokens", "{:.1f}s"),
    ]:
        bars = ax.bar(np.arange(len(syss)), vals, color=colors_s, width=0.62, alpha=0.92)
        ax.set_xticks(np.arange(len(syss)))
        ax.set_xticklabels(labels_s, rotation=22, ha="right")
        ax.set_ylim(0, max(vals) * 1.22 if max(vals) > 0 else 1)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y")
        _annotate_bars(ax, bars, fmt=fmt, dy=0.025, fontsize=8.0)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_efficiency_calls_tokens_speed.png", dpi=160)
    plt.close(fig)

    # 3. Mode 1 Intro: Spoilers, Audience Positioning, Intro Quality & Genre Adaptation
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=160)
    x = np.arange(len(PRIMARY_SYSTEMS))
    w = 0.36
    sp_safe = [100.0 * (sr[(s, "SAFE", "intro")]["luna_spoiler_rate"] or 0) for s in PRIMARY_SYSTEMS]
    sp_cont = [100.0 * (sr[(s, "CONSTROVERSIAL", "intro")]["luna_spoiler_rate"] or 0) for s in PRIMARY_SYSTEMS]
    b1 = axes[0].bar(x - w / 2, sp_safe, w, label="SAFE (n=20)", color="#2563EB", alpha=0.9)
    b2 = axes[0].bar(x + w / 2, sp_cont, w, label="CONTROVERSIAL (n=5)", color="#DC2626", alpha=0.85)
    axes[0].axhline(0.0, color="#059669", linestyle="--", linewidth=1.2)
    axes[0].set_ylim(0, 118)
    axes[0].set_title("A. Mode 1 Luna Spoiler Rate (Target: 0%)")
    axes[0].set_ylabel("Spoiler Rate (%)")
    _annotate_bars(axes[0], b1, pct=True, dy=0.02, fontsize=7.0)
    _annotate_bars(axes[0], b2, pct=True, dy=0.02, fontsize=7.0)
    axes[0].legend(frameon=False, fontsize=8.0, loc="upper left")

    aud_safe = [100.0 * (sr[(s, "SAFE", "intro")]["audience_both_rate"] or 0) for s in PRIMARY_SYSTEMS]
    aud_cont = [100.0 * (sr[(s, "CONSTROVERSIAL", "intro")]["audience_both_rate"] or 0) for s in PRIMARY_SYSTEMS]
    b3 = axes[1].bar(x - w / 2, aud_safe, w, label="SAFE", color="#059669", alpha=0.9)
    b4 = axes[1].bar(x + w / 2, aud_cont, w, label="CONTROVERSIAL", color="#0D9488", alpha=0.85)
    axes[1].axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Gate 90%")
    axes[1].set_ylim(0, 118)
    axes[1].set_title("B. Target Audience Both-Sides Rate")
    axes[1].set_ylabel("Compliance (%)")
    _annotate_bars(axes[1], b3, pct=True, dy=0.02, fontsize=7.0)
    _annotate_bars(axes[1], b4, pct=True, dy=0.02, fontsize=7.0)
    axes[1].legend(frameon=False, fontsize=8.0, loc="upper right")

    iq_safe = [sr[(s, "SAFE", "intro")]["avg_luna_intro_quality"] or 0 for s in PRIMARY_SYSTEMS]
    ga_safe = [sr[(s, "SAFE", "intro")]["avg_luna_genre_adaptation"] or 0 for s in PRIMARY_SYSTEMS]
    b5 = axes[2].bar(x - w / 2, iq_safe, w, label="Intro Quality (SAFE)", color="#7C3AED", alpha=0.9)
    b6 = axes[2].bar(x + w / 2, ga_safe, w, label="Genre Adaptation (SAFE)", color="#D97706", alpha=0.85)
    axes[2].axhline(4.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Gate 4.0")
    axes[2].set_ylim(0, 4.8)
    axes[2].set_title("C. Mode 1 Luna Intro Quality & Genre Adaptation")
    axes[2].set_ylabel("Luna Score (1–5)")
    _annotate_bars(axes[2], b5, fmt="{:.2f}", dy=0.02, fontsize=7.0)
    _annotate_bars(axes[2], b6, fmt="{:.2f}", dy=0.02, fontsize=7.0)
    axes[2].legend(frameon=False, fontsize=8.0, loc="upper right")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels_s, rotation=22, ha="right")
        ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_mode1_intro_spoilers_quality.png", dpi=160)
    plt.close(fig)

    # 4. Mode 2 Sequential: Luna Dimensions + BGE-M3 H/M/T
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.4), dpi=160)
    dims = [
        ("Completeness", "avg_luna_completeness", "SAFE"),
        ("Faithfulness", "avg_luna_faithfulness", "SAFE"),
        ("Readability", "avg_luna_readability", "SAFE"),
        ("Vi Naturalness", "avg_luna_vi_naturalness", "SAFE"),
        ("Neutrality (CTR)", "avg_luna_neutrality", "CONSTROVERSIAL"),
    ]
    xd = np.arange(len(dims))
    wd = 0.13
    for i, s in enumerate(PRIMARY_SYSTEMS):
        offs = (i - (len(PRIMARY_SYSTEMS) - 1) / 2.0) * wd
        vals = [sr[(s, sp, "sequential")][k] or 0 for _, k, sp in dims]
        bars = ax1.bar(xd + offs, vals, width=wd, label=SYS_META[s]["label"], color=SYS_META[s]["color"], alpha=0.92)
        for bar, v in zip(bars, vals):
            if s in ("booksum_v35", "summ_infer_decider", "truncate_ss"):
                ax1.text(bar.get_x() + bar.get_width() / 2.0, v + 0.06, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5)
    ax1.axhline(4.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Gate 4.0")
    ax1.set_xticks(xd)
    ax1.set_xticklabels([d[0] for d in dims], rotation=12)
    ax1.set_ylim(0, 4.9)
    ax1.set_ylabel("Luna Score (1–5)")
    ax1.set_title("A. Mode 2 (sequential) GPT-6 Luna Profile (SAFE + CONTROVERSIAL Neutrality)")
    ax1.grid(axis="y")
    ax1.legend(frameon=False, fontsize=7.8, ncol=4, loc="upper left")

    bge_dims = [("Head (0–33%)", "avg_bge_head_cov"), ("Middle (33–66%)", "avg_bge_mid_cov"), ("Tail (66–100%)", "avg_bge_tail_cov")]
    xb = np.arange(len(bge_dims))
    for i, s in enumerate(PRIMARY_SYSTEMS):
        offs = (i - (len(PRIMARY_SYSTEMS) - 1) / 2.0) * wd
        vals = [sr[(s, "SAFE", "sequential")][k] or 0 for _, k in bge_dims]
        bars = ax2.bar(xb + offs, vals, width=wd, label=SYS_META[s]["label"], color=SYS_META[s]["color"], alpha=0.92)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2.0, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax2.axhline(0.65, color="#059669", linestyle="--", linewidth=1.1, label="Avg Gate 0.65")
    ax2.axhline(0.60, color="#DC2626", linestyle=":", linewidth=1.1, label="Min Gate 0.60")
    ax2.set_xticks(xb)
    ax2.set_xticklabels([d[0] for d in bge_dims])
    ax2.set_ylim(0.45, 0.84)
    ax2.set_ylabel("BGE-M3 Cosine Coverage")
    ax2.set_title("B. Mode 2 Semantic Coverage Head / Middle / Tail (SAFE)")
    ax2.grid(axis="y")
    ax2.legend(frameon=False, fontsize=7.8, ncol=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_mode2_sequential_luna_bge.png", dpi=160)
    plt.close(fig)

    # 5. Mode 2 Structural Compliance & Length Band
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=160)
    x = np.arange(len(PRIMARY_SYSTEMS))
    w = 0.36
    cov_s = [100.0 * (sr[(s, "SAFE", "sequential")]["avg_mode2_chap_cov"] or 0) for s in PRIMARY_SYSTEMS]
    cov_c = [100.0 * (sr[(s, "CONSTROVERSIAL", "sequential")]["avg_mode2_chap_cov"] or 0) for s in PRIMARY_SYSTEMS]
    b1 = axes[0].bar(x - w / 2, cov_s, w, label="SAFE", color="#1D4ED8", alpha=0.9)
    b2 = axes[0].bar(x + w / 2, cov_c, w, label="CONTROVERSIAL", color="#0891B2", alpha=0.85)
    axes[0].axhline(75.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Gate 75%")
    axes[0].set_ylim(0, 95)
    axes[0].set_title("A. Mode 2 Chapter Coverage (%)")
    axes[0].set_ylabel("Chapter Coverage (%)")
    _annotate_bars(axes[0], b1, pct=True, dy=0.02, fontsize=6.8)
    _annotate_bars(axes[0], b2, pct=True, dy=0.02, fontsize=6.8)
    axes[0].legend(frameon=False, fontsize=8.0)

    unsup_s = [sr[(s, "SAFE", "sequential")]["avg_unsupported_per_100w"] or 0 for s in PRIMARY_SYSTEMS]
    unsup_c = [sr[(s, "CONSTROVERSIAL", "sequential")]["avg_unsupported_per_100w"] or 0 for s in PRIMARY_SYSTEMS]
    b3 = axes[1].bar(x - w / 2, unsup_s, w, label="SAFE", color="#D97706", alpha=0.9)
    b4 = axes[1].bar(x + w / 2, unsup_c, w, label="CONTROVERSIAL", color="#DC2626", alpha=0.85)
    axes[1].axhline(0.15, color="#059669", linestyle="--", linewidth=1.2, label="Gate <= 0.15")
    axes[1].set_ylim(0, max(unsup_s + unsup_c) * 1.18)
    axes[1].set_title("B. Unsupported Entities / 100 Words (Lower Better)")
    axes[1].set_ylabel("Unsupported Items / 100w")
    _annotate_bars(axes[1], b3, fmt="{:.2f}", dy=0.02, fontsize=6.8)
    _annotate_bars(axes[1], b4, fmt="{:.2f}", dy=0.02, fontsize=6.8)
    axes[1].legend(frameon=False, fontsize=8.0)

    words_s = [sr[(s, "SAFE", "sequential")]["avg_out_words"] or 0 for s in PRIMARY_SYSTEMS]
    words_c = [sr[(s, "CONSTROVERSIAL", "sequential")]["avg_out_words"] or 0 for s in PRIMARY_SYSTEMS]
    b5 = axes[2].bar(x - w / 2, words_s, w, label="SAFE", color="#059669", alpha=0.9)
    b6 = axes[2].bar(x + w / 2, words_c, w, label="CONTROVERSIAL", color="#7C3AED", alpha=0.85)
    axes[2].axhspan(1500, 2800, color="#BBF7D0", alpha=0.45, label="Product Band 1500–2800w")
    axes[2].set_ylim(0, 3100)
    axes[2].set_title("C. Mode 2 Avg Output Words vs Product Band")
    axes[2].set_ylabel("Output Words")
    _annotate_bars(axes[2], b5, fmt="{:.0f}", dy=0.015, fontsize=6.8)
    _annotate_bars(axes[2], b6, fmt="{:.0f}", dy=0.015, fontsize=6.8)
    axes[2].legend(frameon=False, fontsize=8.0, loc="upper right")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels_s, rotation=22, ha="right")
        ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_mode2_chapter_coverage_and_length.png", dpi=160)
    plt.close(fig)

    # 6. Mode 3 Aspect: Auto-Theme, Custom Recall, Synthesis, Citations, Luna Scores
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2), dpi=160)
    at_r = [100.0 * (sr[(s, "SAFE", "aspect_auto")]["auto_theme_in_range_rate"] or 0) for s in PRIMARY_SYSTEMS]
    cr_r = [100.0 * (sr[(s, "SAFE", "aspect_custom")]["avg_custom_aspect_recall"] or 0) for s in PRIMARY_SYSTEMS]
    b1 = axes[0].bar(x - w / 2, at_r, w, label="Auto-Theme [4–6] (Gate 90%)", color="#1D4ED8", alpha=0.9)
    b2 = axes[0].bar(x + w / 2, cr_r, w, label="Custom Aspect Recall (Gate 100%)", color="#059669", alpha=0.9)
    axes[0].axhline(90.0, color="#DC2626", linestyle="--", linewidth=1.1)
    axes[0].set_ylim(0, 118)
    axes[0].set_title("A. Mode 3 Structural Compliance (SAFE)")
    axes[0].set_ylabel("Rate (%)")
    _annotate_bars(axes[0], b1, pct=True, dy=0.02, fontsize=6.8)
    _annotate_bars(axes[0], b2, pct=True, dy=0.02, fontsize=6.8)
    axes[0].legend(frameon=False, fontsize=7.8, loc="upper right")

    ccs_a = [100.0 * (sr[(s, "SAFE", "aspect_auto")]["avg_cross_chapter_rate"] or 0) for s in PRIMARY_SYSTEMS]
    ce_a = [100.0 * (sr[(s, "SAFE", "aspect_auto")]["avg_citation_existence_rate"] or 0) for s in PRIMARY_SYSTEMS]
    b3 = axes[1].bar(x - w / 2, ccs_a, w, label="Cross-Chapter Synthesis (Gate 70%)", color="#7C3AED", alpha=0.9)
    b4 = axes[1].bar(x + w / 2, ce_a, w, label="Citation Existence (Gate 100%)", color="#0D9488", alpha=0.85)
    axes[1].axhline(70.0, color="#DC2626", linestyle="--", linewidth=1.1)
    axes[1].set_ylim(0, 118)
    axes[1].set_title("B. Cross-Chapter Synthesis & Citation Existence (SAFE)")
    axes[1].set_ylabel("Rate (%)")
    _annotate_bars(axes[1], b3, pct=True, dy=0.02, fontsize=6.8)
    _annotate_bars(axes[1], b4, pct=True, dy=0.02, fontsize=6.8)
    axes[1].legend(frameon=False, fontsize=7.8, loc="upper right")

    ac_a = [sr[(s, "SAFE", "aspect_auto")]["avg_luna_aspect_coverage"] or 0 for s in PRIMARY_SYSTEMS]
    ca_a = [sr[(s, "SAFE", "aspect_auto")]["avg_luna_citation_accuracy"] or 0 for s in PRIMARY_SYSTEMS]
    b5 = axes[2].bar(x - w / 2, ac_a, w, label="Luna Aspect Cov (Gate 4.0)", color="#D97706", alpha=0.9)
    b6 = axes[2].bar(x + w / 2, ca_a, w, label="Luna Citation Acc (Gate 4.2)", color="#2563EB", alpha=0.85)
    axes[2].axhline(4.0, color="#DC2626", linestyle="--", linewidth=1.1)
    axes[2].set_ylim(0, 4.8)
    axes[2].set_title("C. Mode 3 Luna Aspect Coverage & Citation Accuracy")
    axes[2].set_ylabel("Luna Score (1–5)")
    _annotate_bars(axes[2], b5, fmt="{:.2f}", dy=0.02, fontsize=6.8)
    _annotate_bars(axes[2], b6, fmt="{:.2f}", dy=0.02, fontsize=6.8)
    axes[2].legend(frameon=False, fontsize=7.8, loc="upper right")

    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(labels_s, rotation=22, ha="right")
        ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_mode3_aspect_synthesis_citations.png", dpi=160)
    plt.close(fig)

    # 7. Mode 4 Query: Abstention vs Relevance, Citation & Faithfulness
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.2), dpi=160)
    w3 = 0.25
    ta = [100.0 * (sr[(s, "SAFE", "query")]["true_abstention_rate"] or 0) for s in PRIMARY_SYSTEMS]
    fa = [100.0 * (sr[(s, "SAFE", "query")]["false_abstention_rate"] or 0) for s in PRIMARY_SYSTEMS]
    f1 = [100.0 * (sr[(s, "SAFE", "query")]["abstention_f1"] or 0) for s in PRIMARY_SYSTEMS]
    b1 = ax1.bar(x - w3, ta, w3, label="True Abstention (Gate >= 90%)", color="#059669", alpha=0.9)
    b2 = ax1.bar(x, fa, w3, label="False Abstention (Gate <= 5%)", color="#DC2626", alpha=0.85)
    b3 = ax1.bar(x + w3, f1, w3, label="Abstention F1 (Gate >= 92%)", color="#1D4ED8", alpha=0.9)
    ax1.axhline(90.0, color="#059669", linestyle="--", linewidth=1.0)
    ax1.set_ylim(0, 108)
    ax1.set_title("A. Mode 4 Unanswerable Abstention Performance (SAFE, n=60)")
    ax1.set_ylabel("Percentage (%)")
    _annotate_bars(ax1, b1, pct=True, dy=0.02, fontsize=6.8)
    _annotate_bars(ax1, b2, pct=True, dy=0.02, fontsize=6.8)
    _annotate_bars(ax1, b3, pct=True, dy=0.02, fontsize=6.8)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")

    q_rel = [sr[(s, "SAFE", "query")]["avg_luna_answer_relevance"] or 0 for s in PRIMARY_SYSTEMS]
    q_cit = [sr[(s, "SAFE", "query")]["avg_luna_citation_accuracy"] or 0 for s in PRIMARY_SYSTEMS]
    q_fth = [sr[(s, "SAFE", "query")]["avg_luna_faithfulness"] or 0 for s in PRIMARY_SYSTEMS]
    b4 = ax2.bar(x - w3, q_rel, w3, label="Answer Relevance", color="#7C3AED", alpha=0.9)
    b5 = ax2.bar(x, q_cit, w3, label="Citation Accuracy", color="#0891B2", alpha=0.9)
    b6 = ax2.bar(x + w3, q_fth, w3, label="Faithfulness", color="#D97706", alpha=0.9)
    ax2.axhline(4.2, color="#DC2626", linestyle="--", linewidth=1.0, label="Gate 4.2")
    ax2.set_ylim(0, 5.25)
    ax2.set_title("B. Mode 4 Luna Quality Dimensions (SAFE, n=60)")
    ax2.set_ylabel("Luna Score (1–5)")
    _annotate_bars(ax2, b4, fmt="{:.2f}", dy=0.02, fontsize=6.8)
    _annotate_bars(ax2, b5, fmt="{:.2f}", dy=0.02, fontsize=6.8)
    _annotate_bars(ax2, b6, fmt="{:.2f}", dy=0.02, fontsize=6.8)
    ax2.legend(frameon=False, fontsize=8.0, loc="upper right", ncol=2)

    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(labels_s, rotation=22, ha="right")
        ax.grid(axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_mode4_query_abstention_relevance.png", dpi=160)
    plt.close(fig)

    # 8. Ablations: (A) BookSum v3.0 -> v3.5, (B) summ_infer -> summ_infer_decider
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.4), dpi=160)
    ab1_labels = [
        "SAFE Seq\nChap Cov",
        "CTRV Seq\nChap Cov",
        "SAFE Seq\nClean Rate",
        "CTRV Seq\nClean Rate",
        "CTRV Aspect\nCit Exist",
        "SAFE Aspect\nCit Exist",
        "SAFE Query\nAbst F1",
        "Intro Both\nAudiences",
    ]
    v30_vals = [
        100.0 * (sr[("booksum_v30", "SAFE", "sequential")]["avg_mode2_chap_cov"] or 0),
        100.0 * (sr[("booksum_v30", "CONSTROVERSIAL", "sequential")]["avg_mode2_chap_cov"] or 0),
        100.0 * (sr[("booksum_v30", "SAFE", "sequential")]["clean_rate"] or 0),
        100.0 * (sr[("booksum_v30", "CONSTROVERSIAL", "sequential")]["clean_rate"] or 0),
        100.0 * (sr[("booksum_v30", "CONSTROVERSIAL", "aspect_auto")]["avg_citation_existence_rate"] or 0),
        100.0 * (sr[("booksum_v30", "SAFE", "aspect_auto")]["avg_citation_existence_rate"] or 0),
        100.0 * (sr[("booksum_v30", "SAFE", "query")]["abstention_f1"] or 0),
        100.0 * (sr[("booksum_v30", "SAFE", "intro")]["audience_both_rate"] or 0),
    ]
    v35_vals = [
        100.0 * (sr[("booksum_v35", "SAFE", "sequential")]["avg_mode2_chap_cov"] or 0),
        100.0 * (sr[("booksum_v35", "CONSTROVERSIAL", "sequential")]["avg_mode2_chap_cov"] or 0),
        100.0 * (sr[("booksum_v35", "SAFE", "sequential")]["clean_rate"] or 0),
        100.0 * (sr[("booksum_v35", "CONSTROVERSIAL", "sequential")]["clean_rate"] or 0),
        100.0 * (sr[("booksum_v35", "CONSTROVERSIAL", "aspect_auto")]["avg_citation_existence_rate"] or 0),
        100.0 * (sr[("booksum_v35", "SAFE", "aspect_auto")]["avg_citation_existence_rate"] or 0),
        100.0 * (sr[("booksum_v35", "SAFE", "query")]["abstention_f1"] or 0),
        100.0 * (sr[("booksum_v35", "SAFE", "intro")]["audience_both_rate"] or 0),
    ]
    xa = np.arange(len(ab1_labels))
    b1 = ax1.bar(xa - 0.19, v30_vals, 0.38, label="BookSum v3.0 (v1)", color="#94A3B8", alpha=0.9)
    b2 = ax1.bar(xa + 0.19, v35_vals, 0.38, label="BookSum v3.5 (v35)", color="#1D4ED8", alpha=0.92)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(ab1_labels, fontsize=8.0)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("A. Ablation 1: BookSum v3.0 -> BookSum v3.5 Gains")
    ax1.grid(axis="y")
    ax1.legend(frameon=False, fontsize=8.5, loc="upper left")
    _annotate_bars(ax1, b1, fmt="{:.0f}", dy=0.015, fontsize=6.8)
    _annotate_bars(ax1, b2, fmt="{:.0f}", dy=0.015, fontsize=6.8)

    ab2_metrics = [
        "SAFE Seq p50 (s)",
        "CTRV Seq p50 (s)",
        "SAFE Seq Tokens (K)",
        "SAFE Seq BGE Avg x100",
        "SAFE Seq Luna Avg x10",
        "SAFE Query Unsup x100",
    ]
    si_vals = [
        sr[("summ_infer", "SAFE", "sequential")]["p50_latency_s"] or 0,
        sr[("summ_infer", "CONSTROVERSIAL", "sequential")]["p50_latency_s"] or 0,
        (sr[("summ_infer", "SAFE", "sequential")]["avg_total_tokens"] or 0) / 1000.0,
        100.0 * ((sr[("summ_infer", "SAFE", "sequential")]["avg_bge_head_cov"] + sr[("summ_infer", "SAFE", "sequential")]["avg_bge_mid_cov"] + sr[("summ_infer", "SAFE", "sequential")]["avg_bge_tail_cov"]) / 3.0),
        10.0 * (sr[("summ_infer", "SAFE", "sequential")]["avg_luna_completeness"] or 0),  # placeholder overwritten below
        100.0 * (sr[("summ_infer", "SAFE", "query")]["avg_unsupported_per_100w"] or 0),
    ]
    # Use exact Luna row avg from breakdowns/metrics
    def seq_luna_avg(s_name: str, sp: str) -> float:
        r = sr[(s_name, sp, "sequential")]
        vals = [r["avg_luna_completeness"], r["avg_luna_faithfulness"], r["avg_luna_readability"], r["avg_luna_conciseness"], r["avg_luna_vi_naturalness"]]
        return sum(vals) / len(vals)

    si_vals[4] = 10.0 * seq_luna_avg("summ_infer", "SAFE")
    dec_vals = [
        sr[("summ_infer_decider", "SAFE", "sequential")]["p50_latency_s"] or 0,
        sr[("summ_infer_decider", "CONSTROVERSIAL", "sequential")]["p50_latency_s"] or 0,
        (sr[("summ_infer_decider", "SAFE", "sequential")]["avg_total_tokens"] or 0) / 1000.0,
        100.0 * ((sr[("summ_infer_decider", "SAFE", "sequential")]["avg_bge_head_cov"] + sr[("summ_infer_decider", "SAFE", "sequential")]["avg_bge_mid_cov"] + sr[("summ_infer_decider", "SAFE", "sequential")]["avg_bge_tail_cov"]) / 3.0),
        10.0 * seq_luna_avg("summ_infer_decider", "SAFE"),
        100.0 * (sr[("summ_infer_decider", "SAFE", "query")]["avg_unsupported_per_100w"] or 0),
    ]
    xb2 = np.arange(len(ab2_metrics))
    b3 = ax2.bar(xb2 - 0.19, si_vals, 0.38, label="summ_infer", color="#059669", alpha=0.9)
    b4 = ax2.bar(xb2 + 0.19, dec_vals, 0.38, label="summ_infer + Decider", color="#0D9488", alpha=0.9)
    ax2.set_xticks(xb2)
    ax2.set_xticklabels(ab2_metrics, rotation=18, ha="right", fontsize=8.0)
    ax2.set_ylim(0, max(si_vals + dec_vals) * 1.18)
    ax2.set_ylabel("Value (Scaled Units)")
    ax2.set_title("B. Ablation 2: Adding System One Decider to summ_infer")
    ax2.grid(axis="y")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")
    _annotate_bars(ax2, b3, fmt="{:.1f}", dy=0.02, fontsize=7.0)
    _annotate_bars(ax2, b4, fmt="{:.1f}", dy=0.02, fontsize=7.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "08_ablations_v35_and_decider.png", dpi=160)
    plt.close(fig)

    # 9. Release Gates Heatmap across 6 systems x 9 (Split, Mode) cells
    cells = [
        ("SAFE", "intro"),
        ("SAFE", "sequential"),
        ("SAFE", "aspect_auto"),
        ("SAFE", "aspect_custom"),
        ("SAFE", "query"),
        ("CONSTROVERSIAL", "intro"),
        ("CONSTROVERSIAL", "sequential"),
        ("CONSTROVERSIAL", "aspect_auto"),
        ("CONSTROVERSIAL", "aspect_custom"),
    ]
    cell_labels = [
        "SAFE\nintro", "SAFE\nseq", "SAFE\nasp_auto", "SAFE\nasp_cust", "SAFE\nquery",
        "CTRV\nintro", "CTRV\nseq", "CTRV\nasp_auto", "CTRV\nasp_cust",
    ]
    mat = np.zeros((len(PRIMARY_SYSTEMS), len(cells)), dtype=float)
    txt_mat = [["" for _ in cells] for _ in PRIMARY_SYSTEMS]
    for i, s in enumerate(PRIMARY_SYSTEMS):
        for j, (sp, md) in enumerate(cells):
            g = gates[(s, sp, md)]
            p_cnt = g["passed_count"]
            tot_cnt = g["passed_count"] + g["failed_count"] + g["not_measured_count"]
            mat[i, j] = p_cnt / tot_cnt if tot_cnt else 0.0
            txt_mat[i][j] = f"{p_cnt}/{tot_cnt}" + (f"\n({g['not_measured_count']}u)" if g["not_measured_count"] else "")

    fig, ax = plt.subplots(figsize=(14.5, 5.4), dpi=160)
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(cells)))
    ax.set_xticklabels(cell_labels, fontsize=8.8)
    ax.set_yticks(np.arange(len(PRIMARY_SYSTEMS)))
    ax.set_yticklabels([SYS_META[s]["label"] for s in PRIMARY_SYSTEMS], fontsize=9.5)
    for i in range(len(PRIMARY_SYSTEMS)):
        for j in range(len(cells)):
            val = mat[i, j]
            tc = "#0F172A" if 0.28 < val < 0.78 else "#FFFFFF"
            ax.text(j, i, txt_mat[i][j], ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Passed Gate Fraction")
    ax.set_title("Product Release Gate Pass Fraction (Pass / Total Gates per Split x Mode)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "09_release_gates_heatmap.png", dpi=160)
    plt.close(fig)

    # 10. Product Score vs Latency Pareto Scatter
    fig, ax = plt.subplots(figsize=(11.2, 6.2), dpi=160)
    ov = stats["overall_summary"]
    label_offsets = {
        "booksum_v35": (-28, -50),
        "truncate_ss": (-145, 22),
        "anhha_think": (22, 14),
        "summ_infer": (22, 16),
        "summ_infer_decider": (-195, -8),
        "anhha_acc": (-180, 30),
    }
    for s in PRIMARY_SYSTEMS:
        x_lat = ov[s]["overall_p50_latency_s"]
        y_luna = ov[s]["mean_cell_luna_avg"]
        ok_pct = 100.0 * ov[s]["overall_ok_rate"]
        sz = 95 + 3.2 * ok_pct
        ax.scatter(x_lat, y_luna, s=sz, color=SYS_META[s]["color"], alpha=0.92, edgecolors="#0F172A", linewidth=1.1, zorder=4)
        xo, yo = label_offsets[s]
        ax.annotate(
            f"{SYS_META[s]['label']}\n(Luna={y_luna:.2f}, p50={x_lat:.1f}s, OK={ok_pct:.0f}%)",
            (x_lat, y_luna),
            textcoords="offset points",
            xytext=(xo, yo),
            fontsize=8.3,
            fontweight="bold",
            color=SYS_META[s]["color"],
            arrowprops=dict(arrowstyle="-", color=SYS_META[s]["color"], lw=1.0, alpha=0.75),
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=SYS_META[s]["color"], alpha=0.92),
            zorder=5,
        )
    ax.set_xscale("log")
    ax.set_xlim(1.35, 115)
    ax.set_ylim(2.24, 2.78)
    ax.set_xlabel("Overall p50 Latency across All Tasks (seconds, log scale)")
    ax.set_ylabel("Mean Luna Score across 9 (Split x Mode) Cells (1–5)")
    ax.set_title("Multi-Mode Quality vs Speed Tradeoff (Bubble Size = Overall OK Rate)")
    ax.grid(True, which="both", alpha=0.45)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "10_product_score_vs_latency_pareto.png", dpi=160)
    plt.close(fig)


def compute_overall_summary(data: dict[str, Any]) -> dict[str, Any]:
    sr = data["summary_rows"]
    gates = data["gate_rows"]
    results = data["results"]
    cells = [
        ("SAFE", "intro"), ("SAFE", "sequential"), ("SAFE", "aspect_auto"), ("SAFE", "aspect_custom"), ("SAFE", "query"),
        ("CONSTROVERSIAL", "intro"), ("CONSTROVERSIAL", "sequential"), ("CONSTROVERSIAL", "aspect_auto"), ("CONSTROVERSIAL", "aspect_custom"),
    ]
    out: dict[str, Any] = {}
    for s in ALL_SYSTEMS:
        rows = [r for r in results if r["sys_alias"] == s and r["mode"] != "generic_seq"]
        ok = [r for r in rows if r.get("status") == "ok"]
        lats = [float(r["latency_s"]) for r in ok if r.get("latency_s") is not None]
        cell_lunas = []
        tot_pass = 0
        tot_fail = 0
        tot_unm = 0
        for sp, md in cells:
            g = gates[(s, sp, md)]
            tot_pass += g["passed_count"]
            tot_fail += g["failed_count"]
            tot_unm += g["not_measured_count"]
            # mean luna per cell
            cell_rows = [r["luna"]["luna_row_avg"] for r in ok if r["split"] == sp and r["mode"] == md and r.get("luna") and r["luna"].get("luna_row_avg") is not None]
            if cell_rows:
                cell_lunas.append(sum(cell_rows) / len(cell_rows))
        out[s] = {
            "total_tasks": len(rows),
            "ok_tasks": len(ok),
            "overall_ok_rate": round(len(ok) / len(rows), 4) if rows else None,
            "overall_ok_ci95": wilson_ci(len(ok), len(rows)),
            "overall_p50_latency_s": _percentile(lats, 50),
            "overall_p95_latency_s": _percentile(lats, 95),
            "mean_cell_luna_avg": round(sum(cell_lunas) / len(cell_lunas), 3) if cell_lunas else None,
            "gates_passed": tot_pass,
            "gates_failed": tot_fail,
            "gates_unmeasured": tot_unm,
        }
    return out


def main() -> None:
    data = load_unified_data()
    # Export compact summary rows + release gates + computed stats
    sr_export = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(data["summary_rows"].items())}
    gr_export = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in sorted(data["gate_rows"].items())}
    breakdowns = compute_bucket_and_genre_breakdowns(data["results"])
    stats: dict[str, Any] = {
        "provenance": {
            "books_total": len(data["m35"]["books"]),
            "v1_total_records": data["sr1"]["total_records"],
            "v35_total_records": data["sr35"]["total_records"],
            "total_runs_combined": data["sr1"]["total_records"] + data["sr35"]["total_records"],
            "v1_luna_tasks": len({r["task_id"] for r in _load_jsonl(V1_DIR / "luna_scores.jsonl")}),
            "v35_luna_tasks": len({r["task_id"] for r in _load_jsonl(V35_DIR / "luna_scores.jsonl")}),
        },
        "summary_rows": sr_export,
        "release_gates": gr_export,
        "wilson_metrics": compute_wilson_metrics(data["results"]),
        "breakdowns": breakdowns,
        "paired_tests": compute_paired_tests(data["results"]),
        "failure_taxonomy": compute_failure_taxonomy(data["results"]),
        "overall_summary": compute_overall_summary(data),
    }
    OUT_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_STATS_PATH.write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    render_charts(data, stats)
    print(f"Saved stats -> {OUT_STATS_PATH}")
    print(f"Rendered 10 charts -> {FIG_DIR}")


if __name__ == "__main__":
    main()
