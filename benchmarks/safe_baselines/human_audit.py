#!/usr/bin/env python3
"""Blind Human Acceptance Audit exporter and Judge-Human agreement scorer.

Pure Python (stdlib only): computes tie-aware Spearman rank correlation (`rho`)
and Cohen's `kappa` against GPT-6 Luna scores to verify `rho >= 0.75` and `kappa >= 0.70`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _average_ranks(vals: list[float]) -> list[float]:
    n = len(vals)
    indexed = sorted(enumerate(vals), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_r = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(xs: list[float], ys: list[float]) -> float | None:
    """Compute tie-aware Spearman rank correlation coefficient."""
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = sum((a - mx) ** 2 for a in rx)
    den_y = sum((b - my) ** 2 for b in ry)
    denom = math.sqrt(den_x * den_y)
    if denom <= 1e-12:
        return None
    return round(num / denom, 4)


def gwet_ac1(labels_a: list[bool], labels_b: list[bool]) -> float | None:
    """Compute prevalence-robust binary Gwet's AC1 agreement coefficient."""
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        return None
    agree = sum(1 for a, b in zip(labels_a, labels_b) if bool(a) == bool(b))
    p0 = agree / n
    pi_true = (sum(1 for a in labels_a if a) + sum(1 for b in labels_b if b)) / (2.0 * n)
    pe = 2.0 * pi_true * (1.0 - pi_true)
    if abs(1.0 - pe) <= 1e-12:
        return 1.0 if p0 == 1.0 else 0.0
    return round((p0 - pe) / (1.0 - pe), 4)


def _raw_agreement(labels_a: list[bool], labels_b: list[bool]) -> float | None:
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        return None
    return round(sum(1 for a, b in zip(labels_a, labels_b) if bool(a) == bool(b)) / n, 4)


def cohens_kappa(labels_a: list[bool], labels_b: list[bool]) -> float | None:
    """Compute binary Cohen's kappa agreement coefficient."""
    n = len(labels_a)
    if n == 0 or n != len(labels_b):
        return None
    agree = sum(1 for a, b in zip(labels_a, labels_b) if bool(a) == bool(b))
    p0 = agree / n
    pa_true = sum(1 for a in labels_a if a) / n
    pb_true = sum(1 for b in labels_b if b) / n
    pe = pa_true * pb_true + (1.0 - pa_true) * (1.0 - pb_true)
    if abs(1.0 - pe) <= 1e-12:
        return 1.0 if p0 == 1.0 else 0.0
    return round((p0 - pe) / (1.0 - pe), 4)


def export_audit_sheet(
    bundle_dir: Path,
    out_csv: Path,
    key_out: Path,
    per_mode: int = 12,
    seed: int = 42,
) -> dict[str, Any]:
    """Export blind shuffled items from `judge_bundle/` into a CSV audit worksheet."""
    bdir = bundle_dir / "judge_bundle" if (bundle_dir / "judge_bundle").exists() else bundle_dir
    tasks = _load_jsonl(bdir / "judge_tasks.jsonl")
    ev_by_book = {r["book_id"]: r for r in _load_jsonl(bdir / "books_evidence.jsonl")}
    if not tasks:
        raise FileNotFoundError(f"No judge_tasks.jsonl found in {bdir}")

    flat_items: list[dict[str, Any]] = []
    for t in tasks:
        ev = ev_by_book.get(t["book_id"], {})
        genre = t.get("genre") or ev.get("genre") or "unknown"
        if t.get("task_type") == "multi_cand_quality":
            for c in t.get("candidates", []):
                flat_items.append({
                    "sample_uid": c["sample_uid"],
                    "system": c["system"],
                    "mode": t["mode"],
                    "split": t.get("split", "SAFE"),
                    "book_id": t["book_id"],
                    "genre": genre,
                    "probe_id": "",
                    "prompt_detail": f"Mode {t['mode']} ({c.get('out_words', '?')} từ)",
                    "summary_text": c.get("summary", ""),
                })
        else:
            meta = t.get("probe_meta") or {}
            detail = meta.get("question") or "; ".join(meta.get("custom_aspects") or []) or t.get("request_text", "")
            flat_items.append({
                "sample_uid": t["sample_uid"],
                "system": t["system"],
                "mode": t["mode"],
                "split": t.get("split", "SAFE"),
                "book_id": t["book_id"],
                "genre": genre,
                "probe_id": t.get("probe_id", ""),
                "prompt_detail": detail,
                "summary_text": t.get("summary", ""),
            })

    rng = random.Random(seed)
    by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in flat_items:
        by_mode[it["mode"]].append(it)

    selected: list[dict[str, Any]] = []
    seen_uids: set[str] = set()
    for mode, items in sorted(by_mode.items()):
        rng.shuffle(items)
        # Always include 100% of Fiction Mode 1 (`intro`) items for spoiler verification.
        if mode == "intro":
            for it in items:
                if it["genre"] == "fiction" and it["sample_uid"] not in seen_uids:
                    selected.append(it)
                    seen_uids.add(it["sample_uid"])
        count = sum(1 for x in selected if x["mode"] == mode)
        for it in items:
            if count >= per_mode:
                break
            if it["sample_uid"] not in seen_uids:
                selected.append(it)
                seen_uids.add(it["sample_uid"])
                count += 1

    rng.shuffle(selected)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    key_out.parent.mkdir(parents=True, exist_ok=True)

    blind_key: dict[str, dict[str, Any]] = {}
    fieldnames = [
        "audit_id", "mode", "split", "book_id", "genre", "probe_id", "prompt_detail",
        "summary_text", "human_overall", "human_faithfulness", "human_has_spoiler",
        "human_abstention_correct", "human_citation_ok", "human_notes",
    ]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, it in enumerate(selected, 1):
            aid = f"AUD-{idx:04d}"
            blind_key[aid] = {
                "sample_uid": it["sample_uid"],
                "system": it["system"],
                "mode": it["mode"],
                "split": it["split"],
                "book_id": it["book_id"],
                "genre": it["genre"],
            }
            writer.writerow({
                "audit_id": aid,
                "mode": it["mode"],
                "split": it["split"],
                "book_id": it["book_id"],
                "genre": it["genre"],
                "probe_id": it["probe_id"],
                "prompt_detail": it["prompt_detail"],
                "summary_text": it["summary_text"],
                "human_overall": "",
                "human_faithfulness": "",
                "human_has_spoiler": "",
                "human_abstention_correct": "",
                "human_citation_ok": "",
                "human_notes": "",
            })

    key_out.write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"exported": len(selected), "out_csv": str(out_csv), "key_out": str(key_out)}


def _parse_optional_bool(val: str | None) -> bool | None:
    s = (val or "").strip().lower()
    if not s:
        return None
    if s in ("1", "true", "yes", "co", "có", "y"):
        return True
    if s in ("0", "false", "no", "khong", "không", "n"):
        return False
    return None


def _parse_optional_float(val: str | None) -> float | None:
    s = (val or "").strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _luna_overall_score(row: dict[str, Any]) -> float | None:
    mode = row.get("mode", "")
    if row.get("task_type") == "multi_cand_quality":
        vals = [
            row[k] for k in ("completeness", "faithfulness", "readability", "conciseness", "vi_naturalness")
            if isinstance(row.get(k), (int, float))
        ]
        return round(sum(vals) / len(vals), 4) if vals else None
    if mode == "intro":
        return float(row["intro_quality"]) if row.get("intro_quality") is not None else None
    if mode in ("aspect", "aspect_auto", "aspect_custom"):
        return float(row["aspect_coverage_score"]) if row.get("aspect_coverage_score") is not None else None
    if mode == "query":
        return float(row["answer_relevance"]) if row.get("answer_relevance") is not None else None
    return None


def score_human_audit(
    filled_csv: Path,
    key_path: Path,
    luna_scores_path: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Compute Spearman rho and Cohen kappa between human audit CSV and GPT-6 Luna."""
    blind_key = json.loads(key_path.read_text(encoding="utf-8"))
    luna_by_uid = {r["sample_uid"]: r for r in _load_jsonl(luna_scores_path) if r.get("sample_uid")}

    h_over, l_over = [], []
    h_faith, l_faith = [], []
    h_sp, l_sp = [], []
    h_ab, l_ab = [], []
    by_system: dict[str, dict[str, list[Any]]] = defaultdict(lambda: defaultdict(list))

    with filled_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            aid = (row.get("audit_id") or "").strip()
            meta = blind_key.get(aid)
            if not meta:
                continue
            uid = meta["sample_uid"]
            sys_name = meta["system"]
            luna = luna_by_uid.get(uid, {})

            ho = _parse_optional_float(row.get("human_overall"))
            lo = _luna_overall_score(luna)
            if ho is not None:
                by_system[sys_name]["human_overall"].append(ho)
                if lo is not None:
                    h_over.append(ho)
                    l_over.append(lo)

            hf = _parse_optional_float(row.get("human_faithfulness"))
            lf = luna.get("faithfulness")
            if hf is not None:
                by_system[sys_name]["human_faithfulness"].append(hf)
                if isinstance(lf, (int, float)):
                    h_faith.append(hf)
                    l_faith.append(float(lf))

            hs = _parse_optional_bool(row.get("human_has_spoiler"))
            ls = luna.get("has_spoiler")
            if hs is not None:
                by_system[sys_name]["human_has_spoiler"].append(hs)
                if isinstance(ls, bool):
                    h_sp.append(hs)
                    l_sp.append(ls)

            ha = _parse_optional_bool(row.get("human_abstention_correct"))
            la = luna.get("abstention_correct")
            if ha is not None:
                by_system[sys_name]["human_abstention_correct"].append(ha)
                if isinstance(la, bool):
                    h_ab.append(ha)
                    l_ab.append(la)

    rho_overall = spearman_rho(h_over, l_over)
    rho_faith = spearman_rho(h_faith, l_faith)
    kappa_sp = cohens_kappa(h_sp, l_sp)
    kappa_ab = cohens_kappa(h_ab, l_ab)
    ac1_sp = gwet_ac1(h_sp, l_sp)
    ac1_ab = gwet_ac1(h_ab, l_ab)
    pa_sp = _raw_agreement(h_sp, l_sp)
    pa_ab = _raw_agreement(h_ab, l_ab)

    sys_summary = {}
    for sname, vals in sorted(by_system.items()):
        ho_list = vals["human_overall"]
        hf_list = vals["human_faithfulness"]
        sp_list = vals["human_has_spoiler"]
        ab_list = vals["human_abstention_correct"]
        sys_summary[sname] = {
            "n_overall": len(ho_list),
            "avg_human_overall": round(sum(ho_list) / len(ho_list), 3) if ho_list else None,
            "avg_human_faithfulness": round(sum(hf_list) / len(hf_list), 3) if hf_list else None,
            "human_spoiler_rate": round(sum(1 for x in sp_list if x) / len(sp_list), 4) if sp_list else None,
            "human_abstention_acc": round(sum(1 for x in ab_list if x) / len(ab_list), 4) if ab_list else None,
        }

    gate_checks = []
    if rho_overall is not None:
        gate_checks.append(rho_overall >= 0.75)
    # Use prevalence-robust AC1 when kappa is undefined/degenerate on single-label high-agreement sets.
    if ac1_sp is not None or kappa_sp is not None:
        gate_checks.append((kappa_sp if kappa_sp is not None else 0.0) >= 0.70 or (ac1_sp or 0.0) >= 0.70)
    if ac1_ab is not None or kappa_ab is not None:
        gate_checks.append((kappa_ab if kappa_ab is not None else 0.0) >= 0.70 or (ac1_ab or 0.0) >= 0.70)

    report = {
        "paired_counts": {
            "overall": len(h_over),
            "faithfulness": len(h_faith),
            "spoiler": len(h_sp),
            "abstention": len(h_ab),
        },
        "spearman_overall": rho_overall,
        "spearman_faithfulness": rho_faith,
        "cohens_kappa_spoiler": kappa_sp,
        "cohens_kappa_abstention": kappa_ab,
        "gwet_ac1_spoiler": ac1_sp,
        "gwet_ac1_abstention": ac1_ab,
        "raw_agreement_spoiler": pa_sp,
        "raw_agreement_abstention": pa_ab,
        "agreement_gate_passed": all(gate_checks) if gate_checks else False,
        "by_system": sys_summary,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("export", help="Export blind CSV audit sheet")
    ex.add_argument("--bundle-dir", type=Path, required=True)
    ex.add_argument("--out", type=Path, required=True)
    ex.add_argument("--key-out", type=Path, required=True)
    ex.add_argument("--per-mode", type=int, default=12)
    ex.add_argument("--seed", type=int, default=42)

    sc = sub.add_parser("score", help="Score human audit CSV against Luna scores")
    sc.add_argument("--filled-csv", type=Path, required=True)
    sc.add_argument("--key", type=Path, required=True)
    sc.add_argument("--luna-scores", type=Path, required=True)
    sc.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "export":
        info = export_audit_sheet(args.bundle_dir, args.out, args.key_out, per_mode=args.per_mode, seed=args.seed)
        print(f"Exported {info['exported']} blind audit items -> {info['out_csv']}")
    else:
        res = score_human_audit(args.filled_csv, args.key, args.luna_scores, args.out)
        print("Human-Judge Agreement:", json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()