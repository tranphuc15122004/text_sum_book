#!/usr/bin/env python3
"""Build stratified Pilot (12 books) and Diagnostic Probe (3 books) subsets for Think Ablation.

Matches the exact `manifest.json` schema consumed by `benchmarks/safe_baselines/run_eval.py --manifest`.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

BUCKETS = ["<4K", "4K-16K", "16K-32K", "32K-128K", ">128K"]


def _role_score(b: dict[str, Any]) -> int:
    roles = set(b.get("roles") or [])
    score = len({"mode1_intro", "mode3_aspect", "mode4_query"} & roles)
    if b.get("queries"):
        score += 1
    if b.get("custom_aspects"):
        score += 1
    return score


def _wrap_manifest(base: dict[str, Any], books: list[dict[str, Any]], tag: str) -> dict[str, Any]:
    out = {k: v for k, v in base.items() if k != "books"}
    out["books"] = books
    out["total_books"] = len(books)
    out["split_counts"] = {
        s: sum(1 for b in books if b.get("split") == s)
        for s in sorted({str(b.get("split", "SAFE")) for b in books})
    }
    out["bucket_counts"] = {
        bk: sum(1 for b in books if b.get("bucket") == bk)
        for bk in BUCKETS
    }
    out["subset_tag"] = tag
    return out


def pick_pilot_books(
    books: list[dict[str, Any]],
    *,
    n_safe: int = 9,
    n_ctrv: int = 3,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select stratified pilot books covering buckets, genres, and multi-mode roles."""
    rng = random.Random(seed)
    ordered = sorted(books, key=lambda x: str(x.get("book_id", "")))
    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()

    # 1. CONTROVERSIAL books spread across distinct buckets & genres first
    ctrv_pool = [b for b in ordered if b.get("split") != "SAFE"]
    rng.shuffle(ctrv_pool)
    ctrv_pool.sort(key=lambda b: (-_role_score(b), -int(b.get("est_tokens", 0))))
    seen_ctrv_buckets: set[str] = set()
    for pass_idx in (0, 1):
        for b in ctrv_pool:
            if sum(1 for c in chosen if c.get("split") != "SAFE") >= n_ctrv:
                break
            bid = str(b.get("book_id"))
            if bid in chosen_ids:
                continue
            bk = str(b.get("bucket", ""))
            if pass_idx == 0 and bk in seen_ctrv_buckets:
                continue
            chosen.append(b)
            chosen_ids.add(bid)
            seen_ctrv_buckets.add(bk)

    # 2. SAFE books stratified across all 5 buckets, balancing fiction & non-fiction
    safe_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in ordered:
        if b.get("split") == "SAFE" and str(b.get("book_id")) not in chosen_ids:
            safe_by_bucket[str(b.get("bucket", ""))].append(b)
    for bk in safe_by_bucket:
        rng.shuffle(safe_by_bucket[bk])
        safe_by_bucket[bk].sort(key=lambda b: -_role_score(b))

    safe_picked = 0
    seen_genres: dict[str, int] = defaultdict(int)
    # Round-robin across buckets so short/medium/long/very-long are all represented
    while safe_picked < n_safe:
        added_any = False
        for bk in BUCKETS:
            if safe_picked >= n_safe:
                break
            pool = [b for b in safe_by_bucket.get(bk, []) if str(b.get("book_id")) not in chosen_ids]
            if not pool:
                continue
            # Prefer under-represented genre inside bucket
            pool.sort(key=lambda b: (seen_genres[str(b.get("genre", "unknown"))], -_role_score(b)))
            pick = pool[0]
            chosen.append(pick)
            chosen_ids.add(str(pick.get("book_id")))
            seen_genres[str(pick.get("genre", "unknown"))] += 1
            safe_picked += 1
            added_any = True
        if not added_any:
            break

    return chosen


def pick_probe_books(books: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select 3 diagnostic probe books for R2/R3: fiction M1, longest M2, CONTROVERSIAL + M4."""
    ordered = sorted(books, key=lambda x: str(x.get("book_id", "")))
    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()

    def _add(cand: dict[str, Any] | None) -> None:
        if cand is None:
            return
        bid = str(cand.get("book_id"))
        if bid not in chosen_ids:
            chosen.append(cand)
            chosen_ids.add(bid)

    # 1. Fiction book with intro/queries if possible
    fictions = [b for b in ordered if str(b.get("genre", "")).lower() == "fiction" and b.get("split") == "SAFE"]
    fictions.sort(key=lambda b: (-_role_score(b), int(b.get("est_tokens", 0))))
    _add(fictions[0] if fictions else (ordered[0] if ordered else None))

    # 2. Longest book for M2 pyramid stress test
    long_cands = [b for b in ordered if str(b.get("book_id")) not in chosen_ids]
    long_cands.sort(key=lambda b: (-int(b.get("est_tokens", 0)), -_role_score(b)))
    _add(long_cands[0] if long_cands else None)

    # 3. CONTROVERSIAL book (prefer one with queries for M4)
    ctrv_cands = [b for b in ordered if b.get("split") != "SAFE" and str(b.get("book_id")) not in chosen_ids]
    ctrv_cands.sort(key=lambda b: (-_role_score(b), -int(b.get("est_tokens", 0))))
    if ctrv_cands:
        _add(ctrv_cands[0])
    else:
        rem = [b for b in ordered if str(b.get("book_id")) not in chosen_ids]
        rem.sort(key=lambda b: -_role_score(b))
        _add(rem[0] if rem else None)

    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out-pilot", type=Path, required=True)
    ap.add_argument("--out-probe", type=Path, required=True)
    ap.add_argument("--n-safe", type=int, default=9)
    ap.add_argument("--n-controversial", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    books = list(manifest.get("books") or [])
    pilot_books = pick_pilot_books(books, n_safe=args.n_safe, n_ctrv=args.n_controversial, seed=args.seed)
    probe_books = pick_probe_books(books)

    pilot_manifest = _wrap_manifest(manifest, pilot_books, "think_ablation_r5_pilot")
    probe_manifest = _wrap_manifest(manifest, probe_books, "think_ablation_r2_probe")

    args.out_pilot.parent.mkdir(parents=True, exist_ok=True)
    args.out_probe.parent.mkdir(parents=True, exist_ok=True)
    args.out_pilot.write_text(json.dumps(pilot_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.out_probe.write_text(json.dumps(probe_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"pilot: {pilot_manifest['total_books']} books | splits={pilot_manifest['split_counts']} | "
        f"buckets={pilot_manifest['bucket_counts']}"
    )
    print(
        f"probe: {probe_manifest['total_books']} books | splits={probe_manifest['split_counts']} | "
        f"ids={[b.get('book_id') for b in probe_books]}"
    )


if __name__ == "__main__":
    main()
