#!/usr/bin/env python3
"""Chọn tập perf cố định (phân tầng theo bucket, có SAFE + CONTROVERSIAL, 1 probe query mỗi cuốn).

Ghi `perf_subset.json` (cùng schema manifest.json -> dùng thẳng với `run_eval.py --manifest`) và
`warmup_book.json` (1 cuốn ngắn NGOÀI tập perf để làm nóng server, không tính vào kết quả).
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
    """Ưu tiên sách có đủ role để phủ nhiều mode (intro/aspect/query)."""
    return len({"mode1_intro", "mode3_aspect", "mode4_query"} & set(b.get("roles") or [])) + (1 if b.get("queries") else 0)


def pick_books(books: list[dict[str, Any]], per_bucket: int = 2, n_ctrv: int = 2, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in sorted(books, key=lambda x: x["book_id"]):
        by_bucket[b["bucket"]].append(b)
    chosen: list[dict[str, Any]] = []
    ids: set[str] = set()
    ctrv_pool = [b for b in sorted(books, key=lambda x: x["book_id"]) if b["split"] != "SAFE"]
    rng.shuffle(ctrv_pool)
    ctrv_pool.sort(key=lambda b: -_role_score(b))
    # 1) CONTROVERSIAL: ưu tiên bucket khác nhau
    seen_b: set[str] = set()
    for b in ctrv_pool:
        if len([c for c in chosen if c["split"] != "SAFE"]) >= n_ctrv:
            break
        if b["bucket"] not in seen_b:
            chosen.append(b); ids.add(b["book_id"]); seen_b.add(b["bucket"])
    # 2) SAFE: lấp đủ `per_bucket` mỗi bucket
    for bk in BUCKETS:
        pool = [b for b in by_bucket.get(bk, []) if b["book_id"] not in ids]
        safe_pool = [b for b in pool if b["split"] == "SAFE"]
        rng.shuffle(safe_pool)
        safe_pool.sort(key=lambda b: -_role_score(b))
        have = sum(1 for c in chosen if c["bucket"] == bk)
        for b in safe_pool[: max(0, per_bucket - have)]:
            chosen.append(b); ids.add(b["book_id"])
    return chosen


def trim_queries(book: dict[str, Any]) -> dict[str, Any]:
    b = dict(book)
    qs = list(b.get("queries") or [])
    ans = [q for q in qs if q.get("answerable", True) and q.get("query_type") == "targeted"] or [q for q in qs if q.get("answerable", True)]
    b["queries"] = ans[:1] or qs[:1]
    return b


def pick_warmup(books: list[dict[str, Any]], exclude: set[str]) -> dict[str, Any] | None:
    cands = sorted((b for b in books if b["book_id"] not in exclude), key=lambda b: b["est_tokens"])
    return cands[0] if cands else None


def build(manifest: dict[str, Any], per_bucket: int, n_ctrv: int, seed: int) -> tuple[dict[str, Any], dict[str, Any] | None]:
    books = manifest["books"]
    chosen = [trim_queries(b) for b in pick_books(books, per_bucket, n_ctrv, seed)]
    sub = {k: v for k, v in manifest.items() if k != "books"}
    sub["books"] = chosen
    sub["total_books"] = len(chosen)
    sub["split_counts"] = {s: sum(1 for b in chosen if b["split"] == s) for s in {b["split"] for b in chosen}}
    sub["bucket_counts"] = {bk: sum(1 for b in chosen if b["bucket"] == bk) for bk in BUCKETS}
    sub["perf_subset"] = True
    warm = pick_warmup(books, {b["book_id"] for b in chosen})
    wm = None
    if warm:
        wm = {k: v for k, v in manifest.items() if k != "books"}
        wm.update({"books": [trim_queries(warm)], "total_books": 1, "perf_warmup": True})
    return sub, wm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="perf_subset.json (warmup_book.json ghi cạnh)")
    ap.add_argument("--per-bucket", type=int, default=2)
    ap.add_argument("--n-controversial", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    sub, warm = build(manifest, a.per_bucket, a.n_controversial, a.seed)
    text = json.dumps(sub, ensure_ascii=False, indent=2)
    if str(a.out) in ("/dev/stdout", "-"):
        print(text)
    else:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
        if warm:
            (a.out.parent / "warmup_book.json").write_text(json.dumps(warm, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"perf subset: {sub['total_books']} books | splits {sub['split_counts']} | buckets {sub['bucket_counts']}"
          + (f" | warmup={warm['books'][0]['book_id']}" if warm else ""))


if __name__ == "__main__":
    main()
