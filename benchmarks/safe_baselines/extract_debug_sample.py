#!/usr/bin/env python3
"""Run ON THE SERVER: pull a small stratified sample of books into a zip for local (T4) debugging.

The full evaluation always runs directly on the real data folders; this is only to
copy a representative subset (spread over length buckets) back to a laptop.

Example:
  python3 extract_debug_sample.py \
    --src /workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE --n 12 \
    --out debug_sample_safe.zip
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

from build_manifest import _stratified_select
from metrics import build_book_profile


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, required=True, help="Folder of .txt books (searched recursively)")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-tokens", type=int, default=0, help="Skip books longer than this est. tokens (0 = no cap)")
    ap.add_argument("--out", type=Path, required=True, help="Output .zip")
    args = ap.parse_args()

    profiles = []
    for p in sorted(args.src.rglob("*.txt")):
        text = p.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        prof = build_book_profile(text, p.name, split="SAFE", book_path=str(p))
        if args.max_tokens and prof["est_tokens"] > args.max_tokens:
            continue
        profiles.append(prof)
    if not profiles:
        raise SystemExit(f"No .txt books under {args.src}")

    chosen = _stratified_select(profiles, limit=args.n, seed=args.seed)
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as zf:
        for prof in chosen:
            zf.write(prof["book_path"], arcname=Path(prof["book_path"]).name)
        index = [
            {k: prof[k] for k in ("book_name", "bucket", "est_tokens", "in_words", "has_chapters", "toc_count")}
            for prof in chosen
        ]
        zf.writestr("_sample_index.json", json.dumps(index, ensure_ascii=False, indent=2))
    print(f"Wrote {args.out}: {len(chosen)}/{len(profiles)} books")
    for row in index:
        print(f"  {row['bucket']:>8}  {row['est_tokens']:>7} tok  chapters={row['has_chapters']}  {row['book_name']}")


if __name__ == "__main__":
    main()
