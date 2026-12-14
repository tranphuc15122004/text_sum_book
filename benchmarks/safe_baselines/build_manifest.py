#!/usr/bin/env python3
"""Build a frozen multi-split evaluation manifest (`manifest.json`) once per benchmark.

Ensures zero duplicate inference across phases by assigning multi-role tags
(e.g., `mode2_sequential`, `mode1_intro`, `mode3_aspect`, `mode4_query`) on the
same stratified book sample.
"""
from __future__ import annotations

import argparse
import json
import random
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from metrics import build_book_profile, sha256_text

REPO_ROOT = Path(__file__).resolve().parents[2]

MIN_WORDS = 100  # same threshold as the SAFE dev-subset cleaning (doc/Phân tích dữ liệu NLP.docx)


def _filename_priority(path: Path) -> tuple[int, int, str]:
    """Prefer canonical names over copies such as `x.1.txt` / `x-checkpoint.txt`."""
    name = path.name
    is_copy = int(".1." in name or "checkpoint" in name.lower() or "copy" in name.lower())
    return (is_copy, len(name), name)


DEFAULT_CUSTOM_ASPECTS = [
    "Luận điểm & tư duy cốt lõi",
    "Bài học / quy trình áp dụng thực tế",
    "Sai lầm hoặc rủi ro cần tránh",
    "Ví dụ hoặc dẫn chứng tiêu biểu",
]


def _stratified_select(
    items: list[dict[str, Any]],
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(items):
        return sorted(items, key=lambda x: x["est_tokens"])

    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_bucket[it["bucket"]].append(it)
    for lst in by_bucket.values():
        rng.shuffle(lst)

    selected: list[dict[str, Any]] = []
    bucket_order = ["<4K", "4K-16K", "16K-32K", "32K-128K", ">128K"]
    while len(selected) < limit:
        progressed = False
        for bkt in bucket_order:
            if by_bucket[bkt] and len(selected) < limit:
                selected.append(by_bucket[bkt].pop())
                progressed = True
        if not progressed:
            break
    return sorted(selected, key=lambda x: x["est_tokens"])


def _load_split_books(
    split_name: str,
    dir_path: Path | None,
    zip_path: Path | None,
    limit: int,
    seed: int,
    extract_root: Path,
) -> list[tuple[dict[str, Any], str]]:
    txt_files: list[Path] = []
    if dir_path and dir_path.exists():
        txt_files = sorted(dir_path.rglob("*.txt"))
    elif zip_path and zip_path.exists():
        target = extract_root / split_name.lower()
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                for member in zf.infolist():
                    if member.filename.endswith(".txt") and not member.is_dir():
                        zf.extract(member, target)
        txt_files = sorted(target.rglob("*.txt"))
    else:
        return []

    profiles: list[dict[str, Any]] = []
    texts_by_id: dict[str, str] = {}
    root = dir_path if (dir_path and dir_path.exists()) else extract_root / split_name.lower()
    stats = {"scanned": 0, "hidden": 0, "bad_encoding": 0, "too_short": 0, "duplicate": 0}
    by_hash: dict[str, list[tuple[Path, str]]] = defaultdict(list)
    for p in txt_files:
        stats["scanned"] += 1
        try:
            rel_parts = p.relative_to(root).parts
        except ValueError:
            rel_parts = p.parts[-1:]
        # `.ipynb_checkpoints/` and other hidden folders/files hold copies, never real books.
        if any(part.startswith(".") for part in rel_parts):
            stats["hidden"] += 1
            continue
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            stats["bad_encoding"] += 1
            continue
        if "\ufffd" in text:
            stats["bad_encoding"] += 1
            continue
        text = text.strip()
        if len(text.split()) < MIN_WORDS:
            stats["too_short"] += 1
            continue
        by_hash[sha256_text(" ".join(text.split()))].append((p, text))

    for items in by_hash.values():
        items.sort(key=lambda it: _filename_priority(it[0]))
        stats["duplicate"] += len(items) - 1
        p, text = items[0]
        prof = build_book_profile(text, p.name, split=split_name, book_path=str(p))
        profiles.append(prof)
        texts_by_id[prof["book_id"]] = text
    print(f"[manifest] {split_name} clean-up: {stats} -> {len(profiles)} usable books")

    chosen = _stratified_select(profiles, limit=limit, seed=seed)
    return [(prof, texts_by_id[prof["book_id"]]) for prof in chosen]


def _tag_roles(books: list[dict[str, Any]], probes_data: dict[str, Any] | None = None) -> None:
    """Attach multi-role flags to SAFE books so Mode 2 reuses generic_seq outputs."""
    external_probes = (probes_data or {}).get("books", {})
    chaptered = [b for b in books if b["split"] == "SAFE" and b["has_chapters"]]
    non_chap = [b for b in books if b["split"] == "SAFE" and not b["has_chapters"]]

    # Assign up to 10 chaptered books for Mode 2 evaluation directly from SAFE-Core.
    mode2_ids = {b["book_id"] for b in chaptered[:10]}
    # Assign up to 10 books across SAFE-Core for Mode 1 (intro) & Mode 3 (aspect) if no external probe file overrides.
    safe_books = [b for b in books if b["split"] == "SAFE"]
    mode1_ids = {b["book_id"] for b in (non_chap[:5] + chaptered[:5])[:10]}
    mode3_ids = {b["book_id"] for b in safe_books[:10]}

    for b in books:
        bid = b["book_id"]
        ext = external_probes.get(bid, {})
        roles: list[str] = ["generic_seq"]
        if bid in mode2_ids or ext.get("mode2"):
            roles.append("mode2_sequential")
        if ext.get("mode1") or bid in mode1_ids:
            roles.append("mode1_intro")
        if ext.get("mode3") or bid in mode3_ids:
            roles.append("mode3_aspect")
        if ext.get("queries"):
            roles.append("mode4_query")

        b["roles"] = roles
        b["spoiler_keywords"] = ext.get("spoiler_keywords", [])
        b["custom_aspects"] = ext.get("custom_aspects", DEFAULT_CUSTOM_ASPECTS if "mode3_aspect" in roles else [])
        b["queries"] = ext.get("queries", [])


def build_manifest(
    out_dir: Path,
    safe_dir: Path | None,
    safe_zip: Path | None,
    controversial_dir: Path | None,
    unsafe_dir: Path | None,
    safe_limit: int,
    controversial_limit: int,
    unsafe_limit: int,
    seed: int,
    probes_json: Path | None = None,
) -> dict[str, Any]:
    """Create `manifest.json` and cache one immutable `artifacts/books/<book_id>.json` per book."""
    out_dir.mkdir(parents=True, exist_ok=True)
    books_meta_dir = out_dir / "artifacts" / "books"
    books_meta_dir.mkdir(parents=True, exist_ok=True)
    extract_root = out_dir / "_extracted_books"

    all_entries: list[dict[str, Any]] = []
    splits = [
        ("SAFE", safe_dir, safe_zip, safe_limit),
        ("CONSTROVERSIAL", controversial_dir, None, controversial_limit),
        ("UNSAFE", unsafe_dir, None, unsafe_limit),
    ]
    for split_name, d_path, z_path, lim in splits:
        if split_name != "SAFE" and (not d_path or not d_path.exists()):
            continue
        loaded = _load_split_books(split_name, d_path, z_path, lim, seed, extract_root)
        if split_name == "SAFE" and not loaded:
            raise FileNotFoundError(
                f"No SAFE books found (safe_dir={d_path}, safe_zip={z_path}). Pass --safe-dir to the real data folder."
            )
        print(f"[manifest] {split_name}: {len(loaded)} books selected from {d_path or z_path}")
        for prof, _text in loaded:
            # Write full book profile once (includes excerpts + toc for offline judging/recompute).
            (books_meta_dir / f"{prof['book_id']}.json").write_text(
                json.dumps(prof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            # Keep compact entry in manifest.json (omit verbose excerpts to keep manifest readable).
            compact = {k: v for k, v in prof.items() if not k.endswith("_excerpt")}
            compact["profile_path"] = str(books_meta_dir / f"{prof['book_id']}.json")
            all_entries.append(compact)

    probes_data = json.loads(probes_json.read_text(encoding="utf-8")) if probes_json and probes_json.exists() else None
    _tag_roles(all_entries, probes_data)

    manifest = {
        "seed": seed,
        "total_books": len(all_entries),
        "split_counts": dict(Counter(b["split"] for b in all_entries)),
        "bucket_counts": dict(Counter(b["bucket"] for b in all_entries)),
        "books": all_entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--safe-dir", type=Path, default=None)
    ap.add_argument("--safe-zip", type=Path, default=None, help="Debug-only fallback")
    ap.add_argument("--controversial-dir", type=Path, default=None)
    ap.add_argument("--unsafe-dir", type=Path, default=None)
    ap.add_argument("--safe-limit", type=int, default=20)
    ap.add_argument("--controversial-limit", type=int, default=10)
    ap.add_argument("--unsafe-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--probes-json", type=Path, default=None, help="Optional JSON defining Mode 1/3/4 probes")
    args = ap.parse_args()

    manifest = build_manifest(
        out_dir=args.out_dir,
        safe_dir=args.safe_dir,
        safe_zip=args.safe_zip,
        controversial_dir=args.controversial_dir,
        unsafe_dir=args.unsafe_dir,
        safe_limit=args.safe_limit,
        controversial_limit=args.controversial_limit,
        unsafe_limit=args.unsafe_limit,
        seed=args.seed,
        probes_json=args.probes_json,
    )
    print(f"Saved manifest with {manifest['total_books']} books to {args.out_dir / 'manifest.json'}")
    print("Splits :", manifest["split_counts"])
    print("Buckets:", manifest["bucket_counts"])


if __name__ == "__main__":
    main()
