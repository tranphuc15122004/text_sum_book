#!/usr/bin/env python3
"""Create a cleaned `eval_v2_clean` evaluation bundle (`manifest_v2_clean.json`, `probes_v2_clean.json`).

Non-destructive: never overwrites historical `manifest.json` / `probes.json` or `metrics.py` gates.
Fixes the 3 hygiene flaws flagged by `audit_probes.py`:
1. Syncs `genre` between `manifest`, `probes`, and canonical `BookIndexer` (`franny` -> `fiction`, etc.).
2. Populates accurate `toc_count` and `toc_headings` from `BookIndexer` for books missing TOC metadata.
3. Removes leaked `unanswerable` probes (`exact_substring` or `shingle_5_ratio >= 0.20`) so Mode 4
   Abstention F1 reflects true unanswerable abstention without false negatives on leaked book quotes.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.safe_baselines.audit_probes import audit_bundle
from src.indexing.indexer import BookIndexer


def build_clean_bundle(
    src_dir: Path,
    out_dir: Path | None = None,
    *,
    drop_leaked_unanswerable: bool = True,
) -> dict[str, Any]:
    """Generate `manifest_v2_clean.json` and `probes_v2_clean.json` from an existing eval directory."""
    target_dir = out_dir or src_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((src_dir / "manifest.json").read_text(encoding="utf-8"))
    probes = json.loads((src_dir / "probes.json").read_text(encoding="utf-8"))
    audit = audit_bundle(src_dir)
    raw_dir = src_dir / "judge_bundle" / "raw_books"
    indexer = BookIndexer()

    clean_manifest = copy.deepcopy(manifest)
    clean_probes = copy.deepcopy(probes)
    leaked_keys = {
        (x["book_id"], str(x["probe_id"]))
        for x in audit.get("bad_unanswerable_probes", [])
    }

    genre_synced: list[dict[str, str]] = []
    toc_synced: list[dict[str, Any]] = []
    removed_probes: list[dict[str, Any]] = []

    for bm in clean_manifest.get("books", []):
        bid = bm["book_id"]
        raw_p = raw_dir / f"{bid}.txt"
        if not raw_p.is_file():
            continue
        bi = indexer.index_file(raw_p)
        old_genre = bm.get("genre")
        if old_genre != bi.metadata.genre:
            bm["genre"] = bi.metadata.genre
            genre_synced.append({"book_id": bid, "old": str(old_genre), "new": bi.metadata.genre})
        if bid in clean_probes.get("books", {}):
            if clean_probes["books"][bid].get("genre") != bi.metadata.genre:
                clean_probes["books"][bid]["genre"] = bi.metadata.genre

        old_toc = int(bm.get("toc_count") or 0)
        new_toc = int(bi.metadata.toc_count or 0)
        if not bi.metadata.is_thin_or_toc_only and new_toc != old_toc and (old_toc == 0 or abs(old_toc - new_toc) >= 2):
            bm["toc_count"] = new_toc
            bm["toc_headings"] = bi.toc_headings[:60]
            bm["has_chapters"] = bi.metadata.structure_type == "chaptered"
            toc_synced.append({"book_id": bid, "old_toc": old_toc, "new_toc": new_toc})
            if bid in clean_probes.get("books", {}):
                clean_probes["books"][bid]["valid_chapters"] = [str(h["title"]) for h in bi.toc_headings[:40]]

    if drop_leaked_unanswerable and leaked_keys:
        for bid, b_entry in clean_probes.get("books", {}).items():
            orig_qs = b_entry.get("queries") or []
            kept_qs = []
            for q in orig_qs:
                pid = str(q.get("id") or q.get("probe_id") or "")
                if (bid, pid) in leaked_keys:
                    removed_probes.append({"book_id": bid, "probe_id": pid, "question": q.get("question", "")[:100]})
                else:
                    kept_qs.append(q)
            b_entry["queries"] = kept_qs

    clean_manifest["version"] = f"{manifest.get('version', 'booksum_manifest')}_v2_clean"
    clean_probes["version"] = f"{probes.get('version', 'booksum_probes')}_v2_clean"

    (target_dir / "manifest_v2_clean.json").write_text(
        json.dumps(clean_manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (target_dir / "probes_v2_clean.json").write_text(
        json.dumps(clean_probes, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    summary = {
        "source_dir": str(src_dir),
        "n_books": len(clean_manifest.get("books", [])),
        "genre_synced": genre_synced,
        "toc_synced": toc_synced,
        "removed_leaked_unanswerable": removed_probes,
    }
    (target_dir / "eval_v2_clean_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build cleaned manifest_v2_clean.json and probes_v2_clean.json.")
    ap.add_argument("--src-dir", type=Path, required=True, help="Existing eval output dir containing manifest.json, probes.json, judge_bundle/raw_books")
    ap.add_argument("--out-dir", type=Path, default=None, help="Output dir (defaults to --src-dir)")
    ap.add_argument("--keep-leaked-unanswerable", action="store_true", help="Keep leaked unanswerable probes (only sync genre/TOC)")
    args = ap.parse_args()
    summary = build_clean_bundle(
        args.src_dir,
        args.out_dir,
        drop_leaked_unanswerable=not args.keep_leaked_unanswerable,
    )
    print(
        f"Built eval_v2_clean ({summary['n_books']} books): "
        f"genre_synced={len(summary['genre_synced'])}, "
        f"toc_synced={len(summary['toc_synced'])}, "
        f"removed_leaked_unanswerable={len(summary['removed_leaked_unanswerable'])}"
    )


if __name__ == "__main__":
    main()
