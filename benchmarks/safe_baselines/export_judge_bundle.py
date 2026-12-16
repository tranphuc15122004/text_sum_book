#!/usr/bin/env python3
"""Export a lightweight, self-contained `judge_bundle/` from B200 artifacts for GPT Luna.

Pre-filters crashed/empty/degenerate/refusal samples, slices source evidence ONCE
per book, and groups multi-system candidates per book to cut Judge token costs
by ~60-75% while eliminating candidate ordering bias.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def export_bundle(out_dir: Path, seed: int = 42, make_tar: bool = False) -> Path:
    bundle_dir = out_dir / "judge_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    records = _load_jsonl(out_dir / "results.jsonl")
    if not records:
        raise FileNotFoundError(f"No results.jsonl found at {out_dir}")

    books_dir = out_dir / "artifacts" / "books"
    traces_dir = out_dir / "artifacts" / "traces"

    # Keep eligible non-empty, non-degenerate outputs; retain Mode 4 (`query`) even if refusal/abstention flagged.
    eligible = [
        r for r in records
        if r.get("status") == "ok"
        and r.get("non_empty")
        and not r.get("degenerate")
        and not (r.get("refusal_detected") and r.get("mode") != "query")
    ]

    used_books = {r["book_id"] for r in eligible if r.get("book_id")}
    evidence_rows: list[dict[str, Any]] = []
    evidence_by_book: dict[str, dict[str, Any]] = {}
    for bid in sorted(used_books):
        prof_file = books_dir / f"{bid}.json"
        if not prof_file.exists():
            continue
        prof = json.loads(prof_file.read_text(encoding="utf-8"))
        ev = {
            "book_id": prof["book_id"],
            "book_name": prof["book_name"],
            "split": prof["split"],
            "bucket": prof["bucket"],
            "genre": prof.get("genre"),
            "structure_type": prof.get("structure_type"),
            "page_count": prof.get("page_count"),
            "in_words": prof["in_words"],
            "est_tokens": prof["est_tokens"],
            "has_chapters": prof["has_chapters"],
            "toc_headings": prof.get("toc_headings", [])[:40],
            "head_excerpt": prof.get("head_excerpt", ""),
            "mid_excerpt": prof.get("mid_excerpt", ""),
            "tail_excerpt": prof.get("tail_excerpt", ""),
            "ending_excerpt": prof.get("ending_excerpt", ""),
        }
        evidence_rows.append(ev)
        evidence_by_book[bid] = ev

    with (bundle_dir / "books_evidence.jsonl").open("w", encoding="utf-8") as f:
        for ev in evidence_rows:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def read_summary(rec: dict[str, Any]) -> str:
        uid = rec.get("sample_uid")
        if uid and (traces_dir / f"{uid}.json").exists():
            return json.loads((traces_dir / f"{uid}.json").read_text(encoding="utf-8")).get("clean_summary", "")
        if rec.get("summary_path") and Path(rec["summary_path"]).exists():
            return Path(rec["summary_path"]).read_text(encoding="utf-8")
        return ""

    rng = random.Random(seed)
    tasks: list[dict[str, Any]] = []

    # 1. Group generic_seq / sequential outputs by `(book_id, split, mode)` for blind multi-candidate judging.
    seq_groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in eligible:
        if r.get("mode") in ("generic_seq", "sequential"):
            seq_groups[(r["book_id"], r.get("split", "SAFE"), r["mode"])].append(r)

    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for (bid, split, mode), group_rows in sorted(seq_groups.items()):
        cands = []
        shuffled = list(group_rows)
        rng.shuffle(shuffled)
        for idx, r in enumerate(shuffled):
            lbl = labels[idx] if idx < len(labels) else f"C{idx + 1}"
            cands.append(
                {
                    "label": lbl,
                    "sample_uid": r["sample_uid"],
                    "system": r["system"],
                    "model": r.get("model"),
                    "out_words": r.get("out_words"),
                    "summary": read_summary(r),
                }
            )
        tasks.append(
            {
                "task_id": f"qual__{split}__{mode}__{bid}",
                "task_type": "multi_cand_quality",
                "split": split,
                "mode": mode,
                "book_id": bid,
                "candidates": cands,
            }
        )

    # 2. Mode-specific probes (intro / aspect / aspect_auto / aspect_custom / query)
    for r in eligible:
        mode = r.get("mode")
        if mode not in ("intro", "aspect", "aspect_auto", "aspect_custom", "query"):
            continue
        uid = r["sample_uid"]
        trace = json.loads((traces_dir / f"{uid}.json").read_text(encoding="utf-8")) if (traces_dir / f"{uid}.json").exists() else {}
        ev = evidence_by_book.get(r["book_id"], {})
        tasks.append(
            {
                "task_id": f"probe__{mode}__{uid}",
                "task_type": f"mode_{mode}_probe",
                "sample_uid": uid,
                "system": r["system"],
                "split": r.get("split", "SAFE"),
                "mode": mode,
                "genre": trace.get("genre") or ev.get("genre"),
                "book_id": r["book_id"],
                "probe_id": r.get("probe_id", ""),
                "probe_meta": trace.get("probe_meta", {}),
                "request_text": trace.get("request_text", ""),
                "summary": read_summary(r),
            }
        )

    with (bundle_dir / "judge_tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in tasks:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # Copy lightweight score/metadata files so bundle is self-contained for offline merging.
    for fname in ("results.jsonl", "bge_coverage.jsonl", "manifest.json", "run_meta.json", "summary_report.json"):
        src = out_dir / fname
        if src.exists():
            shutil.copy2(src, bundle_dir / fname)

    print(
        f"Exported judge_bundle to {bundle_dir}: "
        f"{len(evidence_rows)} book evidences, {len(tasks)} judge tasks (representing {len(eligible)} eligible runs)."
    )

    if make_tar:
        tar_path = out_dir / "judge_bundle.tar.gz"
        with tarfile.open(tar_path, "w:gz") as tf:
            tf.add(bundle_dir, arcname="judge_bundle")
        print(f"Created archive: {tar_path} ({tar_path.stat().st_size / 1024:.1f} KB)")

    return bundle_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tar", action="store_true", help="Also create judge_bundle.tar.gz for easy download")
    args = ap.parse_args()
    export_bundle(args.out_dir, seed=args.seed, make_tar=args.tar)


if __name__ == "__main__":
    main()
