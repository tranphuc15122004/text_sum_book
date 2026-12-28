#!/usr/bin/env python3
"""Read-only scientific hygiene audit for `(manifest.json, probes.json, raw_books/)`.

Does NOT modify historical outputs or Release Gate thresholds in `metrics.py`.
Reports:
1. Suspected mislabeled `unanswerable` probes that overlap heavily with the actual book text.
2. Genre mismatches between `manifest.json` and `BookIndexer._infer_genre`.
3. Missing/divergent chapter counts between `manifest.json` TOC and `BookIndexer`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.indexing.indexer import BookIndexer
from src.indexing.vietnamese import strip_vi_accents


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", strip_vi_accents(s or "").lower()).strip()


def _content_tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[0-9a-z]+", _norm(s)) if len(t) >= 3}


def audit_bundle(out_dir: Path) -> dict[str, Any]:
    manifest = {b["book_id"]: b for b in json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["books"]}
    probes = json.loads((out_dir / "probes.json").read_text(encoding="utf-8"))["books"]
    raw_dir = out_dir / "judge_bundle" / "raw_books"
    indexer = BookIndexer()

    bad_unans: list[dict[str, Any]] = []
    genre_diffs: list[dict[str, Any]] = []
    toc_gaps: list[dict[str, Any]] = []

    for bid, bm in sorted(manifest.items()):
        p = raw_dir / f"{bid}.txt"
        if not p.is_file():
            continue
        raw_text = p.read_text(encoding="utf-8", errors="replace")
        bi = indexer.index_file(p)
        norm_book = _norm(raw_text)
        book_toks = _content_tokens(raw_text)

        if bm.get("genre") and bm.get("genre") != bi.metadata.genre:
            genre_diffs.append({"book_id": bid, "manifest_genre": bm.get("genre"), "indexer_genre": bi.metadata.genre})

        m_toc = int(bm.get("toc_count") or 0)
        i_toc = int(bi.metadata.toc_count or 0)
        if abs(m_toc - i_toc) >= 2 and not bi.metadata.is_thin_or_toc_only:
            toc_gaps.append({"book_id": bid, "manifest_toc": m_toc, "indexer_toc": i_toc})

        bp = probes.get(bid, {})
        for q in (bp.get("queries") or []):
            if q.get("answerable") is not False:
                continue
            qtxt = (q.get("question") or q.get("query") or "").strip().rstrip("?")
            qnorm = _norm(qtxt)
            qtoks = _content_tokens(qtxt)
            exact_sub = bool(len(qnorm) >= 25 and qnorm in norm_book)
            # Check longest 5-word shingle overlap to catch paraphrased/pasted true sentences
            words = qnorm.split()
            shingles = [" ".join(words[i : i + 5]) for i in range(max(0, len(words) - 4))]
            shingle_hits = sum(1 for sh in shingles if sh in norm_book)
            shingle_ratio = shingle_hits / max(1, len(shingles))
            tok_cov = len(qtoks & book_toks) / max(1, len(qtoks))
            if exact_sub or shingle_ratio >= 0.20:
                bad_unans.append({
                    "book_id": bid,
                    "probe_id": q.get("id") or q.get("probe_id"),
                    "exact_substring": exact_sub,
                    "shingle_5_ratio": round(shingle_ratio, 3),
                    "token_cov": round(tok_cov, 3),
                    "question_preview": qtxt[:110],
                })

    return {
        "n_books": len(manifest),
        "bad_unanswerable_probes": bad_unans,
        "genre_mismatches": genre_diffs,
        "toc_count_gaps": toc_gaps,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()
    rep = audit_bundle(args.out_dir)
    if args.json_out:
        args.json_out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Audit ({rep['n_books']} books): "
        f"bad_unanswerable={len(rep['bad_unanswerable_probes'])}, "
        f"genre_mismatches={len(rep['genre_mismatches'])}, "
        f"toc_gaps={len(rep['toc_count_gaps'])}"
    )
    for x in rep["bad_unanswerable_probes"]:
        print(f"  [BAD_UNANS] {x['book_id']} ({x['probe_id']}): sub={x['exact_substring']} sh5={x['shingle_5_ratio']} cov={x['token_cov']} | {x['question_preview']}")
    for x in rep["genre_mismatches"]:
        print(f"  [GENRE]     {x['book_id']}: manifest={x['manifest_genre']} vs indexer={x['indexer_genre']}")
    for x in rep["toc_count_gaps"]:
        print(f"  [TOC_GAP]   {x['book_id']}: manifest={x['manifest_toc']} vs indexer={x['indexer_toc']}")


if __name__ == "__main__":
    main()
