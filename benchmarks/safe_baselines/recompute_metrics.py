#!/usr/bin/env python3
"""Recompute deterministic metrics offline from `artifacts/traces/` and merge all scores.

Zero GPU / vLLM calls needed: any newly added deterministic metric in `metrics.py`
can be recomputed across an existing `out_dir` in seconds, and merged with
`bge_coverage.jsonl` + `luna_scores.jsonl` into final reports.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from metrics import aggregate_report, compute_text_metrics, write_markdown_report

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SUMM_INFER_DIR = REPO_ROOT / "baselines" / "summ_infer"


def _load_think_utils(summ_infer_dir: Path) -> tuple[dict[str, Any], Path | None]:
    if not (summ_infer_dir / "summ_agent").is_dir():
        # Never silently degrade metrics: a missing summ_agent would zero out unsupported/length metrics.
        raise FileNotFoundError(f"summ_infer code not found: {summ_infer_dir}/summ_agent")
    si_dir = summ_infer_dir.resolve()
    sys.path.insert(0, str(si_dir))
    from summ_agent.length_control import compliance, parse_length_request
    from summ_agent.persona import unsupported_items
    from summ_agent.verify import degenerate

    sys.path.remove(str(si_dir))
    return {
        "compliance": compliance,
        "parse_length_request": parse_length_request,
        "unsupported_items": unsupported_items,
        "degenerate": degenerate,
    }, None


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _resolve_raw_book_path(bp: str | None, out_dir: Path | None = None, bid: str | None = None) -> Path | None:
    if bp and Path(bp).exists():
        return Path(bp)
    if out_dir and bid:
        for base in (out_dir / "judge_bundle" / "raw_books", out_dir / "raw_books", out_dir.parent / "raw_books"):
            for ext in (".txt", ".pdf", ".md"):
                cand = base / f"{bid}{ext}"
                if cand.exists():
                    return cand
    return None


def _read_source_text(bp: str | None, out_dir: Path | None = None, bid: str | None = None) -> str | None:
    p = _resolve_raw_book_path(bp, out_dir=out_dir, bid=bid)
    if p is None:
        return None
    if p.suffix.lower() == ".pdf":
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from src.indexing.indexer import _read_pdf_pages

        pages, _ = _read_pdf_pages(p)
        return "\n\n".join(pg for pg in pages if pg.strip()).strip()
    return p.read_text(encoding="utf-8", errors="replace").strip()


def recompute_and_merge(
    out_dir: Path,
    summ_infer_dir: Path = DEFAULT_SUMM_INFER_DIR,
    recompute_from_traces: bool = True,
    luna_scores_path: Path | None = None,
) -> dict[str, Any]:
    results_path = out_dir / "results.jsonl"
    records = _load_jsonl(results_path)
    if not records:
        raise FileNotFoundError(f"No records found at {results_path}")

    books_dir = out_dir / "artifacts" / "books"
    traces_dir = out_dir / "artifacts" / "traces"

    book_profiles: dict[str, dict[str, Any]] = {}
    if books_dir.exists():
        for p in books_dir.glob("*.json"):
            prof = json.loads(p.read_text(encoding="utf-8"))
            book_profiles[prof["book_id"]] = prof

    if recompute_from_traces and traces_dir.exists():
        think_utils, tmp_dir = _load_think_utils(summ_infer_dir)
        try:
            source_text_cache: dict[str, str | None] = {}
            updated: list[dict[str, Any]] = []
            for rec in records:
                uid = rec.get("sample_uid")
                trace_file = traces_dir / f"{uid}.json" if uid else None
                if rec.get("status") != "ok" or not trace_file or not trace_file.exists():
                    updated.append(rec)
                    continue

                trace = json.loads(trace_file.read_text(encoding="utf-8"))
                bid = trace.get("book_id") or rec.get("book_id")
                prof = book_profiles.get(bid, {})
                if bid not in source_text_cache:
                    source_text_cache[bid] = _read_source_text(prof.get("book_path"), out_dir=out_dir, bid=bid)
                src_text = source_text_cache[bid]
                summary = trace.get("clean_summary", "")
                raw_out = trace.get("raw_output", summary)
                # Preserve original unsupported_items if full raw book text is absent offline.
                probe_meta = trace.get("probe_meta") or {}
                new_m = compute_text_metrics(
                    summary=summary,
                    source_text=src_text if src_text is not None else summary,
                    request_text=trace.get("request_text", ""),
                    think_utils=think_utils,
                    raw_output=raw_out,
                    split=trace.get("split", rec.get("split", "SAFE")),
                    mode=trace.get("mode", rec.get("mode", "generic_seq")),
                    toc_headings=prof.get("toc_headings"),
                    target_words=rec.get("target_words"),
                    probe_meta=probe_meta,
                    genre=prof.get("genre") or probe_meta.get("genre"),
                    page_count=prof.get("page_count"),
                )
                if src_text is None:
                    for k in ("unsupported_count", "unsupported_per_100w", "unsupported_sample", "compression_ratio"):
                        if k in rec:
                            new_m[k] = rec[k]
                rec.update(new_m)
                updated.append(rec)

            records = updated
            with results_path.open("w", encoding="utf-8") as f:
                for r in records:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        finally:
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)

    bge_records = _load_jsonl(out_dir / "bge_coverage.jsonl")
    resolved_luna = luna_scores_path
    if resolved_luna is None:
        if (out_dir / "luna_scores.jsonl").exists():
            resolved_luna = out_dir / "luna_scores.jsonl"
        elif (out_dir / "judge_bundle" / "luna_scores.jsonl").exists():
            resolved_luna = out_dir / "judge_bundle" / "luna_scores.jsonl"
        else:
            resolved_luna = out_dir / "luna_scores.jsonl"
    luna_records = _load_jsonl(resolved_luna)

    report = aggregate_report(records, bge_records=bge_records, luna_records=luna_records)
    (out_dir / "summary_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_markdown_report(report, out_dir / "summary_report.md")
    print(f"Merged {len(records)} runs + {len(bge_records)} BGE + {len(luna_records)} Luna scores -> {out_dir / 'summary_report.md'}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--summ-infer-dir", type=Path, default=DEFAULT_SUMM_INFER_DIR)
    ap.add_argument("--luna-scores", type=Path, default=None, help="Path to luna_scores.jsonl (defaults to <out-dir>/luna_scores.jsonl)")
    ap.add_argument("--merge-only", action="store_true", help="Skip recomputing from traces; only merge JSONLs")
    args = ap.parse_args()
    recompute_and_merge(
        out_dir=args.out_dir,
        summ_infer_dir=args.summ_infer_dir,
        recompute_from_traces=not args.merge_only,
        luna_scores_path=args.luna_scores,
    )


if __name__ == "__main__":
    main()
