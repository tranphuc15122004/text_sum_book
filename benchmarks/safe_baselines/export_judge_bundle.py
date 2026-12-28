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
import re
import shutil
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _resolve_raw_book_path(prof: dict[str, Any], out_dir: Path | None = None) -> Path | None:
    """Resolve raw book file path across local server path and portable `raw_books/` bundle fallback."""
    bp = prof.get("book_path")
    if bp and Path(bp).exists():
        return Path(bp)
    bid = prof.get("book_id") or ""
    if out_dir and bid:
        for base in (out_dir / "raw_books", out_dir / "judge_bundle" / "raw_books", out_dir.parent / "raw_books"):
            for ext in (".txt", ".pdf", ".md"):
                cand = base / f"{bid}{ext}"
                if cand.exists():
                    return cand
    return None


def _read_book_source(prof: dict[str, Any], out_dir: Path | None = None) -> tuple[str | None, Path | None]:
    p = _resolve_raw_book_path(prof, out_dir=out_dir)
    if p is None:
        return None, None
    try:
        if p.suffix.lower() == ".pdf":
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from src.indexing.indexer import _read_pdf_pages
            pages, _ = _read_pdf_pages(p)
            return "\n\n".join(pg for pg in pages if pg.strip()), p
        return p.read_text(encoding="utf-8", errors="replace"), p
    except Exception:
        return None, p


def _extract_chapter_excerpts(
    text: str | None,
    tocs: list[dict[str, Any]],
    max_chapters: int = 40,
    chars_per_chap: int = 1800,
) -> dict[str, dict[str, str]]:
    """Extract opening + middle excerpts per chapter so Mode 3 Judge isn't excerpt-blind."""
    if not text or not tocs:
        return {}
    n_chars = len(text)
    out: dict[str, dict[str, str]] = {}
    for i, h in enumerate(tocs[:max_chapters]):
        start = int(float(h.get("pos_ratio", 0.0)) * n_chars)
        nxt = int(float(tocs[i + 1].get("pos_ratio", 1.0)) * n_chars) if i + 1 < len(tocs) else n_chars
        span = text[start:nxt]
        if len(span) > 2200:
            head_part = " ".join(span[:1400].split())[:1000]
            mid_pos = len(span) // 2
            mid_part = " ".join(span[max(1000, mid_pos - 400) : mid_pos + 700].split())[:800]
            excerpt = f"{head_part} [...] {mid_part}".strip() if mid_part else head_part
        else:
            excerpt = " ".join(span[: chars_per_chap * 2].split())[:chars_per_chap]
        if excerpt:
            out[str(h.get("index", i + 1))] = {"title": str(h.get("title", "")), "excerpt": excerpt}
    return out


def _extract_uniform_excerpts(
    text: str | None,
    points: tuple[float, ...] = (0.04, 0.12, 0.20, 0.28, 0.36, 0.45, 0.54, 0.63, 0.72, 0.80, 0.88, 0.95),
    chars_each: int = 1500,
) -> list[dict[str, Any]]:
    """Extract 12 evenly distributed body excerpts from mega-books (>65K tokens) for Mode 2 verification."""
    if not text:
        return []
    n = len(text)
    out: list[dict[str, Any]] = []
    for ratio in points:
        pos = max(0, min(max(0, n - chars_each), int(n * ratio)))
        snippet = " ".join(text[pos : pos + int(chars_each * 1.4)].split())[:chars_each]
        if snippet:
            out.append({"pos_pct": int(round(ratio * 100)), "excerpt": snippet})
    return out


class _BookPassageRetriever:
    """Fast pure-Python BM25 retriever over 250-word book passages for Claim-to-Source Judge grounding."""

    def __init__(self, text: str, tocs: list[dict[str, Any]] | None = None, chunk_words: int = 250) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from src.indexing.bm25 import VietnameseBM25Index
        from src.indexing.models import IndexedChunk

        words = text.split()
        total_w = max(1, len(words))
        self.passages: dict[str, dict[str, Any]] = {}
        chunks: list[IndexedChunk] = []
        toc_sorted = sorted(tocs or [], key=lambda h: float(h.get("pos_ratio", 0.0)))

        def _chapter_label(ratio: float) -> str:
            lbl = f"Vị trí ~{int(round(ratio * 100))}%"
            for h in toc_sorted:
                if float(h.get("pos_ratio", 0.0)) <= ratio + 0.005:
                    lbl = str(h.get("title") or lbl)
            return lbl

        step = max(100, chunk_words - 40)
        for idx, start in enumerate(range(0, len(words), step)):
            seg = words[start : start + chunk_words]
            if not seg:
                break
            cid = f"p_{idx}"
            ratio = start / total_w
            chap_lbl = _chapter_label(ratio)
            txt = " ".join(seg)
            self.passages[cid] = {"chapter": chap_lbl, "pos_pct": int(round(ratio * 100)), "excerpt": txt[:1100]}
            chunks.append(
                IndexedChunk(
                    chunk_id=cid,
                    chapter_id=idx,
                    chapter_title=chap_lbl,
                    chunk_index_in_chapter=idx,
                    total_chunks_in_chapter=1,
                    section_role="body",
                    word_count=len(seg),
                    est_tokens=int(len(seg) * 1.35),
                    text=txt,
                    contextual_header=chap_lbl,
                )
            )
            if start + chunk_words >= len(words):
                break
        self.bm25 = VietnameseBM25Index.build(chunks) if chunks else None

    def retrieve(self, summary: str, top_k: int = 8) -> list[dict[str, Any]]:
        if not self.bm25 or not (summary or "").strip():
            return []
        sents = [s.strip() for s in re.split(r"(?<=[.!?…\n])\s+", summary.strip()) if len(s.split()) >= 5]
        if len(sents) > 14:
            step = len(sents) / 14
            sents = [sents[int(i * step)] for i in range(14)]
        queries = sents or [summary[:1800]]
        best_scores: dict[str, float] = {}
        for q in queries:
            for cid, sc in self.bm25.search(q, top_k=4):
                if cid not in best_scores or sc > best_scores[cid]:
                    best_scores[cid] = sc
        ranked = sorted(best_scores.items(), key=lambda x: -x[1])[:top_k]
        return [dict(self.passages[cid]) for cid, _ in ranked if cid in self.passages]


def export_bundle(
    out_dir: Path,
    seed: int = 42,
    make_tar: bool = False,
    include_raw_books: bool = True,
    fulltext_max_tokens: int = 65536,
) -> Path:
    bundle_dir = out_dir / "judge_bundle"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    raw_books_dir = bundle_dir / "raw_books"
    if include_raw_books:
        raw_books_dir.mkdir(parents=True, exist_ok=True)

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
    manifest_books: dict[str, dict[str, Any]] = {}
    if (out_dir / "manifest.json").exists():
        m_obj = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        manifest_books = {b["book_id"]: b for b in m_obj.get("books", []) if b.get("book_id")}

    evidence_rows: list[dict[str, Any]] = []
    evidence_by_book: dict[str, dict[str, Any]] = {}
    retrievers_by_book: dict[str, _BookPassageRetriever] = {}
    raw_copied = 0
    for bid in sorted(used_books):
        prof_file = books_dir / f"{bid}.json"
        if not prof_file.exists():
            continue
        prof = json.loads(prof_file.read_text(encoding="utf-8"))
        m_entry = manifest_books.get(bid, {})
        raw_text, raw_path = _read_book_source(prof, out_dir=out_dir)
        tocs = prof.get("toc_headings", [])[:40]
        raw_rel = None
        if include_raw_books and raw_path is not None and raw_path.exists():
            dest_raw = raw_books_dir / f"{bid}{raw_path.suffix or '.txt'}"
            if raw_path.resolve() != dest_raw.resolve():
                shutil.copy2(raw_path, dest_raw)
            raw_rel = f"raw_books/{dest_raw.name}"
            raw_copied += 1

        use_full_text = raw_text is not None and (prof.get("est_tokens") or 0) < fulltext_max_tokens and len(raw_text) <= 280000
        if raw_text and not use_full_text:
            try:
                retrievers_by_book[bid] = _BookPassageRetriever(raw_text, tocs=tocs)
            except Exception as e:
                print(f"[WARN] BM25 retriever build failed for {bid}: {e}")

        intro_head = (raw_text[:12000].strip() if raw_text else "") or prof.get("head_excerpt", "")
        ev = {
            "bundle_version": "v2_full_context",
            "book_id": prof["book_id"],
            "book_name": prof["book_name"],
            "split": prof["split"],
            "bucket": prof["bucket"],
            "genre": m_entry.get("genre") or prof.get("genre"),
            "structure_type": prof.get("structure_type"),
            "page_count": prof.get("page_count"),
            "in_words": prof["in_words"],
            "est_tokens": prof["est_tokens"],
            "has_chapters": prof["has_chapters"],
            "raw_book_relpath": raw_rel,
            "toc_headings": tocs,
            "full_text": raw_text if use_full_text else None,
            "intro_head_excerpt": intro_head,
            "head_excerpt": prof.get("head_excerpt", ""),
            "mid_excerpt": prof.get("mid_excerpt", ""),
            "tail_excerpt": prof.get("tail_excerpt", ""),
            "ending_excerpt": prof.get("ending_excerpt", ""),
            "uniform_excerpts": _extract_uniform_excerpts(raw_text) if (raw_text and not use_full_text) else [],
            "gold_key_facts": m_entry.get("gold_key_facts") or prof.get("gold_key_facts") or [],
            "chapter_excerpts": _extract_chapter_excerpts(raw_text, tocs),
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
        ret = retrievers_by_book.get(bid)
        for idx, r in enumerate(shuffled):
            lbl = labels[idx] if idx < len(labels) else f"C{idx + 1}"
            sum_txt = read_summary(r)
            cands.append(
                {
                    "label": lbl,
                    "sample_uid": r["sample_uid"],
                    "system": r["system"],
                    "model": r.get("model"),
                    "out_words": r.get("out_words"),
                    "summary": sum_txt,
                    "retrieved_evidence": ret.retrieve(sum_txt, top_k=8) if ret else [],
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
        sum_txt = read_summary(r)
        ret = retrievers_by_book.get(r["book_id"]) if mode in ("intro", "aspect", "aspect_auto", "aspect_custom", "query") else None
        ret_k = 6 if mode == "intro" else 10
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
                "summary": sum_txt,
                "retrieved_evidence": ret.retrieve(sum_txt, top_k=ret_k) if ret else [],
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
        f"{len(evidence_rows)} book evidences ({raw_copied} raw books), {len(tasks)} judge tasks (representing {len(eligible)} eligible runs)."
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
    ap.add_argument("--no-raw-books", action="store_true", help="Exclude raw book source files from judge_bundle/raw_books")
    ap.add_argument("--fulltext-max-tokens", type=int, default=65536, help="Embed full book text in Judge evidence when est_tokens < limit")
    args = ap.parse_args()
    export_bundle(
        args.out_dir,
        seed=args.seed,
        make_tar=args.tar,
        include_raw_books=not args.no_raw_books,
        fulltext_max_tokens=args.fulltext_max_tokens,
    )


if __name__ == "__main__":
    main()
