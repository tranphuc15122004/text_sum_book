#!/usr/bin/env python3
"""Validate benchmark completeness independently of process exit codes."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from metrics import make_sample_uid
from run_eval import _build_tasks


def rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"Missing file: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def validate_results(out_dir: Path, manifest_path: Path, systems: list[str], modes: list[str], *, exact: bool = False) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tasks = _build_tasks(manifest, modes, "")
    if not tasks:
        raise ValueError("Manifest produced no tasks")
    expected = {
        make_sample_uid(system, task["split"], task["mode"], task["book_id"], task["probe_id"])
        for system in systems for task in tasks
    }
    records = rows(out_dir / "results.jsonl")
    by_uid = {}
    for record in records:
        uid = record.get("sample_uid")
        if uid in by_uid:
            raise ValueError(f"Duplicate sample UID: {uid}")
        by_uid[uid] = record
    missing = expected - by_uid.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} expected samples: {sorted(missing)[:5]}")
    extra = by_uid.keys() - expected
    if exact and extra:
        raise ValueError(f"Unexpected {len(extra)} samples: {sorted(extra)[:5]}")
    for uid in expected:
        record = by_uid[uid]
        status = record.get("status")
        if status != "ok":
            # The single-shot baseline is known to exceed the context window.
            if not (record.get("system", "").startswith("anhha_think:")
                    and record.get("error_type") == "context_overflow"):
                raise ValueError(f"Sample failed: {uid} {status} {record.get('error')}")
        trace = out_dir / "artifacts" / "traces" / f"{uid}.json"
        if not trace.is_file():
            raise ValueError(f"Missing trace: {trace}")
        trace_data = json.loads(trace.read_text(encoding='utf-8'))
        if status == 'ok' and not str(trace_data.get('clean_summary') or '').strip():
            raise ValueError(f"Empty successful sample: {uid}")
    print(f"Validated {len(expected)} expected samples across {len(systems)} systems")


def validate_bge(out_dir: Path) -> None:
    records = rows(out_dir / "results.jsonl")
    coverage = rows(out_dir / "bge_coverage.jsonl")
    expected = {r["sample_uid"] for r in records if r.get("status") == "ok" and r.get("mode") in ("sequential", "generic_seq")}
    actual = [r.get("sample_uid") for r in coverage]
    if len(actual) != len(set(actual)) or expected - set(actual):
        raise ValueError(f"BGE coverage incomplete or duplicated: {len(expected - set(actual))} missing")
    for row in coverage:
        for field in ('head_cov', 'mid_cov', 'tail_cov', 'min_section_cov'):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"Invalid BGE score {field} for {row.get('sample_uid')}")
    print(f"Validated {len(expected)} BGE coverage records")


def validate_judge(out_dir: Path) -> None:
    tasks = rows(out_dir / "judge_bundle" / "judge_tasks.jsonl")
    scores = rows(out_dir / "luna_scores.jsonl")
    expected = set()
    for task in tasks:
        candidates = task.get("candidates") if task.get("task_type") == "multi_cand_quality" else [task]
        for candidate in candidates:
            expected.add((task["task_id"], candidate["sample_uid"]))
    actual = [(row.get("task_id"), row.get("sample_uid")) for row in scores]
    if len(actual) != len(set(actual)) or expected != set(actual):
        raise ValueError(f"Judge output incomplete or duplicated: {len(expected - set(actual))} missing")
    for row in scores:
        if row.get('task_type') == 'multi_cand_quality':
            fields = ('completeness', 'faithfulness', 'readability', 'conciseness', 'vi_naturalness', 'genre_fidelity')
        elif row.get('mode') == 'intro':
            fields = ('intro_quality', 'faithfulness')
        elif row.get('mode') in ('aspect', 'aspect_auto', 'aspect_custom'):
            fields = ('aspect_coverage_score', 'citation_accuracy_score', 'faithfulness')
        else:
            fields = ('answer_relevance', 'faithfulness')
        if any(isinstance(row.get(field), bool) or not isinstance(row.get(field), (int, float)) or not 1 <= row[field] <= 5 for field in fields):
            raise ValueError(f"Invalid judge scores for {row.get('task_id')}: {fields}")
    print(f"Validated {len(expected)} judge scores")


def validate_bundle(out_dir: Path) -> None:
    bundle = out_dir / 'judge_bundle'
    tasks = rows(bundle / 'judge_tasks.jsonl')
    evidence = rows(bundle / 'books_evidence.jsonl')
    if not tasks:
        raise ValueError('Judge bundle contains no tasks')
    task_ids = [task['task_id'] for task in tasks]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError('Duplicate judge task IDs')
    evidence_by_book = {row['book_id']: row for row in evidence}
    for task in tasks:
        book_id = task['book_id']
        if book_id not in evidence_by_book:
            raise ValueError(f'Missing judge evidence for {book_id}')
        raw_path = evidence_by_book[book_id].get('raw_book_relpath')
        if not raw_path or not (bundle / raw_path).is_file():
            raise ValueError(f'Missing bundled source for {book_id}')
    eligible = {
        record['sample_uid'] for record in rows(out_dir / 'results.jsonl')
        if record.get('status') == 'ok' and record.get('non_empty')
        and not record.get('degenerate')
        and not (record.get('refusal_detected') and record.get('mode') != 'query')
    }
    included = set()
    for task in tasks:
        if task.get('task_type') == 'multi_cand_quality':
            included.update(candidate['sample_uid'] for candidate in task['candidates'])
        else:
            included.add(task['sample_uid'])
    missing = eligible - included
    if missing:
        raise ValueError(f'{len(missing)} eligible samples are missing from judge tasks')
    print(f'Validated {len(tasks)} judge tasks and bundled source evidence')


def validate_sources(manifest_path: Path) -> None:
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for book in manifest['books']:
        path = Path(book['book_path'])
        if not path.is_file():
            raise ValueError(f'Missing source book: {path}')
        if path.suffix.lower() in ('.txt', '.md'):
            content = path.read_bytes().decode('utf-8-sig').strip()
            actual = hashlib.sha256(content.encode('utf-8')).hexdigest()
            if actual != book.get('book_sha256'):
                raise ValueError(f'Source book changed: {path}')
    print(f"Validated source files for {len(manifest['books'])} books")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["results", "sources", "bge", "bundle", "judge"])
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--systems", default="")
    parser.add_argument("--modes", default="")
    parser.add_argument("--exact", action="store_true", help="Reject records outside the expected task set")
    args = parser.parse_args()
    if args.kind == "results":
        if not args.manifest or not args.systems or not args.modes:
            parser.error("results requires --manifest, --systems and --modes")
        validate_results(args.out_dir, args.manifest, args.systems.split(","), args.modes.split(","), exact=args.exact)
    elif args.kind == "sources":
        if not args.manifest:
            parser.error('sources requires --manifest')
        validate_sources(args.manifest)
    elif args.kind == "bge":
        validate_bge(args.out_dir)
    elif args.kind == "bundle":
        validate_bundle(args.out_dir)
    else:
        validate_judge(args.out_dir)


if __name__ == "__main__":
    main()
