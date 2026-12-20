#!/usr/bin/env python3
"""Tạo bundle chấm LẶP cho một phần task của judge (đo độ ổn định của Luna).

Lấy ngẫu nhiên `--fraction` (mặc định 25%) task `multi_cand_quality` trong judge_bundle, xáo lại thứ tự và nhãn
ứng viên (A,B,C,D) rồi ghi `<out>/judge_bundle/{judge_tasks.jsonl,books_evidence.jsonl}`.
Chạy tiếp: `luna_judge.py --bundle-dir <out>` -> `<out>/luna_scores.jsonl` (analyzer đọc làm luna_scores_rep.jsonl).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path
from typing import Any

LABELS = "ABCDEFGH"


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def shuffle_task(task: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    t = dict(task)
    cands = list(task["candidates"])
    rng.shuffle(cands)
    t["candidates"] = [{**c, "label": LABELS[i]} for i, c in enumerate(cands)]
    t["task_id"] = task["task_id"] + "__rep"
    return t


def build(src_bundle: Path, out_dir: Path, fraction: float, seed: int) -> int:
    tasks = [t for t in load_jsonl(src_bundle / "judge_tasks.jsonl") if t.get("task_type") == "multi_cand_quality"]
    rng = random.Random(seed)
    k = max(1, round(len(tasks) * fraction)) if tasks else 0
    picked = rng.sample(tasks, k) if k else []
    dst = out_dir / "judge_bundle"
    dst.mkdir(parents=True, exist_ok=True)
    with (dst / "judge_tasks.jsonl").open("w", encoding="utf-8") as f:
        for t in picked:
            f.write(json.dumps(shuffle_task(t, rng), ensure_ascii=False) + "\n")
    shutil.copyfile(src_bundle / "books_evidence.jsonl", dst / "books_evidence.jsonl")
    return len(picked)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", type=Path, required=True, help="OUT_DIR/judge_bundle")
    ap.add_argument("--out", type=Path, required=True, help="thư mục chấm lặp, ví dụ OUT_DIR/judge_rep")
    ap.add_argument("--fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    n = build(a.bundle_dir, a.out, a.fraction, a.seed)
    print(f"repeat tasks: {n} -> {a.out}/judge_bundle")


if __name__ == "__main__":
    main()
