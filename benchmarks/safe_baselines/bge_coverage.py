#!/usr/bin/env python3
"""Compute reference-free Positional Coverage (Head / Middle / Tail) with BAAI/bge-m3.

Encodes each source book ONCE across all systems, then evaluates how well each
summary covers passages from the beginning (0-33%), middle (33-66%), and end
(66-100%) of the book. Saves outputs to `<out-dir>/bge_coverage.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

SENT_SPLIT_RE = re.compile(r"(?<=[.!?…\n])\s+")


class BGEEmbedder:
    """Wrapper supporting both `FlagEmbedding` and pure `transformers` + `torch`."""

    def __init__(self, model_path: str, batch_size: int = 32, max_length: int = 512) -> None:
        self.batch_size = batch_size
        self.max_length = max_length
        self.backend = None

        try:
            from FlagEmbedding import BGEM3FlagModel  # type: ignore

            self.model = BGEM3FlagModel(model_path, use_fp16=True)
            self.backend = "flagembedding"
        except Exception:
            import torch
            from transformers import AutoModel, AutoTokenizer

            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            local_only = Path(model_path).exists() or model_path == "BAAI/bge-m3"
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=local_only)
                self.hf_model = AutoModel.from_pretrained(model_path, local_files_only=local_only).to(self.device)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(model_path)
                self.hf_model = AutoModel.from_pretrained(model_path).to(self.device)
            if self.device == "cuda":
                self.hf_model = self.hf_model.half()
            self.hf_model.eval()
            self.backend = "transformers"

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self.backend == "flagembedding":
            out = self.model.encode(texts, batch_size=self.batch_size, max_length=self.max_length)["dense_vecs"]
            return out.tolist() if hasattr(out, "tolist") else [list(v) for v in out]

        torch = self.torch
        vecs: list[list[float]] = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                toks = self.tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(self.device)
                out = self.hf_model(**toks)
                cls = out.last_hidden_state[:, 0]
                normed = torch.nn.functional.normalize(cls, p=2, dim=1)
                vecs.extend(normed.float().cpu().tolist())
        return vecs


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _section_passages(words: list[str], start_ratio: float, end_ratio: float, chunk_words: int = 350, max_chunks: int = 12) -> list[str]:
    s = int(len(words) * start_ratio)
    e = max(s + 1, int(len(words) * end_ratio))
    sub = words[s:e]
    passages = [" ".join(sub[i : i + chunk_words]) for i in range(0, len(sub), chunk_words) if sub[i : i + chunk_words]]
    if len(passages) > max_chunks:
        step = len(passages) / max_chunks
        passages = [passages[int(i * step)] for i in range(max_chunks)]
    return passages


def _section_score(pass_vecs: list[list[float]], sum_vecs: list[list[float]]) -> float:
    if not pass_vecs or not sum_vecs:
        return 0.0
    best_sims = [max(_dot(pv, sv) for sv in sum_vecs) for pv in pass_vecs]
    return round(sum(best_sims) / len(best_sims), 4)


def run_bge_coverage(out_dir: Path, model_path: str, resume: bool = True, batch_size: int = 32) -> list[dict[str, Any]]:
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    book_paths = {b["book_id"]: b["book_path"] for b in manifest["books"]}

    results_lines = (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    records = [json.loads(l) for l in results_lines if l.strip()]
    ok_records = [r for r in records if r.get("status") == "ok" and r.get("mode") in ("generic_seq", "sequential")]

    cov_path = out_dir / "bge_coverage.jsonl"
    existing: dict[str, dict[str, Any]] = {}
    if resume and cov_path.exists():
        for line in cov_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("sample_uid"):
                    existing[row["sample_uid"]] = row

    pending = [r for r in ok_records if r["sample_uid"] not in existing]
    if not pending:
        print(f"All {len(ok_records)} eligible summaries already have BGE coverage.")
        return list(existing.values())

    print(f"Loading BGE-M3 from {model_path} for {len(pending)} pending summaries...")
    embedder = BGEEmbedder(model_path=model_path, batch_size=batch_size)
    book_vec_cache: dict[str, dict[str, list[list[float]]]] = {}

    mode = "a" if resume and cov_path.exists() else "w"
    with cov_path.open(mode, encoding="utf-8") as f:
        for r in pending:
            uid = r["sample_uid"]
            bid = r["book_id"]
            if bid not in book_vec_cache:
                b_path = Path(book_paths[bid])
                if not b_path.exists():
                    found = None
                    for base in (out_dir / "judge_bundle" / "raw_books", out_dir / "raw_books"):
                        for ext in (".txt", ".pdf", ".md"):
                            cand = base / f"{bid}{ext}"
                            if cand.exists():
                                found = cand
                                break
                        if found:
                            break
                    if not found:
                        continue
                    b_path = found
                if b_path.suffix.lower() == ".pdf":
                    import sys as _sys
                    _repo = str(Path(__file__).resolve().parents[2])
                    if _repo not in _sys.path:
                        _sys.path.insert(0, _repo)
                    from src.indexing.indexer import _read_pdf_pages
                    pages, _ = _read_pdf_pages(b_path)
                    raw_text = "\n\n".join(pg for pg in pages if pg.strip())
                else:
                    raw_text = b_path.read_text(encoding="utf-8", errors="replace")
                words = raw_text.split()
                h_txt = _section_passages(words, 0.0, 0.33)
                m_txt = _section_passages(words, 0.33, 0.66)
                t_txt = _section_passages(words, 0.66, 1.0)
                book_vec_cache[bid] = {
                    "head": embedder.encode(h_txt),
                    "mid": embedder.encode(m_txt),
                    "tail": embedder.encode(t_txt),
                }

            trace_file = out_dir / "artifacts" / "traces" / f"{uid}.json"
            summary = ""
            if trace_file.exists():
                summary = json.loads(trace_file.read_text(encoding="utf-8")).get("clean_summary", "")
            elif r.get("summary_path") and Path(r["summary_path"]).exists():
                summary = Path(r["summary_path"]).read_text(encoding="utf-8")

            sents = [s.strip() for s in SENT_SPLIT_RE.split(summary) if len(s.strip().split()) >= 4]
            if not sents and summary.strip():
                sents = [summary.strip()]
            sum_vecs = embedder.encode(sents)

            bvecs = book_vec_cache[bid]
            h_cov = _section_score(bvecs["head"], sum_vecs)
            m_cov = _section_score(bvecs["mid"], sum_vecs)
            t_cov = _section_score(bvecs["tail"], sum_vecs)
            row = {
                "sample_uid": uid,
                "system": r["system"],
                "split": r.get("split", "SAFE"),
                "mode": r.get("mode", "generic_seq"),
                "book_id": bid,
                "head_cov": h_cov,
                "mid_cov": m_cov,
                "tail_cov": t_cov,
                "min_section_cov": min(h_cov, m_cov, t_cov),
            }
            existing[uid] = row
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()

    final_rows = list(existing.values())
    with cov_path.open("w", encoding="utf-8") as f:
        for row in final_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Saved {len(final_rows)} BGE coverage records to {cov_path}")
    return final_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model-path", default="BAAI/bge-m3", help="Local path or HF model id for BGE-M3")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    run_bge_coverage(args.out_dir, args.model_path, resume=not args.no_resume, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
