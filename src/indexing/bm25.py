"""Pure-Python Vietnamese Contextual BM25 Index & Optional Hybrid Dense Retriever."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Callable

from src.indexing.models import IndexedChunk
from src.indexing.vietnamese import tokenize_vi_search


class VietnameseBM25Index:
    """Serializable Okapi BM25 over contextualized book chunks."""

    def __init__(
        self,
        doc_ids: list[str],
        doc_chapters: list[int],
        doc_roles: list[str],
        doc_tf: list[dict[str, int]],
        doc_lens: list[int],
        idf: dict[str, float],
        avgdl: float,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.doc_ids = doc_ids
        self.doc_chapters = doc_chapters
        self.doc_roles = doc_roles
        self.doc_tf = doc_tf
        self.doc_lens = doc_lens
        self.idf = idf
        self.avgdl = max(1.0, avgdl)
        self.k1 = k1
        self.b = b

    @classmethod
    def build(cls, chunks: list[IndexedChunk], k1: float = 1.5, b: float = 0.75) -> "VietnameseBM25Index":
        doc_ids: list[str] = []
        doc_chapters: list[int] = []
        doc_roles: list[str] = []
        doc_tf: list[dict[str, int]] = []
        doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for ch in chunks:
            full = f"{ch.contextual_header}\n{ch.text}".strip()
            toks = tokenize_vi_search(full)
            tf = dict(Counter(toks))
            doc_ids.append(ch.chunk_id)
            doc_chapters.append(ch.chapter_id)
            doc_roles.append(ch.section_role)
            doc_tf.append(tf)
            doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        n_docs = max(1, len(doc_ids))
        avgdl = sum(doc_lens) / n_docs
        idf = {term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}
        return cls(doc_ids, doc_chapters, doc_roles, doc_tf, doc_lens, idf, avgdl, k1=k1, b=b)

    def search(
        self,
        query: str,
        *,
        top_k: int = 24,
        chapter_cap: int | None = None,
        allowed_roles: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        q_toks = tokenize_vi_search(query)
        if not q_toks or not self.doc_ids:
            return []

        scored: list[tuple[float, int, str]] = []
        for idx, (cid, ch_id, role, tf, dl) in enumerate(
            zip(self.doc_ids, self.doc_chapters, self.doc_roles, self.doc_tf, self.doc_lens)
        ):
            if allowed_roles is not None and role not in allowed_roles:
                continue
            s = 0.0
            norm_len = self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
            for qt in q_toks:
                freq = tf.get(qt)
                if freq:
                    s += self.idf.get(qt, 0.0) * (freq * (self.k1 + 1.0)) / (freq + norm_len)
            if s > 0.0:
                scored.append((s, ch_id, cid))

        scored.sort(key=lambda x: -x[0])
        if chapter_cap is None or chapter_cap <= 0:
            return [(cid, round(sc, 4)) for sc, _, cid in scored[:top_k]]

        picked: list[tuple[str, float]] = []
        per_chap: dict[int, int] = defaultdict(int)
        for sc, ch_id, cid in scored:
            if per_chap[ch_id] >= chapter_cap:
                continue
            per_chap[ch_id] += 1
            picked.append((cid, round(sc, 4)))
            if len(picked) >= top_k:
                break
        return picked

    def to_dict(self) -> dict[str, Any]:
        return {
            "k1": self.k1,
            "b": self.b,
            "avgdl": self.avgdl,
            "doc_ids": self.doc_ids,
            "doc_chapters": self.doc_chapters,
            "doc_roles": self.doc_roles,
            "doc_lens": self.doc_lens,
            "doc_tf": self.doc_tf,
            "idf": self.idf,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VietnameseBM25Index":
        return cls(
            doc_ids=data["doc_ids"],
            doc_chapters=data["doc_chapters"],
            doc_roles=data["doc_roles"],
            doc_tf=data["doc_tf"],
            doc_lens=data["doc_lens"],
            idf=data["idf"],
            avgdl=data["avgdl"],
            k1=data.get("k1", 1.5),
            b=data.get("b", 0.75),
        )


class HybridRetriever:
    """Combines Contextual BM25 with an optional dense embedding reranker."""

    def __init__(
        self,
        bm25: VietnameseBM25Index,
        chunks: list[IndexedChunk],
        dense_scorer: Callable[[str, list[str]], list[float]] | None = None,
    ) -> None:
        self.bm25 = bm25
        self.chunks_by_id = {c.chunk_id: c for c in chunks}
        self.dense_scorer = dense_scorer

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 24,
        chapter_cap: int | None = None,
        allowed_roles: set[str] | None = None,
    ) -> list[tuple[IndexedChunk, float]]:
        candidates = self.bm25.search(
            query,
            top_k=max(top_k * 2, 32),
            chapter_cap=None,
            allowed_roles=allowed_roles,
        )
        if not candidates:
            return []

        max_bm25 = max(sc for _, sc in candidates) or 1.0
        combined: list[tuple[float, IndexedChunk]] = []
        if self.dense_scorer is not None:
            texts = [f"{self.chunks_by_id[cid].contextual_header}\n{self.chunks_by_id[cid].text}" for cid, _ in candidates]
            dense_scores = self.dense_scorer(query, texts)
            for (cid, b_sc), d_sc in zip(candidates, dense_scores):
                score = 0.55 * (b_sc / max_bm25) + 0.45 * max(0.0, float(d_sc))
                combined.append((score, self.chunks_by_id[cid]))
            combined.sort(key=lambda x: -x[0])
        else:
            combined = [(b_sc / max_bm25, self.chunks_by_id[cid]) for cid, b_sc in candidates]

        if chapter_cap is None or chapter_cap <= 0:
            return [(ch, round(sc, 4)) for sc, ch in combined[:top_k]]

        picked: list[tuple[IndexedChunk, float]] = []
        per_chap: dict[int, int] = defaultdict(int)
        for sc, ch in combined:
            if per_chap[ch.chapter_id] >= chapter_cap:
                continue
            per_chap[ch.chapter_id] += 1
            picked.append((ch, round(sc, 4)))
            if len(picked) >= top_k:
                break
        return picked
