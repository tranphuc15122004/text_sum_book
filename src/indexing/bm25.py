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
        # Inverted posting list: term -> [(doc_idx, tf), ...] for O(|postings|) search
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for idx, tf in enumerate(self.doc_tf):
            for term, freq in tf.items():
                if freq:
                    postings[term].append((idx, freq))
        self._postings: dict[str, list[tuple[int, int]]] = dict(postings)
        self._norm_lens: list[float] = [
            self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl)) for dl in self.doc_lens
        ]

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

        scores_by_idx: dict[int, float] = defaultdict(float)
        kp1 = self.k1 + 1.0
        for qt in q_toks:
            posting = self._postings.get(qt)
            if not posting:
                continue
            idf_q = self.idf.get(qt, 0.0)
            for idx, freq in posting:
                if allowed_roles is not None and self.doc_roles[idx] not in allowed_roles:
                    continue
                scores_by_idx[idx] += idf_q * (freq * kp1) / (freq + self._norm_lens[idx])

        scored: list[tuple[float, int, str]] = [
            (s, self.doc_chapters[idx], self.doc_ids[idx])
            for idx, s in scores_by_idx.items()
            if s > 0.0
        ]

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
    """Two-stage Vietnamese retriever combining Contextual BM25 with optional Dense rescue/RRF."""

    def __init__(
        self,
        bm25: VietnameseBM25Index,
        chunks: list[IndexedChunk],
        dense_scorer: Callable[[str, list[str]], list[float]] | None = None,
        rrf_k: int = 60,
        dense_mode: str = "rescue",
        dense_max_pool: int = 256,
    ) -> None:
        self.bm25 = bm25
        self.chunks_by_id = {c.chunk_id: c for c in chunks}
        self.ordered_chunks = list(chunks)
        self.dense_scorer = dense_scorer
        self.rrf_k = max(1, rrf_k)
        self.dense_mode = (dense_mode or "rescue").strip().lower()
        self.dense_max_pool = max(32, int(dense_max_pool))

    def _stratified_pool(self, eligible_ids: list[str], priority_ids: list[str]) -> list[str]:
        """Always keep BM25 priority IDs plus stratified Head/Mid/Tail coverage (no blind first-120 cap)."""
        cap = max(self.dense_max_pool, len(priority_ids))
        if len(eligible_ids) <= cap:
            return list(dict.fromkeys(priority_ids + eligible_ids))
        picked = list(dict.fromkeys(priority_ids))
        seen = set(picked)
        remaining = [cid for cid in eligible_ids if cid not in seen]
        slots = max(0, cap - len(picked))
        if slots > 0 and remaining:
            step = len(remaining) / slots
            for i in range(slots):
                picked.append(remaining[min(len(remaining) - 1, int(i * step))])
        return list(dict.fromkeys(picked))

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
        max_bm25 = max((sc for _, sc in candidates), default=1.0) or 1.0
        combined: list[tuple[float, IndexedChunk]] = []

        use_dense = self.dense_scorer is not None and self.dense_mode != "off"
        if use_dense:
            eligible_ids = [
                ch.chunk_id
                for ch in self.ordered_chunks
                if allowed_roles is None or ch.section_role in allowed_roles
            ]
            priority_ids = [cid for cid, _ in candidates]
            if not eligible_ids:
                return []

            if self.dense_mode == "rescue":
                # Keep BM25 as high-precision backbone; invoke dense only when lexical recall is sparse/weak.
                need_rescue = len(candidates) < min(top_k, 4) or (
                    len(candidates) >= 2 and candidates[0][1] < 2.5
                )
                if not need_rescue:
                    combined = [(b_sc / max_bm25, self.chunks_by_id[cid]) for cid, b_sc in candidates]
                else:
                    pool_ids = self._stratified_pool(eligible_ids, priority_ids)
                    texts = [
                        f"{self.chunks_by_id[cid].contextual_header}\n{self.chunks_by_id[cid].text}"
                        for cid in pool_ids
                    ]
                    dense_scores = self.dense_scorer(query, texts)
                    dense_ranked = sorted(
                        zip(pool_ids, (max(0.0, float(d)) for d in dense_scores)),
                        key=lambda x: -x[1],
                    )
                    # Preserve strong lexical matches at top, append unique semantic rescues after them.
                    bm25_seen = {cid for cid, _ in candidates}
                    combined = [(1.0 + 0.5 * (sc / max_bm25), self.chunks_by_id[cid]) for cid, sc in candidates]
                    for cid, d_sc in dense_ranked:
                        if cid not in bm25_seen and d_sc > 0.0:
                            combined.append((round(d_sc, 4), self.chunks_by_id[cid]))
                            if len(combined) >= max(top_k * 2, 32):
                                break
            else:
                # Explicit RRF mode (for ablation comparison on B200)
                bm25_rank = {cid: r for r, (cid, _) in enumerate(candidates, 1)}
                bm25_norm = {cid: (sc / max_bm25) for cid, sc in candidates}
                pool_ids = self._stratified_pool(eligible_ids, priority_ids)
                texts = [
                    f"{self.chunks_by_id[cid].contextual_header}\n{self.chunks_by_id[cid].text}"
                    for cid in pool_ids
                ]
                dense_scores = self.dense_scorer(query, texts)
                dense_ranked = sorted(
                    zip(pool_ids, (max(0.0, float(d)) for d in dense_scores)),
                    key=lambda x: -x[1],
                )
                dense_rank = {cid: r for r, (cid, _) in enumerate(dense_ranked, 1)}
                dense_val = dict(dense_ranked)
                for cid in pool_ids:
                    rrf = 0.0
                    if cid in bm25_rank:
                        rrf += 0.65 / (self.rrf_k + bm25_rank[cid])
                    if cid in dense_rank and dense_val.get(cid, 0.0) > 0.0:
                        rrf += 0.35 / (self.rrf_k + dense_rank[cid])
                    if rrf <= 0.0:
                        continue
                    tie = 0.0001 * (bm25_norm.get(cid, 0.0) + dense_val.get(cid, 0.0))
                    combined.append((rrf + tie, self.chunks_by_id[cid]))
                combined.sort(key=lambda x: -x[0])
        else:
            if not candidates:
                return []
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


def diversify_by_token_coverage(chunks: list[IndexedChunk], top_k: int) -> list[IndexedChunk]:
    """Lightweight O(k*n) greedy token-coverage diversification (avoids O(n^2) sentence graphs)."""
    if len(chunks) <= top_k or top_k <= 0:
        return chunks[: max(0, top_k)]
    tok_sets = [set(tokenize_vi_search(ch.text)[:160]) for ch in chunks]
    covered: set[str] = set()
    chosen_idx: list[int] = [0]
    covered.update(tok_sets[0])
    remaining = set(range(1, len(chunks)))
    while len(chosen_idx) < top_k and remaining:
        best_i = max(
            remaining,
            key=lambda i: (len(tok_sets[i] - covered) / max(1, len(tok_sets[i])), -i),
        )
        chosen_idx.append(best_i)
        covered.update(tok_sets[best_i])
        remaining.remove(best_i)
    return [chunks[i] for i in chosen_idx]
