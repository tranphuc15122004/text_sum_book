"""Unified runtime component factory for BookSum v3.7.

Single source of truth for constructing OCR adapter, System One Decider, and optional
BGE-M3 dense scorer across `pipeline.py`, `src/api/worker.py`, and `run_eval.py`.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider

logger = logging.getLogger(__name__)

DenseScorer = Callable[[str, list[str]], list[float]]

_DENSE_CACHE_LOCK = threading.Lock()
_DENSE_CACHE: dict[str, DenseScorer] = {}


@dataclass(slots=True)
class RuntimeComponents:
    """Resolved optional runtime adapters wired consistently into BookSum v3.7."""

    ocr_adapter: Any | None = None
    decider: BookSumDecider | None = None
    dense_scorer: DenseScorer | None = None


def build_ocr_adapter(config: BookSumV3Config) -> Any | None:
    """Build `MarkerCLIAdapter` when `config.ocr_executable` is configured."""
    if not config.ocr_executable:
        return None
    from src.phase1_process.ingestion import MarkerCLIAdapter

    return MarkerCLIAdapter(executable=config.ocr_executable)


def build_decider(config: BookSumV3Config) -> BookSumDecider | None:
    """Build `BookSumDecider` when enabled and `decider_url` is configured."""
    if config.decider_mode == "off" or not config.decider_url:
        return None
    return BookSumDecider(
        url=config.decider_url,
        api_key=config.decider_api_key,
        timeout=config.decider_timeout,
    )


def build_dense_scorer(config: BookSumV3Config) -> DenseScorer | None:
    """Lazily build a thread-safe BGE-M3 cosine scorer when configured and available."""
    if config.dense_mode == "off" or not config.bge_model_path:
        return None
    model_path = str(config.bge_model_path).strip()
    if not model_path or not Path(model_path).exists():
        logger.warning("BGE model path not found (%s); falling back to BM25-only retrieval.", model_path)
        return None

    with _DENSE_CACHE_LOCK:
        cached = _DENSE_CACHE.get(model_path)
        if cached is not None:
            return cached

    try:
        import torch  # type: ignore
        from transformers import AutoModel, AutoTokenizer  # type: ignore
    except ImportError as exc:
        logger.warning("torch/transformers unavailable (%s); falling back to BM25-only retrieval.", exc)
        return None

    try:
        device = os.environ.get("BOOKSUM_BGE_DEVICE", "").strip() or ("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModel.from_pretrained(model_path, local_files_only=True)
        model.to(device)
        model.eval()
    except Exception as exc:
        logger.warning("Failed to load dense model %s (%s); falling back to BM25-only retrieval.", model_path, exc)
        return None

    infer_lock = threading.Lock()
    emb_cache: OrderedDict[str, Any] = OrderedDict()
    max_emb_cache = 16384
    cache_stats = {"hits": 0, "misses": 0}

    def _split_dense_windows(text: str, win_chars: int = 1500, stride_chars: int = 1200, max_windows: int = 6) -> list[str]:
        """Split long chunks into overlapping windows fitting BGE-M3's 512-token limit (no 80% blind spot)."""
        s = (text or "").strip()
        if not s:
            return [""]
        if len(s) <= 1600:
            return [s]
        windows: list[str] = []
        n = len(s)
        pos = 0
        while pos < n and len(windows) < max_windows:
            end = min(n, pos + win_chars)
            if end < n:
                # Snap cleanly to a sentence or whitespace boundary in the last 250 chars
                cut = max(s.rfind(". ", pos + win_chars // 2, end), s.rfind("\n", pos + win_chars // 2, end))
                if cut <= pos:
                    cut = s.rfind(" ", pos + win_chars // 2, end)
                if cut > pos:
                    end = cut + 1
            win = s[pos:end].strip()
            if win:
                windows.append(win)
            if end >= n:
                break
            next_pos = max(pos + 200, end - (win_chars - stride_chars))
            if next_pos < n:
                sp = s.find(" ", next_pos, min(n, next_pos + 60))
                if sp != -1:
                    next_pos = sp + 1
            pos = next_pos
        # Ensure tail coverage when a huge chunk exceeded max_windows * stride
        if pos < n and len(windows) >= max_windows:
            tail = s[-win_chars:].strip()
            if tail and tail != windows[-1]:
                windows[-1] = tail
        return windows or [s[:win_chars]]

    def _encode(texts: list[str], batch_size: int = 16) -> Any:
        embs = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:1600] for t in texts[i : i + batch_size]]
            inputs = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            with torch.no_grad():
                out = model(**inputs)
                pooled = out.last_hidden_state[:, 0]
                normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
                embs.append(normed.detach().to(dtype=torch.float16).cpu())
        return torch.cat(embs, dim=0) if embs else torch.empty((0, 1), dtype=torch.float16)

    def _encode_cached(texts: list[str], batch_size: int = 16) -> Any:
        keys = [hashlib.sha1(t[:1600].encode("utf-8", errors="replace")).hexdigest() for t in texts]
        missing_idx: list[int] = []
        missing_texts: list[str] = []
        for i, k in enumerate(keys):
            if k in emb_cache:
                emb_cache.move_to_end(k)
                cache_stats["hits"] += 1
            else:
                missing_idx.append(i)
                missing_texts.append(texts[i])
                cache_stats["misses"] += 1
        if missing_texts:
            # Deduplicate identical missing strings within the same call
            uniq_map: dict[str, int] = {}
            uniq_texts: list[str] = []
            uniq_keys: list[str] = []
            for idx_m, t_m in zip(missing_idx, missing_texts):
                km = keys[idx_m]
                if km not in uniq_map:
                    uniq_map[km] = len(uniq_texts)
                    uniq_texts.append(t_m)
                    uniq_keys.append(km)
            new_embs = _encode(uniq_texts, batch_size=batch_size)
            for km, row_i in zip(uniq_keys, range(new_embs.shape[0])):
                emb_cache[km] = new_embs[row_i].clone()
                emb_cache.move_to_end(km)
                while len(emb_cache) > max_emb_cache:
                    emb_cache.popitem(last=False)
        return torch.stack([emb_cache[k] for k in keys], dim=0).float()

    def _score(query: str, texts: list[str]) -> list[float]:
        if not query or not texts:
            return []
        flat_windows: list[str] = []
        doc_ranges: list[tuple[int, int]] = []
        for t in texts:
            ws = _split_dense_windows(t)
            st = len(flat_windows)
            flat_windows.extend(ws)
            doc_ranges.append((st, len(flat_windows)))
        with infer_lock:
            q_emb = _encode([query], batch_size=1).float()
            w_emb = _encode_cached(flat_windows, batch_size=16)
            sims = torch.matmul(w_emb, q_emb.T).squeeze(-1)
            sim_list = [float(sims.item())] if sims.ndim == 0 else [float(v) for v in sims.tolist()]
        out_scores: list[float] = []
        for st, ed in doc_ranges:
            if ed <= st:
                out_scores.append(0.0)
            else:
                out_scores.append(max(0.0, max(sim_list[st:ed])))
        return out_scores

    def _embed(texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        with infer_lock:
            embs = _encode_cached([t[:1600] for t in texts], batch_size=16)
            return embs.tolist()

    _score.cache_stats = cache_stats  # type: ignore[attr-defined]
    _score.embed = _embed  # type: ignore[attr-defined]

    with _DENSE_CACHE_LOCK:
        _DENSE_CACHE[model_path] = _score
    return _score


def build_runtime_components(
    config: BookSumV3Config,
    *,
    ocr_override: Any | None = None,
    decider_override: BookSumDecider | None = None,
    dense_override: DenseScorer | None = None,
) -> RuntimeComponents:
    """Construct all optional runtime adapters consistently from config + optional overrides."""
    ocr = ocr_override if ocr_override is not None else build_ocr_adapter(config)
    decider = decider_override if decider_override is not None else build_decider(config)
    dense = dense_override if dense_override is not None else build_dense_scorer(config)
    return RuntimeComponents(ocr_adapter=ocr, decider=decider, dense_scorer=dense)
