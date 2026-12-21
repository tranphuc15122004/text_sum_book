"""Unified runtime component factory for BookSum v3.7.

Single source of truth for constructing OCR adapter, System One Decider, and optional
BGE-M3 dense scorer across `pipeline.py`, `src/api/worker.py`, and `run_eval.py`.
"""
from __future__ import annotations

import logging
import threading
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
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        model = AutoModel.from_pretrained(model_path, local_files_only=True)
        model.to(device)
        model.eval()
    except Exception as exc:
        logger.warning("Failed to load dense model %s (%s); falling back to BM25-only retrieval.", model_path, exc)
        return None

    infer_lock = threading.Lock()

    def _encode(texts: list[str], batch_size: int = 16) -> Any:
        embs = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:2000] for t in texts[i : i + batch_size]]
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
                embs.append(normed.detach().cpu())
        return torch.cat(embs, dim=0) if embs else torch.empty((0, 1))

    def _score(query: str, texts: list[str]) -> list[float]:
        if not query or not texts:
            return []
        with infer_lock:
            q_emb = _encode([query], batch_size=1)
            d_emb = _encode(texts, batch_size=16)
            sims = torch.matmul(d_emb, q_emb.T).squeeze(-1)
            if sims.ndim == 0:
                return [max(0.0, float(sims.item()))]
            return [max(0.0, float(v)) for v in sims.tolist()]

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
