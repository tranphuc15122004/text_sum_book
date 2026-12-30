"""Product entry point for BookSum pipelines (legacy v1/v2 `summarize_book` and modular v3.7 `summarize_book_v3`)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.runtime_factory import build_runtime_components
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.indexer import BookIndexer
from src.indexing.store import BookIndexStore
from src.modes.aspect import AspectSummarizer
from src.modes.base import ModeResult
from src.modes.intro import IntroSummarizer
from src.modes.query import QuerySummarizer
from src.modes.sequential import SequentialSummarizer


def summarize_book(*args: Any, **kwargs: Any) -> Any:
    """Backward-compatible facade to the legacy Process/Summary/Finish pipeline."""
    from src.phase3_finish.orchestrator import summarize_book as _legacy_summarize_book

    return _legacy_summarize_book(*args, **kwargs)


def summarize_book_v3(
    source: str | Path,
    *,
    mode: str = "sequential",
    config: BookSumV3Config | None = None,
    client: DualProtocolVLLMClient | None = None,
    store: BookIndexStore | None = None,
    target_words: int | None = None,
    custom_request: str | None = None,
    custom_aspects: list[str] | None = None,
    query: str | None = None,
    spoiler_keywords: list[str] | None = None,
    dense_scorer: Callable[[str, list[str]], list[float]] | None = None,
    decider: BookSumDecider | None = None,
    ocr_adapter: Any | None = None,
    use_agent: bool | None = None,
    is_raw_text: bool = False,
    book_id: str | None = None,
    title: str | None = None,
) -> ModeResult:
    """Modular BookSum v3.7 entrypoint supporting all 4 product modes (`intro`, `sequential`, `aspect`, `query`)."""
    cfg = config or BookSumV3Config()
    vllm = client or DualProtocolVLLMClient(cfg)
    idx_store = store or BookIndexStore(cfg.index_cache_dir)
    comps = build_runtime_components(
        cfg,
        ocr_override=ocr_adapter,
        decider_override=decider,
        dense_override=dense_scorer,
    )
    indexer = BookIndexer(
        chunk_max_words=cfg.chunk_max_words,
        ocr_adapter=comps.ocr_adapter,
        ocr_per_page_min_chars=cfg.ocr_per_page_min_chars,
    )

    normalized_mode = (mode or "sequential").strip().lower()
    if normalized_mode not in ("sequential", "generic_seq", "intro", "aspect", "aspect_auto", "aspect_custom", "query"):
        raise ValueError(f"Unsupported BookSum v3 mode: {mode!r}")

    book_index, bm25_index, cache_hit = idx_store.load_or_build(
        source,
        book_id=book_id,
        title=title,
        indexer=indexer,
        is_raw_text=is_raw_text,
    )

    if normalized_mode in ("sequential", "generic_seq"):
        resolved_target = 250 if (normalized_mode == "generic_seq" and target_words is None) else target_words
        return SequentialSummarizer(vllm, cfg, store=idx_store, decider=comps.decider).summarize(
            book_index,
            target_words=resolved_target,
            custom_request=custom_request,
            index_cache_hit=cache_hit,
        )

    if normalized_mode == "intro":
        return IntroSummarizer(vllm, cfg, store=idx_store, decider=comps.decider).summarize(
            book_index,
            target_words=target_words or 210,
            spoiler_keywords=spoiler_keywords,
            index_cache_hit=cache_hit,
        )

    if normalized_mode in ("aspect", "aspect_auto", "aspect_custom"):
        aspects = custom_aspects if normalized_mode != "aspect_auto" else None
        return AspectSummarizer(
            vllm,
            cfg,
            store=idx_store,
            dense_scorer=comps.dense_scorer,
            decider=comps.decider,
        ).summarize(
            book_index,
            bm25_index,
            custom_aspects=aspects,
            target_words=target_words,
            index_cache_hit=cache_hit,
        )

    resolved_query = (query or custom_request or "").strip()
    return QuerySummarizer(
        vllm,
        cfg,
        store=idx_store,
        dense_scorer=comps.dense_scorer,
        decider=comps.decider,
    ).summarize(
        book_index,
        bm25_index,
        query=resolved_query,
        use_agent=use_agent,
        target_words=target_words or 350,
        index_cache_hit=cache_hit,
    )


__all__ = ["summarize_book", "summarize_book_v3"]
