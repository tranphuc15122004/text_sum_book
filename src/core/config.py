"""Runtime configuration for BookSum v3.7 (B200 vLLM production vs T4 local dev)."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass(slots=True)
class BookSumV3Config:
    """Dual-environment settings shared across BookIndex, Mode 1–4 engines, and API."""

    think_server: str = "http://localhost:8180"
    think_model: str = "summ-8b"
    agent_server: str | None = None
    agent_model: str | None = None
    api_key: str = "EMPTY"

    max_model_len: int = 32_000
    max_concurrency: int = 8
    fast_path_max_tokens: int = 15_000
    chunk_max_words: int = 2200
    max_output_tokens: int = 3072
    enable_thinking: bool = True
    temperature: float = 0.0
    timeout_seconds: float = 300.0
    detokenize: bool = True
    verify_conclusion: bool = True

    bge_model_path: str | None = None
    ocr_executable: str | None = None
    index_cache_dir: Path = field(default_factory=lambda: Path("data/book_index"))

    # Selective System One Decider integration (Mode 2 >= 32K final check & Mode 4 grounding gate).
    # Leave `decider_url=None` for offline/T4/unconfigured environments; calls degrade gracefully to None.
    decider_url: str | None = None
    decider_api_key: str | None = None
    decider_timeout: float = 10.0
    decider_faithful_threshold: float = 0.5
    decider_mode2_min_tokens: int = 32_000
    decider_mode4_enabled: bool = True

    # Mode 4 relevance cap (slashes per-query LLM calls from 16 -> 8).
    mode4_rel_top_k: int = 8

    # BookSum v3.7 runtime & ablation flags
    dense_mode: Literal["off", "rescue", "rrf"] = "rescue"
    dense_max_pool: int = 256
    decider_mode: Literal["off", "selective"] = "selective"
    decider_max_sentences: int = 120
    entity_guard_mode: Literal["off", "hint_only", "strict_exact"] = "strict_exact"
    http_max_retries: int = 3
    http_backoff_base_s: float = 0.75
    send_vllm_top_k: bool = True
    ocr_per_page_min_chars: int = 30
    cache_version: str = "v3.7"
    max_upload_bytes: int = 50 * 1024 * 1024

    # Per-stage Think Ablation / Adaptive Thinking Policy
    think_policy: str = "baseline"
    think_stage_overrides: dict[str, str] = field(default_factory=dict)
    lite_think_max_tokens: int = 160

    @classmethod
    def from_yaml(cls, path: Path | str) -> "BookSumV3Config":
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if "index_cache_dir" in raw and raw["index_cache_dir"] is not None:
            raw["index_cache_dir"] = Path(raw["index_cache_dir"])
        valid_fields = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)
