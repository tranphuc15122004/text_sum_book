from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_QWEN3_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"


@dataclass(frozen=True, slots=True)
class Settings:
    jobs_dir: Path = Path("jobs")
    offline: bool = False
    model_name: str = "Qwen/Qwen3-4B"
    model_revision: str = DEFAULT_QWEN3_REVISION
    tokenizer_name: str = "Qwen/Qwen3-4B"
    tokenizer_revision: str = DEFAULT_QWEN3_REVISION
    local_files_only: bool = False
    vllm_base_url: str = "http://127.0.0.1:8000/v1"
    vllm_api_key: str = "EMPTY"
    vllm_timeout_seconds: float = 60.0
    vllm_max_retries: int = 1
    profile_max_prompt_tokens: int = 2048
    profile_max_output_tokens: int = 512
    max_model_len: int = 8192
    target_chunk_tokens: int = 1536
    max_output_tokens: int = 512
    checker_max_output_tokens: int | None = None
    max_output_words: int = 6000
    pyramid_plan_version: int = 1
    pyramid_context_profile_path: Path | None = None
    ocr_backend: str | None = None
    ocr_executable: str = "marker_single"
    ocr_timeout_seconds: float = 1200.0
    pdf_min_page_chars: int = 10
    pdf_broken_glyph_ratio: float = 0.08
    request_extra: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.pyramid_plan_version not in {1, 2}:
            raise ValueError("pyramid_plan_version must be 1 or 2")
        if self.target_chunk_tokens < 1:
            raise ValueError("target_chunk_tokens must be positive")
        if self.max_model_len <= self.max_output_tokens:
            raise ValueError("max_model_len must exceed max_output_tokens")
        if self.max_output_tokens < 1 or self.max_output_words < 1:
            raise ValueError("output token and word limits must be positive")
        if self.checker_max_output_tokens is not None:
            if self.checker_max_output_tokens < 1:
                raise ValueError("checker_max_output_tokens must be positive")
            if self.max_model_len <= self.checker_max_output_tokens:
                raise ValueError("max_model_len must exceed checker_max_output_tokens")
        if self.profile_max_prompt_tokens < 1 or self.profile_max_output_tokens < 1:
            raise ValueError("profiling token limits must be positive")
        if self.vllm_max_retries < 0:
            raise ValueError("vllm_max_retries cannot be negative")
        if self.vllm_timeout_seconds <= 0 or self.ocr_timeout_seconds <= 0:
            raise ValueError("backend timeouts must be positive")
        if self.pdf_min_page_chars < 0 or not 0 <= self.pdf_broken_glyph_ratio <= 1:
            raise ValueError("PDF text quality thresholds are invalid")

