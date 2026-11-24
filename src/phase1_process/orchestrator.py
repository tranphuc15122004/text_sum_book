"""End-to-end orchestration for the Process phase."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - used on platforms without POSIX locks
    fcntl = None  # type: ignore[assignment]

from src.config.settings import Settings
from src.llm.token_budget import HuggingFaceTokenCounter, TokenBudget, TokenBudgetError
from src.llm.pyramid_prompts import PyramidPromptBuilder
from src.llm.vllm_client import LLMError, SharedVLLMClient
from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import (
    AdaptivePyramidPlan,
    BookCategory,
    ChapterManifest,
    ModelContextProfile,
    Phase1Result,
    ProcessInput,
    StatusCode,
    SummaryMode,
    TaskConstitution,
    PyramidPlan,
)
from src.phase1_process.chunker import SmallContextL0Chunker
from src.phase1_process.cleaner import DeterministicCleaner, WORD_PATTERN
from src.phase1_process.constraint_compiler import ConstraintAndCheckerCompiler, LengthBudgetError
from src.phase1_process.ingestion import IngestionError, IngestionRouter, MarkerCLIAdapter, OCRAdapter
from src.phase1_process.profiler import HybridCategoryProfiler
from src.phase1_process.pyramid_planner import AdaptivePyramidPlanner
from src.phase1_process.structure import TwoTierStructureExtractor


SAFE_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
ALPHA_CHARACTER = re.compile(r"[^\W\d_]", re.UNICODE)
_THREAD_LOCKS: dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


@dataclass(slots=True)
class _EarlyExit(Exception):
    status: StatusCode
    message: str


def process_document(
    request: ProcessInput,
    *,
    settings: Settings,
    ocr_adapter: OCRAdapter | None = None,
    token_counter: HuggingFaceTokenCounter | None = None,
    llm_client: SharedVLLMClient | None = None,
) -> Phase1Result:
    """Create a complete, readable Process handoff in ``jobs/{job_id}``.

    Completed requests are idempotent for the same request, input bytes, and
    model/tokenizer configuration. Reusing a job id for different input is
    rejected so an existing handoff is never silently replaced.
    """
    if not _valid_job_id(request.job_id):
        return Phase1Result(
            job_id=request.job_id,
            success=False,
            early_status_code=StatusCode.FILE_OR_OCR_ERROR,
            error_message="job_id must contain only letters, digits, '.', '_' or '-' and cannot start with punctuation.",
        )

    try:
        jobs_dir = settings.jobs_dir.expanduser().resolve()
        jobs_dir.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        return Phase1Result(
            job_id=request.job_id,
            success=False,
            early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
            error_message=f"Could not prepare the jobs directory: {error}",
        )

    final_dir = jobs_dir / request.job_id
    fingerprint = _input_fingerprint(request, settings)
    lock_path = jobs_dir / f".{request.job_id}.lock"

    with _job_lock(lock_path):
        existing = _read_existing_job(final_dir)
        if existing is not None:
            existing_fingerprint = str(existing.get("input_fingerprint", ""))
            run_state = existing.get("run_state")
            if existing_fingerprint != fingerprint:
                return Phase1Result(
                    job_id=request.job_id,
                    success=False,
                    early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                    error_message="This job_id already belongs to a different request or processing configuration.",
                    job_dir=final_dir,
                )
            if run_state == "completed":
                return _recover_completed_result(final_dir, request.job_id, existing)
            if run_state != "failed":
                return Phase1Result(
                    job_id=request.job_id,
                    success=False,
                    early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                    error_message="The existing job directory has an unknown run state and was left untouched.",
                    job_dir=final_dir,
                )
        elif final_dir.exists() or final_dir.is_symlink():
            return Phase1Result(
                job_id=request.job_id,
                success=False,
                early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                error_message="The existing job path is not a valid Process handoff and was left untouched.",
                job_dir=final_dir,
            )

        try:
            stage_dir = Path(tempfile.mkdtemp(prefix=f".{request.job_id}.stage-", dir=jobs_dir))
        except OSError as error:
            return Phase1Result(
                job_id=request.job_id,
                success=False,
                early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                error_message=f"Could not create a staging directory for Process: {error}",
                job_dir=final_dir if final_dir.exists() else None,
            )
        memory = StaticMemoryManager()
        try:
            result = _run_pipeline(
                request,
                settings=settings,
                stage_dir=stage_dir,
                final_dir=final_dir,
                fingerprint=fingerprint,
                memory=memory,
                ocr_adapter=ocr_adapter,
                token_counter=token_counter,
                llm_client=llm_client,
            )
        except _EarlyExit as error:
            try:
                memory.persist_failure(
                    stage_dir,
                    job_id=request.job_id,
                    fingerprint=fingerprint,
                    status_code=int(error.status),
                    error=error.message,
                )
                _publish_stage(stage_dir, final_dir)
            except Exception as publish_error:
                shutil.rmtree(stage_dir, ignore_errors=True)
                return Phase1Result(
                    job_id=request.job_id,
                    success=False,
                    early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                    error_message=f"Could not save the failed Process job: {publish_error}",
                    job_dir=final_dir if final_dir.exists() else None,
                )
            return Phase1Result(
                job_id=request.job_id,
                success=False,
                early_status_code=error.status,
                error_message=error.message,
                job_dir=final_dir,
            )
        except IngestionError as error:
            return _persist_failure(
                request,
                stage_dir,
                final_dir,
                fingerprint,
                memory,
                StatusCode.FILE_OR_OCR_ERROR,
                str(error),
            )
        except LengthBudgetError as error:
            return _persist_failure(
                request,
                stage_dir,
                final_dir,
                fingerprint,
                memory,
                StatusCode.LENGTH_ERROR,
                str(error),
            )
        except (LLMError, TokenBudgetError) as error:
            return _persist_failure(
                request,
                stage_dir,
                final_dir,
                fingerprint,
                memory,
                StatusCode.SYSTEM_OR_MODEL_ERROR,
                str(error),
            )
        except Exception as error:  # keep a failed job inspectable for unexpected pipeline errors
            return _persist_failure(
                request,
                stage_dir,
                final_dir,
                fingerprint,
                memory,
                StatusCode.SYSTEM_OR_MODEL_ERROR,
                f"{type(error).__name__}: {error}",
            )

        try:
            _publish_stage(stage_dir, final_dir)
        except OSError as error:
            shutil.rmtree(stage_dir, ignore_errors=True)
            return Phase1Result(
                job_id=request.job_id,
                success=False,
                early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                error_message=f"Could not publish the completed Process handoff: {error}",
                job_dir=final_dir if final_dir.exists() else None,
            )
        return result


def _run_pipeline(
    request: ProcessInput,
    *,
    settings: Settings,
    stage_dir: Path,
    final_dir: Path,
    fingerprint: str,
    memory: StaticMemoryManager,
    ocr_adapter: OCRAdapter | None,
    token_counter: HuggingFaceTokenCounter | None,
    llm_client: SharedVLLMClient | None,
) -> Phase1Result:
    context_profile = _load_context_profile(settings)
    if context_profile is not None:
        _validate_context_profile_identity(context_profile, settings)
    if ocr_adapter is None and settings.ocr_backend in {"marker", "local_cli"}:
        ocr_adapter = MarkerCLIAdapter(
            settings.ocr_executable,
            timeout_seconds=settings.ocr_timeout_seconds,
        )

    try:
        raw_document = IngestionRouter(settings, ocr_adapter).read(request.file_path)
    except OSError as error:
        raise IngestionError(f"Could not read input file: {error}") from error
    cleaned_content, word_count, warnings = DeterministicCleaner().clean(raw_document)
    alpha_words = sum(bool(ALPHA_CHARACTER.search(word)) for word in WORD_PATTERN.findall(cleaned_content))
    alpha_ratio = alpha_words / max(1, word_count)

    if word_count == 0 or word_count < request.min_input_words or alpha_ratio < 0.30:
        raise _EarlyExit(
            StatusCode.UNSUMMARIZABLE,
            f"The cleaned document is not summarizable ({word_count} words, {alpha_ratio:.1%} alphabetic words).",
        )
    if word_count > request.max_input_words:
        raise _EarlyExit(
            StatusCode.LENGTH_ERROR,
            f"The cleaned document has {word_count} words, above the configured limit of {request.max_input_words}.",
        )

    profiler = HybridCategoryProfiler()
    chapters = TwoTierStructureExtractor().extract(
        cleaned_content,
        outline=raw_document.outline,
        printed_toc=raw_document.printed_toc,
    )
    if any(chapter.inferred for chapter in chapters):
        warnings.append("inferred_sections")

    counter = token_counter or HuggingFaceTokenCounter.from_settings(settings)
    if context_profile is not None:
        _validate_context_profile(context_profile, settings, counter)
        context_profile = _limit_context_profile(context_profile, settings)
    category, glossary_seed, user_requirements, tone_profile = _profile_document(
        request,
        cleaned_content,
        settings=settings,
        profiler=profiler,
        counter=counter,
        llm_client=llm_client,
        warnings=warnings,
    )
    active_max_model_len = settings.max_model_len
    active_max_output_tokens = settings.max_output_tokens
    if context_profile is not None:
        extract_budget = context_profile.task_budgets["extract"]
        active_max_output_tokens = extract_budget.max_new_tokens
        active_max_model_len = extract_budget.max_input_tokens + active_max_output_tokens
    token_budget = TokenBudget(
        counter,
        target_body_tokens=settings.target_chunk_tokens,
        max_model_len=active_max_model_len,
        max_output_tokens=active_max_output_tokens,
    )
    compiler = ConstraintAndCheckerCompiler()
    constitution = compiler.compile(
        request,
        category,
        chapters,
        total_l0_chunks=0,
        total_clean_words=word_count,
        max_output_words=settings.max_output_words,
        warnings=warnings,
        user_requirements=user_requirements,
        tone_profile=tone_profile,
    )
    token_budget.require_mandatory_prompt_fits(constitution)

    planner = AdaptivePyramidPlanner(counter) if context_profile is not None else None
    chunk_targets: dict[int, int] = {}
    chunk_target_reasons: dict[int, str] = {}
    if planner is not None and context_profile is not None:
        chunk_targets, chunk_target_reasons = planner.chunk_targets(
            chapters,
            constitution,
            context_profile,
            base_target_tokens=settings.target_chunk_tokens,
        )
    chunks = SmallContextL0Chunker(
        token_budget,
        target_body_tokens_by_chapter=chunk_targets,
    ).chunk(chapters, constitution, job_dir=stage_dir)
    chunk_warnings = [warning for chunk in chunks for warning in chunk.metadata.warnings]
    warnings.extend(chunk_warnings)
    constitution = compiler.compile(
        request,
        category,
        chapters,
        total_l0_chunks=len(chunks),
        total_clean_words=word_count,
        max_output_words=settings.max_output_words,
        warnings=warnings,
        user_requirements=user_requirements,
        tone_profile=tone_profile,
    )

    for chunk in chunks:
        if chunk.metadata.l1_prompt_token_count + active_max_output_tokens > active_max_model_len:
            raise TokenBudgetError(
                f"{chunk.metadata.node_id} exceeds the configured model context after reserving output tokens."
            )

    chapter_manifest: ChapterManifest | None = None
    pyramid_plan: PyramidPlan | None = None
    if context_profile is not None and planner is not None:
        pyramid_plan, chapter_manifest = planner.plan(
            chapters,
            chunks,
            constitution,
            context_profile,
            chunk_target_tokens_by_chapter=chunk_targets,
            chunk_target_reasons=chunk_target_reasons,
        )
        max_reduction_level = pyramid_plan.max_intermediate_levels
        route_parts = ["L1"]
        route_parts.extend(f"merge round {level}" for level in range(1, max_reduction_level + 1))
        route_parts.append("L4")
        if request.mode is SummaryMode.SYNTHESIZED_STRUCTURE:
            route_parts.append("L4 sections")
        constitution = constitution.model_copy(
            update={
                "pyramid_plan": AdaptivePyramidPlan(
                    use_l2_chapters=request.mode is SummaryMode.BOOK_STRUCTURE,
                    use_l3_clusters=max_reduction_level >= 2,
                    route_description=(
                        f"adaptive: {' -> '.join(route_parts)}; "
                        f"{max_reduction_level} intermediate level(s), "
                        f"{len(pyramid_plan.output_node_ids) or 1} output target(s)"
                    ),
                )
            }
        )
    memory.persist(
        stage_dir,
        request=request,
        raw_document=raw_document,
        cleaned_content=cleaned_content,
        word_count=word_count,
        chapters=chapters,
        chunks=chunks,
        constitution=constitution,
        glossary_seed=glossary_seed,
        warnings=warnings,
        fingerprint=fingerprint,
        pyramid_plan_version=settings.pyramid_plan_version,
        chapter_manifest=chapter_manifest,
        pyramid_plan=pyramid_plan,
    )
    return Phase1Result(
        job_id=request.job_id,
        success=True,
        job_dir=final_dir,
        total_clean_words=word_count,
        total_chapters=len(chapters),
        total_l0_chunks=len(chunks),
        constitution=constitution,
    )


def _profile_document(
    request: ProcessInput,
    text: str,
    *,
    settings: Settings,
    profiler: HybridCategoryProfiler,
    counter: HuggingFaceTokenCounter,
    llm_client: SharedVLLMClient | None,
    warnings: list[str],
) -> tuple[BookCategory, list[str], list[dict[str, str]] | None, str | None]:
    category = profiler.detect_category(text, request.category_hint)
    glossary = profiler.glossary_seed(text, category)
    if request.category_hint is not BookCategory.AUTO or settings.offline:
        return category, glossary, None, None

    profile_output_tokens = min(settings.profile_max_output_tokens, settings.max_model_len - 1)
    prompt_limit = min(settings.profile_max_prompt_tokens, settings.max_model_len - profile_output_tokens)
    messages = _profile_messages(text, request)
    if counter.count_messages(messages) > prompt_limit:
        for words_per_sample in (300, 200, 100, 50):
            messages = _profile_messages(text, request, words_per_sample=words_per_sample)
            if counter.count_messages(messages) <= prompt_limit:
                break
        else:
            warnings.append("profiling_prompt_over_budget")
            return category, glossary, None, None

    client = llm_client or SharedVLLMClient(
        settings.vllm_base_url,
        settings.model_name,
        api_key=settings.vllm_api_key,
        timeout_seconds=settings.vllm_timeout_seconds,
        max_retries=settings.vllm_max_retries,
    )
    response = client.chat(messages, max_output_tokens=profile_output_tokens)
    profile = profiler.parse_model_profile(response)
    if profile is None:
        warnings.append("profiling_response_parse_fallback")
        return category, glossary, None, None

    raw_category = profile.get("category")
    try:
        model_category = BookCategory(str(raw_category))
    except ValueError:
        model_category = BookCategory.AUTO
    if model_category is not BookCategory.AUTO:
        category = model_category
    model_glossary = profile.get("glossary_seed", profile.get("glossary", []))
    if isinstance(model_glossary, list):
        cleaned = [" ".join(str(item).split())[:200] for item in model_glossary if str(item).strip()]
        if cleaned:
            glossary = list(dict.fromkeys(cleaned))[:12]
    raw_requirements = profile.get("user_requirements")
    extracted_requirements = None
    if isinstance(raw_requirements, list):
        descriptions = []
        for item in raw_requirements:
            description = item.get("desc") if isinstance(item, dict) else item
            if isinstance(description, str) and description.strip():
                descriptions.append(" ".join(description.split())[:1000])
        if descriptions:
            extracted_requirements = [
                {"id": f"REQ_{index:02d}", "desc": description}
                for index, description in enumerate(dict.fromkeys(descriptions), 1)
            ]
    tone_profile = profile.get("tone_profile")
    if not isinstance(tone_profile, str):
        tone_profile = None
    return category, glossary, extracted_requirements, tone_profile


def _load_context_profile(settings: Settings) -> ModelContextProfile | None:
    if settings.pyramid_plan_version == 1:
        return None
    profile_path = settings.pyramid_context_profile_path
    if profile_path is None:
        raise ValueError("pyramid plan v2 requires a context profile path")
    try:
        profile_text = profile_path.expanduser().read_text(encoding="utf-8")
        return ModelContextProfile.model_validate_json(profile_text)
    except OSError as error:
        raise ValueError(f"Could not read the configured context profile: {error}") from error
    except ValueError as error:
        if "context profile" in str(error).casefold():
            raise
        raise ValueError(f"The configured context profile is invalid: {error}") from error


def _validate_context_profile(
    profile: ModelContextProfile,
    settings: Settings,
    counter: HuggingFaceTokenCounter,
) -> None:
    _validate_context_profile_identity(profile, settings)

    tokenizer = getattr(counter, "tokenizer", counter)
    template = getattr(tokenizer, "chat_template", None)
    template_hash = getattr(counter, "chat_template_sha256", None)
    if template is not None:
        template_hash = hashlib.sha256(str(template).encode("utf-8")).hexdigest()
    if not isinstance(template_hash, str):
        raise ValueError("Could not verify the context profile chat template fingerprint")
    if template_hash.casefold() != profile.chat_template_sha256.casefold():
        raise ValueError("Context profile chat template fingerprint does not match the active tokenizer")


def _limit_context_profile(profile: ModelContextProfile, settings: Settings) -> ModelContextProfile:
    endpoint_context_tokens = min(profile.endpoint_context_tokens, settings.max_model_len)
    task_budgets = {}
    for task, budget in profile.task_budgets.items():
        max_new_tokens = min(budget.max_new_tokens, settings.max_output_tokens)
        max_input_tokens = min(
            budget.max_input_tokens,
            endpoint_context_tokens - max_new_tokens,
        )
        if max_input_tokens < 1:
            raise ValueError(f"Runtime model limits leave no prompt budget for the {task} task")
        task_budgets[task] = budget.model_copy(
            update={"max_input_tokens": max_input_tokens, "max_new_tokens": max_new_tokens}
        )
    return profile.model_copy(
        update={
            "endpoint_context_tokens": endpoint_context_tokens,
            "task_budgets": task_budgets,
        }
    )


def _validate_context_profile_identity(profile: ModelContextProfile, settings: Settings) -> None:
    expected_identity = {
        "model_name": settings.model_name,
        "model_revision": settings.model_revision,
        "tokenizer_name": settings.tokenizer_name,
        "tokenizer_revision": settings.tokenizer_revision,
    }
    mismatches = [
        key for key, value in expected_identity.items() if getattr(profile, key) != value
    ]
    if mismatches:
        raise ValueError(f"Context profile does not match configured model/tokenizer: {', '.join(mismatches)}")
    for task in ("extract", "merge", "compose"):
        if task not in profile.task_budgets:
            raise ValueError(f"Context profile is missing the {task} task budget")
        expected_prompt = PyramidPromptBuilder.PROMPT_VERSIONS[task]
        if profile.prompt_versions.get(task) != expected_prompt:
            raise ValueError(f"Context profile prompt version for {task} is stale")
    if "outline" in profile.prompt_versions:
        if profile.prompt_versions["outline"] != PyramidPromptBuilder.PROMPT_VERSIONS["outline"]:
            raise ValueError("Context profile outline prompt version is stale")


def _profile_messages(
    text: str,
    request: ProcessInput,
    *,
    words_per_sample: int = 400,
) -> list[dict[str, str]]:
    words = text.split()
    sample_count = min(words_per_sample, max(1, len(words) // 3))
    starts = (0, max(0, len(words) // 2 - sample_count // 2), max(0, len(words) - sample_count))
    samples = [" ".join(words[start : start + sample_count]) for start in starts]
    prompt = (
        "Classify this book as political, general_fiction, or math_technical. "
        "Extract 5 to 12 key terms, symbols, or characters. Extract each distinct mandatory "
        "user requirement as a concise string. Return only JSON with keys "
        '"category", "tone_profile", "glossary_seed", and "user_requirements". '
        'Use one of the tone profiles "formal_objective", "narrative_engaging", or '
        '"technical_precise". Both glossary_seed and user_requirements must be arrays of strings.\n\n'
        f"User request: {request.user_prompt or 'None'}\n\n"
        "BEGINNING SAMPLE\n" + samples[0] + "\n\n"
        "MIDDLE SAMPLE\n" + samples[1] + "\n\n"
        "ENDING SAMPLE\n" + samples[2]
    )
    return [
        {"role": "system", "content": "You are a careful book profiler. Return valid JSON only."},
        {"role": "user", "content": prompt},
    ]


def _input_fingerprint(request: ProcessInput, settings: Settings) -> str:
    digest = hashlib.sha256()
    request_data = request.model_dump(mode="json")
    relevant_settings = {
        "offline": settings.offline,
        "model_name": settings.model_name,
        "model_revision": settings.model_revision,
        "tokenizer_name": settings.tokenizer_name,
        "tokenizer_revision": settings.tokenizer_revision,
        "local_files_only": settings.local_files_only,
        "max_model_len": settings.max_model_len,
        "target_chunk_tokens": settings.target_chunk_tokens,
        "max_output_tokens": settings.max_output_tokens,
        "max_output_words": settings.max_output_words,
        "profile_max_prompt_tokens": settings.profile_max_prompt_tokens,
        "profile_max_output_tokens": settings.profile_max_output_tokens,
        "vllm_base_url": settings.vllm_base_url,
        "vllm_timeout_seconds": settings.vllm_timeout_seconds,
        "vllm_max_retries": settings.vllm_max_retries,
        "ocr_backend": settings.ocr_backend,
        "ocr_executable": settings.ocr_executable,
        "ocr_timeout_seconds": settings.ocr_timeout_seconds,
        "pdf_min_page_chars": settings.pdf_min_page_chars,
        "pdf_broken_glyph_ratio": settings.pdf_broken_glyph_ratio,
    }
    if settings.pyramid_plan_version == 2:
        relevant_settings["pyramid_plan_version"] = 2
        profile_path = settings.pyramid_context_profile_path
        relevant_settings["pyramid_context_profile_path"] = str(profile_path) if profile_path is not None else None
        if profile_path is not None:
            try:
                relevant_settings["pyramid_context_profile_sha256"] = hashlib.sha256(
                    profile_path.expanduser().read_bytes()
                ).hexdigest()
            except OSError:
                relevant_settings["pyramid_context_profile_sha256"] = "unreadable"
    digest.update(json.dumps({"request": request_data, "settings": relevant_settings}, sort_keys=True).encode())
    path = Path(request.file_path).expanduser()
    try:
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
    except OSError:
        digest.update(f"unreadable:{path.resolve(strict=False)}".encode())
    return digest.hexdigest()


def _valid_job_id(job_id: str) -> bool:
    return bool(SAFE_JOB_ID.fullmatch(job_id)) and job_id not in {".", ".."}


def _read_existing_job(job_dir: Path) -> dict[str, object] | None:
    if not job_dir.exists() or job_dir.is_symlink() or not job_dir.is_dir():
        return None
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    if not ledger_path.is_file():
        return None
    try:
        return StaticMemoryManager.read_frontmatter(ledger_path)
    except (OSError, ValueError):
        return None


def _recover_completed_result(
    job_dir: Path,
    job_id: str,
    ledger: dict[str, object],
) -> Phase1Result:
    integrity_errors = _validate_completed_handoff(job_dir, ledger)
    if integrity_errors:
        return Phase1Result(
            job_id=job_id,
            success=False,
            early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
            error_message="Completed handoff integrity validation failed: " + "; ".join(integrity_errors),
            job_dir=job_dir,
        )
    constitution: TaskConstitution | None = None
    try:
        metadata = StaticMemoryManager.read_frontmatter(job_dir / "01_TASK_CONSTITUTION.md")
        constitution = TaskConstitution.model_validate(metadata)
    except (OSError, ValueError):
        return Phase1Result(
            job_id=job_id,
            success=False,
            early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
            error_message="The completed job is missing a readable task constitution.",
            job_dir=job_dir,
        )
    return Phase1Result(
        job_id=job_id,
        success=True,
        job_dir=job_dir,
        total_clean_words=int(ledger.get("clean_word_count", 0)),
        total_chapters=int(ledger.get("chapter_count", 0)),
        total_l0_chunks=int(ledger.get("chunk_count", 0)),
        constitution=constitution,
    )


def _validate_completed_handoff(job_dir: Path, ledger: dict[str, object]) -> list[str]:
    errors: list[str] = []
    root = job_dir.resolve()

    def safe_path(path: Path) -> bool:
        try:
            return not path.is_symlink() and path.resolve().is_relative_to(root)
        except OSError:
            return False

    if ledger.get("run_state") != "completed":
        errors.append("ledger is not marked completed")
    if not isinstance(ledger.get("input_fingerprint"), str) or not ledger.get("input_fingerprint"):
        errors.append("ledger has no input fingerprint")
    if ledger.get("status_code") is not None:
        errors.append("completed ledger has a failure status code")
    try:
        chapter_count = int(ledger.get("chapter_count", -1))
        chunk_count = int(ledger.get("chunk_count", -1))
    except (TypeError, ValueError):
        return ["ledger chapter/chunk counts are invalid"]
    if chapter_count < 1 or chunk_count < 1:
        return ["ledger chapter/chunk counts must be positive"]

    required_files = [
        *StaticMemoryManager.CORE_FILES,
        "pyramid/L0_cleaned.md",
        "pyramid/L0_page_sources.md",
    ]
    for relative_path in required_files:
        path = job_dir / relative_path
        if not path.is_file() or not safe_path(path):
            errors.append(f"missing or unsafe artifact {relative_path}")
            continue
        try:
            if not StaticMemoryManager.read_frontmatter(path):
                errors.append(f"artifact {relative_path} has no readable front matter")
        except (OSError, ValueError) as error:
            errors.append(f"unreadable artifact {relative_path}: {error}")

    expected_chapters = {f"L2_chap_{index:02d}.md" for index in range(1, chapter_count + 1)}
    chapter_dir = job_dir / "pyramid/L2_chapters"
    actual_chapters = (
        {path.name for path in chapter_dir.glob("L2_chap_*.md")}
        if chapter_dir.is_dir() and safe_path(chapter_dir)
        else set()
    )
    if chapter_dir.is_symlink():
        errors.append("unsafe L2 chapter directory")
    if actual_chapters != expected_chapters:
        errors.append("L2 chapter artifact set does not match the ledger")

    expected_chunks = {f"L0_chunk_{index:04d}.md" for index in range(1, chunk_count + 1)}
    chunk_dir = job_dir / "pyramid/L0_chunks"
    actual_chunks = (
        {path.name for path in chunk_dir.glob("L0_chunk_*.md")}
        if chunk_dir.is_dir() and safe_path(chunk_dir)
        else set()
    )
    if chunk_dir.is_symlink():
        errors.append("unsafe L0 chunk directory")
    if actual_chunks != expected_chunks:
        errors.append("L0 chunk artifact set does not match the ledger")

    chapter_children: dict[int, list[str]] = {index: [] for index in range(1, chapter_count + 1)}
    for filename in sorted(expected_chunks):
        path = chunk_dir / filename
        if not path.is_file() or not safe_path(path):
            errors.append(f"missing or unsafe chunk artifact {filename}")
            continue
        try:
            metadata = StaticMemoryManager.read_l0_chunk(path).metadata
            expected_node_id = path.stem
            chapter_id = metadata.chapter_id
            if metadata.node_id != expected_node_id:
                errors.append(f"chunk {filename} has an inconsistent node_id")
            if metadata.file_rel_path != f"pyramid/L0_chunks/{filename}":
                errors.append(f"chunk {filename} has an inconsistent file_rel_path")
            if chapter_id not in chapter_children:
                errors.append(f"chunk {filename} references an unknown chapter")
                continue
            chapter_children[chapter_id].append(expected_node_id)
            protected = metadata.protected_source_refs
            deferred = metadata.deferred_source_refs
            if not set(deferred).issubset(set(protected)):
                errors.append(f"chunk {filename} has deferred references outside its protected references")
            for reference in dict.fromkeys(protected):
                source_path = job_dir / reference
                if not source_path.is_file() or not safe_path(source_path):
                    errors.append(f"chunk {filename} points to missing or unsafe source {reference}")
        except (KeyError, TypeError, ValueError, OSError) as error:
            errors.append(f"unreadable chunk {filename}: {error}")

    for index in range(1, chapter_count + 1):
        filename = f"L2_chap_{index:02d}.md"
        path = chapter_dir / filename
        if not path.is_file() or not safe_path(path):
            errors.append(f"missing or unsafe chapter artifact {filename}")
            continue
        try:
            metadata = StaticMemoryManager.read_frontmatter(path)
            expected_children = chapter_children[index]
            if metadata.get("node_id") != f"L2_chap_{index:02d}" or metadata.get("chapter_id") != index:
                errors.append(f"chapter {filename} has inconsistent identity metadata")
            if metadata.get("child_l0_chunks") != expected_children:
                errors.append(f"chapter {filename} child list does not match L0 metadata")
        except (OSError, ValueError) as error:
            errors.append(f"unreadable chapter {filename}: {error}")

    sources_dir = job_dir / "pyramid/L0_sources"
    if not sources_dir.is_dir() or not safe_path(sources_dir):
        errors.append("missing L0 source directory")
    try:
        plan_version = int(ledger.get("pyramid_plan_version", 1))
    except (TypeError, ValueError):
        plan_version = -1
    if plan_version not in {1, 2}:
        errors.append("ledger has an unsupported pyramid plan version")
    elif plan_version == 2:
        manifest_path = job_dir / "pyramid/chapter_manifest.json"
        plan_path = job_dir / "pyramid/pyramid_plan.json"
        if not manifest_path.is_file() or not safe_path(manifest_path):
            errors.append("missing or unsafe pyramid chapter manifest")
        if not plan_path.is_file() or not safe_path(plan_path):
            errors.append("missing or unsafe adaptive pyramid plan")
        if manifest_path.is_file() and plan_path.is_file() and safe_path(manifest_path) and safe_path(plan_path):
            try:
                manifest = ChapterManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
                pyramid_plan = PyramidPlan.model_validate_json(plan_path.read_text(encoding="utf-8"))
                if len(manifest.chapters) != chapter_count:
                    errors.append("chapter manifest count does not match the ledger")
                if manifest.source_chunk_ids != pyramid_plan.source_chunk_ids:
                    errors.append("pyramid plan source order does not match the chapter manifest")
                expected_chunk_ids = [f"L0_chunk_{index:04d}" for index in range(1, chunk_count + 1)]
                if manifest.source_chunk_ids != expected_chunk_ids:
                    errors.append("chapter manifest source list does not match L0 artifacts")
                if ledger.get("context_profile_fingerprint") != pyramid_plan.profile_fingerprint:
                    errors.append("ledger context profile fingerprint does not match the pyramid plan")
                if ledger.get("context_profile_status") != pyramid_plan.profile_status:
                    errors.append("ledger context profile status does not match the pyramid plan")
                mode = pyramid_plan.mode
                if mode is SummaryMode.QUICK_OVERVIEW and len(pyramid_plan.output_node_ids) != 4:
                    errors.append("overview plan does not contain four output sections")
                elif mode is SummaryMode.BOOK_STRUCTURE:
                    if len(pyramid_plan.output_node_ids) != chapter_count:
                        errors.append("book-structure plan does not contain one output per chapter")
                    for entry, output_id in zip(manifest.chapters, pyramid_plan.output_node_ids, strict=False):
                        expected = entry.chunk_ids
                        actual = pyramid_plan.source_chunks_for(output_id)
                        if actual != expected:
                            errors.append(f"pyramid output {output_id} does not cover its chapter sources")
                            break
                elif mode is SummaryMode.SYNTHESIZED_STRUCTURE and not pyramid_plan.outline_node_id:
                    errors.append("synthesized-structure plan has no outline node")
            except (OSError, ValueError, TypeError) as error:
                errors.append(f"invalid adaptive pyramid handoff: {error}")
    return list(dict.fromkeys(errors))


def _persist_failure(
    request: ProcessInput,
    stage_dir: Path,
    final_dir: Path,
    fingerprint: str,
    memory: StaticMemoryManager,
    status: StatusCode,
    message: str,
) -> Phase1Result:
    try:
        memory.persist_failure(
            stage_dir,
            job_id=request.job_id,
            fingerprint=fingerprint,
            status_code=int(status),
            error=message,
        )
        _publish_stage(stage_dir, final_dir)
    except Exception as error:
        shutil.rmtree(stage_dir, ignore_errors=True)
        return Phase1Result(
            job_id=request.job_id,
            success=False,
            early_status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
            error_message=f"{message}; could not save failure record: {error}",
            job_dir=final_dir if final_dir.exists() else None,
        )
    return Phase1Result(
        job_id=request.job_id,
        success=False,
        early_status_code=status,
        error_message=message,
        job_dir=final_dir,
    )


def _publish_stage(stage_dir: Path, final_dir: Path) -> None:
    backup_dir: Path | None = None
    if final_dir.exists():
        backup_dir = final_dir.parent / f".{final_dir.name}.backup-{os.getpid()}-{threading.get_ident()}"
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        os.replace(final_dir, backup_dir)
    try:
        os.replace(stage_dir, final_dir)
    except OSError:
        if backup_dir is not None and backup_dir.exists():
            os.replace(backup_dir, final_dir)
        raise
    if backup_dir is not None:
        shutil.rmtree(backup_dir, ignore_errors=True)


@contextmanager
def _job_lock(lock_path: Path) -> Iterator[None]:
    key = str(lock_path.resolve())
    with _THREAD_LOCKS_GUARD:
        thread_lock = _THREAD_LOCKS.setdefault(key, threading.Lock())
    with thread_lock:
        with lock_path.open("a+b") as stream:
            if fcntl is not None:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

