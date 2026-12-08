import json
import re

import httpx

from src.config.settings import Settings
from src.llm.vllm_client import SharedVLLMClient
from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import BookCategory, ProcessInput, StatusCode, SummaryMode
from src.phase1_process.orchestrator import process_document


SAMPLE_ROOT = "data/sample"


def test_offline_txt_handoff_creates_ordered_book_memory(tmp_path):
    settings = Settings(
        jobs_dir=tmp_path / "jobs",
        offline=True,
        target_chunk_tokens=768,
    )
    request = ProcessInput(
        job_id="fiction-smoke",
        file_path=f"{SAMPLE_ROOT}/general_fiction/medium_jekyll_and_hyde/clean.txt",
        mode=SummaryMode.BOOK_STRUCTURE,
        user_prompt="Focus on how Jekyll changes and what causes his downfall.",
    )

    result = process_document(request, settings=settings)

    assert result.success is True
    assert result.early_status_code is None
    assert result.total_chapters == 10
    assert result.total_l0_chunks > result.total_chapters
    assert result.constitution.detected_category is BookCategory.GENERAL_FICTION

    expected_files = {
        "00_ACTIVE_LEDGER.md",
        "01_TASK_CONSTITUTION.md",
        "02_DOMAIN_GLOSSARY_AND_ARC.md",
        "03_PROGRESS_AND_STRIKES.md",
    }
    assert expected_files <= {path.name for path in result.job_dir.iterdir()}

    constitution = StaticMemoryManager.read_frontmatter(result.job_dir / "01_TASK_CONSTITUTION.md")
    assert constitution["user_requirements"][0]["id"] == "REQ_01"
    assert constitution["pyramid_plan"]["use_l2_chapters"] is True

    chunk_paths = sorted((result.job_dir / "pyramid/L0_chunks").glob("*.md"))
    assert len(chunk_paths) == result.total_l0_chunks
    chunk_data = [StaticMemoryManager.read_frontmatter(path) for path in chunk_paths]
    chapter_ids = [chunk["chapter_id"] for chunk in chunk_data]
    assert chapter_ids == sorted(chapter_ids)
    assert all(chunk["chapter_title"] for chunk in chunk_data)
    assert all(
        (result.job_dir / f"pyramid/L2_chapters/L2_chap_{chapter_id:02d}.md").is_file()
        for chapter_id in chapter_ids
    )

    ledger = (result.job_dir / "00_ACTIVE_LEDGER.md").read_text()
    assert "Bidirectional Pyramid Index" in ledger
    assert "Chapter 1: Story Of The Door" in ledger


def test_offline_handoff_is_stable_and_job_idempotent(tmp_path):
    settings = Settings(jobs_dir=tmp_path / "jobs", offline=True, target_chunk_tokens=768)
    source = f"{SAMPLE_ROOT}/general_fiction/medium_jekyll_and_hyde/clean.txt"
    first_request = ProcessInput(
        job_id="stable-run-a",
        file_path=source,
        mode=SummaryMode.BOOK_STRUCTURE,
        user_prompt="Focus on how Jekyll changes and what causes his downfall.",
    )
    second_request = first_request.model_copy(update={"job_id": "stable-run-b"})

    first = process_document(first_request, settings=settings)
    second = process_document(second_request, settings=settings)

    assert first.success and second.success
    assert first.constitution == second.constitution
    first_pyramid = first.job_dir / "pyramid"
    second_pyramid = second.job_dir / "pyramid"
    first_files = {
        str(path.relative_to(first_pyramid)): path.read_bytes()
        for path in first_pyramid.rglob("*")
        if path.is_file()
    }
    second_files = {
        str(path.relative_to(second_pyramid)): path.read_bytes()
        for path in second_pyramid.rglob("*")
        if path.is_file()
    }
    assert first_files == second_files

    repeated = process_document(first_request, settings=settings)
    assert repeated == first

    conflicting_request = first_request.model_copy(update={"user_prompt": "Summarize the setting."})
    conflict = process_document(conflicting_request, settings=settings)
    assert conflict.success is False
    assert conflict.early_status_code is StatusCode.SYSTEM_OR_MODEL_ERROR


def test_empty_text_returns_unsummarizable_status(tmp_path):
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("\n \t\n")

    result = process_document(
        ProcessInput(job_id="empty", file_path=str(empty_file), mode=SummaryMode.QUICK_OVERVIEW),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True),
    )

    assert result.success is False
    assert result.early_status_code is StatusCode.UNSUMMARIZABLE


def test_invalid_extension_returns_file_error(tmp_path):
    result = process_document(
        ProcessInput(job_id="invalid", file_path=str(tmp_path / "document.docx"), mode=SummaryMode.QUICK_OVERVIEW),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True),
    )

    assert result.success is False
    assert result.early_status_code is StatusCode.FILE_OR_OCR_ERROR


def test_scanned_pdf_without_ocr_backend_returns_file_error(tmp_path):
    result = process_document(
        ProcessInput(
            job_id="scan-needs-ocr",
            file_path="data/sample/ocr_test/scanned_math_excerpt/source.pdf",
            mode=SummaryMode.QUICK_OVERVIEW,
        ),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True),
    )

    assert result.success is False
    assert result.early_status_code is StatusCode.FILE_OR_OCR_ERROR


def test_input_above_configured_word_limit_returns_length_error(tmp_path):
    long_file = tmp_path / "long.txt"
    long_file.write_text("word " * 120_001)

    result = process_document(
        ProcessInput(
            job_id="too-long",
            file_path=str(long_file),
            mode=SummaryMode.QUICK_OVERVIEW,
            max_input_words=120_000,
        ),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True),
    )

    assert result.success is False
    assert result.early_status_code is StatusCode.LENGTH_ERROR


def test_length_prompt_override_is_compiled_into_constitution(tmp_path):
    request = ProcessInput(
        job_id="length-override",
        file_path=f"{SAMPLE_ROOT}/math_technical/medium_matrix_calculus/clean.txt",
        mode=SummaryMode.QUICK_OVERVIEW,
        user_prompt="Summarize in around 900 words focusing on no-arbitrage condition.",
        category_hint=BookCategory.MATH_TECHNICAL,
    )
    result = process_document(
        request,
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True, target_chunk_tokens=768),
    )

    assert result.success is True
    assert result.constitution.detected_category is BookCategory.MATH_TECHNICAL
    assert result.constitution.target_word_min == 765
    assert result.constitution.target_word_max == 1035
    assert result.constitution.user_requirements[0]["id"] == "REQ_01"


def test_generated_job_ids_cannot_escape_jobs_directory(tmp_path):
    result = process_document(
        ProcessInput(
            job_id="../outside",
            file_path=f"{SAMPLE_ROOT}/general_fiction/medium_jekyll_and_hyde/clean.txt",
            mode=SummaryMode.BOOK_STRUCTURE,
        ),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True),
    )

    assert result.early_status_code is StatusCode.FILE_OR_OCR_ERROR
    assert not (tmp_path / "outside").exists()


def test_treasure_island_pdf_omits_part_only_entries_and_keeps_34_chapters(tmp_path):
    result = process_document(
        ProcessInput(
            job_id="treasure-island-pdf",
            file_path=f"{SAMPLE_ROOT}/general_fiction/book_treasure_island/source.pdf",
            mode=SummaryMode.BOOK_STRUCTURE,
        ),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True),
    )

    assert result.success is True
    assert result.total_chapters == 34
    assert "Part One: The Old Buccaneer" not in result.constitution.required_chapters[0]["title"]
    assert all(not title.startswith("Part ") for title in (chapter["title"] for chapter in result.constitution.required_chapters))


def test_model_profile_contributes_tone_and_extracted_user_requirements(tmp_path):
    document = tmp_path / "profile.txt"
    document.write_text(
        "The character walks home and tells a story about family and hope. " * 30
    )
    captured = {}
    response_body = {
        "category": "general_fiction",
        "tone_profile": "formal_objective",
        "glossary_seed": ["family"],
        "user_requirements": ["Explain how hope changes the character's decisions."],
    }

    def handle(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(response_body)}, "finish_reason": "stop"}
                ]
            },
        )

    client = SharedVLLMClient(
        "http://vllm.test/v1",
        "Qwen/Qwen3-4B",
        transport=httpx.MockTransport(handle),
    )
    result = process_document(
        ProcessInput(
            job_id="profile-requirements",
            file_path=str(document),
            mode=SummaryMode.BOOK_STRUCTURE,
            user_prompt="Focus on the emotional arc.",
        ),
        settings=Settings(jobs_dir=tmp_path / "jobs", local_files_only=True),
        llm_client=client,
    )

    assert result.success is True
    assert result.constitution.tone_profile == "formal_objective"
    assert result.constitution.user_requirements == [
        {"id": "REQ_01", "desc": "Explain how hope changes the character's decisions."}
    ]
    profile_prompt = captured["messages"][1]["content"]
    assert "user_requirements" in profile_prompt
    assert "tone_profile" in profile_prompt


def test_delimiter_like_chapter_title_survives_frontmatter_recovery(tmp_path):
    document = tmp_path / "delimiter-title.md"
    document.write_text(
        "# Delimiter Notes\n\n"
        "## --- Content ---\n\n"
        + "This section contains enough readable text to hand off safely. " * 30
    )
    request = ProcessInput(
        job_id="delimiter-frontmatter",
        file_path=str(document),
        mode=SummaryMode.BOOK_STRUCTURE,
    )
    settings = Settings(jobs_dir=tmp_path / "jobs", offline=True)

    first = process_document(request, settings=settings)
    recovered = process_document(request, settings=settings)

    assert first.success is True
    assert recovered.success is True
    assert recovered.constitution == first.constitution
    chunk_path = next((first.job_dir / "pyramid/L0_chunks").glob("*.md"))
    assert StaticMemoryManager.read_frontmatter(chunk_path)["chapter_title"] == "--- Content ---"


def test_bare_length_request_without_qualifier_compiles_without_error(tmp_path):
    document = tmp_path / "bare-length.txt"
    document.write_text(
        "The report describes the municipal water board measurements and policy debate. " * 30,
        encoding="utf-8",
    )
    result = process_document(
        ProcessInput(
            job_id="bare-length-request",
            file_path=str(document),
            mode=SummaryMode.QUICK_OVERVIEW,
            category_hint=BookCategory.POLITICAL,
            user_prompt="250 words",
        ),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True),
    )

    assert result.success is True
    assert result.constitution.target_word_min == 212
    assert result.constitution.target_word_max == 287
    assert result.constitution.user_requirements == []


def test_auto_profiler_filters_leaked_meta_instructions_and_length_only_requirements(tmp_path):
    document = tmp_path / "auto-leak.txt"
    document.write_text(
        "Mr. Utterson walked with Mr. Enfield past a dark door in London. " * 30,
        encoding="utf-8",
    )
    leaked_response = {
        "category": "general_fiction",
        "tone_profile": "narrative_engaging",
        "glossary_seed": ["Mr. Utterson", "Mr. Enfield"],
        "user_requirements": [
            "Classify the book as political, general_fiction, or math_technical",
            "Extract 5 to 12 key terms, symbols, or characters",
            "Return only JSON with keys 'category', 'tone_profile', 'glossary_seed', and 'user_requirements'",
            "Use one of the tone profiles 'formal_objective', 'narrative_engaging', or 'technical_precise'",
        ],
    }

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"message": {"content": json.dumps(leaked_response)}, "finish_reason": "stop"}
                ]
            },
        )

    client = SharedVLLMClient(
        "http://vllm.test/v1",
        "Qwen/Qwen3-4B",
        transport=httpx.MockTransport(handle),
    )
    length_only = process_document(
        ProcessInput(
            job_id="auto-length-only",
            file_path=str(document),
            mode=SummaryMode.BOOK_STRUCTURE,
            category_hint=BookCategory.AUTO,
            user_prompt="up to 430 words",
        ),
        settings=Settings(jobs_dir=tmp_path / "jobs", local_files_only=True),
        llm_client=client,
    )
    assert length_only.success is True
    assert length_only.constitution.user_requirements == []

    with_real_requirement = process_document(
        ProcessInput(
            job_id="auto-with-req",
            file_path=str(document),
            mode=SummaryMode.BOOK_STRUCTURE,
            category_hint=BookCategory.AUTO,
            user_prompt="up to 430 words. Highlight the cheque incident.",
        ),
        settings=Settings(jobs_dir=tmp_path / "jobs", local_files_only=True),
        llm_client=client,
    )
    assert with_real_requirement.success is True
    assert with_real_requirement.constitution.user_requirements == [
        {"id": "REQ_01", "desc": "Highlight the cheque incident."}
    ]
    assert "profiling_meta_requirements_filtered" in with_real_requirement.constitution.warnings


def test_checker_budget_is_not_clamped_by_default_max_output_tokens():
    from src.models.schemas import ModelContextProfile, TaskContextBudget
    from src.phase1_process.orchestrator import _limit_context_profile

    profile = ModelContextProfile(
        profile_id="checker-budget-test",
        status="provisional",
        model_name="Qwen/Qwen3-4B",
        model_revision="1cfa9a7208912126459214e8b04321603b3df60c",
        tokenizer_name="Qwen/Qwen3-4B",
        tokenizer_revision="1cfa9a7208912126459214e8b04321603b3df60c",
        chat_template_sha256="a" * 64,
        endpoint_context_tokens=8192,
        prompt_versions={
            "extract": "extract_v1",
            "merge": "merge_v2",
            "compose": "compose_v3",
        },
        task_budgets={
            "extract": TaskContextBudget(max_input_tokens=4000, max_new_tokens=480),
            "merge": TaskContextBudget(max_input_tokens=5200, max_new_tokens=640),
            "compose": TaskContextBudget(max_input_tokens=5200, max_new_tokens=780),
            "check": TaskContextBudget(max_input_tokens=6000, max_new_tokens=1536),
        },
    )

    default_limited = _limit_context_profile(profile, Settings(max_model_len=8192, max_output_tokens=512))
    assert default_limited.task_budgets["check"].max_new_tokens == 1536
    assert default_limited.task_budgets["merge"].max_new_tokens == 512

    explicit_limited = _limit_context_profile(
        profile,
        Settings(max_model_len=8192, max_output_tokens=512, checker_max_output_tokens=1024),
    )
    assert explicit_limited.task_budgets["check"].max_new_tokens == 1024
