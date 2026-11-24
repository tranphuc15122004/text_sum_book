import pytest
from pydantic import ValidationError

from src.models.schemas import (
    AdaptivePyramidPlan,
    BookCategory,
    ChapterNode,
    ChapterManifest,
    L0Chunk,
    L0ChunkMeta,
    ModelContextProfile,
    ProcessInput,
    PyramidExecutionPlan,
    PyramidNodePlan,
    PyramidPlan,
    StatusCode,
    SummaryMode,
    TaskConstitution,
    TaskContextBudget,
)
from src.config.settings import DEFAULT_QWEN3_REVISION, Settings
from src.llm.pyramid_prompts import PyramidPromptBuilder
from src.memory.static_memory import StaticMemoryManager
from src.phase1_process.orchestrator import process_document
from src.phase2_summary.orchestrator import SummaryOrchestrator
from src.phase2_summary.pyramid_executor import SummaryExecutionError
from src.phase1_process.constraint_compiler import ConstraintAndCheckerCompiler
from src.phase1_process.pyramid_planner import AdaptivePyramidPlanner, PyramidPlanningError


def _profile(*, input_tokens: int = 900, output_tokens: int = 256) -> ModelContextProfile:
    return ModelContextProfile(
        profile_id="test-qwen-profile",
        status="provisional",
        model_name="Qwen/Qwen3-4B",
        model_revision="model-rev",
        tokenizer_name="Qwen/Qwen3-4B",
        tokenizer_revision="tokenizer-rev",
        chat_template_sha256="a" * 64,
        endpoint_context_tokens=2048,
        prompt_versions={
            "extract": "extract_v1",
            "merge": "merge_v2",
            "compose": "compose_v3",
            "outline": "outline_v2",
        },
        task_budgets={
            name: TaskContextBudget(max_input_tokens=input_tokens, max_new_tokens=output_tokens)
            for name in ("extract", "merge", "compose", "outline")
        },
    )


class WhitespaceCounter:
    def count_text(self, text: str) -> int:
        return len(text.split())

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        return self.count_text(" ".join(message["content"] for message in messages))


def _chunk(node_id: str, chapter_id: int, body_tokens: int = 160) -> L0Chunk:
    content = "source " * body_tokens
    return L0Chunk(
        metadata=L0ChunkMeta(
            node_id=node_id,
            chapter_id=chapter_id,
            chapter_title=f"Chapter {chapter_id}",
            chunk_index_in_chapter=1,
            total_chunks_in_chapter=1,
            file_rel_path=f"pyramid/L0_chunks/{node_id}.md",
            word_count=body_tokens,
            body_token_count=body_tokens,
            l1_prompt_token_count=body_tokens + 40,
            protected_source_refs=[f"src:{node_id}"],
            deferred_source_refs=[],
            has_math=False,
            has_table=False,
        ),
        content=content,
        context_envelope="Context envelope.",
    )


def test_context_profile_rejects_calibrated_profile_without_task_budgets():
    with pytest.raises(ValidationError):
        ModelContextProfile(
            profile_id="incomplete",
            status="calibrated",
            model_name="model",
            model_revision="rev",
            tokenizer_name="tokenizer",
            tokenizer_revision="rev",
            chat_template_sha256="a" * 64,
            endpoint_context_tokens=2048,
            prompt_versions={},
            task_budgets={},
        )


def test_pyramid_plan_derives_merge_depth_when_omitted():
    plan = PyramidPlan(
        mode=SummaryMode.QUICK_OVERVIEW,
        profile=_profile(),
        profile_fingerprint=_profile().fingerprint(),
        source_chunk_ids=[],
        nodes=[
            PyramidNodePlan(
                node_id="L3_merge_deep",
                operation="merge",
                level=4,
            )
        ],
    )

    assert plan.max_intermediate_levels == 4


def test_execution_plan_derives_and_validates_merge_depth():
    execution = PyramidExecutionPlan(
        process_plan_fingerprint="a" * 64,
        nodes=[
            PyramidNodePlan(
                node_id="L3_merge_deep",
                operation="merge",
                level=4,
            )
        ],
    )

    assert execution.max_intermediate_levels == 4

    with pytest.raises(ValidationError, match="understates"):
        PyramidExecutionPlan(
            process_plan_fingerprint="a" * 64,
            max_intermediate_levels=2,
            nodes=[
                PyramidNodePlan(
                    node_id="L3_merge_deep",
                    operation="merge",
                    level=4,
                )
            ],
        )


def test_merge_prompt_bounds_large_reference_lists_while_preserving_metadata_notice():
    refs = [f"pyramid/L0_sources/chapter_003_formula_{index:04d}.md" for index in range(1, 81)]

    messages = PyramidPromptBuilder.build_merge(
        [{"id": "L1_chapter_03", "text": "The child summary preserves the mathematical argument."}],
        TaskConstitution(
            mode=SummaryMode.BOOK_STRUCTURE,
            detected_category=BookCategory.MATH_TECHNICAL,
            tone_profile="technical_precise",
            target_word_min=500,
            target_word_max=1000,
            per_section_word_min=100,
            per_section_word_max=200,
            must_preserve_formulas=True,
            must_preserve_tables=True,
            pyramid_plan=AdaptivePyramidPlan(
                use_l2_chapters=True,
                use_l3_clusters=False,
                route_description="test",
            ),
        ),
        protected_source_refs=refs,
        deferred_source_refs=refs,
    )
    prompt = "\n".join(message["content"] for message in messages)

    assert refs[0] not in prompt
    assert refs[-1] not in prompt
    assert "node metadata" in prompt
    assert "80" in prompt


@pytest.mark.parametrize("chapter_count", [10, 19, 80])
def test_section_length_budgets_sum_to_global_range_and_weight_source_size(chapter_count):
    chapters = [
        ChapterNode(
            chapter_id=index,
            title=f"Chapter {index}",
            raw_text="source text",
            word_count=10_000 if index == 1 else 100,
        )
        for index in range(1, chapter_count + 1)
    ]
    constitution = ConstraintAndCheckerCompiler().compile(
        ProcessInput(job_id="weighted", file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE),
        BookCategory.POLITICAL,
        chapters,
        total_l0_chunks=chapter_count,
        total_clean_words=50_000,
    )

    assert sum(item.word_min for item in constitution.section_budgets) == constitution.target_word_min
    assert sum(item.word_max for item in constitution.section_budgets) == constitution.target_word_max
    assert constitution.section_budgets[0].word_max > constitution.section_budgets[-1].word_max
    assert all(item.word_min >= 1 and item.word_max >= item.word_min for item in constitution.section_budgets)


def test_mode_one_length_override_allocates_all_four_sections_exactly():
    chapters = [ChapterNode(chapter_id=1, title="Only chapter", raw_text="body", word_count=10)]
    constitution = ConstraintAndCheckerCompiler().compile(
        ProcessInput(
            job_id="overview-budget",
            file_path="unused.txt",
            mode=SummaryMode.QUICK_OVERVIEW,
            user_prompt="Summarize in around 900 words.",
        ),
        BookCategory.POLITICAL,
        chapters,
        total_l0_chunks=1,
    )

    assert len(constitution.section_budgets) == 4
    assert sum(item.word_min for item in constitution.section_budgets) == 765
    assert sum(item.word_max for item in constitution.section_budgets) == 1035


def test_pyramid_planner_keeps_chapter_order_and_bounds_reductions():
    chapters = [
        ChapterNode(chapter_id=1, title="One", raw_text="A" * 100, word_count=10),
        ChapterNode(chapter_id=2, title="Two", raw_text="B" * 100, word_count=10),
    ]
    chunks = [_chunk(f"L0_{index:02d}", 1 if index <= 4 else 2) for index in range(1, 9)]
    constitution = ConstraintAndCheckerCompiler().compile(
        ProcessInput(job_id="plan", file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE),
        BookCategory.POLITICAL,
        chapters,
        total_l0_chunks=len(chunks),
    )

    plan, manifest = AdaptivePyramidPlanner(WhitespaceCounter()).plan(
        chapters,
        chunks,
        constitution,
        _profile(input_tokens=220, output_tokens=96),
    )

    assert [entry.chapter_id for entry in manifest.chapters] == [1, 2]
    assert plan.profile_status == "provisional"
    assert len(plan.output_node_ids) == 2
    assert all(plan.get_node(node_id).operation == "compose" for node_id in plan.output_node_ids)
    assert all(node.level <= 2 for node in plan.nodes)
    for output_id in plan.output_node_ids:
        root = plan.get_node(output_id)
        reached = plan.source_chunks_for(output_id)
        expected = [chunk.metadata.node_id for chunk in chunks if chunk.metadata.chapter_id == root.chapter_ids[0]]
        assert reached == expected


def test_many_short_chapters_keep_direct_source_ordered_output_nodes():
    chapters = [
        ChapterNode(
            chapter_id=index,
            title=f"Chapter {index}",
            raw_text=f"Short source for chapter {index}.",
            word_count=5,
        )
        for index in range(1, 25)
    ]
    chunks = [_chunk(f"L0_{index:02d}", index, body_tokens=20) for index in range(1, 25)]
    constitution = ConstraintAndCheckerCompiler().compile(
        ProcessInput(job_id="many-short", file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE),
        BookCategory.POLITICAL,
        chapters,
        total_l0_chunks=len(chunks),
    )

    plan, manifest = AdaptivePyramidPlanner(WhitespaceCounter()).plan(
        chapters,
        chunks,
        constitution,
        _profile(input_tokens=1200, output_tokens=256),
    )

    assert [entry.chapter_id for entry in manifest.chapters] == list(range(1, 25))
    assert len(plan.output_node_ids) == 24
    assert not [node for node in plan.nodes if node.operation == "merge"]


def test_one_long_chapter_adds_reductions_only_on_its_branch():
    chapters = [
        ChapterNode(chapter_id=index, title=f"Chapter {index}", raw_text="source" * 100, word_count=100)
        for index in range(1, 4)
    ]
    chunks = [
        _chunk("short_1", 1, body_tokens=40),
        *[_chunk(f"long_{index}", 2, body_tokens=160) for index in range(8)],
        _chunk("short_3", 3, body_tokens=40),
    ]
    constitution = ConstraintAndCheckerCompiler().compile(
        ProcessInput(job_id="one-long", file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE),
        BookCategory.POLITICAL,
        chapters,
        total_l0_chunks=len(chunks),
    )

    plan, _ = AdaptivePyramidPlanner(WhitespaceCounter()).plan(
        chapters,
        chunks,
        constitution,
        _profile(input_tokens=220, output_tokens=96),
    )

    merges = [node for node in plan.nodes if node.operation == "merge"]
    assert merges
    assert all(node.chapter_ids == [2] for node in merges)
    assert len(plan.output_node_ids) == 3


@pytest.mark.parametrize("mode", [SummaryMode.QUICK_OVERVIEW, SummaryMode.SYNTHESIZED_STRUCTURE])
def test_long_book_can_plan_beyond_two_reduction_levels(mode):
    chapter = ChapterNode(
        chapter_id=1,
        title="Long chapter",
        raw_text="source " * (96 * 30),
        word_count=96 * 30,
    )
    chunks = [_chunk(f"L0_{index:04d}", 1, body_tokens=30) for index in range(96)]
    constitution = ConstraintAndCheckerCompiler().compile(
        ProcessInput(job_id="deep-pyramid", file_path="unused.txt", mode=mode),
        BookCategory.POLITICAL,
        [chapter],
        total_l0_chunks=len(chunks),
        total_clean_words=chapter.word_count,
    )

    plan, _ = AdaptivePyramidPlanner(WhitespaceCounter()).plan(
        [chapter],
        chunks,
        constitution,
        _profile(input_tokens=420, output_tokens=96),
    )

    merge_nodes = [node for node in plan.nodes if node.operation == "merge"]
    assert max(node.level for node in merge_nodes) > 2
    assert plan.max_intermediate_levels == max(node.level for node in merge_nodes)
    if mode is SummaryMode.SYNTHESIZED_STRUCTURE:
        assert plan.outline_node_id is not None
    else:
        assert len(plan.output_node_ids) == 4


def test_process_caps_v2_node_budgets_to_configured_runtime_limits(tmp_path):
    source = tmp_path / "book.txt"
    source.write_text("A central idea is developed with evidence and examples. " * 50, encoding="utf-8")
    profile = _profile(input_tokens=1200, output_tokens=256).model_copy(
        update={
            "model_revision": DEFAULT_QWEN3_REVISION,
            "tokenizer_revision": DEFAULT_QWEN3_REVISION,
        }
    )
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(profile.model_dump_json(), encoding="utf-8")
    settings = Settings(
        jobs_dir=tmp_path / "jobs",
        offline=True,
        target_chunk_tokens=128,
        max_model_len=512,
        max_output_tokens=64,
        pyramid_plan_version=2,
        pyramid_context_profile_path=profile_path,
    )

    class Counter(WhitespaceCounter):
        chat_template_sha256 = "a" * 64

    result = process_document(
        ProcessInput(
            job_id="runtime-limits",
            file_path=str(source),
            mode=SummaryMode.BOOK_STRUCTURE,
            category_hint=BookCategory.POLITICAL,
        ),
        settings=settings,
        token_counter=Counter(),
    )

    assert result.success, result.error_message
    plan = PyramidPlan.model_validate_json(
        (result.job_dir / "pyramid/pyramid_plan.json").read_text(encoding="utf-8")
    )
    assert all(node.reserved_output_tokens <= settings.max_output_tokens for node in plan.nodes)
    assert all(
        node.estimated_input_tokens + node.reserved_output_tokens <= settings.max_model_len
        for node in plan.nodes
        if node.operation != "extract" or node.input_cap is not None
    )


@pytest.mark.parametrize("legacy_chunk", [False, True])
def test_summary_loader_preserves_chunk_text_after_nested_markdown_headings(tmp_path, legacy_chunk):
    source = tmp_path / "nested-headings.md"
    source.write_text(
        "# Chapter One\n\n"
        "## First evidence\n\n"
        + "The opening section describes the initial evidence in detail. " * 24
        + "\n\n## Second evidence\n\n"
        + "The closing section preserves a distinctive final observation. " * 24,
        encoding="utf-8",
    )
    profile = _profile(input_tokens=1200, output_tokens=256).model_copy(
        update={
            "model_revision": DEFAULT_QWEN3_REVISION,
            "tokenizer_revision": DEFAULT_QWEN3_REVISION,
        }
    )
    profile_path = tmp_path / "nested-profile.json"
    profile_path.write_text(profile.model_dump_json(), encoding="utf-8")
    settings = Settings(
        jobs_dir=tmp_path / "jobs",
        offline=True,
        target_chunk_tokens=768,
        pyramid_plan_version=2,
        pyramid_context_profile_path=profile_path,
    )

    class Counter(WhitespaceCounter):
        chat_template_sha256 = "a" * 64

    request = ProcessInput(
        job_id="nested-headings",
        file_path=str(source),
        mode=SummaryMode.BOOK_STRUCTURE,
        category_hint=BookCategory.POLITICAL,
    )
    result = process_document(
        request,
        settings=settings,
        token_counter=Counter(),
    )

    assert result.success, result.error_message
    plan = PyramidPlan.model_validate_json(
        (result.job_dir / "pyramid/pyramid_plan.json").read_text(encoding="utf-8")
    )

    if legacy_chunk:
        for chunk_id in plan.source_chunk_ids:
            chunk_path = result.job_dir / "pyramid/L0_chunks" / f"{chunk_id}.md"
            lines = chunk_path.read_text(encoding="utf-8").splitlines(keepends=True)
            legacy_lines = [line for line in lines if not line.startswith("content_char_count:")]
            chunk_path.write_text("".join(legacy_lines), encoding="utf-8")
        assert process_document(request, settings=settings, token_counter=Counter()) == result

    class Client:
        def chat(self, messages, *, max_output_tokens):
            return "A concise summary supported by the source."

    loaded = SummaryOrchestrator(Counter(), Client())._load_chunks(
        result.job_dir,
        plan.source_chunk_ids,
    )
    loaded_source = "\n".join(chunk.content for chunk in loaded.values())

    assert "## First evidence" in loaded_source
    assert "## Second evidence" in loaded_source
    assert "distinctive final observation" in loaded_source


def test_process_and_summary_reject_l0_with_mismatched_content_length(tmp_path):
    source = tmp_path / "book.txt"
    source.write_text("A chapter explains its central idea with examples and evidence. " * 40, encoding="utf-8")
    profile = _profile(input_tokens=1200, output_tokens=256).model_copy(
        update={"model_revision": DEFAULT_QWEN3_REVISION, "tokenizer_revision": DEFAULT_QWEN3_REVISION}
    )
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(profile.model_dump_json(), encoding="utf-8")
    settings = Settings(
        jobs_dir=tmp_path / "jobs",
        offline=True,
        target_chunk_tokens=128,
        pyramid_plan_version=2,
        pyramid_context_profile_path=profile_path,
    )

    class Counter(WhitespaceCounter):
        chat_template_sha256 = "a" * 64

    class Client:
        def chat(self, messages, *, max_output_tokens):
            pytest.fail("Summary must validate L0 before calling the model")

    request = ProcessInput(
        job_id="damaged-l0",
        file_path=str(source),
        mode=SummaryMode.BOOK_STRUCTURE,
        category_hint=BookCategory.POLITICAL,
    )
    result = process_document(request, settings=settings, token_counter=Counter())
    assert result.success, result.error_message

    chunk_path = result.job_dir / "pyramid/L0_chunks/L0_chunk_0001.md"
    original = chunk_path.read_text(encoding="utf-8")
    footer = original.rindex("\n\n## Preserved Source References")
    damaged = original[:footer] + "x" + original[footer:]
    chunk_path.write_text(damaged, encoding="utf-8")

    resumed = process_document(request, settings=settings, token_counter=Counter())
    assert resumed.success is False
    assert resumed.early_status_code is StatusCode.SYSTEM_OR_MODEL_ERROR
    assert "L0_chunk_0001.md" in resumed.error_message
    assert "content length does not match" in resumed.error_message
    with pytest.raises(SummaryExecutionError, match=r"L0_chunk_0001\.md.*content length does not match"):
        SummaryOrchestrator(Counter(), Client()).run(result.job_dir)
    assert chunk_path.read_text(encoding="utf-8") == damaged


def test_pyramid_planner_rejects_source_prompt_over_profile_cap():
    chapters = [ChapterNode(chapter_id=1, title="One", raw_text="A" * 100, word_count=10)]
    chunks = [_chunk("oversized", 1, body_tokens=2000)]
    constitution = ConstraintAndCheckerCompiler().compile(
        ProcessInput(job_id="oversized", file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE),
        BookCategory.POLITICAL,
        chapters,
        total_l0_chunks=1,
    )

    with pytest.raises(PyramidPlanningError, match="extract prompt"):
        AdaptivePyramidPlanner(WhitespaceCounter()).plan(
            chapters,
            chunks,
            constitution,
            _profile(input_tokens=128, output_tokens=64),
        )


def test_chunk_targets_shrink_for_table_dense_chapters_and_fit_prompt_budget():
    chapters = [
        ChapterNode(chapter_id=1, title="Prose", raw_text="Evidence and context. " * 100, word_count=300),
        ChapterNode(
            chapter_id=2,
            title="Tables",
            raw_text=("| column | value |\n| --- | --- |\n| row | 42 |\n" * 80),
            word_count=300,
            has_table=True,
        ),
    ]
    constitution = ConstraintAndCheckerCompiler().compile(
        ProcessInput(job_id="dynamic", file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE),
        BookCategory.POLITICAL,
        chapters,
        total_l0_chunks=2,
    )

    targets, reasons = AdaptivePyramidPlanner(WhitespaceCounter()).chunk_targets(
        chapters,
        constitution,
        _profile(input_tokens=900, output_tokens=128),
        base_target_tokens=400,
    )

    assert targets[2] < targets[1] <= 900
    assert all(64 <= target <= 900 for target in targets.values())
    assert "table" in reasons[2]


def test_chapter_manifest_rejects_duplicate_or_missing_chunk_references():
    with pytest.raises(ValidationError):
        ChapterManifest(
            schema_version=1,
            chapters=[
                {"chapter_id": 1, "order": 1, "title": "One", "chunk_ids": ["missing"]},
                {"chapter_id": 1, "order": 2, "title": "Duplicate", "chunk_ids": ["missing"]},
            ],
            source_chunk_ids=[],
        )


def test_process_v2_rejects_missing_context_profile_before_reading_input(tmp_path):
    result = process_document(
        ProcessInput(job_id="missing-profile", file_path=str(tmp_path / "not-created.txt"), mode=SummaryMode.QUICK_OVERVIEW),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True, pyramid_plan_version=2),
    )

    assert result.success is False
    assert result.early_status_code.value == 5
    assert "context profile" in (result.error_message or "").casefold()


def test_process_v2_rejects_a_profile_with_stale_prompt_versions_before_reading_input(tmp_path):
    profile = _profile().model_copy(
        update={
            "model_revision": DEFAULT_QWEN3_REVISION,
            "tokenizer_revision": DEFAULT_QWEN3_REVISION,
            "prompt_versions": {
                "extract": "extract_v1",
                "merge": "merge_v1",
                "compose": "compose_v2",
                "outline": "outline_v2",
            },
        }
    )
    profile_path = tmp_path / "stale-profile.json"
    profile_path.write_text(profile.model_dump_json(), encoding="utf-8")
    result = process_document(
        ProcessInput(
            job_id="stale-prompt-version",
            file_path=str(tmp_path / "input-does-not-exist.txt"),
            mode=SummaryMode.QUICK_OVERVIEW,
        ),
        settings=Settings(
            jobs_dir=tmp_path / "jobs",
            offline=True,
            pyramid_plan_version=2,
            pyramid_context_profile_path=profile_path,
        ),
    )

    assert result.success is False
    assert result.early_status_code.value == 5
    assert "prompt version" in (result.error_message or "")
    assert "stale" in (result.error_message or "")


def test_process_v2_publishes_valid_plan_and_manifest(tmp_path):
    source = tmp_path / "book.txt"
    source.write_text(("A chapter explains its central idea with examples and evidence. " * 40), encoding="utf-8")
    profile = _profile(input_tokens=1200, output_tokens=256).model_copy(
        update={
            "model_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
            "tokenizer_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        }
    )
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(profile.model_dump_json(), encoding="utf-8")
    settings = Settings(
        jobs_dir=tmp_path / "jobs",
        offline=True,
        target_chunk_tokens=128,
        pyramid_plan_version=2,
        pyramid_context_profile_path=profile_path,
    )

    class Counter(WhitespaceCounter):
        chat_template_sha256 = "a" * 64

    result = process_document(
        ProcessInput(
            job_id="adaptive-plan",
            file_path=str(source),
            mode=SummaryMode.BOOK_STRUCTURE,
            category_hint=BookCategory.POLITICAL,
        ),
        settings=settings,
        token_counter=Counter(),
    )

    assert result.success, result.error_message
    ledger = StaticMemoryManager.read_frontmatter(result.job_dir / "00_ACTIVE_LEDGER.md")
    assert ledger["pyramid_plan_version"] == 2
    manifest = ChapterManifest.model_validate_json(
        (result.job_dir / "pyramid/chapter_manifest.json").read_text(encoding="utf-8")
    )
    plan = PyramidPlan.model_validate_json(
        (result.job_dir / "pyramid/pyramid_plan.json").read_text(encoding="utf-8")
    )
    assert manifest.source_chunk_ids == plan.source_chunk_ids
    assert plan.profile_status == "provisional"
    assert plan.output_node_ids

    repeated = process_document(
        ProcessInput(
            job_id="adaptive-plan",
            file_path=str(source),
            mode=SummaryMode.BOOK_STRUCTURE,
            category_hint=BookCategory.POLITICAL,
        ),
        settings=settings,
    )
    assert repeated == result

    profile_path.write_text(profile.model_copy(update={"profile_id": "changed-profile"}).model_dump_json(), encoding="utf-8")
    conflicted = process_document(
        ProcessInput(
            job_id="adaptive-plan",
            file_path=str(source),
            mode=SummaryMode.BOOK_STRUCTURE,
            category_hint=BookCategory.POLITICAL,
        ),
        settings=settings,
    )
    assert conflicted.success is False
    assert conflicted.early_status_code.value == 5
    profile_path.write_text(profile.model_dump_json(), encoding="utf-8")

    class Client:
        def chat(self, messages, *, max_output_tokens):
            return "This chapter presents the main idea and supports it with source evidence."

    summary = SummaryOrchestrator(Counter(), Client()).run(result.job_dir)
    assert "## Document" in summary.final_text
    assert (result.job_dir / "pyramid/execution_plan.json").is_file()
    assert (result.job_dir / "pyramid/L4_drafts/L4_draft_v1.md").is_file()
    updated_ledger = StaticMemoryManager.read_frontmatter(result.job_dir / "00_ACTIVE_LEDGER.md")
    assert updated_ledger["current_seam"] == "SUMMARY_TO_FINISH"
    assert updated_ledger["summary_state"] == "completed_with_warning"
    assert updated_ledger["summary_status_code"] == 3


@pytest.mark.parametrize("mode", list(SummaryMode))
def test_process_v2_builds_and_recovers_mode_specific_handoff(tmp_path, mode):
    source = tmp_path / f"{mode.name.lower()}.txt"
    source.write_text("A central idea is developed through evidence and examples. " * 45, encoding="utf-8")
    profile = _profile(input_tokens=1200, output_tokens=256).model_copy(
        update={
            "model_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
            "tokenizer_revision": "1cfa9a7208912126459214e8b04321603b3df60c",
        }
    )
    profile_path = tmp_path / f"{mode.name.lower()}-profile.json"
    profile_path.write_text(profile.model_dump_json(), encoding="utf-8")
    settings = Settings(
        jobs_dir=tmp_path / "jobs",
        offline=True,
        target_chunk_tokens=128,
        pyramid_plan_version=2,
        pyramid_context_profile_path=profile_path,
    )

    class Counter(WhitespaceCounter):
        chat_template_sha256 = "a" * 64

    request = ProcessInput(
        job_id=f"mode-{mode.value}",
        file_path=str(source),
        mode=mode,
        category_hint=BookCategory.POLITICAL,
    )
    result = process_document(request, settings=settings, token_counter=Counter())

    assert result.success, result.error_message
    plan = PyramidPlan.model_validate_json(
        (result.job_dir / "pyramid/pyramid_plan.json").read_text(encoding="utf-8")
    )
    if mode is SummaryMode.QUICK_OVERVIEW:
        assert len(plan.output_node_ids) == 4
        assert plan.outline_node_id is None
    elif mode is SummaryMode.BOOK_STRUCTURE:
        assert len(plan.output_node_ids) == 1
        assert plan.outline_node_id is None
    else:
        assert plan.output_node_ids == []
        assert plan.outline_node_id is not None

    recovered = process_document(request, settings=settings)
    assert recovered == result
