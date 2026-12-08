import json
import hashlib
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
    RetentionCapacity,
    StatusCode,
    SummaryMode,
    TaskConstitution,
    TaskContextBudget,
)
from src.config.settings import DEFAULT_QWEN3_REVISION, Settings
from src.llm.pyramid_prompts import PyramidPromptBuilder
from src.memory.static_memory import StaticMemoryManager
from src.phase1_process.orchestrator import _limit_context_profile, _load_context_profile, process_document
from src.phase2_summary.orchestrator import SummaryOrchestrator
from src.phase2_summary.quality import SummaryCheckReport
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


def _calibrated_profile_data(*, sample_count: int = 20, observed_recall: float = 0.95):
    profile = _profile()
    budgets = dict(profile.task_budgets)
    budgets["merge"] = TaskContextBudget(
        max_input_tokens=900,
        max_new_tokens=256,
        output_token_levels=[128, 256],
        retention_capacities=[
            RetentionCapacity(
                max_input_tokens=512,
                max_required_units=4,
                output_tokens=128,
                observed_recall=observed_recall,
                sample_count=sample_count,
                max_fan_in=2,
                max_protected_references=1,
                max_requirements=1,
            )
        ],
    )
    return {
        **profile.model_dump(mode="python"),
        "status": "calibrated",
        "evaluation_run_id": "needle-seed-42",
        "held_out_run_id": "held-out-run-01",
        "calibration_report_path": "needle.summary.json",
        "calibration_report_sha256": "a" * 64,
        "held_out_report_path": "held_out.json",
        "held_out_report_sha256": "b" * 64,
        "task_budgets": budgets,
    }


def test_calibrated_profile_requires_twenty_successful_samples_per_retention_capacity():
    with pytest.raises(ValidationError, match="20"):
        ModelContextProfile.model_validate(_calibrated_profile_data(sample_count=19))

    valid = ModelContextProfile.model_validate(_calibrated_profile_data(sample_count=20))

    assert valid.status == "calibrated"


def test_calibrated_profile_requires_evaluation_and_held_out_report_references():
    profile_data = _calibrated_profile_data()
    profile_data["held_out_report_sha256"] = None

    with pytest.raises(ValidationError, match="held_out_report"):
        ModelContextProfile.model_validate(profile_data)


def test_legacy_v2_plan_fingerprint_remains_valid_after_optional_profile_fields_are_added():
    profile = _profile()
    legacy_profile = profile.model_dump(mode="json")
    for budget in legacy_profile["task_budgets"].values():
        budget.pop("output_token_levels")
        budget.pop("retention_capacities")
    for field in (
        "held_out_run_id",
        "calibration_report_path",
        "calibration_report_sha256",
        "held_out_report_path",
        "held_out_report_sha256",
    ):
        legacy_profile.pop(field)
    legacy_fingerprint = hashlib.sha256(
        json.dumps(legacy_profile, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    plan_data = {
        "mode": SummaryMode.BOOK_STRUCTURE,
        "profile": legacy_profile,
        "profile_fingerprint": legacy_fingerprint,
        "source_chunk_ids": [],
        "nodes": [],
        "output_node_ids": [],
    }

    restored = PyramidPlan.model_validate(plan_data)

    assert restored.profile_fingerprint == legacy_fingerprint
    assert PyramidPlan.model_validate_json(restored.model_dump_json()).profile_fingerprint == legacy_fingerprint


def test_context_profile_load_verifies_calibration_and_held_out_reports(tmp_path):
    profile_data = _calibrated_profile_data()
    profile = ModelContextProfile.model_validate(profile_data)
    expected_positions = [
        ("single", "10"),
        ("single", "50"),
        ("single", "90"),
        ("multi", "10+50+90"),
        ("multi_hop", "10+90"),
    ]
    groups = [
        {
            "task": task,
            "target_input_tokens": budget.max_input_tokens,
            "max_new_tokens": budget.max_new_tokens,
            "case_type": case_type,
            "position_class": position,
            "fan_in_count": 1,
            "protected_reference_count": 0,
            "requirement_count": 0,
            "sample_count": 20,
            "measured_count": 20,
            "accuracy": 0.95,
        }
        for task in ("extract", "merge", "compose")
        for budget in [profile.task_budgets[task]]
        for case_type, position in expected_positions
    ]
    groups.append(
        {
            "task": "merge",
            "target_input_tokens": 512,
            "max_new_tokens": 128,
            "case_type": "fan_in",
            "position_class": "2+p1+r1",
            "fan_in_count": 2,
            "protected_reference_count": 1,
            "requirement_count": 1,
            "sample_count": 20,
            "measured_count": 20,
            "accuracy": 0.95,
        }
    )
    needle_report = {
        "model": profile.model_name,
        "revision": profile.model_revision,
        "tokenizer": profile.tokenizer_name,
        "tokenizer_revision": profile.tokenizer_revision,
        "chat_template_sha256": profile.chat_template_sha256,
        "prompt_versions": profile.prompt_versions,
        "evaluation_run_id": profile.evaluation_run_id,
        "endpoint_context_tokens": profile.endpoint_context_tokens,
        "dry_run": False,
        "groups": groups,
    }
    held_out_report = {
        "schema_version": 1,
        "status": "passed",
        "profile_id": profile.profile_id,
        "model_name": profile.model_name,
        "model_revision": profile.model_revision,
        "tokenizer_name": profile.tokenizer_name,
        "tokenizer_revision": profile.tokenizer_revision,
        "chat_template_sha256": profile.chat_template_sha256,
        "calibration_config_fingerprint": profile.calibration_config_fingerprint(),
        "evaluation_run_id": profile.held_out_run_id,
        "groups": [
            {
                "genre": genre,
                "sample_count": 20,
                "required_idea_recall": 0.92,
                "best_baseline_recall": 0.93,
                "critical_failures": 0,
            }
            for genre in ("general_fiction", "political", "math_technical")
        ],
    }
    calibration_bytes = json.dumps(needle_report).encode("utf-8")
    held_out_bytes = json.dumps(held_out_report).encode("utf-8")
    profile_data.update(
        {
            "calibration_report_sha256": hashlib.sha256(calibration_bytes).hexdigest(),
            "held_out_report_sha256": hashlib.sha256(held_out_bytes).hexdigest(),
        }
    )
    profile_path = tmp_path / "context_profile.json"
    profile_path.write_text(ModelContextProfile.model_validate(profile_data).model_dump_json(), encoding="utf-8")
    (tmp_path / "needle.summary.json").write_bytes(calibration_bytes)
    (tmp_path / "held_out.json").write_bytes(held_out_bytes)

    settings = Settings(pyramid_plan_version=2, pyramid_context_profile_path=profile_path)

    assert _load_context_profile(settings).status == "calibrated"

    changed_context_profile = {
        **profile_data,
        "endpoint_context_tokens": profile.endpoint_context_tokens - 1,
    }
    profile_path.write_text(
        ModelContextProfile.model_validate(changed_context_profile).model_dump_json(), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="calibration_config_fingerprint"):
        _load_context_profile(settings)

    profile_path.write_text(ModelContextProfile.model_validate(profile_data).model_dump_json(), encoding="utf-8")

    incomplete_held_out = {**held_out_report, "groups": held_out_report["groups"][:2]}
    incomplete_bytes = json.dumps(incomplete_held_out).encode("utf-8")
    (tmp_path / "held_out.json").write_bytes(incomplete_bytes)
    profile_data["held_out_report_sha256"] = hashlib.sha256(incomplete_bytes).hexdigest()
    profile_path.write_text(ModelContextProfile.model_validate(profile_data).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one group for each required quality category"):
        _load_context_profile(settings)

    (tmp_path / "held_out.json").write_text(json.dumps({**held_out_report, "status": "failed"}), encoding="utf-8")
    profile_data["held_out_report_sha256"] = hashlib.sha256((tmp_path / "held_out.json").read_bytes()).hexdigest()
    profile_path.write_text(ModelContextProfile.model_validate(profile_data).model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="held-out report failed its quality gates"):
        _load_context_profile(settings)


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


def test_task_budget_keeps_measured_output_ladder_and_retention_limits():
    budget = TaskContextBudget(
        max_input_tokens=1200,
        max_new_tokens=512,
        output_token_levels=[128, 256, 512],
        retention_capacities=[
            RetentionCapacity(
                max_input_tokens=1024,
                max_required_units=8,
                output_tokens=256,
                observed_recall=0.97,
                sample_count=40,
            )
        ],
    )

    assert budget.output_token_levels == [128, 256, 512]
    assert budget.retention_capacities[0].max_required_units == 8


def test_task_budget_rejects_unmeasured_output_levels_above_the_task_cap():
    with pytest.raises(ValidationError, match="output token levels"):
        TaskContextBudget(
            max_input_tokens=1200,
            max_new_tokens=256,
            output_token_levels=[128, 512],
        )


def test_runtime_profile_limits_filter_out_unavailable_measured_capacities():
    profile = ModelContextProfile(
        profile_id="calibrated-runtime-limit",
        status="calibrated",
        model_name="Qwen/Qwen3-4B",
        model_revision="rev",
        tokenizer_name="Qwen/Qwen3-4B",
        tokenizer_revision="rev",
        chat_template_sha256="a" * 64,
        endpoint_context_tokens=2048,
        prompt_versions={"extract": "extract_v1", "merge": "merge_v2", "compose": "compose_v3"},
        task_budgets={
            task: TaskContextBudget(
                max_input_tokens=900,
                max_new_tokens=512,
                output_token_levels=[128, 256, 512],
                retention_capacities=(
                    [
                        RetentionCapacity(
                            max_input_tokens=512,
                            max_required_units=2,
                            output_tokens=128,
                            observed_recall=0.98,
                            sample_count=40,
                            max_fan_in=8,
                            max_protected_references=2,
                            max_requirements=2,
                        ),
                        RetentionCapacity(
                            max_input_tokens=700,
                            max_required_units=4,
                            output_tokens=256,
                            observed_recall=0.96,
                            sample_count=40,
                            max_fan_in=8,
                            max_protected_references=2,
                            max_requirements=4,
                        ),
                        RetentionCapacity(
                            max_input_tokens=900,
                            max_required_units=8,
                            output_tokens=512,
                            observed_recall=0.98,
                            sample_count=40,
                            max_fan_in=8,
                            max_protected_references=4,
                            max_requirements=8,
                        ),
                    ]
                    if task == "merge"
                    else []
                ),
            )
            for task in ("extract", "merge", "compose")
        },
        evaluation_run_id="needle-seed-42",
        held_out_run_id="held-out-run-01",
        calibration_report_path="needle.summary.json",
        calibration_report_sha256="c" * 64,
        held_out_report_path="held_out.json",
        held_out_report_sha256="d" * 64,
    )

    limited = _limit_context_profile(
        profile,
        Settings(max_model_len=1024, max_output_tokens=256),
    )
    unchanged = _limit_context_profile(
        profile,
        Settings(max_model_len=2048, max_output_tokens=512),
    )

    merge_budget = limited.task_budgets["merge"]
    assert limited.status == "provisional"
    assert unchanged.status == "calibrated"
    assert merge_budget.max_new_tokens == 256
    assert merge_budget.max_input_tokens == 768
    assert merge_budget.output_token_levels == [128, 256]
    assert [item.output_tokens for item in merge_budget.retention_capacities] == [128, 256]
    assert all(item.max_input_tokens <= 768 for item in merge_budget.retention_capacities)

    budgets_without_runtime_capacity = dict(profile.task_budgets)
    budgets_without_runtime_capacity["merge"] = TaskContextBudget(
        max_input_tokens=900,
        max_new_tokens=512,
        output_token_levels=[512],
        retention_capacities=[
            RetentionCapacity(
                max_input_tokens=900,
                max_required_units=8,
                output_tokens=512,
                observed_recall=0.98,
                sample_count=40,
                max_fan_in=8,
                max_protected_references=4,
                max_requirements=8,
            )
        ],
    )
    no_measured_runtime_capacity = profile.model_copy(update={"task_budgets": budgets_without_runtime_capacity})

    demoted = _limit_context_profile(
        no_measured_runtime_capacity,
        Settings(max_model_len=1024, max_output_tokens=256),
    )

    assert demoted.status == "provisional"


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


def test_summary_rejects_runtime_tokenizer_template_that_differs_from_process_profile():
    profile = _profile().model_copy(
        update={
            "model_revision": DEFAULT_QWEN3_REVISION,
            "tokenizer_revision": DEFAULT_QWEN3_REVISION,
            "chat_template_sha256": "a" * 64,
        }
    )

    class RuntimeCounter:
        tokenizer_name = "Qwen/Qwen3-4B"
        tokenizer_revision = DEFAULT_QWEN3_REVISION
        chat_template_sha256 = "b" * 64

    class RuntimeClient:
        model = "Qwen/Qwen3-4B"
        model_revision = DEFAULT_QWEN3_REVISION

    with pytest.raises(SummaryExecutionError, match="chat_template_sha256"):
        SummaryOrchestrator._validate_runtime_identity(profile, RuntimeCounter(), RuntimeClient())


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
    assert updated_ledger["current_phase"] == "SUMMARY"
    assert updated_ledger["current_seam"] == "SUMMARY_REVIEW"
    assert updated_ledger["summary_state"] == "needs_review"
    assert updated_ledger["summary_status_code"] == 3
    report_path = result.job_dir / updated_ledger["summary_check_path"]
    report = SummaryCheckReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert report.verdict == "needs_review"
    assert report.structure_passed is True
    assert report.length.actual < report.length.minimum
    assert report.draft_path == updated_ledger["summary_draft_path"]
    assert hashlib.sha256((result.job_dir / report.draft_path).read_bytes()).hexdigest() == report.draft_sha256
    assert hashlib.sha256((result.job_dir / "pyramid/execution_plan.json").read_bytes()).hexdigest() == report.execution_plan_sha256


def test_summary_recovers_before_ledger_commit_and_reuses_the_validated_package(tmp_path, monkeypatch):
    source = tmp_path / "book.txt"
    source.write_text("A chapter explains its central idea with examples and evidence. " * 40, encoding="utf-8")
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
        pyramid_plan_version=2,
        pyramid_context_profile_path=profile_path,
    )

    class Counter(WhitespaceCounter):
        chat_template_sha256 = "a" * 64

    processed = process_document(
        ProcessInput(
            job_id="validated-summary",
            file_path=str(source),
            mode=SummaryMode.BOOK_STRUCTURE,
            category_hint=BookCategory.POLITICAL,
            user_prompt="Summarize around 100 words. Include the central idea.",
        ),
        settings=settings,
        token_counter=Counter(),
    )
    assert processed.success, processed.error_message

    class ValidatingClient:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, *, max_output_tokens):
            self.calls += 1
            system = messages[0]["content"]
            if "QUALITY_CHECK" in system:
                payload = json.loads(messages[-1]["content"])
                source_path = next(
                    path for path in payload["allowed_source_paths"] if path.startswith("pyramid/L0_chunks/")
                )
                requirements = [
                    {
                        "requirement_id": item["requirement_id"],
                        "status": "verified",
                        "source_refs": [source_path],
                        "note": "Located in the supplied source evidence.",
                    }
                    for item in payload["requirements"]
                ]
                source_evidence = next(
                    item
                    for item in payload["evidence"]
                    if item["kind"] == "source_chunk" and item["text"].strip()
                )
                reviewed_units = [
                    {
                        "unit_id": item["unit_id"],
                        "draft_quote": item["text"],
                        "contains_factual_claims": True,
                    }
                    for item in payload["review_units"]
                ]
                return json.dumps(
                    {
                        "reviewed_units": reviewed_units,
                        "claims": [
                            {
                                "draft_unit_id": item["unit_id"],
                                "claim": item["text"],
                                "status": "supported",
                                "evidence": [
                                    {
                                        "source_ref": source_evidence["source_path"],
                                        "quote": source_evidence["text"].strip()[:80],
                                    }
                                ],
                            }
                            for item in payload["review_units"]
                        ],
                        "requirements": requirements,
                        "verified_sources": [
                            {
                                "requirement_id": item["requirement_id"],
                                "source_path": source_path,
                                "locator": {"chunk_id": source_path.rsplit("/", 1)[-1].removesuffix(".md")},
                            }
                            for item in payload["requirements"]
                        ],
                        "findings": [],
                    }
                )
            return " ".join(["A central idea is explained with evidence, examples, and clear consequences for the reader."] * 7)

    client = ValidatingClient()
    publish = SummaryOrchestrator._mark_summary_published

    def interrupt_before_ledger(*_args):
        raise RuntimeError("simulated interruption before ledger commit")

    monkeypatch.setattr(SummaryOrchestrator, "_mark_summary_published", staticmethod(interrupt_before_ledger))
    with pytest.raises(RuntimeError, match="before ledger commit"):
        SummaryOrchestrator(Counter(), client).run(processed.job_dir)
    interrupted_ledger = StaticMemoryManager.read_frontmatter(processed.job_dir / "00_ACTIVE_LEDGER.md")
    assert interrupted_ledger["current_seam"] == "PROCESS_TO_SUMMARY"
    assert (processed.job_dir / "pyramid/summary_check.json").is_file()
    prepared_report_path = processed.job_dir / "pyramid/summary_check.json"
    prepared_report_bytes = prepared_report_path.read_bytes()
    inconsistent_report = json.loads(prepared_report_bytes)
    inconsistent_report["findings"].append(
        {
            "severity": "blocking",
            "code": "test_inconsistent_verdict",
            "message": "A blocking finding cannot coexist with a passing verdict.",
        }
    )
    prepared_report_path.write_text(json.dumps(inconsistent_report), encoding="utf-8")
    with pytest.raises(SummaryExecutionError, match="check report is invalid"):
        SummaryOrchestrator(Counter(), client).run(processed.job_dir)
    prepared_report_path.write_bytes(prepared_report_bytes)
    calls_before_recovery = client.calls

    monkeypatch.setattr(SummaryOrchestrator, "_mark_summary_published", staticmethod(publish))
    summary = SummaryOrchestrator(Counter(), client).run(processed.job_dir)
    assert client.calls == calls_before_recovery
    assert "## Document" in summary.final_text
    ledger_path = processed.job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    assert ledger["current_phase"] == "FINISH"
    assert ledger["current_seam"] == "SUMMARY_TO_FINISH"
    assert ledger["summary_state"] == "completed_with_warning"
    report_path = processed.job_dir / ledger["summary_check_path"]
    report = SummaryCheckReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert report.verdict == "passed_with_warning"
    assert all(item.status == "verified" for item in report.requirements)
    assert report.claims
    assert all(item.status == "supported" and item.evidence for item in report.claims)
    assert report.verified_sources
    assert hashlib.sha256((processed.job_dir / report.draft_path).read_bytes()).hexdigest() == report.draft_sha256
    assert hashlib.sha256((processed.job_dir / "pyramid/execution_plan.json").read_bytes()).hexdigest() == report.execution_plan_sha256
    assert ledger["summary_check_sha256"] == hashlib.sha256(report_path.read_bytes()).hexdigest()

    report_bytes = report_path.read_bytes()
    tampered_report = json.loads(report_bytes)
    warning = next(item for item in tampered_report["findings"] if item["severity"] == "warning")
    warning["message"] += " edited after publication"
    report_path.write_text(json.dumps(tampered_report), encoding="utf-8")
    with pytest.raises(SummaryExecutionError, match="published Summary check report fingerprint"):
        SummaryOrchestrator(Counter(), client).run(processed.job_dir)
    report_path.write_bytes(report_bytes)

    first_call_count = client.calls
    repeated = SummaryOrchestrator(Counter(), client).run(processed.job_dir)
    assert client.calls == first_call_count
    assert repeated.final_text == summary.final_text
    progress = (processed.job_dir / "03_PROGRESS_AND_STRIKES.md").read_text(encoding="utf-8")
    assert progress.count("## Phase 2 Summary") == 1

    legacy_ledger_path = processed.job_dir / "00_ACTIVE_LEDGER.md"
    legacy_metadata = StaticMemoryManager.read_frontmatter(legacy_ledger_path)
    for key in (
        "summary_check_path",
        "summary_check_sha256",
        "summary_draft_path",
        "summary_verdict",
        "summary_warning_count",
    ):
        legacy_metadata.pop(key, None)
    legacy_body = SummaryOrchestrator._markdown_body(legacy_ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(legacy_ledger_path, legacy_metadata, legacy_body)
    (processed.job_dir / "pyramid/summary_check.json").unlink()
    calls_before_legacy_recheck = client.calls
    legacy_rechecked = SummaryOrchestrator(Counter(), client).run(processed.job_dir)
    assert client.calls > calls_before_legacy_recheck
    assert legacy_rechecked.final_text == summary.final_text
    ledger = StaticMemoryManager.read_frontmatter(legacy_ledger_path)
    assert ledger["summary_check_path"] == "pyramid/summary_check.json"
    report = SummaryCheckReport.model_validate_json(
        (processed.job_dir / ledger["summary_check_path"]).read_text(encoding="utf-8")
    )
    first_call_count = client.calls

    plan = PyramidPlan.model_validate_json(
        (processed.job_dir / "pyramid/pyramid_plan.json").read_text(encoding="utf-8")
    )
    source_chunk_path = processed.job_dir / f"pyramid/L0_chunks/{plan.source_chunk_ids[0]}.md"
    source_chunk_bytes = source_chunk_path.read_bytes()
    changed_source = source_chunk_bytes.replace(b"central idea", b"central fact", 1)
    source_chunk_path.write_bytes(changed_source)
    with pytest.raises(SummaryExecutionError, match="changed Process handoff"):
        SummaryOrchestrator(Counter(), client).run(processed.job_dir)
    source_chunk_path.write_bytes(source_chunk_bytes)
    assert client.calls == first_call_count

    draft_path = processed.job_dir / report.draft_path
    draft_path.write_text(draft_path.read_text(encoding="utf-8") + "tampered", encoding="utf-8")
    with pytest.raises(SummaryExecutionError, match="draft fingerprint"):
        SummaryOrchestrator(Counter(), client).run(processed.job_dir)
    assert client.calls == first_call_count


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
