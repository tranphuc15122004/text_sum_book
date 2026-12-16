from enum import IntEnum, StrEnum
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator


class StatusCode(IntEnum):
    UNSUMMARIZABLE = 0
    LENGTH_ERROR = 1
    SUCCESS = 2
    SUCCESS_WITH_WARNING = 3
    FILE_OR_OCR_ERROR = 4
    SYSTEM_OR_MODEL_ERROR = 5


class BookCategory(StrEnum):
    POLITICAL = "political"
    GENERAL_FICTION = "general_fiction"
    MATH_TECHNICAL = "math_technical"
    AUTO = "auto"


class SummaryMode(IntEnum):
    QUICK_OVERVIEW = 1
    BOOK_STRUCTURE = 2
    SYNTHESIZED_STRUCTURE = 3
    QUERY_FOCUSED = 4


class ProcessInput(BaseModel):
    job_id: str
    file_path: str
    mode: SummaryMode
    user_prompt: str | None = None
    category_hint: BookCategory = BookCategory.AUTO
    min_input_words: int = Field(default=150, ge=0)
    max_input_words: int = Field(default=120_000, gt=0)

class DocumentPage(BaseModel):
    page_number: int
    text: str
    source: str
    warnings: list[str] = Field(default_factory=list)


class RawDocument(BaseModel):
    source_path: Path
    pages: list[DocumentPage]
    outline: list[str] = Field(default_factory=list)
    printed_toc: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class ChapterNode(BaseModel):
    chapter_id: int
    title: str
    level: int = 2
    raw_text: str
    word_count: int
    has_math: bool = False
    has_table: bool = False
    part_title: str | None = None
    inferred: bool = False
    page_start: int | None = None
    page_end: int | None = None
    section_role: Literal["front_matter", "body", "back_matter", "appendix"] = "body"


class L0ChunkMeta(BaseModel):
    node_id: str
    chapter_id: int
    chapter_title: str
    chunk_index_in_chapter: int
    total_chunks_in_chapter: int
    active_subheading: str | None = None
    file_rel_path: str
    word_count: int
    body_token_count: int
    l1_prompt_token_count: int
    content_char_count: int | None = Field(default=None, ge=0)
    protected_source_refs: list[str] = Field(default_factory=list)
    deferred_source_refs: list[str] = Field(default_factory=list)
    has_math: bool
    has_table: bool
    warnings: list[str] = Field(default_factory=list)
    page_start: int | None = None
    page_end: int | None = None
    contextual_header: str | None = None


class L0Chunk(BaseModel):
    metadata: L0ChunkMeta
    content: str
    context_envelope: str


class RetentionCapacity(BaseModel):
    """Measured output capacity for a prompt size and source-fact load."""

    max_input_tokens: int = Field(gt=0)
    max_required_units: int = Field(gt=0)
    output_tokens: int = Field(gt=0)
    observed_recall: float = Field(ge=0, le=1)
    sample_count: int = Field(gt=0)
    max_fan_in: int | None = Field(default=None, gt=0)
    max_protected_references: int | None = Field(default=None, ge=0)
    max_requirements: int | None = Field(default=None, ge=0)


class TaskContextBudget(BaseModel):
    max_input_tokens: int = Field(gt=0)
    max_new_tokens: int = Field(gt=0)
    output_token_levels: list[int] = Field(default_factory=list)
    retention_capacities: list[RetentionCapacity] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_output_capacities(self) -> "TaskContextBudget":
        if self.output_token_levels != sorted(set(self.output_token_levels)):
            raise ValueError("output token levels must be unique and sorted in ascending order")
        if any(level < 1 or level > self.max_new_tokens for level in self.output_token_levels):
            raise ValueError("output token levels must be positive and within the task output cap")
        if any(item.output_tokens > self.max_new_tokens for item in self.retention_capacities):
            raise ValueError("retention capacity output tokens exceed the task output cap")
        if self.output_token_levels and any(
            item.output_tokens not in self.output_token_levels for item in self.retention_capacities
        ):
            raise ValueError("retention capacities must use a measured output token level")
        return self


class ModelContextProfile(BaseModel):
    """Measured or explicitly provisional token limits for one model/template."""

    profile_id: str = Field(min_length=1)
    status: Literal["provisional", "calibrated"]
    model_name: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    tokenizer_name: str = Field(min_length=1)
    tokenizer_revision: str = Field(min_length=1)
    chat_template_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    endpoint_context_tokens: int = Field(gt=0)
    prompt_versions: dict[str, str]
    task_budgets: dict[str, TaskContextBudget]
    evaluation_run_id: str | None = None
    held_out_run_id: str | None = None
    calibration_report_path: str | None = None
    calibration_report_sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")
    held_out_report_path: str | None = None
    held_out_report_sha256: str | None = Field(default=None, pattern=r"^[0-9a-fA-F]{64}$")

    @model_validator(mode="after")
    def validate_task_budgets(self) -> "ModelContextProfile":
        if self.endpoint_context_tokens <= max(
            (budget.max_new_tokens for budget in self.task_budgets.values()),
            default=0,
        ):
            raise ValueError("endpoint context must leave room for prompt tokens")
        if self.status == "calibrated":
            required = {"extract", "merge", "compose"}
            missing = sorted(required - self.task_budgets.keys())
            missing_prompts = sorted(required - self.prompt_versions.keys())
            if missing or missing_prompts:
                raise ValueError(
                    "calibrated profile requires extract, merge, and compose budgets and prompt versions"
                )
            missing_evidence = [
                name
                for name in (
                    "evaluation_run_id",
                    "held_out_run_id",
                    "calibration_report_path",
                    "calibration_report_sha256",
                    "held_out_report_path",
                    "held_out_report_sha256",
                )
                if not getattr(self, name)
            ]
            if missing_evidence:
                raise ValueError(
                    "calibrated profile requires evaluation and held-out report references: "
                    + ", ".join(missing_evidence)
                )
            merge_budget = self.task_budgets["merge"]
            if not merge_budget.retention_capacities:
                raise ValueError("calibrated profile requires measured merge retention capacities")
            for capacity in merge_budget.retention_capacities:
                if capacity.sample_count < 20:
                    raise ValueError("calibrated merge retention capacities require at least 20 samples")
                if capacity.observed_recall < 0.95:
                    raise ValueError("calibrated merge retention capacities require at least 95% recall")
                if any(
                    value is None
                    for value in (
                        capacity.max_fan_in,
                        capacity.max_protected_references,
                        capacity.max_requirements,
                    )
                ):
                    raise ValueError("calibrated merge retention capacities require all measured load dimensions")
        return self

    def fingerprint(self) -> str:
        payload = self.model_dump(mode="json")
        for field_name in (
            "held_out_run_id",
            "calibration_report_path",
            "calibration_report_sha256",
            "held_out_report_path",
            "held_out_report_sha256",
        ):
            if payload[field_name] is None:
                payload.pop(field_name)
        # These fields were added after Process v2 plans were persisted. An
        # empty value means the old schema's default behavior and must retain
        # the original fingerprint; measured, non-empty capacities remain
        # part of the profile identity.
        for budget in payload.get("task_budgets", {}).values():
            for field_name in ("output_token_levels", "retention_capacities"):
                if not budget.get(field_name):
                    budget.pop(field_name, None)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def calibration_config_fingerprint(self) -> str:
        payload = {
            "profile_id": self.profile_id,
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_revision": self.tokenizer_revision,
            "chat_template_sha256": self.chat_template_sha256,
            "endpoint_context_tokens": self.endpoint_context_tokens,
            "prompt_versions": self.prompt_versions,
            "task_budgets": {
                task: budget.model_dump(mode="json")
                for task, budget in sorted(self.task_budgets.items())
            },
            "evaluation_run_id": self.evaluation_run_id,
            "held_out_run_id": self.held_out_run_id,
        }
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode()).hexdigest()


class HeldOutQualityGroup(BaseModel):
    genre: Literal["general_fiction", "political", "math_technical"]
    sample_count: int = Field(ge=20)
    required_idea_recall: float = Field(ge=0, le=1)
    best_baseline_recall: float = Field(ge=0, le=1)
    critical_failures: int = Field(ge=0)


class HeldOutPyramidReport(BaseModel):
    schema_version: Literal[1] = 1
    status: Literal["passed"]
    profile_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    model_revision: str = Field(min_length=1)
    tokenizer_name: str = Field(min_length=1)
    tokenizer_revision: str = Field(min_length=1)
    chat_template_sha256: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    calibration_config_fingerprint: str = Field(pattern=r"^[0-9a-fA-F]{64}$")
    evaluation_run_id: str = Field(min_length=1)
    groups: list[HeldOutQualityGroup] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_quality_gates(self) -> "HeldOutPyramidReport":
        required_genres = {"general_fiction", "political", "math_technical"}
        observed_genres = {group.genre for group in self.groups}
        if observed_genres != required_genres or len(self.groups) != len(required_genres):
            raise ValueError(
                "held-out report must contain exactly one group for each required quality category"
            )
        for group in self.groups:
            if group.critical_failures:
                raise ValueError(f"held-out group {group.genre} contains critical failures")
            if group.required_idea_recall < 0.90:
                raise ValueError(f"held-out group {group.genre} is below the 90% idea-recall gate")
            if group.required_idea_recall < group.best_baseline_recall - 0.02:
                raise ValueError(f"held-out group {group.genre} regressed more than two points from baseline")
        return self

class SectionBudget(BaseModel):
    section_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    weight: float = Field(gt=0)
    word_min: int = Field(ge=1)
    word_max: int = Field(ge=1)
    token_min: int | None = Field(default=None, ge=1)
    token_max: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_ranges(self) -> "SectionBudget":
        if self.word_max < self.word_min:
            raise ValueError("section word budget max must be at least its min")
        if self.token_min is not None and self.token_max is not None and self.token_max < self.token_min:
            raise ValueError("section token budget max must be at least its min")
        return self


class ChapterManifestEntry(BaseModel):
    chapter_id: int
    order: int = Field(ge=1)
    title: str = Field(min_length=1)
    inferred: bool = False
    chunk_ids: list[str]
    protected_source_refs: list[str] = Field(default_factory=list)
    deferred_source_refs: list[str] = Field(default_factory=list)


class ChapterManifest(BaseModel):
    schema_version: Literal[1] = 1
    chapters: list[ChapterManifestEntry]
    source_chunk_ids: list[str]

    @model_validator(mode="after")
    def validate_references(self) -> "ChapterManifest":
        chapter_ids = [entry.chapter_id for entry in self.chapters]
        orders = [entry.order for entry in self.chapters]
        if len(chapter_ids) != len(set(chapter_ids)):
            raise ValueError("chapter manifest contains duplicate chapter ids")
        if orders != list(range(1, len(orders) + 1)):
            raise ValueError("chapter manifest order must be contiguous and source ordered")
        if len(self.source_chunk_ids) != len(set(self.source_chunk_ids)):
            raise ValueError("chapter manifest contains duplicate source chunk ids")
        referenced = [chunk_id for entry in self.chapters for chunk_id in entry.chunk_ids]
        if len(referenced) != len(set(referenced)):
            raise ValueError("chapter manifest assigns a source chunk more than once")
        if set(referenced) != set(self.source_chunk_ids):
            raise ValueError("chapter manifest chunk references do not match source_chunk_ids")
        return self


class PyramidNodePlan(BaseModel):
    node_id: str = Field(min_length=1)
    operation: Literal["extract", "merge", "compose", "assemble"]
    prompt_version: str | None = None
    child_ids: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    chapter_ids: list[int] = Field(default_factory=list)
    protected_source_refs: list[str] = Field(default_factory=list)
    deferred_source_refs: list[str] = Field(default_factory=list)
    requirement_ids: list[str] = Field(default_factory=list)
    input_cap: int | None = Field(default=None, gt=0)
    estimated_input_tokens: int = Field(default=0, ge=0)
    reserved_output_tokens: int = Field(default=0, ge=0)
    estimated_output_tokens: int = Field(default=0, ge=0)
    level: int = Field(default=0, ge=0)
    section_id: str | None = None
    section_title: str | None = None
    word_min: int | None = Field(default=None, ge=0)
    word_max: int | None = Field(default=None, ge=1)
    token_min: int | None = Field(default=None, ge=0)
    token_max: int | None = Field(default=None, ge=1)
    route_reason: str = ""
    retention_required_units: int | None = Field(default=None, ge=0)
    retention_output_tokens: int | None = Field(default=None, gt=0)
    retention_decision: str = ""


def _merge_depth_from_nodes(nodes: object) -> int:
    if not isinstance(nodes, list):
        return 0
    levels: list[int] = []
    for node in nodes:
        if isinstance(node, PyramidNodePlan):
            operation, level = node.operation, node.level
        elif isinstance(node, dict):
            operation, level = node.get("operation"), node.get("level", 0)
        else:
            continue
        if operation == "merge" and isinstance(level, int):
            levels.append(level)
    return max(levels, default=0)


class PyramidPlan(BaseModel):
    schema_version: Literal[2] = 2
    mode: SummaryMode
    profile: ModelContextProfile
    profile_fingerprint: str
    source_chunk_ids: list[str]
    nodes: list[PyramidNodePlan]
    output_node_ids: list[str] = Field(default_factory=list)
    outline_node_id: str | None = None
    max_intermediate_levels: int = Field(default=0, ge=0)
    chunk_target_tokens_by_chapter: dict[int, int] = Field(default_factory=dict)
    chunk_target_reasons: dict[int, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def infer_merge_depth(cls, values: object) -> object:
        if isinstance(values, dict) and "max_intermediate_levels" not in values:
            values = dict(values)
            values["max_intermediate_levels"] = _merge_depth_from_nodes(values.get("nodes"))
        return values

    @model_validator(mode="after")
    def validate_graph(self) -> "PyramidPlan":
        if self.profile.fingerprint() != self.profile_fingerprint:
            raise ValueError("pyramid plan profile fingerprint does not match embedded profile")
        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("pyramid plan contains duplicate node ids")
        by_id = {node.node_id: node for node in self.nodes}
        for node in self.nodes:
            missing = set(node.child_ids) - by_id.keys()
            if missing:
                raise ValueError(f"pyramid node {node.node_id} references missing children")
            if node.operation == "merge" and node.level > self.max_intermediate_levels:
                raise ValueError("pyramid plan understates its maximum intermediate reduction level")
        if set(self.output_node_ids) - by_id.keys():
            raise ValueError("pyramid plan references a missing output node")
        if self.outline_node_id is not None and self.outline_node_id not in by_id:
            raise ValueError("pyramid plan references a missing outline node")
        self._assert_acyclic(by_id)
        return self

    @staticmethod
    def _assert_acyclic(by_id: dict[str, PyramidNodePlan]) -> None:
        visiting: set[str] = set()
        visited: set[str] = set()

        def visit(node_id: str) -> None:
            if node_id in visiting:
                raise ValueError("pyramid plan graph contains a cycle")
            if node_id in visited:
                return
            visiting.add(node_id)
            for child_id in by_id[node_id].child_ids:
                visit(child_id)
            visiting.remove(node_id)
            visited.add(node_id)

        for node_id in by_id:
            visit(node_id)

    @property
    def profile_status(self) -> str:
        return self.profile.status

    def get_node(self, node_id: str) -> PyramidNodePlan:
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        raise KeyError(node_id)

    def source_chunks_for(self, node_id: str) -> list[str]:
        by_id = {node.node_id: node for node in self.nodes}
        found: set[str] = set()

        def visit(current_id: str) -> None:
            node = by_id[current_id]
            found.update(node.source_chunk_ids)
            for child_id in node.child_ids:
                visit(child_id)

        visit(node_id)
        return [source_id for source_id in self.source_chunk_ids if source_id in found]


class PyramidExecutionPlan(BaseModel):
    schema_version: Literal[2] = 2
    revision: int = Field(default=1, ge=1)
    max_intermediate_levels: int = Field(default=0, ge=0)
    process_plan_fingerprint: str = Field(min_length=1)
    nodes: list[PyramidNodePlan] = Field(default_factory=list)
    output_node_ids: list[str] = Field(default_factory=list)
    replan_reasons: list[str] = Field(default_factory=list)
    result_fingerprints: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def infer_merge_depth(cls, values: object) -> object:
        if isinstance(values, dict) and "max_intermediate_levels" not in values:
            values = dict(values)
            values["max_intermediate_levels"] = _merge_depth_from_nodes(values.get("nodes"))
        return values

    @model_validator(mode="after")
    def validate_merge_depth(self) -> "PyramidExecutionPlan":
        if any(
            node.operation == "merge" and node.level > self.max_intermediate_levels
            for node in self.nodes
        ):
            raise ValueError("pyramid execution plan understates its maximum intermediate reduction level")
        return self


class AdaptivePyramidPlan(BaseModel):
    use_l2_chapters: bool
    use_l3_clusters: bool
    cluster_size: int = 5
    route_description: str


class TaskConstitution(BaseModel):
    immutable: bool = True
    mode: SummaryMode
    detected_category: BookCategory
    tone_profile: str
    target_word_min: int
    target_word_max: int
    target_token_min: int | None = None
    target_token_max: int | None = None
    length_unit_priority: str = "words"
    per_section_word_min: int
    per_section_word_max: int
    section_budgets: list[SectionBudget] = Field(default_factory=list)
    l1_chunk_target_words: int = 220
    l2_chapter_target_words: int = 320
    l3_cluster_target_words: int = 480
    must_preserve_formulas: bool
    must_preserve_tables: bool
    user_requirements: list[dict[str, str]] = Field(default_factory=list)
    required_chapters: list[dict[str, str | int]] = Field(default_factory=list)
    pyramid_plan: AdaptivePyramidPlan
    max_strikes_per_issue: int = 3
    warnings: list[str] = Field(default_factory=list)


class Phase1Result(BaseModel):
    job_id: str
    success: bool
    early_status_code: StatusCode | None = None
    error_message: str | None = None
    job_dir: Path | None = None
    total_clean_words: int = 0
    total_chapters: int = 0
    total_l0_chunks: int = 0
    constitution: TaskConstitution | None = None

