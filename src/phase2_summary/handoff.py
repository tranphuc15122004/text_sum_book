"""Shared validation and loading for the published Phase 2 handoff."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import (
    ChapterManifest,
    L0Chunk,
    PyramidExecutionPlan,
    PyramidPlan,
    TaskConstitution,
)
from src.phase1_process.orchestrator import _validate_completed_handoff
from src.markdown_utils import (
    markdown_code_line_ranges,
    markdown_heading_text,
    markdown_headings,
    markdown_line_offsets,
    markdown_splitlines,
    markdown_without_code_blocks,
)
from src.phase2_summary.pyramid_executor import SummaryExecutionError, SummaryExecutionResult
from src.phase2_summary.quality import SummaryCheckReport, SummaryQualityController


@dataclass(slots=True)
class ProcessHandoff:
    constitution: TaskConstitution
    manifest: ChapterManifest
    plan: PyramidPlan
    chunks: dict[str, L0Chunk]
    fingerprint: str


@dataclass(slots=True)
class ValidatedSummaryPackage:
    result: SummaryExecutionResult
    report: SummaryCheckReport
    process: ProcessHandoff
    report_bytes: bytes
    report_sha256: str
    draft_bytes: bytes
    draft_sha256: str
    draft_path: Path
    report_path: Path
    section_texts: dict[str, str]


_PRESERVED_BLOCK = re.compile(
    r"(?ms)^<!-- TEXTSUM_PRESERVED_SOURCE: ([^\n]+) -->\n\n"
    r"\*\*Source:\*\* `([^`]+)`\n\n(.*?)\n\n"
    r"<!-- /TEXTSUM_PRESERVED_SOURCE -->"
)
_TRACE = re.compile(r"(?m)^<!-- source: [^\n]* -->[ \t]*\n?")


def load_process_handoff(job_dir: Path, ledger: dict[str, Any]) -> ProcessHandoff:
    job_root = job_dir.expanduser().resolve()
    errors = _validate_completed_handoff(job_root, ledger)
    if errors:
        raise SummaryExecutionError("Process handoff failed validation: " + "; ".join(errors))
    if int(ledger.get("pyramid_plan_version", 1)) != 2:
        raise SummaryExecutionError("adaptive Summary requires a Process handoff with pyramid plan version 2")
    try:
        constitution_path = _require_file(job_root, "01_TASK_CONSTITUTION.md")
        manifest_path = _require_file(job_root, "pyramid/chapter_manifest.json")
        plan_path = _require_file(job_root, "pyramid/pyramid_plan.json")
        constitution = TaskConstitution.model_validate(StaticMemoryManager.read_frontmatter(constitution_path))
        manifest = ChapterManifest.model_validate_json(manifest_path.read_bytes())
        plan = PyramidPlan.model_validate_json(plan_path.read_bytes())
        if manifest.source_chunk_ids != plan.source_chunk_ids:
            raise SummaryExecutionError("Process manifest and pyramid plan disagree on source chunk order")
        chunks: dict[str, L0Chunk] = {}
        for node_id in plan.source_chunk_ids:
            relative = f"pyramid/L0_chunks/{node_id}.md"
            path = _require_file(job_root, relative)
            chunk = StaticMemoryManager.read_l0_chunk(path)
            if chunk.metadata.node_id != node_id or chunk.metadata.file_rel_path != relative:
                raise SummaryExecutionError(f"L0 source chunk {node_id} has inconsistent metadata")
            chunks[node_id] = chunk
        fingerprint = handoff_fingerprint(job_root, plan, chunks)
    except SummaryExecutionError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        raise SummaryExecutionError(f"Could not load the Process v2 handoff: {error}") from error
    return ProcessHandoff(constitution, manifest, plan, chunks, fingerprint)


def load_validated_summary_package(
    job_dir: Path,
    ledger: dict[str, Any],
    process: ProcessHandoff,
    *,
    allow_prepared: bool = True,
    allow_review: bool = False,
) -> ValidatedSummaryPackage | None:
    """Read and verify one published or recoverable Summary package.

    ``None`` means the report is legacy or the package is not yet published;
    a present artifact with a bad hash or inconsistent contents is an error.
    """
    job_root = job_dir.expanduser().resolve()
    seam = ledger.get("current_seam")
    review = seam == "SUMMARY_REVIEW"
    published = seam in {"SUMMARY_TO_FINISH", "FINISH_COMPLETE"} or (review and allow_review)
    if review and not allow_review:
        return None
    if not published and not allow_prepared:
        return None
    if not published and seam not in {"PROCESS_TO_SUMMARY", None}:
        return None

    relative_report = ledger.get("summary_check_path") if published else "pyramid/summary_check.json"
    if not isinstance(relative_report, str) or not relative_report:
        return None
    report_path = _safe_artifact_path(job_root, relative_report)
    if report_path is None or relative_report != "pyramid/summary_check.json":
        raise SummaryExecutionError("published Summary check report path is missing or unsafe")
    if report_path.is_symlink() or not report_path.is_file():
        if published:
            raise SummaryExecutionError("published Summary check report is missing or unsafe")
        return None
    try:
        report_bytes = report_path.read_bytes()
    except OSError as error:
        raise SummaryExecutionError("published Summary check report cannot be read") from error
    report_sha256 = hashlib.sha256(report_bytes).hexdigest()
    expected_report_sha256 = ledger.get("summary_check_sha256") if published else None
    if published:
        if expected_report_sha256 is None:
            return None
        if not isinstance(expected_report_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_report_sha256):
            raise SummaryExecutionError("published Summary report fingerprint is malformed")
        if report_sha256 != expected_report_sha256:
            raise SummaryExecutionError("published Summary check report fingerprint does not match its ledger")

    try:
        report = SummaryCheckReport.model_validate_json(report_bytes)
    except ValueError as error:
        raise SummaryExecutionError(f"Summary check report is invalid: {error}") from error
    if (
        report.quality_version != SummaryQualityController.VERSION
        and seam not in {"FINISH_COMPLETE", "SUMMARY_REVIEW"}
    ):
        return None

    execution_path = _require_file(job_root, "pyramid/execution_plan.json")
    draft_path = _safe_artifact_path(job_root, report.draft_path)
    if (
        draft_path is None
        or not report.draft_path.startswith("pyramid/L4_drafts/")
        or draft_path.is_symlink()
        or not draft_path.is_file()
    ):
        raise SummaryExecutionError("published Summary package contains a missing or unsafe draft")
    try:
        execution_bytes = execution_path.read_bytes()
        draft_bytes = draft_path.read_bytes()
    except OSError as error:
        raise SummaryExecutionError("published Summary artifacts cannot be read") from error
    draft_sha256 = hashlib.sha256(draft_bytes).hexdigest()
    if hashlib.sha256(execution_bytes).hexdigest() != report.execution_plan_sha256:
        raise SummaryExecutionError("published execution plan fingerprint does not match its check report")
    if draft_sha256 != report.draft_sha256:
        raise SummaryExecutionError("prepared draft fingerprint does not match its check report")
    expected_plan_fingerprint = hashlib.sha256(
        process.plan.model_dump_json(exclude_none=False).encode("utf-8")
    ).hexdigest()
    if report.process_plan_fingerprint != expected_plan_fingerprint:
        raise SummaryExecutionError("published Summary package belongs to a different Process plan")
    if report.process_handoff_sha256 != process.fingerprint:
        raise SummaryExecutionError("prepared Summary package belongs to changed Process handoff artifacts")

    try:
        execution = PyramidExecutionPlan.model_validate_json(execution_bytes)
    except ValueError as error:
        raise SummaryExecutionError(f"published execution plan is invalid: {error}") from error
    if (
        execution.process_plan_fingerprint != report.process_plan_fingerprint
        or execution.revision != report.execution_revision
    ):
        raise SummaryExecutionError("prepared Summary revision does not match its report")
    draft_metadata, draft_body = _read_markdown_bytes(draft_bytes)
    if (
        draft_metadata.get("process_plan_fingerprint") != report.process_plan_fingerprint
        or int(draft_metadata.get("execution_revision", -1)) != report.execution_revision
        or draft_metadata.get("source_node_ids") != execution.output_node_ids
    ):
        raise SummaryExecutionError("prepared draft metadata does not match its check report")
    section_texts, source_refs = _split_sections(draft_body, execution)
    result = SummaryExecutionResult(
        final_text=draft_body,
        execution_plan=execution,
        outputs_by_node=section_texts,
        metadata_by_node={node_id: {"preserved_source_refs": refs} for node_id, refs in source_refs.items()},
        warnings=[item.message for item in report.findings if item.severity == "warning"],
    )

    if published:
        if review and report.verdict != "needs_review":
            raise SummaryExecutionError("Summary review seam does not contain a draft that needs review")
        if not review and report.verdict == "needs_review":
            raise SummaryExecutionError("ledger publishes a Summary draft that still needs review")
        expected_state = (
            "needs_review"
            if review
            else "completed_with_warning" if report.verdict == "passed_with_warning" else "completed"
        )
        try:
            revision = int(ledger.get("summary_revision", -1))
        except (TypeError, ValueError) as error:
            raise SummaryExecutionError("published Summary revision is invalid") from error
        if (
            ledger.get("summary_state") != expected_state
            or revision != report.execution_revision
            or ledger.get("summary_draft_path") != report.draft_path
            or ledger.get("summary_verdict") != report.verdict
        ):
            raise SummaryExecutionError("published Summary metadata does not match its check report")
    return ValidatedSummaryPackage(
        result,
        report,
        process,
        report_bytes,
        report_sha256,
        draft_bytes,
        draft_sha256,
        draft_path,
        report_path,
        section_texts,
    )


def safe_artifact_path(job_dir: Path, relative_path: str) -> Path | None:
    return _safe_artifact_path(job_dir, relative_path)


def handoff_fingerprint(job_dir: Path, plan: PyramidPlan, chunks: dict[str, L0Chunk]) -> str:
    relative_paths = [
        "01_TASK_CONSTITUTION.md",
        "pyramid/chapter_manifest.json",
        "pyramid/pyramid_plan.json",
    ]
    relative_paths.extend(chunks[node_id].metadata.file_rel_path for node_id in plan.source_chunk_ids)
    relative_paths.extend(
        reference
        for node_id in plan.source_chunk_ids
        for reference in (
            *chunks[node_id].metadata.protected_source_refs,
            *chunks[node_id].metadata.deferred_source_refs,
        )
    )
    digest = hashlib.sha256()
    for relative_path in dict.fromkeys(relative_paths):
        path = _safe_artifact_path(job_dir, relative_path)
        if path is None or not path.is_file():
            raise SummaryExecutionError(f"Process handoff artifact is missing or unsafe: {relative_path}")
        try:
            content = path.read_bytes()
        except OSError as error:
            raise SummaryExecutionError(f"Process handoff artifact cannot be read: {relative_path}") from error
        encoded_path = relative_path.encode("utf-8")
        digest.update(len(encoded_path).to_bytes(8, "big"))
        digest.update(encoded_path)
        digest.update(len(content).to_bytes(8, "big"))
        digest.update(content)
    return digest.hexdigest()


def _split_sections(body: str, execution: PyramidExecutionPlan) -> tuple[dict[str, str], dict[str, list[str]]]:
    nodes = {node.node_id: node for node in execution.nodes}
    protected_blocks: list[tuple[str, str, str]] = []
    code_ranges = markdown_code_line_ranges(body)
    line_offsets = markdown_line_offsets(body)
    code_offsets = [
        (line_offsets[start], line_offsets[end])
        for start, end in code_ranges
        if start < len(line_offsets) and end < len(line_offsets)
    ]
    matches = list(_PRESERVED_BLOCK.finditer(body))
    accepted: list[tuple[re.Match[str], str]] = []
    for match in matches:
        if any(start <= match.start() < end for start, end in code_offsets):
            continue
        marker = f"\ue200{len(accepted)}\ue201"
        accepted.append((match, marker))
        protected_blocks.append((marker, match.group(1), match.group(0)))
    masked = body
    for match, marker in reversed(accepted):
        replacement = marker + "\n" * match.group(0).count("\n")
        masked = masked[: match.start()] + replacement + masked[match.end() :]
    if "TEXTSUM_PRESERVED_SOURCE" in markdown_without_code_blocks(masked):
        raise SummaryExecutionError("Summary draft contains a malformed preserved source block")
    parsed_headings = [
        heading
        for heading in markdown_headings(masked, top_level_only=True)
        if heading.level == 2
    ]
    expected_titles: list[str] = []
    for node_id in execution.output_node_ids:
        node = nodes.get(node_id)
        if node is None:
            raise SummaryExecutionError(f"Summary execution plan has no output node {node_id}")
        title = node.section_title or node.node_id
        expected_titles.append(markdown_heading_text(title))
    if [heading.title for heading in parsed_headings] != expected_titles:
        raise SummaryExecutionError("Summary draft headings do not match the execution plan")
    headings = list(zip(execution.output_node_ids, expected_titles, parsed_headings, strict=True))
    section_texts: dict[str, str] = {}
    source_refs: dict[str, list[str]] = {}
    lines = markdown_splitlines(masked, keepends=True)
    masked_ranges = markdown_code_line_ranges(masked)
    for index, (node_id, _title, heading) in enumerate(headings):
        next_start = headings[index + 1][2].start_line if index + 1 < len(headings) else len(lines)
        value_lines: list[str] = []
        for line_number, line in enumerate(lines[heading.end_line : next_start], start=heading.end_line):
            inside_code = any(start <= line_number < end for start, end in masked_ranges)
            if not inside_code and _TRACE.match(line):
                continue
            value_lines.append(line)
        value = "".join(value_lines).strip()
        refs: list[str] = []
        for marker, reference, block in protected_blocks:
            if marker in value:
                refs.append(reference)
                value = value.replace(marker, block)
        if not value:
            raise SummaryExecutionError(f"Summary draft section is empty: {node_id}")
        section_texts[node_id] = value
        source_refs[node_id] = refs
    if any(marker in "\n".join(section_texts.values()) for marker, _, _ in protected_blocks):
        raise SummaryExecutionError("Summary preserved source block is outside all output sections")
    return section_texts, source_refs


def _read_markdown_bytes(raw: bytes) -> tuple[dict[str, Any], str]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as error:
        raise SummaryExecutionError("published draft is not valid UTF-8") from error
    if not text.startswith("---\n"):
        raise SummaryExecutionError("published draft has no YAML front matter")
    marker = text.find("\n---\n", 4)
    if marker < 0:
        raise SummaryExecutionError("published draft has no closing YAML front matter delimiter")
    try:
        metadata = yaml.safe_load(text[4:marker])
    except yaml.YAMLError as error:
        raise SummaryExecutionError("published draft YAML front matter is invalid") from error
    body = text[marker + len("\n---\n") :].lstrip("\n")
    return (metadata if isinstance(metadata, dict) else {}), body


def _require_file(job_dir: Path, relative_path: str) -> Path:
    path = _safe_artifact_path(job_dir, relative_path)
    if path is None or path.is_symlink() or not path.is_file():
        raise SummaryExecutionError(f"Process handoff artifact is missing or unsafe: {relative_path}")
    return path


def _safe_artifact_path(job_dir: Path, relative_path: str) -> Path | None:
    parsed = PurePosixPath(relative_path)
    if parsed.is_absolute() or ".." in parsed.parts or "\\" in relative_path:
        return None
    path = job_dir.joinpath(*parsed.parts)
    try:
        root = job_dir.resolve()
        resolved = path.resolve(strict=False)
        if not resolved.is_relative_to(root):
            return None
        current = path
        while current != job_dir:
            if current.is_symlink():
                return None
            current = current.parent
    except OSError:
        return None
    return path
