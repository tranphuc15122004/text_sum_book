"""Load and execute the immutable Process v2 handoff."""

from __future__ import annotations

import re
from pathlib import Path

from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import ChapterManifest, L0Chunk, PyramidPlan, TaskConstitution
from src.phase1_process.orchestrator import _job_lock, _validate_completed_handoff
from src.phase2_summary.pyramid_executor import (
    ChatClient,
    PromptTokenCounter,
    PyramidExecutor,
    SummaryExecutionError,
    SummaryExecutionResult,
)


class SummaryOrchestrator:
    def __init__(self, counter: PromptTokenCounter, client: ChatClient) -> None:
        self.executor = PyramidExecutor(counter, client)

    def run(self, job_dir: Path) -> SummaryExecutionResult:
        job_dir = job_dir.expanduser().resolve()
        if not job_dir.is_dir() or job_dir.is_symlink():
            raise SummaryExecutionError(f"Summary job directory does not exist or is unsafe: {job_dir}")
        with _job_lock(job_dir.parent / f".{job_dir.name}.lock"):
            ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
            ledger = StaticMemoryManager.read_frontmatter(ledger_path)
            if int(ledger.get("pyramid_plan_version", 1)) != 2:
                raise SummaryExecutionError("adaptive Summary requires a Process handoff with pyramid plan version 2")
            errors = _validate_completed_handoff(job_dir, ledger)
            if errors:
                raise SummaryExecutionError("Process handoff failed validation: " + "; ".join(errors))

            try:
                constitution = TaskConstitution.model_validate(
                    StaticMemoryManager.read_frontmatter(job_dir / "01_TASK_CONSTITUTION.md")
                )
                manifest = ChapterManifest.model_validate_json(
                    (job_dir / "pyramid/chapter_manifest.json").read_text(encoding="utf-8")
                )
                plan = PyramidPlan.model_validate_json(
                    (job_dir / "pyramid/pyramid_plan.json").read_text(encoding="utf-8")
                )
                chunks = self._load_chunks(job_dir, plan.source_chunk_ids)
            except (OSError, ValueError, TypeError, KeyError) as error:
                raise SummaryExecutionError(f"Could not load the Process v2 handoff: {error}") from error

            try:
                result = self.executor.execute(
                    plan,
                    chunks=chunks,
                    constitution=constitution,
                    output_dir=job_dir,
                    manifest=manifest,
                )
            except SummaryExecutionError as error:
                self._mark_summary_failed(job_dir, ledger, str(error))
                raise
            self._mark_summary_complete(job_dir, ledger, result)
            return result

    def _load_chunks(self, job_dir: Path, source_chunk_ids: list[str]) -> dict[str, L0Chunk]:
        chunks: dict[str, L0Chunk] = {}
        for node_id in source_chunk_ids:
            path = job_dir / "pyramid/L0_chunks" / f"{node_id}.md"
            if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(job_dir):
                raise SummaryExecutionError(f"Missing or unsafe L0 source chunk: {node_id}")
            chunk = StaticMemoryManager.read_l0_chunk(path)
            if chunk.metadata.node_id != node_id:
                raise SummaryExecutionError(f"L0 source chunk {node_id} has inconsistent metadata")
            chunks[node_id] = chunk
        return chunks

    @staticmethod
    def _markdown_body(markdown: str) -> str:
        marker = markdown.find("\n---\n", 4)
        if marker < 0:
            raise ValueError("artifact has no closing front matter delimiter")
        return markdown[marker + len("\n---\n") :]

    @staticmethod
    def _mark_summary_complete(
        job_dir: Path,
        ledger: dict[str, object],
        result: SummaryExecutionResult,
    ) -> None:
        ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
        has_summary_warning = any(not item.startswith("reused_cached_node:") for item in result.warnings)
        summary_state = "completed_with_warning" if has_summary_warning else "completed"
        ledger_metadata = dict(ledger)
        ledger_metadata.update(
            {
                "current_phase": "FINISH",
                "current_seam": "SUMMARY_TO_FINISH",
                "summary_state": summary_state,
                "summary_status_code": 3 if has_summary_warning else 2,
                "summary_revision": result.execution_plan.revision,
                "summary_warning_count": len(result.warnings),
            }
        )
        ledger_body = SummaryOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
        if "## 6. Summary Handoff" not in ledger_body:
            ledger_body = ledger_body.rstrip() + (
                "\n\n## 6. Summary Handoff\n\n"
                f"- State: `{summary_state}`\n"
                "- Draft: [`pyramid/L4_drafts/L4_draft_v1.md`](pyramid/L4_drafts/L4_draft_v1.md)\n"
                "- Execution plan: [`pyramid/execution_plan.json`](pyramid/execution_plan.json)\n"
                f"- Revision: `{result.execution_plan.revision}`\n"
            )
        else:
            ledger_body = re.sub(
                r"(?m)^- State: `[^`]+`$",
                f"- State: `{summary_state}`",
                ledger_body,
            )
        StaticMemoryManager._write_markdown(ledger_path, ledger_metadata, ledger_body)

        progress_path = job_dir / "03_PROGRESS_AND_STRIKES.md"
        progress_metadata = StaticMemoryManager.read_frontmatter(progress_path)
        progress_metadata.update({"current_phase": "FINISH", "summary_state": summary_state})
        progress_body = SummaryOrchestrator._markdown_body(progress_path.read_text(encoding="utf-8"))
        progress_body = progress_body.rstrip() + (
            "\n\n## Phase 2 Summary\n\n"
            f"- Status: `{summary_state}`\n- Draft revision: `{result.execution_plan.revision}`\n"
            f"- Warnings: `{len(result.warnings)}`\n"
        )
        StaticMemoryManager._write_markdown(progress_path, progress_metadata, progress_body)

    @staticmethod
    def _mark_summary_failed(job_dir: Path, ledger: dict[str, object], error: str) -> None:
        ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
        ledger_metadata = dict(ledger)
        ledger_metadata.update(
            {
                "current_phase": "SUMMARY",
                "current_seam": "PROCESS_TO_SUMMARY",
                "summary_state": "failed",
                "summary_status_code": 5,
                "summary_error": error,
            }
        )
        ledger_body = SummaryOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
        ledger_body = ledger_body.rstrip() + f"\n\n## Summary Error\n\n- Status code: `5`\n- Error: {error}\n"
        StaticMemoryManager._write_markdown(ledger_path, ledger_metadata, ledger_body)

        progress_path = job_dir / "03_PROGRESS_AND_STRIKES.md"
        progress_metadata = StaticMemoryManager.read_frontmatter(progress_path)
        progress_metadata.update({"current_phase": "SUMMARY", "summary_state": "failed"})
        progress_body = SummaryOrchestrator._markdown_body(progress_path.read_text(encoding="utf-8"))
        progress_body = progress_body.rstrip() + f"\n\n## Phase 2 Summary Failure\n\n- Status code: `5`\n- Error: {error}\n"
        StaticMemoryManager._write_markdown(progress_path, progress_metadata, progress_body)
