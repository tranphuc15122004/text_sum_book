"""Load and execute the immutable Process v2 handoff."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath

from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import (
    ChapterManifest,
    L0Chunk,
    PyramidExecutionPlan,
    PyramidPlan,
    TaskConstitution,
)
from src.phase1_process.orchestrator import _job_lock, _validate_completed_handoff
from src.phase2_summary.handoff import (
    ProcessHandoff,
    handoff_fingerprint,
    load_process_handoff,
    load_validated_summary_package,
)
from src.phase2_summary.pyramid_executor import (
    ChatClient,
    PromptTokenCounter,
    PyramidExecutor,
    SummaryExecutionError,
    SummaryExecutionResult,
)
from src.phase2_summary.quality import SummaryCheckReport, SummaryQualityController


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
            try:
                process = load_process_handoff(job_dir, ledger)
                constitution = process.constitution
                manifest = process.manifest
                plan = process.plan
                chunks = process.chunks
            except (OSError, ValueError, TypeError, KeyError) as error:
                raise SummaryExecutionError(f"Could not load the Process v2 handoff: {error}") from error

            if ledger.get("current_seam") == "SUMMARY_REVIEW":
                package = load_validated_summary_package(
                    job_dir,
                    ledger,
                    process,
                    allow_prepared=False,
                    allow_review=True,
                )
                if package is None:
                    raise SummaryExecutionError("SUMMARY_REVIEW has no verifiable review package")
                return package.result

            if ledger.get("current_seam") == "FINISH_COMPLETE":
                package = load_validated_summary_package(
                    job_dir,
                    ledger,
                    process,
                    allow_prepared=False,
                )
                if package is None:
                    raise SummaryExecutionError("FINISH_COMPLETE has no verifiable published Summary package")
                return package.result

            runtime_warnings = self._validate_runtime_identity(
                plan.profile,
                self.executor.counter,
                self.executor.client,
            )

            published = load_validated_summary_package(
                job_dir,
                ledger,
                process,
                allow_prepared=False,
            )
            if published is not None:
                published.result.warnings.extend(runtime_warnings)
                return published.result
            prepared = load_validated_summary_package(
                job_dir,
                ledger,
                process,
                allow_prepared=True,
            )
            if prepared is not None:
                result, report = prepared.result, prepared.report
                self._mark_summary_published(job_dir, ledger, result, report)
                return result

            try:
                result = self.executor.execute(
                    plan,
                    chunks=chunks,
                    constitution=constitution,
                    output_dir=job_dir,
                    manifest=manifest,
                )
                result.warnings.extend(runtime_warnings)
                assessment = SummaryQualityController(self.executor.counter, self.executor.client).review(
                    result,
                    process_plan=plan,
                    manifest=manifest,
                    constitution=constitution,
                    chunks=chunks,
                    job_dir=job_dir,
                )
                result.final_text = assessment.final_text
                result.warnings = list(
                    dict.fromkeys(
                        [
                            *result.warnings,
                            *(
                                item.message
                                for item in assessment.findings
                                if item.severity == "warning"
                            ),
                        ]
                    )
                )
                draft_relative_path = self._write_selected_draft(
                    job_dir,
                    result,
                    plan,
                    assessment.final_text,
                )
                execution_plan_path = job_dir / "pyramid/execution_plan.json"
                report = SummaryCheckReport(
                    quality_version=SummaryQualityController.VERSION,
                    draft_path=draft_relative_path,
                    draft_sha256=hashlib.sha256((job_dir / draft_relative_path).read_bytes()).hexdigest(),
                    process_plan_fingerprint=result.execution_plan.process_plan_fingerprint,
                    process_handoff_sha256=process.fingerprint,
                    execution_revision=result.execution_plan.revision,
                    execution_plan_sha256=hashlib.sha256(execution_plan_path.read_bytes()).hexdigest(),
                    verdict=assessment.verdict,
                    length=assessment.length,
                    structure_passed=assessment.structure_passed,
                    requirements=assessment.requirements,
                    claims=assessment.claims,
                    draft_units=assessment.draft_units,
                    verified_sources=assessment.verified_sources,
                    findings=assessment.findings,
                )
                StaticMemoryManager._write_json(
                    job_dir / "pyramid/summary_check.json",
                    report.model_dump(mode="json"),
                )
            except SummaryExecutionError as error:
                self._mark_summary_failed(job_dir, ledger, str(error))
                raise
            except (OSError, TypeError, ValueError) as error:
                message = f"Could not persist the Summary handoff: {error}"
                self._mark_summary_failed(job_dir, ledger, message)
                raise SummaryExecutionError(message) from error
            self._mark_summary_published(job_dir, ledger, result, report)
            return result

    @staticmethod
    def _validate_runtime_identity(profile, counter: PromptTokenCounter, client: ChatClient) -> list[str]:
        tokenizer = getattr(counter, "tokenizer", counter)
        template_hash = getattr(counter, "chat_template_sha256", None)
        template = getattr(tokenizer, "chat_template", None)
        if template is not None:
            template_hash = hashlib.sha256(str(template).encode("utf-8")).hexdigest()
        actual = {
            "model_name": getattr(client, "model", getattr(client, "model_name", None)),
            "model_revision": getattr(client, "model_revision", None),
            "tokenizer_name": getattr(counter, "tokenizer_name", None),
            "tokenizer_revision": getattr(counter, "tokenizer_revision", None),
            "chat_template_sha256": template_hash,
        }
        mismatches = [
            field
            for field, value in actual.items()
            if value is not None and str(value).casefold() != str(getattr(profile, field)).casefold()
        ]
        if mismatches:
            raise SummaryExecutionError(
                "Summary runtime differs from the Process context profile: " + ", ".join(mismatches)
            )
        missing = [field for field, value in actual.items() if value is None]
        if missing and profile.status == "calibrated":
            raise SummaryExecutionError(
                "Calibrated Summary requires verified runtime identity fields: " + ", ".join(missing)
            )
        if missing:
            return ["runtime_identity_unverified:" + ",".join(missing)]
        return []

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
        return markdown[marker + len("\n---\n") :].lstrip("\n")

    @staticmethod
    def _write_selected_draft(
        job_dir: Path,
        result: SummaryExecutionResult,
        plan: PyramidPlan,
        final_text: str,
    ) -> str:
        original_path = job_dir / "pyramid/L4_drafts/L4_draft_v1.md"
        if original_path.is_symlink() or not original_path.is_file():
            raise SummaryExecutionError("initial Summary draft is missing or unsafe")
        original_body = SummaryOrchestrator._markdown_body(original_path.read_text(encoding="utf-8"))
        if final_text.strip() == original_body.strip():
            return "pyramid/L4_drafts/L4_draft_v1.md"
        relative_path = "pyramid/L4_drafts/L4_draft_v2.md"
        selected_path = job_dir / relative_path
        if selected_path.is_symlink():
            raise SummaryExecutionError("selected draft path is an unsafe symbolic link")
        StaticMemoryManager._write_markdown(
            selected_path,
            {
                "process_plan_fingerprint": result.execution_plan.process_plan_fingerprint,
                "execution_revision": result.execution_plan.revision,
                "source_node_ids": result.execution_plan.output_node_ids,
                "context_profile_fingerprint": plan.profile_fingerprint,
                "selected_by_checker": True,
                "warnings": result.warnings,
            },
            final_text,
        )
        return relative_path

    @staticmethod
    def _mark_summary_published(
        job_dir: Path,
        ledger: dict[str, object],
        result: SummaryExecutionResult,
        report: SummaryCheckReport,
    ) -> None:
        report_path = job_dir / "pyramid/summary_check.json"
        if report_path.is_symlink() or not report_path.is_file():
            raise SummaryExecutionError("prepared Summary check report is missing or unsafe")
        try:
            report_sha256 = hashlib.sha256(report_path.read_bytes()).hexdigest()
        except OSError as error:
            raise SummaryExecutionError("prepared Summary check report cannot be read") from error
        ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
        if report.verdict == "needs_review":
            summary_state = "needs_review"
            current_phase = "SUMMARY"
            current_seam = "SUMMARY_REVIEW"
            status_code = 3
        else:
            summary_state = "completed_with_warning" if report.verdict == "passed_with_warning" else "completed"
            current_phase = "FINISH"
            current_seam = "SUMMARY_TO_FINISH"
            status_code = 3 if summary_state == "completed_with_warning" else 2
        ledger_metadata = dict(ledger)
        ledger_metadata.update(
            {
                "current_phase": current_phase,
                "current_seam": current_seam,
                "summary_state": summary_state,
                "summary_status_code": status_code,
                "summary_revision": result.execution_plan.revision,
                "summary_verdict": report.verdict,
                "summary_check_path": "pyramid/summary_check.json",
                "summary_check_sha256": report_sha256,
                "summary_draft_path": report.draft_path,
                "summary_warning_count": sum(item.severity == "warning" for item in report.findings),
            }
        )
        ledger_body = SummaryOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
        ledger_section = (
            "## 6. Summary Handoff\n\n"
            f"- State: `{summary_state}`\n"
            f"- Verdict: `{report.verdict}`\n"
            f"- Draft: [`{report.draft_path}`]({report.draft_path})\n"
            "- Check report: [`pyramid/summary_check.json`](pyramid/summary_check.json)\n"
            "- Execution plan: [`pyramid/execution_plan.json`](pyramid/execution_plan.json)\n"
            f"- Revision: `{result.execution_plan.revision}`\n"
        )
        ledger_body = SummaryOrchestrator._replace_section(
            ledger_body,
            "6. Summary Handoff",
            ledger_section,
        )

        progress_path = job_dir / "03_PROGRESS_AND_STRIKES.md"
        progress_metadata = StaticMemoryManager.read_frontmatter(progress_path)
        progress_metadata.update({"current_phase": current_phase, "summary_state": summary_state})
        progress_body = SummaryOrchestrator._markdown_body(progress_path.read_text(encoding="utf-8"))
        progress_body = SummaryOrchestrator._replace_section(
            progress_body,
            "Phase 2 Summary",
            "## Phase 2 Summary\n\n"
            f"- Status: `{summary_state}`\n- Verdict: `{report.verdict}`\n"
            f"- Draft: `{report.draft_path}`\n- Draft revision: `{result.execution_plan.revision}`\n"
            f"- Findings: `{len(report.findings)}`\n",
        )
        StaticMemoryManager._write_markdown(progress_path, progress_metadata, progress_body)
        StaticMemoryManager._write_markdown(ledger_path, ledger_metadata, ledger_body)

    @staticmethod
    def _replace_section(body: str, heading: str, replacement: str) -> str:
        pattern = re.compile(rf"(?ms)^## {re.escape(heading)}\s*$.*?(?=^## |\Z)")
        if pattern.search(body):
            return pattern.sub(replacement.rstrip() + "\n\n", body, count=1).rstrip() + "\n"
        return body.rstrip() + "\n\n" + replacement.strip() + "\n"

    @staticmethod
    def _load_published_package(
        job_dir: Path,
        ledger: dict[str, object],
        process_plan: PyramidPlan,
        handoff_fingerprint: str,
    ) -> SummaryExecutionResult | None:
        if ledger.get("current_seam") != "SUMMARY_TO_FINISH":
            return None
        report_relative_path = ledger.get("summary_check_path")
        if not isinstance(report_relative_path, str) or not report_relative_path:
            return None
        report_path = SummaryOrchestrator._safe_artifact_path(job_dir, report_relative_path)
        if report_path is None or not report_path.is_file():
            raise SummaryExecutionError("published Summary check report is missing or unsafe")
        expected_report_sha256 = ledger.get("summary_check_sha256")
        if not isinstance(expected_report_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", expected_report_sha256
        ):
            return None
        try:
            actual_report_sha256 = hashlib.sha256(report_path.read_bytes()).hexdigest()
        except OSError as error:
            raise SummaryExecutionError("published Summary check report cannot be read") from error
        if actual_report_sha256 != expected_report_sha256:
            raise SummaryExecutionError("published Summary check report fingerprint does not match its ledger")
        package = SummaryOrchestrator._load_validated_package(
            job_dir,
            process_plan,
            handoff_fingerprint,
            report_path,
        )
        if package is None:
            return None
        result, report = package
        if report.verdict == "needs_review":
            raise SummaryExecutionError("ledger publishes a draft that still needs review")
        expected_state = "completed_with_warning" if report.verdict == "passed_with_warning" else "completed"
        if ledger.get("summary_state") != expected_state:
            raise SummaryExecutionError("published Summary state does not match its check verdict")
        if (
            int(ledger.get("summary_revision", -1)) != report.execution_revision
            or ledger.get("summary_draft_path") != report.draft_path
            or ledger.get("summary_verdict") != report.verdict
        ):
            raise SummaryExecutionError("published Summary revision, verdict, or paths do not match its report")
        return result

    @staticmethod
    def _load_prepared_package(
        job_dir: Path,
        ledger: dict[str, object],
        process_plan: PyramidPlan,
        handoff_fingerprint: str,
    ) -> tuple[SummaryExecutionResult, SummaryCheckReport] | None:
        if ledger.get("current_seam") in {"SUMMARY_REVIEW", "SUMMARY_TO_FINISH"}:
            return None
        report_path = SummaryOrchestrator._safe_artifact_path(job_dir, "pyramid/summary_check.json")
        if report_path is None or not report_path.is_file():
            return None
        return SummaryOrchestrator._load_validated_package(
            job_dir,
            process_plan,
            handoff_fingerprint,
            report_path,
        )

    @staticmethod
    def _load_validated_package(
        job_dir: Path,
        process_plan: PyramidPlan,
        handoff_fingerprint: str,
        report_path: Path,
    ) -> tuple[SummaryExecutionResult, SummaryCheckReport] | None:
        try:
            report = SummaryCheckReport.model_validate_json(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise SummaryExecutionError(f"prepared Summary check report is invalid: {error}") from error
        if report.quality_version != SummaryQualityController.VERSION:
            return None

        execution_path = SummaryOrchestrator._safe_artifact_path(job_dir, "pyramid/execution_plan.json")
        draft_path = SummaryOrchestrator._safe_artifact_path(job_dir, report.draft_path)
        if (
            execution_path is None
            or draft_path is None
            or not execution_path.is_file()
            or not draft_path.is_file()
            or not report.draft_path.startswith("pyramid/L4_drafts/")
        ):
            raise SummaryExecutionError("published Summary package contains a missing or unsafe artifact")
        execution_bytes = execution_path.read_bytes()
        draft_bytes = draft_path.read_bytes()
        if hashlib.sha256(execution_bytes).hexdigest() != report.execution_plan_sha256:
            raise SummaryExecutionError("published execution plan fingerprint does not match its check report")
        if hashlib.sha256(draft_bytes).hexdigest() != report.draft_sha256:
            raise SummaryExecutionError("prepared draft fingerprint does not match its check report")
        expected_process_fingerprint = hashlib.sha256(
            process_plan.model_dump_json(exclude_none=False).encode("utf-8")
        ).hexdigest()
        if report.process_plan_fingerprint != expected_process_fingerprint:
            raise SummaryExecutionError("published Summary package belongs to a different Process plan")
        if report.process_handoff_sha256 != handoff_fingerprint:
            raise SummaryExecutionError("prepared Summary package belongs to changed Process handoff artifacts")
        try:
            execution_plan = PyramidExecutionPlan.model_validate_json(execution_bytes)
        except ValueError as error:
            raise SummaryExecutionError(f"published execution plan is invalid: {error}") from error
        if (
            execution_plan.process_plan_fingerprint != report.process_plan_fingerprint
            or execution_plan.revision != report.execution_revision
        ):
            raise SummaryExecutionError("prepared Summary revision does not match its report")
        draft_metadata = StaticMemoryManager.read_frontmatter(draft_path)
        if (
            draft_metadata.get("process_plan_fingerprint") != report.process_plan_fingerprint
            or int(draft_metadata.get("execution_revision", -1)) != report.execution_revision
            or draft_metadata.get("source_node_ids") != execution_plan.output_node_ids
        ):
            raise SummaryExecutionError("prepared draft metadata does not match its check report")
        try:
            final_text = SummaryOrchestrator._markdown_body(draft_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as error:
            raise SummaryExecutionError(f"published draft is invalid: {error}") from error
        warnings = [item.message for item in report.findings if item.severity == "warning"]
        return (
            SummaryExecutionResult(
                final_text=final_text,
                execution_plan=execution_plan,
                outputs_by_node={},
                metadata_by_node={},
                warnings=warnings,
            ),
            report,
        )

    @staticmethod
    def _safe_artifact_path(job_dir: Path, relative_path: str) -> Path | None:
        parsed = PurePosixPath(relative_path)
        if parsed.is_absolute() or ".." in parsed.parts or "\\" in relative_path:
            return None
        path = job_dir.joinpath(*parsed.parts)
        try:
            if path.is_symlink() or not path.resolve().is_relative_to(job_dir.resolve()):
                return None
        except OSError:
            return None
        return path

    @staticmethod
    def _handoff_fingerprint(
        job_dir: Path,
        plan: PyramidPlan,
        chunks: dict[str, L0Chunk],
    ) -> str:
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
            path = SummaryOrchestrator._safe_artifact_path(job_dir, relative_path)
            if path is None or not path.is_file():
                raise SummaryExecutionError(f"Process handoff artifact is missing or unsafe: {relative_path}")
            content = path.read_bytes()
            encoded_path = relative_path.encode("utf-8")
            digest.update(len(encoded_path).to_bytes(8, "big"))
            digest.update(encoded_path)
            digest.update(len(content).to_bytes(8, "big"))
            digest.update(content)
        return digest.hexdigest()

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
        ledger_body = SummaryOrchestrator._replace_section(
            ledger_body,
            "Summary Error",
            f"## Summary Error\n\n- Status code: `5`\n- Error: {error}\n",
        )

        progress_path = job_dir / "03_PROGRESS_AND_STRIKES.md"
        progress_metadata = StaticMemoryManager.read_frontmatter(progress_path)
        progress_metadata.update({"current_phase": "SUMMARY", "summary_state": "failed"})
        progress_body = SummaryOrchestrator._markdown_body(progress_path.read_text(encoding="utf-8"))
        progress_body = SummaryOrchestrator._replace_section(
            progress_body,
            "Phase 2 Summary Failure",
            f"## Phase 2 Summary Failure\n\n- Status code: `5`\n- Error: {error}\n",
        )
        StaticMemoryManager._write_markdown(progress_path, progress_metadata, progress_body)
        StaticMemoryManager._write_markdown(ledger_path, ledger_metadata, ledger_body)
