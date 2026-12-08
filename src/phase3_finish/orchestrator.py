"""Orchestrate Phase 3 validation, optional editing, and publication."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from src.config.settings import Settings
from src.llm.token_budget import HuggingFaceTokenCounter
from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import ProcessInput, StatusCode
from src.phase1_process.orchestrator import _job_lock, process_document
from src.phase2_summary.handoff import (
    ProcessHandoff,
    ValidatedSummaryPackage,
    load_process_handoff,
    load_validated_summary_package,
    safe_artifact_path,
)
from src.phase2_summary.orchestrator import SummaryOrchestrator
from src.phase2_summary.pyramid_executor import ChatClient, PromptTokenCounter, SummaryExecutionError
from src.phase2_summary.quality import SummaryQualityController
from src.phase3_finish.markdown import (
    FinishMarkdownError,
    LengthGate,
    MarkdownBuild,
    SourcePayload,
    _mask_code,
    _mask_math_spans,
    build_final_markdown,
    render_final_markdown,
    validate_final_markdown,
    validate_final_structure,
)
from src.phase3_finish.models import FinishCheckReport, FinishResult, FinishSectionCheck
from src.phase3_finish.polisher import SectionPolisher, SectionPolishResult
from src.phase3_finish.validation import validate_quality_assessment, validate_summary_report


class FinishOrchestrator:
    VERSION = "finish_v1"
    FINAL_PATH = "pyramid/FINAL_SUMMARY.md"
    REPORT_PATH = "pyramid/finish_check.json"
    CHECKER_PROMPT_VERSION = "finish_claim_coverage_v2"

    def __init__(self, counter: PromptTokenCounter, client: ChatClient | None = None) -> None:
        self.counter = counter
        self.client = client

    def run(self, job_dir: Path) -> FinishResult:
        raw_path = Path(job_dir).expanduser()
        absolute_path = raw_path if raw_path.is_absolute() else Path.cwd() / raw_path
        for candidate in (absolute_path, *absolute_path.parents):
            if candidate.is_symlink():
                return self._result_error(
                    raw_path.name,
                    "Finish job directory is unsafe because its path contains a symbolic link.",
                )
        try:
            return self._run_resolved(absolute_path.resolve())
        except Exception as error:
            return self._result_error(
                absolute_path.name,
                f"Finish stopped safely after {type(error).__name__}: {error}",
            )

    def _run_resolved(self, job_dir: Path) -> FinishResult:
        job_dir = job_dir.expanduser().resolve()
        if not job_dir.is_dir() or job_dir.is_symlink():
            return self._result_error(job_dir.name, "Finish job directory does not exist or is unsafe.")

        try:
            preparation_error = self._prepare_summary_handoff(job_dir)
        except Exception as error:
            return self._result_error(
                job_dir.name,
                f"Could not prepare the Summary handoff: {type(error).__name__}: {error}",
            )
        if preparation_error:
            return self._result_error(job_dir.name, preparation_error)

        lock_path = job_dir.parent / f".{job_dir.name}.lock"
        with _job_lock(lock_path):
            ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
            if ledger_path.is_symlink() or not ledger_path.is_file():
                return self._result_error(job_dir.name, "Finish ledger is missing or unsafe.")
            ledger = StaticMemoryManager.read_frontmatter(ledger_path)
            seam = ledger.get("current_seam")
            if seam == "PROCESS_TO_SUMMARY":
                return FinishResult(
                    job_id=job_dir.name,
                    status_code=None,
                    warnings=["Summary has not published a handoff; Finish has not run."],
                    finish_state="summary_pending",
                )
            if seam not in {"SUMMARY_REVIEW", "SUMMARY_TO_FINISH", "FINISH_COMPLETE"}:
                return self._record_failure(
                    job_dir,
                    ledger,
                    "Finish requires a published Summary handoff.",
                    status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                )

            try:
                process = load_process_handoff(job_dir, ledger)
                package = load_validated_summary_package(
                    job_dir,
                    ledger,
                    process,
                    allow_prepared=False,
                    allow_review=(seam == "SUMMARY_REVIEW"),
                )
                if package is None:
                    raise SummaryExecutionError("Summary handoff is legacy or not fully published")
                if seam == "SUMMARY_REVIEW":
                    return FinishResult(
                        job_id=job_dir.name,
                        status_code=None,
                        warnings=["Summary is waiting for review; Finish has not run."],
                        finish_state="summary_review",
                    )
                if seam == "FINISH_COMPLETE":
                    return self._replay_published(job_dir, ledger, process, package)
                report_issues = validate_summary_report(
                    package.report,
                    required_requirement_ids=[item["id"] for item in process.constitution.user_requirements],
                )
                if report_issues:
                    raise SummaryExecutionError("Summary report failed Finish preflight: " + "; ".join(report_issues))
            except Exception as error:
                if seam == "FINISH_COMPLETE":
                    return self._result_error(
                        job_dir.name,
                        f"Published Finish integrity check failed: {type(error).__name__}: {error}",
                    )
                if seam == "SUMMARY_REVIEW":
                    return self._result_error(
                        job_dir.name,
                        f"Summary review package integrity check failed: {type(error).__name__}: {error}",
                    )
                return self._record_failure(
                    job_dir,
                    ledger,
                    f"Finish input validation failed: {type(error).__name__}: {error}",
                    status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                )

            runtime_warnings: list[str] = []
            if self.client is not None:
                try:
                    runtime_warnings = SummaryOrchestrator._validate_runtime_identity(
                        process.plan.profile,
                        self.counter,
                        self.client,
                    )
                except SummaryExecutionError as error:
                    return self._record_failure(
                        job_dir,
                        ledger,
                        f"Finish runtime identity validation failed: {error}",
                        status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                    )
            else:
                try:
                    runtime_warnings = self._validate_counter_identity(process.plan.profile, self.counter)
                except SummaryExecutionError as error:
                    return self._record_failure(
                        job_dir,
                        ledger,
                        f"Finish token counter validation failed: {error}",
                        status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                    )

            configuration = self._configuration(process)
            components = self._input_components(job_dir, process, package)
            input_sha256 = self._input_fingerprint(self.VERSION, components, configuration)

            recovered = self._recover_interrupted_publication(
                job_dir,
                ledger,
                process,
                package,
                components,
                configuration,
                input_sha256,
            )
            if recovered is not None:
                return recovered

            try:
                base = self._build_base_markdown(job_dir, package)
                output_sections = base.output_sections
                base_gate = self._length_gate(
                    base.markdown,
                    process,
                    base.source_payloads,
                    base.output_sections,
                )
                if not base_gate.passed and self.client is None:
                    message = self._length_error(base_gate)
                    return self._record_failure(
                        job_dir,
                        ledger,
                        message,
                        status_code=StatusCode.LENGTH_ERROR,
                        components=components,
                        configuration=configuration,
                        input_sha256=input_sha256,
                        length=base_gate,
                        sections=self._unchanged_section_checks(output_sections),
                        source_payloads=base.source_payloads,
                    )
            except (FinishMarkdownError, OSError, ValueError) as error:
                return self._record_failure(
                    job_dir,
                    ledger,
                    f"Finish Markdown validation failed: {error}",
                    status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
                    components=components,
                    configuration=configuration,
                    input_sha256=input_sha256,
                )

            warnings = [*self._inherited_warnings(job_dir, process, package), *runtime_warnings]
            selected = base
            section_checks = self._unchanged_section_checks(output_sections)
            polish_results: dict[str, SectionPolishResult] = {}
            if self.client is not None:
                candidate, polish_results, candidate_issues, checker_warnings = self._polish_and_check(
                    job_dir,
                    process,
                    package,
                    base,
                    output_sections,
                )
                warnings.extend(checker_warnings)
                if candidate is not None:
                    selected = candidate
                    section_checks = []
                    for section_id, polish in polish_results.items():
                        warnings.extend(polish.fallback_reasons)
                        section_checks.append(
                            FinishSectionCheck(
                                section_id=section_id,
                                status=(
                                    "fallback"
                                    if polish.fallback_reasons
                                    else "polished" if polish.changed else "unchanged"
                                ),
                                calls=polish.calls,
                                prompt_tokens=polish.prompt_tokens,
                                attempted_prompt_tokens=polish.attempted_prompt_tokens,
                                output_tokens=polish.output_tokens,
                                elapsed_ms=polish.elapsed_ms,
                                findings=list(polish.fallback_reasons),
                            )
                        )
                else:
                    warnings.extend(candidate_issues)
                    for section_id, polish in polish_results.items():
                        warnings.extend(polish.fallback_reasons)
                    polish_by_id = polish_results
                    section_checks = [
                        FinishSectionCheck(
                            section_id=node_id,
                            status="fallback",
                            calls=polish_by_id[node_id].calls if node_id in polish_by_id else 0,
                            prompt_tokens=polish_by_id[node_id].prompt_tokens if node_id in polish_by_id else 0,
                            attempted_prompt_tokens=(
                                polish_by_id[node_id].attempted_prompt_tokens if node_id in polish_by_id else 0
                            ),
                            output_tokens=polish_by_id[node_id].output_tokens if node_id in polish_by_id else 0,
                            elapsed_ms=polish_by_id[node_id].elapsed_ms if node_id in polish_by_id else 0,
                            findings=list(candidate_issues),
                        )
                        for node_id, _ in output_sections
                    ]

            final_gate = self._length_gate(
                selected.markdown,
                process,
                selected.source_payloads,
                selected.output_sections,
            )
            if not final_gate.passed:
                return self._record_failure(
                    job_dir,
                    ledger,
                    self._length_error(final_gate),
                    status_code=StatusCode.LENGTH_ERROR,
                    components=components,
                    configuration=configuration,
                    input_sha256=input_sha256,
                    length=final_gate,
                    sections=section_checks,
                    source_payloads=selected.source_payloads,
                    warnings=warnings,
                )

            if self.client is not None and selected is not base:
                warnings.extend(self._typography_warnings(selected))
            warnings = list(dict.fromkeys([*warnings, *self._process_warning_text(job_dir)]))
            status = StatusCode.SUCCESS_WITH_WARNING if warnings else StatusCode.SUCCESS
            state = "completed_with_warning" if warnings else "completed"
            final_bytes = selected.markdown.encode("utf-8")
            final_sha256 = hashlib.sha256(final_bytes).hexdigest()
            report = FinishCheckReport(
                finish_version=self.VERSION,
                state=state,
                status_code=int(status),
                input_sha256=input_sha256,
                input_components=components,
                configuration=configuration,
                final_summary_path=self.FINAL_PATH,
                final_summary_sha256=final_sha256,
                length=self._length_payload(final_gate),
                sections=section_checks,
                source_payload_sha256=[item.sha256 for item in selected.source_payloads],
                warnings=warnings,
            )
            try:
                self._publish(job_dir, ledger, report, final_bytes)
            except (OSError, ValueError, TypeError) as error:
                return self._result_error(job_dir.name, f"Could not publish Finish output: {error}")
            return FinishResult(
                job_id=job_dir.name,
                status_code=status,
                final_path=job_dir / self.FINAL_PATH,
                markdown=selected.markdown,
                warnings=warnings,
                finish_state=state,
            )

    def _prepare_summary_handoff(self, job_dir: Path) -> str | None:
        ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
        if ledger_path.is_symlink() or not ledger_path.is_file():
            return "Finish ledger is missing or unsafe."
        ledger = StaticMemoryManager.read_frontmatter(ledger_path)
        seam = ledger.get("current_seam")
        if seam == "SUMMARY_REVIEW" or seam == "FINISH_COMPLETE":
            return None
        if seam == "PROCESS_TO_SUMMARY":
            if self.client is None:
                return None
            SummaryOrchestrator(self.counter, self.client).run(job_dir)
            return None
        if seam == "SUMMARY_TO_FINISH":
            process = load_process_handoff(job_dir, ledger)
            package = load_validated_summary_package(
                job_dir,
                ledger,
                process,
                allow_prepared=False,
            )
            if package is not None or self.client is None:
                return None
            SummaryOrchestrator(self.counter, self.client).run(job_dir)
        return None

    def _configuration(self, process: ProcessHandoff) -> dict[str, object]:
        profile = process.plan.profile
        edit_name = "finish" if "finish" in profile.task_budgets else "compose"
        checker_name = "check" if "check" in profile.task_budgets else edit_name
        edit_budget = profile.task_budgets.get(edit_name)
        checker_budget = profile.task_budgets.get(checker_name)
        tokenizer = getattr(self.counter, "tokenizer", self.counter)
        template_sha = getattr(self.counter, "chat_template_sha256", None)
        template = getattr(tokenizer, "chat_template", None)
        if template is not None:
            template_sha = hashlib.sha256(str(template).encode("utf-8")).hexdigest()
        return {
            "editing_mode": "model" if self.client is not None else "deterministic",
            "polisher_version": SectionPolisher.VERSION if self.client is not None else None,
            "checker_prompt_version": self.CHECKER_PROMPT_VERSION if self.client is not None else None,
            "model_name": getattr(self.client, "model", getattr(self.client, "model_name", None)),
            "model_revision": getattr(self.client, "model_revision", None),
            "tokenizer_name": getattr(self.counter, "tokenizer_name", None),
            "tokenizer_revision": getattr(self.counter, "tokenizer_revision", None),
            "chat_template_sha256": template_sha,
            "counter_class": f"{self.counter.__class__.__module__}.{self.counter.__class__.__qualname__}",
            "profile_id": profile.profile_id,
            "profile_fingerprint": profile.fingerprint(),
            "endpoint_context_tokens": profile.endpoint_context_tokens,
            "edit_task": edit_name,
            "edit_max_input_tokens": edit_budget.max_input_tokens if edit_budget else 0,
            "edit_max_new_tokens": edit_budget.max_new_tokens if edit_budget else 0,
            "checker_task": checker_name,
            "checker_max_input_tokens": checker_budget.max_input_tokens if checker_budget else 0,
            "checker_max_new_tokens": checker_budget.max_new_tokens if checker_budget else 0,
        }

    @staticmethod
    def _validate_counter_identity(profile, counter: PromptTokenCounter) -> list[str]:
        tokenizer = getattr(counter, "tokenizer", counter)
        template_hash = getattr(counter, "chat_template_sha256", None)
        template = getattr(tokenizer, "chat_template", None)
        if template is not None:
            template_hash = hashlib.sha256(str(template).encode("utf-8")).hexdigest()
        actual = {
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
                "Finish token counter differs from the Process context profile: " + ", ".join(mismatches)
            )
        missing = [field for field, value in actual.items() if value is None]
        if missing and profile.status == "calibrated":
            raise SummaryExecutionError(
                "Calibrated Finish requires verified token counter identity fields: " + ", ".join(missing)
            )
        if missing:
            return ["finish_token_counter_identity_unverified:" + ",".join(missing)]
        return []

    def _input_components(
        self,
        job_dir: Path,
        process: ProcessHandoff,
        package: ValidatedSummaryPackage,
    ) -> dict[str, str]:
        values = {
            "summary_check_sha256": package.report_sha256,
            "summary_draft_sha256": package.draft_sha256,
            "execution_plan_sha256": package.report.execution_plan_sha256,
            "process_handoff_sha256": process.fingerprint,
            "constitution_sha256": self._artifact_sha256(job_dir, "01_TASK_CONSTITUTION.md"),
            "glossary_sha256": self._artifact_sha256(job_dir, "02_DOMAIN_GLOSSARY_AND_ARC.md"),
        }
        return values

    @staticmethod
    def _input_fingerprint(
        version: str,
        components: dict[str, str],
        configuration: dict[str, object],
    ) -> str:
        payload = {"finish_version": version, "input_components": components, "configuration": configuration}
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _artifact_sha256(job_dir: Path, relative_path: str) -> str:
        path = safe_artifact_path(job_dir, relative_path)
        if path is None or path.is_symlink() or not path.is_file():
            raise SummaryExecutionError(f"Finish input artifact is missing or unsafe: {relative_path}")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _replay_published(
        self,
        job_dir: Path,
        ledger: dict[str, Any],
        process: ProcessHandoff,
        package: ValidatedSummaryPackage,
    ) -> FinishResult:
        report_path = safe_artifact_path(job_dir, str(ledger.get("finish_check_path", "")))
        final_path = safe_artifact_path(job_dir, str(ledger.get("final_summary_path", "")))
        if (
            report_path is None
            or final_path is None
            or ledger.get("finish_check_path") != self.REPORT_PATH
            or ledger.get("final_summary_path") != self.FINAL_PATH
            or report_path.is_symlink()
            or final_path.is_symlink()
            or not report_path.is_file()
            or not final_path.is_file()
        ):
            raise SummaryExecutionError("published Finish report or Markdown is missing or unsafe")
        report_bytes = report_path.read_bytes()
        if hashlib.sha256(report_bytes).hexdigest() != ledger.get("finish_check_sha256"):
            raise SummaryExecutionError("published Finish report hash does not match its ledger")
        try:
            report = FinishCheckReport.model_validate_json(report_bytes)
        except ValueError as error:
            raise SummaryExecutionError(f"published Finish report is invalid: {error}") from error
        final_bytes = final_path.read_bytes()
        actual_final_sha = hashlib.sha256(final_bytes).hexdigest()
        if (
            report.state not in {"completed", "completed_with_warning"}
            or report.final_summary_path != self.FINAL_PATH
            or report.final_summary_sha256 != actual_final_sha
            or ledger.get("final_summary_sha256") != actual_final_sha
        ):
            raise SummaryExecutionError("published final summary hash does not match its report or ledger")
        components = self._input_components(job_dir, process, package)
        expected_input = self._input_fingerprint(report.finish_version, components, report.configuration)
        if report.input_components != components or report.input_sha256 != expected_input:
            raise SummaryExecutionError("published Finish input fingerprint no longer matches its source package")
        if (
            ledger.get("finish_state") != report.state
            or int(ledger.get("finish_status_code", -1)) != report.status_code
            or ledger.get("finish_input_sha256") != report.input_sha256
        ):
            raise SummaryExecutionError("published Finish status does not match its ledger")
        try:
            markdown = final_bytes.decode("utf-8")
        except UnicodeDecodeError as error:
            raise SummaryExecutionError("published final summary is not valid UTF-8") from error
        base = self._build_base_markdown(job_dir, package)
        validate_final_structure(
            markdown,
            protected_payloads=[item.text for item in base.source_payloads],
            expected_headings=[heading for _, heading in base.output_sections],
        )
        self._validate_persisted_length(report.length, process)
        expected_section_ids = [node_id for node_id, _ in base.output_sections]
        if [item.section_id for item in report.sections] != expected_section_ids:
            raise SummaryExecutionError("published Finish section checks do not match the output plan")
        if report.source_payload_sha256 != [item.sha256 for item in base.source_payloads]:
            raise SummaryExecutionError("published Finish source payload checks do not match the Summary handoff")
        return FinishResult(
            job_id=job_dir.name,
            status_code=StatusCode(report.status_code),
            final_path=final_path,
            markdown=markdown,
            warnings=list(report.warnings),
            finish_state=report.state,
        )

    def _recover_interrupted_publication(
        self,
        job_dir: Path,
        ledger: dict[str, Any],
        process: ProcessHandoff,
        package: ValidatedSummaryPackage,
        components: dict[str, str],
        configuration: dict[str, object],
        input_sha256: str,
    ) -> FinishResult | None:
        report_path = job_dir / self.REPORT_PATH
        final_path = job_dir / self.FINAL_PATH
        if report_path.is_symlink() or final_path.is_symlink() or not report_path.is_file() or not final_path.is_file():
            return None
        try:
            report_bytes = report_path.read_bytes()
            report = FinishCheckReport.model_validate_json(report_bytes)
            final_bytes = final_path.read_bytes()
        except (OSError, ValueError):
            return None
        actual_final_sha = hashlib.sha256(final_bytes).hexdigest()
        if (
            report.state not in {"completed", "completed_with_warning"}
            or report.finish_version != self.VERSION
            or report.input_components != components
            or report.configuration != configuration
            or report.input_sha256 != input_sha256
            or report.final_summary_sha256 != actual_final_sha
        ):
            return None
        try:
            markdown = final_bytes.decode("utf-8")
            base = self._build_base_markdown(job_dir, package)
            validate_final_structure(
                markdown,
                protected_payloads=[item.text for item in base.source_payloads],
                expected_headings=[heading for _, heading in base.output_sections],
            )
            self._validate_persisted_length(report.length, process)
        except (UnicodeDecodeError, FinishMarkdownError, SummaryExecutionError, ValueError):
            return None
        if [item.section_id for item in report.sections] != [node_id for node_id, _ in base.output_sections]:
            return None
        if report.source_payload_sha256 != [item.sha256 for item in base.source_payloads]:
            return None
        try:
            self._commit_ledger(job_dir, ledger, report, hashlib.sha256(report_bytes).hexdigest())
        except (OSError, ValueError, TypeError) as error:
            return self._result_error(
                job_dir.name,
                f"Could not recover Finish ledger publication: {type(error).__name__}: {error}",
            )
        return FinishResult(
            job_id=job_dir.name,
            status_code=StatusCode(report.status_code),
            final_path=final_path,
            markdown=markdown,
            warnings=list(report.warnings),
            finish_state=report.state,
        )

    def _polish_and_check(
        self,
        job_dir: Path,
        process: ProcessHandoff,
        package: ValidatedSummaryPackage,
        base: MarkdownBuild,
        output_sections: list[tuple[str, str]],
    ) -> tuple[MarkdownBuild | None, dict[str, SectionPolishResult], list[str], list[str]]:
        profile = process.plan.profile
        edit_name = "finish" if "finish" in profile.task_budgets else "compose"
        check_name = "check" if "check" in profile.task_budgets else edit_name
        edit_budget = profile.task_budgets.get(edit_name)
        check_budget = profile.task_budgets.get(check_name)
        if edit_budget is None or check_budget is None:
            return None, {}, ["Finish could not find an edit and Checker budget; the approved Summary was retained."], []
        polisher = SectionPolisher(
            counter=self.counter,
            client=self.client,
            max_input_tokens=edit_budget.max_input_tokens,
            max_new_tokens=edit_budget.max_new_tokens,
            endpoint_context_tokens=profile.endpoint_context_tokens,
        )
        glossary = self._glossary_terms(job_dir)
        results: dict[str, SectionPolishResult] = {}
        candidate_sections: dict[str, str] = {}
        approved_claims_by_section: dict[str, list[str]] = {}
        for claim in package.report.claims:
            claims = approved_claims_by_section.setdefault(claim.section_id, [])
            if claim.claim.strip().casefold() not in {item.strip().casefold() for item in claims}:
                claims.append(claim.claim)
        for node_id, _title in output_sections:
            polish = polisher.polish(
                section_id=node_id,
                text=base.editable_section_texts[node_id],
                tone_profile=process.constitution.tone_profile,
                approved_claims=approved_claims_by_section.get(node_id, []),
                glossary_terms=glossary,
            )
            results[node_id] = polish
            candidate_sections[node_id] = polish.text
        if not any(item.changed for item in results.values()):
            issues = [reason for item in results.values() for reason in item.fallback_reasons]
            return (None if issues else base), results, issues, []
        checker = SummaryQualityController(self.counter, self.client)
        try:
            def evaluate(
                sections: dict[str, str],
            ) -> tuple[MarkdownBuild, Any | None, list[str], list[str], list[str]]:
                candidate = render_final_markdown(base.title, output_sections, sections, base.source_payloads)
                gate = self._length_gate(
                    candidate.markdown,
                    process,
                    candidate.source_payloads,
                    candidate.output_sections,
                )
                if not gate.passed:
                    return candidate, None, [self._length_error(gate)], [], []
                checker_sections = self._checker_section_texts(
                    candidate.editable_section_texts,
                    candidate.source_payloads,
                )
                assessment = checker.assess_candidate(
                    package.result,
                    process_plan=process.plan,
                    manifest=process.manifest,
                    constitution=process.constitution,
                    chunks=process.chunks,
                    job_dir=job_dir,
                    section_texts=checker_sections,
                )
                assessment_issues = validate_quality_assessment(
                    assessment,
                    ignore_finding_codes={"final_length_out_of_range"},
                    required_requirement_ids=[item["id"] for item in process.constitution.user_requirements],
                )
                coverage_issues = checker.verify_approved_claim_coverage(
                    approved_claims=package.report.claims,
                    candidate_claims=assessment.claims,
                    candidate_units=assessment.draft_units,
                    section_texts=checker_sections,
                    max_input_tokens=check_budget.max_input_tokens,
                    max_output_tokens=check_budget.max_new_tokens,
                    endpoint_context_tokens=profile.endpoint_context_tokens,
                )
                checker_warnings = [
                    finding.message
                    for finding in assessment.findings
                    if finding.severity == "warning"
                ]
                return candidate, assessment, assessment_issues, coverage_issues, checker_warnings

            candidate, assessment, assessment_issues, coverage_issues, checker_warnings = evaluate(candidate_sections)
            issues = list(dict.fromkeys([*assessment_issues, *coverage_issues]))
            if issues:
                failed_sections = self._checker_failure_sections(
                    assessment_issues=assessment_issues,
                    coverage_issues=coverage_issues,
                    assessment=assessment,
                    process=process,
                    output_sections=output_sections,
                )
                section_ids = {node_id for node_id, _ in output_sections}
                if failed_sections and failed_sections < section_ids:
                    hybrid_sections = dict(candidate_sections)
                    for section_id in failed_sections:
                        hybrid_sections[section_id] = base.editable_section_texts[section_id]
                        results[section_id].fallback_reasons.append(
                            "Checker rejected edits in this section; restored approved Summary text: "
                            + "; ".join(issues)
                        )
                    (
                        hybrid,
                        _hybrid_assessment,
                        hybrid_assessment_issues,
                        hybrid_coverage_issues,
                        hybrid_warnings,
                    ) = evaluate(hybrid_sections)
                    hybrid_issues = list(dict.fromkeys([*hybrid_assessment_issues, *hybrid_coverage_issues]))
                    self._merge_checker_usage(results, checker.usage_by_section)
                    if not hybrid_issues:
                        return hybrid, results, [], hybrid_warnings
                    return None, results, list(dict.fromkeys([*issues, *hybrid_issues])), hybrid_warnings
                self._merge_checker_usage(results, checker.usage_by_section)
                return None, results, issues, checker_warnings
            self._merge_checker_usage(results, checker.usage_by_section)
            return candidate, results, [], checker_warnings
        except Exception as error:
            self._merge_checker_usage(results, checker.usage_by_section)
            return None, results, [f"Finish candidate failed Checker validation ({type(error).__name__}: {error})."], []

    @staticmethod
    def _checker_failure_sections(
        *,
        assessment_issues: list[str],
        coverage_issues: list[str],
        assessment: Any | None,
        process: ProcessHandoff,
        output_sections: list[tuple[str, str]],
    ) -> set[str] | None:
        """Return safely attributable failed sections; None means a global failure."""
        section_ids = {node_id for node_id, _ in output_sections}
        if (
            not section_ids
            or assessment is None
            or getattr(assessment, "structure_passed", False) is not True
        ):
            return None

        requirements = getattr(assessment, "requirements", [])
        expected_requirement_ids = [item["id"] for item in process.constitution.user_requirements]
        observed_ids = [getattr(item, "requirement_id", None) for item in requirements]
        if (
            any(not isinstance(item, str) or not item for item in observed_ids)
            or len(observed_ids) != len(set(observed_ids))
            or len(observed_ids) != len(expected_requirement_ids)
            or set(observed_ids) != set(expected_requirement_ids)
        ):
            return None

        requirement_sections: dict[str, set[str]] = {}
        for node in getattr(process.plan, "nodes", []):
            node_id = getattr(node, "node_id", None)
            if node_id not in section_ids:
                continue
            for requirement_id in getattr(node, "requirement_ids", []):
                requirement_sections.setdefault(requirement_id, set()).add(node_id)

        failed_sections: set[str] = set()
        known_assessment_issues: set[str] = set()
        for requirement in requirements:
            requirement_id = requirement.requirement_id
            if requirement.status == "verified":
                continue
            affected = requirement_sections.get(requirement_id)
            if not affected:
                return None
            failed_sections.update(affected)
            known_assessment_issues.add(
                f"edited Summary omitted or weakened requirement {requirement_id}"
            )

        for claim in getattr(assessment, "claims", []):
            if claim.status == "supported" and claim.evidence:
                continue
            section_id = getattr(claim, "section_id", None)
            if section_id not in section_ids:
                return None
            failed_sections.add(section_id)
            known_assessment_issues.add(
                f"edited Summary has an unsupported or unevidenced claim in {section_id}"
            )

        for finding in getattr(assessment, "findings", []):
            if finding.severity != "blocking" or getattr(finding, "code", None) == "final_length_out_of_range":
                continue
            section_id = getattr(finding, "section_id", None)
            if section_id in section_ids:
                failed_sections.add(section_id)
            else:
                requirement_id = getattr(finding, "requirement_id", None)
                affected = requirement_sections.get(requirement_id, set())
                if not affected:
                    return None
                failed_sections.update(affected)
            known_assessment_issues.add(getattr(finding, "message", ""))

        if any(issue not in known_assessment_issues for issue in assessment_issues):
            return None

        for issue in coverage_issues:
            affected = [
                section_id
                for section_id in section_ids
                if re.search(rf"(?:\bfor|\bin)\s+{re.escape(section_id)}(?=$|[\s:.,;])", issue)
            ]
            if len(affected) != 1:
                return None
            failed_sections.add(affected[0])
        return failed_sections or None

    @staticmethod
    def _merge_checker_usage(
        results: dict[str, SectionPolishResult],
        usage_by_section: dict[str, dict[str, int | float]],
    ) -> None:
        for section_id, usage in usage_by_section.items():
            result = results.get(section_id)
            if result is None:
                continue
            result.calls += usage.get("calls", 0)
            result.prompt_tokens += usage.get("prompt_tokens", 0)
            result.attempted_prompt_tokens += usage.get("attempted_prompt_tokens", 0)
            result.output_tokens += usage.get("output_tokens", 0)
            result.elapsed_ms += float(usage.get("elapsed_ms", 0))

    @staticmethod
    def _checker_section_texts(
        sections: dict[str, str],
        payloads: list[SourcePayload],
    ) -> dict[str, str]:
        result = dict(sections)
        for payload in payloads:
            wrapper = (
                f"<!-- TEXTSUM_PRESERVED_SOURCE: {payload.reference} -->\n\n"
                f"**Source:** `{payload.reference}`\n\n{payload.text}\n\n"
                "<!-- /TEXTSUM_PRESERVED_SOURCE -->"
            )
            section = result.get(payload.section_id, "")
            if section.count(payload.placeholder) != 1:
                raise FinishMarkdownError(f"preserved source payload moved or duplicated: {payload.reference}")
            result[payload.section_id] = section.replace(payload.placeholder, wrapper, 1)
        return result

    def _length_gate(
        self,
        markdown: str,
        process: ProcessHandoff,
        source_payloads: list[SourcePayload] | None = None,
        output_sections: list[tuple[str, str]] | None = None,
    ) -> LengthGate:
        constitution = process.constitution
        if constitution.length_unit_priority == "tokens" and constitution.target_token_min is not None:
            unit = "tokens"
            minimum = constitution.target_token_min
            maximum = constitution.target_token_max or minimum
        else:
            unit = "words"
            minimum = constitution.target_word_min
            maximum = constitution.target_word_max
        return validate_final_markdown(
            markdown,
            unit=unit,
            minimum=minimum,
            maximum=maximum,
            counter=self.counter,
            protected_payloads=[item.text for item in source_payloads or []],
            expected_headings=[heading for _, heading in output_sections] if output_sections is not None else None,
        )

    @staticmethod
    def _validate_persisted_length(length: dict[str, object] | None, process: ProcessHandoff) -> None:
        constitution = process.constitution
        if constitution.length_unit_priority == "tokens" and constitution.target_token_min is not None:
            expected_unit = "tokens"
            expected_minimum = constitution.target_token_min
            expected_maximum = constitution.target_token_max or expected_minimum
        else:
            expected_unit = "words"
            expected_minimum = constitution.target_word_min
            expected_maximum = constitution.target_word_max
        if (
            length is None
            or length.get("unit") != expected_unit
            or length.get("minimum") != expected_minimum
            or length.get("maximum") != expected_maximum
            or length.get("passed") is not True
            or type(length.get("actual")) is not int
            or not expected_minimum <= length["actual"] <= expected_maximum
        ):
            raise SummaryExecutionError("published Finish length check does not match the constitution")

    @staticmethod
    def _length_error(gate: LengthGate) -> str:
        return f"Final summary has {gate.actual} {gate.unit}; required range is {gate.minimum}-{gate.maximum}."

    @staticmethod
    def _length_payload(gate: LengthGate) -> dict[str, int | str | bool]:
        return {
            "unit": gate.unit,
            "minimum": gate.minimum,
            "maximum": gate.maximum,
            "actual": gate.actual,
            "passed": gate.passed,
        }

    @staticmethod
    def _section_title(node_id: str, package: ValidatedSummaryPackage) -> str:
        node = next((item for item in package.result.execution_plan.nodes if item.node_id == node_id), None)
        if node is None:
            raise SummaryExecutionError(f"Finish output node is missing from the execution plan: {node_id}")
        return node.section_title or node.node_id

    def _build_base_markdown(self, job_dir: Path, package: ValidatedSummaryPackage) -> MarkdownBuild:
        output_sections = [
            (node_id, self._section_title(node_id, package))
            for node_id in package.result.execution_plan.output_node_ids
        ]
        return build_final_markdown(
            package.result.final_text,
            output_sections,
            job_dir=job_dir,
        )

    @staticmethod
    def _unchanged_section_checks(output_sections: list[tuple[str, str]]) -> list[FinishSectionCheck]:
        return [FinishSectionCheck(section_id=node_id, status="unchanged") for node_id, _ in output_sections]

    def _inherited_warnings(
        self,
        job_dir: Path,
        process: ProcessHandoff,
        package: ValidatedSummaryPackage,
    ) -> list[str]:
        warnings = [item.message for item in package.report.findings if item.severity == "warning"]
        warnings.extend(package.result.warnings)
        warnings.extend(process.constitution.warnings)
        if process.plan.profile_status == "provisional":
            warnings.append("The model context profile has not passed held-out calibration.")
        return list(dict.fromkeys([*warnings, *self._process_warning_text(job_dir)]))

    @staticmethod
    def _process_warning_text(job_dir: Path) -> list[str]:
        path = job_dir / "03_PROGRESS_AND_STRIKES.md"
        if path.is_symlink() or not path.is_file():
            return []
        text = path.read_text(encoding="utf-8")
        match = re.search(r"(?ms)^## Warnings\s*$\n(.*?)(?=^## |\Z)", text)
        if not match:
            return []
        return [line[2:].strip() for line in match.group(1).splitlines() if line.startswith("- ") and line[2:].strip()]

    @staticmethod
    def _glossary_terms(job_dir: Path) -> list[str]:
        path = job_dir / "02_DOMAIN_GLOSSARY_AND_ARC.md"
        if path.is_symlink() or not path.is_file():
            return []
        values = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("- "):
                value = line[2:].strip()
                if value and not value.casefold().startswith("no terms detected"):
                    values.append(value[:160])
        return values[:40]

    @staticmethod
    def _typography_warnings(build: MarkdownBuild) -> list[str]:
        warnings: list[str] = []
        editable_by_section: dict[str, str] = {}
        for node_id, source in build.editable_section_texts.items():
            masked, _code = _mask_code(source)
            masked = re.sub(r"(?m)^#{1,6}[ \t]+.*$", "", masked)
            editable_by_section[node_id] = _mask_math_spans(masked)
        editable_text = "\n\n".join(editable_by_section.values())
        if re.search(r"\*{3}|_{3}", editable_text):
            warnings.append("Finish uses combined bold and italic emphasis, which is not allowed.")
        italic_text = [
            match.group(1) or match.group(2)
            for match in re.finditer(
                r"(?<!\*)\*([^*\n]+)\*(?!\*)|(?<!_)_([^_\n]+)_(?!_)",
                editable_text,
            )
        ]
        italic_words = sum(len(re.findall(r"(?u)\b[\w]+(?:['’][\w]+)?\b", item)) for item in italic_text)
        visible_words = max(1, len(re.findall(r"(?u)\b[\w]+(?:['’][\w]+)?\b", editable_text)))
        ratio = italic_words / visible_words
        if not 0.03 <= ratio <= 0.08:
            warnings.append("Finish emphasis falls outside the 3-8% italicized-word target.")
        for node_id, text in editable_by_section.items():
            spans = re.findall(
                r"(?<!\*)\*([^*\n]+)\*(?!\*)|(?<!_)_([^_\n]+)_(?!_)",
                text,
            )
            if not 1 <= len(spans) <= 2:
                warnings.append(f"Finish emphasis target is outside 1-2 short spans in {node_id}.")
        return warnings

    def _publish(
        self,
        job_dir: Path,
        ledger: dict[str, Any],
        report: FinishCheckReport,
        final_bytes: bytes,
    ) -> None:
        final_path = job_dir / self.FINAL_PATH
        report_path = job_dir / self.REPORT_PATH
        if final_path.is_symlink() or report_path.is_symlink():
            raise OSError("Finish output path is an unsafe symbolic link")
        self._atomic_write(final_path, final_bytes)
        StaticMemoryManager._write_json(report_path, report.model_dump(mode="json"))
        report_bytes = report_path.read_bytes()
        self._commit_ledger(job_dir, ledger, report, hashlib.sha256(report_bytes).hexdigest())

    def _commit_ledger(
        self,
        job_dir: Path,
        ledger: dict[str, Any],
        report: FinishCheckReport,
        report_sha256: str,
    ) -> None:
        progress_path = job_dir / "03_PROGRESS_AND_STRIKES.md"
        ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
        if any(path.is_symlink() for path in (progress_path, ledger_path)):
            raise OSError("Finish progress or ledger path is an unsafe symbolic link")
        progress_metadata = StaticMemoryManager.read_frontmatter(progress_path)
        progress_body = self._markdown_body(progress_path.read_text(encoding="utf-8"))
        progress_body = self._replace_section(
            progress_body,
            "Phase 3 Finish",
            self._progress_section(report),
        )
        progress_metadata.update(
            {
                "current_phase": "FINISH",
                "finish_state": report.state,
                "finish_status_code": report.status_code,
            }
        )
        StaticMemoryManager._write_markdown(progress_path, progress_metadata, progress_body)

        ledger_metadata = dict(ledger)
        ledger_metadata.pop("finish_error", None)
        ledger_metadata.update(
            {
                "current_phase": "FINISH",
                "current_seam": "FINISH_COMPLETE",
                "finish_state": report.state,
                "finish_status_code": report.status_code,
                "finish_check_path": self.REPORT_PATH,
                "finish_check_sha256": report_sha256,
                "final_summary_path": self.FINAL_PATH,
                "final_summary_sha256": report.final_summary_sha256,
                "finish_input_sha256": report.input_sha256,
            }
        )
        ledger_body = self._markdown_body(ledger_path.read_text(encoding="utf-8"))
        ledger_body = self._replace_section(
            ledger_body,
            "7. Finish Publication",
            self._ledger_section(report),
        )
        StaticMemoryManager._write_markdown(ledger_path, ledger_metadata, ledger_body)

    def _record_failure(
        self,
        job_dir: Path,
        ledger: dict[str, Any],
        message: str,
        *,
        status_code: StatusCode,
        components: dict[str, str] | None = None,
        configuration: dict[str, object] | None = None,
        input_sha256: str | None = None,
        length: LengthGate | None = None,
        sections: list[FinishSectionCheck] | None = None,
        source_payloads: list[SourcePayload] | None = None,
        warnings: list[str] | None = None,
    ) -> FinishResult:
        report = FinishCheckReport(
            finish_version=self.VERSION,
            state="failed",
            status_code=int(status_code),
            input_sha256=input_sha256,
            input_components=components or {},
            configuration=configuration or {},
            length=self._length_payload(length) if length else None,
            sections=sections or [],
            source_payload_sha256=[item.sha256 for item in source_payloads or []],
            warnings=list(dict.fromkeys(warnings or [])),
            error_message=message,
        )
        try:
            report_path = job_dir / self.REPORT_PATH
            if report_path.is_symlink():
                raise OSError("Finish report path is an unsafe symbolic link")
            StaticMemoryManager._write_json(report_path, report.model_dump(mode="json"))
            report_sha = hashlib.sha256(report_path.read_bytes()).hexdigest()
            ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
            if ledger_path.is_file() and not ledger_path.is_symlink():
                progress_path = job_dir / "03_PROGRESS_AND_STRIKES.md"
                if progress_path.is_file() and not progress_path.is_symlink():
                    progress_metadata = StaticMemoryManager.read_frontmatter(progress_path)
                    progress_body = self._markdown_body(progress_path.read_text(encoding="utf-8"))
                    progress_body = self._replace_section(
                        progress_body,
                        "Phase 3 Finish",
                        self._progress_section(report),
                    )
                    progress_metadata.update({"current_phase": "FINISH", "finish_state": "failed"})
                    StaticMemoryManager._write_markdown(progress_path, progress_metadata, progress_body)
                ledger_metadata = dict(ledger)
                ledger_metadata.update(
                    {
                        "finish_state": "failed",
                        "finish_status_code": int(status_code),
                        "finish_check_path": self.REPORT_PATH,
                        "finish_check_sha256": report_sha,
                        "finish_error": message,
                    }
                )
                ledger_body = self._markdown_body(ledger_path.read_text(encoding="utf-8"))
                ledger_body = self._replace_section(
                    ledger_body,
                    "7. Finish Publication",
                    self._ledger_section(report),
                )
                StaticMemoryManager._write_markdown(ledger_path, ledger_metadata, ledger_body)
        except (OSError, ValueError, TypeError):
            pass
        return FinishResult(
            job_id=job_dir.name,
            status_code=status_code,
            warnings=list(dict.fromkeys(warnings or [])),
            error_message=message,
            finish_state="failed",
        )

    @staticmethod
    def _result_error(job_id: str, message: str) -> FinishResult:
        return FinishResult(
            job_id=job_id,
            status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
            error_message=message,
            finish_state="failed",
        )

    def _progress_section(self, report: FinishCheckReport) -> str:
        lines = [
            "## Phase 3 Finish",
            "",
            f"- State: `{report.state}`",
            f"- Status code: `{report.status_code}`",
        ]
        if report.final_summary_path:
            lines.extend(
                [
                    f"- Final Markdown: `{report.final_summary_path}`",
                    f"- Final SHA-256: `{report.final_summary_sha256}`",
                ]
            )
        if report.error_message:
            lines.append(f"- Error: {report.error_message}")
        if report.warnings:
            lines.extend(["", "### Warnings", *[f"- {item}" for item in report.warnings]])
        return "\n".join(lines) + "\n"

    def _ledger_section(self, report: FinishCheckReport) -> str:
        lines = [
            "## 7. Finish Publication",
            "",
            f"- State: `{report.state}`",
            f"- Status code: `{report.status_code}`",
            f"- Check report: [`{self.REPORT_PATH}`]({self.REPORT_PATH})",
        ]
        if report.final_summary_path:
            lines.append(f"- Final summary: [`{report.final_summary_path}`]({report.final_summary_path})")
        if report.error_message:
            lines.append(f"- Error: {report.error_message}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def _markdown_body(markdown: str) -> str:
        marker = markdown.find("\n---\n", 4)
        if marker < 0:
            raise ValueError("artifact has no closing front matter delimiter")
        return markdown[marker + len("\n---\n") :].lstrip("\n")

    @staticmethod
    def _replace_section(body: str, heading: str, replacement: str) -> str:
        pattern = re.compile(rf"(?ms)^## {re.escape(heading)}\s*$.*?(?=^## |\Z)")
        matches = list(pattern.finditer(body))
        if len(matches) > 1:
            raise ValueError(f"progress artifact contains repeated section: {heading}")
        if matches:
            return pattern.sub(lambda _match: replacement.rstrip() + "\n\n", body, count=1).rstrip() + "\n"
        return body.rstrip() + "\n\n" + replacement.strip() + "\n"

    @staticmethod
    def _atomic_write(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temp_name, path)
        finally:
            if os.path.exists(temp_name):
                os.unlink(temp_name)


def summarize_book(
    request: ProcessInput,
    *,
    settings: Settings,
    counter: HuggingFaceTokenCounter,
    client: ChatClient,
) -> FinishResult:
    """Run Process, Summary, and Finish in order and return the product result."""
    if settings.pyramid_context_profile_path is None:
        return FinishResult(
            job_id=request.job_id,
            status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
            error_message="The Phase 2 pipeline requires a configured adaptive context profile.",
            finish_state="process_failed",
        )
    pipeline_settings = settings
    if settings.pyramid_plan_version != 2:
        from dataclasses import replace

        pipeline_settings = replace(settings, pyramid_plan_version=2)
    process_result = process_document(request, settings=pipeline_settings, token_counter=counter, llm_client=client)
    if not process_result.success or process_result.job_dir is None:
        code = (
            process_result.early_status_code
            if process_result.early_status_code is not None
            else StatusCode.SYSTEM_OR_MODEL_ERROR
        )
        return FinishResult(
            job_id=request.job_id,
            status_code=code,
            error_message=process_result.error_message or "Process did not produce a job handoff.",
            finish_state="process_failed",
        )
    ledger = StaticMemoryManager.read_frontmatter(process_result.job_dir / "00_ACTIVE_LEDGER.md")
    if ledger.get("current_seam") == "SUMMARY_REVIEW":
        return FinishOrchestrator(counter=counter, client=client).run(process_result.job_dir)
    try:
        SummaryOrchestrator(counter, client).run(process_result.job_dir)
    except Exception as error:
        return FinishResult(
            job_id=request.job_id,
            status_code=StatusCode.SYSTEM_OR_MODEL_ERROR,
            error_message=f"Summary failed: {type(error).__name__}: {error}",
            finish_state="summary_failed",
        )
    ledger = StaticMemoryManager.read_frontmatter(process_result.job_dir / "00_ACTIVE_LEDGER.md")
    if ledger.get("current_seam") == "SUMMARY_REVIEW":
        return FinishOrchestrator(counter=counter, client=client).run(process_result.job_dir)
    return FinishOrchestrator(counter=counter, client=client).run(process_result.job_dir)
