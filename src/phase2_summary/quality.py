"""Check, revise, and retain source-grounded Phase 2 drafts."""

from __future__ import annotations

import json
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from src.models.schemas import (
    ChapterManifest,
    L0Chunk,
    PyramidNodePlan,
    PyramidPlan,
    SummaryMode,
    TaskConstitution,
)
from src.phase2_summary.pyramid_executor import (
    PromptTokenCounter,
    SummaryExecutionError,
    SummaryExecutionResult,
)


class SummaryFinding(BaseModel):
    severity: Literal["blocking", "warning"]
    code: str = Field(min_length=1)
    message: str = Field(min_length=1)
    section_id: str | None = None
    requirement_id: str | None = None
    source_refs: list[str] = Field(default_factory=list)


class RequirementReview(BaseModel):
    requirement_id: str
    status: Literal["verified", "unsupported", "missing"]
    source_refs: list[str] = Field(default_factory=list)
    note: str = ""


class VerifiedSource(BaseModel):
    requirement_id: str | None = None
    source_path: str
    locator: dict[str, str | int] | None = None


class ClaimEvidence(BaseModel):
    source_ref: str
    quote: str = Field(min_length=8)


class ClaimReview(BaseModel):
    section_id: str
    draft_unit_id: str | None = None
    claim: str = Field(min_length=1)
    status: Literal["supported", "unsupported"]
    evidence: list[ClaimEvidence] = Field(default_factory=list)


class DraftUnitReview(BaseModel):
    section_id: str
    unit_id: str
    draft_quote: str
    contains_factual_claims: bool


class LengthReview(BaseModel):
    unit: Literal["words", "tokens"]
    minimum: int
    maximum: int
    actual: int


class SummaryCheckReport(BaseModel):
    schema_version: Literal[1] = 1
    quality_version: str = Field(min_length=1)
    draft_path: str
    draft_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    process_plan_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    process_handoff_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    execution_revision: int = Field(ge=1)
    execution_plan_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    verdict: Literal["passed", "passed_with_warning", "needs_review"]
    length: LengthReview
    structure_passed: bool
    requirements: list[RequirementReview] = Field(default_factory=list)
    claims: list[ClaimReview] = Field(default_factory=list)
    draft_units: list[DraftUnitReview] = Field(default_factory=list)
    verified_sources: list[VerifiedSource] = Field(default_factory=list)
    findings: list[SummaryFinding] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_verdict_matches_findings(self) -> SummaryCheckReport:
        if any(item.severity == "blocking" for item in self.findings):
            expected_verdict = "needs_review"
        elif self.findings:
            expected_verdict = "passed_with_warning"
        else:
            expected_verdict = "passed"
        if self.verdict != expected_verdict:
            raise ValueError("summary check verdict does not match finding severities")
        return self


@dataclass(slots=True)
class SummaryAssessment:
    final_text: str
    length: LengthReview
    structure_passed: bool
    requirements: list[RequirementReview]
    claims: list[ClaimReview]
    draft_units: list[DraftUnitReview]
    verified_sources: list[VerifiedSource]
    findings: list[SummaryFinding]

    @property
    def verdict(self) -> str:
        if any(item.severity == "blocking" for item in self.findings):
            return "needs_review"
        if self.findings:
            return "passed_with_warning"
        return "passed"


class _RequirementResponse(BaseModel):
    requirement_id: str
    status: Literal["verified", "unsupported", "missing"]
    source_refs: list[str] = Field(default_factory=list)
    note: str = ""


class _SourceResponse(BaseModel):
    requirement_id: str | None = None
    source_path: str
    locator: dict[str, str | int] | None = None


class _ClaimEvidenceResponse(BaseModel):
    source_ref: str
    quote: str = Field(min_length=8)


class _ClaimResponse(BaseModel):
    draft_unit_id: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    status: Literal["supported", "unsupported"]
    evidence: list[_ClaimEvidenceResponse] = Field(default_factory=list)


class _DraftUnitResponse(BaseModel):
    unit_id: str = Field(min_length=1)
    draft_quote: str = Field(min_length=1)
    contains_factual_claims: bool


class _SectionResponse(BaseModel):
    reviewed_units: list[_DraftUnitResponse] = Field(default_factory=list)
    claims: list[_ClaimResponse] = Field(default_factory=list)
    requirements: list[_RequirementResponse] = Field(default_factory=list)
    verified_sources: list[_SourceResponse] = Field(default_factory=list)
    findings: list[SummaryFinding] = Field(default_factory=list)


@dataclass(slots=True)
class _Evidence:
    source_path: str
    kind: str
    text: str


class SummaryQualityController:
    VERSION = "quality_v5"
    MAX_REVISIONS_PER_SECTION = 3
    DEFAULT_MAX_UNITS_PER_CHECK_BATCH = 6
    OMISSION_NOTICE = re.compile(
        r"(?im)^\[Additional source (?:text omitted\.?|lines omitted\.[^\]\n]*)\]\s*$"
    )
    PRESERVED_SOURCE_BLOCK = re.compile(
        r"(?ms)^<!-- TEXTSUM_PRESERVED_SOURCE: [^\n]+ -->\n.*?\n<!-- /TEXTSUM_PRESERVED_SOURCE -->$"
    )
    _ABBREVIATION_DOT = re.compile(
        r"(?i)\b(?:mr|mrs|ms|dr|prof|sr|jr|st|rev|hon|gen|col|lt|capt|sgt|"
        r"inc|ltd|corp|co|vol|no|fig|eq|sec|ch|chap|pp|p|vs|etc|e\.g|i\.e|et\s+al|u\.s|u\.k)\.(?=\s)"
    )
    _INITIAL_DOT = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")

    def __init__(self, counter: PromptTokenCounter, client: object) -> None:
        self.counter = counter
        self.client = client
        self.usage_by_section: dict[str, dict[str, int | float]] = {}

    def _record_usage(
        self,
        section_id: str,
        prompt_tokens: int,
        output_tokens: int,
        elapsed_ms: float = 0.0,
    ) -> None:
        usage = self.usage_by_section.setdefault(
            section_id,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "attempted_prompt_tokens": 0,
                "output_tokens": 0,
                "elapsed_ms": 0.0,
            },
        )
        usage["calls"] += 1
        usage["prompt_tokens"] += prompt_tokens
        usage["output_tokens"] += output_tokens
        usage["elapsed_ms"] += elapsed_ms

    def _record_attempt(self, section_id: str, prompt_tokens: int) -> None:
        usage = self.usage_by_section.setdefault(
            section_id,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "attempted_prompt_tokens": 0,
                "output_tokens": 0,
                "elapsed_ms": 0.0,
            },
        )
        usage["attempted_prompt_tokens"] += prompt_tokens

    def review(
        self,
        result: SummaryExecutionResult,
        *,
        process_plan: PyramidPlan,
        manifest: ChapterManifest | None,
        constitution: TaskConstitution,
        chunks: dict[str, L0Chunk],
        job_dir: Path,
    ) -> SummaryAssessment:
        output_nodes = {
            node.node_id: node
            for node in result.execution_plan.nodes
        }
        section_texts = {
            node_id: result.outputs_by_node[node_id]
            for node_id in result.execution_plan.output_node_ids
        }
        assessment = self._assess(
            section_texts,
            result,
            process_plan,
            manifest,
            constitution,
            chunks,
            job_dir,
            output_nodes,
        )
        attempts_by_section: dict[str, int] = {}
        for node_id in result.execution_plan.output_node_ids:
            node = output_nodes[node_id]
            seen_outputs: set[str] = {section_texts[node_id]}
            previous_rejected_note: str | None = None
            while attempts_by_section.get(node_id, 0) < self.MAX_REVISIONS_PER_SECTION:
                relevant_findings = [
                    finding
                    for finding in assessment.findings
                    if finding.severity == "blocking" and finding.section_id == node_id
                ]
                if not relevant_findings:
                    break
                attempt_number = attempts_by_section.get(node_id, 0) + 1
                attempts_by_section[node_id] = attempt_number
                evidence, evidence_findings = self._evidence_for_node(
                    node, output_nodes, result, chunks, job_dir
                )
                refined = self._refine_section(
                    node,
                    section_texts[node_id],
                    relevant_findings,
                    evidence,
                    constitution,
                    process_plan,
                    attempt_number=attempt_number,
                    previous_rejected_note=previous_rejected_note,
                )
                if not refined or refined in seen_outputs:
                    break
                seen_outputs.add(refined)
                candidate_texts = dict(section_texts)
                candidate_texts[node_id] = refined
                candidate = self._assess(
                    candidate_texts,
                    result,
                    process_plan,
                    manifest,
                    constitution,
                    chunks,
                    job_dir,
                    output_nodes,
                )
                if self._score(candidate) < self._score(assessment):
                    section_texts = candidate_texts
                    assessment = candidate
                    previous_rejected_note = None
                else:
                    previous_rejected_note = (
                        f"Attempt {attempt_number} did not reduce blocking findings. "
                        "Rewrite more concisely and ground every factual claim strictly in the supplied source excerpts."
                    )
                if evidence_findings:
                    assessment.findings.extend(evidence_findings)

        assessment.final_text = self._assemble(section_texts, output_nodes, result.execution_plan.output_node_ids)
        return assessment

    def assess_candidate(
        self,
        result: SummaryExecutionResult,
        *,
        process_plan: PyramidPlan,
        manifest: ChapterManifest | None,
        constitution: TaskConstitution,
        chunks: dict[str, L0Chunk],
        job_dir: Path,
        section_texts: dict[str, str],
    ) -> SummaryAssessment:
        """Run evidence and requirement checks without applying an automatic revision."""
        output_nodes = {node.node_id: node for node in result.execution_plan.nodes}
        expected_ids = result.execution_plan.output_node_ids
        if set(section_texts) != set(expected_ids):
            raise SummaryExecutionError("Finish candidate sections do not match the Summary output plan")
        candidate = SummaryExecutionResult(
            final_text=result.final_text,
            execution_plan=result.execution_plan,
            outputs_by_node=dict(section_texts),
            metadata_by_node=result.metadata_by_node,
            warnings=list(result.warnings),
        )
        return self._assess(
            section_texts,
            candidate,
            process_plan,
            manifest,
            constitution,
            chunks,
            job_dir,
            output_nodes,
        )

    def verify_approved_claim_coverage(
        self,
        *,
        approved_claims: list[ClaimReview],
        candidate_claims: list[ClaimReview],
        candidate_units: list[DraftUnitReview],
        section_texts: dict[str, str],
        max_input_tokens: int,
        max_output_tokens: int,
        endpoint_context_tokens: int | None = None,
    ) -> list[str]:
        """Require the Checker to map each approved claim to revised draft units."""
        issues: list[str] = []
        approved_by_section: dict[str, list[ClaimReview]] = {}
        candidate_by_section: dict[str, list[ClaimReview]] = {}
        units_by_section: dict[str, list[DraftUnitReview]] = {}

        def normalize_exact(text: str) -> str:
            return " ".join(text.split())

        for claim in approved_claims:
            values = approved_by_section.setdefault(claim.section_id, [])
            if normalize_exact(claim.claim) not in {normalize_exact(item.claim) for item in values}:
                values.append(claim)
        for claim in candidate_claims:
            values = candidate_by_section.setdefault(claim.section_id, [])
            if normalize_exact(claim.claim) not in {normalize_exact(item.claim) for item in values}:
                values.append(claim)
        all_unit_ids: set[str] = set()
        for unit in candidate_units:
            section_text = section_texts.get(unit.section_id, "")
            quote = unit.draft_quote.strip()
            if not quote or quote not in section_text:
                issues.append(
                    f"Checker review unit {unit.unit_id} does not appear in the candidate text for {unit.section_id}"
                )
                continue
            if not unit.unit_id or unit.unit_id in all_unit_ids:
                issues.append(f"Checker review units contain a missing or repeated ID: {unit.unit_id}")
                continue
            all_unit_ids.add(unit.unit_id)
            values = units_by_section.setdefault(unit.section_id, [])
            if normalize_exact(quote) not in {normalize_exact(item.draft_quote) for item in values}:
                values.append(unit)

        for section_id, claims in approved_by_section.items():
            units = units_by_section.get(section_id, [])
            if not units:
                issues.append(f"claim coverage has no verified candidate units for {section_id}")
                issues.append(f"an approved claim was not retained in {section_id}")
                continue
            approved_items = [
                {"claim_id": f"approved_{index:04d}", "claim": item.claim}
                for index, item in enumerate(claims, 1)
            ]
            candidate_claims_for_section = candidate_by_section.get(section_id, [])

            def candidate_claims_for_units(
                batch_claims: list[dict[str, str]],
                batch_units: list[DraftUnitReview],
            ) -> list[ClaimReview]:
                unit_ids = {item.unit_id for item in batch_units}
                approved_texts = {normalize_exact(item["claim"]) for item in batch_claims}
                unit_tokens = {
                    item.unit_id: set(re.findall(r"(?iu)\b[\w]+\b", item.draft_quote))
                    for item in batch_units
                }
                selected: list[ClaimReview] = []
                for claim in candidate_claims_for_section:
                    if normalize_exact(claim.claim) in approved_texts:
                        selected.append(claim)
                        continue
                    if claim.draft_unit_id:
                        if claim.draft_unit_id in unit_ids:
                            selected.append(claim)
                        continue
                    claim_tokens = set(re.findall(r"(?iu)\b[\w]+\b", claim.claim))
                    if not claim_tokens:
                        continue
                    scores = {
                        unit_id: len(claim_tokens & tokens) / max(1, len(claim_tokens | tokens))
                        for unit_id, tokens in unit_tokens.items()
                    }
                    best = max(scores.values(), default=0.0)
                    if best >= 0.15:
                        selected.extend(
                            claim
                            for unit_id, score in scores.items()
                            if score == best
                        )
                return list({normalize_exact(item.claim): item for item in selected}.values())

            def make_messages(
                batch_claims: list[dict[str, str]],
                batch_units: list[DraftUnitReview],
            ) -> list[dict[str, str]]:
                scoped_candidate_claims = candidate_claims_for_units(batch_claims, batch_units)
                return [
                    {
                        "role": "system",
                        "content": (
                            "FINISH_CLAIM_COVERAGE_V2. Compare the listed approved claims with only the revised "
                            "candidate units supplied in this batch. Preserve each claim's subject, direction, "
                            "amount, and qualification. Do not infer omitted meaning. Return JSON with keys "
                            "coverage and new_claims_supported. Return exactly one coverage item per claim_id, "
                            "with retained, candidate_unit_ids, and a non-empty rationale."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "section_id": section_id,
                                "approved_claims": batch_claims,
                                "candidate_claims": [
                                    {
                                        "claim": item.claim,
                                        "draft_unit_id": item.draft_unit_id,
                                        "status": item.status,
                                    }
                                    for item in scoped_candidate_claims
                                ],
                                "candidate_units": [
                                    {"unit_id": item.unit_id, "text": item.draft_quote}
                                    for item in batch_units
                                ],
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                    },
                ]

            pending: list[tuple[list[dict[str, str]], list[DraftUnitReview]]] = [(approved_items, units)]
            retained_by_claim: dict[str, set[str]] = {item["claim_id"]: set() for item in approved_items}
            while pending:
                batch_claims, batch_units = pending.pop()
                messages = make_messages(batch_claims, batch_units)
                prompt_tokens = int(self.counter.count_messages(messages))
                self._record_attempt(section_id, prompt_tokens)
                initial_output_limit = min(max_output_tokens, max(32, len(batch_claims) * 40))
                input_overflow = prompt_tokens > max_input_tokens
                context_output_limit = (
                    max_output_tokens
                    if endpoint_context_tokens is None
                    else min(max_output_tokens, endpoint_context_tokens - prompt_tokens)
                )
                if input_overflow or context_output_limit < 1:
                    initial_output_limit = 0
                else:
                    initial_output_limit = min(initial_output_limit, context_output_limit)

                def split_batch() -> bool:
                    if len(batch_claims) > 1:
                        split = len(batch_claims) // 2
                        pending.extend(
                            [
                                (batch_claims[split:], batch_units),
                                (batch_claims[:split], batch_units),
                            ]
                        )
                        return True
                    if len(batch_units) > 1:
                        split = len(batch_units) // 2
                        pending.extend(
                            [
                                (batch_claims, batch_units[split:]),
                                (batch_claims, batch_units[:split]),
                            ]
                        )
                        return True
                    return False

                if initial_output_limit < 1:
                    if split_batch():
                        continue
                    if input_overflow:
                        issues.append(f"claim coverage prompt exceeds the checker budget for {section_id}")
                    else:
                        issues.append(f"claim coverage prompt and output exceed the model context for {section_id}")
                    continue

                def request(output_limit: int) -> tuple[str, str | None]:
                    started = time.perf_counter()
                    raw_response: object = ""
                    completion = getattr(self.client, "chat_result", None)
                    try:
                        if callable(completion):
                            result = completion(messages, max_output_tokens=output_limit)
                            raw_response = getattr(result, "text", "")
                            text = raw_response if isinstance(raw_response, str) else ""
                            reason = getattr(result, "finish_reason", None)
                            if not isinstance(reason, str):
                                raise SummaryExecutionError("Checker returned no completion finish reason")
                            return text, reason
                        raw_response = self.client.chat(messages, max_output_tokens=output_limit)
                        return raw_response, None
                    finally:
                        response_text = raw_response if isinstance(raw_response, str) else ""
                        try:
                            output_tokens = self.counter.count_text(response_text)
                        except Exception:
                            output_tokens = 0
                        self._record_usage(
                            section_id,
                            prompt_tokens,
                            output_tokens,
                            (time.perf_counter() - started) * 1000,
                        )

                try:
                    raw, finish_reason = request(initial_output_limit)
                    if finish_reason in {"length", "max_tokens"}:
                        retry_fits = (
                            initial_output_limit < max_output_tokens
                            and prompt_tokens + max_output_tokens
                            <= (endpoint_context_tokens or prompt_tokens + max_output_tokens)
                        )
                        if retry_fits:
                            self._record_attempt(section_id, prompt_tokens)
                            raw, finish_reason = request(max_output_tokens)
                        if finish_reason in {"length", "max_tokens"}:
                            if split_batch():
                                continue
                            raise SummaryExecutionError(
                                "Checker response was truncated at the maximum measured output limit"
                            )
                    if finish_reason not in {None, "stop", "eos", "end_turn"}:
                        raise SummaryExecutionError(f"Checker response was truncated ({finish_reason})")
                    payload = self._parse_json(raw)
                except Exception as error:
                    issues.append(
                        f"claim coverage check failed for {section_id}: {type(error).__name__}: {error}"
                    )
                    continue

                coverage = payload.get("coverage")
                expected_ids = {item["claim_id"] for item in batch_claims}
                if not isinstance(coverage, list):
                    issues.append(f"claim coverage response is malformed for {section_id}")
                    continue
                seen_ids: list[str] = []
                valid_unit_ids = {item.unit_id for item in batch_units}
                for item in coverage:
                    if not isinstance(item, dict):
                        continue
                    claim_id = item.get("claim_id")
                    if isinstance(claim_id, str):
                        seen_ids.append(claim_id)
                    rationale = item.get("rationale")
                    if not isinstance(rationale, str) or not rationale.strip():
                        issues.append(f"claim coverage rationale is missing for {section_id}")
                        continue
                    if item.get("retained") is not True:
                        continue
                    unit_ids = item.get("candidate_unit_ids")
                    valid_mapping = (
                        isinstance(unit_ids, list)
                        and bool(unit_ids)
                        and all(isinstance(unit_id, str) and unit_id in valid_unit_ids for unit_id in unit_ids)
                        and len(unit_ids) == len(set(unit_ids))
                        and claim_id in expected_ids
                    )
                    if not valid_mapping:
                        issues.append(f"claim coverage contains an invalid candidate unit for {section_id}")
                        continue
                    retained_by_claim[claim_id].update(unit_ids)
                if set(seen_ids) != expected_ids or len(seen_ids) != len(expected_ids):
                    issues.append(f"claim coverage is incomplete for {section_id}")
                if payload.get("new_claims_supported") is not True:
                    issues.append(f"the revised section has an unsupported claim in {section_id}")
            if any(not retained_by_claim[claim_id] for claim_id in retained_by_claim):
                issues.append(f"an approved claim was not retained in {section_id}")
        return list(dict.fromkeys(issues))

    def _assess(
        self,
        section_texts: dict[str, str],
        result: SummaryExecutionResult,
        process_plan: PyramidPlan,
        manifest: ChapterManifest | None,
        constitution: TaskConstitution,
        chunks: dict[str, L0Chunk],
        job_dir: Path,
        output_nodes: dict[str, PyramidNodePlan],
    ) -> SummaryAssessment:
        final_text = self._assemble(section_texts, output_nodes, result.execution_plan.output_node_ids)
        findings, structure_passed = self._check_structure(section_texts, result, process_plan, manifest)
        length = self._measure_length(final_text, constitution)
        if not length.minimum <= length.actual <= length.maximum:
            section_id = self._length_revision_target(section_texts, output_nodes, constitution, length)
            findings.append(
                SummaryFinding(
                    severity="blocking",
                    code="final_length_out_of_range",
                    message=(
                        f"Final summary has {length.actual} {length.unit}, outside "
                        f"the required range {length.minimum}-{length.maximum}."
                    ),
                    section_id=section_id,
                )
            )

        if process_plan.profile_status == "provisional":
            findings.append(
                SummaryFinding(
                    severity="warning",
                    code="context_profile_provisional",
                    message="The context profile has not passed live-model and held-out calibration.",
                )
            )
        for warning in result.warnings:
            if warning.startswith("reused_cached_node:"):
                continue
            findings.append(
                SummaryFinding(
                    severity="warning",
                    code="execution_warning",
                    message=warning,
                )
            )

        section_responses: list[tuple[str, _SectionResponse]] = []
        claim_reviews: list[ClaimReview] = []
        draft_unit_reviews: list[DraftUnitReview] = []
        check_failures: list[SummaryFinding] = []
        for node_id in result.execution_plan.output_node_ids:
            node = output_nodes[node_id]
            evidence, evidence_findings = self._evidence_for_node(
                node, output_nodes, result, chunks, job_dir
            )
            findings.extend(item for item in evidence_findings if item.code == "source_reference_unavailable")
            response, response_findings = self._check_section(
                node,
                section_texts[node_id],
                evidence,
                constitution,
                process_plan,
                expected_preserved_refs=result.metadata_by_node.get(node_id, {}).get(
                    "preserved_source_refs", []
                ),
            )
            if response is None:
                check_failures.extend(response_findings)
                continue
            section_responses.append((node_id, response))
            claim_reviews.extend(
                ClaimReview(
                    section_id=node_id,
                    draft_unit_id=claim.draft_unit_id,
                    claim=claim.claim,
                    status=claim.status,
                    evidence=[ClaimEvidence.model_validate(item.model_dump()) for item in claim.evidence],
                )
                for claim in response.claims
            )
            draft_unit_reviews.extend(
                DraftUnitReview(
                    section_id=node_id,
                    unit_id=unit.unit_id,
                    draft_quote=unit.draft_quote,
                    contains_factual_claims=unit.contains_factual_claims,
                )
                for unit in response.reviewed_units
            )
            check_failures.extend(response_findings)
            findings.extend(
                item.model_copy(update={"section_id": node_id})
                for item in response.findings
            )

        requirements, verified_sources, requirement_findings = self._combine_requirement_reviews(
            constitution,
            section_responses,
            result.execution_plan.output_node_ids,
        )
        findings.extend(check_failures)
        findings.extend(requirement_findings)
        for source in verified_sources:
            if not self._source_path_is_safe(source.source_path, job_dir):
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="verified_source_is_unsafe",
                        message=f"Checker returned a source outside the validated job: {source.source_path}",
                        requirement_id=source.requirement_id,
                    )
                )
        return SummaryAssessment(
            final_text=final_text,
            length=length,
            structure_passed=structure_passed,
            requirements=requirements,
            claims=claim_reviews,
            draft_units=draft_unit_reviews,
            verified_sources=verified_sources,
            findings=self._deduplicate_findings(findings),
        )

    def _check_structure(
        self,
        section_texts: dict[str, str],
        result: SummaryExecutionResult,
        process_plan: PyramidPlan,
        manifest: ChapterManifest | None,
    ) -> tuple[list[SummaryFinding], bool]:
        nodes = {node.node_id: node for node in result.execution_plan.nodes}
        output_ids = result.execution_plan.output_node_ids
        findings: list[SummaryFinding] = []
        section_count = len(output_ids)
        expected_count: int | None = None
        if process_plan.mode is SummaryMode.QUICK_OVERVIEW:
            expected_count = 4
        elif process_plan.mode is SummaryMode.BOOK_STRUCTURE and manifest is not None:
            expected_count = len(manifest.chapters)
        if expected_count is not None and section_count != expected_count:
            findings.append(
                SummaryFinding(
                    severity="blocking",
                    code="required_section_count_mismatch",
                    message=f"Expected {expected_count} final sections, received {section_count}.",
                )
            )
        if process_plan.mode is SummaryMode.SYNTHESIZED_STRUCTURE:
            if not 4 <= section_count <= 7:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="synthesized_section_count_out_of_range",
                        message=f"Synthesized mode requires 4 to 7 sections, received {section_count}.",
                    )
                )
            known_chapters = {entry.chapter_id for entry in manifest.chapters} if manifest else set()
            covered = {
                chapter_id
                for node_id in output_ids
                for chapter_id in nodes[node_id].chapter_ids
            }
            if known_chapters and covered != known_chapters:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="synthesized_chapter_coverage_mismatch",
                        message="Synthesized sections do not cover every source chapter exactly by membership.",
                    )
                )
        if any(not section_texts.get(node_id, "").strip() for node_id in output_ids):
            findings.append(
                SummaryFinding(
                    severity="blocking",
                    code="empty_final_section",
                    message="At least one required final section is empty.",
                )
            )
        return findings, not any(item.severity == "blocking" for item in findings)

    def _check_section(
        self,
        node: PyramidNodePlan,
        section_text: str,
        evidence: list[_Evidence],
        constitution: TaskConstitution,
        process_plan: PyramidPlan,
        *,
        expected_preserved_refs: object = (),
    ) -> tuple[_SectionResponse | None, list[SummaryFinding]]:
        editable_text = self.PRESERVED_SOURCE_BLOCK.sub("", section_text).strip()
        if editable_text != section_text.strip():
            editable_text = re.sub(r"(?m)^### Preserved source blocks\s*$", "", editable_text).strip()
        findings = self._check_preserved_blocks(
            node,
            section_text,
            evidence,
            expected_refs=expected_preserved_refs if isinstance(expected_preserved_refs, list) else [],
        )
        review_text = editable_text or (
            "No editable narrative. Protected source blocks are validated verbatim separately."
        )
        batches = self._fit_review_batches(
            node,
            review_text,
            evidence,
            constitution,
            process_plan,
        )
        if batches is None:
            findings.append(
                SummaryFinding(
                    severity="blocking",
                    code="checker_context_overflow",
                    message=f"Checker could not fit section {node.node_id} and its required context into the measured prompt budget.",
                    section_id=node.node_id,
                )
            )
            return None, findings
        all_claims: list[_ClaimResponse] = []
        all_reviewed_units: list[_DraftUnitResponse] = []
        all_requirements: list[_RequirementResponse] = []
        all_sources: list[_SourceResponse] = []
        all_checker_findings: list[SummaryFinding] = []
        pending_batches = [batch[0] for batch in batches]
        batch_index = 0
        while pending_batches:
            batch_text = pending_batches.pop(0)
            review_units = (
                self._review_units(node.node_id, batch_index, batch_text)
                if editable_text
                else []
            )
            expected_unit_texts = {item["unit_id"]: item["text"] for item in review_units}
            fit = self._fit_review_messages(
                node,
                batch_text,
                evidence,
                constitution,
                process_plan,
                check=True,
                review_units=review_units,
            )
            messages, selected_paths, omitted = fit
            has_source_evidence = any(
                item.kind in {"source_chunk", "preserved_source"} for item in evidence
            )
            if messages is None or (has_source_evidence and not selected_paths):
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_context_overflow",
                        message=f"Checker could not fit section {node.node_id} and its required context into the measured prompt budget.",
                        section_id=node.node_id,
                    )
                )
                return None, findings
            if omitted:
                omitted_preserved_sources = [
                    item for item in omitted if item.kind == "preserved_source"
                ]
                if omitted_preserved_sources:
                    findings.append(
                        SummaryFinding(
                            severity="warning",
                            code="protected_source_evidence_trimmed",
                            message=(
                                f"Checker omitted {len(omitted_preserved_sources)} protected source blocks "
                                "from semantic review; every preserved block was checked against its source file."
                            ),
                            section_id=node.node_id,
                            source_refs=[item.source_path for item in omitted_preserved_sources],
                        )
                    )
                else:
                    findings.append(
                        SummaryFinding(
                            severity="warning",
                            code="checker_evidence_trimmed",
                            message=f"Checker omitted {len(omitted)} low-relevance child evidence items to fit the measured context.",
                            section_id=node.node_id,
                            source_refs=[item.source_path for item in omitted],
                        )
                    )
            try:
                output = self._generate_review(messages, process_plan, check=True)
                raw_response = self._parse_json(output)
                response = _SectionResponse.model_validate(raw_response)
            except SummaryExecutionError as error:
                if "truncated" in str(error).casefold():
                    budget = process_plan.profile.task_budgets.get(
                        "check", process_plan.profile.task_budgets["compose"]
                    )
                    output_cap = budget.max_new_tokens
                    smaller_batches = self._fit_review_batches(
                        node,
                        batch_text,
                        evidence,
                        constitution,
                        process_plan,
                        start_batch_index=batch_index,
                        output_token_cap=output_cap,
                        max_units_per_batch=max(1, len(review_units) // 2),
                    )
                    if not smaller_batches or (
                        len(smaller_batches) == 1 and smaller_batches[0][0] == batch_text
                    ):
                        pieces = (
                            [item["text"] for item in review_units]
                            if len(review_units) > 1
                            else self._split_checker_unit(batch_text)
                        )
                        if pieces:
                            smaller_batches = self._fit_review_batches(
                                node,
                                "\n\n".join(pieces),
                                evidence,
                                constitution,
                                process_plan,
                                start_batch_index=batch_index,
                                output_token_cap=output_cap,
                                max_units_per_batch=1,
                            )
                    if smaller_batches and (
                        len(smaller_batches) > 1 or smaller_batches[0][0] != batch_text
                    ):
                        pending_batches = [batch[0] for batch in smaller_batches] + pending_batches
                        continue
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_invalid_response",
                        message=f"Checker response for {node.node_id} could not be validated: {error}",
                        section_id=node.node_id,
                    )
                )
                return None, findings
            except (ValidationError, ValueError, TypeError) as error:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_invalid_response",
                        message=f"Checker response for {node.node_id} could not be validated: {error}",
                        section_id=node.node_id,
                    )
                )
                return None, findings
            if "claims" not in raw_response or (editable_text and not response.claims):
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_claim_coverage_missing",
                        message=f"Checker did not enumerate factual claims in section {node.node_id}.",
                        section_id=node.node_id,
                    )
                )
            if review_units and "reviewed_units" not in raw_response:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_draft_coverage_missing",
                        message=f"Checker did not return sentence coverage for section {node.node_id}.",
                        section_id=node.node_id,
                    )
                )
            budget = process_plan.profile.task_budgets.get(
                "check", process_plan.profile.task_budgets["compose"]
            )
            input_cap = min(
                budget.max_input_tokens,
                process_plan.profile.endpoint_context_tokens - budget.max_new_tokens,
            )
            if self.counter.count_messages(messages) > input_cap:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_context_overflow",
                        message=f"Checker request for {node.node_id} exceeds its measured input token cap.",
                        section_id=node.node_id,
                    )
                )
                return None, findings
            response, validation_findings = self._validate_section_response(
                node,
                response,
                messages,
                selected_paths,
                constitution,
                expected_unit_texts,
                {
                    item.source_path: item.text
                    for item in evidence
                    if item.kind in {"source_chunk", "preserved_source"}
                },
            )
            findings.extend(validation_findings)
            all_reviewed_units.extend(response.reviewed_units)
            all_claims.extend(response.claims)
            all_requirements.extend(response.requirements)
            all_sources.extend(response.verified_sources)
            all_checker_findings.extend(response.findings)
            batch_index += 1

        response = _SectionResponse(
            reviewed_units=all_reviewed_units,
            claims=all_claims,
            requirements=all_requirements,
            verified_sources=all_sources,
            findings=all_checker_findings,
        )
        return response, findings

    def _fit_review_batches(
        self,
        node: PyramidNodePlan,
        section_text: str,
        evidence: list[_Evidence],
        constitution: TaskConstitution,
        process_plan: PyramidPlan,
        *,
        start_batch_index: int = 0,
        output_token_cap: int | None = None,
        max_units_per_batch: int | None = None,
    ) -> list[tuple[str, list[dict[str, str]], list[str], list[_Evidence]]] | None:
        units = deque(self._split_checker_text(section_text))
        batches: list[tuple[str, list[dict[str, str]], list[str], list[_Evidence]]] = []
        current_text = ""
        current_fit: tuple[list[dict[str, str]], list[str], list[_Evidence]] | None = None

        effective_max_units = (
            min(max_units_per_batch, self.DEFAULT_MAX_UNITS_PER_CHECK_BATCH)
            if max_units_per_batch is not None
            else self.DEFAULT_MAX_UNITS_PER_CHECK_BATCH
        )

        def fit_batch(text: str) -> tuple[list[dict[str, str]] | None, list[str], list[_Evidence]]:
            review_units = self._review_units(node.node_id, start_batch_index + len(batches), text)
            if len(review_units) > effective_max_units:
                return None, [], evidence
            fit = self._fit_review_messages(
                node,
                text,
                evidence,
                constitution,
                process_plan,
                check=True,
                review_units=review_units,
            )
            has_source_evidence = any(
                item.kind in {"source_chunk", "preserved_source"} for item in evidence
            )
            if fit[0] is not None and has_source_evidence and not fit[1]:
                return None, [], evidence
            if fit[0] is not None:
                budget = process_plan.profile.task_budgets.get(
                    "check", process_plan.profile.task_budgets["compose"]
                )
                output_cap = budget.max_new_tokens
                if output_token_cap is not None:
                    output_cap = min(output_cap, output_token_cap)
                if self._estimate_checker_response_tokens(fit[0], review_units) > output_cap:
                    return None, [], evidence
            return fit

        while units:
            unit = units.popleft()
            candidate_text = f"{current_text}\n\n{unit}".strip()
            fit = fit_batch(candidate_text)
            if fit[0] is not None:
                current_text = candidate_text
                current_fit = fit
                continue
            if current_text and current_fit is not None:
                batches.append((current_text, *current_fit))
                current_text = ""
                current_fit = None
                units.appendleft(unit)
                continue
            pieces = self._split_checker_unit(unit)
            if not pieces:
                return None
            units.extendleft(reversed(pieces))
        if current_text and current_fit is not None:
            batches.append((current_text, *current_fit))
        return batches or None

    @staticmethod
    def _split_checker_text(text: str) -> list[str]:
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n+", text) if part.strip()]
        return paragraphs or [text.strip()]

    @classmethod
    def _protect_abbreviation_dots(cls, text: str) -> str:
        protected = cls._ABBREVIATION_DOT.sub(lambda m: m.group(0)[:-1] + "\ue200", text)
        return cls._INITIAL_DOT.sub(lambda m: m.group(1) + "\ue200", protected)

    @classmethod
    def _split_checker_sentences(cls, text: str) -> list[str]:
        protected = cls._protect_abbreviation_dots(text)
        sentences = [
            part.replace("\ue200", ".").strip()
            for part in re.split(r"(?<=[.!?。！？])\s+", protected)
            if part.strip()
        ]
        review_units = []
        for sentence in sentences:
            clauses = [
                part.strip()
                for part in re.split(
                    r"(?i)(?<=\S)\s+(?=(?:and|but|yet|whereas|while|và|nhưng|song|còn|"
                    r"đồng thời|tuy nhiên|trong khi(?: đó)?)\b)",
                    sentence,
                )
                if part.strip()
            ]
            if len(clauses) > 1 and all(
                cls._contains_predicate(clause) for clause in clauses
            ):
                review_units.extend(clauses)
            else:
                review_units.append(sentence)
        return review_units or ([text.strip()] if text.strip() else [])

    @staticmethod
    def _contains_predicate(text: str) -> bool:
        return bool(
            re.search(
                r"(?i)\b(?:am|is|are|was|were|be|been|being|has|have|had|do|does|did|"
                r"will|would|can|could|may|might|must|shall|should|rose|grew|fell|won|"
                r"ran|led|made|took|gave|became|began|discusses|doubled|tripled|increased|decreased|"
                r"declined|remained|reached|exceeded|reported|caused|resulted|said|showed|"
                r"found|wrote|created|continued|rose|fell|grew|tăng|giảm|đạt|là|có|gồm|"
                r"chiếm|vượt|khiến|dẫn đến|trở thành|sử dụng|phản ánh|tạo ra|thành lập|"
                r"phát triển|xảy ra|cho thấy|ghi nhận|mô tả|nêu|đưa ra)\b|\b\w{3,}(?:ed|ing)\b",
                text,
            )
        )

    def _estimate_checker_response_tokens(
        self,
        messages: list[dict[str, str]],
        review_units: list[dict[str, str]],
    ) -> int:
        request = json.loads(messages[-1]["content"])
        source = next(
            (item for item in request["evidence"] if item["kind"] in {"source_chunk", "preserved_source"}),
            None,
        )
        source_ref = source["source_path"] if source else "source"
        quote = source["text"][:120] if source else ""
        requirements = [
            {
                "requirement_id": item["requirement_id"],
                "status": "verified",
                "source_refs": [source_ref],
                "note": "",
            }
            for item in request.get("requirements", [])
        ]
        verified_sources = [
            {
                "requirement_id": item["requirement_id"],
                "source_path": source_ref,
                "locator": {"node_id": "L0_chunk_0001"},
            }
            for item in request.get("requirements", [])
        ]
        response = {
            "reviewed_units": [
                {
                    "unit_id": unit["unit_id"],
                    "draft_quote": unit["text"],
                    "contains_factual_claims": True,
                }
                for unit in review_units
            ],
            "claims": [
                {
                    "draft_unit_id": unit["unit_id"],
                    "claim": unit["text"],
                    "status": "supported",
                    "evidence": [{"source_ref": source_ref, "quote": quote}],
                }
                for unit in review_units
            ],
            "requirements": requirements,
            "verified_sources": verified_sources,
            "findings": [],
        }
        return self.counter.count_text(json.dumps(response, ensure_ascii=False))

    @staticmethod
    def _split_checker_unit(text: str) -> list[str]:
        sentences = SummaryQualityController._split_checker_sentences(text)
        if len(sentences) > 1:
            return sentences
        words = text.split()
        if len(words) <= 1:
            return []
        midpoint = len(words) // 2
        return [" ".join(words[:midpoint]), " ".join(words[midpoint:])]

    @staticmethod
    def _review_units(node_id: str, batch_index: int, text: str) -> list[dict[str, str]]:
        return [
            {
                "unit_id": f"{node_id}:batch-{batch_index + 1:03d}:unit-{unit_index:03d}",
                "text": unit,
            }
            for unit_index, unit in enumerate(SummaryQualityController._split_checker_sentences(text), start=1)
        ]

    def _validate_section_response(
        self,
        node: PyramidNodePlan,
        response: _SectionResponse,
        messages: list[dict[str, str]],
        selected_paths: list[str],
        constitution: TaskConstitution,
        expected_unit_texts: dict[str, str],
        original_source_text_by_path: dict[str, str],
    ) -> tuple[_SectionResponse, list[SummaryFinding]]:
        findings: list[SummaryFinding] = []
        allowed_paths = set(selected_paths)
        supplied_evidence = self._supplied_evidence_by_path(messages)
        validated_units: list[_DraftUnitResponse] = []
        reviewed_unit_ids: set[str] = set()
        for unit in response.reviewed_units:
            if unit.unit_id in reviewed_unit_ids:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_draft_coverage_duplicate",
                        message=f"Checker reviewed draft unit {unit.unit_id} more than once.",
                        section_id=node.node_id,
                    )
                )
                continue
            reviewed_unit_ids.add(unit.unit_id)
            expected_quote = expected_unit_texts.get(unit.unit_id)
            if expected_quote is None:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_draft_coverage_unknown",
                        message=f"Checker returned unknown draft unit {unit.unit_id}.",
                        section_id=node.node_id,
                    )
                )
                continue
            if unit.draft_quote != expected_quote:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_draft_quote_mismatch",
                        message=f"Checker changed the supplied text for draft unit {unit.unit_id}.",
                        section_id=node.node_id,
                    )
                )
                continue
            validated_units.append(unit)
        missing_units = set(expected_unit_texts) - reviewed_unit_ids
        if missing_units:
            findings.append(
                SummaryFinding(
                    severity="blocking",
                    code="checker_draft_coverage_missing",
                    message=(
                        f"Checker did not classify {len(missing_units)} draft sentence(s) "
                        f"in section {node.node_id}."
                    ),
                    section_id=node.node_id,
                )
            )
        factual_units = {item.unit_id for item in validated_units if item.contains_factual_claims}
        claim_counts: dict[str, int] = {}
        validated_claims: list[_ClaimResponse] = []
        for claim in response.claims:
            if claim.draft_unit_id not in expected_unit_texts:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_claim_unmapped",
                        message=f"Checker claim {claim.claim!r} is not linked to a supplied draft sentence.",
                        section_id=node.node_id,
                    )
                )
                continue
            claim_counts[claim.draft_unit_id] = claim_counts.get(claim.draft_unit_id, 0) + 1
            if claim.draft_unit_id not in factual_units:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_claim_classification_mismatch",
                        message="Checker linked a claim to a sentence it classified as non-factual.",
                        section_id=node.node_id,
                    )
                )
            valid_evidence: list[_ClaimEvidenceResponse] = []
            for citation in claim.evidence:
                if citation.source_ref not in allowed_paths:
                    findings.append(
                        SummaryFinding(
                            severity="blocking",
                            code="checker_unknown_source_reference",
                            message=f"Checker cited evidence that was not supplied for claim {claim.claim!r}.",
                            section_id=node.node_id,
                            source_refs=[citation.source_ref],
                        )
                    )
                    continue
                supplied_text = supplied_evidence.get(citation.source_ref, "")
                original_source_text = original_source_text_by_path.get(citation.source_ref, "")
                quote = citation.quote.strip()
                if not quote or quote not in supplied_text or quote not in original_source_text:
                    findings.append(
                        SummaryFinding(
                            severity="blocking",
                            code="checker_quote_not_in_supplied_evidence",
                            message=f"Checker quote for claim {claim.claim!r} was not present in the supplied source excerpt.",
                            section_id=node.node_id,
                            source_refs=[citation.source_ref],
                        )
                    )
                    continue
                valid_evidence.append(citation)
            status = claim.status
            if status == "supported" and not valid_evidence:
                status = "unsupported"
            if status == "unsupported":
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_claim_unsupported",
                        message=f"Checker could not verify the claim {claim.claim!r} against supplied evidence.",
                        section_id=node.node_id,
                    )
                )
            validated_claims.append(claim.model_copy(update={"status": status, "evidence": valid_evidence}))
        for unit_id in factual_units:
            if claim_counts.get(unit_id, 0) == 0:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_claim_coverage_missing",
                        message=f"Checker marked draft sentence {unit_id} factual without enumerating its claim.",
                        section_id=node.node_id,
                    )
                )
        response = response.model_copy(
            update={"reviewed_units": validated_units, "claims": validated_claims}
        )
        known_requirements = {item["id"] for item in constitution.user_requirements}
        validated_requirements: list[_RequirementResponse] = []
        for requirement in response.requirements:
            if requirement.requirement_id not in known_requirements:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_unknown_requirement",
                        message=f"Checker returned an unknown requirement {requirement.requirement_id}.",
                        section_id=node.node_id,
                        requirement_id=requirement.requirement_id,
                    )
                )
                continue
            unknown = set(requirement.source_refs) - allowed_paths
            if unknown:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_unknown_source_reference",
                        message=f"Checker cited evidence that was not supplied for {requirement.requirement_id}.",
                        section_id=node.node_id,
                        requirement_id=requirement.requirement_id,
                        source_refs=sorted(unknown),
                    )
                )
            valid_refs = [reference for reference in requirement.source_refs if reference in allowed_paths]
            status = requirement.status
            if status == "verified" and not valid_refs:
                status = "unsupported"
            validated_requirements.append(
                requirement.model_copy(update={"status": status, "source_refs": valid_refs})
            )
        validated_sources: list[_SourceResponse] = []
        for source in response.verified_sources:
            if source.source_path not in allowed_paths:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_unknown_source_reference",
                        message=f"Checker cited evidence that was not supplied: {source.source_path}.",
                        section_id=node.node_id,
                        requirement_id=source.requirement_id,
                        source_refs=[source.source_path],
                    )
                )
                continue
            if source.requirement_id is not None and source.requirement_id not in known_requirements:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_unknown_requirement",
                        message=f"Checker linked a source to an unknown requirement {source.requirement_id}.",
                        section_id=node.node_id,
                        requirement_id=source.requirement_id,
                        source_refs=[source.source_path],
                    )
                )
                continue
            validated_sources.append(source)
        for finding in response.findings:
            if finding.requirement_id is not None and finding.requirement_id not in known_requirements:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_unknown_requirement",
                        message=f"Checker finding refers to an unknown requirement {finding.requirement_id}.",
                        section_id=node.node_id,
                        requirement_id=finding.requirement_id,
                        source_refs=finding.source_refs,
                    )
                )
            unknown = set(finding.source_refs) - allowed_paths
            if unknown:
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="checker_unknown_source_reference",
                        message="Checker finding cites evidence that was not supplied as a source.",
                        section_id=node.node_id,
                        requirement_id=finding.requirement_id,
                        source_refs=sorted(unknown),
                    )
                )
        return response.model_copy(
            update={"requirements": validated_requirements, "verified_sources": validated_sources}
        ), findings

    def _combine_requirement_reviews(
        self,
        constitution: TaskConstitution,
        section_responses: list[tuple[str, _SectionResponse]],
        output_node_ids: list[str],
    ) -> tuple[list[RequirementReview], list[VerifiedSource], list[SummaryFinding]]:
        requirements: list[RequirementReview] = []
        findings: list[SummaryFinding] = []
        raw_sources: list[_SourceResponse] = [
            source
            for _, response in section_responses
            for source in response.verified_sources
        ]
        for requirement in constitution.user_requirements:
            requirement_id = requirement["id"]
            reviews = [
                item
                for _, response in section_responses
                for item in response.requirements
                if item.requirement_id == requirement_id
            ]
            source_refs = list(dict.fromkeys(ref for item in reviews for ref in item.source_refs))
            if any(item.status == "verified" for item in reviews):
                status = "verified"
            elif any(item.status == "unsupported" for item in reviews):
                status = "unsupported"
            else:
                status = "missing"
            note = next((item.note for item in reviews if item.note), "")
            if status == "verified" and not source_refs:
                status = "unsupported"
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="verified_requirement_without_source",
                        message=f"{requirement_id} was marked verified without a source location.",
                        section_id=output_node_ids[0] if output_node_ids else None,
                        requirement_id=requirement_id,
                    )
                )
            requirements.append(
                RequirementReview(
                    requirement_id=requirement_id,
                    status=status,
                    source_refs=source_refs,
                    note=note,
                )
            )
            if status != "verified":
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="required_idea_not_verified",
                        message=f"Required idea {requirement_id} remains {status}.",
                        section_id=output_node_ids[0] if output_node_ids else None,
                        requirement_id=requirement_id,
                        source_refs=source_refs,
                    )
                )
        verified_sources: list[VerifiedSource] = []
        seen_sources: set[tuple[str | None, str]] = set()
        for requirement in requirements:
            if requirement.status != "verified":
                continue
            locators = {
                source.source_path: source.locator
                for source in raw_sources
                if source.requirement_id in {None, requirement.requirement_id}
            }
            for source_path in requirement.source_refs:
                seen_sources.add((requirement.requirement_id, source_path))
                verified_sources.append(
                    VerifiedSource(
                        requirement_id=requirement.requirement_id,
                        source_path=source_path,
                        locator=locators.get(source_path),
                    )
                )
        for source in raw_sources:
            key = (source.requirement_id, source.source_path)
            if key in seen_sources:
                continue
            seen_sources.add(key)
            verified_sources.append(
                VerifiedSource(
                    requirement_id=source.requirement_id,
                    source_path=source.source_path,
                    locator=source.locator,
                )
            )
        return requirements, verified_sources, findings

    def _evidence_for_node(
        self,
        node: PyramidNodePlan,
        nodes: dict[str, PyramidNodePlan],
        result: SummaryExecutionResult,
        chunks: dict[str, L0Chunk],
        job_dir: Path,
    ) -> tuple[list[_Evidence], list[SummaryFinding]]:
        evidence: list[_Evidence] = []
        findings: list[SummaryFinding] = []
        visited_nodes: set[str] = set()
        visited_order: list[str] = []

        def visit(child_id: str) -> None:
            if child_id in visited_nodes:
                return
            visited_nodes.add(child_id)
            visited_order.append(child_id)
            child = nodes[child_id]
            child_path = self._node_artifact_path(child)
            child_text = result.outputs_by_node.get(child_id, "")
            if child_text:
                evidence.append(_Evidence(child_path, "child_summary", child_text))
            if child.operation == "extract":
                for chunk_id in child.source_chunk_ids:
                    chunk = chunks.get(chunk_id)
                    if chunk is not None:
                        evidence.append(
                            _Evidence(
                                chunk.metadata.file_rel_path,
                                "source_chunk",
                                chunk.content,
                            )
                        )
            for descendant_id in child.child_ids:
                visit(descendant_id)

        for child_id in node.child_ids:
            visit(child_id)
        source_refs = list(
            dict.fromkeys(
                source_ref
                for child_id in visited_order
                for source_ref in (
                    *nodes[child_id].protected_source_refs,
                    *nodes[child_id].deferred_source_refs,
                )
            )
        )
        for source_ref in source_refs:
            source_path = self._safe_job_path(source_ref, job_dir)
            if source_path is None or not source_path.is_file():
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="source_reference_unavailable",
                        message=f"Protected source reference cannot be reopened safely: {source_ref}",
                        section_id=node.node_id,
                        source_refs=[source_ref],
                    )
                )
                continue
            evidence.append(_Evidence(source_ref, "preserved_source", source_path.read_text(encoding="utf-8")))
        unique: dict[str, _Evidence] = {}
        for item in evidence:
            previous = unique.get(item.source_path)
            if previous is None or (item.kind == "preserved_source" and previous.kind != "preserved_source"):
                unique[item.source_path] = item
        return list(unique.values()), findings

    def _prepare_review_inputs(
        self,
        section_text: str,
        evidence: list[_Evidence],
        *,
        source_token_cap: int,
    ) -> tuple[str, list[_Evidence]]:
        if self.PRESERVED_SOURCE_BLOCK.search(section_text):
            section_text = self.PRESERVED_SOURCE_BLOCK.sub(
                "[A protected source block is checked verbatim against its source file.]",
                section_text,
            )
        prepared = []
        for item in evidence:
            text = item.text
            if item.kind == "preserved_source":
                text = self._compact_preserved_source(text, section_text, source_token_cap)
            elif item.kind == "source_chunk":
                text = self._compact_source_chunk(text, section_text, source_token_cap)
            prepared.append(_Evidence(item.source_path, item.kind, text))
        return section_text, prepared

    def _compact_source_chunk(self, text: str, query: str, token_cap: int) -> str:
        if self.counter.count_text(text) <= token_cap:
            return text
        omission_notice = "[Additional source text omitted.]"
        notice_tokens = self.counter.count_text(omission_notice)
        content_cap = max(1, token_cap - notice_tokens)
        terms = set(re.findall(r"(?u)\b[\w]{2,}\b", query.casefold()))
        protected_text = self._protect_abbreviation_dots(text)
        sentences = [
            item.replace("\ue200", ".").strip()
            for item in re.split(r"(?<=[.!?。！？])\s+|\n+", protected_text)
            if item.strip()
        ]
        candidates: list[tuple[int, int, str]] = []
        for index, sentence in enumerate(sentences):
            if self.counter.count_text(sentence) <= content_cap:
                candidates.append((self._line_relevance(sentence, terms), index, sentence))
                continue
            word_matches = list(re.finditer(r"\S+", sentence))
            start = 0
            while start < len(word_matches):
                low = start + 1
                high = len(word_matches)
                best = start
                while low <= high:
                    middle = (low + high) // 2
                    fragment = sentence[word_matches[start].start() : word_matches[middle - 1].end()]
                    if self.counter.count_text(fragment) <= content_cap:
                        best = middle
                        low = middle + 1
                    else:
                        high = middle - 1
                if best == start:
                    break
                fragment = sentence[word_matches[start].start() : word_matches[best - 1].end()]
                candidates.append((self._line_relevance(fragment, terms), index, fragment))
                start = best

        relevant = [item for item in candidates if item[0] > 0]
        if not relevant and candidates:
            relevant = candidates[:1]
        relevant.sort(key=lambda item: (-item[0], item[1]))
        selected: list[tuple[int, str]] = []
        for _, index, fragment in relevant:
            candidate = [item[1] for item in selected] + [fragment]
            joined = "\n".join(candidate)
            if self.counter.count_text(joined) <= content_cap:
                selected.append((index, fragment))
        selected.sort(key=lambda item: item[0])
        excerpts = [fragment for _, fragment in selected]
        if self.counter.count_text(omission_notice) < token_cap:
            excerpts.append(omission_notice)
        return "\n".join(excerpts)

    def _compact_preserved_source(self, text: str, query: str, token_cap: int) -> str:
        if self.counter.count_text(text) <= token_cap:
            return text
        lines = [line for line in text.splitlines() if line.strip()]
        terms = set(re.findall(r"(?u)\b[\w]{2,}\b", query.casefold()))
        table_start = next(
            (index for index, line in enumerate(lines) if line.strip().startswith("|")),
            None,
        )
        if table_start is None:
            ranked_lines = [
                (self._line_relevance(line, terms), index, line)
                for index, line in enumerate(lines)
            ]
            ranked_lines.sort(key=lambda item: (-item[0], item[1]))
            selected: list[tuple[int, str]] = []
            for relevance, index, line in ranked_lines:
                if relevance == 0:
                    continue
                candidate = [item for _, item in selected] + [line]
                if self.counter.count_text("\n".join(candidate)) <= token_cap:
                    selected.append((index, line))
            content = [line for _, line in sorted(selected)]
        else:
            prefix = lines[:table_start]
            table_lines = lines[table_start:]
            headers = table_lines[:2]
            rows = table_lines[2:]
            ranked_rows = sorted(
                (
                    self._line_relevance(line, terms),
                    index,
                    line,
                )
                for index, line in enumerate(rows)
            )
            ranked_rows.reverse()
            selected_rows: list[tuple[int, str]] = []
            for relevance, index, line in ranked_rows:
                if relevance == 0:
                    continue
                selected = [*prefix, *headers, *(value for _, value in selected_rows), line]
                if self.counter.count_text("\n".join(selected)) <= token_cap:
                    selected_rows.append((index, line))
            content = [*prefix, *headers, *(line for _, line in sorted(selected_rows))]
        if not content and lines:
            content = [lines[0]]
        content.append("[Additional source lines omitted. The preserved block is checked verbatim in the draft.]")
        while len(content) > 1 and self.counter.count_text("\n".join(content)) > token_cap:
            content.pop(-2)
        return "\n".join(content)

    @staticmethod
    def _line_relevance(line: str, terms: set[str]) -> int:
        return len(terms & set(re.findall(r"(?u)\b[\w]{2,}\b", line.casefold())))

    def _check_preserved_blocks(
        self,
        node: PyramidNodePlan,
        section_text: str,
        evidence: list[_Evidence],
        *,
        expected_refs: list[str],
    ) -> list[SummaryFinding]:
        source_by_path = {
            item.source_path: item.text.strip()
            for item in evidence
            if item.kind == "preserved_source"
        }
        block_pattern = re.compile(
            r"(?ms)^<!-- TEXTSUM_PRESERVED_SOURCE: ([^\n]+) -->\n\n"
            r"\*\*Source:\*\* `([^`]+)`\n\n(.*?)\n\n"
            r"<!-- /TEXTSUM_PRESERVED_SOURCE -->$"
        )
        blocks = list(block_pattern.finditer(section_text))
        refs = [match.group(1) for match in blocks]
        findings: list[SummaryFinding] = []
        if len(refs) != len(set(refs)):
            findings.append(
                SummaryFinding(
                    severity="blocking",
                    code="preserved_source_duplicate",
                    message=f"Section {node.node_id} contains a protected source block more than once.",
                    section_id=node.node_id,
                )
            )
        if set(refs) != set(expected_refs):
            findings.append(
                SummaryFinding(
                    severity="blocking",
                    code="preserved_source_coverage_mismatch",
                    message=f"Section {node.node_id} does not contain all selected protected source blocks exactly once.",
                    section_id=node.node_id,
                    source_refs=list(dict.fromkeys([*refs, *expected_refs])),
                )
            )
        for match in blocks:
            reference, displayed_reference, content = match.groups()
            if (
                reference != displayed_reference
                or reference not in source_by_path
                or content != source_by_path.get(reference)
            ):
                findings.append(
                    SummaryFinding(
                        severity="blocking",
                        code="preserved_source_content_mismatch",
                        message=f"Protected source block {reference} differs from its source file.",
                        section_id=node.node_id,
                        source_refs=[reference],
                    )
                )
        return findings

    @staticmethod
    def _supplied_evidence_by_path(messages: list[dict[str, str]]) -> dict[str, str]:
        try:
            payload = json.loads(messages[-1]["content"])
        except (IndexError, KeyError, TypeError, ValueError):
            return {}
        items = payload.get("evidence", []) if isinstance(payload, dict) else []
        supplied: dict[str, list[str]] = {}
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                source_ref = item.get("source_path")
                text = item.get("text")
                if isinstance(source_ref, str) and isinstance(text, str):
                    supplied.setdefault(source_ref, []).append(text)
        return {
            source_ref: SummaryQualityController.OMISSION_NOTICE.sub("", "\n".join(texts))
            for source_ref, texts in supplied.items()
        }

    def _fit_review_messages(
        self,
        node: PyramidNodePlan,
        section_text: str,
        evidence: list[_Evidence],
        constitution: TaskConstitution,
        process_plan: PyramidPlan,
        *,
        check: bool,
        findings: list[SummaryFinding] | None = None,
        review_units: list[dict[str, str]] | None = None,
        attempt_number: int = 1,
        previous_rejected_note: str | None = None,
    ) -> tuple[list[dict[str, str]] | None, list[str], list[_Evidence]]:
        budget = process_plan.profile.task_budgets.get("check", process_plan.profile.task_budgets["compose"])
        output_tokens = budget.max_new_tokens if check else min(512, budget.max_new_tokens)
        input_cap = min(
            budget.max_input_tokens,
            process_plan.profile.endpoint_context_tokens - output_tokens,
        )
        source_cap = min(256, max(8, input_cap // 10))
        section_text, prepared_evidence = self._prepare_review_inputs(
            section_text,
            evidence,
            source_token_cap=source_cap,
        )
        if check and any(item.kind in {"source_chunk", "preserved_source"} for item in prepared_evidence):
            prepared_evidence = [
                item for item in prepared_evidence if item.kind in {"source_chunk", "preserved_source"}
            ]
        selected = sorted(
            prepared_evidence,
            key=lambda item: (self._evidence_priority(item), self._relevance(section_text, item.text)),
            reverse=True,
        )
        has_source_evidence = any(
            item.kind in {"source_chunk", "preserved_source"} for item in selected
        )
        required_source = next(
            (item for item in selected if item.kind in {"source_chunk", "preserved_source"}),
            None,
        )
        while True:
            messages = self._render_review_messages(node, section_text, selected, constitution, check, findings)
            if check and review_units:
                payload = json.loads(messages[-1]["content"])
                payload["review_units"] = review_units
                messages[-1]["content"] = json.dumps(payload, ensure_ascii=False)
            elif not check and attempt_number > 1 and previous_rejected_note:
                payload = json.loads(messages[-1]["content"])
                payload["revision_attempt"] = attempt_number
                payload["revision_guidance"] = previous_rejected_note
                messages[-1]["content"] = json.dumps(payload, ensure_ascii=False)
            has_selected_source = any(
                item.kind in {"source_chunk", "preserved_source"} for item in selected
            )
            if self.counter.count_messages(messages) <= input_cap and (
                not has_source_evidence or has_selected_source
            ):
                selected_keys = {(item.source_path, item.kind) for item in selected}
                return messages, [
                    item.source_path
                    for item in selected
                    if item.kind in {"source_chunk", "preserved_source"}
                ], [
                    item
                    for item in prepared_evidence
                    if (item.source_path, item.kind) not in selected_keys
                ]
            removable_index = next(
                (
                    index
                    for index in range(len(selected) - 1, -1, -1)
                    if selected[index] is not required_source
                ),
                None,
            )
            if removable_index is None:
                return None, [], evidence
            selected.pop(removable_index)

    @staticmethod
    def _render_review_messages(
        node: PyramidNodePlan,
        section_text: str,
        evidence: list[_Evidence],
        constitution: TaskConstitution,
        check: bool,
        findings: list[SummaryFinding] | None,
    ) -> list[dict[str, str]]:
        requirements = [
            {"requirement_id": item["id"], "description": item["desc"]}
            for item in constitution.user_requirements
        ]
        allowed_paths = [
            item.source_path
            for item in evidence
            if item.kind in {"source_chunk", "preserved_source"}
        ]
        if check:
            system = (
                "QUALITY_CHECK. Compare this draft section with only the supplied evidence. "
                "Enumerate every factual claim in the editable narrative and check it against the supplied evidence. "
                "Return ONLY compact JSON (no markdown fences, no commentary, no extra top-level keys) matching this exact schema:\n"
                '{"reviewed_units":[{"unit_id":"<exact unit_id>","draft_quote":"<exact unit text>","contains_factual_claims":true}],'
                '"claims":[{"draft_unit_id":"<exact unit_id>","claim":"<concise claim>","status":"supported","evidence":[{"source_ref":"<path from allowed_source_paths>","quote":"<exact 8-25 word substring from that evidence text>"}]}],'
                '"requirements":[{"requirement_id":"REQ_01","status":"verified","source_refs":["<path from allowed_source_paths>"],"note":"<short note>"}],'
                '"verified_sources":[{"requirement_id":"REQ_01","source_path":"<path from allowed_source_paths>"}],'
                '"findings":[{"severity":"blocking","code":"<code>","message":"<short message>"}]}\n'
                "Mandatory rules: "
                "1) Use exact top-level key \"reviewed_units\" (NOT \"review_units\"). "
                "2) Review every supplied item in review_units exactly once, echoing unit_id and exact text as draft_quote. "
                "3) Every unit with contains_factual_claims=true must have at least one claim with draft_unit_id=unit_id. "
                "4) Every supported claim and verified requirement must cite ONLY paths in allowed_source_paths, with a short verbatim quote (8-25 words) copied directly from that source's supplied text. "
                "5) Never copy the full evidence array or long passages into the JSON, and never invent a source path. "
                "6) If requirements is empty, return [] for requirements and verified_sources. If there are no issues, return [] for findings."
            )
            task = "Check the draft section and report only compact, evidence-based JSON results."
        else:
            system = (
                "QUALITY_REFINE. Rewrite only the supplied summary section using the supplied source evidence. "
                "Resolve every blocking finding, preserve supported details and source order, and add no facts. "
                "Return only the revised section text."
            )
            task = "Revise the section within its assigned length range."
        payload = {
            "task": task,
            "section_id": node.node_id,
            "section_title": node.section_title or node.node_id,
            "assigned_word_range": [node.word_min, node.word_max],
            "requirements": requirements,
            "current_section": section_text,
            "blocking_findings": [item.model_dump(mode="json") for item in findings or []],
            "evidence": [
                {"source_path": item.source_path, "kind": item.kind, "text": item.text}
                for item in evidence
            ],
            "allowed_source_paths": allowed_paths,
            "summary_mode": constitution.mode.name,
            "preserve_formulas": constitution.must_preserve_formulas,
            "preserve_tables": constitution.must_preserve_tables,
        }
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

    def _refine_section(
        self,
        node: PyramidNodePlan,
        section_text: str,
        findings: list[SummaryFinding],
        evidence: list[_Evidence],
        constitution: TaskConstitution,
        process_plan: PyramidPlan,
        *,
        attempt_number: int = 1,
        previous_rejected_note: str | None = None,
    ) -> str | None:
        preserved_blocks = [
            match.group(0)
            for match in self.PRESERVED_SOURCE_BLOCK.finditer(section_text)
        ]
        editable_text = self.PRESERVED_SOURCE_BLOCK.sub("", section_text)
        if preserved_blocks:
            editable_text = re.sub(r"(?m)^### Preserved source blocks\s*$", "", editable_text)
            editable_text = editable_text.rstrip()
        messages, _, _ = self._fit_review_messages(
            node,
            editable_text,
            evidence,
            constitution,
            process_plan,
            check=False,
            findings=findings,
            attempt_number=attempt_number,
            previous_rejected_note=previous_rejected_note,
        )
        if messages is None:
            return None
        try:
            output = self._generate_review(messages, process_plan, check=False).strip()
        except SummaryExecutionError:
            return None
        if output.startswith("```"):
            output = re.sub(r"^```(?:markdown|text)?\s*|\s*```$", "", output, flags=re.IGNORECASE)
        output = output.strip()
        if preserved_blocks:
            output = (
                output.rstrip()
                + "\n\n### Preserved source blocks\n\n"
                + "\n\n".join(preserved_blocks)
            )
        return output or None

    def _generate_review(
        self,
        messages: list[dict[str, str]],
        process_plan: PyramidPlan,
        *,
        check: bool,
    ) -> str:
        task_name = "check" if "check" in process_plan.profile.task_budgets else "compose"
        budget = process_plan.profile.task_budgets[task_name]
        initial_limit = budget.max_new_tokens if check else min(512, budget.max_new_tokens)
        input_tokens = self.counter.count_messages(messages)
        generator = getattr(self.client, "chat_result", None)
        try:
            payload = self._parse_json(messages[-1]["content"])
            section_id = str(payload.get("section_id", "unknown"))
        except (IndexError, KeyError, TypeError, ValueError):
            section_id = "unknown"

        def request(limit: int) -> tuple[str, str | None]:
            output = ""
            self._record_attempt(section_id, input_tokens)
            started = time.perf_counter()
            if callable(generator):
                try:
                    result = generator(messages, max_output_tokens=limit)
                    output = result.text if isinstance(result.text, str) else ""
                    if not isinstance(result.text, str) or not isinstance(result.finish_reason, str):
                        raise SummaryExecutionError("quality client returned an invalid completion result")
                    if result.finish_reason not in {"stop", "length", "max_tokens"}:
                        raise SummaryExecutionError(
                            f"quality model returned an incomplete completion with finish reason {result.finish_reason!r}"
                        )
                    return result.text, result.finish_reason
                finally:
                    output_tokens = self.counter.count_text(output) if isinstance(output, str) else 0
                    self._record_usage(
                        section_id,
                        input_tokens,
                        output_tokens,
                        (time.perf_counter() - started) * 1000,
                    )
            try:
                output = self.client.chat(messages, max_output_tokens=limit)
                return output, None
            finally:
                output_tokens = self.counter.count_text(output) if isinstance(output, str) else 0
                self._record_usage(
                    section_id,
                    input_tokens,
                    output_tokens,
                    (time.perf_counter() - started) * 1000,
                )

        try:
            output, finish_reason = request(initial_limit)
            if finish_reason in {"length", "max_tokens"}:
                retry_limit = budget.max_new_tokens
                if retry_limit <= initial_limit or input_tokens + retry_limit > process_plan.profile.endpoint_context_tokens:
                    raise SummaryExecutionError("quality response was truncated and no larger output limit fits")
                output, finish_reason = request(retry_limit)
                if finish_reason in {"length", "max_tokens"}:
                    raise SummaryExecutionError("quality response was truncated at the measured output limit")
            if not isinstance(output, str) or not output.strip():
                raise SummaryExecutionError("quality model returned an empty response")
            return output
        except SummaryExecutionError:
            raise
        except Exception as error:
            raise SummaryExecutionError(f"quality model request failed: {error}") from error

    def _measure_length(self, final_text: str, constitution: TaskConstitution) -> LengthReview:
        visible = re.sub(r"<!--.*?-->", "", final_text, flags=re.DOTALL)
        if constitution.length_unit_priority == "tokens" and constitution.target_token_min is not None:
            return LengthReview(
                unit="tokens",
                minimum=constitution.target_token_min,
                maximum=constitution.target_token_max or constitution.target_token_min,
                actual=self.counter.count_text(visible),
            )
        return LengthReview(
            unit="words",
            minimum=constitution.target_word_min,
            maximum=constitution.target_word_max,
            actual=len(re.findall(r"(?u)\b[\w]+(?:['’][\w]+)?\b", visible)),
        )

    def _length_revision_target(
        self,
        section_texts: dict[str, str],
        output_nodes: dict[str, PyramidNodePlan],
        constitution: TaskConstitution,
        length: LengthReview,
    ) -> str | None:
        if not section_texts:
            return None
        if length.actual < length.minimum:
            return max(
                section_texts,
                key=lambda node_id: (output_nodes[node_id].word_max or 0) - len(section_texts[node_id].split()),
            )
        return max(section_texts, key=lambda node_id: len(section_texts[node_id].split()))

    def _assemble(
        self,
        section_texts: dict[str, str],
        output_nodes: dict[str, PyramidNodePlan],
        output_node_ids: list[str],
    ) -> str:
        sections = []
        for node_id in output_node_ids:
            node = output_nodes[node_id]
            source_ids = ", ".join(node.source_chunk_ids)
            sections.append(
                f"## {node.section_title or node.node_id}\n\n{section_texts[node_id].strip()}"
                f"\n\n<!-- source: {source_ids} -->"
            )
        return "\n\n".join(sections).rstrip() + "\n"

    @staticmethod
    def _node_artifact_path(node: PyramidNodePlan) -> str:
        folder = {
            "extract": "L1_chunk_summaries",
            "merge": "reductions",
        }.get(node.operation, "L4_drafts")
        safe_node_id = re.sub(r"[^A-Za-z0-9_.-]", "_", node.node_id)
        return f"pyramid/{folder}/{safe_node_id}.md"

    @staticmethod
    def _safe_job_path(relative_path: str, job_dir: Path) -> Path | None:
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

    @classmethod
    def _source_path_is_safe(cls, relative_path: str, job_dir: Path) -> bool:
        path = cls._safe_job_path(relative_path, job_dir)
        return path is not None and path.is_file()

    @staticmethod
    def _evidence_priority(item: _Evidence) -> int:
        return {"preserved_source": 3, "source_chunk": 2, "child_summary": 1}.get(item.kind, 0)

    @staticmethod
    def _relevance(text: str, evidence: str) -> int:
        terms = set(re.findall(r"(?u)\b[\w]{4,}\b", text.casefold()))
        evidence_terms = set(re.findall(r"(?u)\b[\w]{4,}\b", evidence.casefold()))
        return len(terms & evidence_terms)

    @staticmethod
    def _parse_json(text: str) -> dict[str, object]:
        candidate = text.strip()
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            start = candidate.find("{")
            if start < 0:
                raise
            value, _end = json.JSONDecoder().raw_decode(candidate, start)
        if not isinstance(value, dict):
            raise ValueError("quality response must be one JSON object")
        return value

    @staticmethod
    def _score(assessment: SummaryAssessment) -> tuple[int, int, int]:
        blockers = [item for item in assessment.findings if item.severity == "blocking"]
        unresolved_requirements = sum(item.status != "verified" for item in assessment.requirements)
        length_error = max(
            0,
            assessment.length.minimum - assessment.length.actual,
            assessment.length.actual - assessment.length.maximum,
        )
        return len(blockers), unresolved_requirements, length_error

    @staticmethod
    def _deduplicate_findings(findings: list[SummaryFinding]) -> list[SummaryFinding]:
        unique: dict[tuple[object, ...], SummaryFinding] = {}
        for item in findings:
            key = (item.severity, item.code, item.section_id, item.requirement_id, item.message)
            unique[key] = item
        return list(unique.values())
