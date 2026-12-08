from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.config.settings import DEFAULT_QWEN3_REVISION, Settings
from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import (
    BookCategory,
    ModelContextProfile,
    ProcessInput,
    StatusCode,
    SummaryMode,
    TaskConstitution,
    TaskContextBudget,
)
from src.phase1_process.orchestrator import process_document
from src.phase2_summary.orchestrator import SummaryOrchestrator
from src.phase2_summary.pyramid_executor import SummaryExecutionError
from src.phase2_summary.quality import (
    ClaimReview,
    DraftUnitReview,
    SummaryFinding,
    SummaryCheckReport,
    SummaryQualityController,
)
from src.phase2_summary.handoff import _split_sections, load_process_handoff, load_validated_summary_package
from src.phase3_finish.models import FinishCheckReport, FinishSectionCheck
from src.phase3_finish.markdown import build_final_markdown, render_final_markdown
from src.phase3_finish.orchestrator import FinishOrchestrator
from src.pipeline import summarize_book
from src.phase3_finish.validation import validate_quality_assessment, validate_summary_report


class Counter:
    tokenizer_name = "Qwen/Qwen3-4B"
    tokenizer_revision = DEFAULT_QWEN3_REVISION
    chat_template_sha256 = "a" * 64

    def count_text(self, text: str) -> int:
        return len(text.split())

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        return self.count_text(" ".join(item["content"] for item in messages))


class ValidatingClient:
    model = "Qwen/Qwen3-4B"
    model_revision = DEFAULT_QWEN3_REVISION

    def __init__(self) -> None:
        self.calls = 0

    def chat(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> str:
        self.calls += 1
        if "QUALITY_CHECK" not in messages[0]["content"]:
            sentence = (
                "This chapter explains a central idea with evidence and examples, connecting each point "
                "to the main argument and showing why the conclusion matters to readers."
            )
            return " ".join([sentence] * 5)

        payload = json.loads(messages[-1]["content"])
        source = next(
            item for item in payload["evidence"]
            if item["kind"] == "source_chunk" and item["text"].strip()
        )
        source_path = source["source_path"]
        requirements = payload["requirements"]
        units = payload["review_units"]
        return json.dumps(
            {
                "reviewed_units": [
                    {
                        "unit_id": item["unit_id"],
                        "draft_quote": item["text"],
                        "contains_factual_claims": True,
                    }
                    for item in units
                ],
                "claims": [
                    {
                        "draft_unit_id": item["unit_id"],
                        "claim": item["text"],
                        "status": "supported",
                        "evidence": [
                            {"source_ref": source_path, "quote": source["text"].strip()[:80]}
                        ],
                    }
                    for item in units
                ],
                "requirements": [
                    {
                        "requirement_id": item["requirement_id"],
                        "status": "verified",
                        "source_refs": [source_path],
                        "note": "Verified against the supplied chapter source.",
                    }
                    for item in requirements
                ],
                "verified_sources": [
                    {
                        "requirement_id": item["requirement_id"],
                        "source_path": source_path,
                        "locator": {"chunk_id": source_path.rsplit("/", 1)[-1].removesuffix(".md")},
                    }
                    for item in requirements
                ],
                "findings": [],
            }
        )


def _published_summary_job(
    tmp_path: Path,
    *,
    source_text: str | None = None,
) -> tuple[Path, Counter, ValidatingClient]:
    source = tmp_path / "book.txt"
    source.write_text(
        source_text
        or (
            "This chapter explains a central idea with evidence and examples. "
            "It connects each idea to the main argument and explains why the result matters to readers. " * 30
        ),
        encoding="utf-8",
    )
    budget = TaskContextBudget(max_input_tokens=1200, max_new_tokens=256)
    profile = ModelContextProfile(
        profile_id="phase3-test-profile",
        status="provisional",
        model_name="Qwen/Qwen3-4B",
        model_revision=DEFAULT_QWEN3_REVISION,
        tokenizer_name="Qwen/Qwen3-4B",
        tokenizer_revision=DEFAULT_QWEN3_REVISION,
        chat_template_sha256="a" * 64,
        endpoint_context_tokens=2048,
        prompt_versions={
            "extract": "extract_v1",
            "merge": "merge_v2",
            "compose": "compose_v3",
            "outline": "outline_v2",
        },
        task_budgets={name: budget for name in ("extract", "merge", "compose", "outline", "check")},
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
    counter = Counter()
    result = process_document(
        ProcessInput(
            job_id="phase3-job",
            file_path=str(source),
            mode=SummaryMode.BOOK_STRUCTURE,
            category_hint=BookCategory.POLITICAL,
        ),
        settings=settings,
        token_counter=counter,
    )
    assert result.success, result.error_message
    client = ValidatingClient()
    SummaryOrchestrator(counter, client).run(result.job_dir)
    ledger = StaticMemoryManager.read_frontmatter(result.job_dir / "00_ACTIVE_LEDGER.md")
    assert ledger["current_seam"] == "SUMMARY_TO_FINISH"
    report = SummaryCheckReport.model_validate_json(
        (result.job_dir / ledger["summary_check_path"]).read_text(encoding="utf-8")
    )
    assert report.verdict in {"passed", "passed_with_warning"}
    return result.job_dir, counter, client


def _mark_summary_review(job_dir: Path) -> tuple[Path, Path]:
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    report_path = job_dir / ledger["summary_check_path"]
    report = SummaryCheckReport.model_validate_json(report_path.read_bytes())
    review_report = report.model_copy(
        update={
            "verdict": "needs_review",
            "findings": [SummaryFinding(severity="blocking", code="manual_review", message="Review is required.")],
        }
    )
    report_bytes = review_report.model_dump_json().encode("utf-8")
    report_path.write_bytes(report_bytes)
    ledger.update(
        {
            "current_phase": "SUMMARY",
            "current_seam": "SUMMARY_REVIEW",
            "summary_state": "needs_review",
            "summary_verdict": "needs_review",
            "summary_check_sha256": hashlib.sha256(report_bytes).hexdigest(),
        }
    )
    body = SummaryOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(ledger_path, ledger, body)
    return ledger_path, report_path


def _cap_finish_at_summary_word_length(job_dir: Path) -> Path:
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    report_path = job_dir / ledger["summary_check_path"]
    report = SummaryCheckReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    constitution_path = job_dir / "01_TASK_CONSTITUTION.md"
    constitution_metadata = StaticMemoryManager.read_frontmatter(constitution_path)
    constitution_body = FinishOrchestrator._markdown_body(constitution_path.read_text(encoding="utf-8"))
    constitution = TaskConstitution.model_validate(constitution_metadata)
    constitution = constitution.model_copy(
        update={"target_word_min": 1, "target_word_max": report.length.actual}
    )
    StaticMemoryManager._write_markdown(
        constitution_path,
        constitution.model_dump(mode="json"),
        constitution_body,
    )
    process = load_process_handoff(job_dir, ledger)
    report = report.model_copy(
        update={
            "process_handoff_sha256": process.fingerprint,
            "length": report.length.model_copy(update={"minimum": 1, "maximum": report.length.actual}),
        }
    )
    StaticMemoryManager._write_json(report_path, report.model_dump(mode="json"))
    ledger["summary_check_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    ledger_body = FinishOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(ledger_path, ledger, ledger_body)
    return ledger_path


def test_shared_handoff_loader_reads_verified_summary_package(tmp_path: Path):
    job_dir, _, _ = _published_summary_job(tmp_path)
    ledger = StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")
    process = load_process_handoff(job_dir, ledger)
    package = load_validated_summary_package(job_dir, ledger, process)

    assert package is not None
    assert package.report.verdict in {"passed", "passed_with_warning"}
    assert package.result.execution_plan.output_node_ids
    assert package.report_sha256 == hashlib.sha256(package.report_bytes).hexdigest()
    assert package.draft_sha256 == package.report.draft_sha256


def test_shared_handoff_loader_rejects_changed_report_hash(tmp_path: Path):
    job_dir, _, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    report_path = job_dir / ledger["summary_check_path"]
    report_path.write_bytes(report_path.read_bytes() + b" ")
    process = load_process_handoff(job_dir, ledger)

    with pytest.raises(SummaryExecutionError, match="report fingerprint"):
        load_validated_summary_package(job_dir, ledger, process)


def test_summary_replay_after_finish_complete_never_calls_model_or_reverts_ledger(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    ledger.update(
        {
            "current_phase": "FINISH",
            "current_seam": "FINISH_COMPLETE",
            "finish_state": "completed",
            "finish_status_code": 2,
        }
    )
    body = SummaryOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(ledger_path, ledger, body)
    before = ledger_path.read_bytes()

    class NoModel:
        def chat(self, messages, *, max_output_tokens):
            raise AssertionError("published Finish replay must not call the model")

    result = SummaryOrchestrator(counter, NoModel()).run(job_dir)

    assert result.final_text
    assert ledger_path.read_bytes() == before
    assert StaticMemoryManager.read_frontmatter(ledger_path)["current_seam"] == "FINISH_COMPLETE"


def test_finish_complete_replay_accepts_schema_compatible_summary_quality_version_change(
    tmp_path: Path,
    monkeypatch,
):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    ledger.update(
        {
            "current_phase": "FINISH",
            "current_seam": "FINISH_COMPLETE",
            "finish_state": "completed",
            "finish_status_code": int(StatusCode.SUCCESS_WITH_WARNING),
        }
    )
    body = SummaryOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(ledger_path, ledger, body)
    monkeypatch.setattr(SummaryQualityController, "VERSION", "future-compatible-version")

    class NoModel:
        def chat(self, messages, *, max_output_tokens):
            raise AssertionError("published compatible summary replay must not call the model")

    replay = SummaryOrchestrator(counter, NoModel()).run(job_dir)

    assert replay.final_text


def test_summary_review_replay_returns_stored_review_without_checker_or_rewrites(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    report_path = job_dir / ledger["summary_check_path"]
    report = SummaryCheckReport.model_validate_json(report_path.read_bytes())
    review_report = report.model_copy(
        update={
            "verdict": "needs_review",
            "findings": [SummaryFinding(severity="blocking", code="manual_review", message="Review is required.")],
        }
    )
    report_bytes = review_report.model_dump_json().encode("utf-8")
    report_path.write_bytes(report_bytes)
    ledger.update(
        {
            "current_phase": "SUMMARY",
            "current_seam": "SUMMARY_REVIEW",
            "summary_state": "needs_review",
            "summary_verdict": "needs_review",
            "summary_check_sha256": hashlib.sha256(report_bytes).hexdigest(),
        }
    )
    body = SummaryOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(ledger_path, ledger, body)
    ledger_before = ledger_path.read_bytes()
    report_before = report_path.read_bytes()

    class NoModel:
        def chat(self, messages, *, max_output_tokens):
            raise AssertionError("a draft waiting for review must not be checked again")

    result = SummaryOrchestrator(counter, NoModel()).run(job_dir)

    assert result.final_text
    assert ledger_path.read_bytes() == ledger_before
    assert report_path.read_bytes() == report_before


def test_checker_requires_every_approved_claim_to_remain_in_edited_section():
    class CoverageClient:
        def chat(self, messages, *, max_output_tokens):
            return json.dumps(
                {
                    "coverage": [
                        {
                            "claim_id": "approved_0001",
                            "retained": True,
                            "candidate_unit_ids": ["unit_1"],
                            "rationale": "The revised unit states the same idea.",
                        }
                    ],
                    "new_claims_supported": True,
                }
            )

    controller = SummaryQualityController(Counter(), CoverageClient())
    approved = [ClaimReview(section_id="node", claim="The policy reduced costs.", status="supported")]
    revised = [ClaimReview(section_id="node", claim="Costs fell under the policy.", status="supported")]
    units = [
        DraftUnitReview(
            section_id="node",
            unit_id="unit_1",
            draft_quote="Costs fell under the policy.",
            contains_factual_claims=True,
        )
    ]

    issues = controller.verify_approved_claim_coverage(
        approved_claims=approved,
        candidate_claims=revised,
        candidate_units=units,
        section_texts={"node": "Costs fell under the policy."},
        max_input_tokens=500,
        max_output_tokens=100,
    )

    assert issues == []


def test_checker_rejects_missing_or_unmatched_approved_claim_coverage():
    class OmissionClient:
        def chat(self, messages, *, max_output_tokens):
            return json.dumps(
                {
                    "coverage": [
                        {
                            "claim_id": "approved_0001",
                            "retained": False,
                            "candidate_unit_ids": [],
                            "rationale": "The revised section omits this claim.",
                        }
                    ],
                    "new_claims_supported": True,
                }
            )

    controller = SummaryQualityController(Counter(), OmissionClient())
    approved = [ClaimReview(section_id="node", claim="The policy reduced costs.", status="supported")]

    issues = controller.verify_approved_claim_coverage(
        approved_claims=approved,
        candidate_claims=[],
        candidate_units=[],
        section_texts={"node": "The policy ran for one year."},
        max_input_tokens=500,
        max_output_tokens=100,
    )

    assert any("not retained" in issue for issue in issues)


def test_checker_does_not_merge_approved_claims_that_differ_only_by_case():
    class CaseSensitiveCoverageClient:
        def __init__(self):
            self.claims = []

        def chat(self, messages, *, max_output_tokens):
            payload = json.loads(messages[-1]["content"])
            self.claims.extend(item["claim"] for item in payload["approved_claims"])
            unit_ids = [item["unit_id"] for item in payload["candidate_units"]]
            return json.dumps(
                {
                    "coverage": [
                        {
                            "claim_id": item["claim_id"],
                            "retained": item["claim"] != "Parameter a is present.",
                            "candidate_unit_ids": unit_ids,
                            "rationale": "The case-sensitive claim was checked.",
                        }
                        for item in payload["approved_claims"]
                    ],
                    "new_claims_supported": True,
                }
            )

    claims = [
        ClaimReview(section_id="node", claim="Parameter A is present.", status="supported"),
        ClaimReview(section_id="node", claim="Parameter a is present.", status="supported"),
    ]
    units = [
        DraftUnitReview(
            section_id="node",
            unit_id=f"unit_{index}",
            draft_quote=claim.claim,
            contains_factual_claims=True,
        )
        for index, claim in enumerate(claims)
    ]
    client = CaseSensitiveCoverageClient()
    issues = SummaryQualityController(Counter(), client).verify_approved_claim_coverage(
        approved_claims=claims,
        candidate_claims=claims,
        candidate_units=units,
        section_texts={"node": " ".join(item.draft_quote for item in units)},
        max_input_tokens=1000,
        max_output_tokens=128,
        endpoint_context_tokens=2048,
    )

    assert client.claims == ["Parameter A is present.", "Parameter a is present."]
    assert any("not retained" in issue for issue in issues)


def test_claim_coverage_splits_batches_after_truncation_at_max_output():
    claims = [
        ClaimReview(section_id="node", claim=f"Approved statement {index} is retained.", status="supported")
        for index in range(16)
    ]
    units = [
        DraftUnitReview(
            section_id="node",
            unit_id=f"unit_{index}",
            draft_quote=f"Candidate statement {index} is present.",
            contains_factual_claims=True,
        )
        for index in range(16)
    ]

    class TruncatingCoverageClient:
        def __init__(self):
            self.calls = 0
            self.seen_claim_ids = []

        def chat_result(self, messages, *, max_output_tokens):
            self.calls += 1
            payload = json.loads(messages[-1]["content"])
            self.seen_claim_ids.extend(item["claim_id"] for item in payload["approved_claims"])
            if len(payload["approved_claims"]) > 2:
                return SimpleNamespace(text='{"coverage":', finish_reason="length")
            response = {
                "coverage": [
                    {
                        "claim_id": item["claim_id"],
                        "retained": True,
                        "candidate_unit_ids": ["unit_0"],
                        "rationale": "A candidate unit was checked.",
                    }
                    for item in payload["approved_claims"]
                ],
                "new_claims_supported": True,
            }
            return SimpleNamespace(text=json.dumps(response), finish_reason="stop")

        def chat(self, messages, *, max_output_tokens):
            return self.chat_result(messages, max_output_tokens=max_output_tokens).text

    client = TruncatingCoverageClient()
    issues = SummaryQualityController(Counter(), client).verify_approved_claim_coverage(
        approved_claims=claims,
        candidate_claims=claims,
        candidate_units=units,
        section_texts={"node": " ".join(item.draft_quote for item in units)},
        max_input_tokens=5000,
        max_output_tokens=64,
        endpoint_context_tokens=10000,
    )

    assert issues == []
    assert client.calls > 1
    assert set(client.seen_claim_ids) == {f"approved_{index:04d}" for index in range(1, 17)}


def test_checker_rejects_an_unsupported_new_claim_in_the_edited_section():
    class UnsupportedClaimClient:
        def chat(self, messages, *, max_output_tokens):
            return json.dumps(
                {
                    "coverage": [
                        {
                            "claim_id": "approved_0001",
                            "retained": True,
                            "candidate_unit_ids": ["unit_1"],
                            "rationale": "The approved idea remains in the edited section.",
                        }
                    ],
                    "new_claims_supported": False,
                }
            )

    controller = SummaryQualityController(Counter(), UnsupportedClaimClient())
    approved = [ClaimReview(section_id="node", claim="The policy reduced costs.", status="supported")]
    revised = [
        ClaimReview(section_id="node", claim="The policy reduced costs.", status="supported"),
        ClaimReview(section_id="node", claim="The policy doubled local revenue.", status="unsupported"),
    ]
    units = [
        DraftUnitReview(
            section_id="node",
            unit_id="unit_1",
            draft_quote="The policy reduced costs and doubled local revenue.",
            contains_factual_claims=True,
        )
    ]

    issues = controller.verify_approved_claim_coverage(
        approved_claims=approved,
        candidate_claims=revised,
        candidate_units=units,
        section_texts={"node": units[0].draft_quote},
        max_input_tokens=500,
        max_output_tokens=100,
    )

    assert any("unsupported claim" in issue for issue in issues)


def test_checker_refuses_claim_coverage_when_prompt_plus_output_exceeds_context():
    class NoCallClient:
        def chat(self, messages, *, max_output_tokens):
            raise AssertionError("an over-context checker request must not call the model")

    controller = SummaryQualityController(Counter(), NoCallClient())
    approved = [ClaimReview(section_id="node", claim="The policy reduced costs.", status="supported")]
    units = [
        DraftUnitReview(
            section_id="node",
            unit_id="unit_1",
            draft_quote="The policy reduced costs.",
            contains_factual_claims=True,
        )
    ]

    issues = controller.verify_approved_claim_coverage(
        approved_claims=approved,
        candidate_claims=approved,
        candidate_units=units,
        section_texts={"node": units[0].draft_quote},
        max_input_tokens=500,
        max_output_tokens=100,
        endpoint_context_tokens=50,
    )

    assert any("prompt and output exceed" in issue for issue in issues)


def test_checker_rejects_review_units_that_are_not_in_the_candidate_text():
    class NoCallClient:
        def chat(self, messages, *, max_output_tokens):
            raise AssertionError("a fabricated review unit must not be sent to claim coverage")

    controller = SummaryQualityController(Counter(), NoCallClient())
    approved = [ClaimReview(section_id="node", claim="The policy reduced costs.", status="supported")]
    hidden_unit = DraftUnitReview(
        section_id="node",
        unit_id="unit_1",
        draft_quote="A sentence that is absent from the candidate.",
        contains_factual_claims=True,
    )

    issues = controller.verify_approved_claim_coverage(
        approved_claims=approved,
        candidate_claims=[],
        candidate_units=[hidden_unit],
        section_texts={"node": "The candidate text is different."},
        max_input_tokens=500,
        max_output_tokens=100,
    )

    assert any("does not appear in the candidate text" in issue for issue in issues)


def test_checker_coverage_batches_large_sections_without_dropping_claim_ids():
    claims = [
        ClaimReview(section_id="node", claim=f"Approved fact number {index} remains supported.", status="supported")
        for index in range(36)
    ]
    units = [
        DraftUnitReview(
            section_id="node",
            unit_id=f"unit_{index}",
            draft_quote=f"Candidate evidence statement number {index}.",
            contains_factual_claims=True,
        )
        for index in range(36)
    ]
    section_text = " ".join(item.draft_quote for item in units)

    class BatchedCoverageClient:
        def __init__(self):
            self.calls = 0
            self.seen_claim_ids = []

        def chat(self, messages, *, max_output_tokens):
            self.calls += 1
            payload = json.loads(messages[-1]["content"])
            unit_ids = [item["unit_id"] for item in payload["candidate_units"]]
            coverage = []
            for item in payload["approved_claims"]:
                self.seen_claim_ids.append(item["claim_id"])
                coverage.append(
                    {
                        "claim_id": item["claim_id"],
                        "retained": True,
                        "candidate_unit_ids": unit_ids[:1],
                        "rationale": "A candidate unit supports this claim.",
                    }
                )
            return json.dumps({"coverage": coverage, "new_claims_supported": True})

    client = BatchedCoverageClient()
    controller = SummaryQualityController(Counter(), client)
    issues = controller.verify_approved_claim_coverage(
        approved_claims=claims,
        candidate_claims=claims,
        candidate_units=units,
        section_texts={"node": section_text},
        max_input_tokens=300,
        max_output_tokens=80,
        endpoint_context_tokens=400,
    )

    assert issues == []
    assert client.calls > 1
    assert set(client.seen_claim_ids) == {f"approved_{index:04d}" for index in range(1, 37)}
    assert controller.usage_by_section["node"]["calls"] == client.calls


def test_checker_rejects_truncated_chat_result_even_if_text_looks_valid():
    class TruncatedCoverageClient:
        def chat(self, messages, *, max_output_tokens):
            raise AssertionError("chat_result should be preferred when available")

        def chat_result(self, messages, *, max_output_tokens):
            return SimpleNamespace(
                text=json.dumps(
                    {
                        "coverage": [
                            {
                                "claim_id": "approved_0001",
                                "retained": True,
                                "candidate_unit_ids": ["unit_1"],
                                "rationale": "The source idea remains.",
                            }
                        ],
                        "new_claims_supported": True,
                    }
                ),
                finish_reason="length",
            )

    controller = SummaryQualityController(Counter(), TruncatedCoverageClient())
    claim = ClaimReview(section_id="node", claim="The policy reduced costs.", status="supported")
    unit = DraftUnitReview(
        section_id="node",
        unit_id="unit_1",
        draft_quote="The policy reduced costs.",
        contains_factual_claims=True,
    )
    issues = controller.verify_approved_claim_coverage(
        approved_claims=[claim],
        candidate_claims=[claim],
        candidate_units=[unit],
        section_texts={"node": unit.draft_quote},
        max_input_tokens=500,
        max_output_tokens=100,
        endpoint_context_tokens=700,
    )

    assert any("truncated" in issue for issue in issues)
    assert controller.usage_by_section["node"]["output_tokens"] > 0


def test_checker_records_usage_when_endpoint_raises_after_a_request():
    class TimeoutClient:
        calls = 0

        def chat(self, messages, *, max_output_tokens):
            self.calls += 1
            raise TimeoutError("simulated endpoint timeout")

    client = TimeoutClient()
    controller = SummaryQualityController(Counter(), client)
    claim = ClaimReview(section_id="node", claim="The policy reduced costs.", status="supported")
    unit = DraftUnitReview(
        section_id="node",
        unit_id="unit_1",
        draft_quote="The policy reduced costs.",
        contains_factual_claims=True,
    )

    issues = controller.verify_approved_claim_coverage(
        approved_claims=[claim],
        candidate_claims=[claim],
        candidate_units=[unit],
        section_texts={"node": unit.draft_quote},
        max_input_tokens=500,
        max_output_tokens=100,
    )

    usage = controller.usage_by_section["node"]
    assert client.calls == 1
    assert any("simulated endpoint timeout" in issue for issue in issues)
    assert usage["calls"] == client.calls
    assert usage["prompt_tokens"] == usage["attempted_prompt_tokens"] > 0
    assert usage["output_tokens"] == 0


def test_summary_handoff_section_parser_ignores_code_headings_and_reads_inline_code_titles():
    execution = SimpleNamespace(
        nodes=[
            SimpleNamespace(node_id="a", section_title="Using *map()*"),
            SimpleNamespace(node_id="b", section_title="Second"),
        ],
        output_node_ids=["a", "b"],
    )
    tick = chr(96)
    fence = tick * 3
    body = (
        "## Using *map()*\n\nOpening prose.\n\n"
        "> ## A quoted heading, not a section\n> Quoted prose stays in the first section.\n\n"
        "- ## A list heading, not a section\n  List prose stays in the first section.\n\n"
        + fence + "markdown\n## Second\nThis heading is code.\n" + fence + "\n"
        + "## Second\n\nActual second section."
    )

    sections, references = _split_sections(body, execution)

    assert "## Second\nThis heading is code." in sections["a"]
    assert "> ## A quoted heading, not a section" in sections["a"]
    assert "## A list heading, not a section" in sections["a"]
    assert sections["b"].strip() == "Actual second section."
    assert references == {"a": [], "b": []}


def test_summary_handoff_keeps_angle_brackets_inside_inline_code_heading():
    execution = SimpleNamespace(
        nodes=[SimpleNamespace(node_id="a", section_title="Using `List<T>`")],
        output_node_ids=["a"],
    )

    sections, _references = _split_sections(
        "## Using `List<T>`\n\nThis section explains the generic type.",
        execution,
    )

    assert sections["a"] == "This section explains the generic type."


def test_summary_handoff_preserves_unicode_line_separator_characters():
    execution = SimpleNamespace(
        nodes=[
            SimpleNamespace(node_id="a", section_title="First"),
            SimpleNamespace(node_id="b", section_title="Second"),
        ],
        output_node_ids=["a", "b"],
    )

    sections, _references = _split_sections(
        "## First\n\nalpha\u2028beta\n\n## Second\n\nSecond section.",
        execution,
    )

    assert sections["a"] == "alpha\u2028beta"
    assert sections["b"] == "Second section."


def test_finish_report_requires_hashes_for_a_completed_publication():
    with pytest.raises(ValueError):
        FinishCheckReport(
            finish_version="finish_v1",
            state="completed",
            status_code=int(StatusCode.SUCCESS),
            input_sha256="a" * 64,
        )

    report = FinishCheckReport(
        finish_version="finish_v1",
        state="completed",
        status_code=int(StatusCode.SUCCESS),
        input_sha256="a" * 64,
        input_components={"summary_check_sha256": "b" * 64},
        configuration={"editing_mode": "deterministic"},
        final_summary_path="pyramid/FINAL_SUMMARY.md",
        final_summary_sha256="c" * 64,
        length={"unit": "words", "minimum": 1, "maximum": 20, "actual": 10, "passed": True},
        sections=[FinishSectionCheck(section_id="L4_one", status="unchanged")],
    )

    assert report.final_summary_path == "pyramid/FINAL_SUMMARY.md"


def test_completed_finish_report_rejects_a_failed_or_inconsistent_length_record():
    with pytest.raises(ValueError, match="length check"):
        FinishCheckReport(
            finish_version="finish_v1",
            state="completed",
            status_code=int(StatusCode.SUCCESS),
            input_sha256="a" * 64,
            input_components={"summary_check_sha256": "b" * 64},
            configuration={"editing_mode": "deterministic"},
            final_summary_path="pyramid/FINAL_SUMMARY.md",
            final_summary_sha256="c" * 64,
            length={"unit": "words", "minimum": 1, "maximum": 10, "actual": 11, "passed": False},
        )


def test_finish_validation_requires_supported_claims_and_every_requirement():
    report = SummaryCheckReport.model_construct(
        verdict="passed",
        structure_passed=True,
        requirements=[SimpleNamespace(requirement_id="r1", status="verified", source_refs=["L0_chunk_01"])],
        claims=[SimpleNamespace(status="supported", evidence=[object()])],
        findings=[],
    )
    assert validate_summary_report(report) == []

    report.requirements[0].status = "missing"
    assert validate_summary_report(report)

    assessment = SimpleNamespace(
        structure_passed=True,
        requirements=[SimpleNamespace(requirement_id="r1", status="verified", source_refs=["L0_chunk_01"])],
        claims=[SimpleNamespace(status="unsupported", evidence=[])],
        findings=[],
    )
    assert validate_quality_assessment(assessment)


def test_finish_preflight_requires_the_exact_constitution_requirement_set():
    report = SummaryCheckReport.model_construct(
        verdict="passed",
        structure_passed=True,
        requirements=[],
        claims=[],
        findings=[],
    )

    issues = validate_summary_report(report, required_requirement_ids=["REQ_01"])

    assert any("missing or repeated" in issue for issue in issues)


def test_finish_typography_gate_warns_on_emphasis_density_and_span_count(tmp_path: Path):
    in_range = build_final_markdown(
        "## Chapter\n\n" + "word " * 95 + "*core idea matters deeply now*",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )
    assert FinishOrchestrator._typography_warnings(in_range) == []

    under_emphasized = build_final_markdown(
        "## Chapter\n\n" + "word " * 100,
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )
    warnings = FinishOrchestrator._typography_warnings(under_emphasized)
    assert any("3-8%" in warning for warning in warnings)
    assert any("1-2 short spans" in warning for warning in warnings)

    protected_markup = build_final_markdown(
        "## Chapter\n\n"
        + "word " * 100
        + "\n\n### ***Heading markup***\n\n"
        + "```markdown\n***code markup***\n```\n\n"
        + "$$\n***math markup***\n$$",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )
    assert not any("combined bold and italic" in warning for warning in FinishOrchestrator._typography_warnings(protected_markup))

    combined_emphasis = build_final_markdown(
        "## Chapter\n\n" + "word " * 95 + "***visible combined markup***",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )
    assert any("combined bold and italic" in warning for warning in FinishOrchestrator._typography_warnings(combined_emphasis))


def test_deterministic_finish_publishes_and_replays_without_changing_process_state(tmp_path: Path, monkeypatch):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    process_ledger = StaticMemoryManager.read_frontmatter(ledger_path)

    result = FinishOrchestrator(counter=counter, client=None).run(job_dir)

    assert result.status_code in {StatusCode.SUCCESS, StatusCode.SUCCESS_WITH_WARNING}
    assert result.markdown and "# Book Summary" in result.markdown
    assert "TEXTSUM_PRESERVED_SOURCE" not in result.markdown
    assert result.final_path == job_dir / "pyramid/FINAL_SUMMARY.md"
    published_ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    assert published_ledger["current_seam"] == "FINISH_COMPLETE"
    assert published_ledger["run_state"] == process_ledger["run_state"] == "completed"
    assert published_ledger["status_code"] == process_ledger["status_code"] is None
    assert published_ledger["finish_check_sha256"] == hashlib.sha256(
        (job_dir / "pyramid/finish_check.json").read_bytes()
    ).hexdigest()

    ledger_bytes = ledger_path.read_bytes()
    monkeypatch.setattr(SummaryQualityController, "VERSION", "future-compatible-version")
    replay = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert replay.markdown == result.markdown
    assert ledger_path.read_bytes() == ledger_bytes


def test_finish_retains_unverified_provisional_counter_identity_as_warning(tmp_path: Path):
    job_dir, _, _ = _published_summary_job(tmp_path)

    class BareCounter:
        def count_text(self, text):
            return len(text.split())

        def count_messages(self, messages):
            return self.count_text(" ".join(item["content"] for item in messages))

    result = FinishOrchestrator(counter=BareCounter(), client=None).run(job_dir)

    assert result.status_code == StatusCode.SUCCESS_WITH_WARNING
    assert any("finish_token_counter_identity_unverified" in warning for warning in result.warnings)


def test_finish_rejects_a_mismatched_counter_before_model_editing(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)

    class MismatchedCounter(Counter):
        tokenizer_name = "different/tokenizer"

    class NoModel:
        model = "Qwen/Qwen3-4B"
        model_revision = DEFAULT_QWEN3_REVISION

        def chat(self, messages, *, max_output_tokens):
            raise AssertionError("counter identity must be validated before calling the model")

    result = FinishOrchestrator(counter=MismatchedCounter(), client=NoModel()).run(job_dir)

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert "tokenizer_name" in (result.error_message or "")


def test_successful_finish_commit_clears_a_previous_finish_error(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"

    class MismatchedCounter(Counter):
        tokenizer_name = "different/tokenizer"

    failed = FinishOrchestrator(counter=MismatchedCounter(), client=None).run(job_dir)
    assert failed.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert StaticMemoryManager.read_frontmatter(ledger_path).get("finish_error")

    succeeded = FinishOrchestrator(counter=counter, client=None).run(job_dir)

    assert succeeded.status_code == StatusCode.SUCCESS_WITH_WARNING
    assert "finish_error" not in StaticMemoryManager.read_frontmatter(ledger_path)


def test_finish_replay_uses_persisted_token_count_not_a_different_counter_instance(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    original_process = load_process_handoff(job_dir, ledger)
    package = load_validated_summary_package(job_dir, ledger, original_process, allow_prepared=False)
    assert package is not None
    constitution_path = job_dir / "01_TASK_CONSTITUTION.md"
    constitution = TaskConstitution.model_validate(StaticMemoryManager.read_frontmatter(constitution_path))
    constitution_body = FinishOrchestrator._markdown_body(constitution_path.read_text(encoding="utf-8"))
    token_max = 2000
    constitution = constitution.model_copy(
        update={
            "length_unit_priority": "tokens",
            "target_token_min": 1,
            "target_token_max": token_max,
        }
    )
    StaticMemoryManager._write_markdown(
        constitution_path,
        constitution.model_dump(mode="json"),
        constitution_body,
    )
    process = load_process_handoff(job_dir, ledger)
    report_path = job_dir / ledger["summary_check_path"]
    summary_report = SummaryCheckReport.model_validate_json(report_path.read_bytes())
    token_actual = counter.count_text(package.result.final_text)
    summary_report = summary_report.model_copy(
        update={
            "process_handoff_sha256": process.fingerprint,
            "length": summary_report.length.model_copy(
                update={"unit": "tokens", "minimum": 1, "maximum": token_max, "actual": token_actual}
            ),
        }
    )
    StaticMemoryManager._write_json(report_path, summary_report.model_dump(mode="json"))
    ledger["summary_check_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
    ledger_body = FinishOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(ledger_path, ledger, ledger_body)

    published = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert published.status_code in {StatusCode.SUCCESS, StatusCode.SUCCESS_WITH_WARNING}

    class DifferentCounter(Counter):
        def count_text(self, text: str) -> int:
            return super().count_text(text) * 4

    replay = FinishOrchestrator(counter=DifferentCounter(), client=None).run(job_dir)

    assert replay.status_code == published.status_code
    assert replay.markdown == published.markdown


def test_finish_replay_rejects_changed_ledger_input_fingerprint(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    published = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert published.status_code in {StatusCode.SUCCESS, StatusCode.SUCCESS_WITH_WARNING}
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    ledger["finish_input_sha256"] = "f" * 64
    ledger_body = FinishOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(ledger_path, ledger, ledger_body)

    replay = FinishOrchestrator(counter=counter, client=None).run(job_dir)

    assert replay.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert "ledger" in (replay.error_message or "").casefold()


def test_finish_rejects_tampered_final_summary_after_commit(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    result = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert result.final_path is not None
    result.final_path.write_text(result.final_path.read_text(encoding="utf-8") + "tampered", encoding="utf-8")
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger_before = ledger_path.read_bytes()

    replay = FinishOrchestrator(counter=counter, client=None).run(job_dir)

    assert replay.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert replay.markdown is None
    assert "hash" in (replay.error_message or "").casefold()
    assert ledger_path.read_bytes() == ledger_before


def test_concurrent_finish_calls_publish_one_consistent_result(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)

    def finish_once():
        return FinishOrchestrator(counter=counter, client=None).run(job_dir)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _index: finish_once(), range(2)))

    assert all(result.status_code == StatusCode.SUCCESS_WITH_WARNING for result in results)
    assert results[0].markdown == results[1].markdown
    ledger = StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")
    assert ledger["current_seam"] == "FINISH_COMPLETE"
    progress = (job_dir / "03_PROGRESS_AND_STRIKES.md").read_text(encoding="utf-8")
    assert progress.count("## Phase 3 Finish") == 1


def test_finish_returns_length_status_when_added_presentation_headings_exceed_cap(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger_path = _cap_finish_at_summary_word_length(job_dir)

    result = FinishOrchestrator(counter=counter, client=None).run(job_dir)

    assert result.status_code == StatusCode.LENGTH_ERROR
    assert result.markdown is None
    updated = StaticMemoryManager.read_frontmatter(ledger_path)
    assert updated["current_seam"] == "SUMMARY_TO_FINISH"
    assert updated["finish_status_code"] == int(StatusCode.LENGTH_ERROR)


def test_finish_attempts_model_polish_before_rejecting_the_base_length_gate(tmp_path: Path, monkeypatch):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = _cap_finish_at_summary_word_length(job_dir)
    orchestrator = FinishOrchestrator(counter=counter, client=ValidatingClient())
    attempts = []

    def polish(*_args, **_kwargs):
        attempts.append(True)
        return None, {}, ["test candidate was not approved"], []

    monkeypatch.setattr(orchestrator, "_polish_and_check", polish)
    result = orchestrator.run(job_dir)

    assert attempts
    assert result.status_code == StatusCode.LENGTH_ERROR
    assert StaticMemoryManager.read_frontmatter(ledger_path)["current_seam"] == "SUMMARY_TO_FINISH"


def test_finish_keeps_a_protected_wide_table_byte_for_byte(tmp_path: Path):
    table = (
        "| Name | Type | Unit | Minimum | Maximum | Mean | Notes |\n"
        "| --- | --- | --- | ---: | ---: | ---: | --- |\n"
        "| alpha | measured | kg | 1 | 9 | 5 | baseline |\n"
    )
    job_dir, counter, _ = _published_summary_job(
        tmp_path,
        source_text=(
            "This chapter explains a central idea with evidence and examples. "
            "It connects each idea to the main argument and explains why the result matters to readers. " * 30
            + "\n\n"
            + table
        ),
    )

    result = FinishOrchestrator(counter=counter, client=None).run(job_dir)

    assert result.status_code == StatusCode.SUCCESS_WITH_WARNING
    assert result.markdown is not None
    assert result.markdown.count(table.strip()) == 1
    assert "TEXTSUM_PRESERVED_SOURCE" not in result.markdown
    assert "L0_sources/" not in result.markdown
    report = FinishCheckReport.model_validate_json(
        (job_dir / "pyramid/finish_check.json").read_text(encoding="utf-8")
    )
    assert len(report.source_payload_sha256) == 1


def test_model_polish_is_rechecked_and_published_only_when_claims_remain(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)

    class EditingClient:
        model = "Qwen/Qwen3-4B"
        model_revision = DEFAULT_QWEN3_REVISION

        def __init__(self, *, omit_coverage=False):
            self.calls = 0
            self.omit_coverage = omit_coverage
            self.delegate = ValidatingClient()

        def chat(self, messages, *, max_output_tokens):
            self.calls += 1
            system = messages[0]["content"]
            payload = json.loads(messages[-1]["content"])
            if "FINISH_EDIT_V1" in system:
                return json.dumps(
                    {
                        "unit_id": payload["unit_id"],
                        "text": payload["text"].replace("explains a central idea", "presents a central idea"),
                    }
                )
            if "FINISH_CLAIM_COVERAGE_V2" in system:
                unit_ids = [item["unit_id"] for item in payload["candidate_units"]]
                return json.dumps(
                    {
                        "coverage": [
                            {
                                "claim_id": item["claim_id"],
                                "retained": not self.omit_coverage,
                                "candidate_unit_ids": unit_ids[:1] if not self.omit_coverage else [],
                                "rationale": "The approved idea is still present." if not self.omit_coverage else "The idea was omitted.",
                            }
                            for item in payload["approved_claims"]
                        ],
                        "new_claims_supported": True,
                    }
                )
            return self.delegate.chat(messages, max_output_tokens=max_output_tokens)

    client = EditingClient()
    result = FinishOrchestrator(counter=counter, client=client).run(job_dir)

    assert result.status_code == StatusCode.SUCCESS_WITH_WARNING
    assert "presents a central idea" in (result.markdown or "")
    report = FinishCheckReport.model_validate_json(
        (job_dir / "pyramid/finish_check.json").read_text(encoding="utf-8")
    )
    assert any(section.status == "polished" for section in report.sections)
    assert client.calls > 1
    assert sum(section.calls for section in report.sections) == client.calls
    assert all(section.prompt_tokens > 0 and section.output_tokens > 0 for section in report.sections)
    assert all(section.attempted_prompt_tokens >= section.prompt_tokens for section in report.sections)
    assert all(section.elapsed_ms > 0 for section in report.sections)


def test_checker_failure_scope_parses_timeout_text_before_the_section_id():
    process = SimpleNamespace(
        constitution=SimpleNamespace(user_requirements=[]),
        plan=SimpleNamespace(nodes=[]),
    )
    assessment = SimpleNamespace(
        structure_passed=True,
        requirements=[],
        claims=[],
        findings=[],
    )

    failed = FinishOrchestrator._checker_failure_sections(
        assessment_issues=[],
        coverage_issues=["claim coverage check failed for section_a: TimeoutError: slow endpoint"],
        assessment=assessment,
        process=process,
        output_sections=[("section_a", "A"), ("section_b", "B")],
    )

    assert failed == {"section_a"}


def test_finish_preserves_nonblocking_checker_findings_in_the_report(tmp_path: Path, monkeypatch):
    job_dir, counter, _ = _published_summary_job(tmp_path)

    class EditingClient:
        model = "Qwen/Qwen3-4B"
        model_revision = DEFAULT_QWEN3_REVISION

        def __init__(self):
            self.delegate = ValidatingClient()

        def chat(self, messages, *, max_output_tokens):
            system = messages[0]["content"]
            payload = json.loads(messages[-1]["content"])
            if "FINISH_EDIT_V1" in system:
                return json.dumps({
                    "unit_id": payload["unit_id"],
                    "text": payload["text"].replace("explains a central idea", "presents a central idea"),
                })
            if "FINISH_CLAIM_COVERAGE_V2" in system:
                unit_ids = [item["unit_id"] for item in payload["candidate_units"]]
                return json.dumps({
                    "coverage": [
                        {
                            "claim_id": item["claim_id"],
                            "retained": True,
                            "candidate_unit_ids": unit_ids[:1],
                            "rationale": "The approved idea is retained.",
                        }
                        for item in payload["approved_claims"]
                    ],
                    "new_claims_supported": True,
                })
            return self.delegate.chat(messages, max_output_tokens=max_output_tokens)

    original_assess = SummaryQualityController.assess_candidate

    def assess_with_warning(self, *args, **kwargs):
        assessment = original_assess(self, *args, **kwargs)
        assessment.findings.append(SummaryFinding(
            severity="warning",
            code="checker_note",
            message="Checker retained a nonblocking review note.",
        ))
        return assessment

    monkeypatch.setattr(SummaryQualityController, "assess_candidate", assess_with_warning)
    result = FinishOrchestrator(counter=counter, client=EditingClient()).run(job_dir)

    assert result.status_code == StatusCode.SUCCESS_WITH_WARNING
    report = FinishCheckReport.model_validate_json(
        (job_dir / "pyramid/finish_check.json").read_text(encoding="utf-8")
    )
    assert "Checker retained a nonblocking review note." in report.warnings


def test_finish_falls_back_to_approved_draft_when_checker_finds_an_omission(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)

    class OmittingCheckerClient:
        model = "Qwen/Qwen3-4B"
        model_revision = DEFAULT_QWEN3_REVISION

        def __init__(self):
            self.delegate = ValidatingClient()

        def chat(self, messages, *, max_output_tokens):
            system = messages[0]["content"]
            payload = json.loads(messages[-1]["content"])
            if "FINISH_EDIT_V1" in system:
                return json.dumps(
                    {
                        "unit_id": payload["unit_id"],
                        "text": payload["text"].replace("explains a central idea", "presents a central idea"),
                    }
                )
            if "FINISH_CLAIM_COVERAGE_V1" in system:
                return json.dumps(
                    {
                        "coverage": [
                            {
                                "claim_id": item["claim_id"],
                                "retained": False,
                                "candidate_unit_ids": [],
                                "rationale": "The summary no longer states this idea.",
                            }
                            for item in payload["approved_claims"]
                        ],
                        "new_claims_supported": True,
                    }
                )
            return self.delegate.chat(messages, max_output_tokens=max_output_tokens)

    result = FinishOrchestrator(counter=counter, client=OmittingCheckerClient()).run(job_dir)

    assert result.status_code == StatusCode.SUCCESS_WITH_WARNING
    assert "explains a central idea" in (result.markdown or "")
    assert "presents a central idea" not in (result.markdown or "")
    report = FinishCheckReport.model_validate_json(
        (job_dir / "pyramid/finish_check.json").read_text(encoding="utf-8")
    )
    assert any(section.status == "fallback" for section in report.sections)
    assert any("not retained" in warning for warning in report.warnings)


@pytest.mark.parametrize("failure_source", ["assessment", "coverage"])
def test_finish_scopes_checker_fallback_to_the_rejected_section(tmp_path: Path, monkeypatch, failure_source):
    output_sections = [("section_a", "Section A"), ("section_b", "Section B")]
    approved_sections = {
        "section_a": "Original A states its approved idea clearly.",
        "section_b": "Original B states its approved idea clearly.",
    }
    base = render_final_markdown("Book", output_sections, approved_sections, [])

    class EditingClient:
        def chat(self, messages, *, max_output_tokens):
            payload = json.loads(messages[-1]["content"])
            return json.dumps({
                "unit_id": payload["unit_id"],
                "text": payload["text"].replace("Original", "Edited"),
            })

    profile = SimpleNamespace(
        task_budgets={
            "finish": SimpleNamespace(max_input_tokens=1000, max_new_tokens=128),
            "check": SimpleNamespace(max_input_tokens=1000, max_new_tokens=128),
        },
        endpoint_context_tokens=2048,
    )
    constitution = SimpleNamespace(
        tone_profile="formal_objective",
        user_requirements=[],
        length_unit_priority="words",
        target_word_min=1,
        target_word_max=1000,
        target_token_min=None,
        target_token_max=None,
    )
    process = SimpleNamespace(
        plan=SimpleNamespace(profile=profile, nodes=[]),
        constitution=constitution,
        manifest=None,
        chunks={},
    )
    package = SimpleNamespace(
        report=SimpleNamespace(claims=[]),
        result=SimpleNamespace(final_text="", execution_plan=None),
    )

    def assess(_self, _result, *, section_texts, **_kwargs):
        findings = []
        if failure_source == "assessment" and "Edited A" in section_texts["section_a"]:
            findings.append(SummaryFinding(
                severity="blocking",
                code="section_claim_missing",
                message="Section A lost an approved idea.",
                section_id="section_a",
            ))
        return SimpleNamespace(
            structure_passed=True,
            requirements=[],
            claims=[],
            draft_units=[],
            findings=findings,
        )

    def verify_coverage(_self, *, section_texts, **_kwargs):
        if failure_source == "coverage" and "Edited A" in section_texts["section_a"]:
            return ["an approved claim was not retained in section_a"]
        return []

    monkeypatch.setattr(SummaryQualityController, "assess_candidate", assess)
    monkeypatch.setattr(SummaryQualityController, "verify_approved_claim_coverage", verify_coverage)
    orchestrator = FinishOrchestrator(counter=Counter(), client=EditingClient())

    candidate, results, issues, _warnings = orchestrator._polish_and_check(
        tmp_path,
        process,
        package,
        base,
        output_sections,
    )

    assert issues == []
    assert candidate is not None
    assert "Original A" in candidate.markdown
    assert "Edited B" in candidate.markdown
    assert "Edited A" not in candidate.markdown
    assert results["section_a"].fallback_reasons
    assert results["section_b"].changed


def test_finish_waits_at_summary_review_without_writing_or_calling_model(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path, _ = _mark_summary_review(job_dir)
    before = ledger_path.read_bytes()

    class NoModel:
        def chat(self, messages, *, max_output_tokens):
            raise AssertionError("Finish must not run before Summary review is complete")

    result = FinishOrchestrator(counter=counter, client=NoModel()).run(job_dir)

    assert result.status_code is None
    assert result.finish_state == "summary_review"
    assert ledger_path.read_bytes() == before
    assert not (job_dir / "pyramid/FINAL_SUMMARY.md").exists()


def test_finish_does_not_report_review_pending_when_the_review_report_is_missing(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path, report_path = _mark_summary_review(job_dir)
    report_path.unlink()

    result = FinishOrchestrator(counter=counter, client=ValidatingClient()).run(job_dir)

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert result.finish_state != "summary_review"
    assert "report" in ((result.error_message or "") + " ".join(result.warnings)).casefold()
    assert StaticMemoryManager.read_frontmatter(ledger_path)["current_seam"] == "SUMMARY_REVIEW"


def test_pipeline_does_not_rerun_summary_after_review_and_uses_plan_v2(tmp_path: Path, monkeypatch):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    _mark_summary_review(job_dir)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text("{}", encoding="utf-8")
    received_settings = []

    def existing_process(request, *, settings, token_counter, llm_client):
        received_settings.append(settings)
        return SimpleNamespace(success=True, job_dir=job_dir)

    def unexpected_summary(*args, **kwargs):
        raise AssertionError("Summary must wait for the existing review decision")

    monkeypatch.setattr("src.phase3_finish.orchestrator.process_document", existing_process)
    monkeypatch.setattr(SummaryOrchestrator, "run", unexpected_summary)
    settings = Settings(jobs_dir=job_dir.parent, pyramid_context_profile_path=profile_path)

    result = summarize_book(
        ProcessInput(job_id=job_dir.name, file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE),
        settings=settings,
        counter=counter,
        client=ValidatingClient(),
    )

    assert result.status_code is None
    assert result.finish_state == "summary_review"
    assert len(received_settings) == 1
    assert received_settings[0].pyramid_plan_version == 2


@pytest.mark.parametrize(
    ("title", "visible_fragment"),
    [("Using `map()`", "map()"), ("Using `List<T>`", "List<T>")],
)
def test_finish_accepts_generated_heading_with_inline_code(
    tmp_path: Path,
    title: str,
    visible_fragment: str,
):
    source_text = (
        f"## CHAPTER 1: {title}\n\n"
        + "This chapter explains a central idea with evidence and examples, connecting each point "
        "to the main argument and showing why the conclusion matters to readers. " * 30
    )
    job_dir, counter, _ = _published_summary_job(tmp_path, source_text=source_text)

    result = FinishOrchestrator(counter=counter).run(job_dir)

    assert result.status_code in {StatusCode.SUCCESS, StatusCode.SUCCESS_WITH_WARNING}
    assert result.markdown is not None
    assert visible_fragment in result.markdown


def test_product_pipeline_rejects_summary_review_with_missing_report(tmp_path: Path, monkeypatch):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    _ledger_path, report_path = _mark_summary_review(job_dir)
    report_path.unlink()
    profile_path = tmp_path / "profile.json"
    profile_path.write_text("{}", encoding="utf-8")

    monkeypatch.setattr(
        "src.phase3_finish.orchestrator.process_document",
        lambda *args, **kwargs: SimpleNamespace(success=True, job_dir=job_dir),
    )
    monkeypatch.setattr(
        SummaryOrchestrator,
        "run",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("Summary must not rerun")),
    )
    client = ValidatingClient()

    result = summarize_book(
        ProcessInput(job_id=job_dir.name, file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE),
        settings=Settings(jobs_dir=job_dir.parent, pyramid_context_profile_path=profile_path),
        counter=counter,
        client=client,
    )

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert result.finish_state != "summary_review"
    assert "report" in (result.error_message or "").casefold()
    assert client.calls == 0


def test_pipeline_requires_context_profile_before_starting_process(tmp_path: Path, monkeypatch):
    def unexpected_process(*args, **kwargs):
        raise AssertionError("pipeline must reject missing Phase 2 profile before creating a job")

    monkeypatch.setattr("src.phase3_finish.orchestrator.process_document", unexpected_process)
    result = summarize_book(
        ProcessInput(job_id="no-profile", file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE),
        settings=Settings(jobs_dir=tmp_path / "jobs"),
        counter=Counter(),
        client=ValidatingClient(),
    )

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert "context profile" in (result.error_message or "")
    assert result.finish_state == "process_failed"


def test_finish_rejects_invalid_summary_report_before_calling_model(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger = StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")
    report_path = job_dir / ledger["summary_check_path"]
    report_path.write_bytes(report_path.read_bytes() + b"tampered")

    class NoModel:
        def __init__(self):
            self.calls = 0

        def chat(self, messages, *, max_output_tokens):
            self.calls += 1
            raise AssertionError("invalid Summary package must stop before Finish editing")

    client = NoModel()
    result = FinishOrchestrator(counter=counter, client=client).run(job_dir)

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert client.calls == 0
    assert StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")["current_seam"] == "SUMMARY_TO_FINISH"


def test_finish_does_not_rerun_summary_when_present_report_hash_is_malformed(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    ledger["summary_check_sha256"] = "bad-value"
    body = FinishOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(ledger_path, ledger, body)
    client = ValidatingClient()

    result = FinishOrchestrator(counter=counter, client=client).run(job_dir)

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert client.calls == 0


def test_finish_rejects_symlink_job_directory_before_resolving_it(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    alias = tmp_path / "job-alias"
    alias.symlink_to(job_dir, target_is_directory=True)

    result = FinishOrchestrator(counter=counter, client=None).run(alias)

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert "unsafe" in (result.error_message or "").casefold()


def test_finish_returns_controlled_error_when_lock_path_is_a_directory(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    lock_path = job_dir.parent / f".{job_dir.name}.lock"
    lock_path.unlink()
    lock_path.mkdir()

    result = FinishOrchestrator(counter=counter, client=None).run(job_dir)

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert result.finish_state == "failed"


def test_finish_section_replacement_treats_backslashes_as_literal_text():
    body = "## Warnings\n\n- Preserve the notation \\eqref{lemma}.\n\n## Other\n\nKeep."

    updated = FinishOrchestrator._replace_section(
        body,
        "Warnings",
        "## Warnings\n\n- Preserve the notation \\eqref{lemma}.",
    )

    assert "- Preserve the notation \\eqref{lemma}." in updated
    assert "## Other\n\nKeep." in updated


def test_finish_rejects_runtime_identity_mismatch_before_any_model_call(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)

    class WrongModelClient(ValidatingClient):
        model = "different-model"

    client = WrongModelClient()
    result = FinishOrchestrator(counter=counter, client=client).run(job_dir)

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert "model_name" in (result.error_message or "")
    assert client.calls == 0
    assert StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")["current_seam"] == "SUMMARY_TO_FINISH"


@pytest.mark.parametrize("tamper", ["draft", "execution_plan", "revision", "unsafe_draft_path"])
def test_finish_fails_closed_on_tampered_summary_package_before_editing(tmp_path: Path, tamper: str):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    report_path = job_dir / ledger["summary_check_path"]
    report = SummaryCheckReport.model_validate_json(report_path.read_bytes())

    if tamper == "draft":
        draft_path = job_dir / report.draft_path
        draft_path.write_bytes(draft_path.read_bytes() + b"changed")
    elif tamper == "execution_plan":
        plan_path = job_dir / "pyramid/execution_plan.json"
        plan_path.write_bytes(plan_path.read_bytes() + b" ")
    else:
        update = (
            {"execution_revision": report.execution_revision + 1}
            if tamper == "revision"
            else {"draft_path": "../../outside.md"}
        )
        report_path.write_text(report.model_copy(update=update).model_dump_json(), encoding="utf-8")
        ledger["summary_check_sha256"] = hashlib.sha256(report_path.read_bytes()).hexdigest()
        ledger_body = FinishOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
        StaticMemoryManager._write_markdown(ledger_path, ledger, ledger_body)

    class FinishProbe:
        def __init__(self):
            self.finish_calls: list[str] = []

        def chat(self, messages, *, max_output_tokens):
            system = messages[0]["content"]
            if "FINISH_EDIT_V1" in system or "FINISH_CLAIM_COVERAGE_V1" in system:
                self.finish_calls.append(system)
            raise AssertionError("invalid package must be rejected before Finish calls the model")

    client = FinishProbe()
    result = FinishOrchestrator(counter=counter, client=client).run(job_dir)

    assert result.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert client.finish_calls == []
    assert StaticMemoryManager.read_frontmatter(ledger_path)["current_seam"] == "SUMMARY_TO_FINISH"


def test_finish_routes_legacy_summary_report_through_checker_again(tmp_path: Path):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    ledger.pop("summary_check_sha256")
    ledger_body = FinishOrchestrator._markdown_body(ledger_path.read_text(encoding="utf-8"))
    StaticMemoryManager._write_markdown(ledger_path, ledger, ledger_body)
    client = ValidatingClient()

    result = FinishOrchestrator(counter=counter, client=client).run(job_dir)

    assert result.status_code == StatusCode.SUCCESS_WITH_WARNING
    refreshed = StaticMemoryManager.read_frontmatter(ledger_path)
    assert refreshed["current_seam"] == "FINISH_COMPLETE"
    assert refreshed["summary_check_sha256"]
    assert client.calls > 0


def test_finish_recovers_after_report_write_before_ledger_commit(tmp_path: Path, monkeypatch):
    job_dir, counter, _ = _published_summary_job(tmp_path)

    def interrupt_before_commit(self, *args, **kwargs):
        raise OSError("simulated stop before ledger commit")

    monkeypatch.setattr(FinishOrchestrator, "_commit_ledger", interrupt_before_commit)
    interrupted = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert interrupted.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert (job_dir / "pyramid/FINAL_SUMMARY.md").is_file()
    assert (job_dir / "pyramid/finish_check.json").is_file()
    assert StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")["current_seam"] == "SUMMARY_TO_FINISH"

    monkeypatch.undo()
    recovered = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert recovered.status_code == StatusCode.SUCCESS_WITH_WARNING
    assert StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")["current_seam"] == "FINISH_COMPLETE"
    assert recovered.markdown is not None


def test_finish_discards_an_interrupted_report_with_stale_length_and_republishes(tmp_path: Path, monkeypatch):
    job_dir, counter, _ = _published_summary_job(tmp_path)

    def interrupt_before_commit(self, *args, **kwargs):
        raise OSError("simulated stop before ledger commit")

    monkeypatch.setattr(FinishOrchestrator, "_commit_ledger", interrupt_before_commit)
    interrupted = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert interrupted.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR

    report_path = job_dir / "pyramid/finish_check.json"
    report = FinishCheckReport.model_validate_json(report_path.read_bytes())
    stale_length = dict(report.length or {})
    stale_length["unit"] = "tokens"
    report.length = stale_length
    StaticMemoryManager._write_json(report_path, report.model_dump(mode="json"))

    monkeypatch.undo()
    retried = FinishOrchestrator(counter=counter, client=None).run(job_dir)

    assert retried.status_code == StatusCode.SUCCESS_WITH_WARNING
    assert retried.markdown is not None
    assert StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")["current_seam"] == "FINISH_COMPLETE"


def test_finish_recovery_returns_error_result_when_ledger_commit_keeps_failing(tmp_path: Path, monkeypatch):
    job_dir, counter, _ = _published_summary_job(tmp_path)

    def fail_commit(self, *args, **kwargs):
        raise OSError("ledger is temporarily unavailable")

    monkeypatch.setattr(FinishOrchestrator, "_commit_ledger", fail_commit)
    first = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert first.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR

    second = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert second.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert second.finish_state == "failed"
    assert "ledger is temporarily unavailable" in (second.error_message or "")
    assert StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")["current_seam"] == "SUMMARY_TO_FINISH"

    monkeypatch.undo()
    recovered = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert recovered.status_code == StatusCode.SUCCESS_WITH_WARNING


def test_finish_retries_after_markdown_write_before_report_write(tmp_path: Path, monkeypatch):
    job_dir, counter, _ = _published_summary_job(tmp_path)
    original_write_json = StaticMemoryManager._write_json

    def fail_finish_report(path, payload):
        if path.name == "finish_check.json":
            raise OSError("simulated stop after final Markdown")
        return original_write_json(path, payload)

    monkeypatch.setattr(StaticMemoryManager, "_write_json", staticmethod(fail_finish_report))
    interrupted = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert interrupted.status_code == StatusCode.SYSTEM_OR_MODEL_ERROR
    assert (job_dir / "pyramid/FINAL_SUMMARY.md").is_file()
    assert not (job_dir / "pyramid/finish_check.json").exists()
    assert StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")["current_seam"] == "SUMMARY_TO_FINISH"

    monkeypatch.undo()
    retried = FinishOrchestrator(counter=counter, client=None).run(job_dir)
    assert retried.status_code == StatusCode.SUCCESS_WITH_WARNING
    assert retried.final_path is not None and retried.final_path.is_file()
    assert StaticMemoryManager.read_frontmatter(job_dir / "00_ACTIVE_LEDGER.md")["current_seam"] == "FINISH_COMPLETE"


@pytest.mark.parametrize(
    ("mode", "category", "tone_profile"),
    [
        (SummaryMode.QUICK_OVERVIEW, BookCategory.GENERAL_FICTION, "narrative_engaging"),
        (SummaryMode.BOOK_STRUCTURE, BookCategory.POLITICAL, "formal_objective"),
        (SummaryMode.SYNTHESIZED_STRUCTURE, BookCategory.MATH_TECHNICAL, "technical_precise"),
    ],
)
def test_pipeline_runs_process_summary_and_finish_end_to_end(tmp_path: Path, mode, category, tone_profile):
    source = tmp_path / "pipeline-book.txt"
    source.write_text(
        "This chapter explains a central idea with evidence and examples. "
        "It connects each idea to the main argument and explains why the result matters to readers. " * 30,
        encoding="utf-8",
    )
    budget = TaskContextBudget(max_input_tokens=1200, max_new_tokens=256)
    profile = ModelContextProfile(
        profile_id="pipeline-phase3-test-profile",
        status="provisional",
        model_name="Qwen/Qwen3-4B",
        model_revision=DEFAULT_QWEN3_REVISION,
        tokenizer_name="Qwen/Qwen3-4B",
        tokenizer_revision=DEFAULT_QWEN3_REVISION,
        chat_template_sha256="a" * 64,
        endpoint_context_tokens=2048,
        prompt_versions={"extract": "extract_v1", "merge": "merge_v2", "compose": "compose_v3", "outline": "outline_v2"},
        task_budgets={name: budget for name in ("extract", "merge", "compose", "outline", "check")},
    )
    profile_path = tmp_path / "pipeline-profile.json"
    profile_path.write_text(profile.model_dump_json(), encoding="utf-8")
    settings = Settings(
        jobs_dir=tmp_path / "jobs",
        offline=True,
        target_chunk_tokens=128,
        pyramid_plan_version=2,
        pyramid_context_profile_path=profile_path,
    )

    class ModeAwarePipelineClient(ValidatingClient):
        def chat(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> str:
            system = messages[0]["content"]
            if "Design a source-grounded synthesized outline" in system:
                sections = [
                    {
                        "section_id": f"theme_{index}",
                        "title": (
                            "Đại ý / Thông điệp & Bài học Cốt lõi"
                            if index == 4
                            else f"Theme {index}"
                        ),
                        "chapter_ids": [1],
                        "rationale": "Mapped to the supplied chapter.",
                    }
                    for index in range(1, 5)
                ]
                return json.dumps({"central_thesis": "A source-grounded thesis.", "sections": sections})
            if "FINISH_EDIT_V1" in system:
                payload = json.loads(messages[-1]["content"])
                assert payload["tone_profile"] == tone_profile
                return json.dumps({"unit_id": payload["unit_id"], "text": payload["text"]})
            if "QUALITY_CHECK" not in system and "Write one clear book-summary section" in system:
                sentence = (
                    "This chapter explains a central idea with evidence and examples, connecting each point "
                    "to the main argument and showing why the conclusion matters to readers."
                )
                repeats = 2 if mode is SummaryMode.QUICK_OVERVIEW else 10 if mode is SummaryMode.SYNTHESIZED_STRUCTURE else 5
                return " ".join([sentence] * repeats)
            return super().chat(messages, max_output_tokens=max_output_tokens)

    request = ProcessInput(
        job_id=f"phase3-pipeline-{mode.name.lower()}",
        file_path=str(source),
        mode=mode,
        category_hint=category,
    )
    client = ModeAwarePipelineClient()
    result = summarize_book(
        request,
        settings=settings,
        counter=Counter(),
        client=client,
    )

    assert result.status_code == StatusCode.SUCCESS_WITH_WARNING
    assert result.markdown and result.markdown.startswith("# Book Summary")
    job_id = f"phase3-pipeline-{mode.name.lower()}"
    job_dir = tmp_path / "jobs" / job_id
    assert result.final_path == job_dir / "pyramid/FINAL_SUMMARY.md"
    ledger_path = job_dir / "00_ACTIVE_LEDGER.md"
    ledger = StaticMemoryManager.read_frontmatter(ledger_path)
    assert ledger["current_seam"] == "FINISH_COMPLETE"

    ledger_before = ledger_path.read_bytes()
    progress_before = (job_dir / "03_PROGRESS_AND_STRIKES.md").read_bytes()
    calls_before = client.calls
    replay = summarize_book(request, settings=settings, counter=Counter(), client=client)
    assert replay.status_code == result.status_code
    assert replay.markdown == result.markdown
    assert ledger_path.read_bytes() == ledger_before
    assert (job_dir / "03_PROGRESS_AND_STRIKES.md").read_bytes() == progress_before
    assert client.calls == calls_before

