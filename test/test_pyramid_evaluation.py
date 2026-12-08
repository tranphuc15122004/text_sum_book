import json
from types import SimpleNamespace

from src.evaluation.pyramid_context import (
    ContextEvaluationRunner,
    build_context_cases,
    score_output,
    summarize_results,
)
from src.models.schemas import BookCategory, SummaryMode, TaskConstitution


class WhitespaceCounter:
    def count_text(self, text):
        return len(text.split())

    def count_messages(self, messages):
        return self.count_text(" ".join(message["content"] for message in messages))


def _constitution():
    return TaskConstitution(
        mode=SummaryMode.QUICK_OVERVIEW,
        detected_category=BookCategory.GENERAL_FICTION,
        tone_profile="narrative_engaging",
        target_word_min=200,
        target_word_max=450,
        per_section_word_min=45,
        per_section_word_max=120,
        must_preserve_formulas=False,
        must_preserve_tables=True,
        pyramid_plan={"use_l2_chapters": False, "use_l3_clusters": False, "route_description": "test"},
    )


def test_context_cases_place_unique_needles_and_stay_within_endpoint_budget():
    cases = build_context_cases(
        WhitespaceCounter(),
        _constitution(),
        tasks=["extract"],
        input_sizes=[512],
        output_sizes=[128],
        endpoint_context_tokens=768,
        seed=17,
        replicas=1,
    )

    assert {case.case_type for case in cases} == {"single", "multi", "multi_hop"}
    assert all(case.actual_input_tokens <= 512 for case in cases)
    assert all(case.actual_input_tokens + case.max_new_tokens <= 768 for case in cases)
    single_cases = [case for case in cases if case.case_type == "single"]
    assert {case.position_class for case in single_cases} == {"10", "50", "90"}
    assert all(case.needle_offsets[0] in range(0, 101) for case in single_cases)


def test_merge_context_cases_measure_fan_in_references_and_requirements_together():
    case = build_context_cases(
        WhitespaceCounter(),
        _constitution(),
        tasks=["merge"],
        input_sizes=[512],
        output_sizes=[128],
        endpoint_context_tokens=768,
        seed=17,
        replicas=1,
        merge_fan_in_sizes=[4],
        protected_reference_counts=[1],
        requirement_counts=[2],
    )[-1]

    assert case.fan_in_count == 4
    assert case.protected_reference_count == 1
    assert case.requirement_count == 2
    assert case.required_unit_count == 7
    assert case.messages[-1]["content"].count("### L1_eval_") == 4
    assert "pyramid/L0_sources/table_eval_01.md" in case.messages[-1]["content"]
    assert "REQ_01" in case.messages[-1]["content"]
    assert len(case.needle_offsets) == case.required_unit_count


def test_exact_match_scoring_requires_all_values_for_multi_needle_cases():
    case = build_context_cases(
        WhitespaceCounter(),
        _constitution(),
        tasks=["merge"],
        input_sizes=[512],
        output_sizes=[128],
        endpoint_context_tokens=768,
        seed=17,
        replicas=1,
    )[3]

    complete = json.dumps(case.expected, sort_keys=True)
    incomplete = json.dumps({next(iter(case.expected)): next(iter(case.expected.values()))})
    extra = json.dumps({**case.expected, "UNSUPPORTED": "hallucinated"}, sort_keys=True)
    assert score_output(complete, case.expected, case.case_type) is True
    assert score_output(incomplete, case.expected, case.case_type) is False
    assert score_output(extra, case.expected, case.case_type) is False


def test_single_needle_score_rejects_values_that_only_match_as_substrings():
    assert score_output("FACT_1=1234", {"FACT_1": "123"}, "single") is False


def test_needle_score_requires_exact_keys_and_rejects_duplicate_json_keys():
    expected = {"FACT_1": "123"}
    assert score_output('{"fact_1":"123"}', expected, "single") is False
    assert score_output('{"FACT_1":"123","FACT_1":"123"}', expected, "single") is False
    assert score_output('```json\n{"FACT_1":"123"}\n```', expected, "single") is True


def test_runner_records_finish_reason_and_marks_truncated_completion_incorrect():
    counter = WhitespaceCounter()
    case = build_context_cases(
        counter,
        _constitution(),
        tasks=["merge"],
        input_sizes=[512],
        output_sizes=[128],
        endpoint_context_tokens=768,
        seed=19,
        replicas=1,
    )[0]

    class TruncatedClient:
        def chat_result(self, messages, *, max_output_tokens):
            return SimpleNamespace(text=json.dumps(case.expected), finish_reason="length")

        def chat(self, messages, *, max_output_tokens):
            return self.chat_result(messages, max_output_tokens=max_output_tokens).text

    result = ContextEvaluationRunner(counter, TruncatedClient()).run([case])

    assert result.records[0]["finish_reason"] == "length"
    assert result.records[0]["correct"] is False


def test_runner_records_denominators_and_exports_only_provisional_profile():
    counter = WhitespaceCounter()
    cases = build_context_cases(
        counter,
        _constitution(),
        tasks=["compose"],
        input_sizes=[512],
        output_sizes=[128],
        endpoint_context_tokens=768,
        seed=3,
        replicas=1,
    )[:2]

    class Client:
        def chat(self, messages, *, max_output_tokens):
            return json.dumps(cases.pop(0).expected)

    # Responses above are deterministic; each completed group retains its sample denominator.
    original_cases = build_context_cases(
        counter,
        _constitution(),
        tasks=["compose"],
        input_sizes=[512],
        output_sizes=[128],
        endpoint_context_tokens=768,
        seed=3,
        replicas=1,
    )[:2]
    result = ContextEvaluationRunner(counter, Client()).run(original_cases)
    summary = summarize_results(result.records)

    assert len(result.records) == 2
    assert all(row["sample_count"] == 1 for row in summary)
    assert result.profile.status == "provisional"
    assert result.profile.task_budgets["compose"].max_new_tokens == 128
    assert result.profile.endpoint_context_tokens == 768
    assert result.records[0]["required_unit_count"] == original_cases[0].required_unit_count


def test_dry_run_reports_unmeasured_accuracy_instead_of_zero():
    counter = WhitespaceCounter()
    cases = build_context_cases(
        counter,
        _constitution(),
        tasks=["extract"],
        input_sizes=[512],
        output_sizes=[128],
        endpoint_context_tokens=768,
        seed=8,
        replicas=1,
    )[:1]

    class Client:
        def chat(self, messages, *, max_output_tokens):
            raise AssertionError("dry-run must not call the model")

    result = ContextEvaluationRunner(counter, Client()).run(cases, dry_run=True)

    assert result.records[0]["status"] == "not_run"
    assert result.summary[0]["sample_count"] == 1
    assert result.summary[0]["measured_count"] == 0
    assert result.summary[0]["accuracy"] is None
    assert result.profile.task_budgets["extract"].retention_capacities == []


def test_profile_records_only_retention_capacities_with_twenty_passing_samples():
    runner = ContextEvaluationRunner(WhitespaceCounter(), client=object())
    records = [
        {
            "task": "merge",
            "target_input_tokens": 512,
            "max_new_tokens": 256,
            "required_unit_count": 3,
            "fan_in_count": 2,
            "protected_reference_count": 0,
            "requirement_count": 1,
            "case_type": "fan_in",
            "position_class": "10+50+90",
            "correct": True,
        }
        for _ in range(20)
    ]

    profile = runner._provisional_profile(records, endpoint_context_tokens=1024)

    budget = profile.task_budgets["merge"]
    assert budget.output_token_levels == [256]
    assert len(budget.retention_capacities) == 1
    assert budget.retention_capacities[0].max_required_units == 3
    assert budget.retention_capacities[0].max_fan_in == 2
    assert budget.retention_capacities[0].max_requirements == 1
    assert budget.retention_capacities[0].sample_count == 20
    assert profile.status == "provisional"


def test_profile_does_not_pool_samples_from_different_merge_load_shapes():
    runner = ContextEvaluationRunner(WhitespaceCounter(), client=object())
    records = []
    for fan_in, reference_count, requirement_count in ((2, 1, 0), (1, 0, 2)):
        for _ in range(10):
            records.append(
                {
                    "task": "merge",
                    "target_input_tokens": 512,
                    "max_new_tokens": 256,
                    "required_unit_count": fan_in + reference_count + requirement_count,
                    "fan_in_count": fan_in,
                    "protected_reference_count": reference_count,
                    "requirement_count": requirement_count,
                    "case_type": "fan_in",
                    "position_class": f"{fan_in}+p{reference_count}+r{requirement_count}",
                    "correct": True,
                }
            )

    profile = runner._provisional_profile(records, endpoint_context_tokens=1024)

    assert profile.task_budgets["merge"].retention_capacities == []


def test_provisional_profile_does_not_jump_over_a_failed_context_cap():
    runner = ContextEvaluationRunner(WhitespaceCounter(), client=object())
    records = []
    for cap, correct in ((512, True), (640, False), (768, True)):
        for case_type, position_class in (
            ("single", "10"),
            ("single", "50"),
            ("single", "90"),
            ("multi", "10+50+90"),
            ("multi_hop", "10+90"),
        ):
            records.append(
                {
                    "task": "extract",
                    "target_input_tokens": cap,
                    "max_new_tokens": 128,
                    "case_type": case_type,
                    "position_class": position_class,
                    "correct": correct,
                }
            )

    profile = runner._provisional_profile(records, endpoint_context_tokens=1024)

    assert profile.task_budgets["extract"].max_input_tokens == 512
