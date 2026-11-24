import json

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
