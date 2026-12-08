"""Needle-in-a-Haystack evaluation for adaptive pyramid context budgets."""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Protocol

from src.config.settings import DEFAULT_QWEN3_REVISION
from src.llm.pyramid_prompts import PyramidPromptBuilder
from src.models.schemas import (
    BookCategory,
    ModelContextProfile,
    RetentionCapacity,
    SummaryMode,
    TaskConstitution,
    TaskContextBudget,
)


class PromptTokenCounter(Protocol):
    def count_text(self, text: str) -> int: ...

    def count_messages(self, messages: list[dict[str, str]]) -> int: ...


class ChatClient(Protocol):
    def chat(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> str: ...


@dataclass(slots=True)
class ContextCase:
    case_id: str
    task: str
    case_type: str
    position_class: str
    target_input_tokens: int
    actual_input_tokens: int
    max_new_tokens: int
    endpoint_context_tokens: int
    expected: dict[str, str]
    needle_offsets: list[int]
    fan_in_count: int
    protected_reference_count: int
    requirement_count: int
    required_unit_count: int
    messages: list[dict[str, str]]


@dataclass(slots=True)
class ContextEvaluationResult:
    records: list[dict[str, object]]
    summary: list[dict[str, object]]
    profile: ModelContextProfile


def build_context_cases(
    counter: PromptTokenCounter,
    constitution: TaskConstitution,
    *,
    tasks: list[str],
    input_sizes: list[int],
    output_sizes: list[int],
    endpoint_context_tokens: int,
    seed: int = 42,
    replicas: int = 1,
    merge_fan_in_sizes: list[int] | None = None,
    protected_reference_counts: list[int] | None = None,
    requirement_counts: list[int] | None = None,
) -> list[ContextCase]:
    if replicas < 1:
        raise ValueError("replicas must be at least 1")
    if endpoint_context_tokens < 1:
        raise ValueError("endpoint context must be positive")
    task_names = {"extract", "merge", "compose"}
    if set(tasks) - task_names:
        raise ValueError("tasks must be extract, merge, or compose")
    fan_in_sizes = merge_fan_in_sizes or [1, 2, 4, 8]
    reference_counts = (
        protected_reference_counts
        if protected_reference_counts is not None
        else [0]
    )
    req_counts = (
        requirement_counts
        if requirement_counts is not None
        else [len(constitution.user_requirements)]
    )
    if any(value < 1 for value in fan_in_sizes):
        raise ValueError("merge fan-in sizes must be positive")
    if any(value < 0 for value in [*reference_counts, *req_counts]):
        raise ValueError("reference and requirement counts must be non-negative")
    cases: list[ContextCase] = []
    builder = PyramidPromptBuilder()
    for task in tasks:
        for target_input in input_sizes:
            for output_tokens in output_sizes:
                if target_input + output_tokens > endpoint_context_tokens:
                    raise ValueError(
                        f"input {target_input} + output {output_tokens} exceeds the endpoint context"
                    )
                for replica in range(replicas):
                    base_id = f"{task}-i{target_input}-o{output_tokens}-r{replica:02d}"
                    rng = random.Random(f"{seed}:{base_id}")
                    specifications = [
                        ("single", str(position), [position], 1)
                        for position in (10, 50, 90)
                    ]
                    specifications.extend(
                        [
                            ("multi", "10+50+90", [10, 50, 90], 3),
                            ("multi_hop", "10+90", [10, 90], 2),
                        ]
                    )

                    def add_case(
                        case_type: str,
                        position_class: str,
                        positions: list[int],
                        fan_in: int,
                        reference_count: int,
                        required_count: int,
                    ) -> None:
                        load_count = fan_in + reference_count + required_count
                        all_positions = [
                            positions[index] if index < len(positions) else round(100 * (index + 1) / (load_count + 1))
                            for index in range(load_count)
                        ]
                        generated_facts = {
                            f"FACT_{rng.randrange(100000, 999999)}": str(rng.randrange(100000, 999999))
                            for _ in range(load_count)
                        }
                        if case_type == "multi_hop":
                            values = list(generated_facts.values())
                            expected = {"PAIR": f"{values[0]}-{values[1]}"}
                            for key, value in list(generated_facts.items())[2:]:
                                expected[key] = value
                        else:
                            expected = generated_facts
                        needles = list(generated_facts.items())
                        requirements = [
                            {"id": f"REQ_{index + 1:02d}", "desc": f"Retain benchmark fact {list(generated_facts)[fan_in + reference_count + index]}"}
                            for index in range(required_count)
                        ]
                        test_constitution = constitution.model_copy(
                            update={"user_requirements": requirements}
                        )
                        source_refs = [
                            f"pyramid/L0_sources/table_eval_{index + 1:02d}.md"
                            for index in range(reference_count)
                        ]
                        payload, messages, actual_tokens, offsets = _fit_payload(
                            counter,
                            builder,
                            task,
                            test_constitution,
                            target_input,
                            needles,
                            all_positions,
                            case_type,
                            expected,
                            child_count=fan_in if task == "merge" else 1,
                            protected_source_refs=source_refs,
                        )
                        if actual_tokens > target_input:
                            raise ValueError("rendered benchmark prompt exceeded its requested input size")
                        if actual_tokens + output_tokens > endpoint_context_tokens:
                            raise ValueError("rendered benchmark request exceeds the endpoint context")
                        case_id = f"{base_id}-{case_type}-{position_class}-f{fan_in}-p{reference_count}-r{required_count}"
                        cases.append(
                            ContextCase(
                                case_id=case_id,
                                task=task,
                                case_type=case_type,
                                position_class=position_class,
                                target_input_tokens=target_input,
                                actual_input_tokens=actual_tokens,
                                max_new_tokens=output_tokens,
                                endpoint_context_tokens=endpoint_context_tokens,
                                expected=expected,
                                needle_offsets=offsets,
                                fan_in_count=fan_in if task == "merge" else 1,
                                protected_reference_count=reference_count,
                                requirement_count=required_count,
                                required_unit_count=load_count,
                                messages=messages,
                            )
                        )

                    for case_type, position_class, positions, needle_count in specifications:
                        add_case(
                            case_type,
                            position_class,
                            positions,
                            needle_count,
                            0,
                            len(constitution.user_requirements),
                        )
                    if task == "merge":
                        for fan_in in fan_in_sizes:
                            for reference_count in reference_counts:
                                for required_count in req_counts:
                                    if fan_in == 1 and reference_count == 0 and required_count == len(constitution.user_requirements):
                                        continue
                                    load_count = fan_in + reference_count + required_count
                                    positions = [
                                        max(1, min(99, round(100 * (index + 1) / (load_count + 1))))
                                        for index in range(load_count)
                                    ]
                                    add_case(
                                        "fan_in",
                                        f"{fan_in}+p{reference_count}+r{required_count}",
                                        positions,
                                        fan_in,
                                        reference_count,
                                        required_count,
                                    )
    return cases


def _fit_payload(
    counter: PromptTokenCounter,
    builder: PyramidPromptBuilder,
    task: str,
    constitution: TaskConstitution,
    target_input_tokens: int,
    needles: list[tuple[str, str]],
    positions: list[int],
    case_type: str,
    expected: dict[str, str],
    *,
    child_count: int = 1,
    protected_source_refs: list[str] | None = None,
) -> tuple[str, list[dict[str, str]], int, list[int]]:
    def render(filler_words: int) -> tuple[str, list[dict[str, str]], int, list[int]]:
        if task == "merge":
            children = _make_child_payloads(filler_words, needles, positions, child_count)
            payload = "\n\n".join(item["text"] for item in children)
        else:
            payload = _make_payload(filler_words, needles, positions)
        if task == "extract":
            messages = builder.build_extract(
                payload,
                "## Chunk Context Envelope\n- Evaluation source position is fixed.",
                constitution,
                protected_source_refs=protected_source_refs or (),
            )
        elif task == "merge":
            messages = builder.build_merge(
                children,
                constitution,
                protected_source_refs=protected_source_refs or (),
            )
        else:
            messages = builder.build_compose(
                "Evaluation target",
                [{"id": "L3_eval", "text": payload}],
                constitution,
                word_min=1,
                word_max=20,
                protected_source_refs=protected_source_refs or (),
            )
        messages[-1]["content"] += f"\n\n{_evaluation_instruction(case_type, expected)}"
        prompt_tokens = counter.count_messages(messages)
        offsets = [
            min(100, round(counter.count_text(payload[: payload.find(f"{key}={value}")]) * 100 / max(1, counter.count_text(payload))))
            for key, value in needles
        ]
        return payload, messages, prompt_tokens, offsets

    _, _, base_tokens, _ = render(0)
    if base_tokens > target_input_tokens:
        raise ValueError(
            f"{task} evaluation prompt template alone needs {base_tokens} tokens; target is {target_input_tokens}"
        )
    low, high = 0, max(16, target_input_tokens * 2)
    best = render(0)
    while low <= high:
        middle = (low + high) // 2
        candidate = render(middle)
        if candidate[2] <= target_input_tokens:
            best = candidate
            low = middle + 1
        else:
            high = middle - 1
    return best


def _make_child_payloads(
    filler_words: int,
    needles: list[tuple[str, str]],
    positions: list[int],
    child_count: int,
) -> list[dict[str, str]]:
    if child_count < 1:
        raise ValueError("merge evaluation requires at least one child summary")
    assigned: list[list[tuple[tuple[str, str], int]]] = [[] for _ in range(child_count)]
    for needle, position in zip(needles, positions, strict=True):
        scaled_position = max(0.0, min(99.999, position)) * child_count / 100
        child_index = min(child_count - 1, int(scaled_position))
        child_local_position = round((scaled_position - child_index) * 100)
        assigned[child_index].append((needle, child_local_position))
    base_filler, extra_filler = divmod(filler_words, child_count)
    children = []
    for index, items in enumerate(assigned):
        local_needles = [item[0] for item in items]
        local_positions = [item[1] for item in items]
        text = _make_payload(
            base_filler + (1 if index < extra_filler else 0),
            local_needles,
            local_positions,
        )
        children.append({"id": f"L1_eval_{index + 1:03d}", "text": text})
    return children


def _make_payload(
    filler_words: int,
    needles: list[tuple[str, str]],
    positions: list[int],
) -> str:
    filler = ("neutral background context ordinary detail " * (filler_words // 5 + 1)).split()[:filler_words]
    fragments: list[str] = []
    consumed = 0
    for (key, value), position in zip(needles, positions, strict=True):
        target_count = round(filler_words * position / 100)
        gap_count = max(0, target_count - consumed)
        fragments.append(" ".join(filler[consumed : consumed + gap_count]))
        fragments.append(f"Needle fact {key}={value}.")
        consumed += gap_count
    fragments.append(" ".join(filler[consumed:]))
    return " ".join(part for part in fragments if part).strip()


def _evaluation_instruction(case_type: str, expected: dict[str, str]) -> str:
    if case_type == "multi_hop":
        extra_facts = sorted(set(expected) - {"PAIR"})
        extra_instruction = f" Also return the exact values for keys: {', '.join(extra_facts)}." if extra_facts else ""
        question = f"Return JSON with key PAIR containing the two values joined by a hyphen.{extra_instruction}"
    else:
        question = f"Return JSON with exactly these fact keys: {', '.join(expected)} and their exact values."
    return "BENCHMARK QUESTION: " + question


def score_output(output: str, expected: dict[str, str], case_type: str) -> bool:
    del case_type

    def reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
        parsed: dict[str, object] = {}
        for key, value in pairs:
            if key in parsed:
                raise ValueError(f"duplicate JSON key: {key}")
            parsed[key] = value
        return parsed

    candidate = output.strip()
    if candidate.startswith("```"):
        opening, separator, remainder = candidate.partition("\n")
        if (
            separator
            and opening.strip().casefold() in {"```", "```json"}
            and remainder.rstrip().endswith("```")
        ):
            candidate = remainder.rstrip()[:-3].strip()
    try:
        parsed = json.loads(candidate, object_pairs_hook=reject_duplicate_keys)
    except (json.JSONDecodeError, ValueError):
        return False
    if not isinstance(parsed, dict):
        return False
    return set(parsed) == set(expected) and all(
        not isinstance(parsed[key], (dict, list, bool))
        and str(parsed[key]).strip() == value
        for key, value in expected.items()
    )


def _normalize(text: str) -> str:
    return "".join(character.casefold() for character in text if character.isalnum())


def summarize_results(records: list[dict[str, object]]) -> list[dict[str, object]]:
    buckets: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for record in records:
        key = (
            record.get("task"),
            record.get("target_input_tokens"),
            record.get("max_new_tokens"),
            record.get("case_type"),
            record.get("position_class"),
            record.get("fan_in_count"),
            record.get("protected_reference_count"),
            record.get("requirement_count"),
        )
        buckets[key].append(record)
    summary = []
    for key, items in sorted(buckets.items(), key=lambda item: tuple(str(value) for value in item[0])):
        measured = [item for item in items if isinstance(item.get("correct"), bool)]
        correct = sum(bool(item.get("correct")) for item in measured)
        summary.append(
            {
                "task": key[0],
                "target_input_tokens": key[1],
                "max_new_tokens": key[2],
                "case_type": key[3],
                "position_class": key[4],
                "fan_in_count": key[5],
                "protected_reference_count": key[6],
                "requirement_count": key[7],
                "correct": correct,
                "sample_count": len(items),
                "measured_count": len(measured),
                "accuracy": correct / len(measured) if measured else None,
            }
        )
    return summary


class ContextEvaluationRunner:
    def __init__(
        self,
        counter: PromptTokenCounter,
        client: ChatClient,
        *,
        endpoint_context_tokens: int = 8192,
        model_name: str = "Qwen/Qwen3-4B",
        model_revision: str = DEFAULT_QWEN3_REVISION,
        tokenizer_name: str = "Qwen/Qwen3-4B",
        tokenizer_revision: str = DEFAULT_QWEN3_REVISION,
        seed: int = 42,
    ) -> None:
        self.counter = counter
        self.client = client
        self.endpoint_context_tokens = endpoint_context_tokens
        self.model_name = model_name
        self.model_revision = model_revision
        self.tokenizer_name = tokenizer_name
        self.tokenizer_revision = tokenizer_revision
        self.seed = seed

    def run(self, cases: list[ContextCase], *, dry_run: bool = False) -> ContextEvaluationResult:
        records = []
        for case in cases:
            record: dict[str, object] = {
                "case_id": case.case_id,
                "node_id": case.case_id,
                "source_ids": ["synthetic-needle-fixture"],
                "task": case.task,
                "case_type": case.case_type,
                "position_class": case.position_class,
                "target_input_tokens": case.target_input_tokens,
                "actual_input_tokens": case.actual_input_tokens,
                "max_new_tokens": case.max_new_tokens,
                "endpoint_context_tokens": case.endpoint_context_tokens,
                "expected": case.expected,
                "needle_offsets": case.needle_offsets,
                "fan_in_count": case.fan_in_count,
                "protected_reference_count": case.protected_reference_count,
                "requirement_count": case.requirement_count,
                "required_unit_count": case.required_unit_count,
                "seed": self.seed,
                "model_name": self.model_name,
                "model_revision": self.model_revision,
                "tokenizer_name": self.tokenizer_name,
                "tokenizer_revision": self.tokenizer_revision,
                "prompt_sha256": hashlib.sha256(
                    json.dumps(case.messages, ensure_ascii=False, sort_keys=True).encode("utf-8")
                ).hexdigest(),
            }
            if case.actual_input_tokens > case.target_input_tokens or case.actual_input_tokens + case.max_new_tokens > case.endpoint_context_tokens:
                record.update({"correct": False, "error": "prompt exceeds endpoint budget", "model_output": None})
                records.append(record)
                continue
            if dry_run:
                record.update({"correct": None, "model_output": None, "status": "not_run"})
                records.append(record)
                continue
            started = time.perf_counter()
            try:
                generator = getattr(self.client, "chat_result", None)
                if callable(generator):
                    completion = generator(case.messages, max_output_tokens=case.max_new_tokens)
                    output = completion.text
                    finish_reason = completion.finish_reason
                else:
                    output = self.client.chat(case.messages, max_output_tokens=case.max_new_tokens)
                    finish_reason = None
                complete = finish_reason in {None, "stop"}
                record.update(
                    {
                        "correct": complete and score_output(output, case.expected, case.case_type),
                        "model_output": output,
                        "finish_reason": finish_reason,
                        "actual_output_tokens": self.counter.count_text(output),
                        "latency_seconds": time.perf_counter() - started,
                    }
                )
                if not complete:
                    record["error"] = f"incomplete model completion: {finish_reason}"
            except Exception as error:  # preserve failed cases in the denominator and report
                record.update(
                    {
                        "correct": False,
                        "model_output": None,
                        "finish_reason": None,
                        "error": f"{type(error).__name__}: {error}",
                        "latency_seconds": time.perf_counter() - started,
                    }
                )
            records.append(record)

        summary = summarize_results(records)
        observed_endpoints = [
            int(record["endpoint_context_tokens"])
            for record in records
            if record.get("endpoint_context_tokens") is not None
        ]
        endpoint_context = min(observed_endpoints, default=self.endpoint_context_tokens)
        profile = self._provisional_profile(records, endpoint_context)
        return ContextEvaluationResult(records=records, summary=summary, profile=profile)

    def _provisional_profile(
        self,
        records: list[dict[str, object]],
        endpoint_context_tokens: int,
    ) -> ModelContextProfile:
        task_budgets: dict[str, TaskContextBudget] = {}
        for task in ("extract", "merge", "compose"):
            task_records = [record for record in records if record.get("task") == task]
            if not task_records:
                continue
            max_output = max(int(record["max_new_tokens"]) for record in task_records)
            measured_caps = sorted(
                {
                    int(record["target_input_tokens"])
                    for record in task_records
                    if int(record["max_new_tokens"]) == max_output
                }
            )
            eligible = []
            for cap in measured_caps:
                at_cap = [
                    record
                    for record in task_records
                    if int(record["target_input_tokens"]) == cap and int(record["max_new_tokens"]) == max_output
                ]
                groups: dict[tuple[object, object], list[dict[str, object]]] = defaultdict(list)
                for record in at_cap:
                    groups[(record.get("case_type"), record.get("position_class"))].append(record)
                meets_threshold = bool(groups) and all(
                    sum(bool(record.get("correct")) for record in group) / len(group) >= 0.95
                    for group in groups.values()
                )
                if meets_threshold:
                    eligible.append(cap)
                else:
                    # The selected cap must be in the contiguous passing range
                    # from the smallest tested input size; do not jump over a
                    # failed band based on a noisy larger sample.
                    break
            max_input = max(eligible, default=min(int(record["target_input_tokens"]) for record in task_records))
            measured_records = [
                record for record in task_records if isinstance(record.get("correct"), bool)
            ]
            output_levels = sorted({int(record["max_new_tokens"]) for record in measured_records})
            retention_groups: dict[tuple[int, int, int, int, int, int], list[dict[str, object]]] = defaultdict(list)
            for record in measured_records:
                if task != "merge" or record.get("case_type") != "fan_in":
                    continue
                dimensions = (
                    record.get("fan_in_count"),
                    record.get("protected_reference_count"),
                    record.get("requirement_count"),
                )
                if any(not isinstance(value, int) for value in dimensions):
                    continue
                key = (
                    int(record["target_input_tokens"]),
                    int(record["max_new_tokens"]),
                    int(record.get("required_unit_count", 0)),
                    int(dimensions[0]),
                    int(dimensions[1]),
                    int(dimensions[2]),
                )
                retention_groups[key].append(record)
            retention_capacities = []
            for (
                input_tokens,
                output_tokens,
                required_units,
                fan_in,
                protected_references,
                requirements,
            ), samples in sorted(retention_groups.items()):
                recall = sum(bool(record["correct"]) for record in samples) / len(samples)
                if required_units > 0 and len(samples) >= 20 and recall >= 0.95:
                    retention_capacities.append(
                        RetentionCapacity(
                            max_input_tokens=input_tokens,
                            max_required_units=required_units,
                            output_tokens=output_tokens,
                            observed_recall=recall,
                            sample_count=len(samples),
                            max_fan_in=fan_in,
                            max_protected_references=protected_references,
                            max_requirements=requirements,
                        )
                    )
            task_budgets[task] = TaskContextBudget(
                max_input_tokens=max_input,
                max_new_tokens=max_output,
                output_token_levels=output_levels,
                retention_capacities=retention_capacities,
            )
        tokenizer = getattr(self.counter, "tokenizer", self.counter)
        template = getattr(tokenizer, "chat_template", None)
        known_hash = getattr(self.counter, "chat_template_sha256", None)
        template_hash = known_hash or hashlib.sha256(str(template or "unavailable-template").encode()).hexdigest()
        return ModelContextProfile(
            profile_id=f"needle-provisional-seed-{self.seed}",
            status="provisional",
            model_name=self.model_name,
            model_revision=self.model_revision,
            tokenizer_name=self.tokenizer_name,
            tokenizer_revision=self.tokenizer_revision,
            chat_template_sha256=str(template_hash),
            endpoint_context_tokens=endpoint_context_tokens,
            prompt_versions=PyramidPromptBuilder.PROMPT_VERSIONS,
            task_budgets=task_budgets,
            evaluation_run_id=f"needle-seed-{self.seed}",
        )
