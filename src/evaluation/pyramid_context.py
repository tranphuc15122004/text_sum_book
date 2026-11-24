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
) -> list[ContextCase]:
    if replicas < 1:
        raise ValueError("replicas must be at least 1")
    if endpoint_context_tokens < 1:
        raise ValueError("endpoint context must be positive")
    task_names = {"extract", "merge", "compose"}
    if set(tasks) - task_names:
        raise ValueError("tasks must be extract, merge, or compose")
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
                    for case_type, position_class, positions, needle_count in specifications:
                        generated_facts = {
                            f"FACT_{rng.randrange(100000, 999999)}": str(rng.randrange(100000, 999999))
                            for _ in range(needle_count)
                        }
                        if case_type == "multi_hop":
                            values = list(generated_facts.values())
                            expected = {"PAIR": f"{values[0]}-{values[1]}"}
                            needles = list(generated_facts.items())
                        else:
                            expected = generated_facts
                            needles = list(expected.items())
                        payload, messages, actual_tokens, offsets = _fit_payload(
                            counter,
                            builder,
                            task,
                            constitution,
                            target_input,
                            needles,
                            positions,
                            case_type,
                            expected,
                        )
                        if actual_tokens > target_input:
                            raise ValueError("rendered benchmark prompt exceeded its requested input size")
                        if actual_tokens + output_tokens > endpoint_context_tokens:
                            raise ValueError("rendered benchmark request exceeds the endpoint context")
                        case_id = f"{base_id}-{case_type}-{position_class}"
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
                                messages=messages,
                            )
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
) -> tuple[str, list[dict[str, str]], int, list[int]]:
    def render(filler_words: int) -> tuple[str, list[dict[str, str]], int, list[int]]:
        payload = _make_payload(filler_words, needles, positions)
        if task == "extract":
            messages = builder.build_extract(
                payload,
                "## Chunk Context Envelope\n- Evaluation source position is fixed.",
                constitution,
            )
        elif task == "merge":
            messages = builder.build_merge(
                [{"id": "L1_eval", "text": payload}],
                constitution,
            )
        else:
            messages = builder.build_compose(
                "Evaluation target",
                [{"id": "L3_eval", "text": payload}],
                constitution,
                word_min=1,
                word_max=20,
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
        question = "Return JSON with key PAIR containing the two values joined by a hyphen."
    else:
        question = f"Return JSON with exactly these fact keys: {', '.join(expected)} and their exact values."
    return "BENCHMARK QUESTION: " + question


def score_output(output: str, expected: dict[str, str], case_type: str) -> bool:
    try:
        parsed = json.loads(output.strip())
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, dict):
        normalized = {str(key).casefold(): str(value).strip() for key, value in parsed.items()}
        expected_keys = {key.casefold() for key in expected}
        return set(normalized) == expected_keys and all(
            normalized.get(key.casefold()) == value for key, value in expected.items()
        )
    normalized_output = _normalize(output)
    if case_type == "multi_hop":
        return _normalize(next(iter(expected.values()))) in normalized_output
    return all(_normalize(key) in normalized_output and _normalize(value) in normalized_output for key, value in expected.items())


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
                output = self.client.chat(case.messages, max_output_tokens=case.max_new_tokens)
                record.update(
                    {
                        "correct": score_output(output, case.expected, case.case_type),
                        "model_output": output,
                        "latency_seconds": time.perf_counter() - started,
                    }
                )
            except Exception as error:  # preserve failed cases in the denominator and report
                record.update(
                    {
                        "correct": False,
                        "model_output": None,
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
            task_budgets[task] = TaskContextBudget(
                max_input_tokens=max_input,
                max_new_tokens=max_output,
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
