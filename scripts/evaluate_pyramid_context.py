#!/usr/bin/env python3
"""Run repeatable context-retrieval checks against the configured vLLM endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config.settings import DEFAULT_QWEN3_REVISION, Settings
from src.evaluation.pyramid_context import ContextEvaluationRunner, build_context_cases
from src.llm.token_budget import HuggingFaceTokenCounter
from src.llm.vllm_client import SharedVLLMClient
from src.models.schemas import AdaptivePyramidPlan, BookCategory, SummaryMode, TaskConstitution


class DryRunClient:
    def chat(self, messages, *, max_output_tokens):  # pragma: no cover - dry-run never calls the client
        raise RuntimeError("dry-run must not call the model endpoint")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument("--revision", default=DEFAULT_QWEN3_REVISION)
    parser.add_argument("--tokenizer", default="Qwen/Qwen3-4B")
    parser.add_argument("--tokenizer-revision", default=DEFAULT_QWEN3_REVISION)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument("--endpoint-context", type=int, default=8192)
    parser.add_argument("--input-sizes", default="1024,2048,4096,6144")
    parser.add_argument("--output-sizes", default="256,512")
    parser.add_argument("--tasks", default="extract,merge,compose")
    parser.add_argument("--merge-fan-in-sizes", default="1,2,4,8")
    parser.add_argument("--protected-reference-counts", default="0,1")
    parser.add_argument("--requirement-counts", default="0,1")
    parser.add_argument("--replicas", type=int, default=1)
    parser.add_argument("--confirm", action="store_true", help="run at least 20 independent cases per cell")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--profile-output", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="render/count prompts without calling vLLM")
    parser.add_argument("--local-files-only", action="store_true")
    return parser


def _csv_ints(value: str, label: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{label} must be a comma-separated integer list") from error
    if not result or any(item < 1 for item in result):
        raise argparse.ArgumentTypeError(f"{label} values must be positive")
    return result


def _csv_nonnegative_ints(value: str, label: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"{label} must be a comma-separated integer list") from error
    if not result or any(item < 0 for item in result):
        raise argparse.ArgumentTypeError(f"{label} values must be non-negative")
    return result


def main() -> int:
    args = _parser().parse_args()
    input_sizes = _csv_ints(args.input_sizes, "input-sizes")
    output_sizes = _csv_ints(args.output_sizes, "output-sizes")
    merge_fan_in_sizes = _csv_ints(args.merge_fan_in_sizes, "merge-fan-in-sizes")
    protected_reference_counts = _csv_nonnegative_ints(
        args.protected_reference_counts,
        "protected-reference-counts",
    )
    requirement_counts = _csv_nonnegative_ints(args.requirement_counts, "requirement-counts")
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]
    max_output = max(output_sizes)
    settings = Settings(
        model_name=args.model,
        model_revision=args.revision,
        tokenizer_name=args.tokenizer,
        tokenizer_revision=args.tokenizer_revision,
        local_files_only=args.local_files_only,
        vllm_base_url=args.base_url,
        vllm_api_key=args.api_key,
        vllm_timeout_seconds=args.timeout,
        vllm_max_retries=args.max_retries,
        max_model_len=args.endpoint_context,
        max_output_tokens=max_output,
    )
    counter = HuggingFaceTokenCounter.from_settings(settings)
    client = (
        DryRunClient()
        if args.dry_run
        else SharedVLLMClient(
            args.base_url,
            args.model,
            model_revision=args.revision,
            api_key=args.api_key,
            timeout_seconds=args.timeout,
            max_retries=args.max_retries,
        )
    )
    constitution = TaskConstitution(
        mode=SummaryMode.QUICK_OVERVIEW,
        detected_category=BookCategory.GENERAL_FICTION,
        tone_profile="narrative_engaging",
        target_word_min=200,
        target_word_max=450,
        per_section_word_min=45,
        per_section_word_max=120,
        must_preserve_formulas=False,
        must_preserve_tables=True,
        pyramid_plan=AdaptivePyramidPlan(
            use_l2_chapters=False,
            use_l3_clusters=False,
            route_description="context evaluation",
        ),
    )
    cases = build_context_cases(
        counter,
        constitution,
        tasks=tasks,
        input_sizes=input_sizes,
        output_sizes=output_sizes,
        endpoint_context_tokens=args.endpoint_context,
        seed=args.seed,
        replicas=max(args.replicas, 20) if args.confirm else args.replicas,
        merge_fan_in_sizes=merge_fan_in_sizes,
        protected_reference_counts=protected_reference_counts,
        requirement_counts=requirement_counts,
    )
    result = ContextEvaluationRunner(
        counter,
        client,
        endpoint_context_tokens=args.endpoint_context,
        model_name=args.model,
        model_revision=args.revision,
        tokenizer_name=args.tokenizer,
        tokenizer_revision=args.tokenizer_revision,
        seed=args.seed,
    ).run(cases, dry_run=args.dry_run)

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.output_jsonl.open("w", encoding="utf-8") as stream:
        for record in result.records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    summary_path = args.output_jsonl.with_suffix(args.output_jsonl.suffix + ".summary.json")
    summary_path.write_text(
        json.dumps(
            {
                "model": args.model,
                "revision": args.revision,
                "tokenizer": args.tokenizer,
                "tokenizer_revision": args.tokenizer_revision,
                "chat_template_sha256": result.profile.chat_template_sha256,
                "prompt_versions": result.profile.prompt_versions,
                "evaluation_run_id": result.profile.evaluation_run_id,
                "endpoint_context_tokens": args.endpoint_context,
                "seed": args.seed,
                "case_count": len(result.records),
                "dry_run": args.dry_run,
                "groups": result.summary,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if args.profile_output:
        args.profile_output.parent.mkdir(parents=True, exist_ok=True)
        args.profile_output.write_text(result.profile.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(result.records)} cases to {args.output_jsonl}")
    print(f"Wrote group summary to {summary_path}")
    if args.profile_output:
        print(f"Wrote provisional-only profile to {args.profile_output}")
    if args.dry_run:
        print("Dry run only: no model quality scores were measured.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
