"""Exercise the Phase 1 adaptive handoff with over 100 chunks in one chapter."""

import argparse
from collections import Counter
import json
from pathlib import Path

from run import DATA
from src.config.settings import Settings
from src.llm.token_budget import HuggingFaceTokenCounter
from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import BookCategory, ProcessInput, SummaryMode
from src.phase1_process.orchestrator import process_document
from src.phase2_summary.handoff import load_process_handoff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('profile', type=Path)
    parser.add_argument('jobs', type=Path)
    parser.add_argument('result', type=Path)
    args = parser.parse_args()
    settings = Settings(jobs_dir=args.jobs.resolve(), offline=True, local_files_only=True, pyramid_plan_version=2,
                        target_chunk_tokens=104, pyramid_context_profile_path=args.profile.resolve(),
                        max_output_tokens=1100)
    counter = HuggingFaceTokenCounter.from_settings(settings)
    req = ProcessInput(job_id='planner-long', mode=SummaryMode.SYNTHESIZED_STRUCTURE,
                       category_hint=BookCategory.MATH_TECHNICAL,
                       file_path=str(DATA/'source/technical-falcon.md'), user_prompt='up to 310 words')
    result = process_document(req, settings=settings, token_counter=counter)
    if not result.success:
        raise RuntimeError(result.error_message)
    ledger = StaticMemoryManager.read_frontmatter(result.job_dir/'00_ACTIVE_LEDGER.md')
    handoff = load_process_handoff(result.job_dir, ledger)
    plan = handoff.plan
    chapters = [(c.chapter_id, c.title, len(c.chunk_ids)) for c in handoff.manifest.chapters]
    if [c for chapter in handoff.manifest.chapters for c in chapter.chunk_ids] != plan.source_chunk_ids:
        raise RuntimeError('source coverage or order mismatch')
    if max(row[2] for row in chapters) < 100:
        raise RuntimeError('the stress fixture produced fewer than 100 chunks in a chapter')
    merges = [n for n in plan.nodes if n.operation=='merge']
    context = plan.profile.endpoint_context_tokens
    stats = dict(chapters=chapters, node_operations=Counter(n.operation for n in plan.nodes),
                 max_intermediate_levels=plan.max_intermediate_levels,
                 planned_merge_fan_in=sorted({len(n.child_ids) for n in merges}),
                 target_chunk_tokens=settings.target_chunk_tokens, endpoint_context_tokens=context,
                 nodes_over_endpoint=sum(n.estimated_input_tokens+n.reserved_output_tokens>context for n in plan.nodes),
                 nodes_over_task_input_cap=sum(n.input_cap is not None and n.estimated_input_tokens>n.input_cap for n in plan.nodes),
                 seam=ledger['current_seam'], model_inference_calls=0,
                 merge_nodes=[dict(id=n.node_id, fan_in=len(n.child_ids), estimated_prompt_tokens=n.estimated_input_tokens,
                                   reserved_output_tokens=n.reserved_output_tokens, input_cap=n.input_cap,
                                   retention_decision=n.retention_decision) for n in merges])
    args.result.write_text(json.dumps(stats,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(stats,ensure_ascii=False))


if __name__ == '__main__':
    main()
