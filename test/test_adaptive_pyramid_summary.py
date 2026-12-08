import json
from types import SimpleNamespace
import pytest

from src.models.schemas import (
    BookCategory,
    L0Chunk,
    L0ChunkMeta,
    ModelContextProfile,
    PyramidNodePlan,
    PyramidPlan,
    RetentionCapacity,
    TaskConstitution,
    TaskContextBudget,
    SummaryMode,
)
from src.llm.vllm_client import ChatResult
from src.memory.static_memory import StaticMemoryManager
from src.phase2_summary.pyramid_executor import PyramidExecutor, SummaryExecutionError
from src.phase2_summary.quality import SummaryQualityController, _Evidence, _SectionResponse


class WhitespaceCounter:
    def count_text(self, text: str) -> int:
        return len(text.split())

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        return self.count_text(" ".join(message["content"] for message in messages))


class ExpandingChildClient:
    def __init__(self):
        self.calls: list[tuple[list[dict[str, str]], int]] = []

    def chat(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> str:
        self.calls.append((messages, max_output_tokens))
        system = messages[0]["content"]
        if "Merge adjacent summaries" in system:
            return "merged " * 25
        if "supplied book text" in system:
            return "evidence " * 70
        return "composed section with grounded facts."


def _checker_claims(payload):
    source = next(
        item
        for item in payload["evidence"]
        if item["kind"] in {"source_chunk", "preserved_source"} and item["text"].strip()
    )
    quote = source["text"].strip()[:80]
    return [
        {
            "draft_unit_id": unit["unit_id"],
            "claim": unit["text"],
            "status": "supported",
            "evidence": [{"source_ref": source["source_path"], "quote": quote}],
        }
        for unit in payload.get("review_units", [])
    ]


def _checker_reviewed_units(payload):
    return [
        {
            "unit_id": unit["unit_id"],
            "draft_quote": unit["text"],
            "contains_factual_claims": True,
        }
        for unit in payload.get("review_units", [])
    ]


def _fixture(tmp_path, *, chunk_count: int = 4):
    profile = ModelContextProfile(
        profile_id="summary-test-profile",
        status="provisional",
        model_name="test-model",
        model_revision="model-rev",
        tokenizer_name="test-tokenizer",
        tokenizer_revision="tokenizer-rev",
        chat_template_sha256="b" * 64,
        endpoint_context_tokens=1024,
        prompt_versions={
            "extract": "extract_v1",
            "merge": "merge_v2",
            "compose": "compose_v3",
            "outline": "outline_v2",
        },
        task_budgets={
            "extract": TaskContextBudget(max_input_tokens=300, max_new_tokens=80),
            "merge": TaskContextBudget(max_input_tokens=200, max_new_tokens=80),
            "compose": TaskContextBudget(max_input_tokens=240, max_new_tokens=80),
        },
    )
    chunks = {}
    nodes = []
    extract_ids = []
    for index in range(chunk_count):
        chunk_id = f"L0_chunk_{index + 1:04d}"
        chunks[chunk_id] = L0Chunk(
            metadata=L0ChunkMeta(
                node_id=chunk_id,
                chapter_id=1,
                chapter_title="Chapter One",
                chunk_index_in_chapter=index + 1,
                total_chunks_in_chapter=chunk_count,
                file_rel_path=f"pyramid/L0_chunks/{chunk_id}.md",
                word_count=5,
                body_token_count=5,
                l1_prompt_token_count=60,
                protected_source_refs=["pyramid/L0_sources/table_0001.md"],
                deferred_source_refs=["pyramid/L0_sources/table_0001.md"],
                has_math=False,
                has_table=True,
            ),
            content=f"source facts for chunk {index + 1}",
            context_envelope="## Chunk Context Envelope\n- Source position is known.",
        )
        node_id = f"L1_{chunk_id}"
        extract_ids.append(node_id)
        nodes.append(
            PyramidNodePlan(
                node_id=node_id,
                operation="extract",
                prompt_version="extract_v1",
                source_chunk_ids=[chunk_id],
                chapter_ids=[1],
                protected_source_refs=["pyramid/L0_sources/table_0001.md"],
                deferred_source_refs=["pyramid/L0_sources/table_0001.md"],
                input_cap=300,
                estimated_input_tokens=60,
                reserved_output_tokens=80,
                estimated_output_tokens=20,
            )
        )
    nodes.append(
        PyramidNodePlan(
            node_id="L4_chapter_01",
            operation="compose",
            prompt_version="compose_v3",
            child_ids=extract_ids,
            source_chunk_ids=list(chunks),
            chapter_ids=[1],
            protected_source_refs=["pyramid/L0_sources/table_0001.md"],
            deferred_source_refs=["pyramid/L0_sources/table_0001.md"],
            input_cap=240,
            estimated_input_tokens=160,
            reserved_output_tokens=80,
            estimated_output_tokens=80,
            section_id="chapter_01",
            section_title="Chapter One",
            word_min=10,
            word_max=40,
        )
    )
    plan = PyramidPlan(
        mode=SummaryMode.BOOK_STRUCTURE,
        profile=profile,
        profile_fingerprint=profile.fingerprint(),
        source_chunk_ids=list(chunks),
        nodes=nodes,
        output_node_ids=["L4_chapter_01"],
    )
    constitution = TaskConstitution(
        mode=SummaryMode.BOOK_STRUCTURE,
        detected_category=BookCategory.POLITICAL,
        tone_profile="formal_objective",
        target_word_min=10,
        target_word_max=40,
        per_section_word_min=10,
        per_section_word_max=40,
        must_preserve_formulas=False,
        must_preserve_tables=True,
        pyramid_plan={"use_l2_chapters": True, "use_l3_clusters": False, "route_description": "v2"},
    )
    return profile, plan, chunks, constitution


def test_executor_replans_only_overflowing_branch_and_keeps_deferred_sources(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)
    client = ExpandingChildClient()

    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "summary",
    )

    assert result.execution_plan.revision > 1
    assert sum(node.operation == "merge" for node in result.execution_plan.nodes) == 2
    assert len(client.calls) == 7
    assert "Chapter One" in result.final_text
    merge_nodes = [node for node in result.execution_plan.nodes if node.operation == "merge"]
    assert all("pyramid/L0_sources/table_0001.md" in node.deferred_source_refs for node in merge_nodes)
    result_metadata = result.metadata_by_node["L4_chapter_01"]
    assert result_metadata["deferred_source_refs"] == ["pyramid/L0_sources/table_0001.md"]
    assert result_metadata["verified_source_refs"] == []


def test_executor_replans_until_a_long_branch_fits_without_a_fixed_depth_limit(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=128)
    client = ExpandingChildClient()

    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "deep-summary",
    )

    assert result.execution_plan.max_intermediate_levels > 2
    assert result.metadata_by_node["L4_chapter_01"]["source_chunk_ids"] == list(chunks)
    assert "Chapter One" in result.final_text


def test_executor_fails_when_one_child_cannot_fit_any_merge_request(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)

    class OversizedChildClient(ExpandingChildClient):
        def chat(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            if "supplied book text" in messages[0]["content"]:
                return "evidence " * 300
            return "This should never be composed."

    with pytest.raises(SummaryExecutionError, match="alone cannot fit a merge request"):
        PyramidExecutor(WhitespaceCounter(), OversizedChildClient()).execute(
            plan,
            chunks=chunks,
            constitution=constitution,
            output_dir=tmp_path / "unreducible-summary",
        )


def test_executor_handles_one_hundred_l1_nodes_and_keeps_short_chapter_direct(tmp_path):
    profile, _, _, constitution = _fixture(tmp_path, chunk_count=1)
    chunks = {}
    nodes = []
    long_child_ids = []
    source_chunk_ids = []

    def make_chunk(chunk_id, chapter_id):
        return L0Chunk(
            metadata=L0ChunkMeta(
                node_id=chunk_id,
                chapter_id=chapter_id,
                chapter_title="Long chapter" if chapter_id == 1 else "Short chapter",
                chunk_index_in_chapter=int(chunk_id[-3:]),
                total_chunks_in_chapter=100 if chapter_id == 1 else 1,
                file_rel_path=f"pyramid/L0_chunks/{chunk_id}.md",
                word_count=5,
                body_token_count=5,
                l1_prompt_token_count=60,
                protected_source_refs=[],
                deferred_source_refs=[],
                has_math=False,
                has_table=False,
            ),
            content=f"Source facts for {chunk_id}.",
            context_envelope="## Chunk Context Envelope\n- Source position is fixed.",
        )

    for index in range(1, 101):
        chunk_id = f"long_{index:03d}"
        source_chunk_ids.append(chunk_id)
        chunks[chunk_id] = make_chunk(chunk_id, chapter_id=1)
        node_id = f"L1_{chunk_id}"
        long_child_ids.append(node_id)
        nodes.append(
            PyramidNodePlan(
                node_id=node_id,
                operation="extract",
                prompt_version="extract_v1",
                source_chunk_ids=[chunk_id],
                chapter_ids=[1],
                input_cap=300,
                estimated_input_tokens=60,
                reserved_output_tokens=80,
                estimated_output_tokens=20,
            )
        )

    short_chunk_id = "short_001"
    chunks[short_chunk_id] = make_chunk(short_chunk_id, chapter_id=2)
    source_chunk_ids.append(short_chunk_id)
    nodes.append(
        PyramidNodePlan(
            node_id="L1_short_001",
            operation="extract",
            prompt_version="extract_v1",
            source_chunk_ids=[short_chunk_id],
            chapter_ids=[2],
            input_cap=300,
            estimated_input_tokens=60,
            reserved_output_tokens=80,
            estimated_output_tokens=20,
        )
    )
    nodes.extend(
        [
            PyramidNodePlan(
                node_id="L4_long_chapter",
                operation="compose",
                prompt_version="compose_v3",
                child_ids=long_child_ids,
                source_chunk_ids=source_chunk_ids[:-1],
                chapter_ids=[1],
                input_cap=160,
                estimated_input_tokens=100,
                reserved_output_tokens=80,
                estimated_output_tokens=80,
                section_id="chapter_01",
                section_title="Long chapter",
                word_min=1,
                word_max=200,
            ),
            PyramidNodePlan(
                node_id="L4_short_chapter",
                operation="compose",
                prompt_version="compose_v3",
                child_ids=["L1_short_001"],
                source_chunk_ids=[short_chunk_id],
                chapter_ids=[2],
                input_cap=160,
                estimated_input_tokens=30,
                reserved_output_tokens=80,
                estimated_output_tokens=80,
                section_id="chapter_02",
                section_title="Short chapter",
                word_min=1,
                word_max=100,
            ),
        ]
    )
    plan = PyramidPlan(
        mode=SummaryMode.BOOK_STRUCTURE,
        profile=profile,
        profile_fingerprint=profile.fingerprint(),
        source_chunk_ids=source_chunk_ids,
        nodes=nodes,
        output_node_ids=["L4_long_chapter", "L4_short_chapter"],
    )
    constitution = constitution.model_copy(
        update={"target_word_min": 1, "target_word_max": 300, "per_section_word_min": 1, "per_section_word_max": 200}
    )

    class SizeSensitiveClient(ExpandingChildClient):
        def chat(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            system = messages[0]["content"]
            if "Merge adjacent summaries" in system:
                return "merged information " * 20
            if "supplied book text" in system:
                chunk_id = next(item for item in chunks if item in messages[-1]["content"])
                return (f"{chunk_id} " * (2 if int(chunk_id[-3:]) % 3 else 18)).strip()
            return "Chapter summary grounded in its source."

    result = PyramidExecutor(WhitespaceCounter(), SizeSensitiveClient()).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "hundred-node-summary",
    )

    long_merges = [
        node for node in result.execution_plan.nodes
        if node.operation == "merge" and node.chapter_ids == [1]
    ]
    assert result.execution_plan.max_intermediate_levels > 2
    assert long_merges
    assert len({len(node.child_ids) for node in long_merges}) > 1
    assert result.metadata_by_node["L4_long_chapter"]["source_chunk_ids"] == source_chunk_ids[:-1]
    assert result.metadata_by_node["L4_short_chapter"]["source_chunk_ids"] == [short_chunk_id]
    assert not [node for node in result.execution_plan.nodes if node.operation == "merge" and node.chapter_ids == [2]]


def test_executor_reuses_results_with_matching_prompt_and_input_fingerprint(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)
    output_dir = tmp_path / "summary"
    first_client = ExpandingChildClient()
    PyramidExecutor(WhitespaceCounter(), first_client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=output_dir,
    )
    second_client = ExpandingChildClient()

    second = PyramidExecutor(WhitespaceCounter(), second_client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=output_dir,
    )

    assert second_client.calls == []
    assert second.final_text


def test_executor_cache_fingerprint_includes_model_revision(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)
    output_dir = tmp_path / "runtime-identity-cache"

    class RuntimeCounter(WhitespaceCounter):
        tokenizer_name = "test-tokenizer"
        tokenizer_revision = "tokenizer-rev"
        chat_template_sha256 = "b" * 64

    class RuntimeClient(ExpandingChildClient):
        model = "test-model"

        def __init__(self, revision):
            super().__init__()
            self.model_revision = revision

    PyramidExecutor(RuntimeCounter(), RuntimeClient("model-rev-a")).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=output_dir,
    )
    changed_client = RuntimeClient("model-rev-b")
    PyramidExecutor(RuntimeCounter(), changed_client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=output_dir,
    )

    assert changed_client.calls


def test_executor_retries_truncated_generation_once_with_larger_measured_limit(tmp_path):
    profile, plan, chunks, constitution = _fixture(tmp_path)
    nodes = list(plan.nodes)
    nodes[0] = nodes[0].model_copy(update={"reserved_output_tokens": 16})
    plan = plan.model_copy(update={"nodes": nodes})

    class TruncatingClient(ExpandingChildClient):
        def chat_result(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            if "supplied book text" in messages[0]["content"] and max_output_tokens == 16:
                return ChatResult("partial", "length")
            return ChatResult("complete evidence", "stop")

    client = TruncatingClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "truncation-retry",
    )

    assert client.calls[0][1] == 16
    assert client.calls[1][1] == 80
    assert result.metadata_by_node[nodes[0].node_id]["generation_retry_count"] == 1
    assert result.outputs_by_node[nodes[0].node_id] == "complete evidence"


def test_executor_rejects_generation_truncated_at_maximum_output_limit(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)

    class AlwaysTruncatedClient(ExpandingChildClient):
        def chat_result(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            return ChatResult("partial", "length")

    with pytest.raises(SummaryExecutionError, match="model truncated"):
        PyramidExecutor(WhitespaceCounter(), AlwaysTruncatedClient()).execute(
            plan,
            chunks=chunks,
            constitution=constitution,
            output_dir=tmp_path / "truncated-failure",
        )


def test_executor_rejects_nonfinal_model_finish_reasons(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)

    class FilteredClient(ExpandingChildClient):
        def chat_result(self, messages, *, max_output_tokens):
            return ChatResult("filtered partial content", "content_filter")

    with pytest.raises(SummaryExecutionError, match="incomplete completion"):
        PyramidExecutor(WhitespaceCounter(), FilteredClient()).execute(
            plan,
            chunks=chunks,
            constitution=constitution,
            output_dir=tmp_path / "nonfinal-finish-reason",
        )


def test_executor_replans_merge_children_after_maximum_output_truncation(tmp_path):
    profile, original_plan, chunks, constitution = _fixture(tmp_path, chunk_count=3)
    extract_nodes = [node for node in original_plan.nodes if node.operation == "extract"]
    merge = PyramidNodePlan(
        node_id="L3_wide_merge",
        operation="merge",
        prompt_version="merge_v2",
        child_ids=[node.node_id for node in extract_nodes],
        source_chunk_ids=list(chunks),
        chapter_ids=[1],
        protected_source_refs=["pyramid/L0_sources/table_0001.md"],
        deferred_source_refs=["pyramid/L0_sources/table_0001.md"],
        input_cap=200,
        reserved_output_tokens=32,
        estimated_output_tokens=32,
        level=1,
    )
    compose = original_plan.get_node("L4_chapter_01").model_copy(
        update={"child_ids": [merge.node_id], "input_cap": 240}
    )
    plan = original_plan.model_copy(
        update={"nodes": [*extract_nodes, merge, compose], "output_node_ids": [compose.node_id]}
    )

    class TruncatesWideMerge(ExpandingChildClient):
        def chat_result(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            system = messages[0]["content"]
            if "supplied book text" in system:
                return ChatResult("source-backed evidence", "stop")
            if "Merge adjacent summaries" in system:
                child_count = messages[-1]["content"].count("### ")
                if child_count >= 3:
                    return ChatResult("partial merge", "length")
                return ChatResult("faithful merged evidence", "stop")
            return ChatResult("The chapter explains its central argument and supporting evidence.", "stop")

    client = TruncatesWideMerge()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "truncated-merge-replan",
    )

    assert result.execution_plan.revision > 1
    assert "truncated at the maximum measured output" in result.execution_plan.replan_reasons[-1]
    assert result.outputs_by_node[merge.node_id] == "faithful merged evidence"
    assert all("partial merge" not in output for output in result.outputs_by_node.values())


def test_executor_replans_merge_when_first_request_is_already_at_output_cap(tmp_path):
    profile, original_plan, chunks, constitution = _fixture(tmp_path, chunk_count=3)
    merge_budget = profile.task_budgets["merge"].model_copy(update={"output_token_levels": [80]})
    profile = profile.model_copy(
        update={"task_budgets": {**profile.task_budgets, "merge": merge_budget}}
    )
    extract_nodes = [node for node in original_plan.nodes if node.operation == "extract"]
    merge = PyramidNodePlan(
        node_id="L3_cap_merge",
        operation="merge",
        prompt_version="merge_v2",
        child_ids=[node.node_id for node in extract_nodes],
        source_chunk_ids=list(chunks),
        chapter_ids=[1],
        input_cap=200,
        reserved_output_tokens=80,
        estimated_output_tokens=80,
        level=1,
    )
    compose = original_plan.get_node("L4_chapter_01").model_copy(update={"child_ids": [merge.node_id]})
    plan = original_plan.model_copy(
        update={
            "profile": profile,
            "profile_fingerprint": profile.fingerprint(),
            "nodes": [*extract_nodes, merge, compose],
            "output_node_ids": [compose.node_id],
        }
    )

    class TruncatesAtCap(ExpandingChildClient):
        def chat_result(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            if "supplied book text" in messages[0]["content"]:
                return ChatResult("source-backed evidence", "stop")
            if "Merge adjacent summaries" in messages[0]["content"]:
                child_count = messages[-1]["content"].count("### ")
                if child_count >= 3:
                    return ChatResult("partial merge", "length")
                return ChatResult("faithful merged evidence", "stop")
            return ChatResult("The chapter explains its central argument and evidence.", "stop")

    client = TruncatesAtCap()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "truncated-at-output-cap",
    )

    assert result.execution_plan.revision > 1
    assert result.outputs_by_node[merge.node_id] == "faithful merged evidence"
    assert all("partial merge" not in output for output in result.outputs_by_node.values())


def test_checker_rejects_empty_claim_report_without_user_requirements(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    chunks = {
        chunk_id: chunk.model_copy(
            update={"metadata": chunk.metadata.model_copy(update={"protected_source_refs": [], "deferred_source_refs": []})}
        )
        for chunk_id, chunk in chunks.items()
    }
    plan = plan.model_copy(
        update={
            "nodes": [
                node.model_copy(update={"protected_source_refs": [], "deferred_source_refs": []})
                for node in plan.nodes
            ]
        }
    )

    class EmptyChecker:
        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                return "{}"
            if "supplied book text" in messages[0]["content"]:
                return "The source explains the central idea with evidence."
            return "The chapter explains the central idea with supporting evidence."

    client = EmptyChecker()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "empty-checker",
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "empty-checker",
    )

    assert assessment.verdict == "needs_review"
    assert any(item.code == "checker_claim_coverage_missing" for item in assessment.findings)


def test_checker_requires_review_for_every_atomic_draft_fact(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    profile = plan.profile.model_copy(
        update={
            "task_budgets": {
                **plan.profile.task_budgets,
                "compose": TaskContextBudget(max_input_tokens=512, max_new_tokens=80),
                "check": TaskContextBudget(max_input_tokens=512, max_new_tokens=256),
            }
        }
    )
    plan = plan.model_copy(update={"profile": profile, "profile_fingerprint": profile.fingerprint()})
    chunk_id, chunk = next(iter(chunks.items()))
    chunks[chunk_id] = chunk.model_copy(
        update={
            "content": "The source discusses a political idea with supporting details.",
            "metadata": chunk.metadata.model_copy(update={"protected_source_refs": [], "deferred_source_refs": []}),
        }
    )
    plan = plan.model_copy(
        update={
            "nodes": [
                node.model_copy(update={"protected_source_refs": [], "deferred_source_refs": []})
                for node in plan.nodes
            ]
        }
    )

    class IncompleteSentenceChecker:
        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                payload = json.loads(messages[-1]["content"])
                source = next(item for item in payload["evidence"] if item["kind"] == "source_chunk")
                units = payload.get("review_units", [])
                first_unit = units[:1]
                return json.dumps(
                    {
                        "reviewed_units": [
                            {
                                "unit_id": unit["unit_id"],
                                "draft_quote": unit["text"],
                                "contains_factual_claims": True,
                            }
                            for unit in first_unit
                        ],
                        "claims": [
                            {
                                "draft_unit_id": unit["unit_id"],
                                "claim": "The source discusses a political idea.",
                                "status": "supported",
                                "evidence": [
                                    {
                                        "source_ref": source["source_path"],
                                        "quote": "The source discusses a political idea",
                                    }
                                ],
                            }
                            for unit in first_unit
                        ],
                        "requirements": [],
                        "verified_sources": [],
                        "findings": [],
                    }
                )
            if "supplied book text" in messages[0]["content"]:
                return "The source discusses a political idea with supporting details."
            return "The book discusses its political idea, and its author won seventeen Nobel prizes in 1952."

    client = IncompleteSentenceChecker()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "incomplete-sentence-check",
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "incomplete-sentence-check",
    )

    assert assessment.verdict == "needs_review"
    assert any(item.code == "checker_draft_coverage_missing" for item in assessment.findings)


def test_checker_rejects_quote_that_only_matches_after_punctuation_is_removed(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    chunk_id, chunk = next(iter(chunks.items()))
    chunks[chunk_id] = chunk.model_copy(update={"content": "Revenue grew by 42.5% in 2025."})
    chunks = {
        chunk_id: chunk.model_copy(
            update={
                "metadata": chunk.metadata.model_copy(
                    update={"protected_source_refs": [], "deferred_source_refs": []}
                )
            }
        )
        for chunk_id, chunk in chunks.items()
    }
    plan = plan.model_copy(
        update={
            "nodes": [
                node.model_copy(update={"protected_source_refs": [], "deferred_source_refs": []})
                for node in plan.nodes
            ]
        }
    )

    class InexactQuoteClient:
        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                payload = json.loads(messages[-1]["content"])
                source = next(item for item in payload["evidence"] if item["kind"] == "source_chunk")
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": [
                            {
                                "draft_unit_id": payload.get("review_units", [{}])[0].get("unit_id", "missing-unit"),
                                "claim": "Revenue grew by 42.5% in 2025.",
                                "status": "supported",
                                "evidence": [
                                    {
                                        "source_ref": source["source_path"],
                                        "quote": "Revenue grew by 42 5% in 2025.",
                                    }
                                ],
                            }
                        ],
                        "requirements": [],
                        "verified_sources": [],
                        "findings": [],
                    }
                )
            if "supplied book text" in messages[0]["content"]:
                return "Revenue grew by 42.5% in 2025."
            return "Revenue grew by 42.5% in 2025."

    client = InexactQuoteClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "inexact-quote",
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "inexact-quote",
    )

    assert assessment.verdict == "needs_review"
    assert any(item.code == "checker_quote_not_in_supplied_evidence" for item in assessment.findings)


def test_checker_compacts_large_preserved_table_without_losing_exact_output(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    # This case verifies table compaction and exact source preservation. Keep a
    # realistic checker budget so the required policy prompt and review units fit.
    profile = plan.profile.model_copy(
        update={
            "task_budgets": {
                **plan.profile.task_budgets,
                "compose": TaskContextBudget(max_input_tokens=512, max_new_tokens=80),
            }
        }
    )
    plan = plan.model_copy(update={"profile": profile, "profile_fingerprint": profile.fingerprint()})
    constitution = constitution.model_copy(update={"target_word_max": 600})
    table_path = tmp_path / "large-table" / "pyramid/L0_sources/table_0001.md"
    table_path.parent.mkdir(parents=True)
    table = "| Row | Value |\n| --- | --- |\n" + "\n".join(
        f"| {index} | accounting detail {index} |" for index in range(100)
    )
    table_path.write_text(table, encoding="utf-8")
    checker_prompts = []

    class TableAwareClient:
        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                payload = json.loads(messages[-1]["content"])
                checker_prompts.append(payload)
                source = next(
                    item for item in payload["evidence"] if item["kind"] == "preserved_source"
                )
                exact_row = next(
                    line
                    for line in source["text"].splitlines()
                    if line.startswith("|") and "accounting detail" in line
                )
                claims = _checker_claims(payload)
                for claim in claims:
                    claim["evidence"] = [
                        {"source_ref": source["source_path"], "quote": exact_row}
                    ]
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": claims,
                        "requirements": [],
                        "verified_sources": [],
                        "findings": [],
                    }
                )
            if "supplied book text" in messages[0]["content"]:
                return "The source describes accounting data."
            return "The chapter describes accounting data from the supplied records."

    client = TableAwareClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "large-table",
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "large-table",
    )

    assert checker_prompts
    checked_table = next(item["text"] for item in checker_prompts[0]["evidence"] if item["kind"] == "preserved_source")
    assert "| Row | Value |" in checked_table
    assert "| 99 | accounting detail 99 |" not in checked_table
    assert result.final_text.count(table) == 1
    assert assessment.verdict == "passed_with_warning"
    assert not any(item.code == "checker_context_overflow" for item in assessment.findings)
    assert not any(item.code == "protected_source_evidence_omitted" for item in assessment.findings)
    assert not any(item.code == "preserved_source_content_mismatch" for item in assessment.findings)


def test_checker_keeps_exact_many_table_blocks_when_some_table_evidence_is_trimmed(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    output_dir = tmp_path / "many-tables"
    source_refs = [f"pyramid/L0_sources/table_{index:04d}.md" for index in range(100)]
    table_bodies = {}
    for index, source_ref in enumerate(source_refs):
        table = f"| Table | Value |\n| --- | ---: |\n| T{index} | {index} units |"
        table_bodies[source_ref] = table
        StaticMemoryManager._write_markdown(output_dir / source_ref, {}, table)
    chunks = {
        chunk_id: chunk.model_copy(
            update={
                "metadata": chunk.metadata.model_copy(
                    update={"protected_source_refs": source_refs, "deferred_source_refs": []}
                )
            }
        )
        for chunk_id, chunk in chunks.items()
    }
    profile = plan.profile.model_copy(
        update={
            "endpoint_context_tokens": 4096,
            "task_budgets": {
                **plan.profile.task_budgets,
                "compose": TaskContextBudget(max_input_tokens=1800, max_new_tokens=256),
                "check": TaskContextBudget(max_input_tokens=1800, max_new_tokens=256),
            },
        }
    )
    plan = plan.model_copy(
        update={
            "profile": profile,
            "profile_fingerprint": profile.fingerprint(),
            "nodes": [
                node.model_copy(
                    update={
                        "protected_source_refs": source_refs,
                        "deferred_source_refs": [],
                        **({"input_cap": 1800} if node.operation == "compose" else {}),
                    }
                )
                for node in plan.nodes
            ],
        }
    )

    class ManyTablesClient:
        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                payload = json.loads(messages[-1]["content"])
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": _checker_claims(payload),
                        "requirements": [],
                        "verified_sources": [],
                        "findings": [],
                    }
                )
            if "supplied book text" in messages[0]["content"]:
                return "The source reports the values shown in its tables."
            return "The chapter reports values from its source tables."

    client = ManyTablesClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=output_dir,
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=output_dir,
    )

    assert all(result.final_text.count(table) == 1 for table in table_bodies.values())
    assert not any(item.code == "protected_source_evidence_omitted" for item in assessment.findings)
    assert any(item.code == "protected_source_evidence_trimmed" for item in assessment.findings)
    assert not any(item.code == "preserved_source_content_mismatch" for item in assessment.findings)


def test_checker_flags_a_preserved_source_block_that_was_edited(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    output_dir = tmp_path / "edited-preserved-block"
    source_path = output_dir / "pyramid/L0_sources/table_0001.md"
    source_path.parent.mkdir(parents=True)
    source_text = "| Measure | Value |\n| --- | ---: |\n| Total | 42 units |"
    source_path.write_text(source_text, encoding="utf-8")

    class Client:
        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                payload = json.loads(messages[-1]["content"])
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": _checker_claims(payload),
                        "requirements": [],
                        "verified_sources": [],
                        "findings": [],
                    }
                )
            if "supplied book text" in messages[0]["content"]:
                return "The source reports a total of 42 units."
            return "The chapter reports the total from the source."

    client = Client()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=output_dir,
    )
    result.outputs_by_node["L4_chapter_01"] = result.outputs_by_node["L4_chapter_01"].replace(
        "42 units", "43 units"
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=output_dir,
    )

    assert any(item.code == "preserved_source_content_mismatch" for item in assessment.findings)


def test_checker_splits_long_section_into_fitting_review_batches(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    constitution = constitution.model_copy(update={"target_word_max": 1000})
    checker_prompts = []
    checker_prompt_tokens = []
    counter = WhitespaceCounter()
    checker_input_cap = plan.profile.task_budgets["compose"].max_input_tokens

    class LongSectionClient:
        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                payload = json.loads(messages[-1]["content"])
                checker_prompts.append(payload)
                checker_prompt_tokens.append(counter.count_messages(messages))
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": _checker_claims(payload),
                        "requirements": [],
                        "verified_sources": [],
                        "findings": [],
                    }
                )
            if "supplied book text" in messages[0]["content"]:
                return "The source describes a central idea with concrete evidence."
            return "\n\n".join(
                f"Paragraph {index} explains a distinct factual observation with enough detail for checking."
                for index in range(30)
            )

    client = LongSectionClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "long-section",
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "long-section",
    )

    assert len(checker_prompts) > 1
    assert all(token_count <= checker_input_cap for token_count in checker_prompt_tokens)
    assert all(payload["current_section"].strip() for payload in checker_prompts)
    assert " ".join(" ".join(payload["current_section"].split()) for payload in checker_prompts) == " ".join(
        result.outputs_by_node["L4_chapter_01"].split()
    )
    assert not any(item.code == "checker_context_overflow" for item in assessment.findings)


def test_checker_keeps_short_factual_units_and_complete_sentences(tmp_path):
    controller = SummaryQualityController(WhitespaceCounter(), object())

    assert controller._review_units("section", 0, "Revenue rose by 42%.") == [
        {
            "unit_id": "section:batch-001:unit-001",
            "text": "Revenue rose by 42%.",
        }
    ]
    assert controller._review_units("section", 1, "42%") == [
        {
            "unit_id": "section:batch-002:unit-001",
            "text": "42%",
        }
    ]
    assert [
        item["text"]
        for item in controller._review_units(
            "section", 2, "Revenue rose by 42%. Net profit declined."
        )
    ] == ["Revenue rose by 42%.", "Net profit declined."]


def test_checker_splits_coordinated_factual_clauses_into_review_units():
    controller = SummaryQualityController(WhitespaceCounter(), object())

    units = controller._review_units(
        "section", 0, "Revenue rose by 42% and net profit doubled."
    )

    assert [item["text"] for item in units] == [
        "Revenue rose by 42%",
        "and net profit doubled.",
    ]


def test_checker_splits_vietnamese_coordinated_factual_clauses():
    controller = SummaryQualityController(WhitespaceCounter(), object())

    units = controller._review_units(
        "section", 0, "Doanh thu tăng 10% nhưng lợi nhuận tăng 40%."
    )

    assert [item["text"] for item in units] == [
        "Doanh thu tăng 10%",
        "nhưng lợi nhuận tăng 40%.",
    ]


def test_checker_does_not_accept_omission_notice_as_source_evidence(tmp_path):
    _, plan, _, constitution = _fixture(tmp_path, chunk_count=1)
    node = plan.nodes[-1]
    source_path = "pyramid/L0_chunks/L0_chunk_0001.md"
    draft_quote = "The company expanded to five factories."
    unit_id = "L4_chapter_01:batch-001:unit-001"
    messages = [
        {
            "role": "user",
            "content": json.dumps(
                {
                    "evidence": [
                        {
                            "source_path": source_path,
                            "kind": "source_chunk",
                            "text": "The source discusses industry trends.\n[Additional source text omitted.]",
                        }
                    ]
                }
            ),
        }
    ]
    response = _SectionResponse.model_validate(
        {
            "reviewed_units": [
                {
                    "unit_id": unit_id,
                    "draft_quote": draft_quote,
                    "contains_factual_claims": True,
                }
            ],
            "claims": [
                {
                    "draft_unit_id": unit_id,
                    "claim": draft_quote,
                    "status": "supported",
                    "evidence": [
                        {"source_ref": source_path, "quote": "[Additional source text omitted.]"}
                    ],
                }
            ],
            "requirements": [],
            "verified_sources": [],
            "findings": [],
        }
    )
    controller = SummaryQualityController(WhitespaceCounter(), object())

    validated, findings = controller._validate_section_response(
        node,
        response,
        messages,
        [source_path],
        constitution,
        {unit_id: draft_quote},
        {source_path: "The source discusses industry trends."},
    )

    assert any(item.code == "checker_quote_not_in_supplied_evidence" for item in findings)
    assert validated.claims[0].status == "unsupported"


def test_checker_compacts_long_source_chunks_to_relevant_exact_evidence(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    profile = plan.profile.model_copy(
        update={
            "task_budgets": {
                **plan.profile.task_budgets,
                "compose": TaskContextBudget(max_input_tokens=512, max_new_tokens=256),
                "check": TaskContextBudget(max_input_tokens=512, max_new_tokens=256),
            }
        }
    )
    chunks = {
        chunk_id: chunk.model_copy(
            update={
                "metadata": chunk.metadata.model_copy(
                    update={"protected_source_refs": [], "deferred_source_refs": []}
                )
            }
        )
        for chunk_id, chunk in chunks.items()
    }
    plan = plan.model_copy(
        update={
            "profile": profile,
            "profile_fingerprint": profile.fingerprint(),
            "nodes": [
                node.model_copy(update={"protected_source_refs": [], "deferred_source_refs": []})
                for node in plan.nodes
            ]
        }
    )
    checker_requests = []
    short_source = "Revenue rose by 42%."

    class LongSourceClient:
        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                payload = json.loads(messages[-1]["content"])
                checker_requests.append((messages, payload))
                source = next(item for item in payload["evidence"] if item["kind"] == "source_chunk")
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": [
                            {
                                "draft_unit_id": unit["unit_id"],
                                "claim": unit["text"],
                                "status": "supported",
                                "evidence": [
                                    {"source_ref": source["source_path"], "quote": short_source}
                                ],
                            }
                            for unit in payload.get("review_units", [])
                        ],
                        "requirements": [],
                        "verified_sources": [],
                        "findings": [],
                    }
                )
            if "supplied book text" in messages[0]["content"]:
                return short_source
            return short_source

    client = LongSourceClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "long-source",
    )
    chunk_id, original_chunk = next(iter(chunks.items()))
    unrelated_source = " ".join(
        f"Background observation {index} describes unrelated historical context."
        for index in range(100)
    )
    long_source = f"{unrelated_source} {short_source} {unrelated_source}"
    chunks[chunk_id] = original_chunk.model_copy(update={"content": long_source})
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "long-source",
    )

    assert checker_requests
    messages, payload = checker_requests[0]
    excerpt = next(item["text"] for item in payload["evidence"] if item["kind"] == "source_chunk")
    assert short_source in excerpt
    assert len(excerpt.split()) < len(long_source.split())
    assert WhitespaceCounter().count_messages(messages) <= plan.profile.task_budgets["compose"].max_input_tokens
    assert not any(item.code == "checker_context_overflow" for item in assessment.findings)


def test_checker_rejects_quote_joined_from_noncontiguous_compacted_excerpts(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    profile = plan.profile.model_copy(
        update={
            "endpoint_context_tokens": 4096,
            "task_budgets": {
                **plan.profile.task_budgets,
                "compose": TaskContextBudget(max_input_tokens=1800, max_new_tokens=256),
                "check": TaskContextBudget(max_input_tokens=1800, max_new_tokens=256),
            },
        }
    )
    chunks = {
        chunk_id: chunk.model_copy(
            update={
                "metadata": chunk.metadata.model_copy(
                    update={"protected_source_refs": [], "deferred_source_refs": []}
                )
            }
        )
        for chunk_id, chunk in chunks.items()
    }
    plan = plan.model_copy(
        update={
            "profile": profile,
            "profile_fingerprint": profile.fingerprint(),
            "nodes": [
                node.model_copy(update={"protected_source_refs": [], "deferred_source_refs": []})
                for node in plan.nodes
            ],
        }
    )
    first_excerpt = "Revenue rose."
    second_excerpt = "Costs fell."
    joined_quote = f"{first_excerpt}\n{second_excerpt}"
    unrelated_text = "A background note describes a separate historical event. " * 100
    chunk_id, chunk = next(iter(chunks.items()))
    checker_payloads = []
    summary = "Revenue rose while costs fell. These opposing movements changed the annual comparison."

    class DiscontinuousQuoteClient:
        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                payload = json.loads(messages[-1]["content"])
                checker_payloads.append(payload)
                source = next(item for item in payload["evidence"] if item["kind"] == "source_chunk")
                requirements = [
                    {
                        "requirement_id": item["requirement_id"],
                        "status": "verified",
                        "source_refs": [source["source_path"]],
                        "note": "Found in source excerpts.",
                    }
                    for item in payload["requirements"]
                ]
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": [
                            {
                                "draft_unit_id": item["unit_id"],
                                "claim": item["text"],
                                "status": "supported",
                                "evidence": [
                                    {"source_ref": source["source_path"], "quote": joined_quote}
                                ],
                            }
                            for item in payload["review_units"]
                        ],
                        "requirements": requirements,
                        "verified_sources": [],
                        "findings": [],
                    }
                )
            return summary

    client = DiscontinuousQuoteClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "discontinuous-quote",
    )
    chunks[chunk_id] = chunk.model_copy(
        update={"content": f"{first_excerpt} {unrelated_text} {second_excerpt}"}
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "discontinuous-quote",
    )

    assert checker_payloads
    source_excerpt = next(
        item["text"]
        for item in checker_payloads[0]["evidence"]
        if item["kind"] == "source_chunk"
    )
    assert joined_quote in source_excerpt
    assert joined_quote not in chunks[chunk_id].content
    assert assessment.verdict == "needs_review"
    assert any(
        item.code == "checker_quote_not_in_supplied_evidence"
        for item in assessment.findings
    )


def test_checker_batches_to_fit_measured_output_budget(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    profile = plan.profile.model_copy(
        update={
            "endpoint_context_tokens": 4096,
            "task_budgets": {
                **plan.profile.task_budgets,
                "compose": TaskContextBudget(max_input_tokens=1800, max_new_tokens=80),
                "check": TaskContextBudget(max_input_tokens=1800, max_new_tokens=80),
            },
        }
    )
    output_node = plan.nodes[-1].model_copy(update={"word_max": 50, "input_cap": 1800})
    plan = plan.model_copy(
        update={
            "profile": profile,
            "profile_fingerprint": profile.fingerprint(),
            "nodes": [*plan.nodes[:-1], output_node],
        }
    )
    constitution = constitution.model_copy(update={"target_word_max": 1000})
    counter = WhitespaceCounter()
    checker_batch_sizes = []
    checker_output_tokens = []

    class OutputLimitedClient:
        def chat_result(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" not in messages[0]["content"]:
                text = "\n\n".join(
                    f"Paragraph {index} reports a separate measured observation."
                    for index in range(1, 9)
                )
                return ChatResult(text, "stop")
            payload = json.loads(messages[-1]["content"])
            checker_batch_sizes.append(len(payload["review_units"]))
            response = json.dumps(
                {
                    "reviewed_units": _checker_reviewed_units(payload),
                    "claims": _checker_claims(payload),
                    "requirements": [],
                    "verified_sources": [],
                    "findings": [],
                }
            )
            checker_output_tokens.append(counter.count_text(response))
            finish_reason = "length" if counter.count_text(response) > max_output_tokens else "stop"
            return ChatResult(response, finish_reason)

        def chat(self, messages, *, max_output_tokens):
            return self.chat_result(messages, max_output_tokens=max_output_tokens).text

    client = OutputLimitedClient()
    result = PyramidExecutor(counter, client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "output-limited-checker",
    )
    assessment = SummaryQualityController(counter, client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "output-limited-checker",
    )

    assert len(checker_batch_sizes) > 1
    assert max(checker_batch_sizes) < 8
    assert all(token_count <= 80 for token_count in checker_output_tokens)
    assert not any(item.code == "checker_invalid_response" for item in assessment.findings)
    assert not any(item.code == "checker_draft_coverage_missing" for item in assessment.findings)


def test_checker_splits_batch_after_unexpected_output_truncation(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    profile = plan.profile.model_copy(
        update={
            "endpoint_context_tokens": 4096,
            "task_budgets": {
                **plan.profile.task_budgets,
                "compose": TaskContextBudget(max_input_tokens=1800, max_new_tokens=256),
                "check": TaskContextBudget(max_input_tokens=1800, max_new_tokens=256),
            },
        }
    )
    output_node = plan.nodes[-1].model_copy(update={"word_max": 100, "input_cap": 1800})
    plan = plan.model_copy(
        update={
            "profile": profile,
            "profile_fingerprint": profile.fingerprint(),
            "nodes": [*plan.nodes[:-1], output_node],
        }
    )
    constitution = constitution.model_copy(update={"target_word_max": 1000})
    review_batch_sizes = []

    class UnexpectedlyVerboseClient:
        def chat_result(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" not in messages[0]["content"]:
                return ChatResult(
                    "Revenue rose by 42%. Net profit doubled. Costs fell by 10%.",
                    "stop",
                )
            payload = json.loads(messages[-1]["content"])
            review_batch_sizes.append(len(payload["review_units"]))
            if len(payload["review_units"]) > 1:
                return ChatResult("{\"reviewed_units\":", "length")
            return ChatResult(
                json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": _checker_claims(payload),
                        "requirements": [],
                        "verified_sources": [],
                        "findings": [],
                    }
                ),
                "stop",
            )

        def chat(self, messages, *, max_output_tokens):
            return self.chat_result(messages, max_output_tokens=max_output_tokens).text

    client = UnexpectedlyVerboseClient()
    counter = WhitespaceCounter()
    result = PyramidExecutor(counter, client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "truncated-checker",
    )
    assessment = SummaryQualityController(counter, client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "truncated-checker",
    )

    assert any(size > 1 for size in review_batch_sizes)
    assert review_batch_sizes.count(1) >= 3
    assert len(assessment.draft_units) == 3
    assert not any(item.code == "checker_invalid_response" for item in assessment.findings)


def test_checker_retries_truncated_batches_without_halving_usable_output_capacity(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path, chunk_count=1)
    source_id, source_chunk = next(iter(chunks.items()))
    chunks[source_id] = source_chunk.model_copy(
        update={
            "content": "Sales rose.",
            "metadata": source_chunk.metadata.model_copy(
                update={"protected_source_refs": [], "deferred_source_refs": []}
            )
        }
    )
    profile = plan.profile.model_copy(
        update={
            "endpoint_context_tokens": 4096,
            "task_budgets": {
                **plan.profile.task_budgets,
                "compose": TaskContextBudget(max_input_tokens=1800, max_new_tokens=256),
                "check": TaskContextBudget(max_input_tokens=1800, max_new_tokens=256),
            },
        }
    )
    plan = plan.model_copy(
        update={
            "profile": profile,
            "profile_fingerprint": profile.fingerprint(),
            "nodes": [
                node.model_copy(
                    update={
                        "protected_source_refs": [],
                        "deferred_source_refs": [],
                        **({"input_cap": 1800, "word_min": 1, "word_max": 100} if node.operation == "compose" else {}),
                    }
                )
                for node in plan.nodes
            ],
        }
    )
    received_review_units = []
    truncated_multiunit_batch = False

    class CheckerOutputCounter(WhitespaceCounter):
        def count_text(self, text):
            if text.startswith("{"):
                return len(text.split()) * 4 + 50
            return super().count_text(text)

    class TruncatingClient:
        def chat_result(self, messages, *, max_output_tokens):
            nonlocal truncated_multiunit_batch
            if "QUALITY_CHECK" not in messages[0]["content"]:
                return ChatResult("Revenue rose. Costs fell.", "stop")
            payload = json.loads(messages[-1]["content"])
            units = payload["review_units"]
            received_review_units.extend(unit["text"] for unit in units)
            if len(units) > 1:
                truncated_multiunit_batch = True
                return ChatResult('{"reviewed_units":', "length")
            source = next(item for item in payload["evidence"] if item["kind"] == "source_chunk")
            response = json.dumps(
                {
                    "reviewed_units": _checker_reviewed_units(payload),
                    "claims": [
                        {
                            "draft_unit_id": unit["unit_id"],
                            "claim": unit["text"],
                            "status": "supported",
                            "evidence": [{"source_ref": source["source_path"], "quote": source["text"]}],
                        }
                        for unit in units
                    ],
                    "requirements": [],
                    "verified_sources": [],
                    "findings": [],
                }
            )
            return ChatResult(response, "stop")

        def chat(self, messages, *, max_output_tokens):
            return self.chat_result(messages, max_output_tokens=max_output_tokens).text

    counter = CheckerOutputCounter()
    client = TruncatingClient()
    result = PyramidExecutor(counter, client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "truncated-checker-output-capacity",
    )
    assessment = SummaryQualityController(counter, client).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=tmp_path / "truncated-checker-output-capacity",
    )

    assert truncated_multiunit_batch
    assert received_review_units == [
        "Revenue rose.",
        "Costs fell.",
        "Revenue rose.",
        "Costs fell.",
    ]
    assert len(assessment.draft_units) == 2
    assert not any(item.code in {"checker_invalid_response", "checker_draft_coverage_missing"} for item in assessment.findings)


def test_checker_uses_the_configured_output_budget_for_many_requirements(tmp_path):
    _, plan, _, constitution = _fixture(tmp_path, chunk_count=1)
    profile = plan.profile.model_copy(
        update={
            "endpoint_context_tokens": 4096,
            "task_budgets": {
                **plan.profile.task_budgets,
                "compose": TaskContextBudget(max_input_tokens=1800, max_new_tokens=256),
                "check": TaskContextBudget(max_input_tokens=1800, max_new_tokens=512),
            },
        }
    )
    plan = plan.model_copy(update={"profile": profile, "profile_fingerprint": profile.fingerprint()})
    node = plan.nodes[-1].model_copy(update={"input_cap": 1800})
    requirements = [
        {"id": f"REQ_{index:02d}", "desc": f"Verify required item {index}."}
        for index in range(5)
    ]
    constitution = constitution.model_copy(update={"user_requirements": requirements})
    source_path = "pyramid/L0_chunks/L0_chunk_0001.md"
    source_text = "Revenue rose in the reported period."

    class RequirementVerboseCounter(WhitespaceCounter):
        def count_text(self, text):
            token_count = super().count_text(text)
            if text.startswith("{"):
                token_count += text.count('"requirement_id"') * 35
            return token_count

    class RequirementChecker:
        def chat(self, messages, *, max_output_tokens):
            payload = json.loads(messages[-1]["content"])
            units = payload["review_units"]
            return json.dumps(
                {
                    "reviewed_units": _checker_reviewed_units(payload),
                    "claims": [
                        {
                            "draft_unit_id": unit["unit_id"],
                            "claim": unit["text"],
                            "status": "supported",
                            "evidence": [{"source_ref": source_path, "quote": source_text}],
                        }
                        for unit in units
                    ],
                    "requirements": [
                        {
                            "requirement_id": item["requirement_id"],
                            "status": "verified",
                            "source_refs": [source_path],
                        }
                        for item in payload["requirements"]
                    ],
                    "verified_sources": [
                        {
                            "requirement_id": item["requirement_id"],
                            "source_path": source_path,
                            "locator": {"node_id": "L0_chunk_0001"},
                        }
                        for item in payload["requirements"]
                    ],
                    "findings": [],
                }
            )

    response, findings = SummaryQualityController(
        RequirementVerboseCounter(), RequirementChecker()
    )._check_section(
        node,
        "Revenue rose.",
        [_Evidence(source_path, "source_chunk", source_text)],
        constitution,
        plan,
    )

    assert response is not None
    assert len(response.requirements) == len(requirements)
    assert not any(item.code == "checker_context_overflow" for item in findings)


def test_merge_uses_measured_output_capacity_for_source_information_load(tmp_path):
    profile, plan, chunks, constitution = _fixture(tmp_path)
    budgets = dict(profile.task_budgets)
    budgets["merge"] = TaskContextBudget(
        max_input_tokens=200,
        max_new_tokens=80,
        output_token_levels=[32, 64],
        retention_capacities=[
            RetentionCapacity(
                max_input_tokens=200,
                max_required_units=5,
                output_tokens=64,
                observed_recall=0.98,
                sample_count=40,
                max_fan_in=4,
                max_protected_references=1,
                max_requirements=0,
            )
        ],
    )
    budgets["compose"] = TaskContextBudget(max_input_tokens=80, max_new_tokens=80)
    profile = profile.model_copy(update={"task_budgets": budgets})
    compose_node = plan.get_node("L4_chapter_01").model_copy(update={"input_cap": 80})
    nodes = [compose_node if node.node_id == compose_node.node_id else node for node in plan.nodes]
    plan = plan.model_copy(
        update={"profile": profile, "profile_fingerprint": profile.fingerprint(), "nodes": nodes}
    )

    class MeasuredClient(ExpandingChildClient):
        def chat(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            if "Merge adjacent summaries" in messages[0]["content"]:
                return "merged summary " * 8
            if "supplied book text" in messages[0]["content"]:
                return "L1 evidence " * 12
            return "Composed summary grounded in the supplied evidence."

    result = PyramidExecutor(WhitespaceCounter(), MeasuredClient()).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "measured-retention",
    )

    merge = next(node for node in result.execution_plan.nodes if node.operation == "merge")
    assert merge.retention_required_units == 5
    assert merge.retention_output_tokens == 64
    assert merge.reserved_output_tokens == 64
    assert "40 cases" in merge.retention_decision


def test_planned_merge_uses_its_measured_retention_capacity_without_replanning(tmp_path):
    profile, base_plan, chunks, constitution = _fixture(tmp_path)
    budgets = dict(profile.task_budgets)
    budgets["merge"] = TaskContextBudget(
        max_input_tokens=200,
        max_new_tokens=80,
        output_token_levels=[32, 64],
        retention_capacities=[
            RetentionCapacity(
                max_input_tokens=200,
                max_required_units=5,
                output_tokens=64,
                observed_recall=0.98,
                sample_count=40,
                max_fan_in=4,
                max_protected_references=1,
                max_requirements=0,
            )
        ],
    )
    profile = profile.model_copy(update={"task_budgets": budgets})
    extract_nodes = [node for node in base_plan.nodes if node.operation == "extract"]
    merge = PyramidNodePlan(
        node_id="L2_measured_merge",
        operation="merge",
        prompt_version="merge_v2",
        child_ids=[node.node_id for node in extract_nodes],
        source_chunk_ids=list(chunks),
        chapter_ids=[1],
        protected_source_refs=["pyramid/L0_sources/table_0001.md"],
        input_cap=200,
        reserved_output_tokens=32,
        estimated_output_tokens=32,
        level=1,
    )
    compose = base_plan.get_node("L4_chapter_01").model_copy(
        update={"child_ids": [merge.node_id], "input_cap": 240}
    )
    plan = base_plan.model_copy(
        update={
            "profile": profile,
            "profile_fingerprint": profile.fingerprint(),
            "nodes": [*extract_nodes, merge, compose],
        }
    )

    class MeasuredClient(ExpandingChildClient):
        def chat(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            if "supplied book text" in messages[0]["content"]:
                return "L1 evidence " * 12
            if "Merge adjacent summaries" in messages[0]["content"]:
                return "Merged evidence with all required facts."
            return "The chapter summarizes the evidence and its main conclusion."

    client = MeasuredClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "planned-measured-merge",
    )

    merged_node = next(node for node in result.execution_plan.nodes if node.node_id == merge.node_id)
    merge_call = next(call for call in client.calls if "Merge adjacent summaries" in call[0][0]["content"])
    assert merge_call[1] == 64
    assert merged_node.reserved_output_tokens == 64
    assert merged_node.retention_required_units == 5
    assert "40 cases" in merged_node.retention_decision


def test_retention_load_counts_direct_children_and_unique_required_refs(tmp_path):
    _, plan, _, _ = _fixture(tmp_path)
    children = [
        plan.get_node(f"L1_L0_chunk_{index:04d}").model_copy(
            update={
                "source_chunk_ids": [f"source_{index}_{part}" for part in range(4)],
                "protected_source_refs": ["table_a.md", "table_shared.md"],
                "requirement_ids": ["REQ_01", "REQ_02"],
            }
        )
        for index in range(1, 4)
    ]
    state = SimpleNamespace(node_by_id={node.node_id: node for node in children})

    units = PyramidExecutor._required_information_units(
        [node.node_id for node in children], state
    )

    assert units == 3 + 2 + 2


def test_merge_selects_more_output_for_more_required_information_at_same_prompt_size(tmp_path):
    profile, plan, _, constitution = _fixture(tmp_path)
    budgets = dict(profile.task_budgets)
    budgets["merge"] = TaskContextBudget(
        max_input_tokens=300,
        max_new_tokens=80,
        output_token_levels=[32, 64],
        retention_capacities=[
            RetentionCapacity(
                max_input_tokens=300,
                max_required_units=3,
                output_tokens=32,
                observed_recall=0.97,
                sample_count=40,
                max_fan_in=2,
                max_protected_references=1,
                max_requirements=0,
            ),
            RetentionCapacity(
                max_input_tokens=300,
                max_required_units=6,
                output_tokens=64,
                observed_recall=0.98,
                sample_count=40,
                max_fan_in=2,
                max_protected_references=1,
                max_requirements=3,
            ),
        ],
    )
    profile = profile.model_copy(update={"task_budgets": budgets})
    nodes = [node for node in plan.nodes if node.operation == "extract"]
    nodes[0] = nodes[0].model_copy(update={"requirement_ids": ["REQ_01", "REQ_02"]})
    nodes[1] = nodes[1].model_copy(update={"requirement_ids": ["REQ_03"]})
    plan = plan.model_copy(update={"profile": profile, "profile_fingerprint": profile.fingerprint()})
    state = SimpleNamespace(
        plan=plan,
        constitution=constitution,
        node_by_id={node.node_id: node for node in nodes},
        results={node.node_id: "short child summary" for node in nodes},
    )
    executor = PyramidExecutor(WhitespaceCounter(), ExpandingChildClient())

    high_load = executor._merge_prompt_fit([nodes[0].node_id, nodes[1].node_id], state)
    nodes[0] = nodes[0].model_copy(update={"requirement_ids": []})
    nodes[1] = nodes[1].model_copy(update={"requirement_ids": []})
    state.node_by_id[nodes[0].node_id] = nodes[0]
    state.node_by_id[nodes[1].node_id] = nodes[1]
    low_load = executor._merge_prompt_fit([nodes[0].node_id, nodes[1].node_id], state)

    assert low_load.input_tokens == high_load.input_tokens
    assert high_load.required_units == 6
    assert low_load.required_units == 3
    assert high_load.output_tokens == 64
    assert low_load.output_tokens == 32


def test_executor_appends_each_required_verbatim_source_block_once(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)
    output_dir = tmp_path / "preserved-source-summary"
    source_text = "| Measure | Value |\n| --- | ---: |\n| Total | 42 units |"
    formula_text = "E = mc^2"
    formula_ref = "pyramid/L0_sources/formula_0001.md"
    chunks = {
        chunk_id: chunk.model_copy(
            update={
                "metadata": chunk.metadata.model_copy(
                    update={
                        "protected_source_refs": ["pyramid/L0_sources/table_0001.md", formula_ref],
                        "deferred_source_refs": ["pyramid/L0_sources/table_0001.md", formula_ref],
                    }
                )
            }
        )
        for chunk_id, chunk in chunks.items()
    }
    plan = plan.model_copy(
        update={
            "nodes": [
                node.model_copy(
                    update={
                        "protected_source_refs": ["pyramid/L0_sources/table_0001.md", formula_ref],
                        "deferred_source_refs": ["pyramid/L0_sources/table_0001.md", formula_ref],
                    }
                )
                for node in plan.nodes
            ]
        }
    )
    constitution = constitution.model_copy(update={"must_preserve_formulas": True})
    source_dir = output_dir / "pyramid/L0_sources"
    source_dir.mkdir(parents=True)
    (source_dir / "table_0001.md").write_text(source_text, encoding="utf-8")
    (source_dir / "formula_0001.md").write_text(formula_text, encoding="utf-8")

    class SmallClient:
        def chat(self, messages, *, max_output_tokens):
            if "supplied book text" in messages[0]["content"]:
                return "A source-backed finding."
            return "The chapter explains the central idea and its evidence."

    result = PyramidExecutor(WhitespaceCounter(), SmallClient()).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=output_dir,
    )

    assert result.final_text.count(source_text) == 1
    assert result.final_text.count(formula_text) == 1
    assert result.metadata_by_node["L4_chapter_01"]["preserved_source_refs"] == [
        "pyramid/L0_sources/table_0001.md",
        formula_ref,
    ]

    class RefiningClient:
        def __init__(self):
            self.check_count = 0

        def chat(self, messages, *, max_output_tokens):
            if "QUALITY_CHECK" in messages[0]["content"]:
                self.check_count += 1
                findings = (
                    [{"severity": "blocking", "code": "revise_narrative", "message": "Clarify the explanation."}]
                    if self.check_count == 1
                    else []
                )
                payload = json.loads(messages[-1]["content"])
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": _checker_claims(payload),
                        "requirements": [],
                        "verified_sources": [],
                        "findings": findings,
                    }
                )
            return "The chapter explains the central finding and evidence clearly."

    assessment = SummaryQualityController(WhitespaceCounter(), RefiningClient()).review(
        result,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=output_dir,
    )

    assert "central finding and evidence clearly" in assessment.final_text
    assert assessment.final_text.count(source_text) == 1


def test_quality_controller_refines_missing_requirement_and_verifies_source(tmp_path):
    profile, plan, chunks, constitution = _fixture(tmp_path)
    chunks = {
        chunk_id: chunk.model_copy(
            update={
                "metadata": chunk.metadata.model_copy(
                    update={"protected_source_refs": [], "deferred_source_refs": []}
                )
            }
        )
        for chunk_id, chunk in chunks.items()
    }
    requirements = [{"id": "REQ_01", "desc": "Include the central idea."}]
    constitution = constitution.model_copy(
        update={
            "user_requirements": requirements,
            "target_word_min": 1,
            "target_word_max": 100,
            "per_section_word_min": 1,
            "per_section_word_max": 100,
        }
    )
    nodes = [
        node.model_copy(
            update={
                "protected_source_refs": [],
                "deferred_source_refs": [],
                "requirement_ids": ["REQ_01"],
                **({"word_min": 1, "word_max": 100} if node.operation == "compose" else {}),
            }
        )
        for node in plan.nodes
    ]
    plan = plan.model_copy(update={"nodes": nodes})

    class RevisingClient(ExpandingChildClient):
        def __init__(self):
            super().__init__()
            self.refining = False
            self.checked_evidence_paths = []

        def chat(self, messages, *, max_output_tokens):
            system = messages[0]["content"]
            self.calls.append((messages, max_output_tokens))
            if "QUALITY_CHECK" in system:
                payload = json.loads(messages[-1]["content"])
                self.checked_evidence_paths.append(payload["allowed_source_paths"])
                if not self.refining:
                    claims = _checker_claims(payload)
                    return json.dumps(
                        {
                            "reviewed_units": _checker_reviewed_units(payload),
                            "claims": claims,
                            "requirements": [
                                {
                                    "requirement_id": "REQ_01",
                                    "status": "missing",
                                    "source_refs": [],
                                }
                            ],
                            "verified_sources": [],
                            "findings": [],
                        }
                    )
                source_path = next(
                    path
                    for path in payload["allowed_source_paths"]
                    if path.startswith("pyramid/L0_chunks/")
                )
                self.final_verified_source_path = source_path
                claims = _checker_claims(payload)
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": claims,
                        "requirements": [
                            {
                                "requirement_id": "REQ_01",
                                "status": "verified",
                                "source_refs": [source_path],
                            }
                        ],
                        "verified_sources": [
                            {
                                "requirement_id": "REQ_01",
                                "source_path": source_path,
                                "locator": {"node_id": "L0_chunk_0001"},
                            }
                        ],
                        "findings": [],
                    }
                )
            if "QUALITY_REFINE" in system:
                self.refining = True
                return "The central idea is clearly supported by the supplied source."
            if "supplied book text" in system:
                return "The source presents its central argument with supporting evidence."
            return "The source presents its central argument with supporting evidence."

    client = RevisingClient()
    output_dir = tmp_path / "quality-controller"
    for chunk in chunks.values():
        source_path = output_dir / chunk.metadata.file_rel_path
        StaticMemoryManager._write_markdown(source_path, {}, chunk.content)
    execution = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=output_dir,
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        execution,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=output_dir,
    )

    assert "The central idea is clearly supported" in assessment.final_text
    assert assessment.requirements[0].status == "verified"
    assert {item.source_path for item in assessment.verified_sources} == {
        client.final_verified_source_path
    }
    assert all(item.severity == "warning" for item in assessment.findings)
    assert client.refining is True
    assert all("pyramid/L0_chunks/L0_chunk_0001.md" in paths for paths in client.checked_evidence_paths)


@pytest.mark.parametrize("section_count", [4, 7])
def test_mode_three_generates_four_to_seven_mapped_sections_after_outline(tmp_path, section_count):
    _, base_plan, chunks, constitution = _fixture(tmp_path)
    extract_nodes = [node for node in base_plan.nodes if node.operation == "extract"]
    outline_node = PyramidNodePlan(
        node_id="L4_outline",
        operation="compose",
        prompt_version="outline_v2",
        child_ids=[node.node_id for node in extract_nodes],
        source_chunk_ids=list(chunks),
        chapter_ids=[1],
        input_cap=240,
        estimated_input_tokens=160,
        reserved_output_tokens=80,
        estimated_output_tokens=80,
    )
    plan = PyramidPlan(
        mode=SummaryMode.SYNTHESIZED_STRUCTURE,
        profile=base_plan.profile,
        profile_fingerprint=base_plan.profile_fingerprint,
        source_chunk_ids=list(chunks),
        nodes=extract_nodes + [outline_node],
        outline_node_id="L4_outline",
    )
    constitution = constitution.model_copy(update={"mode": SummaryMode.SYNTHESIZED_STRUCTURE})

    class OutlineClient(ExpandingChildClient):
        def chat(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            system = messages[0]["content"]
            if "Design a source-grounded" in system:
                sections = [
                    {
                        "section_id": f"s{index}",
                        "title": (
                            "Đại ý / Thông điệp & Bài học Cốt lõi"
                            if index == section_count
                            else f"Theme {index}"
                        ),
                        "chapter_ids": [1],
                        "rationale": "source structure",
                    }
                    for index in range(1, section_count + 1)
                ]
                return json.dumps(
                    {
                        "central_thesis": "A thesis grounded in the source.",
                        "sections": sections,
                    },
                    ensure_ascii=False,
                )
            if "Merge adjacent summaries" in system:
                return "merged " * 25
            if "supplied book text" in system:
                return "evidence " * 70
            return "section summary grounded in mapped evidence."

    result = PyramidExecutor(WhitespaceCounter(), OutlineClient()).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "mode-three",
    )

    assert result.final_text.count("## ") == section_count
    assert "Đại ý / Thông điệp & Bài học Cốt lõi" in result.final_text
    assert all(chunk_id in result.final_text for chunk_id in chunks)


def test_executor_splits_long_final_section_across_output_requests(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)
    nodes = list(plan.nodes)
    nodes[-1] = nodes[-1].model_copy(update={"word_min": 40, "word_max": 200, "reserved_output_tokens": 80})
    plan = plan.model_copy(update={"nodes": nodes})
    constitution = constitution.model_copy(
        update={"target_word_min": 40, "target_word_max": 200, "per_section_word_min": 40, "per_section_word_max": 200}
    )

    class PartClient(ExpandingChildClient):
        def chat(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            system = messages[0]["content"]
            user = messages[-1]["content"]
            if "Merge adjacent summaries" in system:
                return "merged " * 25
            if "supplied book text" in system:
                return "evidence " * 70
            if "Part " in user:
                return "one short section part."
            return "composed section."

    client = PartClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "long-output",
    )

    compose_calls = [
        call for call in client.calls if "Section: Chapter One" in call[0][-1]["content"]
    ]
    assert len(compose_calls) == 4
    assert all(call[1] <= plan.profile.task_budgets["compose"].max_new_tokens for call in compose_calls)
    assert result.metadata_by_node["L4_chapter_01"]["output_part_count"] == 4
    assert result.final_text.count("short section part") == 4


def test_token_length_mode_splits_by_token_budget_and_prompts_for_tokens(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)
    nodes = list(plan.nodes)
    nodes[-1] = nodes[-1].model_copy(
        update={"word_min": 40, "word_max": 200, "token_min": 200, "token_max": 260, "reserved_output_tokens": 80}
    )
    plan = plan.model_copy(update={"nodes": nodes})
    constitution = constitution.model_copy(
        update={
            "length_unit_priority": "tokens",
            "target_token_min": 200,
            "target_token_max": 260,
            "target_word_min": 40,
            "target_word_max": 200,
            "per_section_word_min": 40,
            "per_section_word_max": 200,
        }
    )
    client = ExpandingChildClient()

    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "token-output",
    )

    compose_calls = [
        call for call in client.calls if "Section: Chapter One" in call[0][-1]["content"]
    ]
    assert len(compose_calls) == 4
    assert all("Length:" in call[0][-1]["content"] and "tokens" in call[0][-1]["content"] for call in compose_calls)
    assert result.metadata_by_node["L4_chapter_01"]["output_part_count"] == 4


def test_checker_sentence_splitter_preserves_honorifics_and_abbreviations():
    text = (
        "In Chapter 1 of *The Strange Case of Dr. Jekyll and Mr. Hyde*, "
        "Mr. Utterson walks with Mr. Enfield and cites J. S. Mill (e.g. Fig. 2). "
        "Later Dr. Lanyon disagrees."
    )
    units = SummaryQualityController._split_checker_sentences(text)

    assert len(units) == 2
    assert units[0].startswith("In Chapter 1 of *The Strange Case of Dr. Jekyll and Mr. Hyde*, Mr. Utterson")
    assert units[1] == "Later Dr. Lanyon disagrees."


def test_refiner_stops_early_when_model_repeats_identical_output(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)
    output_dir = tmp_path / "refiner-early-stop"
    for chunk in chunks.values():
        source_path = output_dir / chunk.metadata.file_rel_path
        StaticMemoryManager._write_markdown(source_path, {}, chunk.content)

    class RepeatingRefinerClient(ExpandingChildClient):
        def __init__(self):
            super().__init__()
            self.refine_calls = 0

        def chat(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            system = messages[0]["content"]
            if "QUALITY_CHECK" in system:
                payload = json.loads(messages[-1]["content"])
                # Verify child_summary is omitted from Checker evidence when source chunks exist
                assert all(item["kind"] != "child_summary" for item in payload["evidence"])
                return json.dumps(
                    {
                        "reviewed_units": _checker_reviewed_units(payload),
                        "claims": [
                            {
                                "draft_unit_id": item["unit_id"],
                                "claim": item["text"],
                                "status": "unsupported",
                                "evidence": [],
                            }
                            for item in payload.get("review_units", [])
                        ],
                        "requirements": [],
                        "verified_sources": [],
                        "findings": [
                            {
                                "severity": "blocking",
                                "code": "unsupported_detail",
                                "message": "Claim needs source grounding.",
                            }
                        ],
                    }
                )
            if "QUALITY_REFINE" in system:
                self.refine_calls += 1
                return "Unchanged repeated revision draft."
            return "Initial draft section with a factual claim."

    client = RepeatingRefinerClient()
    execution = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=output_dir,
    )
    assessment = SummaryQualityController(WhitespaceCounter(), client).review(
        execution,
        process_plan=plan,
        manifest=None,
        constitution=constitution,
        chunks=chunks,
        job_dir=output_dir,
    )

    assert assessment.verdict == "needs_review"
    # Attempt 1 produces a new candidate; attempt 2 receives revision_guidance and returns the same text -> stops immediately
    assert client.refine_calls == 2
    refine_payloads = [
        json.loads(messages[-1]["content"])
        for messages, _ in client.calls
        if "QUALITY_REFINE" in messages[0]["content"]
    ]
    assert "revision_guidance" not in refine_payloads[0]
    assert refine_payloads[1].get("revision_attempt") == 2
    assert "revision_guidance" in refine_payloads[1]


def test_executor_truncation_retry_adds_concise_guidance_for_extract(tmp_path):
    _, plan, chunks, constitution = _fixture(tmp_path)
    nodes = [
        node.model_copy(update={"reserved_output_tokens": 40, "estimated_output_tokens": 40})
        if node.operation == "extract"
        else node
        for node in plan.nodes
    ]
    plan = plan.model_copy(update={"nodes": nodes})

    class TruncateOnceExtractClient(ExpandingChildClient):
        def __init__(self):
            super().__init__()
            self.extract_attempts = 0

        def chat_result(self, messages, *, max_output_tokens):
            self.calls.append((messages, max_output_tokens))
            system = messages[0]["content"]
            if "supplied book text" in system:
                self.extract_attempts += 1
                if self.extract_attempts == 1:
                    return ChatResult("Verbose boilerplate repetition...", "length")
                if self.extract_attempts == 2:
                    assert "Keep your summary concise" in messages[-1]["content"]
                return ChatResult("Concise key facts preserved.", "stop")
            return ChatResult("The chapter summarizes key facts clearly.", "stop")

    client = TruncateOnceExtractClient()
    result = PyramidExecutor(WhitespaceCounter(), client).execute(
        plan,
        chunks=chunks,
        constitution=constitution,
        output_dir=tmp_path / "concise-extract-retry",
    )

    assert client.extract_attempts == len(chunks) + 1
    assert "Concise key facts preserved." in result.outputs_by_node.values()


def test_checker_parses_json_with_trailing_commentary():
    parsed = SummaryQualityController._parse_json(
        '{"reviewed_units": [], "claims": [], "requirements": [], "verified_sources": [], "findings": []}\nDone.'
    )
    assert parsed["claims"] == []
    assert parsed["findings"] == []
