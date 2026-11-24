import json
import pytest

from src.models.schemas import (
    BookCategory,
    L0Chunk,
    L0ChunkMeta,
    ModelContextProfile,
    PyramidNodePlan,
    PyramidPlan,
    TaskConstitution,
    TaskContextBudget,
    SummaryMode,
)
from src.phase2_summary.pyramid_executor import PyramidExecutor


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
