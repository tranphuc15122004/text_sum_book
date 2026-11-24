"""Execute Process v2 plans with exact prompt checks and local branch replanning."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from math import ceil
from pathlib import Path
from typing import Protocol

from src.llm.pyramid_prompts import PyramidPromptBuilder
from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import (
    ChapterManifest,
    L0Chunk,
    PyramidExecutionPlan,
    PyramidNodePlan,
    PyramidPlan,
    SectionBudget,
    SummaryMode,
    TaskConstitution,
)


class PromptTokenCounter(Protocol):
    def count_text(self, text: str) -> int: ...

    def count_messages(self, messages: list[dict[str, str]]) -> int: ...


class ChatClient(Protocol):
    def chat(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> str: ...


class SummaryExecutionError(RuntimeError):
    """Raised when a planned node cannot be rendered within its measured token cap."""


@dataclass(slots=True)
class SummaryExecutionResult:
    final_text: str
    execution_plan: PyramidExecutionPlan
    outputs_by_node: dict[str, str]
    metadata_by_node: dict[str, dict[str, object]]
    warnings: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _State:
    plan: PyramidPlan
    manifest: ChapterManifest | None
    chunks: dict[str, L0Chunk]
    constitution: TaskConstitution
    output_dir: Path
    node_by_id: dict[str, PyramidNodePlan]
    results: dict[str, str]
    metadata_by_node: dict[str, dict[str, object]]
    execution: PyramidExecutionPlan
    output_node_ids: list[str]
    warnings: list[str]


class PyramidExecutor:
    def __init__(self, counter: PromptTokenCounter, client: ChatClient) -> None:
        self.counter = counter
        self.client = client
        self.prompts = PyramidPromptBuilder()

    def execute(
        self,
        plan: PyramidPlan,
        *,
        chunks: dict[str, L0Chunk],
        constitution: TaskConstitution,
        output_dir: Path,
        manifest: ChapterManifest | None = None,
    ) -> SummaryExecutionResult:
        expected_sources = set(plan.source_chunk_ids)
        if set(chunks) != expected_sources:
            raise SummaryExecutionError("loaded L0 chunks do not match the Process pyramid plan")
        if manifest is not None and manifest.source_chunk_ids != plan.source_chunk_ids:
            raise SummaryExecutionError("chapter manifest source order does not match the Process pyramid plan")
        output_dir.mkdir(parents=True, exist_ok=True)
        plan_fingerprint = hashlib.sha256(
            plan.model_dump_json(exclude_none=False).encode("utf-8")
        ).hexdigest()
        execution = PyramidExecutionPlan(
            process_plan_fingerprint=plan_fingerprint,
            nodes=list(plan.nodes),
            output_node_ids=list(plan.output_node_ids or ([plan.outline_node_id] if plan.outline_node_id else [])),
        )
        state = _State(
            plan=plan,
            manifest=manifest,
            chunks=chunks,
            constitution=constitution,
            output_dir=output_dir,
            node_by_id={node.node_id: node for node in plan.nodes},
            results={},
            metadata_by_node={},
            execution=execution,
            output_node_ids=list(plan.output_node_ids),
            warnings=list(plan.warnings),
        )

        for node in self._topological_nodes(plan):
            output, metadata = self._execute_node(node, state)
            state.results[node.node_id] = output
            state.metadata_by_node[node.node_id] = metadata
            state.execution.result_fingerprints[node.node_id] = str(metadata["fingerprint"])
            if node.node_id == plan.outline_node_id:
                self._execute_synthesized_sections(output, state)

        final_text = self._assemble(state)
        self._validate_final_text(final_text, state)
        state.execution.nodes = list(state.node_by_id.values())
        state.execution.output_node_ids = list(state.output_node_ids)
        state.execution.max_intermediate_levels = max(
            (node.level for node in state.execution.nodes if node.operation == "merge"),
            default=0,
        )
        self._write_final_artifacts(final_text, state)
        return SummaryExecutionResult(
            final_text=final_text,
            execution_plan=state.execution,
            outputs_by_node=state.results,
            metadata_by_node=state.metadata_by_node,
            warnings=list(dict.fromkeys(state.warnings)),
        )

    @staticmethod
    def _topological_nodes(plan: PyramidPlan) -> list[PyramidNodePlan]:
        by_id = {node.node_id: node for node in plan.nodes}
        seen: set[str] = set()
        ordered: list[PyramidNodePlan] = []

        def visit(node_id: str) -> None:
            if node_id in seen:
                return
            for child_id in by_id[node_id].child_ids:
                visit(child_id)
            seen.add(node_id)
            ordered.append(by_id[node_id])

        for node in plan.nodes:
            visit(node.node_id)
        return ordered

    def _execute_node(self, node: PyramidNodePlan, state: _State) -> tuple[str, dict[str, object]]:
        if node.operation == "compose" and node.prompt_version != PyramidPromptBuilder.PROMPT_VERSIONS["outline"]:
            part_count = self._output_part_count(node, state)
            if part_count > 1:
                return self._execute_output_parts(node, part_count, state)
        effective_node = node
        if node.operation == "extract":
            messages = self._render_extract(node, state)
        else:
            effective_node, messages = self._fit_node(node, state)
        input_tokens = self.counter.count_messages(messages)
        input_cap = self._node_input_cap(effective_node, state)
        if input_tokens > input_cap:
            raise SummaryExecutionError(
                f"{effective_node.node_id} prompt uses {input_tokens} tokens, above its {input_cap}-token cap"
            )
        fingerprint = self._prompt_fingerprint(effective_node, messages, state)
        cached = self._read_cached(effective_node, fingerprint, state)
        if cached is not None:
            output, metadata = cached
            state.warnings.append(f"reused_cached_node:{effective_node.node_id}")
            return output, metadata

        try:
            output = self.client.chat(
                messages,
                max_output_tokens=effective_node.reserved_output_tokens,
            ).strip()
        except Exception as error:
            raise SummaryExecutionError(f"model request failed for {effective_node.node_id}: {error}") from error
        if not output:
            raise SummaryExecutionError(f"model returned an empty output for {effective_node.node_id}")
        output_tokens = self.counter.count_text(output)
        metadata: dict[str, object] = {
            "node_id": effective_node.node_id,
            "operation": effective_node.operation,
            "prompt_version": effective_node.prompt_version,
            "fingerprint": fingerprint,
            "actual_input_tokens": input_tokens,
            "actual_output_tokens": output_tokens,
            "reserved_output_tokens": effective_node.reserved_output_tokens,
            "source_chunk_ids": effective_node.source_chunk_ids,
            "chapter_ids": effective_node.chapter_ids,
            "protected_source_refs": effective_node.protected_source_refs,
            "deferred_source_refs": effective_node.deferred_source_refs,
            "verified_source_refs": [],
        }
        if output_tokens > effective_node.reserved_output_tokens:
            state.warnings.append(f"output_exceeded_reservation:{effective_node.node_id}")
        self._write_node_artifact(effective_node, output, metadata, state.output_dir)
        return output, metadata

    def _output_part_count(self, node: PyramidNodePlan, state: _State) -> int:
        request_cap = state.plan.profile.task_budgets["compose"].max_new_tokens
        if state.constitution.length_unit_priority == "tokens":
            total_tokens = node.token_max or state.constitution.target_token_max or request_cap
            return max(1, ceil(total_tokens / request_cap))
        total_max = node.word_max or state.constitution.per_section_word_max
        max_words_per_request = max(1, int(request_cap / 1.5))
        return max(1, ceil(total_max / max_words_per_request))

    def _execute_output_parts(
        self,
        node: PyramidNodePlan,
        part_count: int,
        state: _State,
    ) -> tuple[str, dict[str, object]]:
        task_cap = state.plan.profile.task_budgets["compose"].max_new_tokens
        total_min = node.word_min if node.word_min is not None else state.constitution.per_section_word_min
        total_max = node.word_max if node.word_max is not None else state.constitution.per_section_word_max
        minima = self._allocate(total_min, [1] * part_count, [0] * part_count)
        maxima = self._allocate(total_max, [1] * part_count, minima)
        token_minima: list[int | None] = [None] * part_count
        token_maxima: list[int | None] = [None] * part_count
        if state.constitution.length_unit_priority == "tokens":
            total_token_min = node.token_min or state.constitution.target_token_min or part_count
            total_token_max = node.token_max or state.constitution.target_token_max or task_cap * part_count
            total_token_min = max(total_token_min, part_count)
            token_minima = self._allocate(total_token_min, [1] * part_count, [1] * part_count)
            token_maxima = self._allocate(total_token_max, [1] * part_count, token_minima)
        outputs: list[str] = []
        part_metadata: list[dict[str, object]] = []
        previous_id: str | None = None
        for index in range(part_count):
            child_ids = list(node.child_ids)
            if previous_id is not None:
                child_ids.append(previous_id)
            part_id = f"{node.node_id}_part_{index + 1:02d}"
            reserve = min(
                task_cap,
                max(1, token_maxima[index] if token_maxima[index] is not None else ceil(maxima[index] * 1.5)),
            )
            part_node = node.model_copy(
                update={
                    "node_id": part_id,
                    "child_ids": child_ids,
                    "reserved_output_tokens": reserve,
                    "estimated_output_tokens": reserve,
                    "word_min": minima[index],
                    "word_max": maxima[index],
                    "token_min": token_minima[index],
                    "token_max": token_maxima[index],
                    "section_title": (
                        f"{node.section_title or node.section_id or node.node_id} "
                        f"(Part {index + 1} of {part_count}; continue without repeating the previous part)"
                    ),
                    "route_reason": "final section length requires multiple bounded output requests",
                }
            )
            state.node_by_id[part_id] = part_node
            state.execution.nodes.append(part_node)
            output, metadata = self._execute_node(part_node, state)
            state.results[part_id] = output
            state.metadata_by_node[part_id] = metadata
            state.execution.result_fingerprints[part_id] = str(metadata["fingerprint"])
            outputs.append(output)
            part_metadata.append(metadata)
            previous_id = part_id

        combined = "\n\n".join(outputs).strip()
        combined_fingerprint = hashlib.sha256(
            "".join(str(item["fingerprint"]) for item in part_metadata).encode("utf-8")
        ).hexdigest()
        metadata: dict[str, object] = {
            "node_id": node.node_id,
            "operation": node.operation,
            "prompt_version": node.prompt_version,
            "fingerprint": combined_fingerprint,
            "actual_input_tokens": sum(int(item["actual_input_tokens"]) for item in part_metadata),
            "actual_output_tokens": self.counter.count_text(combined),
            "reserved_output_tokens": sum(int(item["reserved_output_tokens"]) for item in part_metadata),
            "output_part_count": part_count,
            "output_part_node_ids": [str(item["node_id"]) for item in part_metadata],
            "source_chunk_ids": node.source_chunk_ids,
            "chapter_ids": node.chapter_ids,
            "protected_source_refs": node.protected_source_refs,
            "deferred_source_refs": node.deferred_source_refs,
            "verified_source_refs": [],
        }
        self._write_node_artifact(node, combined, metadata, state.output_dir)
        return combined, metadata

    def _fit_node(self, node: PyramidNodePlan, state: _State) -> tuple[PyramidNodePlan, list[dict[str, str]]]:
        current = node
        while True:
            messages = self._render_aggregate(current, current.child_ids, state)
            input_tokens = self.counter.count_messages(messages)
            if input_tokens <= self._node_input_cap(current, state):
                return current, messages
            level = self._next_reduction_level(current, state)
            reduced_children = self._replan_children(current.child_ids, level, state)
            if reduced_children == current.child_ids:
                raise SummaryExecutionError(f"{current.node_id} cannot be reduced without dropping source content")
            state.execution.revision += 1
            state.execution.replan_reasons.append(
                f"revision {state.execution.revision}: actual child outputs exceeded {current.node_id} budget"
            )
            current = current.model_copy(update={"child_ids": reduced_children})
            current = self._refresh_aggregates(current, state)
            state.node_by_id[current.node_id] = current
            state.execution.nodes = list(state.node_by_id.values())

    def _replan_children(self, child_ids: list[str], level: int, state: _State) -> list[str]:
        budget = state.plan.profile.task_budgets["merge"]
        groups: list[list[str]] = []
        pending: list[str] = []
        for child_id in child_ids:
            candidate = pending + [child_id]
            if len(candidate) == 1:
                if not self._merge_prompt_fits(candidate, state):
                    raise SummaryExecutionError(
                        f"child {child_id} alone exceeds the measured merge prompt cap"
                    )
                pending = candidate
                continue
            if self._merge_prompt_fits(candidate, state):
                pending = candidate
                continue
            groups.append(pending)
            pending = [child_id]
            if not self._merge_prompt_fits(pending, state):
                raise SummaryExecutionError(
                    f"child {child_id} alone exceeds the measured merge prompt cap"
                )
        if pending:
            groups.append(pending)

        if len(groups) == len(child_ids) and all(len(group) == 1 for group in groups):
            raise SummaryExecutionError("adaptive grouping cannot reduce the overflowing branch")

        reduced: list[str] = []
        for group in groups:
            if len(group) == 1:
                reduced.extend(group)
                continue
            reserve = self._merge_output_reservation(group, budget.max_new_tokens, state)
            input_cap = min(budget.max_input_tokens, state.plan.profile.endpoint_context_tokens - reserve)
            children = self._child_payloads(group, state)
            protected = self._refs(group, state, "protected_source_refs")
            deferred = self._refs(group, state, "deferred_source_refs")
            messages = self.prompts.build_merge(
                children,
                state.constitution,
                protected_source_refs=protected,
                deferred_source_refs=deferred,
            )
            input_tokens = self.counter.count_messages(messages)
            if input_tokens > input_cap:
                raise SummaryExecutionError("adaptive merge group exceeds its measured context cap")
            node_id = f"L{level}_dynamic_merge_{state.execution.revision:02d}_{len(state.node_by_id) + 1:05d}"
            chunk_ids = self._ordered_unique(
                chunk_id
                for member in group
                for chunk_id in state.node_by_id[member].source_chunk_ids
            )
            chapter_ids = self._ordered_chapters(
                chapter_id
                for member in group
                for chapter_id in state.node_by_id[member].chapter_ids
            )
            node = PyramidNodePlan(
                node_id=node_id,
                operation="merge",
                prompt_version=state.plan.profile.prompt_versions.get("merge", "merge_v2"),
                child_ids=list(group),
                source_chunk_ids=chunk_ids,
                chapter_ids=chapter_ids,
                protected_source_refs=protected,
                deferred_source_refs=deferred,
                requirement_ids=list(dict.fromkeys(
                    item for member in group for item in state.node_by_id[member].requirement_ids
                )),
                input_cap=input_cap,
                estimated_input_tokens=input_tokens,
                reserved_output_tokens=reserve,
                estimated_output_tokens=reserve,
                level=level,
                route_reason="Summary replanned this branch from actual rendered child outputs",
            )
            state.node_by_id[node_id] = node
            state.execution.nodes.append(node)
            output, metadata = self._execute_node(node, state)
            state.results[node_id] = output
            state.metadata_by_node[node_id] = metadata
            state.execution.result_fingerprints[node_id] = str(metadata["fingerprint"])
            reduced.append(node_id)
        return reduced

    def _merge_prompt_fits(self, child_ids: list[str], state: _State) -> bool:
        budget = state.plan.profile.task_budgets["merge"]
        reserve = self._merge_output_reservation(child_ids, budget.max_new_tokens, state)
        input_cap = min(budget.max_input_tokens, state.plan.profile.endpoint_context_tokens - reserve)
        messages = self.prompts.build_merge(
            self._child_payloads(child_ids, state),
            state.constitution,
            protected_source_refs=self._refs(child_ids, state, "protected_source_refs"),
            deferred_source_refs=self._refs(child_ids, state, "deferred_source_refs"),
        )
        return self.counter.count_messages(messages) <= input_cap

    def _merge_output_reservation(self, child_ids: list[str], task_max: int, state: _State) -> int:
        child_tokens = sum(self.counter.count_text(state.results[child_id]) for child_id in child_ids)
        return min(task_max, max(32, ceil(child_tokens * 0.55)))

    def _render_extract(self, node: PyramidNodePlan, state: _State) -> list[dict[str, str]]:
        if len(node.source_chunk_ids) != 1 or node.source_chunk_ids[0] not in state.chunks:
            raise SummaryExecutionError(f"extract node {node.node_id} has an invalid L0 source")
        chunk = state.chunks[node.source_chunk_ids[0]]
        return self.prompts.build_extract(
            chunk.content,
            chunk.context_envelope,
            state.constitution,
            protected_source_refs=node.protected_source_refs,
            deferred_source_refs=node.deferred_source_refs,
        )

    def _render_aggregate(
        self,
        node: PyramidNodePlan,
        child_ids: list[str],
        state: _State,
    ) -> list[dict[str, str]]:
        children = self._child_payloads(child_ids, state)
        protected = self._refs(child_ids, state, "protected_source_refs")
        deferred = self._refs(child_ids, state, "deferred_source_refs")
        if node.prompt_version == PyramidPromptBuilder.PROMPT_VERSIONS["outline"]:
            chapter_ids = state.manifest.chapters if state.manifest is not None else []
            known_chapter_ids = [entry.chapter_id for entry in chapter_ids] or node.chapter_ids
            return self.prompts.build_outline(children, state.constitution, known_chapter_ids)
        if node.operation == "merge":
            return self.prompts.build_merge(
                children,
                state.constitution,
                protected_source_refs=protected,
                deferred_source_refs=deferred,
            )
        return self.prompts.build_compose(
            node.section_title or "Book summary",
            children,
            state.constitution,
            word_min=node.word_min or state.constitution.per_section_word_min,
            word_max=node.word_max or state.constitution.per_section_word_max,
            token_min=node.token_min,
            token_max=node.token_max,
            protected_source_refs=protected,
            deferred_source_refs=deferred,
        )

    def _node_input_cap(self, node: PyramidNodePlan, state: _State) -> int:
        task_name = "extract" if node.operation == "extract" else "merge" if node.operation == "merge" else "compose"
        budget = state.plan.profile.task_budgets[task_name]
        cap = min(budget.max_input_tokens, node.input_cap or budget.max_input_tokens)
        if node.reserved_output_tokens:
            cap = min(cap, state.plan.profile.endpoint_context_tokens - node.reserved_output_tokens)
        return cap

    def _refresh_aggregates(self, node: PyramidNodePlan, state: _State) -> PyramidNodePlan:
        children = [state.node_by_id[child_id] for child_id in node.child_ids]
        source_ids = {chunk_id for child in children for chunk_id in child.source_chunk_ids}
        source_order = state.plan.source_chunk_ids
        chapter_ids = {chapter_id for child in children for chapter_id in child.chapter_ids}
        if state.manifest is not None:
            chapter_order = [entry.chapter_id for entry in state.manifest.chapters]
        else:
            chapter_order = sorted(chapter_ids)
        updates = {
            "source_chunk_ids": [chunk_id for chunk_id in source_order if chunk_id in source_ids],
            "chapter_ids": [chapter_id for chapter_id in chapter_order if chapter_id in chapter_ids],
            "protected_source_refs": list(dict.fromkeys(
                ref for child in children for ref in child.protected_source_refs
            )),
            "deferred_source_refs": list(dict.fromkeys(
                ref for child in children for ref in child.deferred_source_refs
            )),
            "requirement_ids": list(dict.fromkeys(
                requirement_id for child in children for requirement_id in child.requirement_ids
            )),
        }
        return node.model_copy(update=updates)

    def _next_reduction_level(self, node: PyramidNodePlan, state: _State) -> int:
        if node.operation == "merge":
            return node.level + 1
        child_level = max((state.node_by_id[child].level for child in node.child_ids), default=0)
        return child_level + 1

    def _child_payloads(self, child_ids: list[str], state: _State) -> list[dict[str, str]]:
        try:
            return [{"id": child_id, "text": state.results[child_id]} for child_id in child_ids]
        except KeyError as error:
            raise SummaryExecutionError(f"summary child {error.args[0]} has not been executed") from error

    def _refs(self, child_ids: list[str], state: _State, key: str) -> list[str]:
        values = []
        for child_id in child_ids:
            values.extend(getattr(state.node_by_id[child_id], key))
        return list(dict.fromkeys(values))

    @staticmethod
    def _ordered_unique(values) -> list:
        return list(dict.fromkeys(values))

    @staticmethod
    def _ordered_chapters(values) -> list[int]:
        return sorted(set(values))

    @staticmethod
    def _prompt_fingerprint(
        node: PyramidNodePlan,
        messages: list[dict[str, str]],
        state: _State,
    ) -> str:
        payload = {
            "profile": state.plan.profile_fingerprint,
            "node_id": node.node_id,
            "operation": node.operation,
            "prompt_version": node.prompt_version,
            "reserved_output_tokens": node.reserved_output_tokens,
            "messages": messages,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()

    def _read_cached(
        self,
        node: PyramidNodePlan,
        fingerprint: str,
        state: _State,
    ) -> tuple[str, dict[str, object]] | None:
        path = self._node_path(node, state.output_dir)
        if not path.is_file() or path.is_symlink():
            return None
        try:
            metadata = StaticMemoryManager.read_frontmatter(path)
            content = path.read_text(encoding="utf-8")
            marker = content.find("\n---\n", 4)
            body = content[marker + len("\n---\n") :].strip() if marker >= 0 else ""
            if metadata.get("fingerprint") != fingerprint or not body:
                return None
            return body, metadata
        except (OSError, ValueError):
            return None

    def _write_node_artifact(
        self,
        node: PyramidNodePlan,
        output: str,
        metadata: dict[str, object],
        output_dir: Path,
    ) -> None:
        StaticMemoryManager._write_markdown(self._node_path(node, output_dir), metadata, output)

    @staticmethod
    def _node_path(node: PyramidNodePlan, output_dir: Path) -> Path:
        if node.operation == "extract":
            folder = "L1_chunk_summaries"
        elif node.operation == "merge":
            folder = "reductions"
        else:
            folder = "L4_drafts"
        safe_node_id = re.sub(r"[^A-Za-z0-9_.-]", "_", node.node_id)
        return output_dir / "pyramid" / folder / f"{safe_node_id}.md"

    def _execute_synthesized_sections(self, outline_text: str, state: _State) -> None:
        outline = self._parse_outline(outline_text, state)
        sections = outline["sections"]
        chapter_weights = self._chapter_weights(state)
        weights = [
            max(1, sum(chapter_weights.get(chapter_id, 1) for chapter_id in section["chapter_ids"]))
            for section in sections
        ]
        count = len(sections)
        min_total = max(state.constitution.target_word_min, count)
        max_total = max(state.constitution.target_word_max, min_total)
        minima = self._allocate(min_total, weights, [1] * count)
        maxima = self._allocate(max_total, weights, minima)
        token_minima: list[int | None] = [None] * count
        token_maxima: list[int | None] = [None] * count
        if state.constitution.length_unit_priority == "tokens":
            total_token_min = max(state.constitution.target_token_min or count, count)
            total_token_max = state.constitution.target_token_max or total_token_min
            if total_token_max < count:
                raise SummaryExecutionError("token output cap cannot provide one token per synthesized section")
            token_minima = self._allocate(total_token_min, weights, [1] * count)
            token_maxima = self._allocate(total_token_max, weights, token_minima)
        extracts = [node for node in state.plan.nodes if node.operation == "extract"]
        generated_ids: list[str] = []
        for index, (section, word_min, word_max, token_min, token_max) in enumerate(
            zip(sections, minima, maxima, token_minima, token_maxima, strict=True),
            1,
        ):
            section_chapters = set(section["chapter_ids"])
            child_ids = [
                node.node_id for node in extracts if set(node.chapter_ids) & section_chapters
            ]
            if not child_ids:
                raise SummaryExecutionError(f"outline section {section['section_id']} has no source nodes")
            section_id = f"L4_synth_{index:02d}"
            section_node = PyramidNodePlan(
                node_id=section_id,
                operation="compose",
                prompt_version=state.plan.profile.prompt_versions.get("compose", "compose_v3"),
                child_ids=child_ids,
                source_chunk_ids=self._ordered_unique(
                    chunk_id for child_id in child_ids for chunk_id in state.node_by_id[child_id].source_chunk_ids
                ),
                chapter_ids=section["chapter_ids"],
                protected_source_refs=self._refs(child_ids, state, "protected_source_refs"),
                deferred_source_refs=self._refs(child_ids, state, "deferred_source_refs"),
                requirement_ids=[item["id"] for item in state.constitution.user_requirements],
                input_cap=state.plan.profile.task_budgets["compose"].max_input_tokens,
                estimated_input_tokens=0,
                reserved_output_tokens=(
                    min(state.plan.profile.task_budgets["compose"].max_new_tokens, token_max)
                    if token_max is not None
                    else min(state.plan.profile.task_budgets["compose"].max_new_tokens, max(32, ceil(word_max * 1.5)))
                ),
                estimated_output_tokens=(
                    min(state.plan.profile.task_budgets["compose"].max_new_tokens, token_max)
                    if token_max is not None
                    else min(state.plan.profile.task_budgets["compose"].max_new_tokens, max(32, ceil(word_max * 1.5)))
                ),
                section_id=section_id,
                section_title=section["title"],
                word_min=word_min,
                word_max=word_max,
                token_min=token_min,
                token_max=token_max,
                route_reason=f"outline mapped this section to chapters {section['chapter_ids']}",
            )
            state.node_by_id[section_id] = section_node
            state.execution.nodes.append(section_node)
            output, metadata = self._execute_node(section_node, state)
            state.results[section_id] = output
            state.metadata_by_node[section_id] = metadata
            state.execution.result_fingerprints[section_id] = str(metadata["fingerprint"])
            generated_ids.append(section_id)
        state.output_node_ids = generated_ids

    def _parse_outline(self, text: str, state: _State) -> dict[str, object]:
        candidate = text.strip()
        if candidate.startswith("```"):
            candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", candidate, flags=re.IGNORECASE)
        try:
            outline = json.loads(candidate)
        except json.JSONDecodeError as error:
            raise SummaryExecutionError(f"outline response is not valid JSON: {error}") from error
        sections = outline.get("sections") if isinstance(outline, dict) else None
        if not isinstance(sections, list) or not 4 <= len(sections) <= 7:
            raise SummaryExecutionError("outline must contain 4 to 7 mapped sections")
        max_sections = (
            state.constitution.target_token_max
            if state.constitution.length_unit_priority == "tokens" and state.constitution.target_token_max is not None
            else state.constitution.target_word_max
        )
        if len(sections) > max(4, min(7, max_sections)):
            raise SummaryExecutionError("outline contains more sections than the requested output cap allows")
        known_chapters = set(self._chapter_weights(state))
        mapped: list[dict[str, object]] = []
        covered: set[int] = set()
        for index, raw in enumerate(sections, 1):
            if not isinstance(raw, dict):
                raise SummaryExecutionError("outline sections must be objects")
            title = raw.get("title")
            section_id = raw.get("section_id") or f"synth_{index:02d}"
            chapter_ids = raw.get("chapter_ids")
            if not isinstance(title, str) or not title.strip() or not isinstance(chapter_ids, list) or not chapter_ids:
                raise SummaryExecutionError("each outline section needs a title and chapter_ids")
            try:
                normalized_ids = list(dict.fromkeys(int(value) for value in chapter_ids))
            except (TypeError, ValueError) as error:
                raise SummaryExecutionError("outline contains a non-integer chapter id") from error
            if set(normalized_ids) - known_chapters:
                raise SummaryExecutionError("outline refers to chapter ids absent from the manifest")
            covered.update(normalized_ids)
            mapped.append(
                {"section_id": str(section_id), "title": title.strip(), "chapter_ids": normalized_ids}
            )
        last_title = str(mapped[-1]["title"]).casefold()
        if "đại ý" not in last_title and "thông điệp" not in last_title:
            raise SummaryExecutionError("the final synthesized section must cover the book's central meaning")
        if covered != known_chapters:
            raise SummaryExecutionError("outline must map every source chapter at least once")
        return {"central_thesis": outline.get("central_thesis", ""), "sections": mapped}

    @staticmethod
    def _chapter_weights(state: _State) -> dict[int, int]:
        if state.manifest is not None:
            return {
                entry.chapter_id: max(
                    1,
                    sum(
                        state.chunks[chunk_id].metadata.body_token_count
                        for chunk_id in entry.chunk_ids
                    ),
                )
                for entry in state.manifest.chapters
            }
        weights: dict[int, int] = {}
        for chunk in state.chunks.values():
            weights[chunk.metadata.chapter_id] = weights.get(chunk.metadata.chapter_id, 0) + max(
                1, chunk.metadata.body_token_count
            )
        return weights

    @staticmethod
    def _allocate(total: int, weights: list[int], lower: list[int]) -> list[int]:
        if sum(lower) > total:
            raise SummaryExecutionError("global output budget cannot provide one unit for every synthesized section")
        remainder = total - sum(lower)
        total_weight = sum(weights) or len(weights)
        exact = [remainder * weight / total_weight for weight in weights]
        floors = [int(value) for value in exact]
        remaining = remainder - sum(floors)
        order = sorted(range(len(weights)), key=lambda index: (-(exact[index] - floors[index]), index))
        for index in order[:remaining]:
            floors[index] += 1
        return [lower[index] + floors[index] for index in range(len(weights))]

    def _assemble(self, state: _State) -> str:
        sections = []
        for node_id in state.output_node_ids:
            node = state.node_by_id[node_id]
            output = state.results[node_id]
            source_ids = ", ".join(node.source_chunk_ids)
            sections.append(f"## {node.section_title or node.node_id}\n\n{output}\n\n<!-- source: {source_ids} -->")
        if not sections:
            raise SummaryExecutionError("summary plan produced no final sections")
        return "\n\n".join(sections).rstrip() + "\n"

    def _validate_final_text(self, final_text: str, state: _State) -> None:
        if state.plan.mode is SummaryMode.QUICK_OVERVIEW and len(state.output_node_ids) != 4:
            state.warnings.append("hard_check_failed:overview_requires_four_sections")
        if state.plan.mode is SummaryMode.BOOK_STRUCTURE and state.manifest is not None:
            if len(state.output_node_ids) != len(state.manifest.chapters):
                state.warnings.append("hard_check_failed:chapter_section_count_mismatch")
        if state.plan.mode is SummaryMode.SYNTHESIZED_STRUCTURE and not 4 <= len(state.output_node_ids) <= 7:
            state.warnings.append("hard_check_failed:synthesized_section_count_out_of_range")
        visible_text = re.sub(r"<!--.*?-->", "", final_text, flags=re.DOTALL)
        if state.constitution.length_unit_priority == "tokens" and state.constitution.target_token_min is not None:
            measured = self.counter.count_text(visible_text)
            low = state.constitution.target_token_min
            high = state.constitution.target_token_max or low
        else:
            measured = len(re.findall(r"(?u)\b[\w]+(?:['’][\w]+)?\b", visible_text))
            low = state.constitution.target_word_min
            high = state.constitution.target_word_max
        if not low <= measured <= high:
            state.warnings.append(f"hard_check_failed:final_length_out_of_range:{measured}:{low}:{high}")

    def _write_final_artifacts(self, final_text: str, state: _State) -> None:
        StaticMemoryManager._write_json(
            state.output_dir / "pyramid/execution_plan.json",
            state.execution.model_dump(mode="json"),
        )
        StaticMemoryManager._write_markdown(
            state.output_dir / "pyramid/L4_drafts/L4_draft_v1.md",
            {
                "process_plan_fingerprint": state.execution.process_plan_fingerprint,
                "execution_revision": state.execution.revision,
                "source_node_ids": state.output_node_ids,
                "warnings": list(dict.fromkeys(state.warnings)),
            },
            final_text,
        )
