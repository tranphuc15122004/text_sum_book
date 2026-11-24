"""Deterministic, budget-aware construction of Process-to-Summary plans."""

from __future__ import annotations

from collections.abc import Sequence
from math import ceil
import re

from src.llm.pyramid_prompts import PyramidPromptBuilder
from src.models.schemas import (
    ChapterManifest,
    ChapterManifestEntry,
    ChapterNode,
    L0Chunk,
    ModelContextProfile,
    PyramidNodePlan,
    PyramidPlan,
    SectionBudget,
    SummaryMode,
    TaskConstitution,
)


class PromptTokenCounter:
    def count_text(self, text: str) -> int: ...

    def count_messages(self, messages: list[dict[str, str]]) -> int: ...


class PyramidPlanningError(ValueError):
    """Raised when no valid route fits the active model context profile."""


class AdaptivePyramidPlanner:
    def __init__(self, counter: PromptTokenCounter) -> None:
        self.counter = counter
        self.prompts = PyramidPromptBuilder()

    def plan(
        self,
        chapters: list[ChapterNode],
        chunks: list[L0Chunk],
        constitution: TaskConstitution,
        profile: ModelContextProfile,
        *,
        chunk_target_tokens_by_chapter: dict[int, int] | None = None,
        chunk_target_reasons: dict[int, str] | None = None,
    ) -> tuple[PyramidPlan, ChapterManifest]:
        required_tasks = {"extract", "merge", "compose"}
        missing_tasks = required_tasks - profile.task_budgets.keys()
        if missing_tasks:
            raise PyramidPlanningError(f"context profile is missing task budgets: {', '.join(sorted(missing_tasks))}")
        if not chapters:
            raise PyramidPlanningError("cannot plan a pyramid without chapters")

        chapter_ids = [chapter.chapter_id for chapter in chapters]
        if len(chapter_ids) != len(set(chapter_ids)):
            raise PyramidPlanningError("chapter ids must be unique")
        known_chapters = set(chapter_ids)
        if any(chunk.metadata.chapter_id not in known_chapters for chunk in chunks):
            raise PyramidPlanningError("an L0 chunk refers to a chapter missing from the chapter manifest")
        chunk_ids = [chunk.metadata.node_id for chunk in chunks]
        if len(chunk_ids) != len(set(chunk_ids)):
            raise PyramidPlanningError("L0 chunk node ids must be unique")
        if not chunks:
            raise PyramidPlanningError("cannot plan a pyramid without L0 chunks")

        manifest = self._chapter_manifest(chapters, chunks)
        node_by_id: dict[str, PyramidNodePlan] = {}
        chunk_by_id = {chunk.metadata.node_id: chunk for chunk in chunks}
        extract_ids: list[str] = []
        source_order = [chunk.metadata.node_id for chunk in chunks]

        for chunk in chunks:
            task_budget = profile.task_budgets["extract"]
            output_tokens = min(
                task_budget.max_new_tokens,
                max(32, ceil(chunk.metadata.body_token_count * 0.30)),
            )
            input_cap = self._input_cap(profile, task_budget.max_input_tokens, output_tokens)
            messages = self.prompts.build_extract(
                chunk.content,
                chunk.context_envelope,
                constitution,
                protected_source_refs=chunk.metadata.protected_source_refs,
                deferred_source_refs=chunk.metadata.deferred_source_refs,
            )
            input_tokens = self.counter.count_messages(messages)
            if input_tokens > input_cap:
                raise PyramidPlanningError(
                    f"extract prompt for {chunk.metadata.node_id} needs {input_tokens} tokens; cap is {input_cap}"
                )
            node = PyramidNodePlan(
                node_id=f"L1_{chunk.metadata.node_id}",
                operation="extract",
                prompt_version=profile.prompt_versions.get("extract", "extract_v1"),
                source_chunk_ids=[chunk.metadata.node_id],
                chapter_ids=[chunk.metadata.chapter_id],
                protected_source_refs=list(chunk.metadata.protected_source_refs),
                deferred_source_refs=list(chunk.metadata.deferred_source_refs),
                requirement_ids=[item["id"] for item in constitution.user_requirements],
                input_cap=input_cap,
                estimated_input_tokens=input_tokens,
                reserved_output_tokens=output_tokens,
                estimated_output_tokens=output_tokens,
                route_reason="one source-ordered extraction node per Process L0 chunk",
            )
            node_by_id[node.node_id] = node
            extract_ids.append(node.node_id)

        compose_targets: list[str] = []
        outline_node_id: str | None = None
        if constitution.mode is SummaryMode.BOOK_STRUCTURE:
            budgets = self._section_budgets(constitution, chapters)
            for chapter, section_budget in zip(chapters, budgets, strict=True):
                child_ids = [
                    node_id
                    for node_id in extract_ids
                    if node_by_id[node_id].chapter_ids == [chapter.chapter_id]
                ]
                reduced = self._reduce_until_fit(
                    child_ids,
                    node_by_id,
                    chunk_by_id,
                    profile,
                    constitution,
                    section_budget=section_budget,
                    chapter_ids=[chapter.chapter_id],
                    source_order=source_order,
                )
                node = self._compose_node(
                    node_id=f"L4_{section_budget.section_id}",
                    children=reduced,
                    node_by_id=node_by_id,
                    profile=profile,
                    constitution=constitution,
                    source_order=source_order,
                    section_budget=section_budget,
                    chapter_ids=[chapter.chapter_id],
                )
                node_by_id[node.node_id] = node
                compose_targets.append(node.node_id)
        elif constitution.mode is SummaryMode.QUICK_OVERVIEW:
            section_budgets = self._section_budgets(constitution, chapters)
            reduced = self._reduce_until_fit(
                extract_ids,
                node_by_id,
                chunk_by_id,
                profile,
                constitution,
                section_budget=None,
                chapter_ids=chapter_ids,
                source_order=source_order,
                compose_budgets=section_budgets,
            )
            for section_budget in section_budgets:
                node = self._compose_node(
                    node_id=f"L4_{section_budget.section_id}",
                    children=reduced,
                    node_by_id=node_by_id,
                    profile=profile,
                    constitution=constitution,
                    source_order=source_order,
                    section_budget=section_budget,
                    chapter_ids=chapter_ids,
                )
                node_by_id[node.node_id] = node
                compose_targets.append(node.node_id)
        else:
            reduced = self._reduce_until_fit(
                extract_ids,
                node_by_id,
                chunk_by_id,
                profile,
                constitution,
                section_budget=None,
                chapter_ids=chapter_ids,
                source_order=source_order,
                outline=True,
            )
            outline_budget = profile.task_budgets["compose"]
            reserve = min(outline_budget.max_new_tokens, max(64, min(320, outline_budget.max_new_tokens)))
            input_cap = self._input_cap(profile, outline_budget.max_input_tokens, reserve)
            messages = self.prompts.build_outline(
                self._placeholder_children(reduced, node_by_id),
                constitution,
                chapter_ids,
            )
            input_tokens = self.counter.count_messages(messages)
            if input_tokens > input_cap:
                raise PyramidPlanningError("outline prompt does not fit within the measured context profile")
            outline_node = self._aggregate_node(
                node_id="L4_outline",
                operation="compose",
                prompt_version=profile.prompt_versions.get("outline", "outline_v2"),
                children=reduced,
                node_by_id=node_by_id,
                source_order=source_order,
                chapter_ids=chapter_ids,
                input_cap=input_cap,
                input_tokens=input_tokens,
                reserved_output_tokens=reserve,
                estimated_output_tokens=reserve,
                level=0,
                route_reason="outline is planned from all source-ordered evidence nodes",
            )
            node_by_id[outline_node.node_id] = outline_node
            outline_node_id = outline_node.node_id

        plan = PyramidPlan(
            mode=constitution.mode,
            profile=profile,
            profile_fingerprint=profile.fingerprint(),
            source_chunk_ids=source_order,
            nodes=list(node_by_id.values()),
            output_node_ids=compose_targets,
            outline_node_id=outline_node_id,
            max_intermediate_levels=max(
                (node.level for node in node_by_id.values() if node.operation == "merge"),
                default=0,
            ),
            chunk_target_tokens_by_chapter=dict(chunk_target_tokens_by_chapter or {}),
            chunk_target_reasons=dict(chunk_target_reasons or {}),
            warnings=["context_profile_provisional"] if profile.status == "provisional" else [],
        )
        self._validate_source_coverage(plan, manifest)
        return plan, manifest

    def chunk_targets(
        self,
        chapters: list[ChapterNode],
        constitution: TaskConstitution,
        profile: ModelContextProfile,
        *,
        base_target_tokens: int,
    ) -> tuple[dict[int, int], dict[int, str]]:
        """Set chapter-specific L0 targets using context headroom and structure density."""
        task = profile.task_budgets.get("extract")
        if task is None:
            raise PyramidPlanningError("context profile is missing the extract task budget")
        output_reserve = min(task.max_new_tokens, 512)
        input_cap = self._input_cap(profile, task.max_input_tokens, output_reserve)
        minimal_messages = self.prompts.build_extract(
            "",
            "## Chunk Context Envelope\n- Position: planned source chunk.",
            constitution,
        )
        mandatory_tokens = self.counter.count_messages(minimal_messages)
        available_body = input_cap - mandatory_tokens - 48
        if available_body < 64:
            raise PyramidPlanningError(
                f"extract prompt leaves only {available_body} tokens for source text; at least 64 are required"
            )

        effective_base = min(base_target_tokens, available_body)
        targets: dict[int, int] = {}
        reasons: dict[int, str] = {}
        for chapter in chapters:
            lines = chapter.raw_text.splitlines()
            table_text = "\n".join(line for line in lines if line.strip().startswith("|"))
            total_tokens = max(1, self.counter.count_text(chapter.raw_text))
            table_tokens = self.counter.count_text(table_text)
            table_share = min(1.0, table_tokens / total_tokens)
            math_markers = len(re.findall(r"\\\(|\\\[|\\begin\{|\$\$|\$", chapter.raw_text))
            math_share = min(0.4, math_markers / total_tokens)
            source_tokens = total_tokens
            volume_factor = 0.90 if source_tokens >= effective_base * 8 else 1.08 if source_tokens <= effective_base * 1.5 else 1.0
            structure_factor = 1.0 / (1.0 + 1.25 * table_share + 0.45 * math_share)
            target = max(64, min(available_body, round(effective_base * volume_factor * structure_factor)))
            reason_parts = []
            if source_tokens >= effective_base * 8:
                reason_parts.append("large chapter uses smaller extraction units")
            elif source_tokens <= effective_base * 1.5:
                reason_parts.append("short chapter can use a wider extraction unit")
            if table_share >= 0.05:
                reason_parts.append("table density lowers the prose token share")
            if math_share >= 0.05:
                reason_parts.append("formula density lowers the prose token share")
            targets[chapter.chapter_id] = target
            reasons[chapter.chapter_id] = "; ".join(reason_parts) or "base target fits measured extract prompt headroom"
        return targets, reasons

    @staticmethod
    def _chapter_manifest(chapters: list[ChapterNode], chunks: list[L0Chunk]) -> ChapterManifest:
        chunks_by_chapter: dict[int, list[L0Chunk]] = {chapter.chapter_id: [] for chapter in chapters}
        for chunk in chunks:
            chunks_by_chapter[chunk.metadata.chapter_id].append(chunk)
        entries = []
        for order, chapter in enumerate(chapters, 1):
            chapter_chunks = chunks_by_chapter[chapter.chapter_id]
            entries.append(
                ChapterManifestEntry(
                    chapter_id=chapter.chapter_id,
                    order=order,
                    title=chapter.title,
                    inferred=chapter.inferred,
                    chunk_ids=[item.metadata.node_id for item in chapter_chunks],
                    protected_source_refs=list(
                        dict.fromkeys(ref for item in chapter_chunks for ref in item.metadata.protected_source_refs)
                    ),
                    deferred_source_refs=list(
                        dict.fromkeys(ref for item in chapter_chunks for ref in item.metadata.deferred_source_refs)
                    ),
                )
            )
        return ChapterManifest(
            chapters=entries,
            source_chunk_ids=[chunk.metadata.node_id for chunk in chunks],
        )

    @staticmethod
    def _section_budgets(
        constitution: TaskConstitution,
        chapters: list[ChapterNode],
    ) -> list[SectionBudget]:
        if constitution.section_budgets:
            return constitution.section_budgets
        if constitution.mode is SummaryMode.QUICK_OVERVIEW:
            titles = [
                ("overview", "Tổng quan và mục đích"),
                ("audience", "Đối tượng độc giả"),
                ("core_values", "Luận điểm và giá trị cốt lõi"),
                ("conclusion", "Kết luận"),
            ]
            return [
                SectionBudget(
                    section_id=section_id,
                    title=title,
                    weight=1,
                    word_min=constitution.per_section_word_min,
                    word_max=constitution.per_section_word_max,
                )
                for section_id, title in titles
            ]
        return [
            SectionBudget(
                section_id=f"chapter_{chapter.chapter_id:02d}",
                title=chapter.title,
                weight=max(1, chapter.word_count),
                word_min=constitution.per_section_word_min,
                word_max=constitution.per_section_word_max,
            )
            for chapter in chapters
        ]

    def _reduce_until_fit(
        self,
        child_ids: list[str],
        node_by_id: dict[str, PyramidNodePlan],
        chunk_by_id: dict[str, L0Chunk],
        profile: ModelContextProfile,
        constitution: TaskConstitution,
        *,
        section_budget: SectionBudget | None,
        chapter_ids: list[int],
        source_order: list[str],
        compose_budgets: list[SectionBudget] | None = None,
        outline: bool = False,
    ) -> list[str]:
        current = list(child_ids)
        task = profile.task_budgets["compose"]
        prompt_task = "outline" if outline else "compose"
        output_budgets = compose_budgets or ([section_budget] if section_budget is not None else [])
        if output_budgets:
            reserved = max(
                self._section_output_reservation(budget, constitution, task.max_new_tokens)
                for budget in output_budgets
            )
        elif outline:
            reserved = min(task.max_new_tokens, max(64, min(320, task.max_new_tokens)))
        else:
            reserved = min(task.max_new_tokens, 256)
        compose_cap = self._input_cap(profile, task.max_input_tokens, reserved)

        def target_fits() -> bool:
            if compose_budgets:
                return all(
                    self._target_prompt_fits(
                        current,
                        node_by_id,
                        constitution,
                        chapter_ids,
                        compose_cap,
                        prompt_task=prompt_task,
                        section_budget=budget,
                    )
                    for budget in compose_budgets
                )
            return self._target_prompt_fits(
                current,
                node_by_id,
                constitution,
                chapter_ids,
                compose_cap,
                prompt_task=prompt_task,
                section_budget=section_budget,
            )

        reduction_level = max(
            (node_by_id[node_id].level for node_id in current if node_by_id[node_id].operation == "merge"),
            default=0,
        )
        while not target_fits():
            reduced = self._group_for_merge(
                current,
                node_by_id,
                profile,
                constitution,
                chapter_ids,
                source_order,
                level=reduction_level + 1,
            )
            if reduced == current or len(reduced) >= len(current):
                break
            current = reduced
            reduction_level += 1

        if not target_fits():
            raise PyramidPlanningError(f"{prompt_task} prompt cannot fit within the measured context profile")
        return current

    def _group_for_merge(
        self,
        child_ids: list[str],
        node_by_id: dict[str, PyramidNodePlan],
        profile: ModelContextProfile,
        constitution: TaskConstitution,
        chapter_ids: list[int],
        source_order: list[str],
        *,
        level: int,
    ) -> list[str]:
        budget = profile.task_budgets["merge"]
        groups: list[list[str]] = []
        current: list[str] = []
        for child_id in child_ids:
            candidate = current + [child_id]
            if len(candidate) == 1:
                current = candidate
                continue
            if self._merge_group_fits(candidate, node_by_id, profile, constitution):
                current = candidate
                continue
            if len(current) > 1:
                groups.append(current)
                current = [child_id]
            else:
                groups.append(current)
                current = [child_id]
        if current:
            groups.append(current)

        output_ids: list[str] = []
        for group_index, group in enumerate(groups, 1):
            if len(group) == 1:
                output_ids.extend(group)
                continue
            reserve = self._merge_output_budget(group, node_by_id, budget.max_new_tokens)
            input_cap = self._input_cap(profile, budget.max_input_tokens, reserve)
            messages = self.prompts.build_merge(
                self._placeholder_children(group, node_by_id),
                constitution,
                protected_source_refs=self._refs(group, node_by_id, "protected_source_refs"),
                deferred_source_refs=self._refs(group, node_by_id, "deferred_source_refs"),
            )
            input_tokens = self.counter.count_messages(messages)
            if input_tokens > input_cap:
                raise PyramidPlanningError("merge prompt estimate exceeded the profile cap")
            node_id = f"L{level}_merge_{len(node_by_id) + 1:05d}"
            node = self._aggregate_node(
                node_id=node_id,
                operation="merge",
                prompt_version=profile.prompt_versions.get("merge", "merge_v2"),
                children=group,
                node_by_id=node_by_id,
                source_order=source_order,
                chapter_ids=self._ordered_chapter_ids(group, node_by_id, chapter_ids),
                input_cap=input_cap,
                input_tokens=input_tokens,
                reserved_output_tokens=reserve,
                estimated_output_tokens=reserve,
                level=level,
                route_reason="grouped consecutive child summaries to fit the measured merge prompt budget",
            )
            node_by_id[node.node_id] = node
            output_ids.append(node.node_id)
        return output_ids

    def _merge_group_fits(
        self,
        child_ids: list[str],
        node_by_id: dict[str, PyramidNodePlan],
        profile: ModelContextProfile,
        constitution: TaskConstitution,
    ) -> bool:
        budget = profile.task_budgets["merge"]
        reserve = self._merge_output_budget(child_ids, node_by_id, budget.max_new_tokens)
        input_cap = self._input_cap(profile, budget.max_input_tokens, reserve)
        messages = self.prompts.build_merge(
            self._placeholder_children(child_ids, node_by_id),
            constitution,
            protected_source_refs=self._refs(child_ids, node_by_id, "protected_source_refs"),
            deferred_source_refs=self._refs(child_ids, node_by_id, "deferred_source_refs"),
        )
        return self.counter.count_messages(messages) <= input_cap

    def _target_prompt_fits(
        self,
        child_ids: list[str],
        node_by_id: dict[str, PyramidNodePlan],
        constitution: TaskConstitution,
        chapter_ids: list[int],
        input_cap: int,
        *,
        prompt_task: str,
        section_budget: SectionBudget | None,
    ) -> bool:
        children = self._placeholder_children(child_ids, node_by_id)
        if prompt_task == "outline":
            messages = self.prompts.build_outline(children, constitution, chapter_ids)
        else:
            messages = self.prompts.build_compose(
                section_budget.title if section_budget else "Book overview",
                children,
                constitution,
                word_min=section_budget.word_min if section_budget else constitution.target_word_min,
                word_max=section_budget.word_max if section_budget else constitution.target_word_max,
                token_min=section_budget.token_min if section_budget else None,
                token_max=section_budget.token_max if section_budget else None,
                protected_source_refs=self._refs(child_ids, node_by_id, "protected_source_refs"),
                deferred_source_refs=self._refs(child_ids, node_by_id, "deferred_source_refs"),
            )
        return self.counter.count_messages(messages) <= input_cap

    def _compose_node(
        self,
        *,
        node_id: str,
        children: list[str],
        node_by_id: dict[str, PyramidNodePlan],
        profile: ModelContextProfile,
        constitution: TaskConstitution,
        source_order: list[str],
        section_budget: SectionBudget,
        chapter_ids: list[int],
    ) -> PyramidNodePlan:
        budget = profile.task_budgets["compose"]
        reserve = self._section_output_reservation(section_budget, constitution, budget.max_new_tokens)
        input_cap = self._input_cap(profile, budget.max_input_tokens, reserve)
        messages = self.prompts.build_compose(
            section_budget.title,
            self._placeholder_children(children, node_by_id),
            constitution,
            word_min=section_budget.word_min,
            word_max=section_budget.word_max,
            token_min=section_budget.token_min,
            token_max=section_budget.token_max,
            protected_source_refs=self._refs(children, node_by_id, "protected_source_refs"),
            deferred_source_refs=self._refs(children, node_by_id, "deferred_source_refs"),
        )
        input_tokens = self.counter.count_messages(messages)
        if input_tokens > input_cap:
            raise PyramidPlanningError(f"compose prompt for {section_budget.section_id} exceeds its profile cap")
        return self._aggregate_node(
            node_id=node_id,
            operation="compose",
            prompt_version=profile.prompt_versions.get("compose", "compose_v3"),
            children=children,
            node_by_id=node_by_id,
            source_order=source_order,
            chapter_ids=chapter_ids,
            input_cap=input_cap,
            input_tokens=input_tokens,
            reserved_output_tokens=reserve,
            estimated_output_tokens=reserve,
            level=0,
            section_id=section_budget.section_id,
            section_title=section_budget.title,
            word_min=section_budget.word_min,
            word_max=section_budget.word_max,
            token_min=section_budget.token_min,
            token_max=section_budget.token_max,
            route_reason="final section uses the smallest sufficient evidence branch",
        )

    def _aggregate_node(
        self,
        *,
        node_id: str,
        operation: str,
        prompt_version: str,
        children: list[str],
        node_by_id: dict[str, PyramidNodePlan],
        source_order: list[str],
        chapter_ids: list[int],
        input_cap: int,
        input_tokens: int,
        reserved_output_tokens: int,
        estimated_output_tokens: int,
        level: int,
        section_id: str | None = None,
        section_title: str | None = None,
        word_min: int | None = None,
        word_max: int | None = None,
        token_min: int | None = None,
        token_max: int | None = None,
        route_reason: str,
    ) -> PyramidNodePlan:
        chunk_ids = {
            chunk_id
            for child_id in children
            for chunk_id in node_by_id[child_id].source_chunk_ids
        }
        ordered_chunk_ids = [chunk_id for chunk_id in source_order if chunk_id in chunk_ids]
        return PyramidNodePlan(
            node_id=node_id,
            operation=operation,
            prompt_version=prompt_version,
            child_ids=list(children),
            source_chunk_ids=ordered_chunk_ids,
            chapter_ids=self._ordered_chapter_ids(children, node_by_id, chapter_ids),
            protected_source_refs=self._refs(children, node_by_id, "protected_source_refs"),
            deferred_source_refs=self._refs(children, node_by_id, "deferred_source_refs"),
            requirement_ids=list(dict.fromkeys(
                requirement_id
                for child_id in children
                for requirement_id in node_by_id[child_id].requirement_ids
            )),
            input_cap=input_cap,
            estimated_input_tokens=input_tokens,
            reserved_output_tokens=reserved_output_tokens,
            estimated_output_tokens=estimated_output_tokens,
            level=level,
            section_id=section_id,
            section_title=section_title,
            word_min=word_min,
            word_max=word_max,
            token_min=token_min,
            token_max=token_max,
            route_reason=route_reason,
        )

    def _placeholder_children(
        self,
        child_ids: list[str],
        node_by_id: dict[str, PyramidNodePlan],
    ) -> list[dict[str, str]]:
        return [
            {
                "id": child_id,
                "text": " ".join(["evidence"] * max(1, node_by_id[child_id].estimated_output_tokens)),
            }
            for child_id in child_ids
        ]

    @staticmethod
    def _refs(child_ids: list[str], node_by_id: dict[str, PyramidNodePlan], field: str) -> list[str]:
        return list(dict.fromkeys(ref for child_id in child_ids for ref in getattr(node_by_id[child_id], field)))

    @staticmethod
    def _ordered_chapter_ids(
        child_ids: list[str],
        node_by_id: dict[str, PyramidNodePlan],
        source_chapter_order: list[int],
    ) -> list[int]:
        found = {chapter_id for child_id in child_ids for chapter_id in node_by_id[child_id].chapter_ids}
        return [chapter_id for chapter_id in source_chapter_order if chapter_id in found]

    @staticmethod
    def _merge_output_budget(
        child_ids: list[str],
        node_by_id: dict[str, PyramidNodePlan],
        max_new_tokens: int,
    ) -> int:
        child_tokens = sum(node_by_id[child_id].estimated_output_tokens for child_id in child_ids)
        return min(max_new_tokens, max(32, ceil(child_tokens * 0.55)))

    @staticmethod
    def _section_output_reservation(
        budget: SectionBudget,
        constitution: TaskConstitution,
        max_new_tokens: int,
    ) -> int:
        if constitution.length_unit_priority == "tokens" and budget.token_max is not None:
            return min(max_new_tokens, max(1, budget.token_max))
        return min(max_new_tokens, max(32, ceil(budget.word_max * 1.5)))

    @staticmethod
    def _input_cap(profile: ModelContextProfile, task_cap: int, reserved_output_tokens: int) -> int:
        return min(task_cap, profile.endpoint_context_tokens - reserved_output_tokens)

    def _validate_source_coverage(self, plan: PyramidPlan, manifest: ChapterManifest) -> None:
        expected = set(manifest.source_chunk_ids)
        if set(plan.source_chunk_ids) != expected:
            raise PyramidPlanningError("pyramid plan source list does not match the chapter manifest")
        target_ids = plan.output_node_ids or ([plan.outline_node_id] if plan.outline_node_id else [])
        for target_id in target_ids:
            if set(plan.source_chunks_for(target_id)) != expected and plan.mode is not SummaryMode.BOOK_STRUCTURE:
                raise PyramidPlanningError(f"output node {target_id} does not cover all source chunks")
