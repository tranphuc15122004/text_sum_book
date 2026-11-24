"""Shared prompt construction for Process estimates and Summary execution."""

from collections.abc import Sequence

from src.models.schemas import TaskConstitution


class PyramidPromptBuilder:
    MAX_INLINE_SOURCE_REFS = 8
    PROMPT_VERSIONS = {
        "extract": "extract_v1",
        "merge": "merge_v2",
        "compose": "compose_v3",
        "outline": "outline_v2",
    }

    @staticmethod
    def build_extract(
        content: str,
        context_envelope: str,
        constitution: TaskConstitution,
        *,
        protected_source_refs: Sequence[str] = (),
        deferred_source_refs: Sequence[str] = (),
    ) -> list[dict[str, str]]:
        requirements = "\n".join(
            f"- {item['id']}: {item['desc']}" for item in constitution.user_requirements
        ) or "- No additional user requirements."
        system_message = (
            "Summarize only facts supported by the supplied book text. Preserve the source's "
            "meaning, names, numbers, and formulas. Return the requested summary sections and "
            "list exact source references for formulas and tables that must be copied verbatim."
        )
        source_references = "\n".join(f"- `{reference}`" for reference in dict.fromkeys(protected_source_refs))
        if not source_references:
            source_references = "- None."
        deferred_references = "\n".join(f"- `{reference}`" for reference in dict.fromkeys(deferred_source_refs))
        deferred_section = (
            f"\n\n## Deferred protected source references\n{deferred_references}\n"
            "These source files contain the verbatim blocks omitted from the chunk body."
            if deferred_references
            else ""
        )
        user_message = (
            f"Book category: {constitution.detected_category.value}\n"
            f"Summary mode: {constitution.mode.name}\n"
            f"Requirements:\n{requirements}\n\n"
            f"{context_envelope}\n\n"
            f"## Protected source references\n{source_references}"
            f"{deferred_section}\n\n"
            f"## Source text\n{content}"
        )
        return [
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ]

    @staticmethod
    def build_merge(
        children: Sequence[dict[str, str]],
        constitution: TaskConstitution,
        *,
        protected_source_refs: Sequence[str] = (),
        deferred_source_refs: Sequence[str] = (),
    ) -> list[dict[str, str]]:
        requirement_lines = "\n".join(
            f"- {item['id']}: {item['desc']}" for item in constitution.user_requirements
        ) or "- None."
        child_text = "\n\n".join(f"### {child['id']}\n{child['text']}" for child in children)
        protected = PyramidPromptBuilder._format_source_refs(protected_source_refs, "protected")
        deferred = PyramidPromptBuilder._format_source_refs(deferred_source_refs, "deferred")
        return [
            {
                "role": "system",
                "content": (
                    "Merge adjacent summaries into one faithful, compact account. Keep all named "
                    "facts, numbers, causal links, requirements, and source order. Do not claim "
                    "that deferred references were verified. Add no unsupported facts."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Mode: {constitution.mode.name}\nRequirements:\n{requirement_lines}\n"
                    f"Protected references: {protected}\nDeferred references: {deferred}\n\n{child_text}"
                ),
            },
        ]

    @staticmethod
    def build_compose(
        title: str,
        children: Sequence[dict[str, str]],
        constitution: TaskConstitution,
        *,
        word_min: int,
        word_max: int,
        token_min: int | None = None,
        token_max: int | None = None,
        protected_source_refs: Sequence[str] = (),
        deferred_source_refs: Sequence[str] = (),
    ) -> list[dict[str, str]]:
        requirement_lines = "\n".join(
            f"- {item['id']}: {item['desc']}" for item in constitution.user_requirements
        ) or "- None."
        child_text = "\n\n".join(f"### {child['id']}\n{child['text']}" for child in children)
        protected = PyramidPromptBuilder._format_source_refs(protected_source_refs, "protected")
        deferred = PyramidPromptBuilder._format_source_refs(deferred_source_refs, "deferred")
        length_instruction = (
            f"Length: {token_min}-{token_max} tokens (word guide: {word_min}-{word_max} words)"
            if token_min is not None and token_max is not None
            else f"Length: {word_min}-{word_max} words"
        )
        return [
            {
                "role": "system",
                "content": (
                    "Write one clear book-summary section grounded only in the supplied evidence. "
                    "Keep required facts and source order where relevant. Do not invent citations, "
                    "and do not present deferred references as verified."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Section: {title}\nMode: {constitution.mode.name}\n"
                    f"{length_instruction}\nRequirements:\n{requirement_lines}\n"
                    f"Protected references: {protected}\nDeferred references: {deferred}\n\n{child_text}"
                ),
            },
        ]

    @classmethod
    def _format_source_refs(cls, refs: Sequence[str], kind: str) -> str:
        unique = list(dict.fromkeys(refs))
        if not unique:
            return "None."
        if len(unique) <= cls.MAX_INLINE_SOURCE_REFS:
            return ", ".join(f"`{ref}`" for ref in unique)
        unverified = " Deferred references remain unverified." if kind == "deferred" else ""
        return (
            f"{len(unique)} {kind} source references are tracked in node metadata; "
            "the full ID list is omitted from this prompt. Preserve exact IDs only when they "
            f"appear in the supplied child summaries.{unverified}"
        )

    @staticmethod
    def build_outline(
        children: Sequence[dict[str, str]],
        constitution: TaskConstitution,
        chapter_ids: Sequence[int],
    ) -> list[dict[str, str]]:
        requirement_lines = "\n".join(
            f"- {item['id']}: {item['desc']}" for item in constitution.user_requirements
        ) or "- None."
        length_max = (
            constitution.target_token_max
            if constitution.length_unit_priority == "tokens" and constitution.target_token_max is not None
            else constitution.target_word_max
        )
        max_sections = max(4, min(7, length_max))
        child_text = "\n\n".join(f"### {child['id']}\n{child['text']}" for child in children)
        return [
            {
                "role": "system",
                "content": (
                    f"Design a source-grounded synthesized outline with 4 to {max_sections} sections. Return JSON "
                    "only with keys central_thesis and sections. Each section has section_id, title, "
                    "chapter_ids, and rationale. The last title must be 'Đại ý / Thông điệp & Bài học Cốt lõi'."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Available chapter IDs: {list(chapter_ids)}\nRequirements:\n{requirement_lines}\n\n{child_text}"
                ),
            },
        ]
