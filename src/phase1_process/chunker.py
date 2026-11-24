import re
from dataclasses import dataclass, field
from pathlib import Path

from src.llm.token_budget import TokenBudget, TokenBudgetError
from src.models.schemas import ChapterNode, L0Chunk, L0ChunkMeta, TaskConstitution
from src.phase1_process.math_utils import DISPLAY_MATH, MATH_EXPRESSION, PROTECTED_MATH
from src.phase1_process.markdown_utils import is_markdown_table


SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"“])")
HEADING_LINE = re.compile(r"^\s*(#{1,6})\s+(.+?)\s*$")
TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
WORD_PATTERN = re.compile(r"(?u)\b[\w]+(?:['’][\w]+)?\b")


@dataclass(slots=True)
class AtomicBlock:
    text: str
    refs: list[str] = field(default_factory=list)
    deferred_refs: list[str] = field(default_factory=list)
    active_subheading: str | None = None
    deferred_marker: str | None = None


class SmallContextL0Chunker:
    def __init__(
        self,
        token_budget: TokenBudget,
        *,
        target_body_tokens_by_chapter: dict[int, int] | None = None,
    ) -> None:
        self.token_budget = token_budget
        self.target_body_tokens_by_chapter = dict(target_body_tokens_by_chapter or {})
        if any(value < 1 for value in self.target_body_tokens_by_chapter.values()):
            raise ValueError("per-chapter body-token targets must be positive")
        self._active_target_body_tokens = token_budget.budget.target_body_tokens
        self._source_sequence: dict[tuple[int, str], int] = {}

    def chunk(
        self,
        chapters: list[ChapterNode],
        constitution: TaskConstitution,
        *,
        job_dir: Path,
    ) -> list[L0Chunk]:
        source_dir = job_dir / "pyramid/L0_sources"
        source_dir.mkdir(parents=True, exist_ok=True)
        self._source_sequence.clear()
        chunks: list[L0Chunk] = []

        for chapter in chapters:
            self._active_target_body_tokens = self.target_body_tokens_by_chapter.get(
                chapter.chapter_id,
                self.token_budget.budget.target_body_tokens,
            )
            blocks = self._prepare_blocks(chapter, source_dir)
            chapter_chunks = self._group_blocks(blocks)
            chapter_chunks = self._merge_short_tail(chapter_chunks)
            fitted_chunks = self._fit_chunk_groups(chapter, chapter_chunks, constitution)
            for index, (blocks_in_chunk, content, refs, deferred_refs, context, prompt_tokens) in enumerate(
                fitted_chunks,
                1,
            ):
                body_tokens = self.token_budget.counter.count_text(content)
                chunk_id = sum(1 for existing in chunks) + 1
                meta = L0ChunkMeta(
                    node_id=f"L0_chunk_{chunk_id:04d}",
                    chapter_id=chapter.chapter_id,
                    chapter_title=chapter.title,
                    chunk_index_in_chapter=index,
                    total_chunks_in_chapter=len(chapter_chunks),
                    active_subheading=self._last_subheading(blocks_in_chunk, chapter.title),
                    file_rel_path=f"pyramid/L0_chunks/L0_chunk_{chunk_id:04d}.md",
                    word_count=len(WORD_PATTERN.findall(content)),
                    body_token_count=body_tokens,
                    l1_prompt_token_count=prompt_tokens,
                    protected_source_refs=refs,
                    deferred_source_refs=deferred_refs,
                    has_math=bool(PROTECTED_MATH.search(content)) or bool(refs and any("formula" in ref for ref in refs)),
                    has_table=any(self._is_table(block.text) for block in blocks_in_chunk)
                    or any("table" in ref for ref in refs),
                    warnings=["protected_block_exceeds_context"] if deferred_refs else [],
                )
                chunks.append(L0Chunk(metadata=meta, content=content, context_envelope=context))
        return chunks

    def _fit_chunk_groups(
        self,
        chapter: ChapterNode,
        groups: list[list[AtomicBlock]],
        constitution: TaskConstitution,
    ) -> list[tuple[list[AtomicBlock], str, list[str], list[str], str, int]]:
        """Fit fully rendered L1 requests, splitting groups when references add overhead."""
        while True:
            envelopes = [
                self._build_context_envelope(chapter, groups, index, constitution)
                for index in range(len(groups))
            ]
            fitted: list[tuple[list[AtomicBlock], str, list[str], list[str], str, int]] = []
            overflow_index: int | None = None
            for index, (blocks, context) in enumerate(zip(groups, envelopes, strict=True)):
                content = "\n\n".join(block.text for block in blocks).strip()
                refs = list(dict.fromkeys(ref for block in blocks for ref in block.refs))
                deferred_refs = list(dict.fromkeys(ref for block in blocks for ref in block.deferred_refs))
                try:
                    fitted_context, prompt_tokens = self.token_budget.fit_context_envelope(
                        content,
                        context,
                        constitution,
                        protected_source_refs=refs,
                        deferred_source_refs=deferred_refs,
                    )
                except TokenBudgetError:
                    if len(blocks) > 1:
                        overflow_index = index
                        break
                    deferrable_blocks = [block for block in blocks if block.deferred_marker]
                    if not deferrable_blocks:
                        raise
                    for block in deferrable_blocks:
                        block.text = block.deferred_marker or block.text
                        block.deferred_refs = list(block.refs)
                    content = "\n\n".join(block.text for block in blocks).strip()
                    deferred_refs = list(dict.fromkeys(ref for block in blocks for ref in block.deferred_refs))
                    context = self._build_context_envelope(chapter, groups, index, constitution)
                    fitted_context, prompt_tokens = self.token_budget.fit_context_envelope(
                        content,
                        context,
                        constitution,
                        protected_source_refs=refs,
                        deferred_source_refs=deferred_refs,
                    )
                fitted.append(
                    (blocks, content, refs, deferred_refs, fitted_context, prompt_tokens)
                )

            if overflow_index is None:
                return fitted

            overflowing = groups[overflow_index]
            midpoint = len(overflowing) // 2
            groups = [
                *groups[:overflow_index],
                overflowing[:midpoint],
                overflowing[midpoint:],
                *groups[overflow_index + 1 :],
            ]

    def _prepare_blocks(self, chapter: ChapterNode, source_dir: Path) -> list[AtomicBlock]:
        raw_blocks = self._split_markdown_blocks(chapter.raw_text)
        blocks: list[AtomicBlock] = []
        active_subheading: str | None = None

        for raw_block in raw_blocks:
            heading = HEADING_LINE.match(raw_block.splitlines()[0]) if raw_block.splitlines() else None
            if heading and len(heading.group(1)) >= 3:
                active_subheading = heading.group(2).strip()

            if self._is_table(raw_block):
                blocks.extend(self._split_table(raw_block, chapter, source_dir, active_subheading))
            elif self._is_formula_block(raw_block):
                blocks.append(self._prepare_formula(raw_block.strip(), chapter, source_dir, active_subheading))
            else:
                blocks.extend(self._split_prose(raw_block, chapter, source_dir, active_subheading))
        return blocks or [AtomicBlock(chapter.title)]

    @staticmethod
    def _split_markdown_blocks(text: str) -> list[str]:
        lines = text.splitlines()
        raw_blocks: list[str] = []
        pending: list[str] = []
        in_table = False

        def flush() -> None:
            if pending:
                raw_blocks.append("\n".join(pending).strip())
                pending.clear()

        for line in lines:
            stripped = line.strip()
            if not stripped:
                flush()
                in_table = False
                continue
            is_heading = HEADING_LINE.match(stripped) is not None
            is_table_row = TABLE_LINE.match(stripped) is not None
            if is_heading or (is_table_row and not in_table):
                flush()
            pending.append(line.rstrip())
            in_table = is_table_row
        flush()
        raw_blocks = [block for block in raw_blocks if block]
        blocks: list[str] = []
        pending_display_math: list[str] = []
        for block in raw_blocks:
            if pending_display_math:
                pending_display_math.append(block)
                combined = "\n\n".join(pending_display_math)
                if SmallContextL0Chunker._display_math_is_closed(combined):
                    blocks.append(combined)
                    pending_display_math = []
                continue
            if SmallContextL0Chunker._starts_display_math(block) and not SmallContextL0Chunker._display_math_is_closed(block):
                pending_display_math.append(block)
                continue
            blocks.append(block)
        if pending_display_math:
            blocks.append("\n\n".join(pending_display_math))
        return blocks

    @staticmethod
    def _starts_display_math(text: str) -> bool:
        stripped = text.lstrip()
        return stripped.startswith(("$$", r"\[", r"\begin{"))

    @staticmethod
    def _display_math_is_closed(text: str) -> bool:
        stripped = text.strip()
        if stripped.startswith("$$"):
            return stripped.count("$$") >= 2 and stripped.count("$$") % 2 == 0
        if stripped.startswith(r"\["):
            return r"\]" in stripped[2:]
        environment = re.match(r"\\begin\{(?P<name>[A-Za-z]+\*?)\}", stripped)
        if environment is not None:
            return re.search(rf"\\end\{{{re.escape(environment.group('name'))}\}}", stripped[environment.end() :]) is not None
        return False

    @classmethod
    def _is_formula_block(cls, text: str) -> bool:
        stripped = text.strip()
        if DISPLAY_MATH.fullmatch(stripped) or cls._starts_display_math(stripped):
            return True
        lines = [line.strip() for line in stripped.splitlines() if line.strip()]
        return len(lines) <= 3 and any(MATH_EXPRESSION.search(line) for line in lines)

    @staticmethod
    def _is_table(text: str) -> bool:
        return is_markdown_table(text)

    def _split_table(
        self,
        table: str,
        chapter: ChapterNode,
        source_dir: Path,
        active_subheading: str | None,
    ) -> list[AtomicBlock]:
        rows = [line.rstrip() for line in table.splitlines() if line.strip()]
        if len(rows) < 3:
            return [self._prepare_formula_or_text(table, chapter, source_dir, active_subheading)]
        header = rows[:2]
        data_rows = rows[2:]
        target = self._active_target_body_tokens
        fragments: list[AtomicBlock] = []
        current_rows: list[str] = []

        def emit(fragment_rows: list[str]) -> None:
            if not fragment_rows:
                return
            table_text = "\n".join(header + fragment_rows)
            ref = self._save_source(chapter, "table", table_text, source_dir)
            fragments.append(
                AtomicBlock(
                    table_text,
                    refs=[ref],
                    active_subheading=active_subheading,
                    deferred_marker=f"[Protected table source: {ref}]",
                )
            )

        header_tokens = self.token_budget.counter.count_text("\n".join(header))
        if header_tokens > target:
            ref = self._save_source(chapter, "table", "\n".join(rows), source_dir)
            return [
                AtomicBlock(
                    "\n".join(rows),
                    refs=[ref],
                    active_subheading=active_subheading,
                    deferred_marker=f"[Protected table source: {ref}]",
                )
            ]

        for row in data_rows:
            candidate = current_rows + [row]
            candidate_text = "\n".join(header + candidate)
            if current_rows and self.token_budget.counter.count_text(candidate_text) > target:
                emit(current_rows)
                current_rows = [row]
            else:
                current_rows = candidate
        emit(current_rows)
        return fragments

    def _prepare_formula(self, formula: str, chapter: ChapterNode, source_dir: Path, active_subheading: str | None) -> AtomicBlock:
        ref = self._save_source(chapter, "formula", formula, source_dir)
        return AtomicBlock(
            formula,
            refs=[ref],
            active_subheading=active_subheading,
            deferred_marker=f"[Protected formula source: {ref}]",
        )

    def _prepare_formula_or_text(self, text: str, chapter: ChapterNode, source_dir: Path, active_subheading: str | None) -> AtomicBlock:
        formulas = list(PROTECTED_MATH.finditer(text))
        refs = [self._save_source(chapter, "formula", match.group(0), source_dir) for match in formulas]
        return AtomicBlock(text, refs=refs, active_subheading=active_subheading)

    def _split_prose(
        self,
        text: str,
        chapter: ChapterNode,
        source_dir: Path,
        active_subheading: str | None,
    ) -> list[AtomicBlock]:
        protected_formulas = list(PROTECTED_MATH.finditer(text))
        if len(protected_formulas) > 1:
            return self._split_long_sentence(text, chapter, source_dir, active_subheading)
        if self.token_budget.counter.count_text(text) <= self._active_target_body_tokens:
            return [self._prepare_formula_or_text(text, chapter, source_dir, active_subheading)]
        sentences = SENTENCE_END.split(text)
        blocks: list[AtomicBlock] = []
        current = ""
        target = self._active_target_body_tokens
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            candidate = f"{current} {sentence}".strip()
            if current and self.token_budget.counter.count_text(candidate) > target:
                blocks.append(self._prepare_formula_or_text(current, chapter, source_dir, active_subheading))
                current = ""
            if self.token_budget.counter.count_text(sentence) > target:
                if current:
                    blocks.append(self._prepare_formula_or_text(current, chapter, source_dir, active_subheading))
                    current = ""
                blocks.extend(self._split_long_sentence(sentence, chapter, source_dir, active_subheading))
            else:
                current = f"{current} {sentence}".strip()
        if current:
            blocks.append(self._prepare_formula_or_text(current, chapter, source_dir, active_subheading))
        return blocks or [self._prepare_formula_or_text(text, chapter, source_dir, active_subheading)]

    def _split_long_sentence(
        self,
        sentence: str,
        chapter: ChapterNode,
        source_dir: Path,
        active_subheading: str | None,
    ) -> list[AtomicBlock]:
        formulas = list(PROTECTED_MATH.finditer(sentence))
        if not formulas:
            return [
                self._prepare_formula_or_text(piece, chapter, source_dir, active_subheading)
                for piece in self._split_at_words(sentence, self._active_target_body_tokens)
            ]

        blocks: list[AtomicBlock] = []
        cursor = 0
        for match in formulas:
            prefix = sentence[cursor : match.start()].strip()
            if prefix:
                blocks.extend(self._split_long_sentence(prefix, chapter, source_dir, active_subheading))
            blocks.append(self._prepare_formula(match.group(0), chapter, source_dir, active_subheading))
            cursor = match.end()
        suffix = sentence[cursor:].strip()
        if suffix:
            blocks.extend(self._split_long_sentence(suffix, chapter, source_dir, active_subheading))
        return blocks

    def _split_at_words(self, text: str, max_tokens: int) -> list[str]:
        words = text.split()
        pieces: list[str] = []
        current: list[str] = []
        for word in words:
            candidate = " ".join(current + [word])
            if current and self.token_budget.counter.count_text(candidate) > max_tokens:
                pieces.append(" ".join(current))
                current = [word]
            else:
                current.append(word)
        if current:
            pieces.append(" ".join(current))
        return pieces

    def _group_blocks(self, blocks: list[AtomicBlock]) -> list[list[AtomicBlock]]:
        target = self._active_target_body_tokens
        groups: list[list[AtomicBlock]] = []
        current: list[AtomicBlock] = []
        for block in blocks:
            candidate = current + [block]
            candidate_text = "\n\n".join(part.text for part in candidate)
            candidate_tokens = self.token_budget.counter.count_text(candidate_text)
            if current and candidate_tokens > target:
                groups.append(current)
                current = [block]
            else:
                current = candidate
        if current:
            groups.append(current)
        return groups

    def _merge_short_tail(self, groups: list[list[AtomicBlock]]) -> list[list[AtomicBlock]]:
        if len(groups) < 2:
            return groups
        target = self._active_target_body_tokens
        tail_tokens = self.token_budget.counter.count_text("\n\n".join(block.text for block in groups[-1]))
        if tail_tokens >= target * 0.25:
            return groups
        previous = groups[-2]
        tail = groups[-1]
        combined = previous + tail
        if self.token_budget.counter.count_text("\n\n".join(block.text for block in combined)) <= target:
            return groups[:-2] + [combined]

        while previous and self.token_budget.counter.count_text("\n\n".join(block.text for block in tail)) < target * 0.25:
            moved = previous.pop()
            tail.insert(0, moved)
            if self.token_budget.counter.count_text("\n\n".join(block.text for block in tail)) > target:
                tail.pop(0)
                previous.append(moved)
                break
        return groups

    def _build_context_envelope(
        self,
        chapter: ChapterNode,
        groups: list[list[AtomicBlock]],
        index: int,
        constitution: TaskConstitution,
    ) -> str:
        blocks = groups[index]
        content = "\n\n".join(block.text for block in blocks)
        outlines = list(
            dict.fromkeys(
                match.group(2).strip()
                for group in groups
                for block in group
                if block.text.splitlines()
                for match in [HEADING_LINE.match(block.text.splitlines()[0])]
                if match is not None
            )
        )
        thesis = self._first_prose(chapter.raw_text, max_words=55)
        prior_anchors = self._prior_anchors(groups[:index], max_words=55)
        bridge = self._last_sentences("\n\n".join(block.text for block in groups[index - 1]), max_sentences=2) if index else "None."
        requirements = "; ".join(item["id"] for item in constitution.user_requirements) or "None"
        math_formulas = len(list(PROTECTED_MATH.finditer(content)))
        table_count = sum(1 for block in blocks if self._is_table(block.text))
        hierarchy = [part for part in (chapter.part_title, chapter.title) if part]
        active_subheading = self._last_subheading(blocks, chapter.title)
        if active_subheading and active_subheading != chapter.title:
            hierarchy.append(active_subheading)
        position = f"{' > '.join(hierarchy)}, chunk {index + 1}/{len(groups)}."
        return "\n".join(
            [
                "## Chunk Context Envelope",
                f"- Position: {position}",
                f"- Chapter thesis and outline: {thesis} Sections: {', '.join(outlines[:8]) or chapter.title}.",
                f"- Prior anchors: {prior_anchors}",
                f"- Immediate bridge: {bridge}",
                f"- Extraction lens: {constitution.detected_category.value}; {math_formulas} formulas; {table_count} tables; requirements {requirements}.",
            ]
        )

    @staticmethod
    def _first_prose(text: str, *, max_words: int) -> str:
        paragraphs = [
            re.sub(r"^\s*#{1,6}\s+", "", block.strip())
            for block in re.split(r"\n\s*\n", text)
            if block.strip() and not SmallContextL0Chunker._is_table(block)
        ]
        words = " ".join(paragraphs[:2]).split()
        return " ".join(words[:max_words])

    @classmethod
    def _prior_anchors(cls, groups: list[list[AtomicBlock]], *, max_words: int) -> str:
        anchors = []
        for group in groups:
            for block in group:
                if re.search(r"\b(?:definition|theorem|lemma|denotes|means|is defined)\b", block.text, re.I):
                    anchors.append(" ".join(block.text.split()[:24]))
        if not anchors:
            return "None."
        return " ".join(" ".join(anchors[-2:]).split()[:max_words])

    @staticmethod
    def _last_sentences(text: str, *, max_sentences: int) -> str:
        sentences = [sentence.strip() for sentence in SENTENCE_END.split(text) if sentence.strip()]
        if not sentences:
            return "None."
        return " ".join(sentences[-max_sentences:])

    @staticmethod
    def _last_subheading(blocks: list[AtomicBlock], chapter_title: str) -> str | None:
        for block in reversed(blocks):
            if block.active_subheading:
                return block.active_subheading
            lines = block.text.splitlines()
            for line in lines:
                match = HEADING_LINE.match(line)
                if match and len(match.group(1)) >= 3:
                    return match.group(2).strip()
        return None

    def _save_source(self, chapter: ChapterNode, kind: str, text: str, source_dir: Path) -> str:
        key = (chapter.chapter_id, kind)
        self._source_sequence[key] = self._source_sequence.get(key, 0) + 1
        number = self._source_sequence[key]
        suffix = "formula" if kind == "formula" else "table"
        name = f"chapter_{chapter.chapter_id:03d}_{suffix}_{number:04d}.md"
        path = source_dir / name
        path.write_text(text.strip() + "\n", encoding="utf-8")
        return f"pyramid/L0_sources/{name}"

