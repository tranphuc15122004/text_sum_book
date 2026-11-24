from types import SimpleNamespace

from src.config.settings import Settings
from src.llm.token_budget import HuggingFaceTokenCounter, TokenBudgetError
from src.memory.static_memory import StaticMemoryManager
from src.models.schemas import (
    AdaptivePyramidPlan,
    BookCategory,
    ChapterNode,
    ProcessInput,
    StatusCode,
    SummaryMode,
    TaskConstitution,
)
from src.phase1_process.chunker import AtomicBlock, SmallContextL0Chunker
from src.phase1_process.orchestrator import process_document
from src.phase1_process.structure import TwoTierStructureExtractor


def test_all_math_chunk_prompts_fit_context_and_preserve_formula_sources(tmp_path):
    result = process_document(
        ProcessInput(
            job_id="math-token-budget",
            file_path="data/sample/math_technical/medium_matrix_calculus/clean.md",
            mode=SummaryMode.BOOK_STRUCTURE,
        ),
        settings=Settings(
            jobs_dir=tmp_path / "jobs",
            offline=True,
            target_chunk_tokens=768,
            max_model_len=8192,
            max_output_tokens=512,
        ),
    )

    assert result.success is True
    assert result.early_status_code is None
    chunk_paths = sorted((result.job_dir / "pyramid/L0_chunks").glob("*.md"))
    assert chunk_paths

    found_math_refs = False
    for path in chunk_paths:
        text = path.read_text()
        metadata = StaticMemoryManager.read_frontmatter(path)
        assert metadata["body_token_count"] > 0
        assert metadata["l1_prompt_token_count"] + 512 <= 8192
        if metadata["has_math"]:
            assert metadata["protected_source_refs"]
            found_math_refs = True
    assert found_math_refs

    sources = list((result.job_dir / "pyramid/L0_sources").glob("*.md"))
    assert sources
    assert any("$$" in source.read_text() or "$" in source.read_text() for source in sources)


def test_single_protected_block_larger_than_model_context_is_deferred_with_warning(tmp_path):
    oversized = tmp_path / "oversized.md"
    formula = "$$\n" + " + ".join(f"x_{{{index}}}" for index in range(2000)) + " = 0\n$$"
    oversized.write_text("# Equation Notes\n\n" + ("We study a function and preserve its exact formula. " * 80) + f"\n\n{formula}\n\n" + ("The remaining section explains the result in detail. " * 80))

    result = process_document(
        ProcessInput(job_id="oversized-formula", file_path=str(oversized), mode=SummaryMode.BOOK_STRUCTURE),
        settings=Settings(
            jobs_dir=tmp_path / "jobs",
            offline=True,
            target_chunk_tokens=768,
            max_model_len=2048,
            max_output_tokens=128,
        ),
    )

    assert result.early_status_code is None
    chunk_texts = [path.read_text() for path in (result.job_dir / "pyramid/L0_chunks").glob("*.md")]
    assert any("protected_block_exceeds_context" in text for text in chunk_texts)
    assert any("L0_sources" in text for text in chunk_texts)
    source_files = list((result.job_dir / "pyramid/L0_sources").glob("*.md"))
    assert any(formula in path.read_text() for path in source_files)


def test_protected_block_is_not_split_across_adjacent_chunk_files(tmp_path):
    table = "| row | value |\n| --- | --- |\n" + "\n".join(f"| {index} | {'detail ' * 18} |" for index in range(90))
    document = tmp_path / "table.md"
    document.write_text("# Data Notes\n\n" + ("Context paragraph with several useful words. " * 55) + f"\n\n{table}\n\n" + ("A concluding observation for the chapter. " * 65))

    result = process_document(
        ProcessInput(job_id="large-table", file_path=str(document), mode=SummaryMode.BOOK_STRUCTURE),
        settings=Settings(
            jobs_dir=tmp_path / "jobs",
            offline=True,
            target_chunk_tokens=240,
            max_model_len=4096,
            max_output_tokens=256,
        ),
    )

    assert result.early_status_code is None
    chunks = sorted((result.job_dir / "pyramid/L0_chunks").glob("*.md"))
    assert len(chunks) > 1
    source_files = sorted((result.job_dir / "pyramid/L0_sources").glob("*table*.md"))
    assert source_files
    combined_sources = "\n".join(path.read_text() for path in source_files)
    assert "| 89 |" in combined_sources
    assert combined_sources.count("| row | value |") == len(source_files)
    assert all("l1_prompt_token_count" in path.read_text() for path in chunks)
    assert any(StaticMemoryManager.read_frontmatter(path)["has_table"] for path in chunks)


def test_chunker_splits_groups_until_rendered_prompt_with_source_refs_fits(tmp_path):
    tables = "\n\n".join(
        f"| key | value |\n| --- | --- |\n| item{index} | value{index} |"
        for index in range(1, 5)
    )
    chapter = ChapterNode(
        chapter_id=1,
        title="Data Notes",
        raw_text=f"## Data Notes\n\n{tables}",
        word_count=60,
        has_table=True,
    )
    chunker = SmallContextL0Chunker(
        WhitespacePromptBudget(target_body_tokens=1000, max_prompt_tokens=72)
    )

    chunks = chunker.chunk([chapter], _test_constitution(), job_dir=tmp_path)

    assert len(chunks) > 1
    assert all(chunk.metadata.l1_prompt_token_count <= 72 for chunk in chunks)
    assert len({ref for chunk in chunks for ref in chunk.metadata.protected_source_refs}) == 4
    assert all(chunk.metadata.deferred_source_refs == [] for chunk in chunks)


def test_prose_with_many_inline_formulas_is_split_into_reference_bounded_blocks(tmp_path):
    prose = "The relationships are " + " and ".join(
        f"variable x_{index} has value ${f'x_{{{index}}} = {index}'}$"
        for index in range(1, 5)
    ) + "."
    chunker = _stub_chunker(target_body_tokens=1000)

    blocks = chunker._split_prose(prose, _small_chapter(), tmp_path, active_subheading=None)

    formula_refs = [ref for block in blocks for ref in block.refs]
    reconstructed = "\n\n".join(block.text for block in blocks)
    assert len(blocks) > 1
    assert len(formula_refs) == 4
    assert all(f"x_{{{index}}} = {index}" in reconstructed for index in range(1, 5))


def test_message_token_count_uses_encoded_token_ids_not_batch_fields():
    counter = HuggingFaceTokenCounter.from_settings(Settings(offline=True))
    messages = [{"role": "user", "content": "A rendered Qwen message has many tokens."}]
    rendered = counter.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    expected = len(counter.tokenizer.encode(rendered, add_special_tokens=False))

    assert expected > 0
    assert counter.count_messages(messages) == expected


def test_formula_that_fits_rendered_prompt_and_output_budget_is_not_deferred(tmp_path):
    formula = "$$\n" + " + ".join(f"x_{{{index}}}" for index in range(900)) + " = 0\n$$"
    document = tmp_path / "fitting-formula.md"
    document.write_text(
        "A plain English paragraph explains how to calculate the value for this equation. " * 20
        + "\n\n"
        + formula
    )

    result = process_document(
        ProcessInput(job_id="fitting-formula", file_path=str(document), mode=SummaryMode.BOOK_STRUCTURE),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True, target_chunk_tokens=1536),
    )

    assert result.success is True
    chunk_paths = list((result.job_dir / "pyramid/L0_chunks").glob("*.md"))
    formula_chunks = [path for path in chunk_paths if formula in path.read_text()]
    assert len(formula_chunks) == 1
    metadata = StaticMemoryManager.read_frontmatter(formula_chunks[0])
    assert metadata["deferred_source_refs"] == []
    assert metadata["l1_prompt_token_count"] + 512 <= 8192


def test_mandatory_prompt_over_context_limit_fails_before_chunking(tmp_path):
    document = tmp_path / "long-requirement.md"
    document.write_text("A plain English book contains enough words for a summary. " * 20)

    result = process_document(
        ProcessInput(
            job_id="long-requirement",
            file_path=str(document),
            mode=SummaryMode.BOOK_STRUCTURE,
            user_prompt="Please focus on " + "evidence " * 8500,
        ),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True),
    )

    assert result.success is False
    assert result.early_status_code is StatusCode.SYSTEM_OR_MODEL_ERROR
    assert "Mandatory L1 instructions" in result.error_message


class WhitespaceCounter:
    @staticmethod
    def count_text(text: str) -> int:
        return len(text.split())


class WhitespacePromptBudget:
    def __init__(self, *, target_body_tokens: int, max_prompt_tokens: int):
        self.counter = WhitespaceCounter()
        self.budget = SimpleNamespace(
            target_body_tokens=target_body_tokens,
            max_prompt_tokens=max_prompt_tokens,
        )

    def fit_context_envelope(
        self,
        content: str,
        context: str,
        constitution: TaskConstitution,
        *,
        protected_source_refs=(),
        deferred_source_refs=(),
    ):
        source_refs = " ".join([*protected_source_refs, *deferred_source_refs])
        prompt_tokens = self.counter.count_text(f"{context}\n{source_refs}\n{content}")
        if prompt_tokens > self.budget.max_prompt_tokens:
            raise TokenBudgetError("stub prompt budget exceeded")
        return context, prompt_tokens


def _stub_chunker(*, target_body_tokens: int, max_prompt_tokens: int = 100):
    budget = SimpleNamespace(
        counter=WhitespaceCounter(),
        budget=SimpleNamespace(
            target_body_tokens=target_body_tokens,
            max_prompt_tokens=max_prompt_tokens,
        ),
    )
    return SmallContextL0Chunker(budget)


def _small_chapter() -> ChapterNode:
    return ChapterNode(chapter_id=1, title="Test Chapter", raw_text="Test Chapter", word_count=2)


def test_short_chunk_tail_merges_when_the_combined_chunk_fits():
    chunker = _stub_chunker(target_body_tokens=100)
    groups = [[AtomicBlock(" ".join(["a"] * 70))], [AtomicBlock(" ".join(["b"] * 20))]]

    merged = chunker._merge_short_tail(groups)

    assert len(merged) == 1
    assert WhitespaceCounter.count_text("\n\n".join(block.text for block in merged[0])) == 90


def test_short_chunk_tail_rebalances_when_a_full_merge_would_exceed_target():
    chunker = _stub_chunker(target_body_tokens=100)
    groups = [
        [
            AtomicBlock(" ".join(["a"] * 32)),
            AtomicBlock(" ".join(["b"] * 32)),
            AtomicBlock(" ".join(["c"] * 36)),
        ],
        [AtomicBlock("tail")],
    ]

    rebalanced = chunker._merge_short_tail(groups)
    sizes = [WhitespaceCounter.count_text("\n\n".join(block.text for block in group)) for group in rebalanced]

    assert sizes == [64, 37]
    assert all(size <= 100 for size in sizes)


def test_chunker_applies_a_per_chapter_target_budget(tmp_path):
    prose = " ".join(["evidence"] * 100)
    chapters = [
        ChapterNode(chapter_id=1, title="Wide context", raw_text=prose, word_count=100),
        ChapterNode(chapter_id=2, title="Dense context", raw_text=prose, word_count=100, has_table=True),
    ]
    chunker = SmallContextL0Chunker(
        WhitespacePromptBudget(target_body_tokens=100, max_prompt_tokens=1000),
        target_body_tokens_by_chapter={1: 100, 2: 25},
    )

    chunks = chunker.chunk(chapters, _test_constitution(), job_dir=tmp_path)

    counts = {
        chapter_id: sum(chunk.metadata.chapter_id == chapter_id for chunk in chunks)
        for chapter_id in (1, 2)
    }
    assert counts[1] == 1
    assert counts[2] > counts[1]


def test_long_prose_without_sentence_boundaries_splits_without_losing_words(tmp_path):
    chunker = _stub_chunker(target_body_tokens=10)
    chapter = _small_chapter()
    prose = " ".join(f"word{index}" for index in range(75))

    blocks = chunker._split_prose(prose, chapter, tmp_path, active_subheading=None)

    assert len(blocks) > 1
    assert all(WhitespaceCounter.count_text(block.text) <= 10 for block in blocks)
    assert " ".join(" ".join(block.text for block in blocks).split()) == prose


def _test_constitution() -> TaskConstitution:
    return TaskConstitution(
        mode=SummaryMode.BOOK_STRUCTURE,
        detected_category=BookCategory.MATH_TECHNICAL,
        tone_profile="technical_precise",
        target_word_min=1200,
        target_word_max=2000,
        per_section_word_min=100,
        per_section_word_max=200,
        must_preserve_formulas=True,
        must_preserve_tables=True,
        pyramid_plan=AdaptivePyramidPlan(
            use_l2_chapters=True,
            use_l3_clusters=False,
            route_description="L1 -> L2 -> L4",
        ),
    )


def _chunk_with_prompt_limit(chapter: ChapterNode, limit: int, job_dir):
    token_budget = WhitespacePromptBudget(target_body_tokens=1000, max_prompt_tokens=limit)
    return SmallContextL0Chunker(token_budget).chunk([chapter], _test_constitution(), job_dir=job_dir)


def test_formula_at_rendered_prompt_limit_is_kept_and_one_over_limit_is_deferred(tmp_path):
    exact_formula = "$$ " + " ".join(["x"] * 48) + " $$"
    chapter = ChapterNode(
        chapter_id=1,
        title="Equation Notes",
        raw_text=f"## Equation Notes\n\n{exact_formula}",
        word_count=50,
        has_math=True,
    )
    probe = _chunk_with_prompt_limit(chapter, 10_000, tmp_path / "probe")
    prompt_limit = probe[0].metadata.l1_prompt_token_count

    fitting = _chunk_with_prompt_limit(chapter, prompt_limit, tmp_path / "fitting")
    over_formula = "$$ " + " ".join(["x"] * 49) + " $$"
    over_chapter = chapter.model_copy(update={"raw_text": f"## Equation Notes\n\n{over_formula}"})
    deferred = _chunk_with_prompt_limit(over_chapter, prompt_limit, tmp_path / "deferred")

    fitting_formula_chunk = next(chunk for chunk in fitting if exact_formula in chunk.content)
    deferred_formula_chunk = next(chunk for chunk in deferred if chunk.metadata.deferred_source_refs)
    assert fitting_formula_chunk.metadata.deferred_source_refs == []
    assert deferred_formula_chunk.metadata.deferred_source_refs
    ref = deferred_formula_chunk.metadata.deferred_source_refs[0]
    source_path = tmp_path / "deferred" / ref
    assert source_path.read_text().strip() == over_formula


def test_single_oversized_table_row_is_deferred_without_losing_source(tmp_path):
    header = "| key | value |\n| --- | --- |"
    row = "| item | " + " ".join(["value"] * 24) + " |"
    chapter = ChapterNode(
        chapter_id=1,
        title="Table Notes",
        raw_text=f"## Table Notes\n\n{header}\n{row}",
        word_count=30,
        has_table=True,
    )
    probe_budget = WhitespacePromptBudget(target_body_tokens=10, max_prompt_tokens=10_000)
    probe = SmallContextL0Chunker(probe_budget).chunk([chapter], _test_constitution(), job_dir=tmp_path / "probe")
    table_probe = next(chunk for chunk in probe if chunk.metadata.protected_source_refs)
    prompt_limit = table_probe.metadata.l1_prompt_token_count - 1

    deferred = SmallContextL0Chunker(
        WhitespacePromptBudget(target_body_tokens=10, max_prompt_tokens=prompt_limit)
    ).chunk([chapter], _test_constitution(), job_dir=tmp_path / "deferred")

    table_deferred = next(chunk for chunk in deferred if chunk.metadata.deferred_source_refs)
    source_path = tmp_path / "deferred" / table_deferred.metadata.deferred_source_refs[0]
    assert source_path.read_text().splitlines() == [*header.splitlines(), row]
    assert table_deferred.metadata.protected_source_refs


def test_absolute_value_bars_are_not_classified_as_a_table(tmp_path):
    chapter = ChapterNode(
        chapter_id=1,
        title="Payoff",
        raw_text="## Payoff\n\n|S_1 - 100|",
        word_count=3,
    )
    token_budget = WhitespacePromptBudget(target_body_tokens=100, max_prompt_tokens=1000)
    chunks = SmallContextL0Chunker(token_budget).chunk(
        [chapter],
        _test_constitution(),
        job_dir=tmp_path,
    )

    assert chunks
    assert all(chunk.metadata.has_table is False for chunk in chunks)
    assert TwoTierStructureExtractor._make_chapter(1, "Payoff", "|S_1 - 100|").has_table is False
    table = "| key | value |\n| --- | --- |\n| item | 1 |"
    assert SmallContextL0Chunker._is_table(table) is True
    assert TwoTierStructureExtractor._make_chapter(1, "Data", table).has_table is True
