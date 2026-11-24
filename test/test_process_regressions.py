from pathlib import Path
from types import SimpleNamespace
import pytest

from src.config.settings import Settings
from src.llm.token_budget import TokenBudget
from src.models.schemas import (
    AdaptivePyramidPlan,
    BookCategory,
    ChapterNode,
    DocumentPage,
    ProcessInput,
    RawDocument,
    StatusCode,
    SummaryMode,
    TaskConstitution,
)
from src.phase1_process.chunker import SmallContextL0Chunker
from src.phase1_process.cleaner import DeterministicCleaner
from src.phase1_process.constraint_compiler import ConstraintAndCheckerCompiler, LengthBudgetError
from src.phase1_process.ingestion import IngestionRouter, MarkerCLIAdapter
from src.phase1_process.orchestrator import process_document
from src.phase1_process.structure import TwoTierStructureExtractor
from src.phase1_process.toc import is_contents_heading, parse_printed_toc_entry


def test_outline_matching_uses_heading_lines_and_keeps_body_mentions():
    text = (
        "# A Short Book\n\n"
        "Chapter I is discussed in this paragraph, but it is not a heading.\n\n"
        "# Chapter I\n\n"
        "The first chapter has a body with enough words to remain in the source.\n\n"
        "# Chapter II\n\n"
        "The second chapter has a different body with enough words to remain in the source."
    )

    chapters = TwoTierStructureExtractor().extract(
        text,
        outline=["A Short Book", "Chapter I: The Opening", "Chapter II: The Ending"],
    )

    assert [chapter.title for chapter in chapters] == [
        "Chapter I: The Opening",
        "Chapter II: The Ending",
    ]
    assert "Chapter I is discussed in this paragraph" in chapters[0].raw_text


def test_outline_matches_split_structural_headings_without_markdown_markup():
    text = (
        "A Short Book\n\n"
        "Chapter I\nThe Opening\n\n"
        "The first chapter contains its own source paragraph.\n\n"
        "Chapter II\nThe Ending\n\n"
        "The second chapter contains another source paragraph."
    )

    chapters = TwoTierStructureExtractor().extract(
        text,
        outline=["A Short Book", "Chapter I: The Opening", "Chapter II: The Ending"],
    )

    assert [chapter.title for chapter in chapters] == ["Chapter I: The Opening", "Chapter II: The Ending"]
    assert "The Opening" not in chapters[0].raw_text.replace("## Chapter I: The Opening", "")


def test_outline_titles_map_to_bare_chapter_number_lines():
    text = (
        "Book title\n\nPreface\n\nPreface body has enough words for a real section.\n\n"
        "Chapter 1\nReview of Probability\n\nThe first chapter contains substantive body text.\n\n"
        "Chapter 2\nWhat is a financial derivative?\n\nThe second chapter contains substantive body text."
    )

    chapters = TwoTierStructureExtractor().extract(
        text,
        outline=["Book title", "Preface", "Review of Probability", "What is a financial derivative?"],
    )

    assert [chapter.title for chapter in chapters] == [
        "Preface",
        "Review of Probability",
        "What is a financial derivative?",
    ]


def test_cleaner_keeps_printed_chapter_title_boundaries():
    page = DocumentPage(
        page_number=1,
        source="text_layer",
        text="By Robert Example\nChapter II: The Real Heading\nThe chapter body begins with ordinary prose.",
    )

    cleaned, _, _ = DeterministicCleaner().clean(
        RawDocument(source_path=Path("book.pdf"), pages=[page])
    )

    assert "\n\nChapter II: The Real Heading\n\n" in cleaned


def test_plain_section_sentence_is_not_a_chapter_heading():
    sentence = "Section II has made clear the relations among the several parties."
    text = f"{sentence}\n\nThe argument continues in ordinary prose with no chapter marker."

    chapters = TwoTierStructureExtractor().extract(text)

    assert len(chapters) == 1
    assert chapters[0].title == "Document"
    assert sentence in chapters[0].raw_text


def test_substantive_preface_before_first_chapter_is_preserved():
    preface = "The author explains the purpose, scope, and historical context of this work."
    text = (
        "# A Short Book\n\n"
        f"{preface} This introductory material is part of the source.\n\n"
        "## Chapter I: The Beginning\n\n"
        "This chapter begins the main discussion with a sufficiently long passage."
    )

    chapters = TwoTierStructureExtractor().extract(text)

    assert any(preface in chapter.raw_text for chapter in chapters)


def test_title_author_and_part_metadata_do_not_create_a_phantom_chapter():
    text = (
        "Treasure Island\n\nBy Robert Louis Stevenson\n\nPart One: The Old Buccaneer\n\n"
        "Chapter I: The Old Sea-dog\n\nThe first chapter has a substantial body of source text."
    )

    chapters = TwoTierStructureExtractor().extract(text)

    assert len(chapters) == 1
    assert chapters[0].title == "Chapter I: The Old Sea-dog"
    assert "Treasure Island" in chapters[0].raw_text


def test_markdown_contents_heading_and_unnumbered_toc_entry_are_recognized():
    assert is_contents_heading("## Contents")
    assert parse_printed_toc_entry("Opening Remarks ........ 3") == "Opening Remarks"


def test_markdown_ingestion_removes_contents_and_unnumbered_toc_rows(tmp_path):
    document_path = tmp_path / "book.md"
    document_path.write_text(
        "# A Short Book\n\n## Contents\n\nOpening Remarks ........ 3\n\n"
        "## Opening Remarks\n\nThe actual opening section contains substantive source text.\n",
        encoding="utf-8",
    )

    document = IngestionRouter().read(document_path)

    assert document.printed_toc == ["Opening Remarks"]
    assert "Contents" not in document.pages[0].text
    assert "........" not in document.pages[0].text
    assert "actual opening section" in document.pages[0].text


class WordCounter:
    @staticmethod
    def count_text(text: str) -> int:
        return len(text.split())

    @staticmethod
    def count_messages(messages: list[dict[str, str]]) -> int:
        return sum(len(message["content"].split()) for message in messages)


class SimpleBudget:
    def __init__(self, target_body_tokens: int = 200):
        self.counter = WordCounter()
        self.budget = SimpleNamespace(target_body_tokens=target_body_tokens, max_prompt_tokens=10_000)
        self.messages = []

    def fit_context_envelope(self, content, context, constitution, **kwargs):
        messages = TokenBudget(self.counter, target_body_tokens=200, max_model_len=10_000, max_output_tokens=1)
        rendered = messages.build_l1_messages(content, context, constitution, **kwargs)
        self.messages.append(rendered)
        return context, self.counter.count_messages(rendered)


def _test_constitution(category: BookCategory = BookCategory.MATH_TECHNICAL) -> TaskConstitution:
    return TaskConstitution(
        mode=SummaryMode.BOOK_STRUCTURE,
        detected_category=category,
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


def test_multiline_display_math_with_blank_lines_stays_one_protected_source(tmp_path):
    formula = "$$\n\\nabla f(x, y)\n\n= \\begin{bmatrix} x \\\\ y \\end{bmatrix}\n$$"
    chapter = ChapterNode(
        chapter_id=1,
        title="Equations",
        raw_text=f"## Equations\n\n{formula}",
        word_count=15,
        has_math=True,
    )
    chunker = SmallContextL0Chunker(SimpleBudget())
    source_dir = tmp_path / "sources"
    source_dir.mkdir()

    blocks = chunker._prepare_blocks(chapter, source_dir)

    formula_sources = list(source_dir.glob("*formula*.md"))
    assert len(formula_sources) == 1
    assert formula_sources[0].read_text(encoding="utf-8").strip() == formula
    assert any(block.text == formula and block.refs for block in blocks)


def test_multiline_equation_environment_with_blank_lines_stays_one_source(tmp_path):
    formula = "\\begin{equation}\n\nx_1 = x_2\n\n\\end{equation}"
    chapter = ChapterNode(chapter_id=1, title="Equations", raw_text=formula, word_count=2, has_math=True)
    source_dir = tmp_path / "sources"
    source_dir.mkdir()

    blocks = SmallContextL0Chunker(SimpleBudget())._prepare_blocks(chapter, source_dir)

    formula_sources = list(source_dir.glob("*formula*.md"))
    assert len(formula_sources) == 1
    assert formula_sources[0].read_text(encoding="utf-8").strip() == formula
    assert blocks[0].text == formula


def test_separate_markdown_tables_are_not_joined_across_blank_line():
    first = "| A | B |\n| --- | --- |\n| 1 | 2 |"
    second = "| C | D |\n| --- | --- |\n| 3 | 4 |"

    blocks = SmallContextL0Chunker._split_markdown_blocks(f"{first}\n\n{second}")

    assert blocks == [first, second]


def test_l1_prompt_contains_the_exact_protected_source_references():
    budget = TokenBudget(WordCounter(), target_body_tokens=200, max_model_len=10_000, max_output_tokens=100)
    reference = "pyramid/L0_sources/chapter_001_formula_0001.md"

    messages = budget.build_l1_messages(
        "The source equation is preserved.",
        "## Context\n- Chapter: Equations",
        _test_constitution(),
        protected_source_refs=[reference],
    )
    rendered = "\n".join(message["content"] for message in messages)

    assert reference in rendered
    assert budget.count_prompt_tokens(messages) == WordCounter.count_messages(messages)


def test_chunk_prompt_count_includes_its_protected_source_ids(tmp_path):
    token_budget = SimpleBudget()
    chunker = SmallContextL0Chunker(token_budget)
    chapter = ChapterNode(
        chapter_id=1,
        title="Equation Notes",
        raw_text="## Equation Notes\n\n$$x_1 = x_2$$",
        word_count=5,
        has_math=True,
    )

    chunks = chunker.chunk([chapter], _test_constitution(), job_dir=tmp_path)

    assert len(chunks) == 1
    reference = chunks[0].metadata.protected_source_refs[0]
    rendered = "\n".join(message["content"] for message in token_budget.messages[0])
    assert reference in rendered
    assert chunks[0].metadata.l1_prompt_token_count == WordCounter.count_messages(token_budget.messages[0])


def test_marker_parser_accepts_upstream_page_markers_and_keeps_blank_pages():
    separator = "-" * 48
    markdown = (
        f"{{0}}{separator}\n\nFirst page text.\n\n"
        f"{{1}}{separator}\n\n"
        f"{{2}}{separator}\n\nThird page text."
    )

    pages = MarkerCLIAdapter._split_paginated_markdown(markdown)

    assert pages == ["First page text.", "", "Third page text."]


def test_completed_job_with_missing_chunk_is_not_recovered_as_success(tmp_path):
    document = tmp_path / "short-book.md"
    document.write_text(
        "# A Short Book\n\n## Chapter I: Beginning\n\n"
        + "This chapter contains enough readable text for a valid Process handoff. " * 24,
        encoding="utf-8",
    )
    request = ProcessInput(job_id="damaged-handoff", file_path=str(document), mode=SummaryMode.BOOK_STRUCTURE)
    settings = Settings(jobs_dir=tmp_path / "jobs", offline=True)
    first = process_document(request, settings=settings)
    assert first.success

    chunk = next((first.job_dir / "pyramid/L0_chunks").glob("L0_chunk_*.md"))
    chunk.unlink()
    recovered = process_document(request, settings=settings)

    assert recovered.success is False
    assert recovered.early_status_code is StatusCode.SYSTEM_OR_MODEL_ERROR
    assert "handoff" in (recovered.error_message or "").casefold()


def test_mode_two_per_section_budgets_are_feasible_for_short_and_long_books():
    compiler = ConstraintAndCheckerCompiler()
    request = ProcessInput(job_id="budget", file_path="unused.txt", mode=SummaryMode.BOOK_STRUCTURE)

    for chapter_count in (2, 80):
        chapters = [
            ChapterNode(chapter_id=index, title=f"Chapter {index}", raw_text="Body", word_count=1)
            for index in range(1, chapter_count + 1)
        ]
        constitution = compiler.compile(
            request,
            BookCategory.POLITICAL,
            chapters,
            total_l0_chunks=chapter_count,
            total_clean_words=50_000,
        )

        assert constitution.per_section_word_min <= constitution.per_section_word_max
        assert chapter_count * constitution.per_section_word_min <= constitution.target_word_max
        assert chapter_count * constitution.per_section_word_max >= constitution.target_word_min


def test_length_units_and_vietnamese_word_override_are_compiled_separately():
    compiler = ConstraintAndCheckerCompiler()
    chapter = ChapterNode(chapter_id=1, title="Chapter 1", raw_text="Body", word_count=1)
    base = dict(category=BookCategory.POLITICAL, chapters=[chapter], total_l0_chunks=1)

    words = compiler.compile(
        ProcessInput(
            job_id="words",
            file_path="unused.txt",
            mode=SummaryMode.QUICK_OVERVIEW,
            user_prompt="Viết khoảng 1000 từ, tập trung vào lập luận chính.",
        ),
        **base,
    )
    tokens = compiler.compile(
        ProcessInput(
            job_id="tokens",
            file_path="unused.txt",
            mode=SummaryMode.QUICK_OVERVIEW,
            user_prompt="Keep the response around 900 tokens.",
        ),
        **base,
    )
    overview = compiler.compile(
        ProcessInput(
            job_id="overview",
            file_path="unused.txt",
            mode=SummaryMode.QUICK_OVERVIEW,
            user_prompt="Summarize in around 900 words, focusing on the key argument.",
        ),
        **base,
    )

    assert (words.target_word_min, words.target_word_max) == (850, 1150)
    assert (tokens.target_word_min, tokens.target_word_max) == (200, 450)
    assert (tokens.target_token_min, tokens.target_token_max) == (765, 1035)
    assert tokens.length_unit_priority == "tokens"
    assert sum(item.token_min for item in tokens.section_budgets) == 765
    assert sum(item.token_max for item in tokens.section_budgets) == 1035
    assert (overview.target_word_min, overview.target_word_max) == (765, 1035)
    assert overview.per_section_word_min <= overview.per_section_word_max
    assert 4 * overview.per_section_word_min <= overview.target_word_max
    assert 4 * overview.per_section_word_max >= overview.target_word_min
    assert "per_section_budget_adjusted_for_global_length" in overview.warnings


def test_math_technical_constitution_requires_formula_preservation():
    constitution = ConstraintAndCheckerCompiler().compile(
        ProcessInput(job_id="math", file_path="unused.md", mode=SummaryMode.BOOK_STRUCTURE),
        BookCategory.MATH_TECHNICAL,
        [ChapterNode(chapter_id=1, title="Calculus", raw_text="A chapter.", word_count=2)],
        total_l0_chunks=1,
        total_clean_words=1000,
    )

    assert constitution.must_preserve_formulas is True


def test_chapter_math_flag_detects_plain_unicode_equations():
    chapter = TwoTierStructureExtractor._make_chapter(
        1,
        "Derivative",
        "The derivative is given by ∂f/∂x = 2x and the gradient is ∇f.",
    )

    assert chapter.has_math is True


def test_first_markdown_section_heading_is_not_discarded_as_document_title():
    text = "## Opening Remarks\n\nOpening text.\n\n## The Result\n\nResult text."

    chapters = TwoTierStructureExtractor().extract(text)

    assert [chapter.title for chapter in chapters] == ["Opening Remarks", "The Result"]


def test_indented_markdown_code_heading_is_not_treated_as_chapter():
    text = "# Notes\n\nActual prose comes before the code sample.\n\n    # Simulate S\n    x = 1\n"

    chapters = TwoTierStructureExtractor().extract(text)

    assert len(chapters) == 1
    assert "# Simulate S" in chapters[0].raw_text


def test_manifesto_text_keeps_roman_chapters_and_nests_numbered_subsections():
    document = IngestionRouter().read(
        Path("data/sample/political/medium_communist_manifesto/clean.txt")
    )
    cleaned, _, _ = DeterministicCleaner().clean(document)

    chapters = TwoTierStructureExtractor().extract(cleaned)

    assert [chapter.title for chapter in chapters] == [
        "Introduction",
        "I. Bourgeois And Proletarians",
        "II. Proletarians And Communists",
        "III. Socialist And Communist Literature",
        "IV. Position Of The Communists In Relation To The Various Existing Opposition Parties",
    ]


def test_financial_derivatives_text_uses_inferred_sections_instead_of_code_comments():
    document = IngestionRouter().read(
        Path("data/sample/math_technical/book_financial_derivatives/clean.txt")
    )
    cleaned, _, _ = DeterministicCleaner().clean(document)

    chapters = TwoTierStructureExtractor().extract(cleaned)

    assert len(chapters) > 1
    assert all(chapter.inferred for chapter in chapters)
    assert all(not chapter.title.startswith("---") for chapter in chapters)


def test_short_text_layer_page_does_not_require_ocr():
    router = IngestionRouter()

    assert router._page_needs_ocr("156 BIBLIOGRAPHY") is False
    assert router._page_needs_ocr("") is True


def test_running_header_filter_does_not_remove_page_number_prefixed_chapter_headings():
    pages = [
        DocumentPage(
            page_number=index,
            source="text_layer",
            text=f"{index}CHAPTER {index}. CHAPTER TITLE\n\nBody text for chapter {index}.",
        )
        for index in range(1, 7)
    ]

    cleaned = DeterministicCleaner()._remove_running_headers_footers(pages)

    assert [page.text.splitlines()[0] for page in cleaned] == [
        f"{index}CHAPTER {index}. CHAPTER TITLE" for index in range(1, 7)
    ]


def test_table_adjacent_to_markdown_heading_is_saved_as_protected_source(tmp_path):
    table = "| Asset | Value |\n| --- | --- |\n| ABC | 100 |"
    chapter = ChapterNode(
        chapter_id=1,
        title="Chapter I",
        raw_text=f"## Chapter I\n{table}",
        word_count=10,
        has_table=True,
    )
    source_dir = tmp_path / "sources"
    source_dir.mkdir()

    blocks = SmallContextL0Chunker(SimpleBudget())._prepare_blocks(chapter, source_dir)

    table_sources = list(source_dir.glob("*table*.md"))
    assert len(table_sources) == 1
    assert table_sources[0].read_text(encoding="utf-8").strip() == table
    assert any(table_sources[0].name in reference for block in blocks for reference in block.refs)


def test_multiline_latex_environment_is_preserved_by_cleaner():
    formula = "\\begin{align}\nx &= 1 \\\\\n  y &= 2\n\\end{align}"
    document = RawDocument(
        source_path=Path("equations.md"),
        pages=[DocumentPage(page_number=1, source="text_file", text=formula)],
    )

    cleaned, _, _ = DeterministicCleaner().clean(document)

    assert cleaned == formula


def test_recovery_rejects_l0_chunk_with_frontmatter_but_no_chunk_body(tmp_path):
    document = tmp_path / "short-book.md"
    document.write_text(
        "# A Short Book\n\n## Chapter I: Beginning\n\n"
        + "This chapter contains enough readable source text for a valid handoff. " * 24,
        encoding="utf-8",
    )
    request = ProcessInput(job_id="empty-chunk-body", file_path=str(document), mode=SummaryMode.BOOK_STRUCTURE)
    settings = Settings(jobs_dir=tmp_path / "jobs", offline=True)
    first = process_document(request, settings=settings)
    assert first.success

    chunk = next((first.job_dir / "pyramid/L0_chunks").glob("L0_chunk_*.md"))
    text = chunk.read_text(encoding="utf-8")
    closing_delimiter = text.find("\n---\n", 4)
    assert closing_delimiter >= 0
    chunk.write_text(text[: closing_delimiter + len("\n---\n")], encoding="utf-8")

    recovered = process_document(request, settings=settings)

    assert recovered.success is False
    assert recovered.early_status_code is StatusCode.SYSTEM_OR_MODEL_ERROR


def test_plain_numeric_length_request_and_exclusive_upper_bound():
    compiler = ConstraintAndCheckerCompiler()
    chapter = ChapterNode(chapter_id=1, title="Chapter 1", raw_text="Body", word_count=1)
    shared = dict(category=BookCategory.POLITICAL, chapters=[chapter], total_l0_chunks=1)
    specified = compiler.compile(
        ProcessInput(
            job_id="specified-length",
            file_path="unused.txt",
            mode=SummaryMode.BOOK_STRUCTURE,
            user_prompt="Summarize in 900 words.",
        ),
        **shared,
    )
    exclusive = compiler.compile(
        ProcessInput(
            job_id="exclusive-length",
            file_path="unused.txt",
            mode=SummaryMode.QUICK_OVERVIEW,
            user_prompt="Use under 100 words.",
        ),
        **shared,
    )

    assert (specified.target_word_min, specified.target_word_max) == (765, 1035)
    assert (exclusive.target_word_min, exclusive.target_word_max) == (4, 99)
    assert sum(item.word_min for item in exclusive.section_budgets) == 4


def test_output_cap_below_required_section_minimum_returns_length_error(tmp_path):
    source = tmp_path / "valid.txt"
    source.write_text("A useful source sentence with enough words. " * 40, encoding="utf-8")
    result = process_document(
        ProcessInput(job_id="impossible-sections", file_path=str(source), mode=SummaryMode.QUICK_OVERVIEW),
        settings=Settings(jobs_dir=tmp_path / "jobs", offline=True, max_output_words=3),
    )

    assert result.success is False
    assert result.early_status_code is StatusCode.LENGTH_ERROR
    assert "one word" in (result.error_message or "").casefold()


def test_synthesized_mode_requires_space_for_at_least_four_outline_sections():
    with pytest.raises(LengthBudgetError, match="4 required sections"):
        ConstraintAndCheckerCompiler().compile(
            ProcessInput(job_id="short-outline", file_path="unused.txt", mode=SummaryMode.SYNTHESIZED_STRUCTURE),
            BookCategory.POLITICAL,
            [ChapterNode(chapter_id=1, title="One", raw_text="Body", word_count=1)],
            total_l0_chunks=1,
            total_clean_words=1000,
            max_output_words=3,
        )



