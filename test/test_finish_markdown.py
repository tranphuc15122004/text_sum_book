from __future__ import annotations

from pathlib import Path

import pytest
from markdown_it import MarkdownIt

from src.phase3_finish.markdown import (
    FinishMarkdownError,
    build_final_markdown,
    render_final_markdown,
    validate_final_markdown,
)
from src.markdown_utils import markdown_inline_code_ranges


class Counter:
    def count_text(self, text: str) -> int:
        return len(text.split())


def test_inline_code_source_ranges_skip_escaped_backticks():
    markdown = r"\`literal` then `actual`"

    ranges = markdown_inline_code_ranges(markdown)

    assert [markdown[start:end] for start, end in ranges] == ["` then `"]


def test_build_final_markdown_preserves_source_payload_once_and_in_order(tmp_path: Path):
    source = "| Name | Value |\n| --- | ---: |\n| alpha | 1 |\n"
    (tmp_path / "pyramid/L0_sources").mkdir(parents=True)
    (tmp_path / "pyramid/L0_sources/table.md").write_text(source, encoding="utf-8")
    summary = (
        "## First\n\nIntro.\n\n### Preserved source blocks\n\n"
        "<!-- TEXTSUM_PRESERVED_SOURCE: pyramid/L0_sources/table.md -->\n\n"
        "**Source:** `pyramid/L0_sources/table.md`\n\n"
        f"{source.strip()}\n\n<!-- /TEXTSUM_PRESERVED_SOURCE -->\n\n"
        "<!-- source: L0_chunk_0001 -->\n\n"
        "## Second\n\nClosing.\n\n<!-- source: L0_chunk_0002 -->\n"
    )

    built = build_final_markdown(
        summary,
        [("L4_one", "First"), ("L4_two", "Second")],
        job_dir=tmp_path,
    )

    assert built.markdown.startswith("# Book Summary\n\n## First\n")
    assert built.markdown.index("## First") < built.markdown.index("## Second")
    assert built.markdown.count(source.strip()) == 1
    assert "TEXTSUM_PRESERVED_SOURCE" not in built.markdown
    assert "L0_sources/table.md" not in built.markdown
    assert built.source_payloads[0].sha256

    replayed = render_final_markdown(
        "Book Summary",
        [("L4_one", "First"), ("L4_two", "Second")],
        built.editable_section_texts,
        built.source_payloads,
    )
    assert replayed.markdown == built.markdown


def test_final_section_parser_keeps_quoted_headings_inside_the_section(tmp_path: Path):
    built = build_final_markdown(
        "## Chapter\n\nSummary prose.\n\n> ## Quoted heading\n> Quoted text.\n\n"
        "- ## List heading\n  List text.\n\nMore prose.",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )

    result = validate_final_markdown(
        built.markdown,
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
        expected_headings=["Chapter"],
    )

    assert result.passed
    assert "> ## Quoted heading" in built.markdown
    assert "## List heading" in built.markdown


def test_heading_labels_with_inline_markdown_match_the_plan(tmp_path: Path):
    heading = "Chapter 1: The *Energy* Question"
    built = build_final_markdown(
        f"## {heading}\n\nA summary paragraph.",
        [("chapter_1", heading)],
        job_dir=tmp_path,
    )

    assert f"## {heading}" in built.markdown


def test_final_gate_matches_inline_code_in_planned_heading():
    markdown = "# Summary\n\n## Using `map()`\n\nThe function maps each item."

    result = validate_final_markdown(
        markdown,
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
        expected_headings=["Using `map()`"],
    )

    assert result.passed


def test_protected_payload_with_heading_text_does_not_mask_the_heading():
    result = validate_final_markdown(
        "# Summary\n\n## Chapter\n\nNarrative text.\n\nChapter",
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
        protected_payloads=["Chapter"],
        expected_headings=["Chapter"],
    )

    assert result.passed


def test_render_removes_trace_comments_but_keeps_comments_inside_code():
    built = render_final_markdown(
        "Book Summary",
        [("chapter", "Chapter")],
        {
            "chapter": (
                "Visible prose. <!-- source: L0_injected -->\n\n"
                "```html\n<!-- source: example inside code -->\n```"
            )
        },
        [],
    )

    assert "L0_injected" not in built.markdown
    assert "<!-- source: example inside code -->" in built.markdown


def test_duplicate_prose_copy_of_protected_payload_does_not_break_validation(tmp_path: Path):
    source = "| Name | Value |\n| --- | --- |\n| alpha | 1 |"
    source_path = tmp_path / "pyramid/L0_sources/table.md"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(source, encoding="utf-8")
    summary = (
        "## Chapter\n\n"
        f"The table is reproduced here:\n\n{source}\n\n"
        "<!-- TEXTSUM_PRESERVED_SOURCE: pyramid/L0_sources/table.md -->\n\n"
        "**Source:** `pyramid/L0_sources/table.md`\n\n"
        f"{source}\n\n<!-- /TEXTSUM_PRESERVED_SOURCE -->"
    )

    built = build_final_markdown(summary, [("chapter", "Chapter")], job_dir=tmp_path)
    gate = validate_final_markdown(
        built.markdown,
        unit="words",
        minimum=1,
        maximum=200,
        counter=Counter(),
        protected_payloads=[source],
        expected_headings=["Chapter"],
    )

    assert gate.passed
    assert built.markdown.count(source) == 2


def test_blockquoted_fenced_code_is_not_normalized_as_latex():
    code = "> ~~~text\n> \\(x + 1\\)\n> ~~~"
    built = render_final_markdown(
        "Book Summary",
        [("chapter", "Chapter")],
        {"chapter": code},
        [],
    )

    assert code in built.markdown
    assert "$x + 1$" not in built.markdown


def test_normalizes_only_editable_markdown_and_wide_tables(tmp_path: Path):
    wide_table = (
        "| A | B | C | D | E | F | G |\n"
        "| - | - | - | - | - | - | - |\n"
        "| 1 | 2 | 3 | 4 | 5 | 6 | 7 |"
    )
    summary = (
        "## Math\n\nEquation \\(x \\Rightarrow y\\).\n\n"
        "```text\nprice = $5\n```\n\n"
        f"{wide_table}\n\n<!-- source: L0_chunk_0001 -->\n"
    )
    built = build_final_markdown(summary, [("L4_math", "Math")], job_dir=tmp_path)

    assert "Equation $x \\Rightarrow y$." in built.markdown
    assert "price = $5" in built.markdown
    assert "| A | B | C | D | E | F | G |" not in built.markdown
    assert "**G:** 7" in built.markdown
    replayed = render_final_markdown(
        built.title,
        built.output_sections,
        built.editable_section_texts,
        built.source_payloads,
    )
    assert replayed.markdown == built.markdown


def test_final_gate_rejects_unconverted_tables_wider_than_six_columns():
    wide_table = (
        "# Summary\n\n## Chapter\n\n"
        "| A | B | C | D | E | F | G |\n"
        "| - | - | - | - | - | - | - |\n"
        "| 1 | 2 | 3 | 4 | 5 | 6 | 7 |"
    )

    with pytest.raises(FinishMarkdownError, match="exceeds six columns"):
        validate_final_markdown(
            wide_table,
            unit="words",
            minimum=1,
            maximum=100,
            counter=Counter(),
        )


def test_headings_inside_fenced_code_do_not_split_summary_sections(tmp_path: Path):
    summary = (
        "## First\n\n"
        "Opening prose.\n\n"
        "```markdown\n## Second\nExample heading inside code.\n```\n\n"
        "## Second\n\nActual second section."
    )

    built = build_final_markdown(
        summary,
        [("first", "First"), ("second", "Second")],
        job_dir=tmp_path,
    )

    assert "```markdown\n## Second\nExample heading inside code.\n```" in built.section_texts["first"]
    assert built.section_texts["second"] == "Actual second section."


def test_code_sample_headings_and_source_marker_strings_do_not_trip_visible_markdown_gate():
    markdown = (
        "# Summary\n\n## Chapter\n\n"
        "```markdown\n# not a document heading\n<!-- source: example -->\n```\n"
    )
    result = validate_final_markdown(
        markdown,
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
    )
    assert result.passed


def test_final_gate_rejects_unbalanced_math_delimiters_and_ignores_code_dollars():
    with pytest.raises(FinishMarkdownError, match="math delimiter"):
        validate_final_markdown(
            "# Summary\n\n## Chapter\n\nFormula $x + 1.",
            unit="words",
            minimum=1,
            maximum=30,
            counter=Counter(),
        )

    with pytest.raises(FinishMarkdownError, match="math delimiter"):
        validate_final_markdown(
            "# Summary\n\n## Chapter\n\n$$\nx = 1\n",
            unit="words",
            minimum=1,
            maximum=30,
            counter=Counter(),
        )

    with pytest.raises(FinishMarkdownError, match="math delimiter"):
        validate_final_markdown(
            "# Summary\n\n## Chapter\n\nFormula \\(x + 1.",
            unit="words",
            minimum=1,
            maximum=30,
            counter=Counter(),
        )

    balanced_math = validate_final_markdown(
        "# Summary\n\n## Chapter\n\nFormula \\(x + 1\\) and $y = 2$.",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
    )
    assert balanced_math.passed

    result = validate_final_markdown(
        "# Summary\n\n## Chapter\n\nThe amount is $5 and the variable is $x$.\n\n`print('$6')`",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
    )
    assert result.passed

    with pytest.raises(FinishMarkdownError, match="math delimiter"):
        validate_final_markdown(
            "# Summary\n\n## Chapter\n\nFormula $x + 1 and $y + 2.",
            unit="words",
            minimum=1,
            maximum=30,
            counter=Counter(),
        )


@pytest.mark.parametrize(
    "marker",
    ["✓01", "?02", "[FORMULA_02_A]", "[TABLE_01_A]", "REQ_01"],
)
def test_final_gate_rejects_internal_markers_outside_code_or_protected_payload(marker: str):
    markdown = f"# Summary\n\n## Chapter\n\nUnintended marker {marker}."
    with pytest.raises(FinishMarkdownError, match="internal marker"):
        validate_final_markdown(
            markdown,
            unit="words",
            minimum=1,
            maximum=30,
            counter=Counter(),
        )

    preserved = validate_final_markdown(
        f"# Summary\n\n## Chapter\n\n{marker}",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
        protected_payloads=[marker],
    )
    assert preserved.passed

    code_example = validate_final_markdown(
        f"# Summary\n\n## Chapter\n\n```text\n{marker}\n```",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
    )
    assert code_example.passed

    formula = validate_final_markdown(
        f"# Summary\n\n## Chapter\n\n$A = {marker}$",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
    )
    assert formula.passed


def test_final_gate_does_not_hide_internal_markers_between_unmatched_backticks():
    markdown = "# Summary\n\n## Chapter\n\nA literal ` in this paragraph.\n\nREQ_01 must remain visible.\n\nAnother literal ` here."

    with pytest.raises(FinishMarkdownError, match="internal marker"):
        validate_final_markdown(
            markdown,
            unit="words",
            minimum=1,
            maximum=50,
            counter=Counter(),
        )


def test_final_gate_ignores_internal_marker_inside_non_source_html_comment():
    result = validate_final_markdown(
        "# Summary\n\n## Chapter\n\n<!-- implementation note: REQ_01 -->\nVisible prose.",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
    )
    assert result.passed


def test_final_gate_rejects_invisible_or_unplanned_section_headings():
    hidden = "# Summary\n\n## Chapter A\n\nText.\n\n<!--\n## Chapter B\n-->\n\n### Chapter B\n\nText."
    with pytest.raises(FinishMarkdownError, match="section headings"):
        validate_final_markdown(
            hidden,
            unit="words",
            minimum=1,
            maximum=50,
            counter=Counter(),
            expected_headings=["Chapter A", "Chapter B"],
        )

    extra = "# Summary\n\n## Chapter A\n\nText.\n\n  ## Hidden extra heading"
    with pytest.raises(FinishMarkdownError, match="section headings"):
        validate_final_markdown(
            extra,
            unit="words",
            minimum=1,
            maximum=50,
            counter=Counter(),
            expected_headings=["Chapter A"],
        )


def test_final_gate_rejects_unterminated_html_comments_and_indented_second_h1():
    for markdown in (
        "# Summary\n\n## Chapter\n\nVisible text.\n\n<!-- hidden forever",
        "# Summary\n\n## Chapter\n\nText.\n\n  # Another top-level heading",
    ):
        with pytest.raises(FinishMarkdownError):
            validate_final_markdown(
                markdown,
                unit="words",
                minimum=1,
                maximum=50,
                counter=Counter(),
            )


def test_build_sections_match_inline_code_heading_and_keep_indented_code(tmp_path: Path):
    built = build_final_markdown(
        "## Using `map()`\n\n    return allowed\n",
        [("chapter", "Using map()")],
        job_dir=tmp_path,
    )

    assert built.editable_section_texts["chapter"] == "    return allowed"
    assert "    return allowed" in built.markdown


def test_build_preserves_fence_boundary_before_next_heading_and_code_marker_literals(tmp_path: Path):
    summary = (
        "## First\n\n```markdown\nTEXTSUM_PRESERVED_SOURCE\n```\n"
        "## Second\n\nSecond text."
    )
    built = build_final_markdown(
        summary,
        [("first", "First"), ("second", "Second")],
        job_dir=tmp_path,
    )

    assert "TEXTSUM_PRESERVED_SOURCE" in built.section_texts["first"]
    assert built.section_texts["second"] == "Second text."


def test_preserved_source_wrapper_inside_code_is_not_promoted_to_payload(tmp_path: Path):
    source_text = "immutable source text"
    source_path = tmp_path / "pyramid/L0_sources/source.md"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(source_text, encoding="utf-8")
    tick = chr(96)
    fence = tick * 3
    wrapper = (
        "<!-- TEXTSUM_PRESERVED_SOURCE: pyramid/L0_sources/source.md -->\n\n"
        "**Source:** " + tick + "pyramid/L0_sources/source.md" + tick + "\n\n"
        + source_text + "\n\n<!-- /TEXTSUM_PRESERVED_SOURCE -->"
    )

    built = build_final_markdown(
        "## Chapter\n\n" + fence + "markdown\n" + wrapper + "\n" + fence,
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )

    assert not built.source_payloads
    assert wrapper in built.section_texts["chapter"]


def test_final_gate_accepts_numeric_math_and_currency_without_cross_pairing():
    result = validate_final_markdown(
        "# Summary\n\n## Chapter\n\nThe equation is $2$ and $2-1$. The fee is $5 and the balance is $x$.",
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
    )
    assert result.passed


@pytest.mark.parametrize(
    "sentence",
    [
        "The fee is $10.",
        "The amount is $10.50.",
        "The price rose from $10 to $20, then to $30.",
        "The budget was $10 million.",
    ],
)
def test_final_gate_accepts_currency_amounts(sentence: str):
    result = validate_final_markdown(
        f"# Summary\n\n## Chapter\n\n{sentence}",
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
    )

    assert result.passed


def test_final_gate_handles_escaped_pipe_tables_and_gfm_without_outer_pipes():
    markdown = (
        "# Summary\n\n## Chapter\n\n"
        "Name | Note\n--- | ---\nalpha | left \\| right\n"
    )
    result = validate_final_markdown(
        markdown,
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
    )
    assert result.passed


def test_protected_payload_validation_handles_overlapping_source_text():
    result = validate_final_markdown(
        "# Summary\n\n## Chapter\n\nExact source Alpha and Beta\n\nExact source Alpha",
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
        protected_payloads=["Exact source Alpha", "Exact source Alpha and Beta"],
    )
    assert result.passed


def test_display_math_normalization_is_standalone_in_prose(tmp_path: Path):
    built = build_final_markdown(
        "## Chapter\n\nBefore. \\[x = 1\\] After.",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )
    assert "Before.\n\n$$\nx = 1\n$$\n\nAfter." in built.markdown


def test_display_math_normalization_keeps_blockquote_structure(tmp_path: Path):
    built = build_final_markdown(
        "## Chapter\n\n> Before.\n> \\[\n> x = 1\n> \\]\n> After.",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )

    assert "> Before.\n> $$\n> x = 1\n> $$\n> After." in built.markdown

    result = validate_final_markdown(
        built.markdown,
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
        expected_headings=["Chapter"],
    )

    assert result.passed


@pytest.mark.parametrize(
    "expression",
    ["  \\[\n  x ^ 2\n  \\]", "  \\[x ^ 2\\]"],
)
def test_display_math_normalization_keeps_list_item_structure(tmp_path: Path, expression: str):
    built = build_final_markdown(
        f"## Chapter\n\n- Use this formula:\n{expression}\n  It matters.",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )

    assert "- Use this formula:\n  $$\n  x ^ 2\n  $$\n  It matters." in built.markdown
    rendered = MarkdownIt("commonmark").render(built.markdown)
    assert "<li>Use this formula:" in rendered
    assert "It matters.</li>" in rendered


def test_inline_math_normalization_removes_delimiter_adjacent_spaces(tmp_path: Path):
    built = build_final_markdown(
        "## Chapter\n\nThis relation is $ a + b $.",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )

    result = validate_final_markdown(
        built.markdown,
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
    )

    assert result.passed
    assert "This relation is $a + b$." in built.markdown


def test_final_gate_ignores_protected_escaped_pipe_table_when_validating_editable_tables():
    source_table = "| Name | Expression |\n| --- | --- |\n| alpha | a\\|b |"
    result = validate_final_markdown(
        f"# Summary\n\n## Chapter\n\n{source_table}",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
        protected_payloads=[source_table],
    )
    assert result.passed


def test_final_gate_accepts_indented_closing_fence_and_rejects_second_setext_h1():
    fenced = validate_final_markdown(
        "# Summary\n\n## Chapter\n\n```text\nexample\n   ```\n",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
    )
    assert fenced.passed

    with pytest.raises(FinishMarkdownError, match="exactly one top-level heading"):
        validate_final_markdown(
            "# Summary\n\n## Chapter\n\nAnother title\n===\n",
            unit="words",
            minimum=1,
            maximum=30,
            counter=Counter(),
        )


def test_final_gate_accepts_tilde_markers_inside_indented_code():
    result = validate_final_markdown(
        "# Summary\n\n## Chapter\n\n    ~~~literal\n    example code\n",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
    )

    assert result.passed


def test_final_gate_ignores_fence_markers_inside_html_comments():
    result = validate_final_markdown(
        "# Summary\n\n## Chapter\n\n<!--\n~~~ literal\n-->\n\nVisible prose.",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
    )

    assert result.passed


def test_final_gate_accepts_balanced_blockquoted_fence_and_rejects_unclosed_one():
    valid = validate_final_markdown(
        "# Summary\n\n## Chapter\n\n> ~~~text\n> example code\n> ~~~",
        unit="words",
        minimum=1,
        maximum=30,
        counter=Counter(),
    )

    assert valid.passed
    with pytest.raises(FinishMarkdownError, match="unclosed code fence"):
        validate_final_markdown(
            "# Summary\n\n## Chapter\n\n> ~~~text\n> example code",
            unit="words",
            minimum=1,
            maximum=30,
            counter=Counter(),
        )


def test_final_gate_rejects_unclosed_fence_at_start_of_list_item():
    markdown = (
        "# Summary\n\n## Chapter\n\n"
        "- ```python\n"
        "  print(1)\n\n"
        "  This text is swallowed by an unclosed fence."
    )

    with pytest.raises(FinishMarkdownError, match="unclosed code fence"):
        validate_final_markdown(
            markdown,
            unit="words",
            minimum=1,
            maximum=50,
            counter=Counter(),
        )


@pytest.mark.parametrize(
    "example",
    [
        "- ```python\n  print(1)\n  ```",
        "10. ```python\n    print(1)\n    ```",
        "10. Example\n\n    ```python\n    print(1)\n    ```",
        "- outer\n  - inner\n    ```python\n    print(1)\n    ```",
    "> - ```python\n>   print(1)\n>   ```",
    "  ```python\n  print(1)\n  ```",
    "> ~~~text\n> example\n> ~~~",
        "```text\nleft\u2028right\n```",
    "    ~~~literal\n    example code",
],
)
def test_final_gate_accepts_valid_fences_in_list_quote_and_indented_code(example: str):
    result = validate_final_markdown(
        f"# Summary\n\n## Chapter\n\n{example}\n\nVisible prose.",
        unit="words",
        minimum=1,
        maximum=50,
        counter=Counter(),
    )

    assert result.passed


def test_final_gate_preserves_protected_table_when_it_is_repeated_inside_code(tmp_path: Path):
    source = "| A | B | C | D | E | F | G |\n| --- | --- | --- | --- | --- | --- | --- |\n| 1 | 2 | 3 | 4 | 5 | 6 | 7 |"
    source_path = tmp_path / "pyramid/L0_sources/table.md"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(source, encoding="utf-8")
    summary = (
        "## Data\n\n### Preserved source blocks\n\n"
        "<!-- TEXTSUM_PRESERVED_SOURCE: pyramid/L0_sources/table.md -->\n\n"
        "**Source:** `pyramid/L0_sources/table.md`\n\n"
        f"{source}\n\n<!-- /TEXTSUM_PRESERVED_SOURCE -->\n\n"
        "## Example\n\n"
        "```markdown\n"
        f"{source}\n"
        "```\n"
    )
    built = build_final_markdown(summary, [("data", "Data"), ("example", "Example")], job_dir=tmp_path)

    result = validate_final_markdown(
        built.markdown,
        unit="words",
        minimum=1,
        maximum=100,
        counter=Counter(),
        protected_payloads=[source],
        expected_headings=["Data", "Example"],
    )

    assert result.passed


def test_final_gate_preserves_protected_table_when_repeated_inside_multiline_inline_code(tmp_path: Path):
    source = "| A | B | C | D | E | F | G |\n| --- | --- | --- | --- | --- | --- | --- |\n| 1 | 2 | 3 | 4 | 5 | 6 | 7 |"
    source_path = tmp_path / "pyramid/L0_sources/table.md"
    source_path.parent.mkdir(parents=True)
    source_path.write_text(source, encoding="utf-8")
    summary = (
        "## Data\n\n### Preserved source blocks\n\n"
        "<!-- TEXTSUM_PRESERVED_SOURCE: pyramid/L0_sources/table.md -->\n\n"
        "**Source:** `pyramid/L0_sources/table.md`\n\n"
        f"{source}\n\n<!-- /TEXTSUM_PRESERVED_SOURCE -->\n\n"
        "## Example\n\n"
        f"[Reference](https://example.org/`path`) and `{source}`\n"
    )
    built = build_final_markdown(summary, [("data", "Data"), ("example", "Example")], job_dir=tmp_path)

    result = validate_final_markdown(
        built.markdown,
        unit="words",
        minimum=1,
        maximum=100,
        counter=Counter(),
        protected_payloads=[source],
        expected_headings=["Data", "Example"],
    )

    assert result.passed


def test_normalizer_converts_wide_tables_inside_blockquotes(tmp_path: Path):
    table = (
        "> | A | B | C | D | E | F | G |\n"
        "> | --- | --- | --- | --- | --- | --- | --- |\n"
        "> | 1 | 2 | 3 | 4 | 5 | 6 | 7 |"
    )

    built = build_final_markdown(
        f"## Chapter\n\n{table}",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )

    assert "> - **A:** 1; **B:** 2; **C:** 3; **D:** 4; **E:** 5; **F:** 6; **G:** 7" in built.markdown
    assert "> | A | B | C | D | E | F | G |" not in built.markdown


def test_normalizer_accepts_equivalent_blockquote_prefixes_in_table(tmp_path: Path):
    table = "> | A | B | C | D | E | F | G |\n> | --- | --- | --- | --- | --- | --- | --- |\n>| 1 | 2 | 3 | 4 | 5 | 6 | 7 |"

    built = build_final_markdown(
        f"## Chapter\n\n{table}",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )

    assert "> - **A:** 1; **B:** 2; **C:** 3; **D:** 4; **E:** 5; **F:** 6; **G:** 7" in built.markdown


def test_normalizer_keeps_prose_after_a_table_without_a_blank_line(tmp_path: Path):
    body = (
        "| A | B | C | D | E | F | G |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        "| 1 | 2 | 3 | 4 | 5 | 6 | 7 |\n"
        "This sentence follows the table."
    )

    built = build_final_markdown(
        f"## Chapter\n\n{body}",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )

    assert "**G:** 7" in built.markdown
    assert "This sentence follows the table." in built.markdown
    assert "**G:** This sentence follows the table." not in built.markdown


def test_section_extraction_preserves_unicode_line_separator_characters(tmp_path: Path):
    summary = "## First\n\nalpha\u2028beta\n\n## Second\n\nsecond section."

    built = build_final_markdown(
        summary,
        [("first", "First"), ("second", "Second")],
        job_dir=tmp_path,
    )

    assert built.section_texts["first"] == "alpha\u2028beta"
    assert built.section_texts["second"] == "second section."


def test_rejects_missing_or_repeated_section_and_invalid_source_marker(tmp_path: Path):
    with pytest.raises(FinishMarkdownError, match="section"):
        build_final_markdown("## Other\n\nText", [("L4_one", "Expected")], job_dir=tmp_path)

    bad = (
        "## Expected\n\n### Preserved source blocks\n\n"
        "<!-- TEXTSUM_PRESERVED_SOURCE: ../../outside.md -->\n\n"
        "**Source:** `../../outside.md`\n\nsecret\n\n<!-- /TEXTSUM_PRESERVED_SOURCE -->\n"
    )
    with pytest.raises(FinishMarkdownError, match="unsafe|missing"):
        build_final_markdown(bad, [("L4_one", "Expected")], job_dir=tmp_path)

    source_path = tmp_path / "pyramid/L0_sources/quote.md"
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source_path.write_text("An exact source quotation.", encoding="utf-8")
    block = (
        "<!-- TEXTSUM_PRESERVED_SOURCE: pyramid/L0_sources/quote.md -->\n\n"
        "**Source:** `pyramid/L0_sources/quote.md`\n\n"
        "An exact source quotation.\n\n<!-- /TEXTSUM_PRESERVED_SOURCE -->"
    )
    with pytest.raises(FinishMarkdownError, match="repeated"):
        build_final_markdown(
            f"## Expected\n\n{block}\n\n{block}",
            [("L4_one", "Expected")],
            job_dir=tmp_path,
        )

    with pytest.raises(FinishMarkdownError, match="malformed|incomplete"):
        build_final_markdown(
            "## Expected\n\n<!-- TEXTSUM_PRESERVED_SOURCE: incomplete",
            [("L4_one", "Expected")],
            job_dir=tmp_path,
        )


def test_final_length_gate_counts_user_visible_markdown_with_requested_unit():
    result = validate_final_markdown(
        "# Summary\n\n## Chapter\n\nFour visible words here now.",
        unit="words",
        minimum=7,
        maximum=7,
        counter=Counter(),
    )
    assert result.actual == 7
    assert result.passed

    token_result = validate_final_markdown(
        "# Summary\n\n## Chapter\n\nFour visible words here now.",
        unit="tokens",
        minimum=1,
        maximum=1,
        counter=Counter(),
    )
    assert token_result.actual != 1
    assert not token_result.passed


def test_two_column_table_immediately_followed_by_prose_passes_final_gate(tmp_path: Path):
    body = (
        "| Metric | Value |\n"
        "| --- | --- |\n"
        "| Latency | 12 ms |\n"
        "This prose follows the two-column table directly."
    )
    built = build_final_markdown(
        f"## Results\n\n{body}",
        [("results", "Results")],
        job_dir=tmp_path,
    )
    gate = validate_final_markdown(
        built.markdown,
        unit="words",
        minimum=1,
        maximum=100,
        counter=Counter(),
        expected_headings=["Results"],
    )

    assert gate.passed
    assert "| Latency | 12 ms |\n\nThis prose follows the two-column table directly." in built.markdown


def test_display_math_starting_a_list_item_stays_inside_the_list(tmp_path: Path):
    from markdown_it import MarkdownIt

    body = "- \\[x + y = 3\\]\n  The formula is part of this item."
    built = build_final_markdown(
        f"## Chapter\n\n{body}",
        [("chapter", "Chapter")],
        job_dir=tmp_path,
    )
    gate = validate_final_markdown(
        built.markdown,
        unit="words",
        minimum=1,
        maximum=100,
        counter=Counter(),
        expected_headings=["Chapter"],
    )
    html = MarkdownIt("commonmark").render(built.markdown)

    assert gate.passed
    assert "<li></li>" not in html
    assert "<li>" in html
    assert "x + y = 3" in html.split("<li>", 1)[1].split("</li>", 1)[0]
    assert "The formula is part of this item." in html.split("<li>", 1)[1].split("</li>", 1)[0]
    replayed = render_final_markdown(
        built.title,
        built.output_sections,
        built.editable_section_texts,
        built.source_payloads,
    )
    assert replayed.markdown == built.markdown

