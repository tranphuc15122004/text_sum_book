"""Small, shared Markdown structure helpers used across pipeline phases."""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

from markdown_it import MarkdownIt


_PARSER = MarkdownIt("commonmark", {"html": True})
_TABLE_PARSER = MarkdownIt("commonmark", {"html": True}).enable("table")


def markdown_splitlines(markdown: str, *, keepends: bool = False) -> list[str]:
    """Split on Markdown line endings without treating Unicode separators as lines."""
    lines: list[str] = []
    start = 0
    for match in re.finditer(r"\r\n|\r|\n", markdown):
        end = match.end() if keepends else match.start()
        lines.append(markdown[start:end])
        start = match.end()
    if start < len(markdown):
        lines.append(markdown[start:])
    return lines


def markdown_line_offsets(markdown: str) -> list[int]:
    """Return character offsets for Markdown source-line boundaries."""
    offsets = [0]
    for line in markdown_splitlines(markdown, keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


@dataclass(frozen=True, slots=True)
class MarkdownHeading:
    level: int
    title: str
    start_line: int
    end_line: int


def markdown_headings(
    markdown: str,
    *,
    top_level_only: bool = False,
) -> list[MarkdownHeading]:
    """Return visible ATX and Setext headings, excluding code and HTML comments.

    When ``top_level_only`` is true, headings nested inside blockquotes or list
    items are omitted. Their parser token level is nonzero even when the source
    line itself begins with an ATX heading marker.
    """
    tokens = _PARSER.parse(markdown)
    headings: list[MarkdownHeading] = []
    for index, token in enumerate(tokens):
        if token.type != "heading_open" or token.map is None:
            continue
        if top_level_only and token.level != 0:
            continue
        inline = None
        for candidate in tokens[index + 1 :]:
            if candidate.type == "inline":
                inline = candidate
                break
            if candidate.type == "heading_close":
                break
        if inline is None:
            title = ""
        else:
            parts: list[str] = []
            for child in inline.children or []:
                if child.type in {"text", "code_inline"}:
                    parts.append(child.content)
                elif child.type in {"softbreak", "hardbreak"}:
                    parts.append(" ")
            title = " ".join("".join(parts).split())
        headings.append(
            MarkdownHeading(
                level=int(token.tag.removeprefix("h")),
                title=title,
                start_line=token.map[0],
                end_line=token.map[1],
            )
        )
    return headings


def markdown_heading_text(text: str) -> str:
    """Return the visible text of a Markdown heading label."""
    headings = markdown_headings(f"## {text}")
    if len(headings) != 1:
        return " ".join(text.split())
    return headings[0].title


def markdown_code_line_ranges(markdown: str) -> list[tuple[int, int]]:
    """Return source line ranges occupied by fenced or indented code blocks."""
    return [
        (token.map[0], token.map[1])
        for token in _PARSER.parse(markdown)
        if token.type in {"fence", "code_block"} and token.map is not None
    ]


def markdown_table_line_ranges(markdown: str) -> list[tuple[int, int]]:
    """Return source line ranges for GFM tables, including tables in quotes."""
    return [
        (token.map[0], token.map[1])
        for token in _TABLE_PARSER.parse(markdown)
        if token.type == "table_open" and token.map is not None
    ]


def markdown_fenced_code_blocks(markdown: str) -> list[tuple[int, int, str]]:
    """Return fenced-code source ranges and their opening marker strings."""
    return [
        (token.map[0], token.map[1], token.markup)
        for token in _PARSER.parse(markdown)
        if token.type == "fence" and token.map is not None
    ]


def markdown_fences_are_balanced(markdown: str) -> bool:
    """Return whether each parsed fenced block has a closing marker.

    CommonMark's fence token map covers the opening and closing source lines,
    while ``content`` contains only body lines. Comparing those line counts
    also works when a fence is nested in a list or blockquote.
    """
    for token in _PARSER.parse(markdown):
        if token.type != "fence" or token.map is None:
            continue
        source_line_count = token.map[1] - token.map[0]
        body_line_count = len(markdown_splitlines(token.content))
        if source_line_count != body_line_count + 2:
            return False
    return True


def markdown_inline_code_ranges(markdown: str) -> list[tuple[int, int]]:
    """Return character ranges occupied by parsed inline code spans.

    The Markdown parser identifies which inline spans are code. Delimiters are
    then located in their original source block so callers can protect the
    exact source bytes, including spans that continue across lines.
    """
    line_offsets = markdown_line_offsets(markdown)

    ranges: list[tuple[int, int]] = []
    for token in _PARSER.parse(markdown):
        if token.type != "inline" or token.map is None:
            continue
        children = token.children or []
        if not any(child.type == "code_inline" for child in children):
            continue
        start_line, end_line = token.map
        if start_line >= len(line_offsets) or end_line >= len(line_offsets):
            continue
        block_start, block_end = line_offsets[start_line], line_offsets[end_line]
        source = markdown[block_start:block_end]
        content_ranges = _inline_code_content_ranges(token.content, children)
        source_positions = _inline_source_positions(token.content, source)
        for start, end in content_ranges:
            source_start = source_positions[start]
            source_end = source_positions[end - 1] if end > start else -1
            if source_start >= 0 and source_end >= source_start:
                ranges.append((block_start + source_start, block_start + source_end + 1))
    return ranges


def _inline_code_content_ranges(content: str, children: list) -> list[tuple[int, int]]:
    """Locate parsed code spans inside the parser's unprefixed inline source."""
    excluded_ranges: list[tuple[int, int]] = []
    html_cursor = 0
    for child in children:
        if child.type != "html_inline":
            continue
        start = content.find(child.content, html_cursor)
        if start >= 0:
            end = start + len(child.content)
            excluded_ranges.append((start, end))
            html_cursor = end
    excluded_ranges.extend(_inline_link_destination_ranges(content, children))

    code_ranges: list[tuple[int, int]] = []
    cursor = 0
    for child in children:
        if child.type != "code_inline" or not child.markup:
            continue
        span = _find_matching_code_span(content, child.markup, child.content, cursor, excluded_ranges)
        if span is None:
            continue
        code_ranges.append(span)
        cursor = span[1]
    return code_ranges


def _inline_link_destination_ranges(content: str, children: list) -> list[tuple[int, int]]:
    """Exclude literal backticks in inline link destinations from code spans."""
    ranges: list[tuple[int, int]] = []
    cursor = 0
    for child in children:
        if child.type != "link_open":
            continue
        label_end = content.find("](", cursor)
        if label_end < 0:
            continue
        start = label_end + 2
        depth = 1
        index = start
        while index < len(content) and depth:
            if content[index] == "\\":
                index += 2
                continue
            if content[index] == "(":
                depth += 1
            elif content[index] == ")":
                depth -= 1
            index += 1
        if depth == 0:
            ranges.append((start, index - 1))
            cursor = index
    return ranges


def _find_matching_code_span(
    content: str,
    marker: str,
    expected_content: str,
    cursor: int,
    excluded_ranges: list[tuple[int, int]],
) -> tuple[int, int] | None:
    expected = _normalize_code_span_content(expected_content)
    while True:
        opening = _find_backtick_run(content, marker, cursor, skip_escaped=True)
        if opening is None:
            return None
        closing = _find_backtick_run(content, marker, opening + len(marker))
        if closing is None:
            return None
        end = closing + len(marker)
        candidate = (opening, end)
        overlaps_excluded = any(
            opening < excluded_end and excluded_start < end
            for excluded_start, excluded_end in excluded_ranges
        )
        if not overlaps_excluded and _normalize_code_span_content(
            content[opening + len(marker):closing]
        ) == expected:
            return candidate
        cursor = opening + len(marker)


def _normalize_code_span_content(content: str) -> str:
    normalized = re.sub(r"\r\n|\r|\n", " ", content)
    if (
        len(normalized) >= 2
        and normalized.startswith(" ")
        and normalized.endswith(" ")
        and normalized.strip()
    ):
        normalized = normalized[1:-1]
    return normalized


def _inline_source_positions(content: str, source: str) -> list[int]:
    """Map inline-source characters to their positions after container prefixes."""
    if content == source:
        return list(range(len(content)))
    positions = [-1] * len(content)
    matcher = SequenceMatcher(None, content, source)
    for content_start, source_start, size in matcher.get_matching_blocks():
        for offset in range(size):
            positions[content_start + offset] = source_start + offset
    return positions


def _find_backtick_run(
    source: str,
    marker: str,
    start: int,
    *,
    skip_escaped: bool = False,
) -> int | None:
    """Find a backtick run whose exact length matches ``marker``."""
    index = start
    while index < len(source):
        index = source.find("`", index)
        if index < 0:
            return None
        end = index + 1
        while end < len(source) and source[end] == "`":
            end += 1
        run_length = end - index
        if run_length == len(marker):
            slash_count = 0
            preceding = index - 1
            while preceding >= 0 and source[preceding] == "\\":
                slash_count += 1
                preceding -= 1
            if not skip_escaped or slash_count % 2 == 0:
                return index
        index = end
    return None


def markdown_without_code_blocks(markdown: str) -> str:
    """Blank code blocks while retaining their line count for audits."""
    lines = markdown_splitlines(markdown, keepends=True)
    for start, end in reversed(markdown_code_line_ranges(markdown)):
        lines[start:end] = [
            _line_ending(line)
            for line in lines[start:end]
        ]
    return "".join(lines)


def _line_ending(line: str) -> str:
    match = re.search(r"(\r\n|\r|\n)$", line)
    return match.group(1) if match else ""


def strip_html_tags(text: str) -> str:
    """Drop inline HTML tags when comparing a rendered heading label."""
    return " ".join(re.sub(r"</?[^>]+>", " ", text).split())
