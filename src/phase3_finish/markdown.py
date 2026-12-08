"""Deterministic, source-preserving Markdown handling for Phase 3."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Literal, Sequence

from src.markdown_utils import (
    markdown_code_line_ranges,
    markdown_fences_are_balanced,
    markdown_heading_text,
    markdown_headings,
    markdown_inline_code_ranges,
    markdown_line_offsets,
    markdown_splitlines,
    markdown_table_line_ranges,
)


class FinishMarkdownError(ValueError):
    """Raised when a draft cannot be normalized without losing structure."""


@dataclass(frozen=True, slots=True)
class SourcePayload:
    reference: str
    section_id: str
    text: str
    sha256: str
    placeholder: str


@dataclass(slots=True)
class MarkdownBuild:
    markdown: str
    section_texts: dict[str, str]
    editable_section_texts: dict[str, str] = field(default_factory=dict)
    output_sections: list[tuple[str, str]] = field(default_factory=list)
    title: str = "Book Summary"
    source_payloads: list[SourcePayload] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class LengthGate:
    unit: Literal["words", "tokens"]
    minimum: int
    maximum: int
    actual: int
    passed: bool


_PRESERVED_BLOCK = re.compile(
    r"(?ms)^<!-- TEXTSUM_PRESERVED_SOURCE: ([^\n]+) -->\n\n"
    r"\*\*Source:\*\* `([^`]+)`\n\n(.*?)\n\n"
    r"<!-- /TEXTSUM_PRESERVED_SOURCE -->"
)
_TRACE_COMMENT = re.compile(r"(?m)^<!-- source: [^\n]* -->[ \t]*\n?")
_WORD = re.compile(r"(?u)\b[\w]+(?:['’][\w]+)?\b")
_TOKEN = re.compile(r"\ue000(\d+)\ue001")
_INTERNAL_MARKER = re.compile(
    r"(?<![\w])(?:✓\s*\d{1,}|\?\s*\d{1,}|"
    r"\[(?:FORMULA|TABLE)_[A-Z0-9_-]+\]|REQ_[A-Z0-9_-]+)(?![\w])",
    re.IGNORECASE,
)


def build_final_markdown(
    summary_markdown: str,
    output_sections: list[tuple[str, str]],
    *,
    job_dir: Path,
    title: str = "Book Summary",
) -> MarkdownBuild:
    """Turn the checked Summary draft into user-facing Markdown.

    ``output_sections`` contains ``(node_id, displayed_heading)`` pairs in the
    execution-plan order. Protected source data is checked against the source
    artifact before its wrapper and private job path are removed.
    """
    if not output_sections:
        raise FinishMarkdownError("Summary has no output sections")
    if len({node_id for node_id, _ in output_sections}) != len(output_sections):
        raise FinishMarkdownError("Summary output section identifiers are repeated")

    job_root = job_dir.expanduser().resolve()
    payloads: list[SourcePayload] = []
    payload_by_marker: dict[str, SourcePayload] = {}

    def protect_source(match: re.Match[str]) -> str:
        reference, displayed_reference, payload = match.groups()
        if reference != displayed_reference:
            raise FinishMarkdownError("preserved source marker and displayed source path differ")
        source_path = _safe_source_path(job_root, reference)
        if source_path is None or not source_path.is_file():
            raise FinishMarkdownError(f"preserved source path is unsafe or missing: {reference}")
        try:
            source_text = source_path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as error:
            raise FinishMarkdownError(f"preserved source cannot be read: {reference}") from error
        if payload != source_text:
            raise FinishMarkdownError(f"preserved source payload changed: {reference}")
        marker = f"\ue000{len(payload_by_marker)}\ue001"
        source_payload = SourcePayload(
            reference=reference,
            section_id="",
            text=payload,
            sha256=hashlib.sha256(payload.encode("utf-8")).hexdigest(),
            placeholder=marker,
        )
        payload_by_marker[marker] = source_payload
        payloads.append(source_payload)
        return marker

    line_offsets = markdown_line_offsets(summary_markdown)
    code_ranges = markdown_code_line_ranges(summary_markdown)
    code_offsets = [
        (line_offsets[start], line_offsets[end])
        for start, end in code_ranges
        if start < len(line_offsets) and end < len(line_offsets)
    ]
    source_matches: list[tuple[re.Match[str], str]] = []
    for match in _PRESERVED_BLOCK.finditer(summary_markdown):
        if any(start <= match.start() < end for start, end in code_offsets):
            continue
        source_matches.append((match, protect_source(match)))
    protected = summary_markdown
    for match, marker in reversed(source_matches):
        protected = protected[: match.start()] + marker + protected[match.end() :]
    refs = [item.reference for item in payloads]
    if len(refs) != len(set(refs)):
        raise FinishMarkdownError("a preserved source payload is repeated")

    clean_summary = _strip_html_comments(protected)
    marker_audit, _summary_code = _mask_code(clean_summary)
    if "TEXTSUM_PRESERVED_SOURCE" in marker_audit or "<!-- /TEXTSUM_PRESERVED_SOURCE" in marker_audit:
        raise FinishMarkdownError("preserved source block is malformed or incomplete")
    parsed_headings = [
        item
        for item in markdown_headings(clean_summary, top_level_only=True)
        if item.level == 2
    ]
    expected_titles = [markdown_heading_text(heading) for _, heading in output_sections]
    observed_titles = [item.title for item in parsed_headings]
    if observed_titles != expected_titles:
        raise FinishMarkdownError("Summary section headings do not match the output plan")
    headings = [
        (node_id, heading, parsed_headings[index])
        for index, (node_id, heading) in enumerate(output_sections)
    ]

    editable_section_texts: dict[str, str] = {}
    source_payloads_by_section: dict[str, list[SourcePayload]] = {node_id: [] for node_id, _ in output_sections}
    summary_lines = markdown_splitlines(clean_summary, keepends=True)
    for index, (node_id, heading, heading_token) in enumerate(headings):
        next_start = headings[index + 1][2].start_line if index + 1 < len(headings) else len(summary_lines)
        body = "".join(summary_lines[heading_token.end_line : next_start])
        body = _strip_outer_blank_lines(body)
        for marker, source_payload in payload_by_marker.items():
            occurrences = body.count(marker)
            if occurrences > 1:
                raise FinishMarkdownError(f"preserved source payload is repeated: {source_payload.reference}")
            if occurrences == 1:
                source_payloads_by_section[node_id].append(
                    SourcePayload(
                        reference=source_payload.reference,
                        section_id=node_id,
                        text=source_payload.text,
                        sha256=source_payload.sha256,
                        placeholder=marker,
                    )
                )
        if any(f"\ue000{index}\ue001" not in payload_by_marker for index in _TOKEN.findall(body)):
            raise FinishMarkdownError(f"unknown protected source placeholder in section {node_id}")
        if not body:
            raise FinishMarkdownError(f"Summary section is empty: {node_id}")
        editable_section_texts[node_id] = body

    assigned_refs = [item.reference for items in source_payloads_by_section.values() for item in items]
    if Counter(assigned_refs) != Counter(refs):
        raise FinishMarkdownError("preserved source payload is missing, repeated, or outside a Summary section")
    assigned_payloads = [item for items in source_payloads_by_section.values() for item in items]
    final_source_order = [item.reference for item in assigned_payloads]
    if final_source_order != refs:
        raise FinishMarkdownError("preserved source payload order changed during Markdown normalization")

    return render_final_markdown(
        title,
        output_sections,
        editable_section_texts,
        assigned_payloads,
    )


def render_final_markdown(
    title: str,
    output_sections: list[tuple[str, str]],
    editable_section_texts: dict[str, str],
    source_payloads: list[SourcePayload],
) -> MarkdownBuild:
    """Normalize candidate sections and restore immutable source payloads."""
    if set(editable_section_texts) != {node_id for node_id, _ in output_sections}:
        raise FinishMarkdownError("candidate section ids do not match the Summary output plan")
    title = re.sub(r"\s+", " ", title).strip()
    if not title or "\n" in title:
        raise FinishMarkdownError("Summary title is invalid")
    expected_payloads: dict[str, SourcePayload] = {}
    for payload in source_payloads:
        if payload.placeholder in expected_payloads:
            raise FinishMarkdownError("preserved source placeholder is repeated")
        expected_payloads[payload.placeholder] = payload

    normalized: dict[str, str] = {}
    normalized_editable: dict[str, str] = {}
    rendered_sections: list[str] = []
    for node_id, heading in output_sections:
        if not heading.strip() or "\n" in heading:
            raise FinishMarkdownError(f"invalid section heading for {node_id}")
        body = _strip_outer_blank_lines(editable_section_texts[node_id])
        if not body:
            raise FinishMarkdownError(f"Summary section is empty: {node_id}")
        body = _strip_html_comments(body)
        body = _shift_headings(body)
        body = _normalize_latex(body)
        body = _normalize_tables(body)
        normalized_editable[node_id] = body
        for marker, payload in expected_payloads.items():
            count = body.count(marker)
            if payload.section_id == node_id and count != 1:
                raise FinishMarkdownError(f"preserved source payload is missing or repeated: {payload.reference}")
            if payload.section_id != node_id and count:
                raise FinishMarkdownError(f"preserved source payload moved to another section: {payload.reference}")
        found_placeholders = _TOKEN.findall(body)
        if len(found_placeholders) != len(set(found_placeholders)):
            raise FinishMarkdownError(f"preserved source payload is repeated: {node_id}")
        body_with_payloads = body
        for marker, payload in expected_payloads.items():
            if payload.section_id == node_id:
                body_with_payloads = body_with_payloads.replace(marker, payload.text)
        if _TOKEN.search(body_with_payloads):
            raise FinishMarkdownError(f"unknown internal placeholder remains in section {node_id}")
        normalized[node_id] = body_with_payloads
        rendered_sections.append(f"## {heading}\n\n{body_with_payloads}")

    placeholders = [match.group(0) for body in editable_section_texts.values() for match in _TOKEN.finditer(body)]
    expected_placeholders = [payload.placeholder for payload in source_payloads]
    if placeholders != expected_placeholders:
        raise FinishMarkdownError("preserved source payload is missing, repeated, or reordered")
    markdown = f"# {title}\n\n" + "\n\n".join(rendered_sections).rstrip() + "\n"
    return MarkdownBuild(
        markdown=markdown,
        section_texts=normalized,
        editable_section_texts=normalized_editable,
        output_sections=list(output_sections),
        title=title,
        source_payloads=list(source_payloads),
)


def validate_final_markdown(
    markdown: str,
    *,
    unit: Literal["words", "tokens"],
    minimum: int,
    maximum: int,
    counter: object,
    protected_payloads: Sequence[str] = (),
    expected_headings: Sequence[str] | None = None,
) -> LengthGate:
    if minimum < 0 or maximum < minimum:
        raise ValueError("invalid final summary length range")
    if unit not in {"words", "tokens"}:
        raise ValueError("length unit must be words or tokens")
    masked, code = _mask_code(markdown)
    comment_free = _strip_html_comments(masked)
    visible = _restore_code(comment_free, code)
    if unit == "words":
        actual = len(_WORD.findall(visible))
    else:
        count_text = getattr(counter, "count_text", None)
        if not callable(count_text):
            raise TypeError("token length validation requires a counter with count_text")
        actual = int(count_text(visible))
    validate_final_structure(
        markdown,
        protected_payloads=protected_payloads,
        expected_headings=expected_headings,
    )
    return LengthGate(unit, minimum, maximum, actual, minimum <= actual <= maximum)


def validate_final_structure(
    markdown: str,
    *,
    protected_payloads: Sequence[str] = (),
    expected_headings: Sequence[str] | None = None,
) -> None:
    """Validate visible Markdown structure without re-counting its length."""
    audit_source = _mask_protected_payloads(markdown, protected_payloads)
    comment_free = _strip_html_comments(audit_source)
    if not _has_balanced_fences(comment_free):
        raise FinishMarkdownError("Markdown contains an unclosed code fence")
    audit_masked, _audit_code = _mask_code(comment_free)
    if "TEXTSUM_PRESERVED_SOURCE" in audit_masked or "<!-- source:" in audit_masked:
        raise FinishMarkdownError("Markdown contains an internal source-trace marker")
    _validate_math_delimiters(audit_masked)
    marker_text = _mask_math_spans(audit_masked)
    if _INTERNAL_MARKER.search(marker_text):
        raise FinishMarkdownError("Markdown contains an internal marker")
    headings = markdown_headings(comment_free, top_level_only=True)
    h1_count = sum(heading.level == 1 for heading in headings)
    if h1_count != 1:
        raise FinishMarkdownError("final Markdown must contain exactly one top-level heading")
    if expected_headings is not None:
        observed = [heading.title for heading in headings if heading.level == 2]
        expected = [markdown_heading_text(heading) for heading in expected_headings]
        if observed != expected:
            raise FinishMarkdownError("final Markdown section headings do not match the output plan")
    _validate_pipe_tables(audit_masked)


def _mask_protected_payloads(markdown: str, payloads: Sequence[str]) -> str:
    """Hide immutable source spans from structural checks while counting them visibly."""
    expected: Counter[str] = Counter(payloads)
    line_offsets = markdown_line_offsets(markdown)
    heading_ranges = [
        (line_offsets[item.start_line], line_offsets[item.end_line])
        for item in markdown_headings(markdown)
        if item.start_line < len(line_offsets) and item.end_line < len(line_offsets)
    ]
    code_ranges = [
        (line_offsets[start], line_offsets[end])
        for start, end in markdown_code_line_ranges(markdown)
        if start < len(line_offsets) and end < len(line_offsets)
    ]
    code_ranges.extend(markdown_inline_code_ranges(markdown))
    occupied: list[tuple[int, int]] = []
    replacements: list[tuple[int, int]] = []
    for payload, count in sorted(expected.items(), key=lambda item: len(item[0]), reverse=True):
        if not payload:
            raise FinishMarkdownError("preserved source payload is missing, repeated, or changed")
        visible_positions: list[int] = []
        code_positions: list[int] = []
        offset = 0
        while True:
            offset = markdown.find(payload, offset)
            if offset < 0:
                break
            end = offset + len(payload)
            overlaps_heading = any(
                offset < heading_end and heading_start < end
                for heading_start, heading_end in heading_ranges
            )
            overlaps_payload = any(
                offset < used_end and used_start < end
                for used_start, used_end in occupied
            )
            if not overlaps_heading and not overlaps_payload:
                overlaps_code = any(offset < code_end and code_start < end for code_start, code_end in code_ranges)
                (code_positions if overlaps_code else visible_positions).append(offset)
            offset += 1
        positions = visible_positions + code_positions
        if len(positions) < count:
            raise FinishMarkdownError("preserved source payload is missing, repeated, or changed")
        selected_visible = visible_positions[-count:]
        selected_code = code_positions[: max(0, count - len(selected_visible))]
        selected = selected_visible + selected_code
        for start in selected:
            end = start + len(payload)
            occupied.append((start, end))
            replacements.append((start, end))
    masked = markdown
    for start, end in sorted(replacements, reverse=True):
        masked = masked[:start] + "\ue300PROTECTED_SOURCE\ue301" + masked[end:]
    return masked


def _mask_math_spans(text: str) -> str:
    masked, code = _mask_code(text)
    spans: list[tuple[int, int]] = []
    for opening, closing in ((r"\[", r"\]"), (r"\(", r"\)")):
        start = 0
        while True:
            open_at = masked.find(opening, start)
            if open_at < 0:
                break
            close_at = masked.find(closing, open_at + len(opening))
            if close_at < 0:
                break
            spans.append((open_at, close_at + len(closing)))
            start = close_at + len(closing)
    for match in re.finditer(r"\$\$.*?\$\$", masked, flags=re.DOTALL):
        spans.append(match.span())
    for line_match in re.finditer(r"[^\n]*", masked):
        if line_match.start() == line_match.end():
            continue
        spans.extend(
            (line_match.start() + start, line_match.start() + end)
            for start, end in _inline_dollar_spans(line_match.group(0), strict=False)
        )
    for start, end in sorted(spans, reverse=True):
        masked = masked[:start] + masked[end:]
    return _restore_code(masked, code)


def _strip_outer_blank_lines(text: str) -> str:
    lines = markdown_splitlines(text, keepends=True)
    start = 0
    end = len(lines)
    while start < end and not lines[start].strip():
        start += 1
    while end > start and not lines[end - 1].strip():
        end -= 1
    return "".join(lines[start:end]).rstrip("\r\n")


def _strip_html_comments(text: str) -> str:
    masked, code = _mask_code(text)
    cleaned = re.sub(
        r"<!--.*?-->",
        lambda match: re.sub(r"[^\r\n]", "", match.group(0)),
        masked,
        flags=re.DOTALL,
    )
    if "<!--" in cleaned or "-->" in cleaned:
        raise FinishMarkdownError("Markdown contains an unclosed or malformed HTML comment")
    return _restore_code(cleaned, code)


def _store_block_preserving_newline(text: str, values: list[str]) -> str:
    newline = ""
    match = re.search(r"(\r\n|\r|\n)$", text)
    if match:
        newline = match.group(1)
        text = text[: -len(newline)]
    return _store_code(text, values) + newline


def _inline_dollar_spans(text: str, *, strict: bool) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(text):
        opening = text.find("$", index)
        if opening < 0:
            break
        if _is_escaped(text, opening) or text.startswith("$$", opening):
            index = opening + (2 if text.startswith("$$", opening) else 1)
            continue
        close = opening + 1
        while close < len(text):
            close = text.find("$", close)
            if close < 0:
                break
            if not _is_escaped(text, close) and not text.startswith("$$", close):
                break
            close += 1
        raw_content = text[opening + 1 : close if close >= 0 else len(text)]
        content = raw_content.strip()
        starts_with_number = bool(re.match(r"\d", content))
        has_math_operator = bool(re.search(r"[=+*/^<>\\−–]", content))
        padded_on_both_sides = raw_content[:1].isspace() == raw_content[-1:].isspace()
        valid_close = close > opening + 1 and bool(content) and padded_on_both_sides
        if starts_with_number and (close < 0 or (not has_math_operator and re.search(r"\s+[A-Za-z]", content))):
            index = opening + 1
            continue
        if not valid_close:
            if strict and not starts_with_number:
                raise FinishMarkdownError("Markdown contains an unmatched math delimiter")
            index = opening + 1
            continue
        spans.append((opening, close + 1))
        index = close + 1
    return spans


def _safe_source_path(job_dir: Path, reference: str) -> Path | None:
    parsed = PurePosixPath(reference)
    if (
        parsed.is_absolute()
        or ".." in parsed.parts
        or "\\" in reference
        or not reference.startswith("pyramid/L0_sources/")
    ):
        return None
    path = job_dir.joinpath(*parsed.parts)
    try:
        if path.is_symlink() or not path.resolve().is_relative_to(job_dir):
            return None
        parent = path.parent
        while parent != job_dir:
            if parent.is_symlink():
                return None
            parent = parent.parent
    except OSError:
        return None
    return path


def _mask_code(text: str) -> tuple[str, list[str]]:
    """Mask code spans recognized by Markdown while applying transformations."""
    line_offsets = markdown_line_offsets(text)
    block_ranges = [
        (line_offsets[start], line_offsets[end])
        for start, end in markdown_code_line_ranges(text)
        if start < len(line_offsets) and end < len(line_offsets)
    ]
    inline_ranges = markdown_inline_code_ranges(text)
    masked: list[str] = []
    code: list[str] = []
    inline_index = 0

    def mask_inline(segment: str, source_start: int) -> str:
        nonlocal inline_index
        source_end = source_start + len(segment)
        while inline_index < len(inline_ranges) and inline_ranges[inline_index][1] <= source_start:
            inline_index += 1
        local_ranges: list[tuple[int, int]] = []
        range_index = inline_index
        while range_index < len(inline_ranges):
            start, end = inline_ranges[range_index]
            if start >= source_end:
                break
            if source_start <= start and end <= source_end:
                local_ranges.append((start - source_start, end - source_start))
            range_index += 1
        result = segment
        for start, end in reversed(local_ranges):
            result = result[:start] + _store_code(result[start:end], code) + result[end:]
        return result

    cursor = 0
    for start, end in block_ranges:
        if start > cursor:
            masked.append(mask_inline(text[cursor:start], cursor))
        if end > start:
            masked.append(_store_block_preserving_newline(text[start:end], code))
            cursor = end
    if cursor < len(text):
        masked.append(mask_inline(text[cursor:], cursor))
    return "".join(masked), code


def _store_code(text: str, values: list[str]) -> str:
    marker = f"\ue100{len(values)}\ue101"
    values.append(text)
    return marker


def _restore_code(text: str, values: list[str]) -> str:
    for index, value in enumerate(values):
        text = text.replace(f"\ue100{index}\ue101", value)
    return text


def _shift_headings(text: str) -> str:
    masked, code = _mask_code(text)
    shifted = re.sub(r"(?m)^(#{1,6})([ \t]+)", lambda m: shift_heading(m), masked)
    return _restore_code(shifted, code)


def shift_heading(match: re.Match[str]) -> str:
    depth = len(match.group(1))
    return f"{'#' * max(3, depth)}{match.group(2)}"


def _normalize_latex(text: str) -> str:
    masked, code = _mask_code(text)
    masked = _normalize_quoted_display_math(masked)
    masked = _normalize_list_display_math(masked)
    masked = re.sub(r"\\\((.+?)\\\)", lambda m: f"${m.group(1).strip()}$", masked, flags=re.DOTALL)
    masked = re.sub(
        r"[ \t]*\\\[(.+?)\\\][ \t]*",
        lambda m: f"\n\n$$\n{m.group(1).strip()}\n$$\n\n",
        masked,
        flags=re.DOTALL,
    )
    masked = re.sub(r"\n{3,}", "\n\n", masked)
    for start, end in reversed(_inline_dollar_spans(masked, strict=False)):
        content = masked[start + 1 : end - 1].strip()
        masked = masked[:start] + f"${content}$" + masked[end:]
    return _restore_code(masked, code)


def _normalize_list_display_math(text: str) -> str:
    lines = markdown_splitlines(text, keepends=True)
    list_inline = re.compile(
        r"^(?P<indent>[ \t]*)(?P<marker>(?:[-+*]|\d+[.)])[ \t]+)"
        r"(?P<before>.*?)\\\[(?P<content>.*?)\\\](?P<after>.*?)(?P<ending>\r?\n)?$"
    )
    inline = re.compile(
        r"^(?P<prefix>[ \t]+)(?P<before>.*?)\\\[(?P<content>.*?)\\\](?P<after>.*?)(?P<ending>\r?\n)?$"
    )
    for index, line in enumerate(lines):
        list_match = list_inline.fullmatch(line)
        if list_match is not None:
            indent = list_match.group("indent")
            marker = list_match.group("marker")
            cont_prefix = indent + " " * len(marker)
            before = list_match.group("before").rstrip()
            content = list_match.group("content").strip()
            after = list_match.group("after").strip()
            if before:
                rendered = [
                    indent + marker + before,
                    cont_prefix + "$$",
                    cont_prefix + content,
                    cont_prefix + "$$",
                ]
            else:
                rendered = [
                    indent + marker + "$$",
                    cont_prefix + content,
                    cont_prefix + "$$",
                ]
            if after:
                rendered.append(cont_prefix + after)
            lines[index] = "\n".join(rendered) + (list_match.group("ending") or "")
            continue
        match = inline.fullmatch(line)
        if match is None:
            continue
        prefix = match.group("prefix")
        before = match.group("before").rstrip()
        parts = ([before] if before else []) + ["$$", match.group("content").strip(), "$$"]
        after = match.group("after").strip()
        if after:
            parts.append(after)
        lines[index] = "\n".join(prefix + part for part in parts)
        lines[index] += match.group("ending") or ""

    list_opening = re.compile(
        r"^(?P<indent>[ \t]*)(?P<marker>(?:[-+*]|\d+[.)])[ \t]+)\\\[[ \t]*(?P<ending>\r?\n)?$"
    )
    opening = re.compile(r"^(?P<prefix>[ \t]+)\\\[[ \t]*(?P<ending>\r?\n)?$")
    closing = re.compile(r"^(?P<prefix>[ \t]+)\\\][ \t]*(?P<ending>\r?\n)?$")
    for index, line in enumerate(lines):
        list_open = list_opening.fullmatch(line)
        if list_open is not None:
            indent = list_open.group("indent")
            marker = list_open.group("marker")
            cont_prefix = indent + " " * len(marker)
            for close_index in range(index + 1, len(lines)):
                close_match = closing.fullmatch(lines[close_index])
                if close_match is not None and close_match.group("prefix") == cont_prefix:
                    lines[index] = indent + marker + "$$" + (list_open.group("ending") or "")
                    lines[close_index] = cont_prefix + "$$" + (close_match.group("ending") or "")
                    break
            continue
        match = opening.fullmatch(line)
        if match is None:
            continue
        prefix = match.group("prefix")
        for close_index in range(index + 1, len(lines)):
            close_match = closing.fullmatch(lines[close_index])
            if close_match is not None and close_match.group("prefix") == prefix:
                lines[index] = prefix + "$$" + (match.group("ending") or "")
                lines[close_index] = prefix + "$$" + (close_match.group("ending") or "")
                break
    return "".join(lines)


def _normalize_quoted_display_math(text: str) -> str:
    lines = markdown_splitlines(text, keepends=True)
    opening = re.compile(r"^(?P<prefix>[ \t]*(?:>[ \t]?)+[ \t]*)\\\[[ \t]*(?P<ending>\r?\n)?$")
    closing = re.compile(r"^(?P<prefix>[ \t]*(?:>[ \t]?)+[ \t]*)\\\][ \t]*(?P<ending>\r?\n)?$")
    index = 0
    while index < len(lines):
        open_match = opening.fullmatch(lines[index])
        if open_match is None:
            index += 1
            continue
        close_index = index + 1
        close_match = None
        while close_index < len(lines):
            close_match = closing.fullmatch(lines[close_index])
            if close_match is not None:
                break
            close_index += 1
        if close_match is None:
            index += 1
            continue
        open_ending = open_match.group("ending") or ""
        close_ending = close_match.group("ending") or ""
        lines[index] = open_match.group("prefix") + "$$" + open_ending
        lines[close_index] = close_match.group("prefix") + "$$" + close_ending
        index = close_index + 1
    return "".join(lines)


def _normalize_tables(text: str) -> str:
    masked, code = _mask_code(text)
    lines = markdown_splitlines(masked)
    result: list[str] = []
    cursor = 0
    for start, end in markdown_table_line_ranges(masked):
        if start < cursor:
            continue
        result.extend(lines[cursor:start])
        table_lines = lines[start:end]
        if len(table_lines) < 2:
            raise FinishMarkdownError("Markdown table is missing its separator row")
        stripped_rows = [_strip_table_container_prefix(line) for line in table_lines]
        prefix = re.sub(r">[ \t]?", "> ", stripped_rows[0][0])
        signatures = [re.sub(r">[ \t]?", ">", item[0]) for item in stripped_rows]
        if any(signature != signatures[0] for signature in signatures[1:]):
            raise FinishMarkdownError("Markdown table rows have inconsistent container prefixes")
        rows = [_table_cells(content) for _line_prefix, content in stripped_rows]
        width = len(rows[0])
        table_length = len(table_lines)
        had_adjacent_prose = False
        if width > 1:
            for row_index in range(2, len(rows)):
                if len(rows[row_index]) == 1 and "|" not in stripped_rows[row_index][1]:
                    table_length = row_index
                    had_adjacent_prose = True
                    break
        table_lines = table_lines[:table_length]
        rows = rows[:table_length]
        headers = rows[0]
        separators = rows[1]
        width = len(headers)
        if not width or len(separators) != width or any(len(row) != width for row in rows):
            raise FinishMarkdownError("Markdown table rows have inconsistent column counts")
        if width > 6:
            for row in rows[2:]:
                values = "; ".join(
                    f"**{header}:** {value}" for header, value in zip(headers, row, strict=True)
                )
                result.append(f"{prefix}- {values}")
            if len(rows) == 2:
                result.append(f"{prefix}_(No data rows.)_")
        else:
            result.extend(table_lines)
        if had_adjacent_prose:
            result.append(prefix.rstrip())
        cursor = start + table_length
    result.extend(lines[cursor:])
    return _restore_code("\n".join(result), code)


def _strip_table_container_prefix(line: str) -> tuple[str, str]:
    match = re.match(r"^(?P<prefix> {0,3}(?:>[ \t]?)*)(?P<content>.*)$", line)
    if match is None:
        return "", line
    return match.group("prefix"), match.group("content")


def _table_cells(line: str) -> list[str]:
    stripped = line.strip()
    cells: list[str] = []
    current: list[str] = []
    index = 1 if stripped.startswith("|") else 0
    while index < len(stripped):
        char = stripped[index]
        if char == "|":
            preceding_slashes = 0
            prior = index - 1
            while prior >= 0 and stripped[prior] == "\\":
                preceding_slashes += 1
                prior -= 1
            if preceding_slashes % 2 == 0:
                cells.append("".join(current).strip())
                current = []
                index += 1
                if index == len(stripped):
                    break
                continue
        current.append(char)
        index += 1
    if current or not cells:
        cells.append("".join(current).strip())
    return cells


def _validate_pipe_tables(text: str) -> None:
    masked, _ = _mask_code(text)
    lines = markdown_splitlines(masked)
    for start, end in markdown_table_line_ranges(masked):
        table_rows = [_table_cells(_strip_table_container_prefix(lines[line])[1]) for line in range(start, end)]
        if table_rows and len(table_rows[0]) > 6:
            raise FinishMarkdownError("final Markdown table exceeds six columns")
        if len(table_rows) < 2 or any(len(row) != len(table_rows[0]) for row in table_rows):
            raise FinishMarkdownError("final Markdown contains a malformed table")


def _has_balanced_fences(text: str) -> bool:
    return markdown_fences_are_balanced(text)


def _validate_math_delimiters(text: str) -> None:
    """Reject unpaired math delimiters without treating code or currency as math."""
    latex_pairs = ((r"\(", r"\)"), (r"\[", r"\]"))
    for opening, closing in latex_pairs:
        events: list[tuple[int, str]] = []
        for delimiter, kind in ((opening, "open"), (closing, "close")):
            for match in re.finditer(re.escape(delimiter), text):
                if not _is_escaped(text, match.start()):
                    events.append((match.start(), kind))
        depth = 0
        for _position, kind in sorted(events):
            if kind == "open":
                depth += 1
            elif depth == 0:
                raise FinishMarkdownError("Markdown contains an unmatched math delimiter")
            else:
                depth -= 1
        if depth:
            raise FinishMarkdownError("Markdown contains an unmatched math delimiter")

    display_math = False
    for line in markdown_splitlines(text):
        index = 0
        segment_start = 0
        while index < len(line):
            if line[index] != "$" or _is_escaped(line, index):
                index += 1
                continue
            end = index + 1
            while end < len(line) and line[end] == "$":
                end += 1
            run = end - index
            if run == 1:
                index = end
                continue
            if run > 2:
                raise FinishMarkdownError("Markdown contains an invalid math delimiter")
            if not display_math:
                _inline_dollar_spans(line[segment_start:index], strict=True)
            display_math = not display_math
            segment_start = end
            index = end
        if not display_math:
            _inline_dollar_spans(line[segment_start:], strict=True)
    if display_math:
        raise FinishMarkdownError("Markdown contains an unmatched math delimiter")


def _is_escaped(text: str, position: int) -> bool:
    preceding_slashes = 0
    index = position - 1
    while index >= 0 and text[index] == "\\":
        preceding_slashes += 1
        index -= 1
    return preceding_slashes % 2 == 1
