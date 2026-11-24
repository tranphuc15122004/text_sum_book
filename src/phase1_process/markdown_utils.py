"""Small Markdown structure checks shared by Process stages."""

from __future__ import annotations

import re

TABLE_ROW = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEPARATOR = re.compile(r"^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$")


def is_markdown_table(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    return (
        len(lines) >= 3
        and TABLE_SEPARATOR.fullmatch(lines[1]) is not None
        and all(TABLE_ROW.fullmatch(line) is not None for line in lines)
    )


def contains_markdown_table(text: str) -> bool:
    return any(is_markdown_table(block) for block in re.split(r"\n\s*\n", text) if block.strip())
