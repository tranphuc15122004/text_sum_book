"""Helpers for recognizing printed PDF tables of contents."""

from __future__ import annotations

import re

from src.models.schemas import DocumentPage

CONTENTS_HEADING = re.compile(r"^\s*(?:table\s+of\s+)?contents\s*[:.]?\s*$", re.I)
CONTENTS_PAGE_HEADER = re.compile(r"^\s*(?:[ivxlcdm]+\s+)?contents(?:\s+[ivxlcdm]+)?\s*$", re.I)
PAGE_NUMBER = re.compile(r"^\s*(?:page\s+)?(?:\d{1,4}|[ivxlcdm]{1,8})\s*$", re.I)
PAGE_SUFFIX = re.compile(r"(?:\.{2,}\s*|·{2,}\s*|\s+)(\d{1,4}|[ivxlcdm]{1,8})\s*$", re.I)


def _toc_title_text(line: str) -> str:
    return re.sub(r"^\s*#{1,6}\s+", "", line.strip())


def is_contents_heading(line: str) -> bool:
    return bool(CONTENTS_HEADING.fullmatch(_toc_title_text(line)))


def parse_printed_toc_entry(line: str) -> str | None:
    """Return a TOC title when a line has a recognized heading and page number."""
    candidate = _toc_title_text(line)
    suffix = PAGE_SUFFIX.search(candidate)
    if suffix is None:
        return None
    title = candidate[: suffix.start()].rstrip(" .·")
    if not title:
        return None
    return " ".join(title.split())


def normalize_toc_title(title: str) -> str:
    return " ".join(title.casefold().strip(" .:").split())


def remove_printed_toc_pages(
    pages: list[DocumentPage],
    printed_toc: list[str],
) -> list[DocumentPage]:
    expected_titles = {normalize_toc_title(title) for title in printed_toc}
    inside_toc = False
    cleaned_pages: list[DocumentPage] = []
    for page in pages:
        remaining: list[str] = []
        for line in page.text.splitlines():
            if is_contents_heading(line):
                inside_toc = True
                continue
            if inside_toc:
                if CONTENTS_PAGE_HEADER.fullmatch(_toc_title_text(line)):
                    continue
                title = parse_printed_toc_entry(line)
                if title is not None and normalize_toc_title(title) in expected_titles:
                    continue
                if not line.strip() or PAGE_NUMBER.fullmatch(line):
                    continue
                inside_toc = False
            remaining.append(line)
        cleaned_pages.append(page.model_copy(update={"text": "\n".join(remaining)}))
    return cleaned_pages
