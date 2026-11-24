import re
from dataclasses import dataclass

from src.models.schemas import ChapterNode
from src.phase1_process.markdown_utils import contains_markdown_table
from src.phase1_process.math_utils import contains_math_content


@dataclass(frozen=True, slots=True)
class Heading:
    line_index: int
    title: str
    level: int
    part_title: str | None = None


class TwoTierStructureExtractor:
    MARKDOWN_HEADING = re.compile(r"^ {0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
    CHAPTER_HEADING = re.compile(
        r"^\s*(?:CHAPTER|CHAP\.?|BOOK|SECTION)\s+(?:[IVXLCDM]+|\d+|[A-Z])(?:\s*[:.\-–—]?\s+.*)?$",
        re.I,
    )
    PART_HEADING = re.compile(r"^\s*PART\s+(?:[IVXLCDM]+|\d+|[A-Z]+)(?:\s*[:.\-–—]?\s+.*)?$", re.I)
    ROMAN_HEADING = re.compile(r"^[IVXLCDM]+\.\s+[A-Z][\w’'&,:;()\- ]{2,180}$")
    NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+[A-Z][\w’'&,:;()\- ]{2,180}$")
    FRONT_MATTER_HEADINGS = {"introduction", "preface", "conclusion", "appendix", "epilogue"}

    def extract(
        self,
        text: str,
        *,
        outline: list[str] | None = None,
        printed_toc: list[str] | None = None,
    ) -> list[ChapterNode]:
        lines = text.splitlines()
        structure_toc = printed_toc or []
        if outline and structure_toc and not self._printed_toc_covers_outline(lines, outline, structure_toc):
            structure_toc = []
        markdown_headings = self._find_markdown_headings(lines)
        text_headings = self._find_text_headings(lines)
        if outline or structure_toc:
            markdown_headings = self._filter_markdown_headings_to_external(
                markdown_headings, outline or [], structure_toc
            )
            text_headings = self._filter_text_headings_to_external(text_headings, outline or [], structure_toc)
            text_headings = self._add_printed_toc_headings(lines, text_headings, structure_toc)
        headings_by_line = {heading.line_index: heading for heading in text_headings}
        headings_by_line.update({heading.line_index: heading for heading in markdown_headings})
        headings = sorted(headings_by_line.values(), key=lambda heading: heading.line_index)
        if outline or printed_toc:
            lines, headings = self._merge_external_headings(lines, headings, outline or [], structure_toc)
        headings = self._promote_front_matter(lines, headings)
        if len(headings) <= 1 and self._word_count(text) > 4000:
            return self._split_inferred_sections(text)
        if not headings:
            return [self._make_chapter(1, "Document", text, inferred=True)]
        return self._make_chapters(lines, headings)

    def _find_markdown_headings(self, lines: list[str]) -> list[Heading]:
        headings = []
        first_heading_seen = False
        pending_part: str | None = None
        fence_marker: str | None = None
        for index, line in enumerate(lines):
            stripped_line = line.strip()
            if stripped_line.startswith("```") or stripped_line.startswith("~~~"):
                marker = stripped_line[:3]
                fence_marker = None if fence_marker == marker else marker if fence_marker is None else fence_marker
                continue
            if fence_marker is not None:
                continue
            match = self.MARKDOWN_HEADING.match(line)
            if not match:
                continue
            level = len(match.group(1))
            title = match.group(2).strip()
            if not first_heading_seen:
                first_heading_seen = True
                if level == 1 and index <= 8 and not self._is_structural_heading(title):
                    continue
            if level <= 2 and self.PART_HEADING.match(title):
                pending_part = title
                continue
            explicit_subchapter = level == 3 and self.CHAPTER_HEADING.match(title)
            if level <= 2 or explicit_subchapter:
                headings.append(Heading(index, title, level, pending_part))
                pending_part = None
        return headings

    def _find_text_headings(self, lines: list[str]) -> list[Heading]:
        headings: list[Heading] = []
        pending_part: str | None = None
        for index, line in enumerate(lines):
            candidate = line.strip().strip("*_")
            if not candidate:
                continue
            if self.PART_HEADING.match(candidate):
                pending_part = candidate
                continue
            if self._is_text_chapter_heading(lines, index, candidate):
                headings.append(Heading(index, candidate, 2, pending_part))
                pending_part = None
                continue
            if (
                self.ROMAN_HEADING.match(candidate)
                and self._looks_like_title_heading(candidate)
                and self._is_standalone(lines, index)
            ):
                headings.append(Heading(index, candidate, 2, pending_part))
                pending_part = None
                continue
            if self.NUMBERED_HEADING.match(candidate) and self._is_standalone(lines, index):
                if self._looks_like_title_heading(candidate):
                    headings.append(Heading(index, candidate, 2, pending_part))
                    pending_part = None
            if candidate.casefold() in self.FRONT_MATTER_HEADINGS and self._is_standalone(lines, index):
                if len(candidate.split()) <= 3:
                    headings.append(Heading(index, candidate, 2, pending_part))
                    pending_part = None
        if any(self._heading_key(heading.title) and self._heading_key(heading.title)[0] == "roman" for heading in headings):
            headings = [
                heading
                for heading in headings
                if not (self._heading_key(heading.title) and self._heading_key(heading.title)[0] == "numbered")
            ]
        return headings

    @staticmethod
    def _looks_like_title_heading(title: str) -> bool:
        words = re.findall(r"[A-Za-z][\w’'-]*", re.sub(r"^[IVXLCDM]+\.\s+", "", title))
        if len(words) <= 1:
            return bool(words)
        capitalized = sum(word[0].isupper() for word in words)
        return capitalized / len(words) >= 0.4

    @classmethod
    def _add_printed_toc_headings(
        cls,
        lines: list[str],
        headings: list[Heading],
        printed_toc: list[str],
    ) -> list[Heading]:
        headings_by_line = {heading.line_index: heading for heading in headings}
        titles = {cls._normalize_title(title): title for title in printed_toc}
        for line_index, line in enumerate(lines):
            normalized = cls._normalize_title(cls._line_title(line))
            if normalized in titles and cls._is_standalone(lines, line_index):
                headings_by_line.setdefault(line_index, Heading(line_index, titles[normalized], 2))
        return sorted(headings_by_line.values(), key=lambda heading: heading.line_index)

    @classmethod
    def _printed_toc_covers_outline(
        cls,
        lines: list[str],
        outline: list[str],
        printed_toc: list[str],
    ) -> bool:
        first_line = next((line.strip().lstrip("# ") for line in lines if line.strip()), "")
        first_outline_title = outline[0].strip() if outline else ""
        if (
            first_outline_title
            and first_line.casefold().startswith(first_outline_title.casefold())
            and not cls._is_structural_heading(first_outline_title)
        ):
            outline = outline[1:]

        outline_titles = [
            title
            for title in dict.fromkeys(outline)
            if not cls.PART_HEADING.match(title)
            and cls._normalize_title(title) not in cls.FRONT_MATTER_HEADINGS
        ]
        if not outline_titles:
            return True

        def without_numbering(title: str) -> str:
            return cls._normalize_title(re.sub(r"^\s*\d+(?:\.\d+)*[.)]?\s+", "", title))

        toc_titles = {without_numbering(title) for title in printed_toc}
        return all(without_numbering(title) in toc_titles for title in outline_titles)

    @classmethod
    def _filter_markdown_headings_to_external(
        cls,
        headings: list[Heading],
        outline: list[str],
        printed_toc: list[str],
    ) -> list[Heading]:
        external_titles = list(dict.fromkeys(outline + printed_toc))
        normalized_titles = {cls._normalize_title(title) for title in external_titles}
        printed_number_keys = {
            key
            for title in printed_toc
            if (key := cls._heading_key(title)) is not None and key[0] == "numbered"
        }
        structural_keys = {
            key
            for title in external_titles
            if (key := cls._heading_key(title)) is not None
        }
        return [
            heading
            for heading in headings
            if cls._normalize_title(heading.title) in normalized_titles
            or (
                (key := cls._heading_key(heading.title)) is not None
                and key[0] == "numbered"
                and (not outline or key in printed_number_keys)
            )
            or (
                (key := cls._heading_key(heading.title)) is not None
                and key in structural_keys
            )
        ]

    @classmethod
    def _filter_text_headings_to_external(
        cls,
        headings: list[Heading],
        outline: list[str],
        printed_toc: list[str],
    ) -> list[Heading]:
        external_titles = [
            title for title in dict.fromkeys(outline + printed_toc) if not cls.PART_HEADING.match(title)
        ]
        normalized_titles = {cls._normalize_title(title) for title in external_titles}
        structural_keys = {
            key
            for title in external_titles
            if (key := cls._heading_key(title)) is not None and key[0] in {"chapter", "book", "section"}
        }
        has_chapter_boundaries = any(cls._is_chapter_number_only(heading.title) for heading in headings)
        return [
            heading
            for heading in headings
            if not (
                has_chapter_boundaries
                and (key := cls._heading_key(heading.title)) is not None
                and key[0] == "numbered"
            )
            and (
                cls._normalize_title(heading.title) in normalized_titles
            or (
                (key := cls._heading_key(heading.title)) is not None
                and key[0] == "roman"
                and any(
                    cls._heading_key(title) == key
                    and cls._normalize_title(title).startswith(cls._normalize_title(heading.title))
                    for title in external_titles
                )
            )
            or (
                (key := cls._heading_key(heading.title)) is not None
                and key[0] in {"chapter", "book", "section"}
                and key in structural_keys
            )
            or cls._is_chapter_number_only(heading.title)
            )
        ]

    @classmethod
    def _is_chapter_number_only(cls, title: str) -> bool:
        match = re.match(r"^\s*(?:CHAPTER|CHAP\.?|BOOK|SECTION)\s+(?:[IVXLCDM]+|\d+|[A-Z])(.*)$", title, re.I)
        return match is not None and not match.group(1).strip()

    @classmethod
    def _is_text_chapter_heading(cls, lines: list[str], index: int, candidate: str) -> bool:
        match = re.match(
            r"^(CHAPTER|CHAP\.?|BOOK|SECTION)\s+([IVXLCDM]+|\d+|[A-Z])(?P<rest>.*)$",
            candidate,
            re.I,
        )
        if match is None:
            return False
        rest = match.group("rest").strip()
        if not rest:
            if cls._is_standalone(lines, index):
                return True
            next_index = index + 1
            if next_index >= len(lines) or not lines[next_index].strip() or len(lines[next_index].strip()) > 180:
                return False
            if lines[next_index].strip().endswith((".", "?", "!", ";", ":")):
                return False
            return next_index + 1 == len(lines) or not lines[next_index + 1].strip()
        if rest[0] in ":.–—-":
            return True
        if match.group(1).casefold() == "section":
            return rest.isupper() and cls._is_standalone(lines, index)
        return rest[0].isupper() and cls._is_standalone(lines, index)

    @staticmethod
    def _is_standalone(lines: list[str], index: int) -> bool:
        previous_blank = index == 0 or not lines[index - 1].strip()
        next_blank = index + 1 == len(lines) or not lines[index + 1].strip()
        return previous_blank and next_blank

    @classmethod
    def _merge_external_headings(
        cls,
        lines: list[str],
        existing: list[Heading],
        outline: list[str],
        printed_toc: list[str],
    ) -> tuple[list[str], list[Heading]]:
        external = list(dict.fromkeys(outline + printed_toc))

        if len(outline) > 1:
            first_line = next((line.strip().lstrip("# ") for line in lines if line.strip()), "")
            first_title = outline[0].strip()
            first_is_document_title = (
                first_line.casefold().startswith(first_title.casefold())
                and not cls._is_structural_heading(first_title)
            )
            if first_is_document_title:
                external = [title for title in external if title != first_title]

        external_entries: list[tuple[str, str | None]] = []
        pending_part: str | None = None
        for title in external:
            if cls.PART_HEADING.match(title):
                pending_part = title
                continue
            external_entries.append((title, pending_part))
        updated_lines = list(lines)
        cursor = 0

        candidates_by_line = {heading.line_index: heading for heading in existing}
        assigned_lines: set[int] = set()
        for title, part_title in external_entries:
            normalized = cls._normalize_title(title)
            if not normalized:
                continue

            key = cls._heading_key(title)
            heading_index = next(
                (
                    heading.line_index
                    for heading in existing
                    if heading.line_index >= cursor
                    and heading.line_index not in assigned_lines
                    and (
                        cls._normalize_title(heading.title) == normalized
                        or (key is not None and cls._heading_key(heading.title) == key)
                    )
                ),
                None,
            )
            if heading_index is None:
                if key is None:
                    heading_index = next(
                        (
                            heading.line_index
                            for heading in existing
                            if heading.line_index >= cursor
                            and heading.line_index not in assigned_lines
                            and cls._is_chapter_number_only(heading.title)
                        ),
                        None,
                    )
            if heading_index is None:
                heading_index = next(
                    (
                        line_index
                        for line_index in range(cursor, len(updated_lines))
                        if cls._external_line_matches_title(
                            updated_lines,
                            line_index,
                            title,
                            normalized,
                            key,
                        )
                    ),
                    None,
                )
            if heading_index is None:
                continue

            prior = candidates_by_line.get(heading_index)
            level = prior.level if prior is not None else 2
            current_line = updated_lines[heading_index]
            original_title = prior.title if prior is not None else cls._line_title(current_line)
            updated_lines[heading_index] = cls._format_heading(current_line, title, level)
            cls._remove_duplicate_title_continuation(
                updated_lines,
                heading_index,
                title,
                original_title=original_title,
            )
            candidates_by_line[heading_index] = Heading(
                heading_index,
                title,
                level,
                (prior.part_title if prior is not None else None) or part_title,
            )
            assigned_lines.add(heading_index)
            cursor = heading_index + 1

        return updated_lines, sorted(candidates_by_line.values(), key=lambda heading: heading.line_index)

    @staticmethod
    def _normalize_title(title: str) -> str:
        title = re.sub(r"^\s*#{1,6}\s+", "", title.strip())
        title = title.translate(str.maketrans({"’": "'", "‘": "'", "–": "-", "—": "-", "‑": "-"}))
        title = re.sub(r"\s+", " ", title)
        return title.casefold().strip(" .:;–—-")

    @staticmethod
    def _line_title(line: str) -> str:
        return re.sub(r"^\s*#{1,6}\s+", "", line.strip())

    @classmethod
    def _heading_key(cls, title: str) -> tuple[str, str] | None:
        numbered = re.match(r"^\s*(\d+(?:\.\d+)*)[.)]?\s+", title)
        if numbered is not None:
            return "numbered", numbered.group(1)
        roman = re.match(r"^\s*([IVXLCDM]+)\.\s+", title, re.I)
        if roman is not None:
            number = roman.group(1).upper()
            return "roman", str(cls._roman_value(number))
        match = re.match(r"^\s*(CHAPTER|CHAP\.?|BOOK|SECTION)\s+([IVXLCDM]+|\d+|[A-Z])\b", title, re.I)
        if match is None:
            return None
        kind = re.sub(r"\.$", "", match.group(1)).casefold()
        if kind == "chap":
            kind = "chapter"
        number = match.group(2).upper()
        if number.isdigit():
            number = str(int(number))
        elif re.fullmatch(r"[IVXLCDM]+", number):
            number = str(cls._roman_value(number))
        return kind, number

    @classmethod
    def _external_line_matches_title(
        cls,
        lines: list[str],
        line_index: int,
        title: str,
        normalized_title: str,
        key: tuple[str, str] | None,
    ) -> bool:
        candidate = cls._line_title(lines[line_index])
        if cls._normalize_title(candidate) == normalized_title:
            return True
        if key is None or cls._heading_key(candidate) != key:
            return False
        if cls.MARKDOWN_HEADING.match(lines[line_index].strip()):
            return True
        if cls._is_text_chapter_heading(lines, line_index, candidate):
            return True

        title_match = re.match(
            r"^\s*(?:CHAPTER|CHAP\.?|BOOK|SECTION)\s+(?:[IVXLCDM]+|\d+|[A-Z])(.*)$",
            title,
            re.I,
        )
        line_match = re.match(
            r"^\s*(?:CHAPTER|CHAP\.?|BOOK|SECTION)\s+(?:[IVXLCDM]+|\d+|[A-Z])(.*)$",
            candidate,
            re.I,
        )
        if title_match is None or line_match is None or line_match.group(1).strip():
            return False
        expected_suffix = cls._normalize_title(title_match.group(1).lstrip(" .:;–—-"))
        if not expected_suffix:
            return False
        next_index = line_index + 1
        while next_index < len(lines) and not lines[next_index].strip():
            next_index += 1
        if next_index >= len(lines):
            return False
        return cls._normalize_title(lines[next_index].lstrip(" .:;–—-")) == expected_suffix

    @staticmethod
    def _roman_value(value: str) -> int:
        values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
        total = 0
        previous = 0
        for character in reversed(value):
            current = values[character]
            total += -current if current < previous else current
            previous = max(previous, current)
        return total

    @classmethod
    def _format_heading(cls, line: str, title: str, level: int) -> str:
        markdown = cls.MARKDOWN_HEADING.match(line.strip())
        marker = markdown.group(1) if markdown else "#" * max(2, min(level, 6))
        return f"{marker} {title}"

    @classmethod
    def _remove_duplicate_title_continuation(
        cls,
        lines: list[str],
        heading_index: int,
        title: str,
        *,
        original_title: str | None = None,
    ) -> None:
        next_index = heading_index + 1
        while next_index < len(lines) and not lines[next_index].strip():
            next_index += 1
        if next_index >= len(lines):
            return
        full_tokens = re.findall(r"[\w]+", title, re.UNICODE)
        original_tokens = re.findall(r"[\w]+", original_title or "", re.UNICODE)
        if original_tokens and [token.casefold() for token in full_tokens[: len(original_tokens)]] == [
            token.casefold() for token in original_tokens
        ]:
            remaining_tokens = full_tokens[len(original_tokens) :]
        else:
            structural = re.match(
                r"^\s*(?:CHAPTER|CHAP\.?|BOOK|SECTION)\s+(?:[IVXLCDM]+|\d+|[A-Z])(.*)$",
                title,
                re.I,
            )
            roman = re.match(r"^\s*[IVXLCDM]+\.(.*)$", title, re.I)
            suffix = structural.group(1) if structural is not None else roman.group(1) if roman is not None else ""
            remaining_tokens = re.findall(r"[\w]+", suffix, re.UNICODE) if suffix else full_tokens
        if not remaining_tokens:
            return
        pattern = re.compile(r"^\W*" + r"\W+".join(re.escape(token) for token in remaining_tokens) + r"(?!\w)", re.I)
        match = pattern.match(lines[next_index])
        if match is not None:
            lines[next_index] = lines[next_index][match.end() :].lstrip()

    @classmethod
    def _is_structural_heading(cls, title: str) -> bool:
        return bool(
            cls.CHAPTER_HEADING.match(title)
            or cls.PART_HEADING.match(title)
            or cls.ROMAN_HEADING.match(title)
            or cls.NUMBERED_HEADING.match(title)
            or title.casefold() in cls.FRONT_MATTER_HEADINGS
        )

    def _promote_front_matter(self, lines: list[str], headings: list[Heading]) -> list[Heading]:
        if headings:
            return headings
        for index, line in enumerate(lines[:40]):
            candidate = line.strip()
            if candidate.casefold() in self.FRONT_MATTER_HEADINGS and self._is_standalone(lines, index):
                return [Heading(index, candidate, 2)]
        return headings

    def _make_chapters(self, lines: list[str], headings: list[Heading]) -> list[ChapterNode]:
        chapters: list[ChapterNode] = []
        preamble = lines[: headings[0].line_index] if headings else []
        for index, heading in enumerate(headings):
            start = heading.line_index
            end = headings[index + 1].line_index if index + 1 < len(headings) else len(lines)
            chapter_lines = lines[start:end]
            if index == 0 and preamble:
                chapter_lines = preamble + chapter_lines
            body = "\n".join(chapter_lines).strip()
            if not self._word_count(body):
                continue
            chapters.append(
                self._make_chapter(
                    len(chapters) + 1,
                    heading.title,
                    body,
                    level=heading.level,
                    part_title=heading.part_title,
                )
            )
        if chapters:
            return chapters
        return self._split_inferred_sections("\n".join(lines))

    def _split_inferred_sections(self, text: str) -> list[ChapterNode]:
        blocks = [block.strip() for block in re.split(r"\n\s*\n", text) if block.strip()]
        chapters: list[ChapterNode] = []
        current: list[str] = []
        current_words = 0
        section_id = 1
        for block in blocks:
            block_words = self._word_count(block)
            if current and current_words + block_words > 3500:
                chapters.append(self._make_chapter(section_id, f"Section {section_id}", "\n\n".join(current), inferred=True))
                section_id += 1
                current = []
                current_words = 0
            current.append(block)
            current_words += block_words
        if current:
            chapters.append(self._make_chapter(section_id, f"Section {section_id}", "\n\n".join(current), inferred=True))
        return chapters or [self._make_chapter(1, "Section 1", text, inferred=True)]

    @classmethod
    def _make_chapter(
        cls,
        chapter_id: int,
        title: str,
        raw_text: str,
        *,
        level: int = 2,
        part_title: str | None = None,
        inferred: bool = False,
    ) -> ChapterNode:
        return ChapterNode(
            chapter_id=chapter_id,
            title=title,
            level=level,
            raw_text=raw_text,
            word_count=cls._word_count(raw_text),
            has_math=contains_math_content(raw_text),
            has_table=contains_markdown_table(raw_text),
            part_title=part_title,
            inferred=inferred,
        )

    @staticmethod
    def _word_count(text: str) -> int:
        return len(re.findall(r"(?u)\b[\w]+(?:['’][\w]+)?\b", text))

