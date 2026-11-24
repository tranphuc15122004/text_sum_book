import re
from collections import Counter

from src.models.schemas import DocumentPage, RawDocument
from src.phase1_process.toc import PAGE_NUMBER, remove_printed_toc_pages


WORD_PATTERN = re.compile(r"(?u)\b[\w]+(?:['’][\w]+)?\b")
PAGE_NUMBER = re.compile(r"^\s*(?:page\s+)?\d+\s*$|^\s*[-–—]\s*\d+\s*[-–—]\s*$", re.I)
TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$")
LIST_LINE = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
HEADING_LINE = re.compile(r"^\s*#{1,6}\s+")
STRUCTURAL_HEADING_LINE = re.compile(
    r"^\s*(?:(?:CHAPTER|CHAP\.?|BOOK|SECTION)\s+(?:[IVXLCDM]+|\d+|[A-Z])"
    r"(?:\s*[:.–—-]\s*.+)?|PART\s+(?:[IVXLCDM]+|\d+|[A-Z]+)"
    r"(?:\s*[:.–—-]\s*.+)?|PREFACE|INTRODUCTION|CONCLUSION|APPENDIX|EPILOGUE"
    r"|[IVXLCDM]+\.\s+[A-Z][\w’'&,:;()\- ]{2,78}"
    r"|\d+(?:\.\d+)*[.)]?\s+[A-Z][\w’'&,:;()\- ]{2,78})\s*$",
    re.I,
)
MATH_ENVIRONMENT_START = re.compile(r"^\\begin\{([A-Za-z]+\*?)\}")


class DeterministicCleaner:
    def clean(self, document: RawDocument) -> tuple[str, int, list[str]]:
        pages = self._remove_running_headers_footers(document.pages)
        if document.printed_toc:
            pages = self._remove_printed_toc(pages, document.printed_toc)
        cleaned_pages = [self._clean_page(page) for page in pages]
        text = "\n\n".join(page for page in cleaned_pages if page.strip()).strip()
        text = self._normalize_math_delimiters(text)
        text = self._deduplicate_adjacent_headings(text)
        return text, self.count_words(text), list(document.warnings)

    @staticmethod
    def _remove_printed_toc(pages: list[DocumentPage], printed_toc: list[str]) -> list[DocumentPage]:
        return remove_printed_toc_pages(pages, printed_toc)

    @staticmethod
    def count_words(text: str) -> int:
        return len(WORD_PATTERN.findall(text))

    @staticmethod
    def _normalize_header(line: str) -> str:
        normalized = re.sub(r"\d+", "<NUM>", line.casefold())
        return " ".join(normalized.split())

    @staticmethod
    def _is_structural_heading(line: str) -> bool:
        candidate = re.sub(
            r"^\s*\d+(?=(?:CHAPTER|CHAP\.?|BOOK|SECTION|PART)\b)",
            "",
            line.strip(),
            flags=re.I,
        )
        return STRUCTURAL_HEADING_LINE.fullmatch(candidate) is not None

    def _remove_running_headers_footers(self, pages: list[DocumentPage]) -> list[DocumentPage]:
        if len(pages) < 5:
            return pages

        candidates: Counter[str] = Counter()
        first_last: list[tuple[list[str], list[str]]] = []
        for page in pages:
            lines = [line.strip() for line in page.text.splitlines() if line.strip()]
            first, last = lines[:2], lines[-2:]
            first_last.append((first, last))
            candidates.update(
                self._normalize_header(line)
                for line in first + last
                if len(line) < 90 and not self._is_structural_heading(line)
            )

        threshold = len(pages) * 0.4
        repeated = {line for line, count in candidates.items() if count >= threshold}
        cleaned: list[DocumentPage] = []
        for page, (first, last) in zip(pages, first_last, strict=True):
            lines = page.text.splitlines()
            nonempty_indexes = [index for index, line in enumerate(lines) if line.strip()]
            remove_indexes: set[int] = set()
            for index in nonempty_indexes[:2] + nonempty_indexes[-2:]:
                if self._is_structural_heading(lines[index]):
                    continue
                normalized = self._normalize_header(lines[index])
                if normalized in repeated or PAGE_NUMBER.match(lines[index]):
                    remove_indexes.add(index)
            remaining = "\n".join(line for index, line in enumerate(lines) if index not in remove_indexes)
            cleaned.append(page.model_copy(update={"text": remaining}))
        return cleaned

    @classmethod
    def _clean_page(cls, page: DocumentPage) -> str:
        lines = page.text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
        output: list[str] = []
        paragraph: list[str] = []
        in_display_math = False
        in_bracket_math = False
        math_environment: str | None = None
        in_code_block = False

        def flush_paragraph() -> None:
            if paragraph:
                output.append(cls._join_wrapped_lines(paragraph))
                paragraph.clear()

        for line in lines:
            stripped = line.strip()
            if math_environment is not None:
                output.append(line.rstrip())
                if re.search(rf"\\end\{{{re.escape(math_environment)}\}}", stripped):
                    math_environment = None
                continue
            environment = MATH_ENVIRONMENT_START.match(stripped)
            if environment is not None:
                flush_paragraph()
                if output and output[-1] != "":
                    output.append("")
                output.append(line.rstrip())
                end_marker = rf"\\end\{{{re.escape(environment.group(1))}\}}"
                if re.search(end_marker, stripped[environment.end() :]) is None:
                    math_environment = environment.group(1)
                continue
            if not stripped:
                flush_paragraph()
                if output and output[-1] != "":
                    output.append("")
                continue

            if stripped.startswith("```"):
                flush_paragraph()
                output.append(line.rstrip())
                in_code_block = not in_code_block
                continue
            if in_code_block:
                output.append(line.rstrip())
                continue
            if in_bracket_math:
                output.append(line.rstrip())
                if r"\]" in stripped:
                    in_bracket_math = False
                continue
            if r"\[" in stripped:
                flush_paragraph()
                output.append(line.rstrip())
                in_bracket_math = r"\]" not in stripped
                continue
            if "$$" in stripped:
                flush_paragraph()
                output.append(line.rstrip())
                in_display_math = stripped.count("$$") % 2 == 1 if not in_display_math else stripped.count("$$") % 2 == 0
                continue
            if in_display_math or TABLE_LINE.match(stripped) or HEADING_LINE.match(stripped) or LIST_LINE.match(stripped):
                flush_paragraph()
                output.append(line.rstrip())
                continue
            if STRUCTURAL_HEADING_LINE.fullmatch(stripped):
                flush_paragraph()
                if output and output[-1] != "":
                    output.append("")
                output.append(stripped)
                output.append("")
                continue
            if PAGE_NUMBER.match(stripped):
                flush_paragraph()
                continue
            paragraph.append(stripped)

        flush_paragraph()
        return "\n".join(output).strip()

    @staticmethod
    def _join_wrapped_lines(lines: list[str]) -> str:
        joined = lines[0]
        for line in lines[1:]:
            if joined.endswith("-") and line[:1].islower():
                joined = joined[:-1] + line
            else:
                joined += " " + line
        return joined

    @staticmethod
    def _normalize_math_delimiters(text: str) -> str:
        text = re.sub(r"\\\((.*?)\\\)", r"$\1$", text, flags=re.S)
        return re.sub(r"\\\[(.*?)\\\]", r"$$\n\1\n$$", text, flags=re.S)

    @staticmethod
    def _deduplicate_adjacent_headings(text: str) -> str:
        output: list[str] = []
        previous_heading: str | None = None
        only_blank_lines_since_heading = False
        for line in text.splitlines():
            match = HEADING_LINE.match(line)
            if match:
                normalized = " ".join(match.group(0).casefold().split())
                if normalized == previous_heading and only_blank_lines_since_heading:
                    continue
                previous_heading = normalized
                only_blank_lines_since_heading = True
                output.append(line)
                continue
            if line.strip():
                previous_heading = None
                only_blank_lines_since_heading = False
            output.append(line)
        return "\n".join(output)

