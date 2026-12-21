import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Protocol

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None  # type: ignore[assignment]

from src.config.settings import Settings
from src.models.schemas import DocumentPage, RawDocument
from src.phase1_process.toc import (
    CONTENTS_PAGE_HEADER,
    PAGE_NUMBER,
    is_contents_heading,
    parse_printed_toc_entry,
    remove_printed_toc_pages,
)


class IngestionError(RuntimeError):
    """Raised for unreadable inputs and unavailable OCR backends."""


class OCRAdapter(Protocol):
    def extract_markdown(self, pdf_path: Path) -> list[str]: ...


class IngestionRouter:
    def __init__(
        self,
        settings: Settings | None = None,
        ocr_adapter: OCRAdapter | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.ocr_adapter = ocr_adapter

    def read(self, file_path: str | Path) -> RawDocument:
        path = Path(file_path).expanduser()
        if not path.is_file():
            raise IngestionError(f"Input file does not exist: {path}")

        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            return self._read_text(path)
        if suffix == ".pdf":
            return self._read_pdf(path)
        raise IngestionError(f"Unsupported input extension: {suffix or '(none)'}")

    @staticmethod
    def _read_text(path: Path) -> RawDocument:
        raw_bytes = path.read_bytes()
        try:
            text = raw_bytes.decode("utf-8-sig")
            warnings: list[str] = []
        except UnicodeDecodeError:
            text = raw_bytes.decode("cp1252", errors="replace")
            warnings = ["decoded_with_cp1252_fallback"]
        pages = [DocumentPage(page_number=1, text=text, source="text_layer")]
        printed_toc = IngestionRouter._extract_printed_toc(pages)
        pages = IngestionRouter._remove_printed_toc(pages, printed_toc)
        return RawDocument(
            source_path=path.resolve(),
            pages=pages,
            printed_toc=printed_toc,
            warnings=warnings,
        )

    def _read_pdf(self, path: Path) -> RawDocument:
        try:
            page_texts, outline = self._extract_pdf_text(path)
        except Exception as error:
            raise IngestionError(f"Could not read PDF: {error}") from error

        bad_page_indexes = [
            index
            for index, text in enumerate(page_texts)
            if self._page_needs_ocr(text)
        ]
        if bad_page_indexes and self.ocr_adapter is None:
            raise IngestionError(
                f"PDF pages {', '.join(str(index + 1) for index in bad_page_indexes)} "
                "require an OCR backend."
            )

        sources = ["text_layer"] * len(page_texts)
        warnings: list[str] = []
        if bad_page_indexes:
            assert self.ocr_adapter is not None
            try:
                ocr_texts = self.ocr_adapter.extract_markdown(path)
            except Exception as error:
                raise IngestionError(f"OCR backend failed: {error}") from error
            if len(ocr_texts) != len(page_texts):
                raise IngestionError(
                    "OCR backend must return one Markdown string per input PDF page."
                )
            for index in bad_page_indexes:
                if not ocr_texts[index].strip():
                    raise IngestionError(f"OCR returned empty content for page {index + 1}.")
                page_texts[index] = ocr_texts[index]
                source_name = getattr(self.ocr_adapter, "source_name", "ocr")
                sources[index] = source_name if source_name in {"ocr", "test_fixture"} else "ocr"
            warnings.append("used_test_ocr_fixture" if source_name == "test_fixture" else "used_ocr_backend")

        pages = [
            DocumentPage(page_number=index + 1, text=text, source=sources[index])
            for index, text in enumerate(page_texts)
        ]
        printed_toc = self._extract_printed_toc(pages)
        pages = self._remove_printed_toc(pages, printed_toc)
        return RawDocument(
            source_path=path.resolve(),
            pages=pages,
            outline=outline,
            printed_toc=printed_toc,
            warnings=warnings,
        )

    def _extract_pdf_text(self, path: Path) -> tuple[list[str], list[str]]:
        try:
            import fitz
        except ImportError:
            return self._extract_with_pypdf(path)

        pages: list[str] = []
        with fitz.open(path) as document:
            for page in document:
                text_page = page.get_text("text", sort=True)
                pages.append(self._infer_font_headings(page, text_page))
            outline = [
                str(entry[1]).strip()
                for entry in document.get_toc()
                if len(entry) > 1 and (entry[0] == 1 or IngestionRouter._is_part_or_chapter_title(str(entry[1])))
            ]
        return pages, outline

    @staticmethod
    def _extract_with_pypdf(path: Path) -> tuple[list[str], list[str]]:
        reader = PdfReader(path, strict=False)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as error:
                raise IngestionError("Encrypted PDFs require a password.") from error
        pages = [(page.extract_text() or "") for page in reader.pages]
        outline = []
        outline = IngestionRouter._select_outline_entries(reader.outline)
        return pages, outline

    @staticmethod
    def _select_outline_entries(entries: list[object], depth: int = 0) -> list[str]:
        selected: list[str] = []
        for entry in entries:
            if isinstance(entry, list):
                selected.extend(IngestionRouter._select_outline_entries(entry, depth + 1))
                continue
            title = getattr(entry, "title", None)
            if title and (depth == 0 or IngestionRouter._is_part_or_chapter_title(str(title))):
                selected.append(str(title).strip())
        return selected

    @staticmethod
    def _is_part_or_chapter_title(title: str) -> bool:
        return bool(
            re.match(r"^\s*PART\s+(?:[IVXLCDM]+|\d+|[A-Z]+)\b", title, re.I)
            or re.match(r"^\s*(?:CHAPTER|CHAP\.?|BOOK|SECTION)\s+(?:[IVXLCDM]+|\d+|[A-Z])\b", title, re.I)
            or re.match(r"^\s*[IVXLCDM]+\.\s+", title, re.I)
        )

    @staticmethod
    def _flatten_outline(entries: list[object]) -> list[str]:
        result: list[str] = []
        for entry in entries:
            if isinstance(entry, list):
                result.extend(IngestionRouter._flatten_outline(entry))
            elif getattr(entry, "title", None):
                result.append(str(entry.title).strip())
        return result

    def _page_needs_ocr(self, text: str) -> bool:
        if len(text.strip()) < self.settings.pdf_min_page_chars:
            return True
        broken = sum(
            1
            for char in text
            if char == "\ufffd" or (ord(char) < 32 and char not in "\t\n\r")
        )
        return broken / max(1, len(text)) > self.settings.pdf_broken_glyph_ratio

    @staticmethod
    def _infer_font_headings(page: object, text: str) -> str:
        try:
            raw = page.get_text("dict")
        except (AttributeError, TypeError):
            return text
        font_sizes = [
            span.get("size", 0)
            for block in raw.get("blocks", [])
            for line in block.get("lines", [])
            for span in line.get("spans", [])
            if span.get("text", "").strip()
        ]
        if not font_sizes:
            return text
        body_size = sorted(font_sizes)[len(font_sizes) // 2]
        headings: set[str] = set()
        for block in raw.get("blocks", []):
            for line in block.get("lines", []):
                spans = line.get("spans", [])
                content = "".join(span.get("text", "") for span in spans).strip()
                if not content or len(content) > 100:
                    continue
                if max(span.get("size", 0) for span in spans) > body_size * 1.15:
                    headings.add(content)
        if not headings:
            return text
        result = []
        for line in text.splitlines():
            stripped = line.strip()
            if stripped in headings and not stripped.startswith("#"):
                result.append(f"## {stripped}")
            else:
                result.append(line)
        return "\n".join(result)

    @staticmethod
    def _extract_printed_toc(pages: list[DocumentPage]) -> list[str]:
        lines = "\n".join(page.text for page in pages[:20]).splitlines()
        start = next((index for index, line in enumerate(lines) if is_contents_heading(line)), None)
        if start is None:
            return []
        entries: list[str] = []
        for line in lines[start + 1 :]:
            if CONTENTS_PAGE_HEADER.fullmatch(line.strip()):
                continue
            candidate = parse_printed_toc_entry(line)
            if candidate is not None:
                entries.append(candidate)
                if len(entries) >= 200:
                    break
                continue
            if not line.strip() or PAGE_NUMBER.fullmatch(line):
                continue
            if entries:
                break
        return entries

    @staticmethod
    def _remove_printed_toc(pages: list[DocumentPage], printed_toc: list[str]) -> list[DocumentPage]:
        return remove_printed_toc_pages(pages, printed_toc)


class MarkerCLIAdapter:
    """Run Marker once on a PDF and restore page order from its page delimiters."""

    source_name = "ocr"

    def __init__(
        self,
        executable: str = "marker_single",
        *,
        timeout_seconds: float = 1200.0,
    ) -> None:
        self.executable = executable
        self.timeout_seconds = timeout_seconds

    def extract_markdown(self, pdf_path: Path) -> list[str]:
        if shutil.which(self.executable) is None:
            raise IngestionError(f"OCR executable not found: {self.executable}")

        with tempfile.TemporaryDirectory(prefix="textsum-marker-") as output_dir:
            completed = subprocess.run(
                [
                    self.executable,
                    str(pdf_path),
                    "--output_dir",
                    output_dir,
                    "--output_format",
                    "markdown",
                    "--mode",
                    "fast",
                    "--paginate_output",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
            if completed.returncode != 0:
                detail = completed.stderr.strip() or completed.stdout.strip()
                raise IngestionError(f"Marker failed with exit {completed.returncode}: {detail}")
            markdown_files = sorted(Path(output_dir).rglob("*.md"))
            if not markdown_files:
                raise IngestionError("Marker completed without producing Markdown output.")
            markdown = "\n\n".join(file.read_text(encoding="utf-8") for file in markdown_files)
        return self._split_paginated_markdown(markdown)

    @staticmethod
    def _split_paginated_markdown(markdown: str) -> list[str]:
        marker_pattern = re.compile(r"(?m)^[ \t]*\{(?P<page>\d+)\}(?P<separator>-{40,})[ \t]*\r?$")
        markers = list(marker_pattern.finditer(markdown))
        if not markers:
            raise IngestionError("Marker output did not include per-page pagination markers.")
        if markdown[: markers[0].start()].strip():
            raise IngestionError("Marker output contains unpaginated text before its first page marker.")

        page_numbers = [int(marker.group("page")) for marker in markers]
        first_page_number = page_numbers[0]
        if first_page_number not in {0, 1} or page_numbers != list(
            range(first_page_number, first_page_number + len(page_numbers))
        ):
            raise IngestionError("Marker page markers are duplicated, missing, or out of order.")

        pages = [
            markdown[marker.end() : markers[index + 1].start() if index + 1 < len(markers) else len(markdown)].strip()
            for index, marker in enumerate(markers)
        ]
        return pages

