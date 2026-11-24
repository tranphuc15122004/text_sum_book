from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from src.models.schemas import DocumentPage, RawDocument
from src.phase1_process.cleaner import DeterministicCleaner
from src.phase1_process.ingestion import IngestionError, IngestionRouter
from src.phase1_process.structure import TwoTierStructureExtractor


class FixtureOCRAdapter:
    source_name = "test_fixture"

    def extract_markdown(self, pdf_path: Path) -> list[str]:
        return [f"OCR page {page_number}" for page_number in range(1, 9)]


class PageCountOCRAdapter:
    source_name = "test_fixture"

    def extract_markdown(self, pdf_path: Path) -> list[str]:
        page_count = len(PdfReader(pdf_path, strict=False).pages)
        return [f"Fixture OCR page {page_number}" for page_number in range(1, page_count + 1)]


def test_born_digital_pdf_is_extracted_pagewise_with_outline():
    pdf_path = Path("data/sample/political/medium_communist_manifesto/source.pdf")

    document = IngestionRouter().read(pdf_path)

    assert len(document.pages) == 37
    assert document.pages[0].page_number == 1
    assert document.pages[0].source == "text_layer"
    assert "Manifesto" in document.pages[0].text
    assert document.outline

    cleaned, _, _ = DeterministicCleaner().clean(document)
    chapters = TwoTierStructureExtractor().extract(cleaned, outline=document.outline)
    assert [chapter.title for chapter in chapters] == document.outline[1:]


def test_scanned_pdf_uses_injected_ocr_adapter_in_page_order():
    pdf_path = Path("data/sample/ocr_test/scanned_math_excerpt/source.pdf")

    document = IngestionRouter(ocr_adapter=FixtureOCRAdapter()).read(pdf_path)

    assert len(document.pages) == 8
    assert [page.page_number for page in document.pages] == list(range(1, 9))
    assert [page.text for page in document.pages] == [f"OCR page {number}" for number in range(1, 9)]
    assert all(page.source == "test_fixture" for page in document.pages)
    assert "used_test_ocr_fixture" in document.warnings


def test_scanned_pdf_without_backend_returns_ingestion_error():
    pdf_path = Path("data/sample/ocr_test/scanned_math_excerpt/source.pdf")

    with pytest.raises(IngestionError, match="OCR backend"):
        IngestionRouter().read(pdf_path)


def test_mixed_pdf_routes_only_the_scan_page_through_ocr(tmp_path):
    digital = PdfReader("data/sample/political/medium_communist_manifesto/source.pdf", strict=False)
    scanned = PdfReader("data/sample/ocr_test/scanned_math_excerpt/source.pdf", strict=False)
    writer = PdfWriter()
    writer.add_page(digital.pages[0])
    writer.add_page(scanned.pages[0])
    writer.add_page(digital.pages[1])
    mixed_pdf = tmp_path / "mixed.pdf"
    with mixed_pdf.open("wb") as stream:
        writer.write(stream)

    document = IngestionRouter(ocr_adapter=PageCountOCRAdapter()).read(mixed_pdf)

    assert [page.page_number for page in document.pages] == [1, 2, 3]
    assert [page.source for page in document.pages] == ["text_layer", "test_fixture", "text_layer"]
    assert "Fixture OCR page 2" in document.pages[1].text
    assert document.pages[0].text.strip()
    assert document.pages[2].text.strip()


def test_empty_ocr_page_is_rejected_instead_of_published_as_completed(tmp_path):
    class EmptyPageOCRAdapter:
        source_name = "test_fixture"

        def extract_markdown(self, pdf_path: Path) -> list[str]:
            return [""] * len(PdfReader(pdf_path, strict=False).pages)

    pdf_path = Path("data/sample/ocr_test/scanned_math_excerpt/source.pdf")

    with pytest.raises(IngestionError, match="empty content for page"):
        IngestionRouter(ocr_adapter=EmptyPageOCRAdapter()).read(pdf_path)


def test_printed_table_of_contents_is_removed_from_page_text_and_chapter_body():
    page = DocumentPage(
        page_number=1,
        source="text_layer",
        text=(
            "Contents\n\nChapter I: The Start ........ 2\nChapter II: The End ........ 3\n\n"
            "Chapter I: The Start\n\nThe first chapter describes its subject in several plain English sentences."
        ),
    )
    router = IngestionRouter()

    entries = router._extract_printed_toc([page])
    filtered_pages = router._remove_printed_toc([page], entries)
    cleaned, _, _ = DeterministicCleaner().clean(
        RawDocument(
            source_path=Path("table-of-contents.pdf"),
            pages=filtered_pages,
            printed_toc=entries,
        )
    )
    chapters = TwoTierStructureExtractor().extract(cleaned, printed_toc=entries)

    assert "........" not in filtered_pages[0].text
    assert "Contents" not in filtered_pages[0].text
    assert len(chapters) == 1
    assert chapters[0].title == "Chapter I: The Start"
    assert "first chapter describes" in chapters[0].raw_text


def test_outline_part_labels_do_not_become_empty_chapters():
    text = (
        "# Treasure Island\n\n"
        "## Chapter I: The Beginning\n\nThe first chapter has a substantial body of readable text.\n\n"
        "## Chapter II: The End\n\nThe second chapter has its own substantial body of readable text."
    )

    chapters = TwoTierStructureExtractor().extract(
        text,
        outline=["Treasure Island", "Part One: The Story", "Chapter I: The Beginning", "Chapter II: The End"],
    )

    assert [chapter.title for chapter in chapters] == ["Chapter I: The Beginning", "Chapter II: The End"]
    assert [chapter.part_title for chapter in chapters] == ["Part One: The Story", "Part One: The Story"]


def test_empty_scanned_page_in_mixed_pdf_fails_ingestion(tmp_path):
    class EmptyPageOCRAdapter:
        source_name = "test_fixture"

        def extract_markdown(self, pdf_path: Path) -> list[str]:
            return [""] * len(PdfReader(pdf_path, strict=False).pages)

    digital = PdfReader("data/sample/political/medium_communist_manifesto/source.pdf", strict=False)
    scanned = PdfReader("data/sample/ocr_test/scanned_math_excerpt/source.pdf", strict=False)
    writer = PdfWriter()
    writer.add_page(digital.pages[0])
    writer.add_page(scanned.pages[0])
    mixed_pdf = tmp_path / "mixed-with-empty-ocr.pdf"
    with mixed_pdf.open("wb") as stream:
        writer.write(stream)

    with pytest.raises(IngestionError, match="empty content for page 2"):
        IngestionRouter(ocr_adapter=EmptyPageOCRAdapter()).read(mixed_pdf)


def test_malformed_pdf_returns_ingestion_error(tmp_path):
    malformed = tmp_path / "broken.pdf"
    malformed.write_bytes(b"%PDF-this is not a valid PDF")

    with pytest.raises(IngestionError, match="Could not read PDF"):
        IngestionRouter().read(malformed)


def test_printed_contents_are_removed_before_structure_extraction():
    pdf_path = Path("data/sample/math_technical/medium_matrix_calculus/source.pdf")
    document = IngestionRouter().read(pdf_path)

    assert len(document.printed_toc) >= 20
    assert document.printed_toc[0].startswith("1 Introduction")

    cleaned, _, _ = DeterministicCleaner().clean(document)
    assert not any(line.strip().casefold() == "contents" for line in cleaned.splitlines())
    chapters = TwoTierStructureExtractor().extract(
        cleaned,
        outline=document.outline,
        printed_toc=document.printed_toc,
    )
    assert [chapter.title for chapter in chapters] == document.printed_toc
    assert chapters[0].title == "1 Introduction"
    assert chapters[0].word_count > 100


def test_prose_use_of_contents_is_not_mistaken_for_a_printed_toc():
    pdf_path = Path("data/sample/general_fiction/medium_jekyll_and_hyde/source.pdf")
    document = IngestionRouter().read(pdf_path)

    assert document.printed_toc == []
    cleaned, _, _ = DeterministicCleaner().clean(document)
    chapters = TwoTierStructureExtractor().extract(cleaned, outline=document.outline)
    assert [chapter.title for chapter in chapters] == document.outline[1:]


def test_financial_derivatives_pdf_uses_top_level_outline_without_false_ocr():
    pdf_path = Path("data/sample/math_technical/book_financial_derivatives/source.pdf")

    document = IngestionRouter().read(pdf_path)

    assert document.pages
    assert document.printed_toc[0] == "Preface"
    assert document.outline[0] == "Preface"
    assert document.outline[1] == "Review of Probability"
    assert len(document.outline) == 13
    assert "3 Binomial model" in document.printed_toc
    assert "11 Barrier Options" in document.printed_toc
    assert any(title.startswith("A.11 Exercises") for title in document.printed_toc)
    extracted_page_text = "\n".join(page.text for page in document.pages)
    assert "1 Review of Probability 1" not in extracted_page_text
    assert "3 Binomial model 43" not in extracted_page_text

    cleaned, _, _ = DeterministicCleaner().clean(document)
    chapters = TwoTierStructureExtractor().extract(
        cleaned,
        outline=document.outline,
        printed_toc=document.printed_toc,
    )

    assert len(chapters) == 12
    assert [chapter.title for chapter in chapters[:3]] == [
        "Preface",
        "Review of Probability",
        "What is a financial derivative?",
    ]
