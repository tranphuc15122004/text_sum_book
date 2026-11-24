import os
import re
from pathlib import Path

import pytest

from src.phase1_process.ingestion import IngestionRouter, MarkerCLIAdapter


pytestmark = pytest.mark.integration


@pytest.mark.skipif(not os.getenv("TEXTSUM_RUN_OCR_INTEGRATION"), reason="set TEXTSUM_RUN_OCR_INTEGRATION=1 on a host with Marker installed")
def test_real_marker_ocr_extracts_all_scanned_sample_pages_in_order():
    pdf_path = Path("data/sample/ocr_test/scanned_math_excerpt/source.pdf")
    document = IngestionRouter(ocr_adapter=MarkerCLIAdapter()).read(pdf_path)

    assert len(document.pages) == 8
    assert [page.page_number for page in document.pages] == list(range(1, 9))
    assert all(page.text.strip() for page in document.pages)

    recognized = " ".join(page.text for page in document.pages).casefold()
    compact = re.sub(r"\s+", "", recognized)
    for heading in (
        "Introduction",
        "Introduction to vector calculus and partial derivatives",
        "Matrix calculus",
        "Generalization of the Jacobian",
    ):
        assert heading.casefold() in recognized
    assert r"\nablaf(x,y)" in compact
    assert r"\partial" in compact
    assert "6yx" in compact
    assert "3x^2" in compact
