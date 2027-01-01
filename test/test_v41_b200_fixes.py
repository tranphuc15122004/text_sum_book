"""Regression tests for BookSum v4.1 fixes driven by full 40-book B200 v4.0 Luna Judge v2 forensics."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.verifier import detect_foreign_clause_leak, verify_summary
from src.indexing.bm25 import VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.models import (
    BookIndex,
    BookMetadata,
    IndexedChapter,
    IndexedChunk,
    extract_printed_chapter_number,
    is_intro_or_outro_title,
)
from src.indexing.store import CURRENT_SCHEMA_VERSION
from src.modes.aspect import AspectSummarizer, _resolve_chunk_tag_and_chap
from src.modes.intro import IntroSummarizer
from src.modes.query import QuerySummarizer, _audit_query_citations, _chunk_citation_tag
from src.modes.sequential import SequentialSummarizer


def test_schema_and_cache_version_bump() -> None:
    assert CURRENT_SCHEMA_VERSION >= 3
    cfg = BookSumV3Config()
    assert cfg.cache_version == "v4.4"


def test_intro_outro_excluded_from_chapter_ordinals_and_labels() -> None:
    assert is_intro_or_outro_title("Phần mở đầu")
    assert is_intro_or_outro_title("Lời nói đầu")
    assert is_intro_or_outro_title("Kết luận")
    assert not is_intro_or_outro_title("CHƯƠNG 1: TƯ DUY VÀ TÍNH CÁCH")
    assert extract_printed_chapter_number("8. Tôi tín nhiệm bạn") == 8
    assert extract_printed_chapter_number("CHƯƠNG 7: Sự thanh thản") == 7
    assert extract_printed_chapter_number("Phần mở đầu") is None
    assert extract_printed_chapter_number("Phần 4", allow_synthetic_part=False) is None
    assert extract_printed_chapter_number("Phần 4", allow_synthetic_part=True) == 4

    meta = BookMetadata(
        book_id="b1",
        title="Sách thử",
        content_sha256="a" * 64,
        page_count=40,
        total_words=5000,
        est_tokens=6750,
        genre="non_fiction",
        structure_type="chaptered",
    )
    ch1 = IndexedChapter(chapter_id=1, title="Phần mở đầu", section_role="body", page_start=1, page_end=2, word_count=400)
    ch2 = IndexedChapter(chapter_id=2, title="CHƯƠNG 1: Khởi đầu", section_role="body", page_start=3, page_end=15, word_count=2000)
    ch3 = IndexedChapter(chapter_id=3, title="CHƯƠNG 2: Phát triển", section_role="body", page_start=16, page_end=40, word_count=2600)
    ck1 = IndexedChunk(chunk_id="c1", chapter_id=1, chapter_title="Phần mở đầu", chunk_index_in_chapter=0, total_chunks_in_chapter=1, text="Lời giới thiệu của tác giả về cuốn sách.")
    ck2 = IndexedChunk(chunk_id="c2", chapter_id=2, chapter_title="CHƯƠNG 1: Khởi đầu", chunk_index_in_chapter=0, total_chunks_in_chapter=1, text="Nội dung chương một.")
    ck3 = IndexedChunk(chunk_id="c3", chapter_id=3, chapter_title="CHƯƠNG 2: Phát triển", chunk_index_in_chapter=0, total_chunks_in_chapter=1, text="Nội dung chương hai.")
    bi = BookIndex(metadata=meta, chapters=[ch1, ch2, ch3], chunks=[ck1, ck2, ck3])

    ord_map = bi.body_numbered_ordinal_map()
    assert 1 not in ord_map
    assert ord_map[2] == 1
    assert ord_map[3] == 2

    # Mode 3 tag resolver never maps `Phần mở đầu` onto `Chương 1`
    tg1, cn1 = _resolve_chunk_tag_and_chap(ck1, {1, 2}, ord_map, book_index=bi)
    tg2, cn2 = _resolve_chunk_tag_and_chap(ck2, {1, 2}, ord_map, book_index=bi)
    assert tg1 == "Phần mở đầu" and cn1 is None
    assert tg2 == "Chương 1" and cn2 == 1

    # Mode 4 citation tag preserves `Phần mở đầu` and printed chapter numbers
    assert _chunk_citation_tag(ck1, include_pages=False, book_index=bi) == "Phần mở đầu"
    assert _chunk_citation_tag(ck2, include_pages=False, book_index=bi) == "Chương 1"


def test_query_audit_citations_uses_printed_chapter_numbers_and_synthetic_parts() -> None:
    meta = BookMetadata(
        book_id="b2",
        title="10 Câu Nói",
        content_sha256="b" * 64,
        page_count=100,
        total_words=10000,
        est_tokens=13500,
        genre="non_fiction",
        structure_type="chaptered",
    )
    ch_fm = IndexedChapter(chapter_id=1, title="Lời nói đầu", section_role="front_matter", page_start=1, page_end=10, word_count=1000)
    ch_8 = IndexedChapter(chapter_id=9, title="8. Tôi tín nhiệm bạn", section_role="body", page_start=80, page_end=90, word_count=3000)
    ck_8 = IndexedChunk(chunk_id="c9_k0", chapter_id=9, chapter_title="8. Tôi tín nhiệm bạn", chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=80, page_end=90, text="Tín nhiệm là nền tảng quan hệ cộng sự.")
    bi = BookIndex(metadata=meta, chapters=[ch_fm, ch_8], chunks=[ck_8])

    cleaned, cites, removed = _audit_query_citations(
        "Tín nhiệm tạo nên quan hệ cộng sự bền vững [Chương 8]. Còn thông tin sai [Chương 9].",
        [ck_8],
        include_pages=False,
        page_count=100,
        book_index=bi,
    )
    assert "[Chương 8]" in cleaned
    assert "[Chương 9]" not in cleaned
    assert removed == 1
    assert cites and cites[0]["label"] == "Chương 8"

    # Flat book with explicit `Phần 4` query keeps `[Phần 4]` visible
    flat_meta = meta.model_copy(update={"structure_type": "flat"})
    ch_p4 = IndexedChapter(chapter_id=4, title="Phần 4", section_role="body", page_start=42, page_end=56, word_count=4300)
    ck_p4 = IndexedChunk(chunk_id="c4_k0", chapter_id=4, chapter_title="Phần 4", chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=42, page_end=56, text="Luận điểm trọng tâm của phần bốn.")
    flat_bi = BookIndex(metadata=flat_meta, chapters=[ch_p4], chunks=[ck_p4])
    assert _chunk_citation_tag(ck_p4, include_pages=False, is_flat=True, book_index=flat_bi, allow_synthetic_part=True) == "Phần 4"
    cleaned_p4, _, rm_p4 = _audit_query_citations(
        "Tác giả nêu luận điểm trọng tâm [Phần 4].",
        [ck_p4],
        include_pages=False,
        page_count=100,
        is_flat=True,
        book_index=flat_bi,
        allow_synthetic_part=True,
    )
    assert "[Phần 4]" in cleaned_p4
    assert rm_p4 == 0


def test_indexer_rejects_time_initials_and_numbered_directives() -> None:
    filler = ("Quân đoàn bộ binh di chuyển dọc tuyến sông trong điều kiện thời tiết khắc nghiệt. " * 25).strip()
    text = (
        "Mở đầu về chiến dịch lịch sử mùa hè.\n\n"
        f"{filler}\n\n"
        "I. V. Xta-lin.\n\n"
        f"{filler}\n\n"
        "Hồi 2 giờ 15 phút ngày 2 tháng Bảy, bộ chỉ huy gọi dây nói báo cáo tình hình mặt trận.\n\n"
        f"{filler}\n\n"
        "1. Chuyển thành phố sang tình trạng giới nghiêm.\n\n"
        f"{filler}\n\n"
        "2. Bộ đội và không quân phải sẵn sàng đánh lui cuộc đột kích có thể có của địch”.\n\n"
        f"{filler}\n\n"
        "3. Trả lại quần đảo phía bắc theo hiệp định đã ký.\n\n"
        f"{filler}\n"
    )
    bi = BookIndexer().index_text(text, book_id="war_memoir", title="Hồi ký chiến tranh")
    titles = [c.title for c in bi.body_chapters]
    assert not any("Xta-lin" in t for t in titles), f"Initials mis-parsed as heading: {titles}"
    assert not any("Hồi 2 giờ" in t for t in titles), f"Timestamp mis-parsed as heading: {titles}"
    assert not any("Chuyển thành phố" in t for t in titles), f"Directive mis-parsed as heading: {titles}"
    assert not any("Bộ đội và không quân" in t for t in titles), f"Directive mis-parsed as heading: {titles}"
    assert bi.metadata.structure_type == "flat"


def test_reanchor_citations_nli_sticks_to_valid_orig_tag_within_margin() -> None:
    decider = BookSumDecider(url="http://mock-decider")
    seen_calls: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def fake_ask_many(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
        seen_calls.extend(items)
        out = []
        for state, _ in items:
            src = " ".join(state["câu nguồn"])
            # Slightly favor Chương 2 (0.76) vs valid original Chương 1 (0.70) -> margin 0.06 < 0.12 -> MUST stick!
            p = 0.76 if "chương hai" in src.lower() else 0.70
            out.append({"faithful_sent": {"noul": p}})
        return out

    decider.ask_many = fake_ask_many  # type: ignore[method-assign]
    evidence_map = {
        "Chương 1": "Tác giả nêu nguyên tắc tư duy đúng đắn từ chương một và ảnh hưởng tới hành động.",
        "Chương 2": "Tác giả mở rộng nguyên tắc tư duy đúng đắn sang chương hai và hành động thực tiễn.",
    }
    res_txt, stats = decider.reanchor_citations_nli(
        "Nguyên tắc tư duy đúng đắn ảnh hưởng mạnh tới hành động [Chương 1].",
        evidence_map,
        threshold=0.45,
        reanchor_margin=0.12,
    )
    assert "[Chương 1]" in res_txt
    assert "[Chương 2]" not in res_txt
    assert stats["reanchored"] == 0

    # Now make Chương 2 beat Chương 1 by 0.30 (>= 0.12) -> MUST re-anchor!
    def fake_ask_many_clear(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
        out = []
        for state, _ in items:
            src = " ".join(state["câu nguồn"])
            p = 0.88 if "chương hai" in src.lower() else 0.50
            out.append({"faithful_sent": {"noul": p}})
        return out

    decider.ask_many = fake_ask_many_clear  # type: ignore[method-assign]
    res_txt2, stats2 = decider.reanchor_citations_nli(
        "Nguyên tắc tư duy đúng đắn ảnh hưởng mạnh tới hành động [Chương 1].",
        evidence_map,
        threshold=0.45,
        reanchor_margin=0.12,
    )
    assert "[Chương 2]" in res_txt2
    assert stats2["reanchored"] == 1


def test_detect_foreign_clause_leak_and_verify_summary() -> None:
    src = "Sao chổi bay quanh Mặt Trời và đuôi khí sáng lên dưới tác dụng của gió Mặt Trời."
    leaked = "Đuôi sao chổi được cấu tạo made of frozen nitrogen và tạo nên quầng sáng."
    hits = detect_foreign_clause_leak(leaked, src)
    assert hits and "made of frozen nitrogen" in hits[0]

    ver = verify_summary(leaked, src, mode="sequential")
    assert "language_purity" in ver.failed_checks
    assert "foreign_clause_leaks" in ver.details

    clean_vn = "Đuôi sao chổi sáng lên khi tiến gần Mặt Trời do tác động của gió Mặt Trời."
    assert not detect_foreign_clause_leak(clean_vn, src)


def test_toc_only_sequential_forces_toc_route_even_with_default_target_words() -> None:
    class StubClient:
        def __init__(self) -> None:
            self.stages: list[str] = []
            self.requests: list[str] = []

        def summarize_think(self, texts: list[str], request: str = "", **kwargs: Any) -> dict[str, Any]:
            self.stages.append(kwargs.get("stage", ""))
            self.requests.append(request)
            return {
                "summary": "Nguồn chỉ cung cấp danh mục 20 bài thuốc cổ truyền xếp theo nhóm cảm mạo, tiêu hóa và bổ dưỡng.",
                "artifacts": [],
                "truncated": False,
            }

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    toc_lines = [f"Bài {i}: Phương thuốc thảo dược số {i}" for i in range(1, 31)]
    bi = BookIndexer().index_text("\n".join(toc_lines), book_id="206-bai-thuoc", title="206 bài thuốc")
    assert bi.metadata.is_thin_or_toc_only is True

    client = StubClient()
    seq = SequentialSummarizer(client, BookSumV3Config())  # type: ignore[arg-type]
    # Simulate benchmark `run_eval.py` passing `target_words=1800` and `custom_request`
    res = seq.summarize(bi, target_words=1800, custom_request="Tóm tắt toàn bộ sách theo trình tự.")
    assert res.route == "toc_only_single_shot"
    assert "mục lục/danh mục" in client.requests[0].lower()


def test_intro_toc_only_fiction_withholds_ending_chapter_titles() -> None:
    lines = [f"Chương {i}: Biến cố số {i}" for i in range(1, 20)] + ["Chương 20: Mãi Mãi Ở Bên Nhau"]
    bi = BookIndexer().index_text("\n".join(lines), book_id="tieu-thuyet-ngan", title="Tương Tư")
    bi.metadata.genre = "fiction"
    bi.metadata.is_thin_or_toc_only = True
    intro = IntroSummarizer(None, BookSumV3Config())  # type: ignore[arg-type]
    sliced, _, _ = intro._slice_for_intro(bi, max_ratio=0.25)
    assert "Mãi Mãi Ở Bên Nhau" not in sliced
