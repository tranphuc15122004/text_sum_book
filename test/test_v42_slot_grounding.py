"""Tests for BookSum v4.2 opaque Slot-ID Grounding (`[S1..Sk]`), bibliographic query rescue, and intro role separation."""
from __future__ import annotations

from typing import Any

from src.core.config import BookSumV3Config
from src.core.verifier import render_slot_citations
from src.indexing.bm25 import VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.models import BookIndex, BookMetadata, IndexedChapter, IndexedChunk
from src.modes.aspect import AspectSummarizer
from src.modes.intro import IntroSummarizer
from src.modes.query import QuerySummarizer


def test_render_slot_citations_maps_dedups_and_strips_invalid() -> None:
    slot_map = {"S1": "Chương 2", "S2": "Chương 7", "S3": "Chương 2"}
    txt = "Sự thanh thản nằm ở đích đến [S2]. Ảnh hưởng của tư duy [S1, S3] [S99]."
    rendered, used, invalid = render_slot_citations(txt, slot_map)
    assert "[Chương 7]" in rendered
    assert "[Chương 2]" in rendered
    assert "[Chương 2] [Chương 2]" not in rendered
    assert "[S99]" not in rendered
    assert "[S1]" not in rendered and "[S2]" not in rendered
    assert invalid == 1
    assert used == ["Chương 7", "Chương 2"]


def test_mode3_aspect_uses_slot_ids_and_renders_canonical_chapters() -> None:
    class SlotStubClient:
        def __init__(self) -> None:
            self.seen_sources: list[str] = []
            self.seen_requests: list[str] = []

        def summarize_think(self, texts: list[str], request: str = "", **kwargs: Any) -> dict[str, Any]:
            self.seen_sources.append(texts[0])
            self.seen_requests.append(request)
            return {
                "summary": (
                    "Tư duy và tính cách gắn chặt với nhau như một thể thống nhất [S1]. "
                    "Sự thanh thản là kết quả lâu dài của kỷ luật tự chủ nội tâm [S2]."
                ),
                "artifacts": [],
                "truncated": False,
            }

        def generate_structured(self, sys_p: str, user_p: str, **kwargs: Any) -> dict[str, Any]:
            # Self-audit fallback returns verbatim summary
            marker = "[BẢN TỔNG HỢP]\n"
            body = user_p.split(marker, 1)[1] if marker in user_p else ""
            return {"text": body}

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    text = (
        "CHƯƠNG 1: TƯ DUY VÀ TÍNH CÁCH\n"
        + ("Tư duy và tính cách gắn chặt với nhau như một thể thống nhất trong mọi hoàn cảnh. " * 25)
        + "\n\nCHƯƠNG 7: SỰ THANH THẢN\n"
        + ("Sự thanh thản là kết quả lâu dài của kỷ luật tự chủ nội tâm và bình tĩnh trước biến cố. " * 25)
    )
    bi = BookIndexer().index_text(text, book_id="mindset", title="Khi Người Ta Tư Duy")
    bm25 = VietnameseBM25Index.build(bi.chunks)
    client = SlotStubClient()
    asp = AspectSummarizer(client, BookSumV3Config())  # type: ignore[arg-type]
    res = asp.summarize(bi, bm25, custom_aspects=["Tư duy và sự thanh thản"])
    assert "=== NGUỒN [S1] ===" in client.seen_sources[0]
    assert "[S1]" not in res.summary
    assert "[S2]" not in res.summary
    assert "[Chương 1]" in res.summary
    assert "[Chương 7]" in res.summary
    assert res.metadata["cross_chapter_rate"] == 1.0


def test_mode4_biblio_query_keeps_front_matter_and_renders_slot_ids() -> None:
    class BiblioStubClient:
        def __init__(self) -> None:
            self.seen_synth_src = ""
            self.seen_synth_req = ""

        def generate_structured(self, sys_p: str, user_p: str, **kwargs: Any) -> dict[str, Any]:
            stage = kwargs.get("stage", "")
            if stage == "mode4_query_expand":
                return {"text": "tên sách tác giả\nnhà xuất bản"}
            if stage.startswith("mode4_rel"):
                return {"text": "1: 3\n2: 2\n3: 0\n4: 0"}
            if stage == "mode4_grounding_gate":
                return {"text": "Tác giả Nguyễn An, NXB Tri Thức.\nVERDICT: SUPPORTED"}
            return {"text": "SCORE: 2"}

        def summarize_think(self, texts: list[str], request: str = "", **kwargs: Any) -> dict[str, Any]:
            self.seen_synth_src = texts[0]
            self.seen_synth_req = request
            return {
                "summary": "Tên sách là Câu Chuyện Thời Gian của tác giả Nguyễn An do NXB Tri Thức xuất bản năm 2020 [S1].",
                "artifacts": [],
                "truncated": False,
            }

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    meta = BookMetadata(
        book_id="time",
        title="Câu Chuyện Thời Gian",
        content_sha256="c" * 64,
        page_count=50,
        total_words=1000,
        est_tokens=1350,
        genre="non_fiction",
        structure_type="chaptered",
    )
    ch_fm = IndexedChapter(chapter_id=1, title="Bản quyền", section_role="front_matter", page_start=1, page_end=1, word_count=18)
    ch_b = IndexedChapter(chapter_id=2, title="Chương 1: Lịch cổ", section_role="body", page_start=2, page_end=50, word_count=982)
    ck_fm = IndexedChunk(
        chunk_id="c1_k0", chapter_id=1, chapter_title="Bản quyền", section_role="front_matter",
        chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=1, page_end=1, word_count=18,
        text="Tên sách: Câu Chuyện Thời Gian. Tác giả: Nguyễn An. Nhà xuất bản: NXB Tri Thức, 2020.",
    )
    ck_b = IndexedChunk(
        chunk_id="c2_k0", chapter_id=2, chapter_title="Chương 1: Lịch cổ", section_role="body",
        chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=2, page_end=50, word_count=982,
        text="Người Ai Cập dùng lịch thiên văn và cột obelisk để đo bóng nắng trong năm. " * 20,
    )
    bi = BookIndex(metadata=meta, chapters=[ch_fm, ch_b], chunks=[ck_fm, ck_b])
    bm25 = VietnameseBM25Index.build(bi.chunks)
    client = BiblioStubClient()
    qs = QuerySummarizer(client, BookSumV3Config())  # type: ignore[arg-type]
    res = qs.summarize(bi, bm25, query="Tên sách, tác giả và nhà xuất bản là gì?")
    assert res.status_code == "OK"
    assert "Nguyễn An" in client.seen_synth_src
    assert "=== NGUỒN [S1] ===" in client.seen_synth_src
    assert "Không" in client.seen_synth_req
    assert "[S1]" not in res.summary
    assert "[Bản quyền]" in res.summary or "[Chương 1]" in res.summary


def test_intro_separates_book_title_from_preface_writer() -> None:
    meta = BookMetadata(
        book_id="simple",
        title="Tại Sao Cần Đơn Giản",
        content_sha256="d" * 64,
        page_count=40,
        total_words=5000,
        est_tokens=6750,
        genre="non_fiction",
        structure_type="chaptered",
    )
    ch_fm = IndexedChapter(chapter_id=1, title="Lời nói đầu", section_role="front_matter", page_start=1, page_end=2, word_count=120)
    ch_b = IndexedChapter(chapter_id=2, title="Chương 1", section_role="body", page_start=3, page_end=40, word_count=4880)
    ck_fm = IndexedChunk(
        chunk_id="c1_k0", chapter_id=1, chapter_title="Lời nói đầu", section_role="front_matter",
        chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=1, page_end=2, word_count=120,
        text="Tôi rất vinh dự giới thiệu cuốn sách này. Ký tên: Tiến sĩ Low Guat Tin.",
    )
    ck_b = IndexedChunk(
        chunk_id="c2_k0", chapter_id=2, chapter_title="Chương 1", section_role="body",
        chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=3, page_end=40, word_count=4880,
        text="Sống đơn giản giúp tập trung vào điều thực sự quan trọng trong công việc và gia đình. " * 20,
    )
    bi = BookIndex(metadata=meta, chapters=[ch_fm, ch_b], chunks=[ck_fm, ck_b])
    intro = IntroSummarizer(None, BookSumV3Config())  # type: ignore[arg-type]
    sliced, _, _ = intro._slice_for_intro(bi)
    assert "[Tên sách: Tại Sao Cần Đơn Giản]" in sliced
    assert "KHÁC tác giả chính" in sliced
    req = intro._build_request("non_fiction", 200)
    assert "hook" in req.lower()
    assert "liệt kê tuần tự" in req.lower()
    req_fic = intro._build_request("fiction", 200)
    assert "nhất quán 1 đại từ" in req_fic.lower()


def test_aspect_verify_prompt_matches_slot_syntax_and_build_manifest_sync() -> None:
    from benchmarks.safe_baselines.build_manifest import infer_book_genre
    from src.indexing.indexer import _infer_genre

    seen_verify_sys: list[str] = []

    class VerifyCaptureClient:
        def summarize_think(self, texts: list[str], request: str = "", **kwargs: Any) -> dict[str, Any]:
            return {
                "summary": "Tư duy gắn với tính cách và kỷ luật bản thân theo tác giả [S1]. Hạnh phúc đến từ sự tự chủ nội tâm [S2].",
                "artifacts": [],
                "truncated": False,
            }

        def generate_structured(self, sys_p: str, user_p: str, **kwargs: Any) -> dict[str, Any]:
            seen_verify_sys.append(sys_p)
            marker = "[BẢN TỔNG HỢP]\n"
            return {"text": user_p.split(marker, 1)[1] if marker in user_p else ""}

        def map_parallel(self, fn: Any, items: list[Any]) -> list[Any]:
            return [fn(x) for x in items]

    txt = (
        "CHƯƠNG 1: TƯ DUY\n" + ("Tư duy gắn với tính cách và kỷ luật bản thân. " * 25)
        + "\n\nCHƯƠNG 2: TỰ CHỦ\n" + ("Hạnh phúc đến từ sự tự chủ nội tâm vững vàng. " * 25)
    )
    bi = BookIndexer().index_text(txt, book_id="t", title="Thử nghiệm")
    bm25 = VietnameseBM25Index.build(bi.chunks)
    AspectSummarizer(VerifyCaptureClient(), BookSumV3Config()).summarize(  # type: ignore[arg-type]
        bi, bm25, custom_aspects=["Tư duy và tự chủ"]
    )
    assert seen_verify_sys and "=== NGUỒN [Sk] ===" in seen_verify_sys[0]
    assert "[S1]" in seen_verify_sys[0]

    # Genre classifier parity between manifest builder and BookIndexer
    sample = "Cuốn sách này phân tích cách viết và đọc tiểu thuyết dành cho tác giả trẻ."
    assert infer_book_genre(sample, "viet-va-doc-tieu-thuyet") == _infer_genre(sample, "viet-va-doc-tieu-thuyet")
    assert infer_book_genre(sample, "viet-va-doc-tieu-thuyet") == "non_fiction"
