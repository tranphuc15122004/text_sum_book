"""Unit and regression tests for BookSum v3.9 (8B-First Production Excellence)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.config import BookSumV3Config
from src.core.verifier import verify_and_reanchor_citations
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.bm25 import VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.vietnamese import normalize_vietnamese_text
from src.modes.aspect import AspectSummarizer
from src.modes.query import QuerySummarizer
from src.modes.sequential import SequentialSummarizer


def _build_bm25(bi):
    return VietnameseBM25Index.build(bi.chunks)


def _mock_transport(fn):
    def _wrap(payload: dict[str, Any], url: str) -> dict[str, Any]:
        txt = fn(payload, url)
        return {
            "choices": [{"message": {"role": "assistant", "content": txt}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": len(txt.split()), "total_tokens": 120 + len(txt.split())},
        }

    return _wrap


def test_normalize_repairs_glued_vi_words_and_preserves_camelcase() -> None:
    raw = "như bước trênVị Khách Phòng 44. RICH DEVOSLời cảm ơn\nTôi dùng iPhone, YouTube và SaigonBooks mỗi ngày."
    out = normalize_vietnamese_text(raw)
    assert "trên Vị Khách" in out
    assert "DEVOS\nLời cảm ơn" in out
    assert "iPhone" in out
    assert "YouTube" in out
    assert "SaigonBooks" in out


def test_indexer_rejects_prose_matter_heading_and_partitions_single_nl_flat() -> None:
    para = " ".join(["Nội dung phân tích kinh doanh chiến lược lãnh đạo và giao tiếp rất thực tiễn."] * 40)
    lines = [f"Đoạn {i}: {para}" for i in range(1, 20)]
    text = "Lời cảm ơn gửi đến Jay và Rich vì nỗ lực chấn hưng thành phố\n" + "\n".join(lines)
    bi = BookIndexer(chunk_max_words=1200).index_text(text, book_id="single-nl-book")
    assert all("gửi đến jay" not in c.title.lower() for c in bi.chapters)
    assert len(bi.body_chapters) >= 2
    assert bi.metadata.structure_type == "flat"
    pos_labels = {bi.chunk_position_label(c) for c in bi.body_chunks}
    assert pos_labels == {"Đầu sách", "Giữa sách", "Cuối sách"}


def test_indexer_anthology_and_meta_literary_genre() -> None:
    catalog = "Mục lục\n" + "\n".join(f"Bài {i}: THANG THUỐC {i} (TO {i})" for i in range(1, 40))
    bi_cat = BookIndexer().index_text(catalog, book_id="206-bai-thuoc-nhat-ban")
    assert bi_cat.metadata.genre == "anthology"
    assert bi_cat.metadata.is_thin_or_toc_only is True

    crit = "Tiểu thuyết cần bố cục chặt chẽ. " * 120 + "Nghệ thuật viết và đọc tiểu thuyết đòi hỏi tư duy phân tích."
    bi_lit = BookIndexer().index_text(crit, book_id="viet-va-doc-tieu-thuyet")
    assert bi_lit.metadata.genre == "non_fiction"


def test_chunk_position_label_handles_front_matter_offset() -> None:
    parts = [
        "Mục lục",
        "Lời nói đầu\n" + "Giới thiệu chung. " * 40,
        "Lời giới thiệu\n" + "Đôi lời người dịch. " * 40,
        "Lời tựa\n" + "Bối cảnh xuất bản. " * 40,
        "PHẦN MỘT\n" + "\n\n".join(
            f"Đoạn số {i}: phân tích chi tiết nguyên lý đông phương và dinh dưỡng thực dưỡng cân bằng cơ thể." * 18
            for i in range(1, 16)
        ),
    ]
    bi = BookIndexer(chunk_max_words=900).index_text("\n\n".join(parts), book_id="front-matter-heavy")
    labels = [bi.chunk_position_label(c) for c in bi.body_chunks]
    assert "Đầu sách" in labels
    assert "Cuối sách" in labels
    assert len(set(labels)) >= 2


def test_verify_and_reanchor_citations_fixes_wrong_chapter_and_adds_inline() -> None:
    ev_map = {
        "Chương 2": "Jennifer phụ trách dự án Simpson với thời hạn báo cáo rõ ràng vào sáng thứ hai hàng tuần.",
        "Chương 6": "Lễ vinh danh Jay và Rich vì đóng góp chấn hưng thành phố Grand Rapids diễn ra năm 2006.",
    }
    raw = (
        "Sự kiện vinh danh Jay và Rich nhằm chấn hưng thành phố Grand Rapids được nhắc rất rõ [Chương 2]. "
        "Trong khi đó dự án Simpson do Jennifer phụ trách có thời hạn báo cáo hàng tuần."
    )
    fixed, stats = verify_and_reanchor_citations(raw, ev_map, allowed_tags=["Chương 2", "Chương 6"])
    assert "[Chương 6]" in fixed
    assert "dự án Simpson do Jennifer phụ trách có thời hạn báo cáo hàng tuần [Chương 2]." in fixed
    assert stats["reanchored"] >= 1
    assert stats["added_inline"] >= 1
    assert "*Nguồn đối chiếu:" not in fixed


def test_mode2_toc_only_and_flat_no_fake_part_headings() -> None:
    toc_text = "Mục lục\n" + "\n".join(f"Bài {i}: CÔNG THỨC SỐ {i} (FORMULA {i})" for i in range(1, 35))
    bi_toc = BookIndexer().index_text(toc_text, book_id="catalog-test")
    cfg = BookSumV3Config(max_model_len=16384, verify_conclusion=False, decider_mode="off")
    client = DualProtocolVLLMClient(
        cfg,
        transport=_mock_transport(
            lambda p, u: "## Phần 1\nVăn bản nguồn chỉ là danh mục ngắn gồm các công thức đánh số từ 1 đến 34 theo thứ tự bảng chữ cái."
        ),
    )
    res = SequentialSummarizer(client, cfg).summarize(bi_toc)
    assert res.route == "toc_only_single_shot"
    assert "## Phần 1" not in res.summary


def test_mode2_l3_polish_heading_guard_falls_back_when_headings_dropped() -> None:
    chaps = [
        f"Chương {i}: Chủ đề {i}\n" + f"Nội dung chi tiết của chương {i} nói về nguyên tắc quản trị hiệu quả và đo lường mục tiêu. " * 25
        for i in range(1, 6)
    ]
    bi = BookIndexer(chunk_max_words=1200).index_text("\n\n".join(chaps), book_id="chap-guard")
    cfg = BookSumV3Config(max_model_len=16384, fast_path_max_tokens=100, verify_conclusion=False, decider_mode="off", mode2_enable_l3_polish=True)

    def _fn(payload, url):
        usr = payload["messages"][-1]["content"]
        if "Hiệu đính và tổng hợp bản nháp" in usr:
            return "Bản viết lại nhưng làm mất hết toàn bộ tiêu đề chương gốc nên phải bị từ chối fallback."
        return "Tóm tắt chương với đầy đủ thông tin cốt lõi, lập luận rõ ràng và dẫn chứng cụ thể cho người đọc."

    client = DualProtocolVLLMClient(cfg, transport=_mock_transport(_fn))
    res = SequentialSummarizer(client, cfg).summarize(bi)
    assert "## Chương 1" in res.summary
    assert "## Chương 5" in res.summary


def test_mode3_aspect_diversity_and_inline_reanchor() -> None:
    chaps = [
        f"Chương {i}: Chủ đề {i}\n" + f"Từ khóa đặc trưng chương {i} là alpha{i} beta{i} gamma{i} phân tích sâu về chiến lược quản lý. " * 30
        for i in range(1, 9)
    ]
    bi = BookIndexer(chunk_max_words=1000).index_text("\n\n".join(chaps), book_id="diversity-book")
    bm25 = _build_bm25(bi)
    cfg = BookSumV3Config(max_model_len=16384, decider_mode="off")
    client = DualProtocolVLLMClient(
        cfg,
        transport=_mock_transport(
            lambda p, u: "Phân tích chiến lược quản lý kết nối các khái niệm alpha1 beta1 gamma1 cùng với alpha2 beta2 gamma2 rất rõ nét."
        ),
    )
    res = AspectSummarizer(client, cfg).summarize(
        bi,
        bm25,
        custom_aspects=["alpha1 beta1", "alpha4 beta4", "alpha8 beta8"],
    )
    assert res.status_code == "OK"
    assert len(res.citations) == 3
    all_sets = [frozenset(c["evidence_chunk_ids"]) for c in res.citations]
    assert len(set(all_sets)) >= 2


def test_mode4_chapter_booster_and_concise_reanchor() -> None:
    chaps = [
        f"Chương {i}: Nội dung {i}\n" + f"Sự kiện quan trọng ở chương {i} là kế hoạch SaoMai{i} triển khai tại Đà Nẵng năm 202{i}. " * 15
        for i in range(1, 6)
    ]
    bi = BookIndexer(chunk_max_words=900).index_text("\n\n".join(chaps), book_id="booster-book")
    bm25 = _build_bm25(bi)
    cfg = BookSumV3Config(max_model_len=16384, decider_mode="off")

    def _fn(payload, url):
        sys_txt = payload["messages"][0]["content"]
        if "từ khóa tìm kiếm" in sys_txt:
            return "SaoMai4 Đà Nẵng"
        if "Chấm điểm" in sys_txt:
            return "1: 3\n2: 1\n3: 0\n4: 0"
        if "VERDICT" in sys_txt:
            return "Bằng chứng nhắc trực tiếp kế hoạch SaoMai4.\nVERDICT: SUPPORTED"
        return "Kế hoạch SaoMai4 được triển khai tại Đà Nẵng năm 2024 theo đúng trích đoạn gốc."

    client = DualProtocolVLLMClient(cfg, transport=_mock_transport(_fn))
    res = QuerySummarizer(client, cfg).summarize(
        bi,
        bm25,
        query="Trong Chương 4, kế hoạch nào được triển khai?",
    )
    assert res.status_code == "OK"
    assert "[Chương 4]" in res.summary
    assert res.target_words <= 160


def test_normalize_splits_allcaps_glued_and_wrapped_chapters() -> None:
    raw = 'Lời nói đầu."CHƯƠNG\n1:\nTƯ DUY\nNội dung một."CHƯƠNG\n2:\nHOÀN CẢNH\nNội dung hai. Phần lớn mọi người đều biết chương trình này.'
    norm = normalize_vietnamese_text(raw)
    assert "\nCHƯƠNG 1:" in norm
    assert "\nCHƯƠNG 2:" in norm
    assert "\nPhần lớn" not in norm
    assert "\nchương trình" not in norm


def test_mode4_includes_front_matter_and_boosts_rare_year_and_name() -> None:
    text = (
        "Lời nói đầu\n"
        "Vào năm 2006, nhân dịp sinh nhật lần thứ 80 của mình, tác giả ví vận tốc cuộc đời chỉ như mười giây.\n\n"
        + "\n\n".join(
            f"Chương {i}: Chủ đề {i}\n" + ("Tư duy tích cực, lòng tin tưởng và khích lệ đội ngũ bán hàng mỗi ngày. " * 25)
            for i in range(1, 5)
        )
        + "\n\nChương 5: Hồi kết\nTrần Kỳ Anh giới thiệu ba cựu thần nhà Lê ở căn cứ bí mật."
    )
    bi = BookIndexer(chunk_max_words=900).index_text(text, book_id="fm-boost-book")
    bm25 = _build_bm25(bi)
    cfg = BookSumV3Config(max_model_len=16384, decider_mode="off")
    q = QuerySummarizer(DualProtocolVLLMClient(cfg, transport=_mock_transport(lambda p, u: "sinhnhat 2006")), cfg)
    cands_yr = q._retrieve_candidates("Vào năm 2006, sinh nhật lần thứ 80 được mô tả ra sao?", bi, bm25, [], top_k=6)
    assert any("2006" in c.text for c in cands_yr[:2])
    cands_nm = q._retrieve_candidates("Ai là người giới thiệu các cựu thần?", bi, bm25, [], top_k=6)
    assert any("Trần Kỳ Anh" in c.text for c in cands_nm[:2])


def test_mode3_self_audit_corrects_claim() -> None:
    chaps = [
        f"Chương {i}: Chủ đề {i}\n" + f"Nội dung chương {i} nêu rõ vai trò của nhân vật alpha{i} và sự kiện beta{i}. " * 20
        for i in range(1, 4)
    ]
    bi = BookIndexer(chunk_max_words=900).index_text("\n\n".join(chaps), book_id="audit-m3")
    bm25 = _build_bm25(bi)
    cfg = BookSumV3Config(max_model_len=16384, decider_mode="off")
    seen_verify = {"hit": False}

    def _fn(payload, url):
        sys_txt = payload["messages"][0]["content"]
        if "biên tập viên kiểm chứng sự thật" in sys_txt:
            seen_verify["hit"] = True
            return "Bản hiệu đính giữ đúng vai trò alpha1 và sự kiện beta1 [Chương 1] cùng alpha2 và beta2 [Chương 2]."
        return "Bản nháp có chi tiết sai về nhân vật alpha1 beta1 [Chương 1] và alpha2 beta2 [Chương 2]."

    res = AspectSummarizer(DualProtocolVLLMClient(cfg, transport=_mock_transport(_fn)), cfg).summarize(
        bi, bm25, custom_aspects=["Vai trò alpha1 và beta1"]
    )
    assert seen_verify["hit"] is True
    assert "Bản hiệu đính" in res.summary


def test_indexer_attaches_subtitle_to_bare_chapter_heading() -> None:
    raw = (
        "CHƯƠNG 1:\nTƯ DUY TÍCH CỰC\n"
        + ("Nội dung chương một bàn về sức mạnh của suy nghĩ tích cực trong đời sống. " * 20)
        + "\n\nCHƯƠNG 2:\nTƯ DUY VÀ MỤC ĐÍCH\n"
        + ("Nội dung chương hai phân tích mối liên hệ giữa tư duy và mục đích sống. " * 20)
    )
    bi = BookIndexer(chunk_max_words=900).index_text(raw, book_id="subtitle-test")
    titles = [c.title for c in bi.body_chapters]
    assert any("CHƯƠNG 1: TƯ DUY TÍCH CỰC" in t for t in titles), titles
    assert any("CHƯƠNG 2: TƯ DUY VÀ MỤC ĐÍCH" in t for t in titles), titles


def test_mode4_flat_front_matter_tag_is_dau_sach() -> None:
    from src.indexing.models import IndexedChunk
    from src.modes.query import _chunk_citation_tag

    ch = IndexedChunk(
        chunk_id="c0",
        chapter_id=0,
        chapter_title="Lời nói đầu",
        section_role="front_matter",
        page_start=1,
        page_end=2,
        text="Lời mở đầu tác giả.",
        word_count=5,
        chunk_index_in_chapter=0,
        total_chunks_in_chapter=1,
    )
    assert _chunk_citation_tag(ch, include_pages=False, is_flat=True) == "Đầu sách"
    assert _chunk_citation_tag(ch, include_pages=False, is_flat=False) == "Lời nói đầu"


def test_mode4_chapter_title_booster_and_broad_synthesis_rescue() -> None:
    chaps = [
        "CHƯƠNG 1:\nKHỞI ĐẦU HÀNH TRÌNH\n" + ("Nội dung chung về kỷ luật cá nhân và thói quen hằng ngày. " * 18),
        "CHƯƠNG 2:\nBÀI HỌC GIAO TIẾP\n" + ("Nội dung chung về lắng nghe và phản hồi trong đội nhóm. " * 18),
        "CHƯƠNG 3:\nQUẢN TRỊ RỦI RO\n" + ("Nội dung chung về lập kế hoạch dự phòng cho tổ chức. " * 18),
        "CHƯƠNG 4:\nTƯ DUY VÀ MỤC ĐÍCH\n" + ("Nội dung bàn về định hướng cá nhân dài hạn và tập trung. " * 18),
    ]
    bi = BookIndexer(chunk_max_words=900).index_text("\n\n".join(chaps), book_id="title-boost-book")
    bm25 = _build_bm25(bi)
    cfg = BookSumV3Config(max_model_len=16384, decider_mode="off")
    q_only = QuerySummarizer(DualProtocolVLLMClient(cfg, transport=_mock_transport(lambda p, u: "tư duy mục đích")), cfg)
    cands = q_only._retrieve_candidates("Sách trình bày mối liên hệ tư duy và mục đích ra sao?", bi, bm25, [], top_k=6)
    assert any("MỤC ĐÍCH" in c.chapter_title for c in cands[:2]), [c.chapter_title for c in cands]

    seen_synth = {"hit": False}

    def _fn(payload, url):
        sys_txt = payload["messages"][0]["content"]
        if "từ khóa tìm kiếm" in sys_txt:
            return "động cơ trở ngại"
        if "Chấm điểm" in sys_txt:
            return "1: 0\n2: 0\n3: 0\n4: 0"
        if "VERDICT" in sys_txt:
            return "Bằng chứng hỗ trợ rõ ý tổng hợp.\nVERDICT: SUPPORTED"
        seen_synth["hit"] = True
        return "Tổng hợp động cơ và trở ngại dựa trên các phần đầu đến cuối sách [Chương 1]."

    res = QuerySummarizer(DualProtocolVLLMClient(cfg, transport=_mock_transport(_fn)), cfg).summarize(
        bi, bm25, query="Tổng hợp động cơ và trở ngại xuyên suốt cuốn sách?"
    )
    assert seen_synth["hit"] is True
    assert res.status_code == "OK"


