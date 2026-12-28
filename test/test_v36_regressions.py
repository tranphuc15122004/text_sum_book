"""Regression test suite for BookSum v3.6 (Bugs A–E proven from `booksum_eval_v35` traces)."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.think_protocol import find_artifacts, strip_artifacts
from src.core.verifier import VerificationResult, call_with_retry, detect_boilerplate, is_degenerate
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.bm25 import HybridRetriever, VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.store import BookIndexStore
from src.indexing.vietnamese import normalize_vietnamese_text
from src.modes.aspect import AspectSummarizer
from src.modes.intro import IntroSummarizer
from src.modes.query import QuerySummarizer
from src.modes.sequential import SequentialSummarizer


def _start_mock_decider(prob: float) -> tuple[HTTPServer, str]:
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            answers = {qid: {"noul": prob} for qid in (body.get("questions") or {})}
            raw = json.dumps({"answers": answers}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format: str, *args: Any) -> None:
            return

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def _make_distinct_prose(prefix: str, n_sents: int) -> str:
    topics = (
        "kế hoạch tài chính dài hạn", "quyết định nhân sự khó khăn", "chiến lược mở rộng thị trường",
        "cảm xúc sâu lắng của nhân vật", "bối cảnh làng quê yên bình", "biến cố lớn tại hội nghị",
        "mối quan hệ gia đình gắn bó", "bài học thất bại đầu đời", "phương pháp học tập chủ động",
        "tư duy phản biện độc lập", "giá trị lịch sử trường tồn", "nhịp sống đô thị hối hả",
    )
    verbs = ("khám phá", "phân tích", "chứng minh", "thay đổi", "mở rộng", "đối chiếu", "khắc họa", "giải mã")
    endings = ("trong bối cảnh mới.", "sau nhiều thử thách.", "qua góc nhìn tác giả.", "tại chương đầu tiên.", "một cách rõ nét.", "bằng dẫn chứng cụ thể.")
    return " ".join(
        f"{prefix} #{i} {verbs[i % len(verbs)]} {topics[(i * 3) % len(topics)]} {endings[i % len(endings)]}"
        for i in range(1, n_sents + 1)
    )


def test_indexer_promotes_body_when_front_matter_swallows_book() -> None:
    """Bug A regression: book with only `Lời nói đầu` and no `Chương N` must never have 0 body chapters."""
    text = (
        "Lời nói đầu\n"
        + _make_distinct_prose("Khởi đầu cuốn sách tuổi trẻ", 40)
        + "\n\n"
        + _make_distinct_prose("Phần tiếp theo bàn về động lực học tập và tài chính cá nhân", 50)
    )
    bidx = BookIndexer(chunk_max_words=400).index_text(text, book_id="tuoi-tre-flat")
    assert len(bidx.body_chapters) >= 1
    assert len(bidx.body_chunks) >= 1


def test_indexer_collapses_nonconsecutive_duplicate_toc() -> None:
    """Bug D regression (`mot-nua-hon-toi`): `Chương 1, 3, 5` preview before `Chương 1..5` body."""
    body_c = lambda i: f"Chương {i}: Tiêu đề {i}\n" + _make_distinct_prose(f"Nội dung thật chương {i}", 18)
    toc = "Chương 1: Tiêu đề 1\nChương 3: Tiêu đề 3\nChương 5: Tiêu đề 5\n\n"
    full = toc + "\n\n".join(body_c(i) for i in range(1, 6))
    bidx = BookIndexer().index_text(full, book_id="mot-nua-dup-toc")
    body_titles = [c.title for c in bidx.body_chapters]
    assert len(body_titles) == 5
    assert body_titles[0].startswith("Chương 1")


def test_vietnamese_normalizer_and_boilerplate_strip_ebook_watermarks() -> None:
    raw = "Trong Con Cá Mắc Cạn www.dtv-ebook.com kể về người lính.\nNguồn: https://sachvui.com/abc\nNội dung chính."
    cleaned = normalize_vietnamese_text(raw)
    assert "dtv-ebook" not in cleaned.lower()
    assert "sachvui" not in cleaned.lower()
    assert "Con Cá Mắc Cạn" in cleaned
    assert detect_boilerplate("Tải ebook tại www.dtv-ebook.com ngay")


def test_think_protocol_strips_paraphrased_unclosed_preamble() -> None:
    """Bug C regression (`lam-dieu-quan-trong`): strip paraphrased preamble injected under heading."""
    leaked = (
        "## Phần mở đầu\n"
        "Đây là văn phong được yêu cầu (tóm tắt sách (kiểu bộ Book)). Cần thể hiện: Kể lại nội dung.\n"
        "Độ dài: 357-483 từ\n"
        "Câu trích: d\n\n"
        "## PHẦN 1 - OKR\n"
        "Nội dung chính về phương pháp thiết lập mục tiêu OKR trong tổ chức."
    )
    assert "plan_preamble" in find_artifacts(leaked)
    cleaned = strip_artifacts(leaked)
    assert "Đây là văn phong được yêu cầu" not in cleaned
    assert "Độ dài: 357-483" not in cleaned
    assert "PHẦN 1 - OKR" in cleaned


def test_call_with_retry_keeps_highest_ranked_attempt() -> None:
    """Bug C regression (`ngay-ca-buffett`): never overwrite a clean attempt 1 with degenerate attempt 2."""
    good_text = _make_distinct_prose("Tóm tắt chương", 12)
    bad_text = ("Câu lặp vô nghĩa xuất hiện liên tục trong đoạn này. " * 25).strip()
    assert is_degenerate(bad_text) is True

    seq = [
        {"summary": good_text, "artifacts": [], "truncated": True},
        {"summary": bad_text, "artifacts": [], "truncated": False},
    ]
    idx = {"i": 0}

    def gen(temp: float, mtoks: int) -> dict[str, Any]:
        out = seq[idx["i"]]
        idx["i"] += 1
        return out

    from src.core.verifier import verify_summary

    best_res, best_ver = call_with_retry(
        gen,
        lambda r: verify_summary(r["summary"], good_text, truncated=r["truncated"], artifacts=r["artifacts"]),
        max_attempts=2,
    )
    assert best_res["summary"] == good_text
    assert "not_degenerate" not in best_ver.failed_checks


def test_mode2_single_chapter_multi_chunk_not_capped_at_420w(tmp_path: Path) -> None:
    """Bug B regression (`trong-lai-ngan-xua`): 1-chapter multi-chunk book must NOT be crushed to 420w."""
    asked_lengths: list[str] = []
    call_idx = {"n": 0}
    _topics = [
        "khởi đầu hành trình", "tranh luận tại hội nghị", "bước ngoặt kinh doanh", "xây dựng văn hóa",
        "thử thách tài chính", "mở rộng thị trường", "khủng hoảng nội bộ", "cải tổ quy trình",
        "phát triển đội ngũ", "chiến lược hợp tác", "ứng dụng công nghệ", "đánh giá rủi ro",
        "kết quả đột phá", "bài học lãnh đạo", "tầm nhìn tương lai", "tổng kết chặng đường",
    ]

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        call_idx["n"] += 1
        cid = call_idx["n"]
        usr = payload["messages"][-1]["content"]
        for ln in usr.splitlines():
            if ln.startswith("Độ dài yêu cầu:") or "khoảng " in ln:
                asked_lengths.append(ln)
                break
        topic = _topics[(cid - 1) % len(_topics)]
        # Return distinct ~280-word prose per call so grouped `## Phần 1..K` exceeds 1000 words comfortably
        body = _make_distinct_prose(f"Chặng {cid} ({topic}): tình tiết độc lập thứ", 16)
        return {
            "choices": [{"message": {"content": f"<think>\nVăn phong: sach\nĐộ dài: 280 từ\nCâu trích: d0_s0\n</think>\n{body}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 400, "completion_tokens": 280, "total_tokens": 680},
        }

    cfg = BookSumV3Config(fast_path_max_tokens=100, chunk_max_words=400, index_cache_dir=tmp_path / "idx", verify_conclusion=False)
    client = DualProtocolVLLMClient(cfg, transport=transport)
    store = BookIndexStore(cfg.index_cache_dir)

    # Single chapter with ~3000 words -> >6 chunks at chunk_max_words=400
    long_flat = "Chương 1: Toàn bộ câu chuyện\n" + _make_distinct_prose("Mạch truyện chính diễn ra xuyên suốt", 180)
    bidx, _, _ = store.load_or_build(
        long_flat,
        book_id="single_ch_long",
        indexer=BookIndexer(chunk_max_words=cfg.chunk_max_words),
        is_raw_text=True,
    )
    assert len(bidx.body_chapters) == 1
    assert len(bidx.chunks_for_chapter(bidx.body_chapters[0].chapter_id)) >= 5

    res = SequentialSummarizer(client, cfg, store=store).summarize(bidx, target_words=2150)
    assert res.route == "chapter_aware_pyramid"
    assert len(res.summary.split()) >= 900
    assert "## Phần 1" in res.summary
    assert all("mode2_l1_ch1_reduce" not in (c.get("stage") or "") for c in res.call_logs)


def test_mode2_fast_path_falls_back_to_pyramid_on_degenerate(tmp_path: Path) -> None:
    """Bug C regression: if fast_path returns degenerate text after retry, fall back to pyramid."""
    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        usr = payload["messages"][-1]["content"]
        if "Trình bày ĐẦY ĐỦ TẤT CẢ" in usr:
            txt = "Câu này lặp đi lặp lại hoàn toàn giống nhau mãi mãi. " * 25
        else:
            txt = _make_distinct_prose("Bản tóm tắt sạch của chương", 8)
        return {
            "choices": [{"message": {"content": f"<think>\nVăn phong: sach\nĐộ dài: 200 từ\nCâu trích: d0_s0\n</think>\n{txt}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 120, "total_tokens": 320},
        }

    cfg = BookSumV3Config(fast_path_max_tokens=15_000, index_cache_dir=tmp_path / "idx", verify_conclusion=False)
    client = DualProtocolVLLMClient(cfg, transport=transport)
    store = BookIndexStore(cfg.index_cache_dir)
    book = (
        "Chương 1: Mở đầu\n" + _make_distinct_prose("Chương một", 20)
        + "\n\nChương 2: Phát triển\n" + _make_distinct_prose("Chương hai", 20)
    )
    bidx, _, _ = store.load_or_build(book, book_id="fp_fallback", is_raw_text=True)
    res = SequentialSummarizer(client, cfg, store=store).summarize(bidx, target_words=300)
    assert res.route == "chapter_aware_pyramid"
    assert not is_degenerate(res.summary)


def test_mode2_selective_decider_only_on_32k_plus(tmp_path: Path) -> None:
    """Decider must NOT run below 32K tokens, and runs once on >=32K books."""
    srv, d_url = _start_mock_decider(0.95)
    try:
        decider = BookSumDecider(url=d_url, timeout=5.0)

        def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
            txt = _make_distinct_prose("Tóm tắt trung thực từ nguồn sách gốc", 10)
            return {
                "choices": [{"message": {"content": f"<think>\nVăn phong: sach\nĐộ dài: 200 từ\nCâu trích: d0_s0\n</think>\n{txt}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300},
            }

        cfg = BookSumV3Config(
            fast_path_max_tokens=15_000,
            decider_mode2_min_tokens=32_000,
            index_cache_dir=tmp_path / "idx",
            verify_conclusion=False,
        )
        client = DualProtocolVLLMClient(cfg, transport=transport)
        store = BookIndexStore(cfg.index_cache_dir)
        short_book = "Chương 1: A\n" + _make_distinct_prose("Ngắn", 12) + "\n\nChương 2: B\n" + _make_distinct_prose("Ngắn hai", 12)
        bidx, _, _ = store.load_or_build(short_book, book_id="short_dec", is_raw_text=True)
        SequentialSummarizer(client, cfg, store=store, decider=decider).summarize(bidx, target_words=250)
        assert decider.stats["calls"] == 0

        # Simulate >=32K metadata
        bidx.metadata.est_tokens = 40_000
        res_big = SequentialSummarizer(client, cfg, store=store, decider=decider).summarize(bidx, target_words=250)
        assert decider.stats["calls"] >= 1
        assert "decider" in res_big.metadata
    finally:
        srv.shutdown()
        srv.server_close()


def test_mode1_rejects_short_rewrite_and_placeholder_audience(tmp_path: Path) -> None:
    """Bug D regression (`XaXomMui`): reject tiny rewrite & `Phù hợp với...` placeholder."""
    calls = {"rewrite": 0}

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "kiểm duyệt chống lộ kết" in sys_txt:
            return {"choices": [{"message": {"content": "HAS_SPOILER: YES\nLộ kết."}, "finish_reason": "stop"}]}
        if "định vị độc giả" in sys_txt:
            return {
                "choices": [{
                    "message": {
                        "content": "**Dành cho ai:** Phù hợp với...\n**Không dành cho ai:** Không phù hợp với..."
                    },
                    "finish_reason": "stop",
                }]
            }
        if calls["rewrite"] == 0:
            calls["rewrite"] += 1
            body = _make_distinct_prose("Nàng tiểu thuyết gia bước vào biệt thự cổ giữa đêm mưa", 10)
            return {
                "choices": [{"message": {"content": f"<think>\nVăn phong: sach\nĐộ dài: 200 từ\nCâu trích: d0_s0\n</think>\n{body}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 150, "completion_tokens": 150, "total_tokens": 300},
            }
        return {
            "choices": [{"message": {"content": "<think>\nVăn phong: sach\nĐộ dài: 200 từ\nCâu trích: d0_s0\n</think>\nNgoại ôm nó thả xuống bãi bùn chơi thỏa thích."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 20, "total_tokens": 170},
        }

    cfg = BookSumV3Config(index_cache_dir=tmp_path / "idx")
    client = DualProtocolVLLMClient(cfg, transport=transport)
    store = BookIndexStore(cfg.index_cache_dir)
    fic = "Chương 1: Khởi đầu\n" + _make_distinct_prose("Nàng bước vào căn nhà tối cùng chàng thám tử", 40)
    bidx, _, _ = store.load_or_build(
        fic,
        book_id="xaxom_reg",
        indexer=BookIndexer(chunk_max_words=cfg.chunk_max_words),
        is_raw_text=True,
    )

    res = IntroSummarizer(client, cfg, store=store).summarize(bidx, target_words=200, spoiler_keywords=["ông", "cho"])
    assert len(res.summary.split()) >= 100
    assert "Phù hợp với..." not in res.summary
    assert res.metadata["has_audience_for"] is True and res.metadata["has_audience_not_for"] is True


def test_mode3_flat_book_avoids_phantom_chapters_and_character_themes(tmp_path: Path) -> None:
    """Bug E regression (`quy-trong-thanh-xuan`): flat book must not cite fake `[Chương 3..9]` or bare names."""
    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "rút trích ĐÚNG 4 đến 6 trụ cột" in sys_txt:
            return {
                "choices": [{
                    "message": {
                        "content": "1. Trương Tiêu Tiêu\n2. Lý Du Ngọc\n3. Tình yêu tuổi học trò và áp lực thi cử"
                    },
                    "finish_reason": "stop",
                }]
            }
        body = (
            "Tiểu thuyết khắc họa tâm lý nhân vật và áp lực học tập xuyên suốt câu chuyện. "
            "Từ đầu tới cuối truyện, mâu thuẫn nội tâm dần bộc lộ rõ nét [Chương 4]."
        )
        return {
            "choices": [{"message": {"content": f"<think>\nVăn phong: sach\nĐộ dài: 160 từ\nCâu trích: d0_s0\n</think>\n{body}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 90, "total_tokens": 240},
        }

    cfg = BookSumV3Config(chunk_max_words=400, index_cache_dir=tmp_path / "idx")
    client = DualProtocolVLLMClient(cfg, transport=transport)
    store = BookIndexStore(cfg.index_cache_dir)
    flat_novel = _make_distinct_prose("Nàng tiểu thuyết Trương Tiêu Tiêu học bài và trò chuyện cùng cô bạn thân", 180)
    bidx, bm25, _ = store.load_or_build(flat_novel, book_id="quy-flat", is_raw_text=True)
    assert bidx.metadata.structure_type == "flat"

    res = AspectSummarizer(client, cfg, store=store).summarize(bidx, bm25)
    assert "Trương Tiêu Tiêu" not in res.metadata["aspects"]
    assert "Lý Du Ngọc" not in res.metadata["aspects"]
    assert "Tình yêu tuổi học trò và áp lực thi cử" in res.metadata["aspects"]
    assert "[Chương 4]" not in res.summary
    assert "[Đầu sách]" in res.summary or "[Giữa sách]" in res.summary or "[Cuối sách]" in res.summary


def test_mode4_entity_guard_rel_cap_fallback_and_decider(tmp_path: Path) -> None:
    """Mode 4: entity trap abstains in 0 calls, rel calls capped at 8, Decider rejects unsupported claims."""
    rel_stages: list[str] = []

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "từ khóa tìm kiếm" in sys_txt:
            return {"choices": [{"message": {"content": "quản trị mục tiêu\nhiệu suất đội nhóm"}, "finish_reason": "stop"}]}
        if "Chấm điểm 0-3" in sys_txt:
            rel_stages.append("rel")
            return {"choices": [{"message": {"content": "SCORE: 3"}, "finish_reason": "stop"}]}
        if "kiểm duyệt viên chống bịa đặt" in sys_txt:
            return {"choices": [{"message": {"content": "KHÔNG CÓ\nINSUFFICIENT_EVIDENCE"}, "finish_reason": "stop"}]}
        return {
            "choices": [{
                "message": {
                    "content": "<think>\nVăn phong: sach\nĐộ dài: 120 từ\nCâu trích: d0_s0\n</think>\n"
                    "Tác giả nêu rõ nguyên tắc quản trị mục tiêu giúp đội nhóm cải thiện hiệu suất [Chương 1]."
                },
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 120, "completion_tokens": 60, "total_tokens": 180},
        }

    cfg = BookSumV3Config(mode4_rel_top_k=8, index_cache_dir=tmp_path / "idx")
    client = DualProtocolVLLMClient(cfg, transport=transport)
    store = BookIndexStore(cfg.index_cache_dir)
    book = "\n\n".join(
        f"Chương {i}: Quản trị {i}\nTác giả bàn về quản trị mục tiêu và hiệu suất đội nhóm trong doanh nghiệp phần {i}."
        for i in range(1, 14)
    )
    bidx, bm25, _ = store.load_or_build(book, book_id="q_book", is_raw_text=True)

    # 1. Distinctive foreign trap entity absent from book -> instant entity_abstain (0 LLM calls)
    r_ent = QuerySummarizer(client, cfg, store=store).summarize(
        bidx, bm25, query="Cuốn sách nói gì về phát biểu của Steven Ballmer tại hội nghị?"
    )
    assert r_ent.status_code == "INSUFFICIENT_EVIDENCE"
    assert r_ent.route == "entity_abstain"
    assert r_ent.metadata["n_llm_calls"] == 0

    # 2. Relevance scoring capped at mode4_rel_top_k = 8 (not 16!)
    rel_stages.clear()
    srv, d_url = _start_mock_decider(0.20)
    try:
        dec = BookSumDecider(url=d_url, timeout=5.0)
        r_dec = QuerySummarizer(client, cfg, store=store, decider=dec).summarize(
            bidx, bm25, query="Quản trị mục tiêu giúp hiệu suất đội nhóm như thế nào?"
        )
        assert len(rel_stages) <= 8
        assert r_dec.status_code == "INSUFFICIENT_EVIDENCE"
        assert r_dec.route == "decider_abstain"
    finally:
        srv.shutdown()
        srv.server_close()


def test_hybrid_retriever_rrf_retrieves_zero_lexical_overlap() -> None:
    """RRF dense scorer retrieves a semantic chunk even when BM25 has zero lexical overlap."""
    chunks = BookIndexer().index_text(
        "Chương 1: Táo và cam\nVườn cây ăn quả có nhiều táo đỏ và cam ngọt.\n\n"
        "Chương 2: Vũ trụ\nCác thiên hà xoay quanh hố đen siêu khối lượng.",
        book_id="rrf_test",
    ).chunks
    bm25 = VietnameseBM25Index.build(chunks)
    # Dense scorer rewards only the astrophysics chunk even though query has zero lexical overlap
    ret = HybridRetriever(
        bm25,
        chunks,
        dense_scorer=lambda q, texts: [0.95 if "hố đen" in t else 0.01 for t in texts],
    )
    hits = ret.retrieve("vật lý thiên văn", top_k=2, allowed_roles={"body"})
    assert hits and "hố đen" in hits[0][0].text
