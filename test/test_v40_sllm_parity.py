"""Unit and regression tests for BookSum v4.0 (SLLM Parity Architecture)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from src.api.worker import BookSumAPIService
from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.runtime_factory import build_dense_scorer
from src.core.think_protocol import build_think_messages_with_docs, detokenize
from src.core.verifier import extract_verbatim_anchors, verify_and_reanchor_citations
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.bm25 import HybridRetriever, VietnameseBM25Index
from src.indexing.indexer import BookIndexer
from src.indexing.models import BookIndex, BookMetadata, IndexedChapter, IndexedChunk
from src.modes.aspect import AspectSummarizer
from src.modes.query import QuerySummarizer
from src.modes.sequential import SequentialSummarizer


def test_bge_window_maxsim_finds_needle_at_end(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify dense scorer splits long chunks into overlapping windows and uses MaxSim (no 80% blind spot)."""
    import types

    seen_batches: list[list[str]] = []

    class FakeTensor:
        def __init__(self, data: list[list[float]]) -> None:
            self.data = data

        @property
        def shape(self) -> tuple[int, int]:
            return (len(self.data), len(self.data[0]) if self.data else 0)

        @property
        def ndim(self) -> int:
            return 2

        def float(self) -> "FakeTensor":
            return self

        def cpu(self) -> "FakeTensor":
            return self

        def detach(self) -> "FakeTensor":
            return self

        def to(self, *args: Any, **kwargs: Any) -> "FakeTensor":
            return self

        def clone(self) -> "FakeTensor":
            return FakeTensor([list(r) for r in self.data])

        def __getitem__(self, idx: int) -> "FakeTensor":
            return FakeTensor([self.data[idx]])

        @property
        def T(self) -> "FakeTensor":
            cols = len(self.data[0]) if self.data else 0
            return FakeTensor([[self.data[r][c] for r in range(len(self.data))] for c in range(cols)])

        def squeeze(self, dim: int = -1) -> "FakeTensor":
            return FakeTensor([[r[0] for r in self.data]])

        def tolist(self) -> Any:
            return self.data[0] if len(self.data) == 1 else self.data

        def item(self) -> float:
            return float(self.data[0][0])

    class FakeOut:
        def __init__(self, vecs: list[list[float]]) -> None:
            self.last_hidden_state = [[v] for v in vecs]

    class FakeBatch:
        def __init__(self, texts: list[str]) -> None:
            self.texts = texts

        def to(self, device: str) -> "FakeBatch":
            return self

    class FakeTok:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> "FakeTok":
            return cls()

        def __call__(self, batch: list[str], **kw: Any) -> FakeBatch:
            seen_batches.append(list(batch))
            return FakeBatch(batch)

    class FakeModel:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> "FakeModel":
            return cls()

        def to(self, device: str) -> "FakeModel":
            return self

        def eval(self) -> "FakeModel":
            return self

        def __call__(self, inputs_or_batch: Any = None, **kw: Any) -> Any:
            # Handle `model(**inputs)` where FakeBatch has no mapping
            return None

    class FakeTorchModule(types.SimpleNamespace):
        float16 = "fp16"

        @staticmethod
        def cuda_is_available() -> bool:
            return False

    # Rather than mocking deep torch internals, verify `_split_dense_windows` via HybridRetriever/build_dense_scorer
    # by injecting a tiny fake torch+transformers pair supporting dict-unpacking.
    class MapBatch(dict):
        def to(self, device: str) -> "MapBatch":
            return self

    class FakeTok2:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> "FakeTok2":
            return cls()

        def __call__(self, batch: list[str], **kw: Any) -> MapBatch:
            seen_batches.append(list(batch))
            return MapBatch(texts=batch)

    class FakeModel2:
        @classmethod
        def from_pretrained(cls, *a: Any, **kw: Any) -> "FakeModel2":
            return cls()

        def to(self, device: str) -> "FakeModel2":
            return self

        def eval(self) -> "FakeModel2":
            return self

        def __call__(self, texts: list[str]) -> Any:
            # Encode `[1.0, 0.0]` when needle token appears in window, else `[0.0, 1.0]`
            vecs = [[1.0, 0.0] if "kim_chi_nam_hiem" in t else [0.0, 1.0] for t in texts]

            class _HS:
                def __getitem__(self, sl: Any) -> list[list[float]]:
                    return vecs

            return types.SimpleNamespace(last_hidden_state=_HS())

    class _NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *a: Any) -> None:
            return None

    class _Row(list):
        def clone(self) -> "_Row":
            return _Row(self)

    class _Mat:
        def __init__(self, rows: list[list[float]]) -> None:
            self.rows = rows

        @property
        def shape(self) -> tuple[int, int]:
            return (len(self.rows), len(self.rows[0]) if self.rows else 0)

        @property
        def ndim(self) -> int:
            return 2

        def detach(self) -> "_Mat":
            return self

        def to(self, *a: Any, **kw: Any) -> "_Mat":
            return self

        def float(self) -> "_Mat":
            return self

        def cpu(self) -> "_Mat":
            return self

        def __getitem__(self, idx: int) -> _Row:
            return _Row(self.rows[idx])

        @property
        def T(self) -> "_Mat":
            cols = len(self.rows[0]) if self.rows else 0
            return _Mat([[self.rows[r][c] for r in range(len(self.rows))] for c in range(cols)])

        def squeeze(self, dim: int = -1) -> "_Mat":
            return _Mat([[r[0] for r in self.rows]])

        def tolist(self) -> list[Any]:
            return self.rows[0] if len(self.rows) == 1 else self.rows

        def item(self) -> float:
            return float(self.rows[0][0])

    fake_torch = types.SimpleNamespace(
        float16="fp16",
        cuda=types.SimpleNamespace(is_available=lambda: False),
        no_grad=lambda: _NoGrad(),
        nn=types.SimpleNamespace(
            functional=types.SimpleNamespace(normalize=lambda vecs, p=2, dim=1: _Mat(vecs))
        ),
        cat=lambda mats, dim=0: _Mat([r for m in mats for r in m.rows]),
        stack=lambda rows, dim=0: _Mat([list(r) for r in rows]),
        empty=lambda shape, dtype=None: _Mat([]),
        matmul=lambda a, b: _Mat(
            [[sum(a.rows[i][k] * b.rows[k][j] for k in range(len(b.rows))) for j in range(len(b.rows[0]))] for i in range(len(a.rows))]
        ),
    )
    fake_tf = types.SimpleNamespace(AutoModel=FakeModel2, AutoTokenizer=FakeTok2)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    monkeypatch.setenv("BOOKSUM_BGE_DEVICE", "cpu")

    fake_bge = tmp_path / "bge-m3-v40-test"
    fake_bge.mkdir()
    scorer = build_dense_scorer(BookSumV3Config(bge_model_path=str(fake_bge)))
    assert scorer is not None
    assert callable(getattr(scorer, "embed", None))

    # Needle sits past char 6000 (completely invisible to v3.9's `t[:2000]` cap!)
    needle_doc = ("Câu mở đầu bình thường nói về thời tiết hôm nay. " * 140) + "Nội dung kim_chi_nam_hiem ở cuối đoạn."
    plain_doc = "Câu mở đầu bình thường nói về thời tiết hôm nay. " * 145
    scores = scorer("kim_chi_nam_hiem", [plain_doc, needle_doc])
    assert len(scores) == 2
    assert scores[1] > 0.99 and scores[0] < 0.01
    assert len(seen_batches) >= 2
    embs = scorer.embed(["một", "hai"])  # type: ignore[attr-defined]
    assert len(embs) == 2


def test_indexer_stable_offsets_and_monotonic_toc_recovery() -> None:
    """Verify TOC recovery splits flat book with tail TOC while leaving catalog-only books unsplit."""
    titles = [
        "Tôi đã sai",
        "Tôi xin lỗi",
        "Bạn có thể làm được",
        "Tôi tin ở bạn",
        "Tôi tự hào về bạn",
        "Cảm ơn",
    ]
    body_parts = ["Lời mở đầu ngắn về triết lý sống tích cực và giao tiếp hằng ngày trong gia đình và công việc. " * 12]
    for i, t in enumerate(titles, 1):
        body_parts.append(
            f'\n\n"{t}"\n'
            + (
                f"Đây là nội dung chi tiết thứ {i} giải thích ý nghĩa sâu sắc của thông điệp {t} trong cuộc sống thực tế và lãnh đạo đội ngũ. "
                * 45
            )
        )
    tail_toc = "\n\nSÁU CÂU NÓI MẪU\n" + " ".join(f'{i}. "{t}"' for i, t in enumerate(titles, 1))
    full_text = "".join(body_parts) + tail_toc

    indexer = BookIndexer(chunk_max_words=1000)
    bidx = indexer.index_text(full_text, book_id="toc_flat_demo", title="Sáu câu nói mẫu")
    assert bidx.metadata.structure_type == "chaptered"
    assert len(bidx.body_chapters) >= 4
    # Verify chunk offsets stay strictly monotonic and match page spans
    prev_start = -1
    for ck in bidx.chunks:
        assert ck.char_start >= prev_start
        assert ck.char_end >= ck.char_start
        prev_start = ck.char_start

    # Catalog-only book must NEVER be split into fake chapters
    catalog_txt = "Mục lục: 206 Bài thuốc Nhật Bản\n" + "\n".join(
        f"Bài {i}: PHƯƠNG THUỐC {i} (THANG {i})" for i in range(1, 207)
    )
    cat_idx = indexer.index_text(catalog_txt, book_id="206-bai-thuoc-test", title="206 Bài thuốc Nhật Bản")
    assert cat_idx.metadata.is_thin_or_toc_only is True
    assert cat_idx.metadata.structure_type == "flat"


def test_detokenize_vietnamese_quotes() -> None:
    out = detokenize('Ông ấy nói “ thành công ” và " kiên trì " là chìa khóa.')
    assert '“thành công”' in out
    assert '"kiên trì"' in out


def test_extract_verbatim_anchors_and_think_docs() -> None:
    src = (
        "Mở đầu cuốn sách giới thiệu bối cảnh lịch sử năm 1957 tại Michigan. "
        "Nguyên lý 1 là quan sát khuôn mặt theo cân bằng âm dương. "
        "Nguyên lý 2 là theo dõi nhịp sinh học và dinh dưỡng hàng ngày. "
        "Cuối cùng tác giả nhấn mạnh tinh thần trách nhiệm với cộng đồng."
    )
    msgs, spec, docs = build_think_messages_with_docs([src], request="khoảng 50 từ")
    assert docs and len(docs[0]["sentences"]) >= 3
    anchors = extract_verbatim_anchors(
        src,
        "Tác giả giới thiệu năm 1957 và hai nguyên lý.",
        cited_sents=[docs[0]["sentences"][0]["text"]],
        max_words=120,
    )
    joined = " ".join(anchors)
    assert "1957" in joined
    assert "Nguyên lý 1" in joined


def test_mode2_unchoked_tokens_extract_s_and_parallel_acts() -> None:
    """Verify Mode 2 uses up to 4096 max_tokens, attaches Extract-S anchors, and runs parallel acts on huge draft."""
    seen_max_tokens: list[int] = []
    seen_stages: list[str] = []

    def _transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        seen_max_tokens.append(int(payload["max_tokens"]))
        usr = payload["messages"][-1]["content"]
        # Emit structured think citing d0_s0 so Extract-S resolves verbatim sentences
        if "DẪN CHỨNG NGUYÊN VĂN" in usr:
            seen_stages.append("anchored_l3")
        elif "Chặng " in usr or "phần thứ " in usr:
            seen_stages.append("parallel_act")
        else:
            seen_stages.append("map")
        body = (
            "Nội dung chương phân tích nguyên lý số 1 từ năm 1985 về kỷ luật và mục tiêu rõ ràng. " * 25
        ).strip()
        raw = f"<think>\nVăn phong: sach\nĐộ dài: 300 từ\nCâu trích: d0_s0\n</think>\n{body}"
        return {"choices": [{"message": {"content": raw}, "finish_reason": "stop"}], "usage": {"total_tokens": 500}}

    chapters = []
    for i in range(1, 7):
        chapters.append(f"CHƯƠNG {i}: NGUYÊN LÝ {i}\n" + (f"Năm 198{i} tác giả trình bày nguyên lý {i} và bài học thực tiễn. " * 80))
    book_txt = "\n\n".join(chapters)
    cfg = BookSumV3Config(
        max_model_len=32000,
        fast_path_max_tokens=100,
        max_output_tokens=4096,
        verify_conclusion=False,
        decider_mode="off",
        mode2_enable_l3_polish=True,
        mode2_enable_extract_anchors=True,
    )
    bidx = BookIndexer(chunk_max_words=1000).index_text(book_txt, book_id="m2_v40_test", title="Sáu nguyên lý")
    res = SequentialSummarizer(DualProtocolVLLMClient(cfg, transport=_transport), cfg).summarize(bidx, target_words=1800)
    assert res.status_code == "OK"
    assert max(seen_max_tokens) > 2048  # L3 unchoked above old 2048 cap!
    assert min(seen_max_tokens) <= 1800  # Intermediate L1/L2 stays bounded!
    assert "anchored_l3" in seen_stages or "parallel_act" in seen_stages


def test_decider_flat_book_full_scope_and_nli_reanchor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Flat-book Decider must search all sections (never just last 12K chars), and NLI re-anchors to best tag."""
    d = BookSumDecider(url="http://127.0.0.1:8300")
    captured_sources: list[str] = []

    def _fake_ask_many(items: list[tuple[dict[str, Any], dict[str, Any]]]) -> list[dict[str, Any]]:
        out = []
        for state, _ in items:
            src_txt = " ".join(state.get("câu nguồn") or [])
            captured_sources.append(src_txt)
            # Return high p_true only when the matching source contains `1957` or `Amway`
            claim = state.get("câu tóm tắt", "")
            ok = ("1957" in claim and "1957" in src_txt) or ("Amway" in claim and "Amway" in src_txt)
            out.append({"faithful_sent": {"noul": 0.92 if ok else 0.15}})
        return out

    monkeypatch.setattr(d, "ask_many", _fake_ask_many)
    check = d.faithful_check_scoped(
        "Cầu treo Mackinac hoàn thành năm 1957 tại Michigan.",
        section_sources={
            1: "Phần đầu sách kể về cầu treo Mackinac hoàn thành năm 1957 nối liền hai bán đảo Michigan.",
            2: "Phần cuối sách bàn về đội bóng rổ Orlando Magic và gia đình.",
        },
        default_source="",
        threshold=0.5,
    )
    assert check is not None
    assert check["mean"] > 0.8
    assert any("1957" in s for s in captured_sources)

    # NLI citation re-anchoring switches wrong `[Cuối sách]` tag to `[Đầu sách]`
    fixed_txt, stats = d.reanchor_citations_nli(
        "Ông đồng sáng lập tập đoàn Amway từ tầng hầm [Cuối sách].",
        {
            "Đầu sách": "Rich DeVos đồng sáng lập tập đoàn Amway từ một kho hàng bé tí ở tầng hầm.",
            "Cuối sách": "Nội dung phần này chỉ nói về lịch sử hàng không châu Âu thế kỷ 19.",
        },
        threshold=0.5,
    )
    assert "[Đầu sách]" in fixed_txt
    assert stats["reanchored"] >= 1


def test_mode3_evidence_overlap_dedup_and_nli_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mode 3 deduplicates overlapping themes by evidence Jaccard and uses Decider NLI instead of self-audit."""
    bidx = BookIndex(
        metadata=BookMetadata(
            book_id="m3_v40",
            title="Test Book",
            content_sha256="abc123",
            page_count=6,
            total_words=400,
            est_tokens=540,
            genre="non_fiction",
            structure_type="chaptered",
            toc_count=3,
        ),
        chapters=[
            IndexedChapter(chapter_id=1, title="Chương 1: Kỷ luật", page_start=1, page_end=2, word_count=100, chunk_ids=["c1"]),
            IndexedChapter(chapter_id=2, title="Chương 2: Đổi mới", page_start=3, page_end=4, word_count=100, chunk_ids=["c2"]),
            IndexedChapter(chapter_id=3, title="Chương 3: Lãnh đạo", page_start=5, page_end=6, word_count=100, chunk_ids=["c3"]),
        ],
        chunks=[
            IndexedChunk(chunk_id="c1", chapter_id=1, chapter_title="Chương 1: Kỷ luật", chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=1, page_end=2, text="Kỷ luật cá nhân năm 2010 giúp đội ngũ duy trì thói quen làm việc ổn định."),
            IndexedChunk(chunk_id="c2", chapter_id=2, chapter_title="Chương 2: Đổi mới", chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=3, page_end=4, text="Đổi mới sáng tạo sản phẩm công nghệ AI tăng trưởng 45% doanh thu."),
            IndexedChunk(chunk_id="c3", chapter_id=3, chapter_title="Chương 3: Lãnh đạo", chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=5, page_end=6, text="Lãnh đạo phục vụ khuyến khích tin tưởng và phân quyền rõ ràng cho nhân viên."),
        ],
    )
    bm25 = VietnameseBM25Index.build(bidx.chunks)
    ret = HybridRetriever(bm25, bidx.chunks)
    cfg = BookSumV3Config(decider_url="http://127.0.0.1:8300", decider_mode="selective")
    decider = BookSumDecider(url="http://127.0.0.1:8300")
    monkeypatch.setattr(
        decider,
        "reanchor_citations_nli",
        lambda txt, ev, threshold=0.45, **_: (txt.replace("[Chương 2]", "[Chương 1]"), {"reanchored": 1, "checked": 1, "low_support": [], "cited_tags": ["Chương 1"]}),
    )
    stages: list[str] = []

    def _transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        usr = payload["messages"][-1]["content"]
        if "trụ cột kiến thức" in payload["messages"][0]["content"]:
            stages.append("themes")
            return {"choices": [{"message": {"content": "1. Kỷ luật cá nhân\n2. Kỷ luật đội ngũ cá nhân\n3. Đổi mới công nghệ AI\n4. Lãnh đạo phục vụ"}, "finish_reason": "stop"}]}
        if "biên tập viên kiểm chứng" in payload["messages"][0]["content"]:
            stages.append("self_audit")
        raw = "<think>\nVăn phong: sach\nĐộ dài: 100 từ\nCâu trích: d0_s0\n</think>\nKỷ luật cá nhân năm 2010 giúp duy trì thói quen làm việc ổn định [Chương 2]."
        return {"choices": [{"message": {"content": raw}, "finish_reason": "stop"}]}

    eng = AspectSummarizer(DualProtocolVLLMClient(cfg, transport=_transport), cfg, decider=decider)
    deduped = eng._dedup_themes_by_evidence(["Kỷ luật cá nhân", "Kỷ luật cá nhân đội ngũ", "Đổi mới công nghệ AI"], bidx, retriever=ret)
    assert len(deduped) == 2
    res = eng.summarize(bidx, bm25, custom_aspects=["Kỷ luật cá nhân"])
    assert res.status_code == "OK"
    assert "self_audit" not in stages  # Asymmetric NLI Decider replaced self-audit!


def test_mode4_conditional_2hop_and_api_version(tmp_path: Path) -> None:
    bidx = BookIndex(
        metadata=BookMetadata(
            book_id="m4_v40",
            title="Test History",
            content_sha256="def456",
            page_count=4,
            total_words=200,
            est_tokens=270,
            genre="non_fiction",
            structure_type="chaptered",
            toc_count=2,
        ),
        chapters=[
            IndexedChapter(chapter_id=1, title="Chương 1: Đông y", page_start=1, page_end=2, word_count=100, chunk_ids=["c1"]),
            IndexedChapter(chapter_id=2, title="Chương 2: Tây y", page_start=3, page_end=4, word_count=100, chunk_ids=["c2"]),
        ],
        chunks=[
            IndexedChunk(chunk_id="c1", chapter_id=1, chapter_title="Chương 1: Đông y", chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=1, page_end=2, text="Phương pháp Đông y quan sát sắc mặt và cân bằng âm dương để phòng bệnh."),
            IndexedChunk(chunk_id="c2", chapter_id=2, chapter_title="Chương 2: Tây y", chunk_index_in_chapter=0, total_chunks_in_chapter=1, page_start=3, page_end=4, text="Phương pháp Tây y sử dụng xét nghiệm hóa sinh và thiết bị chẩn đoán hình ảnh hiện đại."),
        ],
    )
    bm25 = VietnameseBM25Index.build(bidx.chunks)
    cfg = BookSumV3Config(index_cache_dir=tmp_path / "idx", decider_mode="off")

    def _transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_p = payload["messages"][0]["content"]
        if "chấm điểm" in sys_p.lower() or "mức độ liên quan" in sys_p.lower():
            return {"choices": [{"message": {"content": "1: SCORE: 3\n2: SCORE: 3"}, "finish_reason": "stop"}]}
        if "kiểm duyệt viên" in sys_p.lower():
            return {"choices": [{"message": {"content": "Khớp đầy đủ.\nVERDICT: SUPPORTED"}, "finish_reason": "stop"}]}
        raw = "<think>\nVăn phong: sach\nĐộ dài: 80 từ\nCâu trích: d0_s0\n</think>\nĐông y quan sát sắc mặt âm dương [Chương 1], trong khi Tây y dùng xét nghiệm hóa sinh [Chương 2]."
        return {"choices": [{"message": {"content": raw}, "finish_reason": "stop"}]}

    res = QuerySummarizer(DualProtocolVLLMClient(cfg, transport=_transport), cfg).summarize(
        bidx, bm25, query="So sánh phương pháp Đông y và phương pháp Tây y trong sách"
    )
    assert res.status_code == "OK"
    assert res.metadata["n_candidates"] >= 2

    svc = BookSumAPIService(cfg, db_path=tmp_path / "api.db", storage_dir=tmp_path / "uploads")
    try:
        assert svc.metrics_snapshot()["version"] == "4.0.0"
    finally:
        svc.close()


def test_verifier_reanchor_prefers_matching_year_and_entity() -> None:
    ev_map = {
        "Đầu sách": "Kỹ sư Mackinac khởi công cây cầu lịch sử vào năm 1957 nối hai bán đảo Michigan.",
        "Cuối sách": "Cuối đời tác giả kể chuyện về công ty gia đình và đội bóng rổ tại Florida.",
    }
    txt = "Cây cầu Mackinac hoàn thành năm 1957 nối hai bán đảo Michigan [Cuối sách]."
    fixed, stats = verify_and_reanchor_citations(txt, ev_map, allowed_tags=["Đầu sách", "Cuối sách"], min_inline_hits=2)
    assert "[Đầu sách]" in fixed
    assert stats["reanchored"] == 1


def test_toc_recovered_chapters_never_emit_off_by_one_chapter_11() -> None:
    """Round 1 regression: `ch 1 = Lời nói đầu` + `ch 2..11 = '1. ..' .. '10. ..'` MUST cite `[Chương 1]..[Chương 10]`."""
    from src.modes.query import _chunk_citation_tag
    from src.modes.aspect import _resolve_chunk_chap_num

    chapters = [IndexedChapter(chapter_id=1, title="Lời nói đầu", section_role="front_matter", page_start=1, page_end=2, chunk_ids=["c0"])]
    chunks = [IndexedChunk(chunk_id="c0", chapter_id=1, chapter_title="Lời nói đầu", chunk_index_in_chapter=0, total_chunks_in_chapter=1, section_role="front_matter", page_start=1, page_end=2, text="Lời nói đầu năm 2006.")]
    for i in range(1, 11):
        cid = i + 1
        title = f"{i}. Bài học số {i}"
        chapters.append(IndexedChapter(chapter_id=cid, title=title, section_role="body", page_start=i * 3, page_end=i * 3 + 2, chunk_ids=[f"c{i}"]))
        chunks.append(IndexedChunk(chunk_id=f"c{i}", chapter_id=cid, chapter_title=title, chunk_index_in_chapter=0, total_chunks_in_chapter=1, section_role="body", page_start=i * 3, page_end=i * 3 + 2, text=f"Nội dung bài học số {i}."))
    bidx = BookIndex(
        metadata=BookMetadata(
            book_id="ten_lessons",
            title="10 Bài học",
            content_sha256="sha10",
            page_count=32,
            total_words=1000,
            est_tokens=1350,
            genre="non_fiction",
            structure_type="chaptered",
            toc_count=10,
        ),
        chapters=chapters,
        chunks=chunks,
    )
    body_ord = {ch.chapter_id: i for i, ch in enumerate(bidx.body_chapters, 1)}
    last_chunk = chunks[-1]  # chapter_id=11, title='10. Bài học số 10'
    assert _resolve_chunk_chap_num(last_chunk, set(range(1, 11)), body_ord) == 10
    assert _chunk_citation_tag(last_chunk, include_pages=False, is_flat=False, total_chapters=10, book_index=bidx) == "Chương 10"
    assert _chunk_citation_tag(chunks[1], include_pages=False, is_flat=False, total_chapters=10, book_index=bidx) == "Chương 1"


def test_detokenize_preserves_space_after_straight_quote() -> None:
    s = 'Từ khi Trịnh Tùng "phù Lê" giành lại giang sơn và nói “ thành công ” là mục tiêu.'
    out = detokenize(s)
    assert '"phù Lê" giành lại' in out
    assert '"phù Lê"giành' not in out
    assert '“thành công”' in out


def test_parallel_acts_preserve_chapter_headings_and_hybrid_synth_routing() -> None:
    """Verify Plan-then-Parallel-Write falls back to raw act body if headings dropped, and synth_server routes L3 only."""
    routed: list[tuple[str, str]] = []

    def _transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        routed.append((url, payload["model"]))
        # Deliberately omit `## Chương` headings on `mode2_l3_act*` to trigger the preservation guard
        if "Chặng " in payload["messages"][-1]["content"]:
            return {"choices": [{"message": {"content": "Một đoạn văn gộp mất toàn bộ tiêu đề chương."}, "finish_reason": "stop"}]}
        return {"choices": [{"message": {"content": "<think>\nVăn phong: sach\nĐộ dài: 120 từ\nCâu trích: d0_s0\n</think>\nTóm tắt ngắn gọn của chương."}, "finish_reason": "stop"}]}

    cfg = BookSumV3Config(
        think_server="http://think-8b:8180",
        think_model="summ-8b",
        synth_server="http://synth-14b:8114",
        synth_model="summ-14b",
        max_model_len=8192,
        fast_path_max_tokens=100,
        max_output_tokens=4096,
        verify_conclusion=False,
        decider_mode="off",
        mode2_enable_l3_polish=True,
    )
    txt = "\n\n".join(f"CHƯƠNG {i}: CHỦ ĐỀ {i}\n" + (f"Nội dung quan trọng thứ {i} về tư duy và mục tiêu rõ ràng. " * 110) for i in range(1, 7))
    bidx = BookIndexer(chunk_max_words=1000).index_text(txt, book_id="act_guard", title="Test Act Guard")
    res = SequentialSummarizer(DualProtocolVLLMClient(cfg, transport=_transport), cfg).summarize(bidx, target_words=1600)
    assert res.status_code == "OK"
    assert "CHƯƠNG 1" in res.summary and "CHƯƠNG 6" in res.summary
    assert any("think-8b:8180" in u and m == "summ-8b" for u, m in routed)
    assert any("synth-14b:8114" in u and m == "summ-14b" for u, m in routed)


def test_detokenize_preserves_spaces_between_multiple_straight_quotes() -> None:
    s1 = 'Cha mẹ nên khuyến khích con cái nói "cảm ơn" để tạo môi trường tích cực và dùng câu "Tôi cần bạn" để truyền đạt.'
    assert detokenize(s1) == s1
    s2 = 'Họ nói " cảm ơn " để động viên và " Tôi cần bạn " để gắn kết.'
    out2 = detokenize(s2)
    assert '"cảm ơn" để động viên' in out2
    assert '"Tôi cần bạn" để gắn kết.' in out2


def test_verify_and_reanchor_cleans_nested_backticked_citations() -> None:
    ev_map = {
        "Chương 6": "Cha mẹ khuyến khích con cái nói cảm ơn để thể hiện sự trân trọng và tạo môi trường có giá trị.",
        "Chương 7": "Những người thành công thường hỗ trợ đồng nghiệp và sử dụng thông điệp kết nối.",
    }
    raw = "Việc này tạo môi trường giúp mọi người cảm thấy có giá trị. `[Chương 6 — 6 [Chương 6]."
    cleaned, _ = verify_and_reanchor_citations(raw, ev_map, allowed_tags=["Chương 6", "Chương 7"], min_inline_hits=2)
    assert "[Chương 6 — 6 [Chương 6]" not in cleaned
    assert "`" not in cleaned
    assert "[Chương 6]." in cleaned


def test_flat_book_parallel_acts_guard_against_collapse() -> None:
    def _transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        usr = payload["messages"][-1]["content"]
        if "Bạn đang viết phần thứ" in usr:
            return {"choices": [{"message": {"content": "Bản tóm tắt bị rút quá ngắn chỉ vài chữ."}, "finish_reason": "stop"}]}
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "<think>\nVăn phong: sach\nĐộ dài: 260 từ\nCâu trích: d0_s0\n</think>\n"
                            + " ".join(f"Câu ghi chú số {i} mô tả chi tiết sự kiện lịch sử và nhân vật chính." for i in range(1, 36))
                        )
                    },
                    "finish_reason": "stop",
                }
            ]
        }

    cfg = BookSumV3Config(
        max_model_len=8192,
        fast_path_max_tokens=100,
        max_output_tokens=4096,
        verify_conclusion=False,
        decider_mode="off",
        mode2_enable_l3_polish=True,
    )
    txt = " ".join(f"Đoạn văn lịch sử mô tả diễn biến trận đánh thứ {i} với nhiều nhân vật và mốc năm 18{i % 90:02d}." for i in range(1, 520))
    bidx = BookIndexer(chunk_max_words=1000).index_text(txt, book_id="flat_act_guard", title="Flat Act Guard")
    res = SequentialSummarizer(DualProtocolVLLMClient(cfg, transport=_transport), cfg).summarize(bidx, target_words=1500)
    assert res.status_code == "OK"
    assert len(res.summary.split()) >= 250
    assert "bị rút quá ngắn chỉ vài chữ" not in res.summary


def test_hybrid_b200_yaml_config_loads_cleanly() -> None:
    cfg = BookSumV3Config.from_yaml(Path("configs/b200_vllm_hybrid.yaml"))
    assert cfg.think_server == "http://localhost:8180"
    assert cfg.think_model == "summ-8b"
    assert cfg.synth_server == "http://localhost:8114"
    assert cfg.synth_model == "summ-14b"
    assert cfg.dense_mode == "rrf"
    assert cfg.max_output_tokens == 4096
    assert cfg.fast_path_max_tokens == 22000
    assert cfg.cache_version == "v4.4-hybrid"
    assert cfg.decider_cascade_direct_mode3 is True


def test_pairwise_frontier_hydrates_b200_results_and_filters_system(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("pairwise_frontier_eval", Path("scripts/pairwise_frontier_eval.py"))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    traces_dir = tmp_path / "artifacts" / "traces"
    traces_dir.mkdir(parents=True)
    uid_bs = "uid_bs_query"
    uid_other = "uid_other_query"
    (traces_dir / f"{uid_bs}.json").write_text(
        json.dumps(
            {
                "clean_summary": "Câu trả lời chính xác từ sách [Chương 1].",
                "book_name": "Sach Thu Nghiem",
                "request_text": "fallback req",
                "probe_meta": {
                    "question": "Luận điểm chính của Chương 1 là gì?",
                    "answerable": True,
                    "custom_aspects": ["Tư duy", "Hành động"],
                },
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (traces_dir / f"{uid_other}.json").write_text(
        json.dumps({"clean_summary": "Baseline output", "book_name": "Sach Thu Nghiem"}, ensure_ascii=False),
        encoding="utf-8",
    )
    rows = [
        {"sample_uid": uid_bs, "system": "booksum_v3:summ-8b", "book_id": "sach-1", "split": "SAFE", "mode": "query", "status": "ok"},
        {"sample_uid": uid_other, "system": "summ_infer:summ-8b", "book_id": "sach-1", "split": "SAFE", "mode": "query", "status": "ok"},
    ]
    all_systems = sorted({r["system"] for r in rows})
    matched = [r for r in rows if mod._matches_system(r, "booksum_v3", all_systems)]
    assert len(matched) == 1
    hyd = mod._hydrate_row(matched[0], tmp_path)
    assert hyd is not None
    assert hyd["summary"] == "Câu trả lời chính xác từ sách [Chương 1]."
    assert hyd["book_name"] == "Sach Thu Nghiem"
    assert hyd["custom_aspects"] == ["Tư duy", "Hành động"]
    assert hyd["query_text"] == "Luận điểm chính của Chương 1 là gì?"
    assert hyd["query_answerable"] is True
    assert hyd["out_words"] > 0


