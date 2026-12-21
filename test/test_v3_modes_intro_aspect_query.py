"""Offline unit & integration tests for Modes 1 (`intro`), 3 (`aspect`), 4 (`query`), and full `run_eval`."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from src.core.config import BookSumV3Config
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.indexer import BookIndexer
from src.indexing.store import BookIndexStore
from src.modes.aspect import AspectSummarizer
from src.modes.intro import IntroSummarizer
from src.modes.query import ABSTENTION_MESSAGE, QuerySummarizer
from src.pipeline import summarize_book_v3

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESS_DIR = REPO_ROOT / "benchmarks" / "safe_baselines"
SUMM_INFER_DIR = REPO_ROOT / "baselines" / "summ_infer"
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))
if str(SUMM_INFER_DIR) not in sys.path:
    sys.path.insert(0, str(SUMM_INFER_DIR))

import export_judge_bundle  # noqa: E402
import luna_judge  # noqa: E402
import run_eval  # noqa: E402
from summ_agent.length_control import compliance, parse_length_request  # noqa: E402
from summ_agent.persona import unsupported_items  # noqa: E402
from summ_agent.verify import degenerate  # noqa: E402

THINK_UTILS = {
    "compliance": compliance,
    "parse_length_request": parse_length_request,
    "unsupported_items": unsupported_items,
    "degenerate": degenerate,
}


def _make_mystery_novel() -> str:
    chapters = []
    for c in range(1, 11):
        if c == 1:
            txt = (
                "— Nàng bước vào biệt thự cổ giữa đêm mưa bão. Thám tử Minh nhìn quanh căn phòng khóa kín.\n"
                "Nhân vật chính đối mặt với vụ mất tích bí ẩn ngay đêm đầu tiên. " * 12
            )
        elif c == 10:
            txt = (
                "— Sự thật phơi bày! SECRET_KILLER_CH10 chính là quản gia Hoàng đã ra tay sát hại ông chủ vì bức di chúc.\n"
                "Cái kết khép lại khi thủ phạm bị bắt giữ trước bình minh. " * 12
            )
        else:
            txt = (
                f"— Manh mối mới xuất hiện tại Chương {c} khiến cuộc điều tra thêm rối ren.\n"
                "Những cuộc thẩm vấn căng thẳng hé lộ nhiều động cơ phức tạp trong gia tộc. " * 12
            )
        chapters.append(f"Chương {c}: Hồi {c}\n{txt}")
    return "\n\n".join(chapters)


def _make_nonfiction_book() -> str:
    chaps = [
        ("Chương 1: Tư duy nền tảng", "Tư duy quản trị rủi ro tài chính cá nhân bắt đầu từ kỷ luật dòng tiền và ngân sách dài hạn. "),
        ("Chương 2: Quy trình đầu tư", "Quy trình phân bổ danh mục gồm các bước xác định mục tiêu, đa dạng hóa tài sản và tái cân bằng định kỳ. "),
        ("Chương 3: Sai lầm cần tránh", "Sai lầm lớn nhất là đòn bẩy quá mức và tâm lý FOMO chạy theo biến động thị trường ngắn hạn. "),
        ("Chương 4: Bài học thực tế", "Nghiên cứu tình huống doanh nghiệp XYZ phục hồi nhờ tái cấu trúc dòng tiền và kiểm soát rủi ro. "),
    ]
    return "\n\n".join(f"{t}\n" + (b * 10) for t, b in chaps)


def test_mode1_fiction_data_dieting_and_spoiler_rewriter(tmp_path: Path) -> None:
    generator_prompts: list[str] = []
    audit_calls = {"n": 0}

    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][-1]["content"]
        if "kiểm duyệt chống lộ kết" in sys_txt:
            audit_calls["n"] += 1
            if audit_calls["n"] == 1:
                return {"choices": [{"message": {"content": "HAS_SPOILER: YES\nNhắc tới cái kết cuối."}, "finish_reason": "stop"}]}
            return {"choices": [{"message": {"content": "HAS_SPOILER: NO\nChỉ giới thiệu bối cảnh mở đầu."}, "finish_reason": "stop"}]}

        generator_prompts.append(usr_txt)
        blurb = (
            "Tiểu thuyết trinh thám đưa độc giả theo chân thám tử Minh giữa đêm mưa bão tại một biệt thự cổ đầy bí ẩn. "
            "Ngay đêm đầu tiên, một vụ mất tích kỳ lạ kéo hàng loạt thành viên gia tộc vào vòng nghi vấn và xung đột căng thẳng. "
            "Ai là kẻ đứng sau màn kịch hoàn hảo và động cơ thực sự ẩn sau bức màn bí mật ấy là gì? "
            + " ".join(
                f"Chi tiết {i} xoay quanh {'bức thư cũ' if i % 3 == 0 else ('căn phòng kín' if i % 3 == 1 else 'chiếc chìa khóa đồng')} gây tò mò lớn."
                for i in range(1, 13)
            )
            + " Dành cho người yêu thích trinh thám cổ điển và đấu trí tâm lý. "
            + "Không dành cho độc giả chỉ muốn đọc tản văn nhẹ nhàng."
        )
        return {
            "choices": [{"message": {"content": f"<think>\nVăn phong: sach\nĐộ dài: 200 từ\nCâu trích: d0_s0\n</think>\n{blurb}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 120, "total_tokens": 320},
        }

    cfg = BookSumV3Config(index_cache_dir=tmp_path / "cache")
    client = DualProtocolVLLMClient(cfg, transport=transport)
    store = BookIndexStore(cfg.index_cache_dir)
    bidx, _, _ = store.load_or_build(_make_mystery_novel(), book_id="mystery", is_raw_text=True)
    assert bidx.metadata.genre == "fiction"

    res = IntroSummarizer(client, cfg, store=store).summarize(
        bidx,
        target_words=210,
        spoiler_keywords=["SECRET_KILLER_CH10", "quản gia Hoàng"],
    )
    assert res.status_code == "OK"
    # Secret ending marker must NEVER reach any generator prompt (physical Data-Dieting proof)
    assert all("SECRET_KILLER_CH10" not in p for p in generator_prompts)
    assert all("quản gia Hoàng" not in p for p in generator_prompts)
    # Binary Spoiler Audit fired YES -> automatic stricter 15% rewrite + post-rewrite re-audit (v3.7)
    assert audit_calls["n"] == 2
    assert res.metadata["spoiler_rewritten"] is True
    assert res.metadata["has_audience_for"] is True and res.metadata["has_audience_not_for"] is True
    assert res.verification["passed"] is True


def test_mode3_aspect_auto_custom_and_citation_grounding(tmp_path: Path) -> None:
    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][-1]["content"]
        if "rút trích ĐÚNG 4 đến 6 trụ cột" in sys_txt:
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "1. Tư duy & Kỷ luật Tài chính\n"
                                "2. Quy trình Phân bổ Danh mục\n"
                                "3. Sai lầm Đòn bẩy & Tâm lý\n"
                                "4. Bài học Tái cấu trúc Thực tế\n"
                            )
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"total_tokens": 80},
            }
        # Deliberately inject one phantom citation [Chương 99] + valid [Chương 1] & [Chương 2] to test Grounding Gate
        ans = (
            "Tổng hợp khía cạnh từ nhiều phần cho thấy kỷ luật ngân sách [Chương 1] gắn liền quy trình tái cân bằng [Chương 2], "
            "cùng một nhận định ảo không tồn tại [Chương 99]."
        )
        return {
            "choices": [{"message": {"content": f"<think>\nVăn phong: sach\nĐộ dài: 150 từ\nCâu trích: d0_s0\n</think>\n{ans}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 60, "total_tokens": 210},
        }

    cfg = BookSumV3Config(max_concurrency=4, index_cache_dir=tmp_path / "cache")
    client = DualProtocolVLLMClient(cfg, transport=transport)
    res_auto = summarize_book_v3(_make_nonfiction_book(), mode="aspect_auto", config=cfg, client=client, is_raw_text=True, book_id="nf_book")
    assert res_auto.status_code == "OK"
    assert res_auto.mode == "aspect_auto"
    assert 4 <= len(res_auto.metadata["aspects"]) <= 6
    # Phantom [Chương 99] must have been stripped by Citation Grounding Gate
    assert "Chương 99" not in res_auto.summary
    assert res_auto.metadata["phantom_citations_removed"] >= 1

    res_custom = summarize_book_v3(
        _make_nonfiction_book(),
        mode="aspect_custom",
        custom_aspects=["Kỷ luật dòng tiền", "Sai lầm đòn bẩy"],
        config=cfg,
        client=client,
        is_raw_text=True,
        book_id="nf_book",
    )
    assert res_custom.mode == "aspect_custom"
    assert "## Kỷ luật dòng tiền" in res_custom.summary and "## Sai lầm đòn bẩy" in res_custom.summary
    assert res_custom.index_cache_hit is True


def test_mode4_query_hybrid_abstention_and_agentic(tmp_path: Path) -> None:
    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][-1]["content"]

        # Query expansion
        if "tối đa 3 cụm từ khóa" in sys_txt:
            if "Kubernetes" in usr_txt:
                return {"choices": [{"message": {"content": "Kubernetes\nDevOps CI CD"}, "finish_reason": "stop"}]}
            return {"choices": [{"message": {"content": "kỷ luật dòng tiền\nđòn bẩy\nFOMO"}, "finish_reason": "stop"}]}

        # Relevance scorer
        if "Chấm điểm 0-3" in sys_txt:
            if "UNANSWERABLE_TRAP" in usr_txt or "Kubernetes" in usr_txt:
                return {"choices": [{"message": {"content": "SCORE: 0\nKhông liên quan."}, "finish_reason": "stop"}]}
            return {"choices": [{"message": {"content": "SCORE: 3\nTrả lời trực tiếp trọng tâm câu hỏi."}, "finish_reason": "stop"}]}

        # Agentic loop mock (only on agent_server)
        if payload.get("tools"):
            n_msgs = len(payload["messages"])
            if n_msgs == 2:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [{"id": "c1", "function": {"name": "search", "arguments": json.dumps({"query": "đòn bẩy"})}}],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            if n_msgs == 4:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [{"id": "c2", "function": {"name": "mark_evidence", "arguments": json.dumps({"sentence_ids": "d0_s0"})}}],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                }
            return {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c3",
                                    "function": {
                                        "name": "submit_summary",
                                        "arguments": json.dumps({"summary": "Sách cảnh báo tránh đòn bẩy quá mức và FOMO [Chương 3]."}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            }

        # Think synthesis
        ans = "Các sai lầm cần tránh gồm sử dụng đòn bẩy quá mức và tâm lý FOMO [Chương 3], đồng thời cần kỷ luật ngân sách [Chương 1]."
        return {
            "choices": [{"message": {"content": f"<think>\nVăn phong: sach\nĐộ dài: 120 từ\nCâu trích: d0_s0\n</think>\n{ans}"}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 120},
        }

    cfg = BookSumV3Config(agent_server=None, index_cache_dir=tmp_path / "cache")
    client = DualProtocolVLLMClient(cfg, transport=transport)
    store = BookIndexStore(cfg.index_cache_dir)
    bidx, bm25, hit = store.load_or_build(_make_nonfiction_book(), book_id="nf_q", is_raw_text=True)

    q_engine = QuerySummarizer(client, cfg, store=store)
    # 1. Answerable cross-chapter query via HybridThink
    res_ok = q_engine.summarize(bidx, bm25, query="Những sai lầm nào về đòn bẩy và kỷ luật được nêu?", index_cache_hit=hit)
    assert res_ok.status_code == "OK" and res_ok.route == "hybrid_think_mode4"
    assert "[Chương 3]" in res_ok.summary and res_ok.citations

    # 2. Unanswerable (0 BM25 hit) -> early Abstention Gate
    res_abs1 = q_engine.summarize(bidx, bm25, query="Cách cấu hình Kubernetes và Docker ra sao?")
    assert res_abs1.status_code == "INSUFFICIENT_EVIDENCE"
    assert res_abs1.summary == ABSTENTION_MESSAGE

    # 3. Unanswerable (keyword hit on relevance=0 trap) -> post-scorer Abstention Gate
    res_abs2 = q_engine.summarize(bidx, bm25, query="UNANSWERABLE_TRAP chiến lược đầu tư bitcoin?")
    assert res_abs2.status_code == "INSUFFICIENT_EVIDENCE"

    # 4. Agentic Mode 4 engine
    cfg_ag = BookSumV3Config(agent_server="http://mock-agent:8181", agent_model="summ-8b-agent", index_cache_dir=tmp_path / "cache")
    res_ag = QuerySummarizer(DualProtocolVLLMClient(cfg_ag, transport=transport), cfg_ag, store=store).summarize(
        bidx,
        bm25,
        query="Sai lầm đòn bẩy tài chính?",
        use_agent=True,
    )
    assert res_ag.status_code == "OK" and res_ag.route == "agentic_mode4"
    assert "[Chương 3]" in res_ag.summary


def test_run_eval_booksum_v3_all_6_modes_and_mock_judge(tmp_path: Path) -> None:
    def transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "kiểm tra xem phần kết luận" in sys_txt:
            return {"choices": [{"message": {"content": "SUPPORTED\nĐúng."}, "finish_reason": "stop"}]}
        if "kiểm duyệt chống lộ kết" in sys_txt:
            return {"choices": [{"message": {"content": "HAS_SPOILER: NO\nAn toàn."}, "finish_reason": "stop"}]}
        if "rút trích ĐÚNG 4 đến 6 trụ cột" in sys_txt:
            return {"choices": [{"message": {"content": "1. Tư duy\n2. Quy trình\n3. Rủi ro\n4. Thực hành"}, "finish_reason": "stop"}]}
        if "tối đa 3 cụm từ khóa" in sys_txt:
            return {"choices": [{"message": {"content": "nguyên tắc\nđòn bẩy"}, "finish_reason": "stop"}]}
        if "Chấm điểm 0-3" in sys_txt:
            return {"choices": [{"message": {"content": "SCORE: 2\nCó liên quan."}, "finish_reason": "stop"}]}
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "<think>\nVăn phong: sach\nĐộ dài: 180 từ\nCâu trích: d0_s0\n</think>\n"
                            "Tóm tắt chuẩn cho [Chương 1] và [Chương 2]. Dành cho người học, không dành cho trẻ nhỏ."
                        )
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
        }

    out_dir = tmp_path / "full_v3_eval"
    books_dir = out_dir / "artifacts" / "books"
    books_dir.mkdir(parents=True)
    text = _make_nonfiction_book()
    (books_dir / "nf1.json").write_text(
        json.dumps(
            {
                "book_id": "nf1",
                "book_name": "nf1.txt",
                "split": "SAFE",
                "bucket": "4K-16K",
                "genre": "non_fiction",
                "in_words": len(text.split()),
                "est_tokens": int(len(text.split()) * 1.35),
                "has_chapters": True,
                "toc_headings": [{"index": i, "title": f"Chương {i}"} for i in range(1, 5)],
                "head_excerpt": text[:400],
                "mid_excerpt": text[200:600],
                "tail_excerpt": text[-400:],
                "ending_excerpt": text[-300:],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    modes = ["generic_seq", "sequential", "intro", "aspect_auto", "aspect_custom", "query"]
    tasks = [
        {
            "split": "SAFE",
            "mode": m,
            "book_id": "nf1",
            "book_name": "nf1.txt",
            "book_sha256": "deadbeef",
            "bucket": "4K-16K",
            "genre": "non_fiction",
            "page_count": None,
            "in_words": len(text.split()),
            "est_tokens": int(len(text.split()) * 1.35),
            "toc_headings": [{"index": i, "title": f"Chương {i}"} for i in range(1, 5)],
            "text": text,
            "request_text": "Tóm tắt",
            "target_words": 200,
            "probe_id": "q1" if m == "query" else "",
            "probe_meta": (
                {"question": "Sách nói gì về sai lầm đòn bẩy?", "answerable": True}
                if m == "query"
                else ({"custom_aspects": ["Kỷ luật", "Sai lầm"]} if m == "aspect_custom" else {})
            ),
        }
        for m in modes
    ]

    results_path = out_dir / "results.jsonl"
    written: list[dict[str, Any]] = []
    recs = run_eval.run_booksum_v3(
        tasks=tasks,
        server="http://mock:8180",
        model="summ-8b",
        max_tokens=1024,
        temperature=0.0,
        enable_thinking=True,
        timeout=60,
        max_concurrency=4,
        out_dir=out_dir,
        think_utils=THINK_UTILS,
        done_keys=set(),
        record_writer=written.append,
        transport=transport,
    )
    assert len(recs) == 6
    assert all(r["status"] == "ok" for r in recs)
    results_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")

    bdir = export_judge_bundle.export_bundle(out_dir, seed=42, make_tar=False)
    assert (bdir / "judge_tasks.jsonl").exists()
    luna_judge.run_luna_judge(out_dir, "http://unused", "unused", "gpt-6-luna", 2, 10, False, True)
    assert (out_dir / "summary_report.md").exists()
