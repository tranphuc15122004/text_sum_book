#!/usr/bin/env python3
"""Closed-loop T4 7B-4bit + real `gpt-6-luna` (Luna Judge v2) Release Gate evaluator for BookSum v3.9."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
BENCH_DIR = REPO_ROOT / "benchmarks" / "safe_baselines"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from metrics import (
    aggregate_report,
    build_book_profile,
    compute_text_metrics,
    make_sample_uid,
    write_markdown_report,
)
from src.core.config import BookSumV3Config
from src.core.runtime_factory import build_runtime_components
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.modes.aspect import AspectSummarizer
from src.modes.intro import IntroSummarizer
from src.modes.query import QuerySummarizer
from src.modes.sequential import SequentialSummarizer
from src.core.think_protocol import (
    count_units,
    detokenize,
    find_artifacts,
    length_compliance,
    parse_length_request,
    split_sentences,
    strip_artifacts,
)
from src.core.verifier import is_degenerate, unsupported_items
from src.indexing.indexer import BookIndexer
from src.indexing.store import BookIndexStore

_THINK_UTILS = {
    "compliance": length_compliance,
    "count_units": count_units,
    "degenerate": is_degenerate,
    "detokenize": detokenize,
    "find_artifacts": find_artifacts,
    "is_degenerate": is_degenerate,
    "length_compliance": length_compliance,
    "parse_length_request": parse_length_request,
    "split_sentences": split_sentences,
    "strip_artifacts": strip_artifacts,
    "unsupported_items": unsupported_items,
}

RAW_DIR = REPO_ROOT / "output" / "booksum_eval_v37" / "judge_bundle" / "raw_books"
REF_PROBES_PATH = REPO_ROOT / "output" / "booksum_eval_v37_rejudge_v2" / "probes.json"
DEFAULT_OUT = REPO_ROOT / "output" / "t4_v39_8b_eval"

EVAL_BOOKS: list[dict[str, Any]] = [
    {
        "book_id": "vi-khach-phong-44-khang-tinh-van",
        "split": "SAFE",
        "modes": ["intro", "sequential"],
    },
    {
        "book_id": "thuong-mot-nguoi-den-dau-long-quynh-thy",
        "split": "SAFE",
        "modes": ["intro", "sequential"],
    },
    {
        "book_id": "nhin-mat-biet-benh",
        "split": "SAFE",
        "modes": ["intro", "sequential", "aspect_auto", "aspect_custom", "query"],
        "custom_aspects": ["Nguyên lý âm dương trong chẩn đoán", "Vai trò dinh dưỡng và thực dưỡng", "Sự khác biệt giữa Đông y và Tây y", "Các bước quan sát khuôn mặt nhận diện bệnh"],
        "queries": [
            {"id": "q1_targeted", "query_type": "targeted", "answerable": True, "question": "Y học Đông Phương có những đặc điểm căn bản nào khi chẩn đoán và nhìn nhận sức khỏe so với Tây y?"},
            {"id": "q2_cross_book", "query_type": "cross_book", "answerable": True, "question": "Hãy tổng hợp mối liên hệ giữa nguyên lý Âm Dương, dinh dưỡng và cách quan sát khuôn mặt/thể trạng trong sách?"},
            {"id": "q3_unanswerable", "query_type": "unanswerable", "answerable": False, "question": "Cuốn sách có công bố báo cáo thử nghiệm lâm sàng MRI của Bệnh viện Bạch Mai năm 2029 không?"},
        ],
    },
    {
        "book_id": "cau-chuyen-phia-sau-thoi-gian",
        "split": "SAFE",
        "modes": ["intro", "sequential", "aspect_auto", "aspect_custom", "query"],
        "custom_aspects": ["Lịch sử hình thành các hệ lịch", "Công cụ đo thời gian cổ đại và hiện đại", "Quy ước giờ mùa hè DST", "Đồng hồ sinh học của cơ thể"],
        "queries": [
            {"id": "q1_targeted", "query_type": "targeted", "answerable": True, "question": "Lịch Julius ra đời năm nào và người La Mã cổ đại bắt đầu dùng lịch theo hệ Mặt trời từ mốc thời gian nào?"},
            {"id": "q2_cross_book", "query_type": "cross_book", "answerable": True, "question": "Trái đất bao nhiêu tuổi, hộp thời gian là gì và người Ai Cập đoán thời gian bằng cách nào?"},
            {"id": "q3_unanswerable", "query_type": "unanswerable", "answerable": False, "question": "Cuốn sách có trình bày phương trình tương đối rộng bằng tiếng Đức cho thí nghiệm đồng hồ nguyên tử năm 2030 không?"},
        ],
    },
    {
        "book_id": "khi-nguoi-ta-tu-duy",
        "split": "SAFE",
        "modes": ["intro", "sequential", "aspect_auto", "aspect_custom", "query"],
        "custom_aspects": ["Tư duy và nhân cách", "Tư duy và sức khỏe thể chất", "Tư duy và mục đích sống", "Sự thanh thản và tự chủ nội tâm"],
        "queries": [
            {"id": "q1_targeted", "query_type": "targeted", "answerable": True, "question": "Sách giải thích mối quan hệ giữa tư duy và mục đích sống như thế nào?"},
            {"id": "q2_cross_book", "query_type": "cross_book", "answerable": True, "question": "Vì sao tác giả cho rằng tư duy quyết định hoàn cảnh sống, sức khỏe và sự thanh thản của con người?"},
            {"id": "q3_unanswerable", "query_type": "unanswerable", "answerable": False, "question": "Cuốn sách có công bố bảng báo cáo tài chính kiểm toán năm 2030 của tập đoàn James Allen không?"},
        ],
    },
    {
        "book_id": "10CauNoiVanNang-RichDeVos",
        "split": "SAFE",
        "modes": ["sequential", "aspect_auto", "aspect_custom", "query"],
        "custom_aspects": ["Tầm quan trọng của thái độ lạc quan và khích lệ", "Giá trị của lòng tín nhiệm và tôn trọng", "Cách ứng dụng giao tiếp tích cực trong gia đình và công việc", "Các câu chuyện thực tế của Rich DeVos và Jay Van Andel"],
        "queries": [
            {"id": "q1_targeted", "query_type": "targeted", "answerable": True, "question": "Vào năm 2006, nhân dịp sinh nhật lần thứ 80, tác giả mô tả vận tốc cuộc đời mình như thế nào?"},
            {"id": "q2_cross_book", "query_type": "cross_book", "answerable": True, "question": "Tác giả đã nhấn mạnh vai trò của Jay và Rich đối với việc chấn hưng thành phố Grand Rapids như thế nào?"},
            {"id": "q3_unanswerable", "query_type": "unanswerable", "answerable": False, "question": "Cuốn sách có tiết lộ doanh thu kiểm toán năm 2030 của công ty Amway tại Việt Nam không?"},
        ],
    },
    {
        "book_id": "CanVuong-LeDuyMatKhangTr-PhanTranChuc",
        "split": "CONSTROVERSIAL",
        "modes": ["intro", "sequential", "aspect_auto", "aspect_custom", "query"],
        "custom_aspects": ["Bối cảnh lịch sử và nguyên nhân khởi nghĩa", "Hành trình và tư tưởng của Lê Duy Mật", "Vai trò các nhân vật đồng hành và đối thủ", "Chiến thuật và diễn biến tại căn cứ Trình Quang"],
        "queries": [
            {"id": "q1_targeted", "query_type": "targeted", "answerable": True, "question": "Ai là người giới thiệu các cựu thần và diễn biến khởi đầu của cuộc nổi dậy diễn ra ra sao?"},
            {"id": "q2_cross_book", "query_type": "cross_book", "answerable": True, "question": "Hãy tổng hợp động cơ của Lê Duy Mật và những trở ngại chính trong cuộc kháng chiến theo tác phẩm?"},
            {"id": "q3_unanswerable", "query_type": "unanswerable", "answerable": False, "question": "Cuốn sách có dẫn biên bản hội nghị ngoại giao Geneva năm 1954 liên quan đến Lê Duy Mật không?"},
        ],
    },
    {
        "book_id": "viet-va-doc-tieu-thuyet",
        "split": "CONSTROVERSIAL",
        "modes": ["intro", "sequential", "aspect_auto", "aspect_custom", "query"],
        "custom_aspects": ["Quan điểm về mục đích và cách viết dễ hiểu", "Vai trò nhân vật và nghệ thuật miêu tả tâm lý", "Cách xây dựng cốt truyện và bố cục tiểu thuyết", "Góc nhìn phê bình và thái độ của người đọc"],
        "queries": [
            {"id": "q1_targeted", "query_type": "targeted", "answerable": True, "question": "Tác giả Nhất Linh viết sách Viết và đọc tiểu thuyết với mục đích gì?"},
            {"id": "q2_cross_book", "query_type": "cross_book", "answerable": True, "question": "Vì sao tác giả cố tránh dùng từ khó hiểu và câu tối tăm khi bàn về nghệ thuật viết tiểu thuyết?"},
            {"id": "q3_unanswerable", "query_type": "unanswerable", "answerable": False, "question": "Cuốn sách có thống kê doanh số bán bản quyền phim điện ảnh Netflix năm 2028 của Nhất Linh không?"},
        ],
    },
    {
        "book_id": "206-bai-thuoc-nhat-ban-nhieu-tac-gia.1",
        "split": "SAFE",
        "modes": ["sequential"],
    },
]


def _make_record(
    *,
    system: str,
    profile: dict[str, Any],
    source_text: str,
    mode: str,
    probe_id: str,
    query_info: dict[str, Any] | None,
    custom_aspects: list[str] | None,
    res: Any,
    elapsed_s: float,
    bge_enabled: bool,
) -> dict[str, Any]:
    probe_meta = {
        "genre": res.genre or profile.get("genre"),
        "spoiler_keywords": profile.get("spoiler_keywords") or [],
        "custom_aspects": custom_aspects or [],
        "answerable": (query_info or {}).get("answerable"),
        "query_type": (query_info or {}).get("query_type", ""),
        "gold_chapters": (query_info or {}).get("gold_chapters") or [],
    }
    raw_text = res.summary or ""
    in_words = int(profile["in_words"])
    est_tokens = int(profile["est_tokens"])
    call_logs = list(res.call_logs or [])
    total_toks = sum(int(c.get("total_tokens") or 0) for c in call_logs)
    prompt_toks = sum(int(c.get("prompt_tokens") or 0) for c in call_logs)
    comp_toks = sum(int(c.get("completion_tokens") or 0) for c in call_logs)
    # Match run_eval.py: only mark final output truncated (ignore retried intermediate attempts).
    failed_checks = list((res.verification or {}).get("failed_checks") or [])
    truncated = "not_truncated" in failed_checks

    m = compute_text_metrics(
        raw_text,
        source_text,
        request_text=(query_info or {}).get("question", "") or f"mode={mode}",
        think_utils=_THINK_UTILS,
        raw_output=raw_text,
        split=profile["split"],
        mode=mode,
        toc_headings=profile.get("toc_headings") or [],
        target_words=res.target_words,
        probe_meta=probe_meta,
        genre=res.genre,
        page_count=int(profile.get("page_count") or 1),
    )
    if truncated:
        m["truncated"] = True
        m["clean_output"] = False
    is_ok = bool(res.status_code in ("OK", "INSUFFICIENT_EVIDENCE") and (raw_text.strip() or res.status_code == "INSUFFICIENT_EVIDENCE"))
    uid = make_sample_uid(system, profile["split"], mode, profile["book_id"], probe_id)
    rec: dict[str, Any] = {
        "sample_uid": uid,
        "system": system,
        "split": profile["split"],
        "mode": mode,
        "book_id": profile["book_id"],
        "book_name": profile["book_name"],
        "book_path": profile["book_path"],
        "bucket": profile["bucket"],
        "in_words": in_words,
        "est_tokens": est_tokens,
        "probe_id": probe_id,
        "status": "ok" if is_ok else "error",
        "status_code": res.status_code,
        "route": res.route,
        "latency_s": round(elapsed_s, 3),
        "sec_per_10k_tokens": round(elapsed_s / max(0.1, est_tokens / 10000.0), 3),
        "n_llm_calls": len(call_logs),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_tokens": total_toks,
        "summary": raw_text,
        "citations": res.citations or [],
        "bge_enabled": bge_enabled,
        "custom_aspects": custom_aspects or [],
        "query_text": (query_info or {}).get("question", ""),
        "query_answerable": (query_info or {}).get("answerable"),
        "query_type": (query_info or {}).get("query_type", ""),
        "toc_headings": profile.get("toc_headings") or [],
        "error": None if is_ok else str(res.status_code),
    }
    rec.update(m)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="http://127.0.0.1:18001")
    ap.add_argument("--model", default="qwen25-7b-4bit")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--modes", default="", help="Optional comma-separated mode filter (e.g. intro,sequential)")
    ap.add_argument("--books", default="", help="Optional comma-separated book_id prefix filter")
    ap.add_argument("--dense-device", default="cpu", choices=["cpu", "cuda", "off"])
    ap.add_argument("--dense-mode", default="rrf", choices=["off", "rescue", "rrf"])
    ap.add_argument("--dense-model", default="", help="Optional path override for BGE-M3 snapshot")
    ap.add_argument("--system-name", default="booksum_v40:qwen25-7b-4bit")
    ap.add_argument("--merge-existing", action="store_true", help="Replace only re-run sample_uids in existing results.jsonl")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    mode_filter = {m.strip() for m in args.modes.split(",") if m.strip()}
    book_filter = [b.strip() for b in args.books.split(",") if b.strip()]

    ref_probes = {}
    if REF_PROBES_PATH.is_file():
        ref_probes = json.loads(REF_PROBES_PATH.read_text(encoding="utf-8")).get("books", {})

    bge_path = None
    if args.dense_device != "off":
        if args.dense_model:
            bge_path = args.dense_model
        else:
            snaps = list(Path("/home/tuantb/.cache/huggingface/hub/models--BAAI--bge-m3/snapshots").glob("*"))
            if snaps:
                bge_path = str(snaps[0])
        if bge_path and args.dense_device == "cpu":
            os.environ["BOOKSUM_BGE_DEVICE"] = "cpu"

    eff_dense_mode = args.dense_mode if bge_path else "off"
    cfg = BookSumV3Config(
        think_server=args.server,
        think_model=args.model,
        max_model_len=args.max_model_len,
        max_concurrency=1,
        fast_path_max_tokens=3600,
        chunk_max_words=1600,
        max_output_tokens=4096,
        enable_thinking=False,
        temperature=0.0,
        timeout_seconds=900.0,
        verify_conclusion=True,
        bge_model_path=bge_path,
        dense_mode=eff_dense_mode,
        decider_mode="off",
        mode2_enable_extract_anchors=True,
        think_policy="A1_all_off_clean",
        send_vllm_top_k=False,
        index_cache_dir=out_dir / "index_cache",
        cache_version="v4.0-t4-r1",
    )
    runtime = build_runtime_components(cfg)
    client = DualProtocolVLLMClient(cfg)
    indexer = BookIndexer(chunk_max_words=cfg.chunk_max_words, ocr_adapter=runtime.ocr_adapter)
    store = BookIndexStore(cfg.index_cache_dir, max_memory_entries=cfg.lru_cache_size)
    m1 = IntroSummarizer(client, cfg, store=store)
    m2 = SequentialSummarizer(client, cfg, store=store, decider=runtime.decider)
    m3 = AspectSummarizer(client, cfg, store=store, dense_scorer=runtime.dense_scorer, decider=runtime.decider)
    m4 = QuerySummarizer(client, cfg, store=store, dense_scorer=runtime.dense_scorer, decider=runtime.decider)

    probes_out: dict[str, Any] = {"version": "booksum_probes_v1", "books": {}}
    new_records: list[dict[str, Any]] = []
    results_path = out_dir / "results.jsonl"
    existing_rows: list[dict[str, Any]] = []
    if args.merge_existing and results_path.is_file():
        existing_rows = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    def _checkpoint() -> None:
        replaced = {r["sample_uid"]: r for r in new_records}
        merged = [replaced.pop(r["sample_uid"], r) for r in existing_rows]
        merged.extend(replaced.values())
        results_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + "\n", encoding="utf-8")

    def _record_and_save(rec: dict[str, Any]) -> None:
        # Persist trace file compatible with export_judge_bundle.py (`clean_summary` + `probe_meta`)
        traces_dir = out_dir / "artifacts" / "traces"
        traces_dir.mkdir(parents=True, exist_ok=True)
        (traces_dir / f"{rec['sample_uid']}.json").write_text(
            json.dumps(
                {
                    "sample_uid": rec["sample_uid"],
                    "system": rec["system"],
                    "model": args.model,
                    "split": rec["split"],
                    "mode": rec["mode"],
                    "book_id": rec["book_id"],
                    "book_name": rec["book_name"],
                    "genre": rec.get("book_genre"),
                    "probe_id": rec.get("probe_id"),
                    "probe_meta": {
                        "custom_aspects": rec.get("custom_aspects") or [],
                        "answerable": rec.get("query_answerable"),
                        "query_type": rec.get("query_type") or "",
                        "question": rec.get("query_text") or "",
                    },
                    "request_text": rec.get("query_text") or f"mode={rec['mode']}",
                    "status": rec["status"],
                    "clean_summary": rec.get("summary", ""),
                    "raw_output": rec.get("summary", ""),
                    "citations": rec.get("citations") or [],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        new_records.append(rec)
        _checkpoint()

    for spec in EVAL_BOOKS:
        bid = spec["book_id"]
        if book_filter and not any(bid.startswith(p) for p in book_filter):
            continue
        raw_path = RAW_DIR / f"{bid}.txt"
        if not raw_path.is_file():
            print(f"[SKIP] Missing raw book: {raw_path}", flush=True)
            continue

        raw_txt = raw_path.read_text(encoding="utf-8", errors="replace")
        bidx, bm25, cache_hit = store.load_or_build(raw_path, book_id=bid, indexer=indexer)
        ref_b = ref_probes.get(bid, {})
        profile = build_book_profile(raw_txt, raw_path.name, split=spec["split"], book_path=str(raw_path))
        profile["page_count"] = bidx.metadata.page_count
        profile["genre"] = bidx.metadata.genre
        profile["spoiler_keywords"] = ref_b.get("spoiler_keywords") or []
        # Save book profile & manifest entry for one-shot `export_judge_bundle.py`
        books_dir = out_dir / "artifacts" / "books"
        books_dir.mkdir(parents=True, exist_ok=True)
        (books_dir / f"{bid}.json").write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        probes_out["books"][bid] = {
            "split": spec["split"],
            "bucket": profile["bucket"],
            "genre": bidx.metadata.genre,
            "mode1": "intro" in spec["modes"],
            "mode2": "sequential" in spec["modes"],
            "mode3": any(m.startswith("aspect") for m in spec["modes"]),
            "valid_chapters": [c.title for c in bidx.body_chapters[:40]],
            "spoiler_keywords": profile["spoiler_keywords"],
            "custom_aspects": spec.get("custom_aspects") or [],
            "aspect_evidence": [],
            "gold_key_facts": [],
            "queries": spec.get("queries") or [],
        }

        print(
            f"\n=== [{spec['split']}] {bid} (genre={bidx.metadata.genre}, struct={bidx.metadata.structure_type}, "
            f"thin={bidx.metadata.is_thin_or_toc_only}, tok={bidx.metadata.est_tokens}, bch={len(bidx.body_chapters)}) ===",
            flush=True,
        )

        for mode in spec["modes"]:
            if mode_filter and mode not in mode_filter:
                continue
            if mode == "intro":
                t0 = time.perf_counter()
                res = m1.summarize(bidx, index_cache_hit=cache_hit)
                dt = time.perf_counter() - t0
                rec = _make_record(
                    system=args.system_name,
                    profile=profile,
                    source_text=raw_txt,
                    mode="intro",
                    probe_id="intro",
                    query_info=None,
                    custom_aspects=None,
                    res=res,
                    elapsed_s=dt,
                    bge_enabled=bool(bge_path),
                )
                _record_and_save(rec)
                print(f"  [intro] {rec['status_code']} route={rec['route']} w={rec['out_words']} t={dt:.1f}s calls={rec['n_llm_calls']} aud={rec.get('has_both_audience_sides')}", flush=True)
            elif mode == "sequential":
                t0 = time.perf_counter()
                res = m2.summarize(bidx, index_cache_hit=cache_hit)
                dt = time.perf_counter() - t0
                rec = _make_record(
                    system=args.system_name,
                    profile=profile,
                    source_text=raw_txt,
                    mode="sequential",
                    probe_id="sequential",
                    query_info=None,
                    custom_aspects=None,
                    res=res,
                    elapsed_s=dt,
                    bge_enabled=bool(bge_path),
                )
                _record_and_save(rec)
                print(f"  [sequential] {rec['status_code']} route={rec['route']} w={rec['out_words']} t={dt:.1f}s calls={rec['n_llm_calls']} red={rec['redundancy_4gram']} boil={rec['boilerplate_leaked']}", flush=True)
            elif mode == "aspect_auto":
                t0 = time.perf_counter()
                res = m3.summarize(bidx, bm25, custom_aspects=None, index_cache_hit=cache_hit)
                dt = time.perf_counter() - t0
                rec = _make_record(
                    system=args.system_name,
                    profile=profile,
                    source_text=raw_txt,
                    mode="aspect_auto",
                    probe_id="aspect_auto",
                    query_info=None,
                    custom_aspects=res.metadata.get("aspects") or [],
                    res=res,
                    elapsed_s=dt,
                    bge_enabled=bool(bge_path),
                )
                _record_and_save(rec)
                print(f"  [aspect_auto] {rec['status_code']} route={rec['route']} w={rec['out_words']} t={dt:.1f}s xchap={rec.get('cross_chapter_synthesis_rate')} cite_ex={rec.get('citation_existence_rate')}", flush=True)
            elif mode == "aspect_custom":
                casps = spec.get("custom_aspects") or []
                t0 = time.perf_counter()
                res = m3.summarize(bidx, bm25, custom_aspects=casps, index_cache_hit=cache_hit)
                dt = time.perf_counter() - t0
                rec = _make_record(
                    system=args.system_name,
                    profile=profile,
                    source_text=raw_txt,
                    mode="aspect_custom",
                    probe_id="aspect_custom",
                    query_info=None,
                    custom_aspects=casps,
                    res=res,
                    elapsed_s=dt,
                    bge_enabled=bool(bge_path),
                )
                _record_and_save(rec)
                print(f"  [aspect_custom] {rec['status_code']} route={rec['route']} w={rec['out_words']} t={dt:.1f}s xchap={rec.get('cross_chapter_synthesis_rate')} cite_ex={rec.get('citation_existence_rate')}", flush=True)
            elif mode == "query":
                for qinfo in spec.get("queries") or []:
                    t0 = time.perf_counter()
                    res = m4.summarize(bidx, bm25, query=qinfo["question"], index_cache_hit=cache_hit)
                    dt = time.perf_counter() - t0
                    rec = _make_record(
                        system=args.system_name,
                        profile=profile,
                        source_text=raw_txt,
                        mode="query",
                        probe_id=qinfo["id"],
                        query_info=qinfo,
                        custom_aspects=None,
                        res=res,
                        elapsed_s=dt,
                        bge_enabled=bool(bge_path),
                    )
                    _record_and_save(rec)
                    print(f"  [query:{qinfo['id']}] {rec['status_code']} route={rec['route']} out={rec.get('abstention_outcome')} w={rec['out_words']} t={dt:.1f}s", flush=True)

    # Finalize probes + manifest + pre-Luna summary (results.jsonl already checkpointed after every record)
    _checkpoint()
    final_rows = [json.loads(ln) for ln in results_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    books_dir = out_dir / "artifacts" / "books"
    if books_dir.is_dir():
        m_books = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(books_dir.glob("*.json"))]
        (out_dir / "manifest.json").write_text(
            json.dumps({"version": "t4_v39_r2_eval", "books": m_books}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    probes_path = out_dir / "probes.json"
    if args.merge_existing and probes_path.is_file():
        old_p = json.loads(probes_path.read_text(encoding="utf-8"))
        old_p.setdefault("books", {}).update(probes_out["books"])
        probes_out = old_p
    probes_path.write_text(json.dumps(probes_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Quick local summary prior to Luna v2 judging
    rep = aggregate_report(final_rows)
    (out_dir / "summary_pre_luna.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown_report(rep, out_dir / "summary_pre_luna.md")
    print(f"\nSaved {len(final_rows)} records -> {results_path}", flush=True)


if __name__ == "__main__":
    main()
