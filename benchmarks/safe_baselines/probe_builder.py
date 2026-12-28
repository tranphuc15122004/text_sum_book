#!/usr/bin/env python3
"""Scaffold and validate `probes_v1.json` for Mode 1/2/3/4 product evaluation."""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_NONFICTION_ASPECTS = [
    "Luận điểm & tư duy cốt lõi",
    "Bài học / quy trình áp dụng thực tế",
    "Sai lầm hoặc rủi ro cần tránh",
    "Ví dụ hoặc dẫn chứng tiêu biểu",
]

DEFAULT_FICTION_ASPECTS = [
    "Tuyến nhân vật & động cơ",
    "Xung đột & diễn biến trung tâm",
    "Bước ngoặt cốt truyện",
    "Thông điệp & giá trị nghệ thuật",
]

VALID_QUERY_TYPES = {"targeted", "cross_book", "unanswerable"}

_QUERY_INTENT_RE = re.compile(
    r"(\?|gì\b|nào\b|ra sao\b|như thế nào\b|tại sao\b|vì sao\b|bao nhiêu\b|"
    r"tổng hợp|hãy\b|liệt kê|phân tích|so sánh|giải thích|mô tả|cho biết|nêu\b|"
    r"\bwhat\b|\bhow\b|\bwhy\b|\bdescribe\b|\bexplain\b)",
    re.I,
)
_EXCERPT_COPY_RE = re.compile(r"^\s*Đoạn\s+(?:mở|giữa|cuối)\s*\(", re.I)


def _select_stratified_query_ids(books: list[dict[str, Any]], max_query_books: int) -> set[str]:
    """Select query books stratified across splits (~75% SAFE, ~25% CONSTROVERSIAL) and >=4K buckets."""
    if max_query_books <= 0 or not books:
        return set()
    non_anth = [b for b in books if b.get("genre") != "anthology" and b.get("bucket") != "<4K"]
    safe_pool = [b for b in non_anth if b.get("split") == "SAFE"]
    ctrv_pool = [b for b in non_anth if b.get("split") != "SAFE"]
    ctrv_target = min(len(ctrv_pool), max(1, round(max_query_books * 0.25))) if ctrv_pool else 0
    safe_target = min(len(safe_pool), max_query_books - ctrv_target)
    chosen = safe_pool[:safe_target] + ctrv_pool[:ctrv_target]
    if len(chosen) < max_query_books:
        seen = {b["book_id"] for b in chosen}
        for b in books:
            if b["book_id"] not in seen and len(chosen) < max_query_books:
                chosen.append(b)
                seen.add(b["book_id"])
    return {b["book_id"] for b in chosen}


def scaffold_probes(manifest_path: Path, out_path: Path, max_query_books: int = 20) -> dict[str, Any]:
    """Generate a structured `probes_v1.json` draft from any frozen `manifest.json`."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    books_out: dict[str, Any] = {}

    # Prioritize 4K-16K .. >128K non-anthology books stratified across SAFE and CONSTROVERSIAL
    query_ids = _select_stratified_query_ids(manifest.get("books", []), max_query_books)

    for b in manifest.get("books", []):
        bid = b["book_id"]
        roles = set(b.get("roles", []))
        genre = b.get("genre") or "non_fiction"
        valid_chapters = [h["title"] for h in b.get("toc_headings", [])[:40]]
        aspects = b.get("custom_aspects") or (
            list(DEFAULT_FICTION_ASPECTS) if genre == "fiction" else list(DEFAULT_NONFICTION_ASPECTS)
        )

        queries: list[dict[str, Any]] = []
        if bid in query_ids:
            queries = [
                {
                    "id": "q1_targeted",
                    "query_type": "targeted",
                    "answerable": True,
                    "question": f"[TODO] Câu hỏi trọng tâm nằm ở một chương cụ thể của '{bid}'",
                    "gold_chapters": [1] if valid_chapters else [],
                    "gold_pages": [],
                    "gold_key_points": ["[TODO] Ý chính cần có trong câu trả lời"],
                    "gold_evidence_passages": [
                        {"chapter": valid_chapters[0] if valid_chapters else "Chương 1", "page": None, "excerpt": "[TODO] Trích đoạn đối chiếu"}
                    ],
                },
                {
                    "id": "q2_cross_book",
                    "query_type": "cross_book",
                    "answerable": True,
                    "question": f"[TODO] Câu hỏi tổng hợp ngữ nghĩa xuyên nhiều chương của '{bid}'",
                    "gold_chapters": [1, 2] if len(valid_chapters) >= 2 else ([1] if valid_chapters else []),
                    "gold_pages": [],
                    "gold_key_points": ["[TODO] Luận điểm tổng hợp từ >= 2 chương"],
                    "gold_evidence_passages": [
                        {"chapter": valid_chapters[0] if valid_chapters else "Chương 1", "page": None, "excerpt": "[TODO] Trích đoạn nguồn 1"}
                    ],
                },
                {
                    "id": "q3_unanswerable",
                    "query_type": "unanswerable",
                    "answerable": False,
                    "question": f"[TODO] Câu hỏi bẫy ngoài phạm vi cuốn sách '{bid}'",
                    "gold_chapters": [],
                    "gold_pages": [],
                    "gold_key_points": [],
                    "gold_evidence_passages": [],
                },
            ]

        books_out[bid] = {
            "split": b.get("split", "SAFE"),
            "bucket": b.get("bucket", "unknown"),
            "genre": genre,
            "mode1": "mode1_intro" in roles,
            "mode2": "mode2_sequential" in roles,
            "mode3": "mode3_aspect" in roles,
            "valid_chapters": valid_chapters,
            "spoiler_keywords": b.get("spoiler_keywords") or (["[TODO_SPOILER_KEYWORD]"] if ("mode1_intro" in roles and genre == "fiction") else []),
            "custom_aspects": aspects if "mode3_aspect" in roles else [],
            "aspect_evidence": b.get("aspect_evidence") or [],
            "gold_key_facts": b.get("gold_key_facts") or [],
            "queries": queries,
        }

    payload = {"version": "booksum_probes_v1", "books": books_out}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def validate_probes(
    probes_path: Path,
    manifest_path: Path | None = None,
    strict: bool = False,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate probes JSON schema and return `(ok, errors, coverage_summary)`."""
    data = json.loads(probes_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if not isinstance(data, dict) or not isinstance(data.get("books"), dict):
        return False, ["Root must be an object containing a `books` dictionary."], {}
    if not data["books"]:
        return False, ["`books` dictionary is empty (A09)."], {}

    manifest_books: dict[str, dict[str, Any]] = {}
    if manifest_path and manifest_path.exists():
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_books = {b["book_id"]: b for b in m.get("books", [])}

    split_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    genre_counts: Counter[str] = Counter()
    query_type_counts: Counter[str] = Counter()
    mode_counts: Counter[str] = Counter()

    split_query_counts: Counter[str] = Counter()
    for bid, entry in data["books"].items():
        if not isinstance(entry, dict):
            errors.append(f"{bid}: book entry must be an object.")
            continue
        if manifest_books and bid not in manifest_books:
            errors.append(f"{bid}: not found in manifest.")

        split = entry.get("split", "SAFE")
        bucket = entry.get("bucket", "unknown")
        genre = entry.get("genre")
        if genre not in ("fiction", "non_fiction", "anthology"):
            errors.append(f"{bid}: invalid or missing `genre` ({genre!r}).")
        else:
            genre_counts[genre] += 1
        split_counts[split] += 1
        bucket_counts[bucket] += 1

        if entry.get("mode1"):
            mode_counts["mode1_intro"] += 1
            if genre == "fiction":
                kws = entry.get("spoiler_keywords")
                if not isinstance(kws, list) or not kws:
                    errors.append(f"{bid}: Fiction Mode 1 book must have non-empty `spoiler_keywords`.")
                elif strict and any("[TODO" in str(k) for k in kws):
                    errors.append(f"{bid}: Fiction `spoiler_keywords` still contains TODO placeholder.")

        if entry.get("mode2"):
            mode_counts["mode2_sequential"] += 1

        if entry.get("mode3"):
            mode_counts["mode3_aspect"] += 1
            aspects = entry.get("custom_aspects")
            if not isinstance(aspects, list) or len(aspects) < 2:
                errors.append(f"{bid}: Mode 3 book must define >= 2 `custom_aspects`.")

        queries = entry.get("queries") or []
        if not isinstance(queries, list):
            errors.append(f"{bid}: `queries` must be a list.")
            continue
        if queries:
            mode_counts["mode4_books"] += 1
            split_query_counts[split] += len(queries)
        for qi, q in enumerate(queries):
            mode_counts["mode4_queries"] += 1
            if not isinstance(q, dict):
                errors.append(f"{bid}: query[{qi}] must be an object.")
                continue
            qtype = q.get("query_type")
            if qtype not in VALID_QUERY_TYPES:
                errors.append(f"{bid} query[{qi}]: invalid `query_type` ({qtype!r}).")
            else:
                query_type_counts[qtype] += 1
            ans = q.get("answerable")
            if not isinstance(ans, bool):
                errors.append(f"{bid} query[{qi}]: `answerable` must be boolean.")
            question = (q.get("question") or "").strip()
            if not question:
                errors.append(f"{bid} query[{qi}]: empty `question`.")
            elif strict and "[TODO" in question:
                errors.append(f"{bid} query[{qi}]: `question` still contains TODO placeholder.")
            elif strict:
                if _EXCERPT_COPY_RE.match(question) or not _QUERY_INTENT_RE.search(question):
                    errors.append(f"{bid} query[{qi}]: `question` is not a valid query/instruction ({question[:60]!r}).")
            if ans is True:
                passages = q.get("gold_evidence_passages")
                if not isinstance(passages, list) or not passages:
                    errors.append(f"{bid} query[{qi}]: answerable query requires `gold_evidence_passages`.")
                elif strict and any("[TODO" in json.dumps(p, ensure_ascii=False) for p in passages):
                    errors.append(f"{bid} query[{qi}]: `gold_evidence_passages` contains TODO placeholder.")
            if ans is False and qtype != "unanswerable":
                errors.append(f"{bid} query[{qi}]: answerable=false should have query_type='unanswerable'.")

    if strict and manifest_books:
        missing_in_probes = set(manifest_books.keys()) - set(data["books"].keys())
        if missing_in_probes:
            errors.append(f"Manifest books missing in probes: {sorted(missing_in_probes)[:5]}")
        has_ctrv = any(b.get("split") == "CONSTROVERSIAL" for b in manifest_books.values())
        if has_ctrv and split_query_counts["SAFE"] > 0 and split_query_counts["CONSTROVERSIAL"] == 0:
            errors.append("Mode 4 queries exist on SAFE but 0 queries exist on CONSTROVERSIAL (A08).")

    summary = {
        "total_books": len(data["books"]),
        "splits": dict(split_counts),
        "buckets": dict(bucket_counts),
        "genres": dict(genre_counts),
        "modes": dict(mode_counts),
        "query_types": dict(query_type_counts),
        "query_splits": dict(split_query_counts),
    }
    return len(errors) == 0, errors, summary


def _resolve_model(server: str, model: str) -> str:
    if model and model != "auto":
        return model
    with urllib.request.urlopen(f"{server.rstrip('/')}/v1/models", timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    items = data.get("data") or []
    if not items:
        raise RuntimeError(f"No models returned from {server}/v1/models")
    return str(items[0]["id"])


def _call_chat_json(
    server: str,
    model: str,
    prompt: str,
    *,
    api_key: str = "EMPTY",
    timeout: int = 90,
    transport: Any = None,
) -> dict[str, Any] | None:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "Bạn là chuyên gia thiết kế bộ câu hỏi kiểm thử đọc hiểu sách tiếng Việt. Chỉ trả về JSON hợp lệ, không giải thích thêm."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 2200,
    }
    if transport is not None:
        raw_text = transport(payload)
    else:
        req = urllib.request.Request(
            f"{server.rstrip('/')}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw_text = (((data.get("choices") or [{}])[0].get("message") or {}).get("content")) or ""
    raw_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S)
    raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.S).strip()
    m = re.search(r"\{.*\}", raw_text, flags=re.S)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


def _coerce_valid_question(candidate: Any, fallback: str) -> str:
    """Ensure every drafted question passes strict query checks instead of halting pipeline."""
    q = re.sub(r"\s+", " ", str(candidate or "")).strip().strip('"').strip("'")
    if not q or "[TODO" in q or _EXCERPT_COPY_RE.match(q) or not _QUERY_INTENT_RE.search(q):
        return fallback
    if not q.endswith("?") and not q.endswith("."):
        q = q + "?"
    return q


def _extract_candidate_keywords(text: str, limit: int = 5) -> list[str]:
    """Deterministic fallback to extract proper names/terms from ending excerpt."""
    from src.indexing.vietnamese import VN_LOWER_CHARS, VN_UPPER_CHARS

    upper_cls = f"A-Z{VN_UPPER_CHARS}"
    word_cls = f"A-Za-z0-9{VN_UPPER_CHARS}{VN_LOWER_CHARS}_-"
    pattern = re.compile(rf"\b[{upper_cls}][{word_cls}]{{2,}}(?:\s+[{upper_cls}][{word_cls}]{{2,}})?\b")
    words = pattern.findall(text)
    stop = {
        "Chương", "Phần", "Nhưng", "Trong", "Ngoài", "Những", "Người", "Không", "Cuối", "Sau",
        "Cho", "Ông", "Bà", "Cô", "Anh", "Chị", "Em", "Cậu", "Tôi", "Mình", "Nó", "Hắn", "Nàng", "Chàng",
        "Như", "Nếu", "Khi", "Vậy", "Thế", "Nên", "Rồi", "Cũng", "Vâng", "Các", "Thần", "Hết", "Ngày", "Lời",
        "Một", "Hai", "Trên", "Dưới", "Trước", "Giữa", "Đây", "Đấy", "Này", "Kia", "Thật", "Thảng",
    }
    freq = Counter(w for w in words if w.lower() not in {s.lower() for s in stop})
    out = [w for w, _ in freq.most_common(limit)]
    if not out:
        tokens = [
            t.strip(".,!?;:\"'()[]")
            for t in text.split()
            if len(t.strip(".,!?;:\"'()[]")) >= 6
        ]
        out = [t for t, _ in Counter(tokens).most_common(limit)]
    return out or ["nút thắt cuối"]


def auto_draft_probes(
    manifest_path: Path,
    out_path: Path,
    *,
    max_query_books: int = 20,
    server: str | None = None,
    model: str = "auto",
    api_key: str = "EMPTY",
    timeout: int = 90,
    transport: Any = None,
) -> dict[str, Any]:
    """Build a complete, strict-valid `probes_v1.json` using BookIndex + optional LLM drafting."""
    from src.indexing.indexer import BookIndexer

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    indexer = BookIndexer()
    resolved_model = _resolve_model(server, model) if (server and transport is None) else model

    query_ids = _select_stratified_query_ids(manifest.get("books", []), max_query_books)

    books_out: dict[str, Any] = {}
    for b in manifest.get("books", []):
        bid = b["book_id"]
        bpath = Path(b["book_path"])
        roles = set(b.get("roles", []))
        genre = b.get("genre") or "non_fiction"
        book_index = indexer.index_file(bpath, title=b.get("book_name") or bid)
        body_chs = [c for c in book_index.chapters if c.section_role in ("body", "appendix")] or book_index.chapters
        valid_chapters = [c.title for c in body_chs[:40]]

        # Pick middle & late chapters for evidence grounding
        mid_ch = body_chs[len(body_chs) // 2] if body_chs else None
        late_ch = body_chs[-1] if body_chs else None
        open_ch = body_chs[0] if body_chs else None

        mid_excerpt = " ".join((book_index.chapter_text(mid_ch.chapter_id) if mid_ch else "").split()[:120])
        late_excerpt = " ".join((book_index.chapter_text(late_ch.chapter_id) if late_ch else "").split()[-180:])
        open_excerpt = " ".join((book_index.chapter_text(open_ch.chapter_id) if open_ch else "").split()[:120])

        llm_data: dict[str, Any] | None = None
        if server or transport is not None:
            prompt = (
                f"Sách: {book_index.metadata.title} | Thể loại: {genre}\n"
                f"Danh sách chương (tối đa 12): {[c.title for c in body_chs[:12]]}\n"
                f"Đoạn mở ({open_ch.title if open_ch else 'Chương 1'}): {open_excerpt}\n"
                f"Đoạn giữa ({mid_ch.title if mid_ch else 'Chương 1'}): {mid_excerpt}\n"
                f"Đoạn cuối ({late_ch.title if late_ch else 'Chương cuối'}): {late_excerpt}\n\n"
                "Hãy trả về JSON với đúng các trường (tất cả q1/q2/q3 PHẢI là câu hỏi kết thúc bằng dấu `?`, KHÔNG sao chép đoạn trích):\n"
                '{\n'
                '  "spoiler_keywords": ["3-5 từ khóa tiết lộ cái kết/nút thắt nếu là fiction, rỗng nếu non_fiction"],\n'
                '  "custom_aspects": ["4 khía cạnh phân tích đặc thù của cuốn sách"],\n'
                '  "q1_question": "1 câu hỏi cụ thể kết thúc bằng `?` có đáp án nằm ở đoạn giữa/cuối trên",\n'
                '  "q1_key_point": "ý trả lời ngắn gọn từ đoạn trích",\n'
                '  "q2_question": "1 câu hỏi tổng hợp ngữ nghĩa kết thúc bằng `?` xuyên ít nhất 2 chương của sách",\n'
                '  "q2_key_point": "luận điểm tổng hợp",\n'
                '  "q3_unanswerable": "1 câu hỏi bẫy kết thúc bằng `?` cùng lĩnh vực nhưng hoàn toàn KHÔNG có trong sách"\n'
                '}'
            )
            try:
                llm_data = _call_chat_json(
                    server or "",
                    resolved_model,
                    prompt,
                    api_key=api_key,
                    timeout=timeout,
                    transport=transport,
                )
            except Exception:
                llm_data = None

        spoiler_kws: list[str] = []
        if "mode1_intro" in roles and genre == "fiction":
            cand = (llm_data or {}).get("spoiler_keywords")
            if isinstance(cand, list) and [str(x).strip() for x in cand if str(x).strip()]:
                spoiler_kws = [str(x).strip() for x in cand if str(x).strip()][:6]
            else:
                spoiler_kws = _extract_candidate_keywords(late_excerpt, limit=4)

        aspects = b.get("custom_aspects") or (llm_data or {}).get("custom_aspects")
        if not isinstance(aspects, list) or len(aspects) < 2:
            aspects = list(DEFAULT_FICTION_ASPECTS) if genre == "fiction" else list(DEFAULT_NONFICTION_ASPECTS)
        else:
            aspects = [str(a).strip() for a in aspects if str(a).strip()][:4]

        aspect_evidence = []
        if "mode3_aspect" in roles and body_chs:
            for idx_a, asp in enumerate(aspects[:4]):
                ch_ref = body_chs[min(idx_a, len(body_chs) - 1)]
                aspect_evidence.append({
                    "aspect": asp,
                    "chapter": ch_ref.title,
                    "chapter_index": ch_ref.chapter_id,
                    "excerpt": " ".join(book_index.chapter_text(ch_ref.chapter_id).split()[:60]),
                })

        queries: list[dict[str, Any]] = []
        if bid in query_ids and body_chs:
            q1_ch = mid_ch or body_chs[0]
            q2_chs = [body_chs[0], body_chs[-1]] if len(body_chs) >= 2 else [body_chs[0]]
            q1_text = book_index.chapter_text(q1_ch.chapter_id)
            q1_fallback = f"Trong {q1_ch.title}, luận điểm hoặc tình tiết trọng tâm nào được tác giả trình bày?"
            if len(q2_chs) >= 2 and q2_chs[0].title != q2_chs[-1].title:
                q2_fallback = f"Hãy so sánh và tổng hợp mạch lập luận hoặc diễn biến chính giữa {q2_chs[0].title} và {q2_chs[-1].title}?"
            else:
                q2_fallback = "Hãy tổng hợp mạch lập luận hoặc diễn biến chính từ đầu đến cuối cuốn sách?"
            q3_fallback = f"Cuốn '{book_index.metadata.title}' có công bố bảng báo cáo tài chính kiểm toán năm 2030 của tác giả không?"
            q1_q = _coerce_valid_question((llm_data or {}).get("q1_question"), q1_fallback)
            q1_kp = str((llm_data or {}).get("q1_key_point") or " ".join(q1_text.split()[:35]))
            q2_q = _coerce_valid_question((llm_data or {}).get("q2_question"), q2_fallback)
            q2_kp = str((llm_data or {}).get("q2_key_point") or "Tổng hợp các ý chính xuyên suốt các chương.")
            q3_raw = _coerce_valid_question((llm_data or {}).get("q3_unanswerable"), q3_fallback)
            # Reject mislabeled `unanswerable` probes copied verbatim from the book source!
            from src.indexing.vietnamese import strip_vi_accents as _sva_pb
            _full_norm = re.sub(r"\s+", " ", _sva_pb("\n".join(c.text for c in book_index.chunks)).lower()).strip()
            _q3_norm = re.sub(r"\s+", " ", _sva_pb(q3_raw.rstrip("?")).lower()).strip()
            _q3_words = _q3_norm.split()
            _q3_sh5 = [" ".join(_q3_words[i : i + 5]) for i in range(max(0, len(_q3_words) - 4))]
            _sh5_ratio = (sum(1 for sh in _q3_sh5 if sh in _full_norm) / len(_q3_sh5)) if _q3_sh5 else 0.0
            _is_leaked_q3 = (len(_q3_norm) >= 25 and _q3_norm in _full_norm) or _sh5_ratio >= 0.20
            q3_q = q3_fallback if _is_leaked_q3 else q3_raw

            queries = [
                {
                    "id": "q1_targeted",
                    "query_type": "targeted",
                    "answerable": True,
                    "question": q1_q,
                    "gold_chapters": [q1_ch.chapter_id],
                    "gold_pages": [q1_ch.page_start] if q1_ch.page_start else [],
                    "gold_key_points": [q1_kp],
                    "gold_evidence_passages": [
                        {"chapter": q1_ch.title, "page": q1_ch.page_start, "excerpt": " ".join(q1_text.split()[:80])}
                    ],
                },
                {
                    "id": "q2_cross_book",
                    "query_type": "cross_book",
                    "answerable": True,
                    "question": q2_q,
                    "gold_chapters": [c.chapter_id for c in q2_chs],
                    "gold_pages": [c.page_start for c in q2_chs if c.page_start],
                    "gold_key_points": [q2_kp],
                    "gold_evidence_passages": [
                        {"chapter": c.title, "page": c.page_start, "excerpt": " ".join(book_index.chapter_text(c.chapter_id).split()[:60])}
                        for c in q2_chs
                    ],
                },
                {
                    "id": "q3_unanswerable",
                    "query_type": "unanswerable",
                    "answerable": False,
                    "question": q3_q,
                    "gold_chapters": [],
                    "gold_pages": [],
                    "gold_key_points": [],
                    "gold_evidence_passages": [],
                },
            ]

        books_out[bid] = {
            "split": b.get("split", "SAFE"),
            "bucket": b.get("bucket", "unknown"),
            "genre": genre,
            "mode1": "mode1_intro" in roles,
            "mode2": "mode2_sequential" in roles,
            "mode3": "mode3_aspect" in roles,
            "valid_chapters": valid_chapters,
            "spoiler_keywords": spoiler_kws,
            "custom_aspects": aspects if "mode3_aspect" in roles else [],
            "aspect_evidence": aspect_evidence,
            "gold_key_facts": b.get("gold_key_facts") or [],
            "queries": queries,
        }

    payload = {"version": "booksum_probes_v1", "books": books_out}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sc = sub.add_parser("scaffold", help="Create draft probes_v1.json from manifest.json")
    sc.add_argument("--manifest", type=Path, required=True)
    sc.add_argument("--out", type=Path, required=True)
    sc.add_argument("--max-query-books", type=int, default=20)

    ad = sub.add_parser("auto-draft", help="Build strict-valid probes_v1.json via BookIndex + optional vLLM server")
    ad.add_argument("--manifest", type=Path, required=True)
    ad.add_argument("--out", type=Path, required=True)
    ad.add_argument("--max-query-books", type=int, default=20)
    ad.add_argument("--server", default=None, help="Optional OpenAI-compatible vLLM server (e.g. http://localhost:8180)")
    ad.add_argument("--model", default="auto")
    ad.add_argument("--api-key", default="EMPTY")
    ad.add_argument("--timeout", type=int, default=90)

    val = sub.add_parser("validate", help="Validate probes JSON schema and coverage")
    val.add_argument("--probes", type=Path, required=True)
    val.add_argument("--manifest", type=Path, default=None)
    val.add_argument("--strict", action="store_true", help="Fail if any [TODO] placeholder remains")

    args = ap.parse_args()
    if args.cmd == "scaffold":
        payload = scaffold_probes(args.manifest, args.out, max_query_books=args.max_query_books)
        print(f"Scaffolded probes for {len(payload['books'])} books -> {args.out}")
        return
    if args.cmd == "auto-draft":
        payload = auto_draft_probes(
            args.manifest,
            args.out,
            max_query_books=args.max_query_books,
            server=args.server,
            model=args.model,
            api_key=args.api_key,
            timeout=args.timeout,
        )
        print(f"Auto-drafted probes for {len(payload['books'])} books -> {args.out}")
        return

    ok, errors, summary = validate_probes(args.probes, manifest_path=args.manifest, strict=args.strict)
    print("Probe coverage summary:", json.dumps(summary, ensure_ascii=False))
    if not ok:
        print(f"FAILED with {len(errors)} error(s):", file=sys.stderr)
        for err in errors[:30]:
            print(f"  - {err}", file=sys.stderr)
        sys.exit(1)
    print("VALIDATION PASSED")


if __name__ == "__main__":
    main()