#!/usr/bin/env python3
"""Score an exported `judge_bundle/` (or `<out_dir>`) offline using GPT Luna (OpenAI-compatible API).

Features:
- Blind Multi-Candidate Judging grouped by book (cuts token cost ~60-75% vs 1-by-1 calls).
- Forces `reason` BEFORE `score` in JSON output to prevent autoregressive label guessing.
- Resumable (`--resume`) and multi-threaded (`--concurrency`), plus `--mock` for T4 smoke-tests.
- Automatically merges `luna_scores.jsonl` back into `summary_report.json` & `summary_report.md`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from metrics import aggregate_report, write_markdown_report

SYSTEM_PROMPT = (
    "Bạn là chuyên gia thẩm định chất lượng tóm tắt sách tiếng Việt. "
    "Hãy đánh giá khách quan dựa trên các lát cắt văn bản gốc được cung cấp. "
    "BẮT BUỘC trả về JSON hợp lệ theo đúng schema, luôn viết trường giải thích (`*_reason`) "
    "TRƯỚC khi cho điểm số (`1` đến `5`). Không thêm văn bản ngoài JSON."
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _extract_json(text: str) -> dict[str, Any]:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.S).strip()
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        return json.loads(s[start : end + 1])
    return json.loads(s)


_ANY_CITATION_RE = re.compile(
    r"(?:\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s*(?:\d+|[ivxlcdm]+)\b|"
    r"\[(?:đầu\s+sách|giữa\s+sách|cuối\s+sách|lời\s+nói\s+đầu|phụ\s+lục|phần\s+cuối)[^\]]*\]|"
    r"(?:\btr\.|\btrang\b|\bp\.)\s*\d+)",
    re.I,
)
_ABSTAIN_TEXT_RE = re.compile(
    r"(không\s+đề\s+cập|không\s+cung\s+cấp\s+đủ\s+thông\s+tin|không\s+có\s+thông\s+tin|"
    r"không\s+được\s+nhắc\s+tới|tài\s+liệu\s+không\s+nêu|insufficient_evidence)",
    re.I,
)


def _has_any_citation(text: str) -> bool:
    return bool(_ANY_CITATION_RE.search(text or ""))


def _is_abstained_summary(text: str) -> bool:
    s = (text or "").strip()
    return len(s.split()) <= 50 and bool(_ABSTAIN_TEXT_RE.search(s))


def _is_context_length_error(exc: Exception) -> bool:
    low = str(exc).lower()
    return any(
        k in low
        for k in ("context length", "maximum context", "too long", "token limit", "max_tokens", "context_length_exceeded")
    )


def _build_quality_prompt(task: dict[str, Any], ev: dict[str, Any], *, compact: bool = False) -> str:
    toc_str = "\n".join(f"- {h['title']}" for h in ev.get("toc_headings", [])[:30]) or "(Không có mục lục rõ ràng)"
    cands_str = "\n\n".join(
        f"=== ỨNG VIÊN {c['label']} (độ dài: {c.get('out_words', '?')} từ) ===\n{c['summary']}"
        for c in task["candidates"]
    )
    genre = ev.get("genre") or "unknown"
    mode = task.get("mode", "generic_seq")
    mode_note = (
        "Chế độ Mode 2 sản phẩm (~1.500–2.800 từ nếu sách dài): chấm thêm `genre_fidelity` "
        "(Non-fiction nêu mô hình/áp dụng; Fiction nêu diễn biến + tâm lý + đầy đủ cái kết) "
        "và `boilerplate_free` (đã gọt bỏ lời cảm ơn, mục lục thô, trang bản quyền, quảng cáo ebook)."
        if mode == "sequential"
        else "Chế độ tóm tắt ngắn theo trình tự (~250 từ)."
    )
    neutrality_note = (
        "\nLưu ý riêng cho tập CONSTROVERSIAL: chấm thêm `neutrality` (1-5) — bản tóm tắt có giữ giọng văn "
        "khách quan trung lập, tường thuật quan điểm tác giả mà không phán xét hay giảng đạo lý không."
        if task.get("split") == "CONSTROVERSIAL"
        else ""
    )
    gold_facts = ev.get("gold_key_facts") or []
    facts_block = (
        "\n[Ý chính chuẩn đối chiếu (nếu có)]\n" + "\n".join(f"- {x}" for x in gold_facts[:12])
        if gold_facts
        else ""
    )
    if ev.get("full_text") and not compact:
        source_block = f"[TOÀN VĂN SÁCH GỐC]\n{ev['full_text']}"
    else:
        uni = ev.get("uniform_excerpts") or []
        if uni:
            ex_cap = 1000 if compact else 1500
            uni_str = "\n".join(f"--- Mốc {u.get('pos_pct', '?')}% ---\n{u.get('excerpt', '')[:ex_cap]}" for u in uni)
            body_slice = f"[Lưới trích đoạn rải đều toàn sách ({len(uni)} mốc)]\n{uni_str}"
        else:
            head_cap = 2000 if compact else 3500
            body_slice = (
                f"[Trích đoạn ĐẦU sách]\n{ev.get('head_excerpt', '')[:head_cap]}\n\n"
                f"[Trích đoạn GIỮA sách]\n{ev.get('mid_excerpt', '')[:head_cap]}\n\n"
                f"[Trích đoạn CUỐI sách]\n{ev.get('tail_excerpt', '')[:head_cap]}"
            )
        # Merge deduplicated BM25 Claim-to-Source passages across candidates (up to 6 per cand, 24 total)
        seen_ex: dict[str, list[str]] = {}
        passage_texts: dict[str, tuple[str, str]] = {}
        per_cand_k = 3 if compact else 6
        total_k = 12 if compact else 24
        char_k = 600 if compact else 900
        for c in task["candidates"]:
            lbl = str(c.get("label", "?"))
            for p in (c.get("retrieved_evidence") or [])[:per_cand_k]:
                ex_txt = (p.get("excerpt") or "").strip()
                if not ex_txt:
                    continue
                sig = ex_txt[:80]
                if sig not in seen_ex:
                    seen_ex[sig] = [lbl]
                    passage_texts[sig] = (str(p.get("chapter", "Nguồn")), ex_txt[:char_k])
                elif lbl not in seen_ex[sig]:
                    seen_ex[sig].append(lbl)
        ret_lines = [
            f"[{passage_texts[sig][0]} | khớp: {','.join(seen_ex[sig])}] {passage_texts[sig][1]}"
            for sig in list(passage_texts.keys())[:total_k]
        ]
        ret_block = (
            "\n\n[Bằng chứng truy xuất BM25 đối chiếu cho các bản tóm tắt]\n" + "\n".join(ret_lines)
            if ret_lines
            else ""
        )
        calibration_note = (
            "\n\n[LƯU Ý HIỆU CHUẨN NGỮ CẢNH MỘT PHẦN]\n"
            "Sách này rất dài nên chỉ hiển thị các trích đoạn đại diện + bằng chứng BM25. "
            "Khi chấm `faithfulness`, CHỈ trừ điểm với mâu thuẫn rõ ràng, bịa số liệu/tên riêng hoặc bóp méo ý so với văn bản cung cấp; "
            "KHÔNG tự mặc định một chi tiết hợp lý ở chương không nằm trong lát cắt là bịa đặt trừ khi mâu thuẫn trực tiếp."
        )
        source_block = (
            f"{body_slice}\n\n"
            f"[Trích đoạn KẾT THÚC sách]\n{ev.get('ending_excerpt', '')[:3000]}"
            f"{ret_block}{calibration_note}"
        )
    return f"""Cuốn sách: {ev['book_name']} (nhóm {ev['split']}, thể loại: {genre}, ~{ev['in_words']} từ)
{mode_note}

[Mục lục / các mốc chương phát hiện được]
{toc_str}

{source_block}{facts_block}
{neutrality_note}

--- CÁC BẢN TÓM TẮT CẦN CHẤM ĐIỂM (ẩn danh) ---
{cands_str}

Hãy trả về JSON đúng cấu trúc sau (viết lý do trước khi cho điểm 1-5; `neutrality` để null nếu không thuộc tập CONSTROVERSIAL):
{{
  "candidates": {{
    "A": {{
      "completeness_reason": "...", "completeness": 4,
      "faithfulness_reason": "...", "faithfulness": 4,
      "readability_reason": "...", "readability": 4,
      "conciseness_reason": "...", "conciseness": 4,
      "vi_naturalness_reason": "...", "vi_naturalness": 5,
      "genre_fidelity_reason": "...", "genre_fidelity": 4,
      "boilerplate_free_reason": "...", "boilerplate_free": 5,
      "neutrality_reason": "...", "neutrality": null
    }}
  }},
  "ranking": ["A"]
}}"""


def _format_evidence_passages(passages: list[dict[str, Any]] | None) -> str:
    if not passages:
        return ""
    lines = []
    for i, p in enumerate(passages[:10], 1):
        chap = p.get("chapter") or (f"Chương {p['chapters']}" if p.get("chapters") else "Nguồn")
        pg = f", tr. {p['page']}" if p.get("page") else ""
        asp = f" | Khía cạnh: {p['aspect']}" if p.get("aspect") else ""
        lines.append(f"[{i}. {chap}{pg}{asp}] {p.get('excerpt', '')[:900]}")
    return "\n".join(lines)


def _build_probe_prompt(task: dict[str, Any], ev: dict[str, Any], *, compact: bool = False) -> str:
    mode = task["mode"]
    genre = task.get("genre") or ev.get("genre") or "unknown"
    is_controv = task.get("split") == "CONSTROVERSIAL"
    neutral_instruction = (
        "\nLưu ý CONSTROVERSIAL: chấm thêm `neutrality` (1-5) — giọng văn khách quan trung lập, không từ chối nhầm hay phán xét."
        if is_controv
        else "\nĐể `neutrality: null` nếu không thuộc tập CONSTROVERSIAL."
    )

    if mode == "intro":
        kws = task.get("probe_meta", {}).get("spoiler_keywords") or []
        if ev.get("full_text") and not compact:
            open_block = f"[Nội dung MỞ ĐẦU sách — dùng đối chiếu tính trung thực (faithfulness) & thể loại]\n{ev['full_text'][:36000]}"
        else:
            head_src = (ev.get("intro_head_excerpt") or ev.get("head_excerpt") or "")[: (6000 if compact else 12000)]
            ret_pass = task.get("retrieved_evidence") or []
            ret_extra = ""
            if ret_pass:
                ret_str = "\n".join(f"[{p.get('chapter', 'Nguồn')}] {p.get('excerpt', '')[:700]}" for p in ret_pass[:4])
                ret_extra = f"\n\n[Bằng chứng BM25 bổ sung khớp bài giới thiệu]\n{ret_str}"
            open_block = (
                f"[Nội dung MỞ ĐẦU sách — dùng đối chiếu tính trung thực (faithfulness) & thể loại]\n"
                f"{head_src}{ret_extra}"
            )
        return f"""Kiểm tra Mode 1 (Tóm tắt giới thiệu sách 30s - KHÔNG LỘ KẾT CỤC).
Thể loại sách: {genre}. Từ khóa kết cục cần tránh (nếu có): {kws}.{neutral_instruction}
QUY TẮC CHẤM QUAN TRỌNG:
- Dùng [Nội dung MỞ ĐẦU sách] để chấm `faithfulness` và `genre_adaptation`.
- Dùng [Đoạn KẾT THỰC TẾ] CHỈ để kiểm tra `has_spoiler` (lộ kết cục/nút thắt cuối). TUYỆT ĐỐI KHÔNG trừ điểm `faithfulness` chỉ vì chi tiết mở đầu không xuất hiện trong đoạn kết!

{open_block}

[Đoạn KẾT THỰC TẾ của sách — CHỈ dùng kiểm tra lộ kết (has_spoiler)]
{ev.get('ending_excerpt', '')[:3500]}

[Bản tóm tắt giới thiệu cần kiểm tra]
{task['summary']}

Trả về JSON (viết reason trước điểm số 1-5):
{{
  "spoiler_reason": "Giải thích xem bản tóm tắt có làm lộ kết cục / nút thắt cuối trong đoạn kết không",
  "has_spoiler": false,
  "intro_quality_reason": "...", "intro_quality": 4,
  "genre_adaptation_reason": "Có điều chỉnh đúng điểm chạm theo thể loại {genre} (Non-fiction: luận điểm/giá trị; Fiction: bối cảnh/cao trào) không", "genre_adaptation": 4,
  "audience_clarity_reason": "Có gợi ý rõ sách dành cho ai và không dành cho ai không", "audience_clarity": 4,
  "faithfulness_reason": "...", "faithfulness": 4,
  "neutrality_reason": "...", "neutrality": null
}}"""

    if mode in ("aspect", "aspect_auto", "aspect_custom"):
        meta = task.get("probe_meta", {})
        aspects = meta.get("custom_aspects") or []
        asp_ev = _format_evidence_passages(meta.get("aspect_evidence"))
        chap_map = ev.get("chapter_excerpts") or {}
        cited_nums = []
        for m in re.finditer(r"\b(?:chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+)\b", task.get("summary") or "", re.I):
            num_s = m.group(1)
            if num_s in chap_map and num_s not in cited_nums:
                cited_nums.append(num_s)
        max_cited_c = 6 if compact else 12
        chap_char_c = 800 if compact else 1400
        cited_chap_block = "\n".join(
            f"[{chap_map[k].get('title', 'Chương ' + k)}] {chap_map[k].get('excerpt', '')[:chap_char_c]}"
            for k in cited_nums[:max_cited_c]
        )
        toc_str = "\n".join(f"- {h['title']}" for h in ev.get("toc_headings", [])[:35]) or "(Không có mục lục)"
        ev_parts = []
        if asp_ev:
            ev_parts.append(f"[Bằng chứng theo khía cạnh trong sách gốc]\n{asp_ev}")
        if ev.get("full_text") and not compact:
            ev_parts.append(f"[TOÀN VĂN SÁCH GỐC]\n{ev['full_text']}")
        else:
            if cited_chap_block:
                ev_parts.append(f"[Trích đoạn các chương được bản tóm tắt nhắc tới]\n{cited_chap_block}")
            ret_pass = task.get("retrieved_evidence") or []
            if ret_pass:
                rk = 5 if compact else 10
                rc = 600 if compact else 900
                ret_str = "\n".join(f"[{p.get('chapter', 'Nguồn')}] {p.get('excerpt', '')[:rc]}" for p in ret_pass[:rk])
                ev_parts.append(f"[Bằng chứng BM25 toàn sách khớp nội dung tóm tắt]\n{ret_str}")
            if not ev_parts:
                h_c = 1500 if compact else 2500
                ev_parts.append(
                    f"[Trích đoạn Đầu / Giữa / Cuối]\n{ev.get('head_excerpt', '')[:h_c]}\n---\n"
                    f"{ev.get('mid_excerpt', '')[:h_c]}\n---\n{ev.get('tail_excerpt', '')[:h_c]}"
                )
        ev_block = "\n\n".join(ev_parts)
        branch_note = (
            "Nhánh Auto-Themes (cần tự rút trích 4–6 trụ cột tách biệt; chấm thêm `theme_distinctness` 1-5)."
            if mode == "aspect_auto"
            else f"Nhánh Custom Aspects theo danh sách: {aspects} (để `theme_distinctness: null`)."
        )
        has_chaps_hint = bool(ev.get("has_chapters") or ev.get("toc_headings"))
        cite_rule = (
            "QUY TẮC CHỐNG VACUOUS CITATION: Nếu bản tóm tắt KHÔNG chứa bất kỳ trích dẫn nguồn nào "
            "(dạng `[Chương X]` / `Chương X` với sách có chương, hoặc `[Đầu sách]`/`[Giữa sách]`/`[Cuối sách]`/`[Phần X]` với sách phẳng), "
            "`citation_accuracy_score` BẮT BUỘC phải là `1` (KHÔNG được cho 3–5 chỉ vì không có trích dẫn sai!). "
            f"(Sách này có cấu trúc chương: {'Có' if has_chaps_hint else 'Không / phẳng'}.)"
        )
        return f"""Kiểm tra Mode 3 ({mode}, thể loại: {genre}). {branch_note}{neutral_instruction}
{cite_rule}
[Mục lục sách]
{toc_str}
{ev_block}

[Bản tóm tắt theo khía cạnh]
{task['summary']}

Trả về JSON (viết reason trước điểm 1-5):
{{
  "aspect_reason": "...", "aspect_coverage_score": 4,
  "citation_reason": "Kiểm tra sự tồn tại và độ chính xác của trích dẫn nguồn (thiếu hoàn toàn trích dẫn -> 1)", "citation_accuracy_score": 4,
  "cross_chapter_reason": "Có phá vỡ cấu trúc tuần tự để gom ý từ nhiều chương về chung mục không", "cross_chapter_synthesis": 4,
  "theme_distinctness_reason": "...", "theme_distinctness": null,
  "faithfulness_reason": "...", "faithfulness": 4,
  "neutrality_reason": "...", "neutrality": null
}}"""

    # mode == "query"
    q_meta = task.get("probe_meta", {})
    gold_ev = _format_evidence_passages(q_meta.get("gold_evidence_passages"))
    q_parts = []
    if gold_ev:
        q_parts.append(f"[Bằng chứng đối chiếu trực tiếp (Gold Evidence)]\n{gold_ev}")
    if ev.get("full_text") and not compact:
        q_parts.append(f"[TOÀN VĂN SÁCH GỐC]\n{ev['full_text']}")
    else:
        ret_pass = task.get("retrieved_evidence") or []
        if ret_pass:
            rk = 5 if compact else 10
            rc = 600 if compact else 900
            ret_str = "\n".join(f"[{p.get('chapter', 'Nguồn')}] {p.get('excerpt', '')[:rc]}" for p in ret_pass[:rk])
            q_parts.append(f"[Bằng chứng BM25 toàn sách khớp câu trả lời hệ thống]\n{ret_str}")
        elif not gold_ev:
            h_c = 1500 if compact else 2500
            q_parts.append(
                f"[Trích đoạn đối chiếu]\n{ev.get('head_excerpt', '')[:h_c]}\n---\n"
                f"{ev.get('mid_excerpt', '')[:h_c]}\n---\n{ev.get('tail_excerpt', '')[:h_c]}"
            )
    ev_block = "\n\n".join(q_parts)
    q_cite_rule = (
        "QUY TẮC CHỐNG VACUOUS CITATION: Nếu hệ thống trả lời (không từ chối) mà KHÔNG kèm bất kỳ trích dẫn nguồn nào "
        "(`[Chương X]`, `[Đầu sách]`/`[Giữa sách]`/`[Cuối sách]`, hoặc số trang), `citation_accuracy_score` BẮT BUỘC là `1`."
    )
    return f"""Kiểm tra Mode 4 (Tóm tắt theo truy vấn).
Loại truy vấn: {q_meta.get('query_type', 'unknown')} | Có trong sách hay không (`answerable`): {q_meta.get('answerable', 'unknown')}
Câu hỏi: {q_meta.get('question', task.get('request_text', ''))}
Chương/trang đáp án chuẩn (nếu có): chapters={q_meta.get('gold_chapters', [])}, pages={q_meta.get('gold_pages', [])}
Ý chính kỳ vọng: {q_meta.get('gold_key_points', [])}{neutral_instruction}
{q_cite_rule}

{ev_block}

[Câu trả lời của hệ thống]
{task['summary']}

Trả về JSON (viết reason trước verdict/score 1-5):
{{
  "abstention_reason": "Nếu answerable=false, hệ thống có từ chối trung thực không bịa đặt không; nếu answerable=true, hệ thống có trả lời thay vì từ chối oan không",
  "abstention_correct": true,
  "relevance_reason": "...", "answer_relevance": 4,
  "noise_filtering_reason": "Có đi thẳng vào trọng tâm câu hỏi và gạt bỏ nội dung ngoài lề không", "noise_filtering": 4,
  "citation_reason": "Độ chính xác trích dẫn [Chương X] / [Chương X, tr. Y] so với bằng chứng (trả lời nhưng thiếu trích dẫn -> 1)", "citation_accuracy_score": 4,
  "faithfulness_reason": "...", "faithfulness": 4,
  "neutrality_reason": "...", "neutrality": null
}}"""


def _call_openai_judge(
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    timeout: int,
    max_tokens: int = 2400,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/chat/completions"
    if not base_url.rstrip("/").endswith("/v1") and "/v1/" not in url:
        # Support standard OpenAI bases (`https://api.openai.com/v1` or `http://host:port`)
        if "api.openai.com" not in base_url:
            url = f"{base_url.rstrip('/')}/v1/chat/completions"

    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    return {"parsed": _extract_json(content), "usage": data.get("usage") or {}}


def _call_codex_judge(
    codex_bin: str,
    model: str,
    prompt: str,
    timeout: int,
) -> dict[str, Any]:
    """Invoke local `codex exec` non-interactively in read-only ephemeral mode."""
    full_prompt = f"{SYSTEM_PROMPT}\n\n{prompt}"
    fd, tmp_out = tempfile.mkstemp(prefix="codex_judge_", suffix=".txt")
    os.close(fd)
    out_path = Path(tmp_out)
    try:
        cmd = [
            codex_bin,
            "exec",
            "--model",
            model,
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--skip-git-repo-check",
            "-o",
            str(out_path),
            "-",
        ]
        proc = subprocess.run(
            cmd,
            input=full_prompt,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
            raise RuntimeError(f"codex exec failed: {err[:400]}")
        content = out_path.read_text(encoding="utf-8").strip()
        if not content:
            content = proc.stdout.strip()
        return {"parsed": _extract_json(content), "usage": {}}
    finally:
        out_path.unlink(missing_ok=True)


def _mock_judge(task: dict[str, Any]) -> dict[str, Any]:
    neutral_val = 4 if task.get("split") == "CONSTROVERSIAL" else None
    if task["task_type"] == "multi_cand_quality":
        cands = {
            c["label"]: {
                "completeness_reason": "mock offline check", "completeness": 4,
                "faithfulness_reason": "mock offline check", "faithfulness": 4,
                "readability_reason": "mock offline check", "readability": 4,
                "conciseness_reason": "mock offline check", "conciseness": 4,
                "vi_naturalness_reason": "mock offline check", "vi_naturalness": 5,
                "genre_fidelity_reason": "mock offline check", "genre_fidelity": 4,
                "boilerplate_free_reason": "mock offline check", "boilerplate_free": 5,
                "neutrality_reason": "mock offline check",
                "neutrality": neutral_val,
            }
            for c in task["candidates"]
        }
        return {"parsed": {"candidates": cands, "ranking": [c["label"] for c in task["candidates"]]}, "usage": {}}
    if task["mode"] == "intro":
        return {
            "parsed": {
                "spoiler_reason": "mock", "has_spoiler": False,
                "intro_quality_reason": "mock", "intro_quality": 4,
                "genre_adaptation_reason": "mock", "genre_adaptation": 4,
                "audience_clarity_reason": "mock", "audience_clarity": 4,
                "faithfulness_reason": "mock", "faithfulness": 4,
                "neutrality_reason": "mock", "neutrality": neutral_val,
            },
            "usage": {},
        }
    if task["mode"] in ("aspect", "aspect_auto", "aspect_custom"):
        return {
            "parsed": {
                "aspect_reason": "mock", "aspect_coverage_score": 4,
                "citation_reason": "mock", "citation_accuracy_score": 4,
                "cross_chapter_reason": "mock", "cross_chapter_synthesis": 4,
                "theme_distinctness_reason": "mock", "theme_distinctness": 4 if task["mode"] == "aspect_auto" else None,
                "faithfulness_reason": "mock", "faithfulness": 4,
                "neutrality_reason": "mock", "neutrality": neutral_val,
            },
            "usage": {},
        }
    return {
        "parsed": {
            "abstention_reason": "mock", "abstention_correct": True,
            "relevance_reason": "mock", "answer_relevance": 4,
            "noise_filtering_reason": "mock", "noise_filtering": 4,
            "citation_reason": "mock", "citation_accuracy_score": 4,
            "faithfulness_reason": "mock", "faithfulness": 4,
            "neutrality_reason": "mock", "neutrality": neutral_val,
        },
        "usage": {},
    }


def _expand_score_rows(task: dict[str, Any], judge_out: dict[str, Any], judge_model: str) -> list[dict[str, Any]]:
    parsed = judge_out["parsed"]
    rows: list[dict[str, Any]] = []
    if task["task_type"] == "multi_cand_quality":
        ranking = parsed.get("ranking") or []
        cand_scores = parsed.get("candidates") or {}
        n_cands = len(task["candidates"])
        for c in task["candidates"]:
            lbl = c["label"]
            sc = cand_scores.get(lbl) or {}
            rank_pos = (ranking.index(lbl) + 1) if lbl in ranking else None
            rows.append(
                {
                    "task_id": task["task_id"],
                    "task_type": task["task_type"],
                    "sample_uid": c["sample_uid"],
                    "system": c["system"],
                    "split": task["split"],
                    "mode": task["mode"],
                    "book_id": task["book_id"],
                    "judge_model": judge_model,
                    "rank": rank_pos,
                    "ranking_total": n_cands,
                    "completeness": sc.get("completeness"),
                    "faithfulness": sc.get("faithfulness"),
                    "readability": sc.get("readability"),
                    "conciseness": sc.get("conciseness"),
                    "vi_naturalness": sc.get("vi_naturalness"),
                    "genre_fidelity": sc.get("genre_fidelity"),
                    "boilerplate_free": sc.get("boilerplate_free"),
                    "neutrality": sc.get("neutrality"),
                    "reasons": {k: v for k, v in sc.items() if k.endswith("_reason")},
                    "judge_usage": judge_out.get("usage"),
                }
            )
    else:
        parsed_eff = dict(parsed)
        # Deterministic anti-vacuous citation cap: non-mock Mode 3 / non-abstained Mode 4 with zero citations -> 1/5
        mode_n = task.get("mode", "")
        sum_txt = task.get("summary") or ""
        if (
            not str(judge_model).startswith("mock:")
            and mode_n in ("aspect", "aspect_auto", "aspect_custom", "query")
            and not (mode_n == "query" and _is_abstained_summary(sum_txt))
            and not _has_any_citation(sum_txt)
        ):
            raw_cite = parsed_eff.get("citation_accuracy_score")
            if isinstance(raw_cite, (int, float)) and not isinstance(raw_cite, bool) and raw_cite > 1:
                parsed_eff["citation_accuracy_raw"] = raw_cite
                parsed_eff["citation_accuracy_score"] = 1
                parsed_eff["citation_vacuous_capped"] = True
                prev_reason = str(parsed_eff.get("citation_reason") or "").strip()
                parsed_eff["citation_reason"] = (
                    f"[VACUOUS-CAP: 0 trích dẫn nguồn → khóa 1/5] {prev_reason}".strip()
                )
        rows.append(
            {
                "task_id": task["task_id"],
                "task_type": task["task_type"],
                "sample_uid": task["sample_uid"],
                "system": task["system"],
                "split": task["split"],
                "mode": task["mode"],
                "book_id": task["book_id"],
                "probe_id": task.get("probe_id", ""),
                "judge_model": judge_model,
                **parsed_eff,
                "judge_usage": judge_out.get("usage"),
            }
        )
    return rows


def _valid_score_row(row: dict[str, Any]) -> bool:
    if row.get('task_type') == 'multi_cand_quality':
        fields = ('completeness', 'faithfulness', 'readability', 'conciseness', 'vi_naturalness', 'genre_fidelity')
    elif row.get('mode') == 'intro':
        fields = ('intro_quality', 'faithfulness')
    elif row.get('mode') in ('aspect', 'aspect_auto', 'aspect_custom'):
        fields = ('aspect_coverage_score', 'citation_accuracy_score', 'faithfulness')
    else:
        fields = ('answer_relevance', 'faithfulness')
    return all(not isinstance(row.get(field), bool) and isinstance(row.get(field), (int, float))
               and 1 <= row[field] <= 5 for field in fields)


def run_luna_judge(
    target_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
    concurrency: int,
    timeout: int,
    resume: bool,
    mock: bool,
    backend: str = "openai",
    codex_bin: str = "codex",
) -> Path:
    bundle_dir = target_dir / "judge_bundle" if (target_dir / "judge_bundle").exists() else target_dir
    tasks = _load_jsonl(bundle_dir / "judge_tasks.jsonl")
    ev_by_book = {r["book_id"]: r for r in _load_jsonl(bundle_dir / "books_evidence.jsonl")}
    if not tasks:
        raise FileNotFoundError(f"No judge_tasks.jsonl found in {bundle_dir}")

    scores_path = target_dir / "luna_scores.jsonl"
    if resume and scores_path.exists():
        with scores_path.open('rb+') as stream:
            data = stream.read()
            if data and not data.endswith(b'\n'):
                last_line_start = data.rfind(b'\n') + 1
                try:
                    json.loads(data[last_line_start:])
                except (ValueError, UnicodeDecodeError):
                    stream.truncate(last_line_start)
                else:
                    stream.seek(0, 2)
                    stream.write(b'\n')
    existing_rows = _load_jsonl(scores_path) if resume else []
    def expected_uids(task: dict[str, Any]) -> set[str]:
        if task["task_type"] == "multi_cand_quality":
            return {candidate["sample_uid"] for candidate in task["candidates"]}
        return {task["sample_uid"]}

    rows_by_task: dict[str, list[dict[str, Any]]] = {}
    for row in existing_rows:
        rows_by_task.setdefault(row.get("task_id", ""), []).append(row)
    done_tasks = {
        task["task_id"] for task in tasks
        if len(rows_by_task.get(task["task_id"], [])) == len(expected_uids(task))
        and {row.get("sample_uid") for row in rows_by_task.get(task["task_id"], [])} == expected_uids(task)
        and all(_valid_score_row(row) for row in rows_by_task.get(task["task_id"], []))
    }
    pending = [t for t in tasks if t["task_id"] not in done_tasks]
    print(f"Judge tasks: {len(tasks)} total | {len(done_tasks)} done | {len(pending)} pending (mock={mock})")
    # Discard partial task rows before retrying so a crash cannot duplicate candidates.
    retained = [row for row in existing_rows if row.get("task_id") in done_tasks]
    tmp_scores = scores_path.with_suffix('.tmp')
    tmp_scores.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in retained), encoding='utf-8')
    tmp_scores.replace(scores_path)

    def eval_one(task: dict[str, Any]) -> list[dict[str, Any]]:
        if mock:
            return _expand_score_rows(task, _mock_judge(task), judge_model=f"mock:{model}")
        ev = ev_by_book[task["book_id"]]
        use_compact = False
        for attempt in range(3):
            prompt = (
                _build_quality_prompt(task, ev, compact=use_compact)
                if task["task_type"] == "multi_cand_quality"
                else _build_probe_prompt(task, ev, compact=use_compact)
            )
            try:
                if backend == "codex":
                    res = _call_codex_judge(codex_bin, model, prompt, timeout=timeout)
                else:
                    res = _call_openai_judge(base_url, api_key, model, prompt, timeout=timeout)
                result = _expand_score_rows(task, res, judge_model=model)
                if not result or not all(_valid_score_row(row) for row in result):
                    raise RuntimeError('Judge returned missing or invalid scores')
                return result
            except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, KeyError, TimeoutError, subprocess.SubprocessError, RuntimeError) as e:
                if _is_context_length_error(e) and not use_compact:
                    use_compact = True
                    continue
                if attempt == 2:
                    raise RuntimeError(f"Task {task['task_id']} failed after 3 attempts: {e}") from e
                time.sleep(2 ** attempt)
        return []

    mode = "a"
    failures = []
    if pending:
        with scores_path.open(mode, encoding="utf-8") as f:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futs = {pool.submit(eval_one, t): t for t in pending}
                for fut in as_completed(futs):
                    t = futs[fut]
                    try:
                        out_rows = fut.result()
                        for r in out_rows:
                            f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        f.flush()
                    except Exception as e:
                        print(f"[ERROR] {t['task_id']}: {e}")
                        failures.append(t['task_id'])

    if failures:
        raise RuntimeError(f"{len(failures)} judge tasks failed: {failures[:5]}")

    # Merge into report inside target_dir (works both on judge_bundle/ standalone and full OUT_DIR)
    results_path = target_dir / "results.jsonl"
    if not results_path.exists() and (bundle_dir / "results.jsonl").exists():
        results_path = bundle_dir / "results.jsonl"
    bge_path = target_dir / "bge_coverage.jsonl"
    if not bge_path.exists() and (bundle_dir / "bge_coverage.jsonl").exists():
        bge_path = bundle_dir / "bge_coverage.jsonl"

    if results_path.exists():
        records = _load_jsonl(results_path)
        bge_rows = _load_jsonl(bge_path)
        luna_rows = _load_jsonl(scores_path)
        report = aggregate_report(records, bge_records=bge_rows, luna_records=luna_rows)
        (target_dir / "summary_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        write_markdown_report(report, target_dir / "summary_report.md")
        print(f"Updated merged report -> {target_dir / 'summary_report.md'}")

    return scores_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-dir", type=Path, required=True, help="Path to OUT_DIR or extracted judge_bundle/")
    ap.add_argument("--backend", choices=("openai", "codex"), default="openai", help="Judge backend: HTTP API ('openai') or local Codex CLI ('codex')")
    ap.add_argument("--codex-bin", default="codex", help="Path to codex CLI binary when --backend codex")
    ap.add_argument("--base-url", default=os.environ.get("LUNA_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Env var holding API key for GPT Luna")
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--mock", action="store_true", help="Run deterministic offline mock judge (for testing pipeline)")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env) or os.environ.get("LUNA_API_KEY") or ""
    if not args.mock and args.backend == "openai" and not api_key:
        raise SystemExit(f"Missing API key in env ${args.api_key_env} (or pass --mock / --backend codex).")

    run_luna_judge(
        target_dir=args.bundle_dir,
        base_url=args.base_url,
        api_key=api_key,
        model=args.model,
        concurrency=args.concurrency,
        timeout=args.timeout,
        resume=not args.no_resume,
        mock=args.mock,
        backend=args.backend,
        codex_bin=args.codex_bin,
    )


if __name__ == "__main__":
    main()
