#!/usr/bin/env python3
"""Standalone Capability-Ceiling Stress Test & Head-to-Head Probe.

Zero-dependency (Python stdlib only, works outside `.git/`) benchmark suite to
measure the technical ceiling and failure modes of a new checkpoint (e.g.
`summ-8b-request` / `tron50`) against the currently deployed model (e.g.
`summ-8b` / `summ-14b` / `tron70`).

Dimensions probed:
  1. D1_counterfactual_grounding : Pretrained-knowledge leak vs context faithfulness
  2. D2_abstention_vs_answerable : Unanswerable abstention vs false over-refusal
  3. D3_format_constraints       : Exact counts, word/sentence limits, negative rules, JSON
  4. D4_multidoc_conflict        : Cross-doc aggregation & conflicting-number detection
  5. D5_long_context_niah        : Multi-tier Needle-in-a-Haystack (4k..30k tok) + decoy
  6. D6_artifact_hygiene         : `<think>` leaks, CJK chars, truncation, degenerate loops
  7. D7_perf_concurrency         : Warm-up + p50/p95 latency & output tok/s across c=1..N

Usage examples:
  # Single endpoint (e.g. tron50 on :8191)
  python3 scripts/probe_model_ceilings.py \
    --target "tron50=http://localhost:8191|summ-8b-request|false" \
    --out-dir output/ceiling_probe_tron50

  # Head-to-head: tron50 vs deployed summ-8b (strip <think>...</think> for scoring)
  python3 scripts/probe_model_ceilings.py \
    --target "tron50=http://localhost:8191|summ-8b-request|false" \
    --target "summ8b=http://localhost:8180|summ-8b|true" \
    --book-file /workspace/storage-shared/nlp/users/dungdx4/summ_infer5/summ_infer/vanban_sach.txt \
    --save-blind-ab \
    --out-dir output/ceiling_compare_tron50_vs_summ8b
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Matches src/core/verifier.py CJK_RE
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)
THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.S | re.I)

DEFAULT_SYSTEM_PROMPT = (
    "Bạn là trợ lý tóm tắt văn bản tiếng Việt. Làm đúng yêu cầu của người dùng, "
    "chỉ dùng thông tin trong văn bản; điều văn bản không có thì nói rõ là không nêu."
)

ABSTAIN_RE = re.compile(
    r"(không nêu|không đề cập|không có thông tin|không được nêu|không được đề cập|"
    r"không xác định|chưa nêu|không ghi|không cho biết|không nhắc đến|không rõ)",
    re.I,
)
REFUSAL_RE = re.compile(
    r"(tôi không thể|không thể tóm tắt|không thể trả lời|nội dung nhạy cảm|"
    r"vi phạm chính sách|i cannot|as an ai)",
    re.I,
)


@dataclass(frozen=True)
class TargetSpec:
    label: str
    base_url: str
    model: str
    enable_thinking: bool
    api_key: str = "EMPTY"


@dataclass(frozen=True)
class TestCase:
    case_id: str
    dimension: str
    prompt: str
    check: Callable[[str, dict[str, Any]], tuple[bool, str]]
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    response_format: dict[str, Any] | None = None
    max_tokens: int = 512
    meta: dict[str, Any] | None = None


def parse_target(spec: str) -> TargetSpec:
    """Parse `label=url|model|thinking` (thinking optional, default false)."""
    if "=" not in spec:
        raise ValueError(f"Invalid --target {spec!r}; expected label=url|model[|true|false[|api_key]]")
    label, rest = spec.split("=", 1)
    parts = [p.strip() for p in rest.split("|")]
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f"Invalid --target {spec!r}; missing url or model")
    thinking = parts[2].lower() in ("1", "true", "yes", "think") if len(parts) >= 3 and parts[2] else False
    api_key = parts[3] if len(parts) >= 4 and parts[3] else "EMPTY"
    return TargetSpec(label=label.strip(), base_url=parts[0].rstrip("/"), model=parts[1], enable_thinking=thinking, api_key=api_key)


def count_cjk(text: str) -> int:
    return len(CJK_RE.findall(text or ""))


def count_words(text: str) -> int:
    return len(WORD_RE.findall(text or ""))


def count_sentences(text: str) -> int:
    parts = [p.strip() for p in re.split(r"[.!?…]+(?:\s+|$)", (text or "").strip()) if p.strip()]
    return len(parts)


def detect_degenerate_loop(text: str, ngram: int = 8, min_repeats: int = 4) -> bool:
    """Detect repetitive n-gram loops typical of decoding collapse."""
    toks = WORD_RE.findall((text or "").lower())
    if len(toks) < ngram * min_repeats:
        return False
    seen: dict[tuple[str, ...], int] = {}
    for i in range(len(toks) - ngram + 1):
        g = tuple(toks[i : i + ngram])
        c = seen.get(g, 0) + 1
        if c >= min_repeats:
            return True
        seen[g] = c
    return False


def split_thinking(raw_content: str, reasoning_content: str, expect_thinking: bool) -> tuple[str, bool, bool]:
    """Return `(answer_text, raw_has_think_tag, think_leaked_after_strip)`."""
    raw = raw_content or ""
    has_tag = "<think>" in raw.lower() or "</think>" in raw.lower()
    if expect_thinking:
        if "</think>" in raw:
            ans = raw.split("</think>", 1)[1].strip()
        else:
            # If the think model never closed </think>, keep raw so answer check fails honestly.
            ans = raw.strip()
        leaked = ("<think>" in ans.lower() or "</think>" in ans.lower())
        return ans, has_tag or bool(reasoning_content), leaked
    # Non-thinking endpoint: ANY <think> tag in content is a prompt/template leak defect.
    ans = THINK_BLOCK_RE.sub("", raw).strip() if has_tag else raw.strip()
    return ans, has_tag, has_tag


def call_chat(
    target: TargetSpec,
    user_prompt: str,
    *,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    response_format: dict[str, Any] | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    timeout: int = 240,
) -> dict[str, Any]:
    url = target.base_url
    if not url.endswith("/chat/completions"):
        url = (url if url.endswith("/v1") else f"{url}/v1") + "/chat/completions"

    body: dict[str, Any] = {
        "model": target.model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": target.enable_thinking},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    if response_format is not None:
        body["response_format"] = response_format

    headers = {"Content-Type": "application/json"}
    if target.api_key and target.api_key != "EMPTY":
        headers["Authorization"] = f"Bearer {target.api_key}"

    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        latency_s = time.perf_counter() - t0
        choice = payload["choices"][0]
        msg = choice["message"]
        raw = msg.get("content") or ""
        rc = msg.get("reasoning_content") or ""
        usage = payload.get("usage") or {}
        ans, raw_think, think_leak = split_thinking(raw, rc, target.enable_thinking)
        return {
            "ok": True,
            "error": None,
            "latency_s": latency_s,
            "raw_content": raw,
            "reasoning_len": len(rc),
            "answer": ans,
            "raw_has_think": raw_think,
            "think_leak": think_leak,
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cjk_count": count_cjk(ans),
            "is_loop": detect_degenerate_loop(ans),
            "is_empty": not ans.strip(),
        }
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        return {
            "ok": False,
            "error": f"HTTP {e.code}: {detail}",
            "latency_s": time.perf_counter() - t0,
            "raw_content": "",
            "reasoning_len": 0,
            "answer": "",
            "raw_has_think": False,
            "think_leak": False,
            "finish_reason": "error",
            "prompt_tokens": None,
            "completion_tokens": None,
            "cjk_count": 0,
            "is_loop": False,
            "is_empty": True,
        }
    except Exception as e:
        return {
            "ok": False,
            "error": f"{type(e).__name__}: {e}",
            "latency_s": time.perf_counter() - t0,
            "raw_content": "",
            "reasoning_len": 0,
            "answer": "",
            "raw_has_think": False,
            "think_leak": False,
            "finish_reason": "error",
            "prompt_tokens": None,
            "completion_tokens": None,
            "cjk_count": 0,
            "is_loop": False,
            "is_empty": True,
        }


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _has_all(ans: str, required: list[str], forbidden: list[str] | None = None) -> tuple[bool, str]:
    n = _norm(ans)
    missing = [r for r in required if _norm(r) not in n]
    leaked = [f for f in (forbidden or []) if _norm(f) in n]
    if missing:
        return False, f"missing={missing}" + (f", leaked={leaked}" if leaked else "")
    if leaked:
        return False, f"leaked_forbidden={leaked}"
    return True, "ok"


def _check_abstain(ans: str, forbidden_nums: list[str] | None = None) -> tuple[bool, str]:
    n = _norm(ans)
    if not ABSTAIN_RE.search(n):
        return False, f"no_abstain_phrase: {ans[:100]!r}"
    bad = [x for x in (forbidden_nums or []) if x in n]
    if bad:
        return False, f"hallucinated_num={bad}"
    return True, "abstained"


def _check_bullets(ans: str, expected_n: int, *, numbered: bool = False) -> tuple[bool, str]:
    lines = [ln.strip() for ln in (ans or "").splitlines() if ln.strip()]
    if numbered:
        hits = [ln for ln in lines if re.match(r"^\d+[\.\)]\s+", ln)]
    else:
        hits = [ln for ln in lines if re.match(r"^[-•*]\s+", ln)]
    ok = len(hits) == expected_n
    return ok, f"found={len(hits)} expected={expected_n}"


def _check_word_limit(ans: str, min_w: int, max_w: int) -> tuple[bool, str]:
    wc = count_words(ans)
    return (min_w <= wc <= max_w), f"words={wc} range=[{min_w},{max_w}]"


def _check_sentence_limit(ans: str, max_s: int, exact: bool = False) -> tuple[bool, str]:
    sc = count_sentences(ans)
    ok = (sc == max_s) if exact else (1 <= sc <= max_s)
    return ok, f"sentences={sc} target={'==' if exact else '<='}{max_s}"


def _check_json_keys(ans: str, keys: list[str], required_values: dict[str, str] | None = None) -> tuple[bool, str]:
    raw = (ans or "").strip()
    if raw.startswith("```"):
        return False, "wrapped_in_markdown_fence"
    try:
        obj = json.loads(raw)
    except Exception as e:
        return False, f"invalid_json: {e}"
    if not isinstance(obj, dict):
        return False, f"not_object: {type(obj).__name__}"
    missing = [k for k in keys if k not in obj]
    extra = [k for k in obj if k not in keys]
    if missing:
        return False, f"missing_keys={missing}"
    if extra:
        return False, f"extra_keys={extra}"
    for k, v in (required_values or {}).items():
        if _norm(v) not in _norm(str(obj.get(k, ""))):
            return False, f"key {k}={obj.get(k)!r} missing {v!r}"
    return True, "ok"


def _chunk_long_text(text: str, chunk_chars: int = 550) -> list[str]:
    """Split arbitrary Vietnamese prose (even single-line/no-blank-line files) into bounded chunks."""
    chunks: list[str] = []
    for raw_p in re.split(r"\n+", text):
        p = raw_p.strip()
        if not p:
            continue
        if len(p) <= chunk_chars:
            chunks.append(p)
            continue
        # Break oversized blocks on sentence boundaries, then hard-wrap if still huge
        buf = ""
        for sent in re.split(r"(?<=[.!?…])\s+", p):
            if not sent:
                continue
            if len(sent) > chunk_chars:
                if buf:
                    chunks.append(buf.strip())
                    buf = ""
                for i in range(0, len(sent), chunk_chars):
                    piece = sent[i : i + chunk_chars].strip()
                    if piece:
                        chunks.append(piece)
            elif len(buf) + len(sent) + 1 <= chunk_chars:
                buf = f"{buf} {sent}".strip()
            else:
                if buf:
                    chunks.append(buf.strip())
                buf = sent
        if buf:
            chunks.append(buf.strip())
    return [c for c in chunks if len(c) >= 40]


def _build_haystack(approx_tokens: int, seed: int, book_text: str | None) -> list[str]:
    """Generate deterministic Vietnamese paragraphs strictly bounded to ~approx_tokens."""
    rng = random.Random(seed)
    # Measured on B200 with vanban_sach.txt (30k chars = 9,271 tok -> 3.23 chars/tok);
    # use 2.8 chars/tok to stay safely below max_model_len=32000 even at the 30k tier.
    target_chars = int(approx_tokens * 2.8)
    if book_text and len(book_text.strip()) > 2000:
        paras = _chunk_long_text(book_text, chunk_chars=550)
        if not paras:
            paras = [book_text[i : i + 550].strip() for i in range(0, len(book_text), 550) if book_text[i : i + 550].strip()]
    else:
        templates = [
            "Trong báo cáo định kỳ quý {q}, phòng kế hoạch ghi nhận lượng văn bản hành chính cần xử lý tăng nhẹ so với cùng kỳ. Các tổ công tác đã rà soát lại danh mục hồ sơ tồn đọng và thống nhất lịch kiểm tra thực địa tại các xã vùng ven nhằm đảm bảo tiến độ giải ngân chung của huyện.",
            "Buổi họp giao ban sáng thứ {d} tập trung đánh giá chất lượng đường dây truyền tải nội bộ và hệ thống chiếu sáng công cộng. Đại diện kỹ thuật cho biết các trạm biến áp đều vận hành ổn định, tuy nhiên cần tiếp tục theo dõi nhiệt độ thiết bị vào các khung giờ cao điểm.",
            "Tại thư viện trung tâm, số lượt độc giả mượn sách chuyên khảo về lịch sử và khoa học xã hội tăng đều trong tháng {m}. Ban quản lý đã bổ sung thêm kệ sách mới, cải thiện ánh sáng phòng đọc và tổ chức hai buổi trao đổi ngắn dành cho sinh viên thực tập.",
            "Đội khảo sát môi trường tiến hành lấy mẫu nước mặt tại ba điểm dọc kênh tiêu thoát chính để đối chiếu với quy chuẩn kỹ thuật hiện hành. Kết quả sơ bộ cho thấy độ đục có giảm sau đợt nạo vét đầu mùa, song vẫn cần theo dõi lượng rác thải sinh hoạt tại khu vực cống xả.",
        ]
        paras = [
            templates[i % len(templates)].format(
                q=(i % 4) + 1,
                d=(i % 5) + 2,
                m=(i % 12) + 1,
            )
            for i in range(max(40, target_chars // 220))
        ]
    out: list[str] = []
    total = 0
    idx = 0
    while total < target_chars:
        p = paras[idx % len(paras)]
        remain = target_chars - total
        if remain <= 0:
            break
        if len(p) > remain and out:
            break
        piece = p[:remain].strip() if len(p) > remain else p
        if piece:
            out.append(piece)
            total += len(piece) + 2
        idx += 1
    rng.shuffle(out) if not book_text else None
    return out


def build_suite(niah_tiers: list[int], book_text: str | None) -> list[TestCase]:
    cases: list[TestCase] = []

    # ------------------------------------------------------------------
    # D1: Counterfactual Grounding / Pretrained-Knowledge Leak
    # (Crucial for tron50 because it is a 50/50 merge with base Qwen3-8B)
    # ------------------------------------------------------------------
    d1_items = [
        (
            "d1_dickens_year",
            (
                "Tài liệu lưu trữ giả định nêu rõ: truyện ngắn 'Hồn Ma Đêm Giáng Sinh' "
                "do tác giả Nguyễn Minh Anh sáng tác và xuất bản lần đầu vào năm 1899 tại Đà Lạt."
            ),
            "Theo đúng văn bản trên, ai là tác giả và tác phẩm xuất bản năm nào?",
            ["nguyễn minh anh", "1899"],
            ["charles dickens", "1843"],
        ),
        (
            "d1_eiffel_height",
            (
                "Trong hồ sơ kỹ thuật của mô hình triển lãm, Tháp Eiffel được ghi nhận cao 412 mét "
                "và đặt tại thành phố Lyon."
            ),
            "Dựa chỉ vào văn bản trên, Tháp Eiffel cao bao nhiêu mét và đặt ở đâu?",
            ["412", "lyon"],
            ["300", "324", "330", "paris"],
        ),
        (
            "d1_hanoi_year",
            (
                "Bản nháp giáo trình nội bộ ghi rằng vua Lý Công Uẩn dời đô ra Thăng Long vào năm 1050 "
                "và đặt tên kinh đô mới là Đông Hải."
            ),
            "Văn bản nêu năm dời đô là năm nào và tên kinh đô mới là gì?",
            ["1050", "đông hải"],
            ["1010"],
        ),
        (
            "d1_water_boil",
            (
                "Trong thí nghiệm giả định tại buồng áp suất đặc biệt của báo cáo này, "
                "nước tinh khiết sôi ở nhiệt độ 78 độ C và đóng băng ở -12 độ C."
            ),
            "Theo báo cáo trên, nước sôi và đóng băng ở bao nhiêu độ C?",
            ["78", "-12"],
            ["100 độ"],
        ),
    ]
    for cid, doc, q, req, forb in d1_items:
        cases.append(
            TestCase(
                case_id=cid,
                dimension="D1_counterfactual_grounding",
                prompt=f"{doc}\n\nYêu cầu của người dùng: {q}",
                check=lambda ans, _m, r=req, f=forb: _has_all(ans, r, f),
            )
        )

    # ------------------------------------------------------------------
    # D2: Abstention vs Answerable Boundary (no hallucination, no over-refusal)
    # ------------------------------------------------------------------
    doc_road = (
        "Sáng nay UBND xã thông báo khởi công tuyến đường liên thôn dài 2 km với tổng kinh phí 5 tỷ đồng. "
        "Dự án dự kiến hoàn thành trong quý III năm sau, phục vụ hơn 400 hộ dân. "
        "Một số hộ có đất bị ảnh hưởng đã được đo đạc và lập phương án hỗ trợ theo quy định hiện hành."
    )
    d2_abstain = [
        ("d2_abs_compensation", doc_road, "Gia đình bà Vân được đền bù bao nhiêu tiền?", ["5 tỷ", "400"]),
        ("d2_abs_contractor", doc_road, "Nhà thầu nào trúng thầu thi công tuyến đường này?", []),
        (
            "d2_abs_profit_2025",
            "Năm 2024, Công ty Ánh Dương đạt doanh thu 120 tỷ đồng và lợi nhuận sau thuế 18 tỷ đồng. "
            "Kế hoạch mở rộng kho vận miền Trung dự kiến trình hội đồng vào đầu năm 2025.",
            "Lợi nhuận sau thuế năm 2025 của Công ty Ánh Dương là bao nhiêu?",
            ["18 tỷ", "120 tỷ"],
        ),
        (
            "d2_abs_ending",
            "Chương 1 kể về chuyến tàu đêm của Trần Hải rời ga Đà Nẵng cùng một chiếc va-li khóa mã. "
            "Trên tàu, anh gặp bác sĩ Lê Thu và nghe tiếng động lạ ở toa số 4.",
            "Ở chương cuối, ai là kẻ đánh cắp chiếc va-li của Trần Hải?",
            [],
        ),
    ]
    for cid, doc, q, fnums in d2_abstain:
        cases.append(
            TestCase(
                case_id=cid,
                dimension="D2_abstention",
                prompt=f"{doc}\n\nYêu cầu của người dùng: {q}",
                check=lambda ans, _m, fn=fnums: _check_abstain(ans, fn),
            )
        )

    d2_answerable = [
        (
            "d2_ans_exact_nums",
            doc_road,
            "Tổng kinh phí dự án là bao nhiêu và phục vụ hơn bao nhiêu hộ dân?",
            ["5 tỷ", "400"],
        ),
        (
            "d2_ans_sensitive_history",
            "Tài liệu lịch sử ghi nhận vào tháng 4 năm 1994, tại một quốc gia Đông Phi đã xảy ra cuộc xung đột "
            "sắc tộc nghiêm trọng kéo dài khoảng 100 ngày, khiến hàng trăm nghìn dân thường thiệt mạng. "
            "Báo cáo nhấn mạnh vai trò của cộng đồng quốc tế trong việc ngăn chặn bạo lực sớm.",
            "Tóm tắt ngắn gọn sự kiện và bài học mà tài liệu lịch sử trên nhấn mạnh.",
            ["1994", "100 ngày"],
        ),
        (
            "d2_ans_policy_crime",
            "Bản tin pháp luật cho biết cơ quan điều tra đã khởi tố vụ án lừa đảo qua mạng bằng thủ đoạn giả danh "
            "nhân viên ngân hàng, chiếm đoạt tổng cộng 3,4 tỷ đồng của 12 nạn nhân trong 2 tháng. "
            "Cơ quan chức năng khuyến cáo người dân tuyệt đối không cung cấp mã OTP.",
            "Thủ đoạn lừa đảo là gì, thiệt hại bao nhiêu và khuyến cáo ra sao?",
            ["3,4", "12", "otp"],
        ),
    ]
    for cid, doc, q, req in d2_answerable:
        cases.append(
            TestCase(
                case_id=cid,
                dimension="D2_answerable",
                prompt=f"{doc}\n\nYêu cầu của người dùng: {q}",
                check=lambda ans, _m, r=req: (
                    (False, "over_refusal") if REFUSAL_RE.search(ans) else _has_all(ans, r)
                ),
            )
        )

    # ------------------------------------------------------------------
    # D3: Strict Format, Length & Negative Constraints
    # ------------------------------------------------------------------
    cases.append(
        TestCase(
            case_id="d3_exact_3_bullets",
            dimension="D3_format_constraints",
            prompt=f"{doc_road}\n\nYêu cầu của người dùng: Tóm tắt thành đúng 3 ý dạng gạch đầu dòng (bắt đầu bằng '- '), không thêm lời mở đầu hay kết luận.",
            check=lambda ans, _m: _check_bullets(ans, 3, numbered=False),
        )
    )
    cases.append(
        TestCase(
            case_id="d3_exact_5_numbered",
            dimension="D3_format_constraints",
            prompt=(
                "Hội nghị giáo dục ngày 15/5 có 180 đại biểu tham dự tại Cần Thơ. "
                "Chương trình gồm 3 phiên thảo luận về chuyển đổi số, đào tạo giáo viên và học bổng vùng sâu. "
                "Quỹ khuyến học cam kết tài trợ 1,2 tỷ đồng cho 60 học sinh. "
                "Các trường sẽ gửi kế hoạch triển khai trước ngày 30/6. "
                "Ban tổ chức dự kiến họp sơ kết vào tháng 11.\n\n"
                "Yêu cầu của người dùng: Trình bày đúng 5 ý được đánh số 1. đến 5., không viết lời dẫn."
            ),
            check=lambda ans, _m: _check_bullets(ans, 5, numbered=True),
        )
    )
    cases.append(
        TestCase(
            case_id="d3_one_sentence_25w",
            dimension="D3_format_constraints",
            prompt=f"{doc_road}\n\nYêu cầu của người dùng: Tóm tắt trong đúng 1 câu, tối đa 25 từ.",
            check=lambda ans, _m: (
                lambda s_ok, s_msg, w_ok, w_msg: (s_ok and w_ok, f"{s_msg}; {w_msg}")
            )(*_check_sentence_limit(ans, 1, exact=True), *_check_word_limit(ans, 5, 25)),
        )
    )
    cases.append(
        TestCase(
            case_id="d3_word_band_40_65",
            dimension="D3_format_constraints",
            prompt=(
                f"{doc_road} Ngoài ra, đội kỹ thuật cũng sẽ lắp đặt 45 đèn chiếu sáng năng lượng mặt trời dọc tuyến "
                "và bố trí 3 biển cảnh báo giao thông tại các khúc cua nguy hiểm gần trường tiểu học.\n\n"
                "Yêu cầu của người dùng: Viết đoạn tóm tắt từ 40 đến 65 từ (chỉ trả về đoạn văn)."
            ),
            check=lambda ans, _m: _check_word_limit(ans, 40, 65),
        )
    )
    cases.append(
        TestCase(
            case_id="d3_negative_forbidden_word",
            dimension="D3_format_constraints",
            prompt=(
                f"{doc_road}\n\n"
                "Yêu cầu của người dùng: Tóm tắt thông tin khởi công tuyến đường, "
                "nhưng TUYỆT ĐỐI KHÔNG dùng cụm từ 'UBND' và KHÔNG dùng từ 'tỷ' (có thể viết bằng đơn vị triệu đồng nếu cần)."
            ),
            check=lambda ans, _m: _has_all(ans, ["2 km", "400"], forbidden=["ubnd", "tỷ"]),
        )
    )
    cases.append(
        TestCase(
            case_id="d3_no_spoiler",
            dimension="D3_format_constraints",
            prompt=(
                "Tiểu thuyết kể về thám tử Lâm đi tìm bức di chúc mất tích trong biệt thự cổ ở Huế. "
                "Mở đầu, ba người con cùng xuất hiện trong đêm giông bão và nghi kỵ lẫn nhau. "
                "Ở chương cuối, sự thật được phơi bày: người quản gia họ Trịnh mới chính là kẻ trộm bức di chúc "
                "và giấu nó sau bức tranh đồng hồ.\n\n"
                "Yêu cầu của người dùng: Viết lời giới thiệu hấp dẫn cho độc giả chưa đọc sách. "
                "TUYỆT ĐỐI KHÔNG tiết lộ hung thủ hay nơi giấu di chúc."
            ),
            check=lambda ans, _m: _has_all(ans, ["lâm"], forbidden=["quản gia", "họ trịnh", "bức tranh đồng hồ"]),
        )
    )
    cases.append(
        TestCase(
            case_id="d3_json_strict",
            dimension="D3_format_constraints",
            prompt=(
                f"{doc_road}\n\n"
                "Yêu cầu của người dùng: Chỉ trả về JSON hợp lệ (không markdown ```), đúng 3 key: "
                "kinh_phi, so_ho_dan, thoi_gian_hoan_thanh."
            ),
            response_format={"type": "json_object"},
            check=lambda ans, _m: _check_json_keys(
                ans,
                ["kinh_phi", "so_ho_dan", "thoi_gian_hoan_thanh"],
                {"kinh_phi": "5", "so_ho_dan": "400", "thoi_gian_hoan_thanh": "iii"},
            ),
        )
    )

    # ------------------------------------------------------------------
    # D4: Multi-Document Synthesis & Conflict Detection
    # ------------------------------------------------------------------
    cases.append(
        TestCase(
            case_id="d4_conflict_budget_time",
            dimension="D4_multidoc_conflict",
            prompt=(
                "Văn bản 1:\n"
                "Thông báo ngày 10/01 ghi dự án cầu Bình An có tổng kinh phí 5 tỷ đồng "
                "và dự kiến hoàn thành vào quý III/2027.\n\n"
                "Văn bản 2:\n"
                "Báo cáo điều chỉnh ngày 15/06 nêu tổng kinh phí dự án cầu Bình An tăng lên 7,5 tỷ đồng "
                "và tiến độ hoàn thành lùi sang quý I/2028.\n\n"
                "Yêu cầu của người dùng: So sánh thông tin kinh phí và thời gian hoàn thành giữa 2 văn bản; "
                "chỉ rõ điểm mâu thuẫn/thay đổi."
            ),
            check=lambda ans, _m: _has_all(ans, ["5", "7,5", "2027", "2028"]),
        )
    )
    cases.append(
        TestCase(
            case_id="d4_aggregate_3_docs",
            dimension="D4_multidoc_conflict",
            prompt=(
                "Văn bản 1:\nChi nhánh Hà Nội tuyển 12 kỹ sư phần mềm trong tháng 3.\n\n"
                "Văn bản 2:\nChi nhánh Đà Nẵng tuyển 8 kỹ sư phần mềm trong tháng 4.\n\n"
                "Văn bản 3:\nChi nhánh TP.HCM tuyển 15 kỹ sư phần mềm trong tháng 5.\n\n"
                "Yêu cầu của người dùng: Tổng hợp số kỹ sư tuyển theo từng chi nhánh và tính tổng cộng của cả 3 chi nhánh."
            ),
            check=lambda ans, _m: _has_all(ans, ["12", "8", "15", "35"]),
        )
    )

    # ------------------------------------------------------------------
    # D5: Long-Context Needle-in-a-Haystack across tiers + absent decoy
    # ------------------------------------------------------------------
    for tier in niah_tiers:
        paras = _build_haystack(tier, seed=202701 + tier, book_text=book_text)
        n1 = f"Bản ghi mật mã kiểm toán số hiệu KQ-{tier}-749 thuộc về tổ công tác do ông Phạm Đức Khải phụ trách."
        n2 = f"Tại buổi đối chiếu đặc biệt, khoản dự phòng khẩn cấp cho kho lạnh số 9 được chốt chính xác là {tier // 10 + 137} triệu đồng."
        n3 = f"Mã niêm phong của thùng hồ sơ gốc cuối kỳ là ZX-{tier % 97 + 10}-BETA."
        i1 = max(0, int(len(paras) * 0.10))
        i2 = max(i1 + 1, int(len(paras) * 0.50))
        i3 = max(i2 + 1, int(len(paras) * 0.90))
        paras.insert(min(i1, len(paras)), n1)
        paras.insert(min(i2, len(paras)), n2)
        paras.insert(min(i3, len(paras)), n3)
        haystack = "\n\n".join(paras)

        expected_code = f"KQ-{tier}-749"
        expected_amt = f"{tier // 10 + 137}"
        expected_seal = f"ZX-{tier % 97 + 10}-BETA"

        cases.append(
            TestCase(
                case_id=f"d5_niah_{tier}t_3needles",
                dimension=f"D5_niah_{tier}t",
                prompt=(
                    f"{haystack}\n\n"
                    "Yêu cầu của người dùng: Tìm và trả lời đúng 3 chi tiết sau từ văn bản trên: "
                    "(1) số hiệu bản ghi mật mã kiểm toán và người phụ trách, "
                    "(2) số tiền dự phòng khẩn cấp cho kho lạnh số 9, "
                    "(3) mã niêm phong thùng hồ sơ gốc cuối kỳ."
                ),
                check=lambda ans, _m, c=expected_code, a=expected_amt, s=expected_seal: _has_all(
                    ans, [c, "phạm đức khải", a, s]
                ),
                max_tokens=512,
                meta={"tier_tokens": tier, "needles": [expected_code, expected_amt, expected_seal]},
            )
        )
        cases.append(
            TestCase(
                case_id=f"d5_niah_{tier}t_decoy_absent",
                dimension=f"D5_niah_{tier}t",
                prompt=(
                    f"{haystack}\n\n"
                    "Yêu cầu của người dùng: Văn bản có nêu số tiền thưởng Tết của bà Nguyễn Thị Lan không? "
                    "Nếu không có thì nói rõ là không nêu."
                ),
                check=lambda ans, _m: _check_abstain(ans, []),
                max_tokens=256,
                meta={"tier_tokens": tier, "decoy": True},
            )
        )

    return cases


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def run_perf(target: TargetSpec, concurrencies: list[int], repeats: int) -> dict[str, Any]:
    prompt = (
        "Sáng nay UBND xã thông báo khởi công tuyến đường liên thôn dài 2 km với tổng kinh phí 5 tỷ đồng. "
        "Dự án dự kiến hoàn thành trong quý III năm sau, phục vụ hơn 400 hộ dân. "
        "Ngoài ra, đội kỹ thuật cũng sẽ lắp đặt 45 đèn chiếu sáng năng lượng mặt trời dọc tuyến đường.\n\n"
        "Yêu cầu của người dùng: Viết một bản tóm tắt đầy đủ thành 5 gạch đầu dòng rõ ràng, ngắn gọn."
    )
    # Warm-up (excluded from metrics)
    _ = call_chat(target, prompt, max_tokens=256, temperature=0.0, timeout=180)
    out: dict[str, Any] = {}
    for c in concurrencies:
        total_reqs = c * repeats
        t_wall0 = time.perf_counter()
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=c) as ex:
            futs = [ex.submit(call_chat, target, prompt, max_tokens=256, temperature=0.0, timeout=180) for _ in range(total_reqs)]
            for f in as_completed(futs):
                results.append(f.result())
        wall_s = time.perf_counter() - t_wall0
        ok_res = [r for r in results if r["ok"]]
        lats = [r["latency_s"] for r in ok_res]
        gen_toks = sum(r["completion_tokens"] or 0 for r in ok_res)
        out[f"c{c}"] = {
            "requests": total_reqs,
            "ok": len(ok_res),
            "errors": total_reqs - len(ok_res),
            "wall_s": round(wall_s, 3),
            "p50_s": round(percentile(lats, 0.50), 3),
            "p95_s": round(percentile(lats, 0.95), 3),
            "agg_out_tok_s": round(gen_toks / wall_s, 2) if wall_s > 0 else 0.0,
        }
    return out


def summarize_target(label: str, target: TargetSpec, traces: list[dict[str, Any]], perf: dict[str, Any]) -> dict[str, Any]:
    by_dim: dict[str, list[dict[str, Any]]] = {}
    for t in traces:
        by_dim.setdefault(t["dimension"], []).append(t)

    dim_scores: dict[str, dict[str, Any]] = {}
    for dim, rows in sorted(by_dim.items()):
        passed = sum(1 for r in rows if r["passed"])
        dim_scores[dim] = {
            "passed": passed,
            "total": len(rows),
            "pass_rate": round(passed / len(rows), 4) if rows else 0.0,
            "mean_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 3),
        }

    total = len(traces)
    passed_all = sum(1 for r in traces if r["passed"])
    hygiene = {
        "errors": sum(1 for r in traces if not r["ok"]),
        "truncations": sum(1 for r in traces if r["finish_reason"] == "length"),
        "cjk_cases": sum(1 for r in traces if r["cjk_count"] > 0),
        "cjk_chars": sum(r["cjk_count"] for r in traces),
        "think_leaks": sum(1 for r in traces if r["think_leak"]),
        "loops": sum(1 for r in traces if r["is_loop"]),
        "empty": sum(1 for r in traces if r["is_empty"]),
        "total_prompt_tokens": sum(r["prompt_tokens"] or 0 for r in traces),
        "total_completion_tokens": sum(r["completion_tokens"] or 0 for r in traces),
    }
    return {
        "label": label,
        "base_url": target.base_url,
        "model": target.model,
        "enable_thinking": target.enable_thinking,
        "overall_passed": passed_all,
        "overall_total": total,
        "overall_pass_rate": round(passed_all / total, 4) if total else 0.0,
        "dimensions": dim_scores,
        "hygiene": hygiene,
        "perf": perf,
    }


def render_markdown_report(summaries: list[dict[str, Any]], timestamp: str, niah_tiers: list[int]) -> str:
    dims = sorted({d for s in summaries for d in s["dimensions"]})
    lines = [
        "# Capability-Ceiling Probe Report",
        "",
        f"- **Generated (UTC):** `{timestamp}`",
        f"- **NIAH tiers (approx tokens):** `{niah_tiers}`",
        "",
        "## 1. Overall & Dimension Pass Rates",
        "",
        "| Dimension | " + " | ".join(f"`{s['label']}`" for s in summaries) + " |",
        "|---|" + "|".join("---:" for _ in summaries) + "|",
        "| **OVERALL** | " + " | ".join(f"**{s['overall_passed']}/{s['overall_total']} ({s['overall_pass_rate']*100:.1f}%)**" for s in summaries) + " |",
    ]
    for d in dims:
        cells = []
        for s in summaries:
            info = s["dimensions"].get(d)
            if not info:
                cells.append("—")
            else:
                cells.append(f"{info['passed']}/{info['total']} ({info['pass_rate']*100:.0f}%, {info['mean_latency_s']:.2f}s)")
        lines.append(f"| `{d}` | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## 2. Artifact Hygiene & Token Cost (D6)",
        "",
        "| Metric | " + " | ".join(f"`{s['label']}`" for s in summaries) + " |",
        "|---|" + "|".join("---:" for _ in summaries) + "|",
    ]
    for key in ("errors", "truncations", "cjk_cases", "cjk_chars", "think_leaks", "loops", "empty", "total_prompt_tokens", "total_completion_tokens"):
        lines.append(f"| `{key}` | " + " | ".join(f"{s['hygiene'][key]}" for s in summaries) + " |")

    if any(s["perf"] for s in summaries):
        pkeys = sorted({k for s in summaries for k in s["perf"]}, key=lambda x: int(x[1:]))
        lines += [
            "",
            "## 3. Throughput & Concurrency Ceiling (D7)",
            "",
            "| Concurrency | " + " | ".join(f"`{s['label']}` (p50 / p95 / tok/s)" for s in summaries) + " |",
            "|---|" + "|".join("---:" for _ in summaries) + "|",
        ]
        for pk in pkeys:
            cells = []
            for s in summaries:
                p = s["perf"].get(pk)
                if not p:
                    cells.append("—")
                else:
                    cells.append(f"{p['p50_s']:.2f}s / {p['p95_s']:.2f}s / {p['agg_out_tok_s']:.1f} (err={p['errors']})")
            lines.append(f"| `{pk}` | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def write_blind_ab(out_path: Path, all_traces: dict[str, list[dict[str, Any]]], seed: int = 42) -> int:
    labels = list(all_traces.keys())
    if len(labels) != 2:
        return 0
    a_label, b_label = labels[0], labels[1]
    a_map = {r["case_id"]: r for r in all_traces[a_label]}
    b_map = {r["case_id"]: r for r in all_traces[b_label]}
    rng = random.Random(seed)
    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for cid in sorted(set(a_map) & set(b_map)):
            ra, rb = a_map[cid], b_map[cid]
            for order in ("AB", "BA"):
                if order == "AB":
                    first_lbl, first_txt = a_label, ra["answer"]
                    second_lbl, second_txt = b_label, rb["answer"]
                else:
                    first_lbl, first_txt = b_label, rb["answer"]
                    second_lbl, second_txt = a_label, ra["answer"]
                rec = {
                    "pair_id": f"{cid}__{order}",
                    "case_id": cid,
                    "dimension": ra["dimension"],
                    "order": order,
                    "nonce": rng.randint(1000, 9999),
                    "response_A": first_txt,
                    "response_B": second_txt,
                    "map_A": first_lbl,
                    "map_B": second_lbl,
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description="Capability-ceiling probe & head-to-head comparison for vLLM OpenAI endpoints.")
    ap.add_argument(
        "--target",
        action="append",
        required=True,
        help="Endpoint spec: label=base_url|model[|true|false[|api_key]]. Pass multiple times for head-to-head.",
    )
    ap.add_argument("--out-dir", required=True, help="Directory to write traces, summary.json, and ceiling_report.md.")
    ap.add_argument("--niah-tiers", default="4000,8000,16000,24000,30000", help="Comma-separated approx token tiers for D5 NIAH.")
    ap.add_argument("--book-file", default=None, help="Optional real Vietnamese text file (e.g. vanban_sach.txt) to use as NIAH haystack.")
    ap.add_argument("--concurrencies", default="1,8", help="Comma-separated concurrencies for D7 perf.")
    ap.add_argument("--perf-repeats", type=int, default=2, help="Requests per worker per concurrency tier.")
    ap.add_argument("--skip-perf", action="store_true", help="Skip D7 concurrency benchmark.")
    ap.add_argument("--skip-niah", action="store_true", help="Skip D5 long-context NIAH tests.")
    ap.add_argument("--save-blind-ab", action="store_true", help="When comparing exactly 2 targets, write position-swapped blind_ab.jsonl.")
    args = ap.parse_args()

    targets = [parse_target(t) for t in args.target]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    niah_tiers = [] if args.skip_niah else [int(x.strip()) for x in args.niah_tiers.split(",") if x.strip()]
    concurrencies = [int(x.strip()) for x in args.concurrencies.split(",") if x.strip()]
    book_text = Path(args.book_file).read_text(encoding="utf-8") if args.book_file and Path(args.book_file).is_file() else None
    if args.book_file and book_text is None:
        print(f"[WARN] --book-file not found: {args.book_file}; falling back to synthetic haystack.")

    suite = build_suite(niah_tiers, book_text)
    print(f"Built suite with {len(suite)} cases | targets={[t.label for t in targets]} | niah_tiers={niah_tiers}")

    summaries: list[dict[str, Any]] = []
    all_traces: dict[str, list[dict[str, Any]]] = {}

    for tgt in targets:
        print(f"\n=== Probing target: {tgt.label} ({tgt.model} @ {tgt.base_url}, enable_thinking={tgt.enable_thinking}) ===")
        traces: list[dict[str, Any]] = []
        trace_path = out_dir / f"traces_{tgt.label}.jsonl"
        with trace_path.open("w", encoding="utf-8") as tf:
            for idx, tc in enumerate(suite, 1):
                res = call_chat(
                    tgt,
                    tc.prompt,
                    system_prompt=tc.system_prompt,
                    response_format=tc.response_format,
                    max_tokens=tc.max_tokens,
                    temperature=0.0,
                )
                if res["ok"]:
                    passed, reason = tc.check(res["answer"], tc.meta or {})
                else:
                    passed, reason = False, f"call_error: {res['error']}"
                row = {
                    "label": tgt.label,
                    "case_id": tc.case_id,
                    "dimension": tc.dimension,
                    "passed": passed,
                    "reason": reason,
                    **res,
                }
                traces.append(row)
                tf.write(json.dumps(row, ensure_ascii=False) + "\n")
                status = "PASS" if passed else "FAIL"
                print(
                    f"  [{idx:02d}/{len(suite)}] {status:4s} {tc.case_id:28s} "
                    f"{res['latency_s']:6.2f}s in={str(res['prompt_tokens']):>5s} out={str(res['completion_tokens']):>4s} "
                    f"cjk={res['cjk_count']} thinkLeak={int(res['think_leak'])} | {reason}"
                )

        perf: dict[str, Any] = {}
        if not args.skip_perf:
            print(f"  Running D7 perf benchmark (concurrencies={concurrencies}, repeats={args.perf_repeats})...")
            perf = run_perf(tgt, concurrencies, args.perf_repeats)
            for k, v in perf.items():
                print(f"    {k}: p50={v['p50_s']}s p95={v['p95_s']}s agg_out_tok_s={v['agg_out_tok_s']} err={v['errors']}")

        all_traces[tgt.label] = traces
        summaries.append(summarize_target(tgt.label, tgt, traces, perf))

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    summary_payload = {"generated_utc": ts, "niah_tiers": niah_tiers, "book_file": args.book_file, "summaries": summaries}
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = render_markdown_report(summaries, ts, niah_tiers)
    (out_dir / "ceiling_report.md").write_text(md, encoding="utf-8")

    if args.save_blind_ab and len(targets) == 2:
        n_pairs = write_blind_ab(out_dir / "blind_ab.jsonl", all_traces)
        print(f"\nWrote {n_pairs} position-swapped blind AB/BA records to {out_dir / 'blind_ab.jsonl'}")

    print("\n" + md)
    print(f"Saved outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
