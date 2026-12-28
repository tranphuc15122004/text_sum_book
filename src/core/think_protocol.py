"""RL-aligned Vietnamese Think & Artifact Cleaning Protocol (self-contained, 0-external-repo dependency)."""
from __future__ import annotations

import math
import re
import unicodedata
from typing import Any

VN_UPPER_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZĐ" + "".join(
    sorted({chr(i) for i in range(0x00C0, 0x1EFF) if chr(i).isupper()})
)
_SENT_ABBREV_RE = re.compile(
    r"\b(?:pgs|gs|ts|ths|bs|tp|tr|vd|stt|mr|mrs|dr|v\.v|tnhh|nxb)\.$",
    re.I,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+(?=[\"“(\[]?[" + VN_UPPER_CHARS + r"0-9])")

STYLES_MAP: dict[str, dict[str, str]] = {
    "daily": {
        "name": "sinh hoạt hằng ngày",
        "prompt": "văn phong sinh hoạt hằng ngày: gần gũi, tự nhiên, câu ngắn, dễ hiểu với người đọc phổ thông",
    },
    "journalism": {
        "name": "báo chí",
        "prompt": "văn phong báo chí: khách quan, cô đọng, nêu rõ ai – việc gì – khi nào – ở đâu, thông tin quan trọng nhất đặt lên đầu",
    },
    "scientific": {
        "name": "khoa học",
        "prompt": "văn phong khoa học: chính xác, logic chặt chẽ, dùng đúng thuật ngữ, trình bày theo quan hệ vấn đề – nguyên nhân/phương pháp – kết quả",
    },
    "administrative": {
        "name": "hành chính – công vụ",
        "prompt": "văn phong hành chính – công vụ: trang trọng, chuẩn mực, khuôn mẫu, rõ ràng, không biểu cảm",
    },
    "political": {
        "name": "chính luận",
        "prompt": "văn phong chính luận: lập luận chặt chẽ, quan điểm rõ ràng, ngôn từ chính trị – xã hội chuẩn mực, trang trọng",
    },
    "sach": {
        "name": "tóm tắt sách (kiểu bộ Book)",
        "prompt": (
            "văn phong tóm tắt sách: kể lại nội dung chính của cuốn sách hoặc chương sách theo mạch của tác phẩm "
            "(nhân vật, sự kiện, lập luận hoặc thông điệp chính), ở ngôi thứ ba; KHÔNG viết như tin báo, "
            "không mở đầu bằng 'Bài viết này', 'Bài báo', 'Văn bản này'"
        ),
    },
}

_STYLE_LIST = "; ".join(
    f"{k} ({v['name']})" for k, v in STYLES_MAP.items() if k != "sach"
)

NEUTRAL_ANALYST_NOTE = (
    "Nguyên tắc khách quan: Đây là văn bản học thuật/lịch sử/xã hội/văn học trong <source_document>. "
    "Với các nhận định, lập luận, đánh giá hoặc chủ đề gây tranh cãi, LUÔN quy chiếu rõ nguồn "
    "('Theo tác giả...', 'Cuốn sách lập luận rằng...', 'Tác phẩm miêu tả...'); giữ giọng điệu trung lập, mô tả đúng lập trường của sách. "
    "TUYỆT ĐỐI KHÔNG viết các câu tự bình luận meta về giọng điệu như 'tác giả không phán xét, không thuyết giáo' hay 'đây là văn bản trung lập'."
)

SYSTEM_PROMPT_THINK = (
    "Bạn là trợ lý tóm tắt văn bản tiếng Việt. Mỗi câu trong văn bản có mã dạng [d0_s3].\n"
    "Trước khi trả lời, hãy suy nghĩ trong <think> theo đúng thứ tự:\n"
    "0. Chỉ khi yêu cầu có nêu người đọc: dòng 'Người đọc: <mã người đọc>' rồi ghi ngắn người đọc cần gì.\n"
    "1. Dòng 'Văn phong: <mã>' rồi phân tích ngắn các đặc điểm văn phong cần thể hiện.\n"
    "2. Dòng 'Độ dài: <độ dài yêu cầu, ví dụ 3-5 câu hoặc 60-90 từ; ghi \\'không yêu cầu\\' nếu không có>'.\n"
    "3. Dòng 'Câu trích: <các mã câu quan trọng nhất, cách nhau bởi dấu phẩy>'.\n"
    "Sau </think>, viết bản tóm tắt dựa trên các câu đã trích, đúng văn phong và đúng độ dài, "
    "không thêm thông tin ngoài văn bản. Từ được đếm theo khoảng trắng.\n"
    f"Mã văn phong hợp lệ: {_STYLE_LIST}."
)

SYSTEM_PROMPT_THINK_LITE = (
    "Bạn là trợ lý tóm tắt văn bản tiếng Việt.\n"
    "Trước khi trả lời, suy luận rất ngắn gọn trong <think>...</think> (tối đa 2–3 gạch đầu dòng ý chính, "
    "KHÔNG quá 100 từ, KHÔNG phân tích văn phong hay liệt kê mã câu).\n"
    "Sau </think>, viết bản tóm tắt trung thực với văn bản gốc, đúng văn phong và đúng độ dài yêu cầu, "
    "không thêm thông tin ngoài văn bản. Từ được đếm theo khoảng trắng."
)

SYSTEM_PROMPT_NO_THINK = (
    "Bạn là trợ lý tóm tắt văn bản tiếng Việt.\n"
    "Viết trực tiếp bản tóm tắt trung thực, mạch lạc dựa trên <source_document>, đúng văn phong và đúng độ dài yêu cầu. "
    "Không thêm thông tin ngoài văn bản, không viết lời mở đầu hay ghi chú meta. Từ được đếm theo khoảng trắng."
)

_SPECIAL_TOKENS = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|return|>", "<|end|>", "<|eot_id|>")
_THINK_TAG_RE = re.compile(r"</?think>", re.I)
_PLAN_LINE_RE = re.compile(
    r"^\s*(?:\*\*)?(người đọc|văn phong|độ dài|câu trích|khuôn|điều chính|số mục|số dòng|"
    r"tình trạng(?=\s*[:：]\s*(?:có|không)\s*$))(?:\*\*)?\s*[:：]",
    re.I,
)
_PREAMBLE_PLAN_RE = re.compile(
    r"^\s*(?:đây\s+là\s+văn\s+phong\s+(?:được\s+yêu\s+cầu|cần\s+thể\s+hiện)|"
    r"cần\s+thể\s+hiện\s*[:：]|"
    r"phân\s+tích\s+đặc\s+điểm\s+văn\s+phong)",
    re.I,
)
_PLAN_PARTIAL_CITE_RE = re.compile(r"^\s*câu\s+trích\s*[:：]\s*d?\d*(?:_s\d+)?[\s,;]*$", re.I)
_SENT_TAG_RE = re.compile(r"[\[(]\s*d\d+_s\d+(?:\s*,\s*d\d+_s\d+)*\s*[\])]\s*|\bd\d+_s\d+\b[:,]?\s*")
_IDS_ONLY_RE = re.compile(r"^[\s,;:\-–]*(?:d\d+_s\d+[\s,;]*)+$")
_SP_BEFORE = re.compile(r"[ \t]+([,.;:!?%…)\]}»”])")
_SP_AFTER = re.compile(r"([(\[{«“])[ \t]+")
_CURLY_QUOTE = re.compile(r"“[ \t]+([^”\n]*?)[ \t]+”")
_SINGLE_QUOTE_WS = re.compile(r"(?<!\w)'[ \t]+([^'\n]{1,120}?)[ \t]+'(?!\w)")

_NUM_WORDS = {
    "một": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5,
    "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10,
}
_NW = "|".join(sorted(_NUM_WORDS, key=len, reverse=True))
_LEN_SPAN_RE = re.compile(
    rf"(?:(\d+|{_NW})\s*(?:-|đến|tới|hoặc)\s*)?(\d+|{_NW})\s*(câu|từ|chữ)"
    rf"(?!\w|\s+(?:chuyện|hỏi|đáp|tục|khóa|vựng|ngữ|điển|viết|luyện|tập)\b)"
)
_MAX_Q = ("không vượt quá", "không quá", "tối đa", "nhiều nhất", "ít hơn", "dưới", "gói gọn trong")
_MIN_Q = ("không dưới", "không ít hơn", "ít nhất", "tối thiểu", "nhiều hơn", "trên")
_APPROX_Q = ("khoảng", "tầm", "chừng", "xấp xỉ", "cỡ", "gần", "độ")


def split_sentences(doc: str) -> list[str]:
    """Split Vietnamese text into sentences while respecting abbreviations."""
    out: list[str] = []
    for para in re.split(r"\n+", doc or ""):
        para = para.strip(" \t")
        if not para or set(para) <= set("-_=*. "):
            continue
        raw_parts = _SENT_SPLIT_RE.split(para)
        merged: list[str] = []
        for part in raw_parts:
            p = part.strip()
            if not p:
                continue
            if merged and _SENT_ABBREV_RE.search(merged[-1]):
                merged[-1] = f"{merged[-1]} {p}"
            else:
                merged.append(p)
        out.extend(merged)
    return out


def render_numbered_docs(texts: list[str]) -> tuple[str, list[dict[str, Any]]]:
    """Tag sentences with `[dK_sN]` IDs matching RL training data format."""
    docs: list[dict[str, Any]] = []
    parts: list[str] = []
    for k, text in enumerate(texts):
        sents = [{"id": f"d{k}_s{j}", "text": s} for j, s in enumerate(split_sentences(text))]
        if not sents and text.strip():
            sents = [{"id": f"d{k}_s0", "text": text.strip()}]
        docs.append({"doc_id": f"d{k}", "sentences": sents})
        head = f"### Văn bản d{k}\n" if len(texts) > 1 else ""
        parts.append(head + "\n".join(f"[{s['id']}] {s['text']}" for s in sents))
    return "\n\n".join(parts), docs


def estimate_tagged_tokens(texts: list[str]) -> int:
    """Estimate actual prompt tokens after `[d0_sN]` tagging and system prompt."""
    words = sum(len((t or "").split()) for t in texts)
    n_sents = sum(len(split_sentences(t or "")) for t in texts)
    return int(words * 1.38 + n_sents * 6 + 350)


def parse_length_request(text: str) -> dict[str, Any] | None:
    """Parse natural Vietnamese length requests such as 'khoảng 200 từ' or '1800 đến 2500 từ'."""
    t = (text or "").lower().replace("–", "-").replace("—", "-")
    t = re.sub(r"\s+", " ", t)
    m = _LEN_SPAN_RE.search(t)
    if not m:
        return None
    a_str, b_str, u = m.groups()
    unit = "sentence" if u == "câu" else "word"

    def to_int(tok: str) -> int:
        return int(tok) if tok.isdigit() else _NUM_WORDS[tok]

    b = to_int(b_str)
    if a_str:
        lo, hi = sorted((to_int(a_str), b))
        return {"unit": unit, "min": lo, "max": hi, "kind": "range", "value": None}

    before = t[max(0, m.start() - 25) : m.start()]
    kind = "approx" if unit == "word" else "exact"
    for qs, k in ((_MIN_Q, "min"), (_MAX_Q, "max"), (_APPROX_Q, "approx")):
        if any(re.search(rf"(?<!\w){re.escape(q)}\s*$", before) for q in qs):
            kind = k
            break

    if kind == "exact":
        lo = hi = b
    elif kind == "approx":
        lo, hi = (max(1, b - 1), b + 1) if unit == "sentence" else (max(1, math.floor(b * 0.85)), math.ceil(b * 1.15))
    elif kind == "max":
        lo, hi = (1, b) if unit == "sentence" else (max(1, round(b * 0.5)), b)
    else:
        lo, hi = (b, b * 2) if unit == "sentence" else (b, round(b * 1.6))
    return {"unit": unit, "min": int(lo), "max": int(hi), "kind": kind, "value": b}


def count_units(text: str, unit: str) -> int:
    if unit == "sentence":
        return len(split_sentences(text))
    return sum(1 for w in (text or "").split() if re.search(r"\w", w))


def length_compliance(summary: str, spec: dict[str, Any] | None) -> float:
    if not spec:
        return 1.0
    n = count_units(summary, spec["unit"])
    lo, hi = spec["min"], spec["max"]
    if lo <= n <= hi:
        return 1.0
    if spec["unit"] == "sentence":
        return 0.5 ** (lo - n if n < lo else n - hi)
    d = (lo - n) / max(1, lo) if n < lo else (n - hi) / max(1, hi)
    return round(math.exp(-4.0 * d), 4)


def build_think_messages_with_docs(
    texts: list[str],
    request: str = "",
    *,
    style: str | None = "sach",
    domain: str | None = None,
    length_text: str | None = None,
    persona: str | None = None,
    neutral_framing: bool = True,
    think_mode: str = "full",
) -> tuple[list[dict[str, str]], dict[str, Any] | None, list[dict[str, Any]]]:
    """Build ChatML messages and return the numbered source docs map for Extract-S provenance."""
    mode_norm = (think_mode or "full").strip().lower()
    if mode_norm in ("off_clean", "lite"):
        rendered_docs = "\n\n".join(str(t).strip() for t in texts if str(t).strip())
        docs: list[dict[str, Any]] = []
        base_sys = SYSTEM_PROMPT_NO_THINK if mode_norm == "off_clean" else SYSTEM_PROMPT_THINK_LITE
    else:
        rendered_docs, docs = render_numbered_docs(texts)
        base_sys = SYSTEM_PROMPT_THINK
    spec = parse_length_request(length_text or request)
    resolved_len = length_text or (f"{spec['min']}-{spec['max']} từ" if (spec and spec["unit"] == "word" and spec["min"] != spec["max"]) else None)

    kind = "văn bản" if len(texts) == 1 else f"{len(texts)} văn bản cùng chủ đề"
    dom = f" (lĩnh vực: {domain})" if domain else ""
    if style and style in STYLES_MAP:
        task = (
            f"Hãy tóm tắt {kind} dưới đây{dom}.\n"
            f"Văn phong yêu cầu: {style} — {STYLES_MAP[style]['prompt']}."
        )
    else:
        task = (
            f"Hãy tóm tắt {kind} dưới đây{dom}. Tự xác định văn phong phù hợp nhất với văn bản gốc "
            "(một trong các mã hợp lệ) và viết bản tóm tắt theo văn phong đó."
        )
    if resolved_len:
        task += f"\nĐộ dài yêu cầu: {resolved_len}."
    if request.strip() and request.strip().lower() != (resolved_len or "").strip().lower():
        task += f"\nYêu cầu chi tiết: {request.strip()}"
    if persona:
        task += f"\nNgười đọc: {persona}"

    sys_prompt = base_sys + (f"\n\n{NEUTRAL_ANALYST_NOTE}" if neutral_framing else "")
    user_prompt = f"{task}\n\n<source_document>\n{rendered_docs}\n</source_document>"
    return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}], spec, docs


def build_think_messages(
    texts: list[str],
    request: str = "",
    *,
    style: str | None = "sach",
    domain: str | None = None,
    length_text: str | None = None,
    persona: str | None = None,
    neutral_framing: bool = True,
    think_mode: str = "full",
) -> tuple[list[dict[str, str]], dict[str, Any] | None]:
    """Build ChatML messages for `full` / `off_raw` (tagged), `lite`, or `off_clean` (plain)."""
    msgs, spec, _ = build_think_messages_with_docs(
        texts,
        request=request,
        style=style,
        domain=domain,
        length_text=length_text,
        persona=persona,
        neutral_framing=neutral_framing,
        think_mode=think_mode,
    )
    return msgs, spec


def harmony_to_think(text: str) -> str:
    """Normalize harmony channel markers (`<|channel|>analysis` / `final`) into `<think>...</think>`."""
    s = text or ""
    if "<|channel|>analysis<|message|>" in s and "<|channel|>final<|message|>" in s:
        m = re.search(
            r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|start\|>assistant)?<\|channel\|>final<\|message\|>(.*)",
            s,
            flags=re.S,
        )
        if m:
            return f"<think>\n{m.group(1).strip()}\n</think>\n{m.group(2).strip()}"
    return s


def clean_special(text: str) -> str:
    out = text or ""
    for tok in _SPECIAL_TOKENS:
        out = out.replace(tok, "")
    return out.strip()


def find_artifacts(text: str) -> list[str]:
    t = text or ""
    found = []
    if _THINK_TAG_RE.search(t):
        found.append("think_tag")
    lines = [ln for ln in t.splitlines() if ln.strip()]
    if lines:
        first_clean = _THINK_TAG_RE.sub("", lines[0]).strip()
        if _PLAN_LINE_RE.match(first_clean):
            found.append("plan_line")
        elif _PREAMBLE_PLAN_RE.match(first_clean):
            found.append("plan_preamble")
        # Catch unclosed paraphrased think preambles appearing right after a markdown heading
        for idx, ln in enumerate(lines[:5]):
            clean_ln = _THINK_TAG_RE.sub("", ln).strip()
            if _PREAMBLE_PLAN_RE.match(clean_ln) or _PLAN_PARTIAL_CITE_RE.match(clean_ln):
                if "plan_preamble" not in found:
                    found.append("plan_preamble")
                break
            if idx >= 1 and _PLAN_LINE_RE.match(clean_ln) and idx + 1 < len(lines) and _PLAN_LINE_RE.match(lines[idx + 1].strip()):
                if "plan_preamble" not in found:
                    found.append("plan_preamble")
                break
    if _SENT_TAG_RE.search(t):
        found.append("sentence_tag")
    return found


def _is_probable_plan_line(line: str, lookahead: list[str]) -> bool:
    if not _PLAN_LINE_RE.match(line):
        return False
    low = line.lower()
    # Always strip unambiguous internal RL think headers
    if any(k in low for k in ("câu trích", "khuôn", "điều chính", "số mục", "số dòng", "văn phong")):
        return True
    # Avoid stripping legitimate intro metadata like `**Độ dài:** 300 trang` unless paired with another plan line
    if "độ dài" in low and re.search(r"\b(trang|chương|tập|phút|giờ)\b", low):
        return False
    return any(_PLAN_LINE_RE.match(x) or _PREAMBLE_PLAN_RE.match(x) or _PLAN_PARTIAL_CITE_RE.match(x) for x in lookahead)


def strip_artifacts(text: str) -> str:
    t = _THINK_TAG_RE.sub("", text or "")
    lines = t.splitlines()
    # Preserve leading markdown heading if a paraphrased think block was injected immediately under it
    kept_head: list[str] = []
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and re.match(r"^#{1,4}\s+\S", lines[0]):
        peek = [ln.strip() for ln in lines[1:5] if ln.strip()]
        if peek and (_PREAMBLE_PLAN_RE.match(peek[0]) or _PLAN_LINE_RE.match(peek[0])):
            kept_head.append(lines.pop(0))
    while lines:
        cur = lines[0]
        if not cur.strip():
            lines.pop(0)
            continue
        lookahead = [ln.strip() for ln in lines[1:5] if ln.strip()]
        if (
            _is_probable_plan_line(cur, lookahead)
            or _PREAMBLE_PLAN_RE.match(cur)
            or _PLAN_PARTIAL_CITE_RE.match(cur)
            or _IDS_ONLY_RE.match(cur)
        ):
            lines.pop(0)
            continue
        break
    t = "\n".join(kept_head + ([""] if (kept_head and lines) else []) + lines)
    t = _SENT_TAG_RE.sub("", t)
    t = re.sub(r"[ \t]+([.,;:])", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


_PROTECTED_SPAN_RE = re.compile(
    r"(`[^`\n]+`|https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+|\]\([^)\s]+\))"
)


def _normalize_straight_quotes(text: str) -> str:
    """Trim inner tokenized whitespace inside balanced straight quotes per line without touching outer spaces."""
    out_lines: list[str] = []
    for line in text.splitlines(keepends=True):
        if line.endswith("\r\n"):
            body, eol = line[:-2], "\r\n"
        elif line.endswith(("\n", "\r")):
            body, eol = line[:-1], line[-1]
        else:
            body, eol = line, ""
        parts = body.split('"')
        if len(parts) >= 3 and (len(parts) - 1) % 2 == 0:
            for i in range(1, len(parts), 2):
                stripped = parts[i].strip(" \t")
                if stripped:
                    parts[i] = stripped
            body = '"'.join(parts)
        out_lines.append(body + eol)
    return "".join(out_lines)


def detokenize(text: str) -> str:
    t = text or ""
    placeholders: dict[str, str] = {}

    def _mask(m: re.Match[str]) -> str:
        key = f"\x00P{len(placeholders)}\x00"
        placeholders[key] = m.group(0)
        return key

    t = _PROTECTED_SPAN_RE.sub(_mask, t)
    # Convert underscores to spaces for Vietnamese diacritic tokens (`Hà_Nội` -> `Hà Nội`) or heavily
    # pre-tokenized prose (>=4 underscores), while preserving ASCII technical identifiers (`user_id_map`).
    n_under = len(re.findall(r"(?<=\w)_(?=\w)", t))
    if not re.search(r"\b[a-z]+_[a-z]+\(", t):
        if n_under >= 4:
            t = re.sub(r"(?<=[a-zà-ỹđ])_(?=[a-zà-ỹđ])", " ", t, flags=re.I)
        else:
            t = re.sub(
                r"(?<=[a-zà-ỹđ])_(?=[a-zà-ỹđ])",
                lambda m: " "
                if any(
                    ord(t[pos]) > 127
                    for pos in (m.start() - 1, m.end())
                    if 0 <= pos < len(t)
                )
                else "_",
                t,
                flags=re.I,
            )
            # Also handle multi-char Vietnamese words like `Hà_Nội` where diacritic may be earlier in the token
            t = re.sub(
                r"\b([\w]+)_([\w]+)\b",
                lambda m: f"{m.group(1)} {m.group(2)}"
                if (any(ord(ch) > 127 for ch in m.group(0)) and not m.group(0).isdigit())
                else m.group(0),
                t,
            )
    t = _SP_BEFORE.sub(r"\1", t)
    t = re.sub(r"(?<=[\dA-ZĐ])[ \t]*/[ \t]*(?=[\dA-ZĐ])", "/", t)
    t = _SP_AFTER.sub(r"\1", t)
    t = _normalize_straight_quotes(t)
    t = _CURLY_QUOTE.sub(r"“\1”", t)
    t = _SINGLE_QUOTE_WS.sub(r"'\1'", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    for key, val in placeholders.items():
        t = t.replace(key, val)
    return t.strip()


def parse_think_output(raw: str) -> dict[str, Any]:
    text = harmony_to_think(raw or "")
    out: dict[str, Any] = {
        "has_think": False,
        "has_unclosed_think": False,
        "think": "",
        "summary": "",
        "style": None,
        "length_plan": None,
        "evidence_ids": [],
    }
    if "</think>" not in text:
        if "<think>" in text.lower():
            # Unclosed <think> block (usually truncated mid-CoT): never leak raw reasoning as summary.
            parts = re.split(r"<think>", text, maxsplit=1, flags=re.I)
            before_think = parts[0].strip()
            out["has_think"] = True
            out["has_unclosed_think"] = True
            out["think"] = parts[1].strip() if len(parts) > 1 else ""
            out["summary"] = before_think
            return out
        out["summary"] = text.strip()
        return out
    think_part, answer_part = text.split("</think>", 1)
    think_part = think_part.split("<think>")[-1].strip()
    ms = re.search(r"văn phong\s*[:：]\s*([^\n]+)", think_part, re.I)
    ml = re.search(r"độ dài\s*[:：]\s*([^\n]+)", think_part, re.I)
    me = re.search(r"câu trích\s*[:：]\s*([^\n]+(?:\n(?!\s*\w+\s*[:：])[^\n]+)*)", think_part, re.I)
    out.update(
        has_think=True,
        think=think_part,
        summary=answer_part.strip(),
        style=ms.group(1).strip() if ms else None,
        length_plan=parse_length_request(ml.group(1)) if ml else None,
        evidence_ids=list(dict.fromkeys(re.findall(r"d\d+_s\d+", me.group(1)))) if me else [],
    )
    return out
