"""Kiểm chứng kết quả của SummClient bằng luật (không cần model khác).

Tiêu chí (tên dùng trong "require"):
  plan         chế độ think: có khối kế hoạch hoàn chỉnh (văn phong, độ dài, câu trích)
  length       đúng khoảng độ dài yêu cầu (bỏ qua nếu không có yêu cầu độ dài)
  not_truncated không bị cắt do hết max_tokens
  supported    không có số liệu / tên riêng / viết tắt vắng mặt trong văn bản gốc (<= max_unsupported)
  submitted    chế độ B: agent nộp bài bằng submit_summary
  nonempty     có bản tóm tắt (hoặc có câu trích chọn)
  structured / metadata / count  (summarize_structured) đúng bố cục; số hiệu, ngày tháng có trong văn bản gốc; đúng số mục/dòng
  not_degenerate không lặp vô nghĩa (vd ".-,-,-,-,...")
  clean        không có kế hoạch / thẻ <think> / mã câu [d0_s1] lọt vào bản tóm tắt (đã được gỡ, nhưng là dấu hiệu bản
               sinh kém -> sinh lại; artifacts.py)
"""
from __future__ import annotations

import re

from .length_control import compliance
from .persona import unsupported_items

DEFAULT_REQUIRE = {"summarize": ["nonempty", "not_degenerate", "plan", "clean", "not_truncated", "length", "supported"],
                   "extract": ["nonempty", "not_truncated"],
                   "summarize_agent": ["nonempty", "not_degenerate", "submitted", "length", "supported"],
                   "summarize_general": ["nonempty", "not_degenerate", "not_truncated", "supported", "structured"],
                   "summarize_structured": ["nonempty", "not_degenerate", "plan", "clean", "not_truncated", "structured",
                                            "metadata", "count", "supported"],
                   "summarize_legal": ["nonempty", "not_degenerate", "plan", "clean", "not_truncated", "structured", "metadata",
                                       "citations", "status", "supported"]}


def degenerate(text: str) -> bool:
    """Đầu ra lặp vô nghĩa: một mẩu ngắn lặp >= 15 lần liên tiếp, hoặc rất ít từ khác nhau."""
    if re.search(r"(.{1,12}?)\1{15,}", text, re.S):
        return True
    toks = text.split()
    return len(toks) >= 60 and len(set(toks)) / len(toks) < 0.15

_HEAD = re.compile(r"^\s*(?:#+\s*)?\*\*\s*\d+[.)]?\s*([^*\n]{2,}?)\s*\*\*", re.M)  # **1. TIÊU ĐỀ**


def _plain(text: str) -> str:
    """Bỏ tiêu đề, ký hiệu Markdown -> chỉ còn nội dung (để kiểm chi tiết không có nguồn; tiêu đề VIẾT HOA không phải tên riêng)."""
    lines = [l for l in text.splitlines() if not _HEAD.match(l) and not re.match(r"^\s*(#+\s|---+\s*$)", l)]
    t = "\n".join(lines)
    return re.sub(r"(\*\*|__|^\s*[-*•+]\s+)", "", t, flags=re.M)


def structured_ok(text: str) -> dict:
    """Bố cục hành chính Markdown: >=1 tiêu đề **N. VIẾT HOA**, có gạch đầu dòng; nhiều mục thì có '---' giữa các mục."""
    heads = sum(1 for h in _HEAD.findall(text) if any(c.isalpha() for c in h) and h == h.upper())
    bullets = len(re.findall(r"^\s*[-*•+]\s+\S", text, re.M))
    seps = len(re.findall(r"^\s*---+\s*$", text, re.M))
    ok = heads >= 1 and bullets >= 1 and (heads < 2 or seps >= 1)
    return {"ok": ok, "headings": heads, "bullets": bullets, "separators": seps}


def check(kind: str, res: dict, texts: list[str], require=None, max_unsupported: int = 0) -> dict:
    require = DEFAULT_REQUIRE[kind] if require is None else require
    summary = res.get("summary") or ""
    failed, details = [], {}
    if "nonempty" in require and not summary.strip():
        failed.append("nonempty")
    if "not_degenerate" in require and summary and degenerate(summary):
        failed.append("not_degenerate")
    if "plan" in require and kind in ("summarize", "summarize_structured", "summarize_legal") and not res.get("has_plan"):
        failed.append("plan")
    if "clean" in require and res.get("artifacts"):
        details["artifacts"] = res["artifacts"]
        failed.append("clean")
    if "not_truncated" in require and res.get("truncated"):
        failed.append("not_truncated")
    if kind == "summarize_structured":  # định dạng chặt (đánh số liên tục, VIẾT HOA, '---' giữa MỌI mục, không mục rỗng)
        from .structured import count_score
        f = res.get("format") or {}
        details["format"] = f.get("checks")
        if "structured" in require and not f.get("ok"):
            failed.append("structured")
        if "metadata" in require and (res.get("metadata") or {}).get("wrong"):
            details["wrong_metadata"] = res["metadata"]["wrong"]
            failed.append("metadata")
        if "count" in require and res.get("count_request") and count_score(f, res["count_request"]) < 1.0:
            failed.append("count")
    spec = res.get("length_request")
    comp = 1.0
    if spec and summary:
        comp = compliance(summary, spec)
        details["length_compliance"] = comp
        if "length" in require and comp < 1.0:
            failed.append("length")
    if kind == "summarize_legal":  # trích dẫn điều/khoản/điểm có thật; không tự kết luận tình trạng hiệu lực
        f, lg = res.get("format") or {}, res.get("legal") or {}
        details["format"] = f.get("checks")
        if "structured" in require and not f.get("ok"):
            failed.append("structured")
        if "metadata" in require and (res.get("metadata") or {}).get("wrong"):
            details["wrong_metadata"] = res["metadata"]["wrong"]
            failed.append("metadata")
        if "citations" in require and lg.get("bad_refs"):
            details["bad_refs"] = lg["bad_refs"]
            failed.append("citations")
        if "status" in require and (lg.get("status_claims") or not lg.get("status_ok", True)):
            details["status_claims"] = lg.get("status_claims")
            failed.append("status")
    if "supported" in require and summary:
        if kind in ("summarize_general", "summarize_structured", "summarize_legal"):  # Markdown: kiểm từng dòng, bỏ tiêu đề
            from .structured import unsupported_in_md
            bad = unsupported_in_md(summary, "\n".join(texts), unsupported_items)
        else:
            bad = unsupported_items(summary, "\n".join(texts))
        details["unsupported"] = bad
        if len(bad) > max_unsupported:
            failed.append("supported")
    if "submitted" in require and kind == "summarize_agent" and not res.get("submitted"):
        failed.append("submitted")
    if "structured" in require and kind == "summarize_general" and summary:
        f = structured_ok(summary)
        details["format"] = f
        if not f["ok"]:
            failed.append("structured")
    # điểm để chọn bản tốt nhất khi không bản nào đạt hết: ít lỗi hơn, đúng độ dài hơn, ít chi tiết không nguồn hơn
    rank = (-len(failed), comp, -len(details.get("unsupported", [])))
    return {"passed": not failed, "failed": failed, "rank": rank, **details}
