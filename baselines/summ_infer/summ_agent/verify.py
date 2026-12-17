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
  legal_facts  (mặc định với summarize_legal; thêm vào require cho loại khác) kiểm bằng code các lỗi đổi nghĩa pháp lý
               (legal_facts.py): số liệu, đơn vị ("ngày" thay "ngày làm việc"), ranh giới ("dưới" thay "không quá"),
               nghĩa vụ / quyền / cấm, ngày; so với điều khoản câu đó trích. Chỉ lỗi mới chặn; cảnh báo (bỏ "tối đa",
               bỏ ngoại lệ, bỏ trường hợp loại trừ) được ghi lại trong kết quả.
  faithful     (cần System One, khoá "decider" trong models.json) mọi câu của bản tóm tắt được các câu nguồn hỗ trợ:
               P(trung thực) của câu thấp nhất >= decider.faithful_threshold. Bắt được lỗi mà 'supported' không thấy:
               đổi chủ thể, đổi quan hệ, đảo phủ định, thêm ý suy diễn. Chỉ hỏi khi các tiêu chí khác đã đạt (hoặc
               chỉ trượt độ dài).
"""
from __future__ import annotations

import re

from .length_control import compliance
from .persona import unsupported_items
from . import decide as _decide

DEFAULT_REQUIRE = {"summarize": ["nonempty", "not_degenerate", "plan", "clean", "not_truncated", "length", "supported"],
                   "extract": ["nonempty", "not_truncated"],
                   "summarize_agent": ["nonempty", "not_degenerate", "submitted", "length", "supported"],
                   "summarize_general": ["nonempty", "not_degenerate", "not_truncated", "supported", "structured"],
                   "summarize_structured": ["nonempty", "not_degenerate", "plan", "clean", "not_truncated", "structured",
                                            "metadata", "count", "supported"],
                   "summarize_legal": ["nonempty", "not_degenerate", "plan", "clean", "not_truncated", "structured", "metadata",
                                       "citations", "status", "supported", "legal_facts"]}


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


SOFT_FAILS = {"length"}   # trượt những tiêu chí này vẫn hỏi 'faithful'
FAITHFUL_KINDS = ("summarize", "summarize_agent", "summarize_general", "summarize_structured", "summarize_legal")


def _cited_texts(res: dict, texts: list[str]) -> list[str]:
    """Câu model ghi ở 'Câu trích' (d0_s3...) -> nguyên văn, đánh số giống prompt (textutils.split_sentences)."""
    ids = res.get("evidence_ids") or []
    if not ids:
        return []
    from .textutils import split_sentences
    text_of = {f"d{i}_s{j}": s for i, t in enumerate(texts) for j, s in enumerate(split_sentences(t))}
    return [text_of[i] for i in ids if i in text_of]


def check(kind: str, res: dict, texts: list[str], require=None, max_unsupported: int = 0, decide: dict | None = None) -> dict:
    """decide: {"decider": summ_agent.decide.Decider, "threshold": 0.5, "k": 3} -> thêm tiêu chí 'faithful'
    (mặc định bật khi có decider; bỏ bằng cách liệt kê require không có 'faithful')."""
    require = DEFAULT_REQUIRE[kind] if require is None else require
    if decide and decide.get("decider") is not None and require is DEFAULT_REQUIRE.get(kind) and kind in FAITHFUL_KINDS:
        require = list(require) + ["faithful"]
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
    if "legal_facts" in require and summary:
        from .legal_facts import check_legal_facts
        lf = check_legal_facts(summary, "\n\n".join(texts))
        details["legal_facts"] = lf
        if not lf["ok"]:
            failed.append("legal_facts")
    fmin = 1.0
    # chỉ hỏi System One khi bản này còn đáng xét: không trượt gì, hoặc chỉ trượt độ dài (nội dung vẫn có thể đúng; có
    # điểm trung thực thì khi không bản nào đạt hết, bản trả về là bản ít sai nội dung nhất chứ không chỉ gần độ dài nhất)
    if "faithful" in require and decide and decide.get("decider") is not None and summary \
            and set(failed) <= SOFT_FAILS and kind in FAITHFUL_KINDS:
        thr = float(decide.get("threshold", 0.5))
        f = _decide.faithful_check(decide["decider"], summary, "\n".join(texts), _cited_texts(res, texts), thr,
                                   int(decide.get("k", 3)))
        if f is not None:  # System One không trả lời -> bỏ qua tiêu chí này (không chặn việc tóm tắt)
            details["faithful"] = f
            fmin = f["min"]
            if f["min"] < thr:
                failed.append("faithful")
    # điểm để chọn bản tốt nhất khi không bản nào đạt hết: ít lỗi hơn, đúng độ dài hơn, ít chi tiết không nguồn hơn,
    # câu kém trung thực nhất (theo System One) tốt hơn
    lf = details.get("legal_facts") or {}
    rank = (-len(failed), -lf.get("n_loi", 0), comp, -len(details.get("unsupported", [])), -lf.get("n_canh_bao", 0), fmin)
    return {"passed": not failed, "failed": failed, "rank": rank, **details}


def build_review(kind: str, v: dict, notes: list[str] | None = None) -> dict:
    """Phần dành cho người duyệt, gắn vào mọi kết quả ("review"): có cần người xem không, vì sao, và đúng những chỗ
    cần xem (câu System One nghi, lỗi / cảnh báo pháp lý, chi tiết không có nguồn, phần nào của văn bản dài trượt).
    Văn bản pháp luật luôn cần người duyệt (kết quả pháp lý không phải tư vấn pháp lý); loại khác chỉ khi trượt."""
    reasons, items = list(notes or []), []
    if not v.get("passed", True):
        reasons.append("không đạt kiểm chứng: " + ", ".join(v.get("failed", [])))
    if kind == "summarize_legal":
        reasons.append("văn bản pháp luật: cần chuyên viên đối chiếu trước khi dùng")
    f = v.get("faithful") or {}
    for sent, p in f.get("low", []):
        items.append({"type": "faithful", "sentence": sent, "p_supported": p})
    lf = v.get("legal_facts") or {}
    for i in lf.get("issues", []):
        items.append({"type": "legal_facts", "level": i.get("level"), "kind": i.get("kind"),
                      "detail": i.get("detail"), "line": i.get("line")})
    if lf.get("n_canh_bao"):
        reasons.append(f"{lf['n_canh_bao']} cảnh báo pháp lý (bỏ ngoại lệ / giới hạn) cần xem")
    for u in v.get("unsupported", []) or []:
        items.append({"type": "unsupported", "item": u})
    out = {"required": bool(reasons), "reasons": reasons, "items": items}
    if v.get("by_part"):
        out["parts_failed"] = [b for b in v["by_part"] if not b.get("passed", True)]
    return out
