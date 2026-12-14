"""Phát hiện và gỡ "rác định dạng" lọt vào bản tóm tắt (model nhỏ đôi khi in lại kế hoạch hoặc mã câu):
  - thẻ <think> / </think> trong phần trả lời;
  - dòng kế hoạch ở ĐẦU bản tóm tắt: "văn phong: ...", "độ dài: ...", "câu trích: d0_s1, ...", "khuôn: ...",
    "điều chính: ...", "người đọc: ...", "số mục: ...", "tình trạng: có/không";
  - mã câu của prompt: "[d0_s0] Nghị định số ...", "d1_s3", "(d0_s2)".
Chỉ gỡ ở những vị trí chắc chắn là rác (dòng kế hoạch: chỉ khối ở đầu; mã câu: đúng mẫu dK_sN) để không đụng nội dung
thật, vd mục "TÌNH TRẠNG HIỆU LỰC" hay dòng "Loại văn bản: Nghị định" của bản tóm tắt pháp luật.
"""
from __future__ import annotations

import re

_THINK = re.compile(r"</?think>", re.I)
_PLAN = re.compile(r"^\s*(?:\*\*)?(người đọc|văn phong|độ dài|câu trích|khuôn|điều chính|số mục|số dòng|"
                   r"tình trạng(?=\s*[:：]\s*(?:có|không)\s*$))(?:\*\*)?\s*[:：]", re.I)
_SENT_TAG = re.compile(r"[\[(]\s*d\d+_s\d+(?:\s*,\s*d\d+_s\d+)*\s*[\])]\s*|\bd\d+_s\d+\b[:,]?\s*")
_IDS_ONLY = re.compile(r"^[\s,;:\-–]*(?:d\d+_s\d+[\s,;]*)+$")


def find_artifacts(text: str) -> list[str]:
    t = text or ""
    found = []
    if _THINK.search(t):
        found.append("think_tag")
    lines = [ln for ln in t.splitlines() if ln.strip()]
    if lines and _PLAN.match(_THINK.sub("", lines[0]).strip() or (lines[1] if len(lines) > 1 else "")):
        found.append("plan_line")
    if _SENT_TAG.search(t):
        found.append("sentence_tag")
    return found


def strip_artifacts(text: str) -> str:
    t = _THINK.sub("", text or "")
    lines = t.splitlines()
    while lines and (not lines[0].strip() or _PLAN.match(lines[0]) or _IDS_ONLY.match(lines[0])):
        lines.pop(0)  # khối kế hoạch / dòng trống / dòng chỉ có mã câu ở đầu
    t = "\n".join(lines)
    t = _SENT_TAG.sub("", t)
    t = re.sub(r"[ \t]+([.,;:])", r"\1", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


# ---------------------------------------------------------------- văn bản bị tách từ / tách dấu câu
# Một số bộ dữ liệu (vd Vietnews) lưu văn bản đã tách token: "Hiếu , người ... Gia Lai ." -> model học in y như vậy.
_SP_BEFORE = re.compile(r"[ \t]+([,.;:!?%…)\]}»”])")
_SP_AFTER = re.compile(r"([(\[{«“])[ \t]+")
_QUOTE = re.compile(r'"[ \t]+([^"\n]*?)[ \t]+"')


def detokenize(text: str) -> str:
    """Gộp dấu câu vào từ đứng trước ("Hiếu , người" -> "Hiếu, người"), bỏ khoảng trắng sau ngoặc mở và trong cặp nháy
    kép; "Hà_Nội" -> "Hà Nội" (dữ liệu tách từ bằng dấu gạch dưới). Không đụng số thập phân / giờ viết liền."""
    t = text or ""
    t = re.sub(r"(?<=\w)_(?=\w)", " ", t) if re.search(r"\w_\w", t) and not re.search(r"\b[a-z]+_[a-z]+\(", t) else t
    t = _SP_BEFORE.sub(r"\1", t)
    t = re.sub(r"(?<=[\dA-ZĐ])[ \t]*/[ \t]*(?=[\dA-ZĐ])", "/", t)  # số hiệu: "191 / 2009 / TT-BTC" -> "191/2009/TT-BTC"
    t = _SP_AFTER.sub(r"\1", t)
    t = _QUOTE.sub(r'"\1"', t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    return t.strip()
