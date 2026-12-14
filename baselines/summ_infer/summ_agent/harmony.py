"""Hỗ trợ gpt-oss (định dạng harmony) cho think mode.

Với gpt-oss, khối kế hoạch nằm ở kênh `analysis` (phần suy luận), bản tóm tắt ở kênh `final`:
    <|start|>assistant<|channel|>analysis<|message|>Văn phong: ...\nĐộ dài: ...\nCâu trích: ...<|end|>
    <|start|>assistant<|channel|>final<|message|>Bản tóm tắt...<|return|>
Trong dữ liệu SFT: assistant = {"role": "assistant", "thinking": <kế hoạch>, "content": <tóm tắt>}
(chat template của gpt-oss render trường `thinking` vào kênh analysis).

Mọi biến thể đầu ra được chuẩn hoá về dạng chung "<think>\\n{kế hoạch}\\n</think>\\n\\n{tóm tắt}" để
parser/reward của think mode dùng chung cho Qwen3 và gpt-oss.
"""
from __future__ import annotations

import re

_CH = re.compile(r"<\|channel\|>\s*(analysis|commentary|final)[^<]*<\|message\|>(.*?)(?=<\|end\|>|<\|return\|>|<\|call\|>|<\|start\|>|$)",
                 re.S)


def is_harmony_text(text: str) -> bool:
    t = text or ""
    return "<|channel|>" in t or bool(re.match(r"^\s*analysis", t)) and "assistantfinal" in t


def harmony_to_think(text: str) -> str:
    """Chuẩn hoá đầu ra gpt-oss về '<think>...</think>\\n\\n...'. Không phải harmony -> trả nguyên văn.

    Ba dạng gặp trong thực tế:
      1. còn token đặc biệt (decode skip_special_tokens=False, vLLM không tách reasoning):
         <|channel|>analysis<|message|>PLAN<|end|><|start|>assistant<|channel|>final<|message|>SUMMARY<|return|>
      2. đã bỏ token đặc biệt (reward manager của verl decode với skip_special_tokens=True):
         analysisPLANassistantfinalSUMMARY
      3. đã là dạng <think> (không đổi)
    """
    t = text or ""
    if "<|channel|>" in t:
        analysis, final = [], []
        for ch, body in _CH.findall(t):
            (final if ch == "final" else analysis).append(body.strip())
        if not analysis and not final:
            return t
        plan = "\n".join(a for a in analysis if a)
        if not final:  # bị cắt trước kênh final
            return f"<think>\n{plan}"
        return f"<think>\n{plan}\n</think>\n\n{final[-1]}"
    m = re.match(r"^\s*analysis(.*?)assistantfinal(.*)$", t, re.S)
    if m:
        return f"<think>\n{m.group(1).strip()}\n</think>\n\n{m.group(2).strip()}"
    m = re.match(r"^\s*analysis(.*)$", t, re.S)
    if m and "</think>" not in t and "assistantfinal" not in t and t.lstrip().startswith("analysis"):
        return f"<think>\n{m.group(1).strip()}"  # chưa tới kênh final
    return t


def think_to_harmony_message(content: str) -> dict:
    """'<think>\\nPLAN\\n</think>\\n\\nSUMMARY' -> {'role': 'assistant', 'thinking': PLAN, 'content': SUMMARY}."""
    if "</think>" not in content:
        return {"role": "assistant", "content": content}
    plan, summary = content.split("</think>", 1)
    plan = plan.split("<think>", 1)[-1].strip()
    return {"role": "assistant", "thinking": plan, "content": summary.strip()}


def harmony_loss_mask(ids: list[int], start_id: int, assistant_ids: list[int], end_id: int,
                      stop_ids: set[int]) -> list[int]:
    """Loss mask cho chuỗi harmony: 1 với mọi token model tự sinh trong lượt assistant.

    - '<|start|>assistant' đầu tiên của một lượt là generation prompt -> KHÔNG tính loss.
    - Sau '<|end|>' của kênh analysis, model tự sinh tiếp '<|start|>assistant<|channel|>final...'
      -> phần header nối tiếp này CÓ tính loss.
    - Kết thúc lượt ở '<|return|>' hoặc '<|call|>' (tính loss cả token kết thúc).
    """
    n, k = len(ids), len(assistant_ids)
    mask = [0] * n
    i, in_span, chain = 0, False, False
    while i < n:
        is_asst_header = ids[i] == start_id and ids[i + 1:i + 1 + k] == assistant_ids
        if not in_span and is_asst_header:
            if chain:  # nối tiếp ngay sau <|end|> của lượt assistant trước -> model tự sinh
                for j in range(i, min(n, i + 1 + k)):
                    mask[j] = 1
            in_span, i = True, i + 1 + k
            continue
        if in_span:
            mask[i] = 1
            if ids[i] in stop_ids:
                in_span, chain = False, False
            elif ids[i] == end_id:
                in_span, chain = False, True
        elif ids[i] == start_id:
            chain = False  # lượt của vai khác (user/developer/tool)
        i += 1
    return mask
