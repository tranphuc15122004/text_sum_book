# -*- coding: utf-8 -*-
"""Tóm tắt cả thư mục văn bản bằng model think đã serve qua vLLM, ĐÚNG định dạng lúc huấn luyện.

Khác với cách gọi "system prompt tự viết + 'Tóm tắt văn bản sau: ...'":
  - prompt dựng bằng think_mode.prompt_from_request: system prompt huấn luyện, câu được gắn mã [d0_sN],
    dòng văn phong / độ dài / người đọc -> model lập kế hoạch như lúc train;
  - bật thinking tường minh; tách bản tóm tắt bằng extract_answer; phát hiện đầu ra bị cắt.

python scripts/summarize_folder.py --in_dir data_raw/legal --out_dir data_sum/grpo/legal \
    --style administrative --request "tóm tắt khoảng 150 từ"
(bỏ --style để model tự xác định văn phong; thêm --persona leader_assistant nếu cần)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import httpx
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summ_agent.length_control import compliance  # noqa: E402
from summ_agent.think_mode import extract_answer, prompt_from_request  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--server", default="http://localhost:8001")
    ap.add_argument("--model", default="Qwen3-8B-VT")
    ap.add_argument("--style", default=None, help="daily|journalism|scientific|administrative|political; bỏ trống = tự xác định")
    ap.add_argument("--request", default="", help='yêu cầu tự do, vd "tóm tắt từ 3 đến 5 câu"')
    ap.add_argument("--persona", default=None)
    ap.add_argument("--max_tokens", type=int, default=3072, help="= max_response_length lúc train (gồm cả phần think)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_prompt_tokens", type=int, default=6144, help="độ dài prompt tối đa lúc train")
    a = ap.parse_args()

    client = OpenAI(api_key="EMPTY", base_url=f"{a.server}/v1", http_client=httpx.Client(verify=False))
    os.makedirs(a.out_dir, exist_ok=True)
    done = set(os.listdir(a.out_dir))
    stats = {"ok": 0, "truncated": 0, "no_plan": 0, "error": 0, "long_input": 0}

    for file in sorted(os.listdir(a.in_dir)):
        if file in done:
            continue
        # giữ xuống dòng: bộ tách câu dùng cả dấu câu lẫn xuống dòng
        text = "\n".join(l.strip() for l in open(os.path.join(a.in_dir, file), encoding="utf-8") if l.strip())
        messages, spec = prompt_from_request([text], a.request, style=a.style, persona=a.persona)
        try:
            resp = client.chat.completions.create(
                model=a.model, messages=messages, temperature=a.temperature, top_p=1.0, seed=0,
                max_tokens=a.max_tokens,
                extra_body={"chat_template_kwargs": {"enable_thinking": True}, "skip_special_tokens": False},
            )
        except Exception as e:  # noqa: BLE001
            print(file, "LỖI:", e)
            stats["error"] += 1
            continue
        choice = resp.choices[0]
        raw = choice.message.content or ""
        n_prompt = resp.usage.prompt_tokens if resp.usage else 0
        out = extract_answer(raw)
        truncated = choice.finish_reason == "length"
        flags = []
        if n_prompt > a.max_prompt_tokens:
            flags.append(f"prompt {n_prompt} token > lúc train {a.max_prompt_tokens}")
            stats["long_input"] += 1
        if truncated:
            flags.append("bị cắt do max_tokens")
            stats["truncated"] += 1
        if "</think>" not in raw:
            flags.append("không có khối kế hoạch hoàn chỉnh")
            stats["no_plan"] += 1
        else:
            stats["ok"] += 1
        with open(os.path.join(a.out_dir, file), "w", encoding="utf-8") as f:
            f.write(out["summary"].strip() + "\n")
        meta = {"file": file, "style": out["style"], "length_plan": out["length_plan"],
                "evidence_ids": out["evidence_ids"], "prompt_tokens": n_prompt, "flags": flags, "raw": raw}
        if spec:
            meta["length_compliance"] = compliance(out["summary"], spec)
        with open(os.path.join(a.out_dir, "_meta.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
        print(file, "|", out["style"], "|", "; ".join(flags) or "ok")
    print(stats)


if __name__ == "__main__":
    main()
