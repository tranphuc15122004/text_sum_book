"""Sinh dữ liệu ON-POLICY để train đầu EAGLE-3: lấy prompt từ bộ trộn của summ_agent_rl, cho CHÍNH model đích (8B / 14B,
đang serve bằng vLLM) trả lời ở chế độ think, ghi ra JSONL dạng `speculators prepare-data` nhận:
    {"conversations": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", "content": "<think>..</think>.."}]}

Đầu EAGLE học đoán token tiếp theo của model đích, nên câu trả lời PHẢI do chính model đích sinh (không dùng nhãn vàng).

    python3 eagle/gen_eagle_data.py --prompts <data_mix/.../sft_train.parquet> [<file khác> ...] \
        --server http://localhost:8001 --model summ-8b --n 10000 --out eagle_work/8b/target_responses.jsonl

- --prompts: parquet có cột `messages` (list hoặc chuỗi JSON, như sft_train.parquet của build_mix) hoặc `prompt`
  (như grpo_train.parquet). Bỏ lượt assistant cuối, giữ system + user.
- Lấy mẫu đều theo nhóm (system prompt khác nhau -> nhóm khác nhau) để đầu EAGLE gặp đủ loại nhiệm vụ.
- Bỏ câu trả lời bị cắt (finish_reason=length). Chạy lại cùng --out thì làm tiếp (bỏ qua id đã có).
"""
import argparse
import asyncio
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import httpx
import pandas as pd


def to_msgs(v):
    if isinstance(v, str):
        v = json.loads(v)
    out = []
    for m in list(v):
        m = dict(m)
        out.append({"role": m["role"], "content": m.get("content") or ""})
    while out and out[-1]["role"] == "assistant":
        out.pop()
    return out if out and out[-1]["role"] == "user" else None


def load_prompts(files):
    rows = []
    for f in files:
        d = pd.read_parquet(f)
        col = "messages" if "messages" in d.columns else "prompt"
        for v in d[col]:
            m = to_msgs(v)
            if m:
                rows.append(m)
        print(f"  {f}: {len(d)} dòng ({col})", flush=True)
    return rows


def group_key(msgs):
    sys_p = msgs[0]["content"][:200] if msgs[0]["role"] == "system" else ""
    return hashlib.md5(sys_p.encode()).hexdigest()[:8]


def pick(rows, n, seed):
    by = defaultdict(list)
    for m in rows:
        by[group_key(m)].append(m)
    rng = random.Random(seed)
    for v in by.values():
        rng.shuffle(v)
    out, i = [], 0
    while len(out) < n and any(i < len(v) for v in by.values()):  # lấy vòng tròn giữa các nhóm
        for v in by.values():
            if i < len(v) and len(out) < n:
                out.append(v[i])
        i += 1
    print(f"  {len(by)} nhóm prompt -> chọn {len(out)}", flush=True)
    return out


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--max_tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.6, help="gần cách serve thật; 0 = greedy")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--no_think", action="store_true", help="không bật enable_thinking")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    msgs_all = pick(load_prompts(a.prompts), a.n, a.seed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for l in open(out, encoding="utf-8"):
            if l.strip():
                done.add(json.loads(l)["id"])
    todo = [(hashlib.md5(json.dumps(m, ensure_ascii=False).encode()).hexdigest()[:16], m) for m in msgs_all]
    todo = [(i, m) for i, m in todo if i not in done]
    print(f"đã có {len(done)}, còn {len(todo)}", flush=True)

    sem = asyncio.Semaphore(a.concurrency)
    stats = defaultdict(int)
    lock = asyncio.Lock()
    async with httpx.AsyncClient(timeout=1800) as cli:
        async def one(uid, msgs):
            async with sem:
                body = {"model": a.model, "messages": msgs, "max_tokens": a.max_tokens, "temperature": a.temperature,
                        "chat_template_kwargs": {"enable_thinking": not a.no_think}}
                try:
                    r = (await cli.post(f"{a.server.rstrip('/')}/v1/chat/completions", json=body)).json()["choices"][0]
                except Exception:  # noqa: BLE001
                    stats["lỗi"] += 1
                    return
            if r.get("finish_reason") == "length":
                stats["bị cắt"] += 1
                return
            msg = r["message"]
            text = msg.get("content") or ""
            rc = msg.get("reasoning_content") or msg.get("reasoning")
            if rc and "<think>" not in text:  # server bật --reasoning-parser: ghép lại đúng như model đã sinh
                text = f"<think>\n{rc.strip()}\n</think>\n\n{text.strip()}"
            if not text.strip():
                stats["rỗng"] += 1
                return
            rec = {"id": uid, "conversations": msgs + [{"role": "assistant", "content": text}]}
            async with lock:
                with open(out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["ghi"] += 1
                if stats["ghi"] % 200 == 0:
                    print(f"  {stats['ghi']}/{len(todo)} | {dict(stats)}", flush=True)

        await asyncio.gather(*(one(i, m) for i, m in todo))
    print("xong:", dict(stats), "->", out)


if __name__ == "__main__":
    asyncio.run(main())
