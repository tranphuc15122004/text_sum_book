"""Gọi thử MCP server summ-vi đang chạy với MODEL THẬT (khác test_summ_mcp.py dùng SummService giả).

    $VENV_MCP/bin/python mcp_server/try_client.py <file .txt tiếng Việt> [--url http://127.0.0.1:8310/mcp] [--legal] [--check tom_tat.md]

In: danh sách tool, service_status, summarize 2 lần (lần 2 phải có "cached": true), extract_key_sentences;
--legal: gọi thêm summarize_legal (file nên là văn bản pháp luật).
"""
import argparse
import asyncio
import json

from mcp import ClientSession

try:
    from mcp.client.streamable_http import streamable_http_client as http_client  # mcp 2.x
except ImportError:
    from mcp.client.streamable_http import streamablehttp_client as http_client  # mcp 1.x


async def main(a):
    text = open(a.file, encoding="utf-8").read()
    calls = [("service_status", {}),
             ("summarize", {"text": text, "request": "từ 3 đến 5 câu", "style": "journalism"}),
             ("summarize", {"text": text, "request": "từ 3 đến 5 câu", "style": "journalism"}),
             ("extract_key_sentences", {"text": text, "n_sentences": 3})]
    if a.legal:
        calls.append(("summarize_legal", {"text": text}))
    if a.check:   # kiểm một bản tóm tắt có sẵn (file .txt / .md), không sinh lại
        calls.append(("check_summary", {"text": text, "summary": open(a.check, encoding="utf-8").read()}))
    async with http_client(a.url) as conn:
        async with ClientSession(conn[0], conn[1]) as s:
            await s.initialize()
            print("tool:", [t.name for t in (await s.list_tools()).tools])
            for name, args in calls:
                r = await s.call_tool(name, args)
                out = getattr(r, "structured_content", None) or getattr(r, "structuredContent", None) or r.content[0].text
                print(f"\n=== {name}\n" + json.dumps(out, ensure_ascii=False, indent=1)[:2000])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--url", default="http://127.0.0.1:8310/mcp")
    ap.add_argument("--legal", action="store_true")
    ap.add_argument("--check", default=None, help="file bản tóm tắt có sẵn để gọi check_summary")
    asyncio.run(main(ap.parse_args()))
