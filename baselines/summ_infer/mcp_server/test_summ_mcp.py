"""Kiểm tra MCP server KHÔNG cần model thật (SummService giả): liệt kê tool, gọi thử, kiểm tra cache và chặn đường dẫn ngoài doc_root.
    python3 mcp_server/test_summ_mcp.py      (mcp 2.x; với mcp 1.x đổi streamable_http_client -> streamablehttp_client)
"""
import os, sys, threading, time, json, asyncio, tempfile
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import summ_mcp as M

class Stub:
    def status(self): return {"8b": {"healthy": True, "role": "think"}}
    def summarize(self, texts, **kw):
        return {"summary": "Tóm tắt: " + texts[0][:20], "evidence_ids": ["d0_s1"], "verification": {"passed": True, "failed": []},
                "model_size": "8b", "length_ok": True, "style": kw.get("style")}
    def summarize_legal(self, texts, **kw): raise RuntimeError("không model nào trả lời được")
    summarize_structured = summarize; extract = summarize
    def check_summary(self, texts, summary, kind="auto"):
        bad = "xử phạt" in summary
        return {"kind": "summarize", "verification": {"passed": not bad, "failed": ["faithful"] if bad else [],
                "faithful": {"min": 0.08 if bad else 0.95, "mean": 0.5, "n": 2, "low": []}},
                "review": {"required": bad, "reasons": [], "items": [{"type": "faithful", "sentence": summary}] if bad else []}}
    def decider_status(self): return {"configured": True, "healthy": True}
    def summarize_auto(self, texts, **kw): return {**self.summarize(texts), "route": "general", "route_reason": "yêu cầu tự do"}

d = tempfile.mkdtemp(); open(os.path.join(d, "a.txt"), "w").write("Câu một ngắn. Câu hai rất quan trọng với mọi người. Câu ba.")
ev = M._pack({"summary": "x", "evidence_ids": ["d0_s0", "d0_s1"]}, ["Nam miền Bắc. Câu hai rất quan trọng với mọi người."])
assert [e["id"] for e in ev["evidence"]] == ["d0_s1"], ev        # mẩu ngắn bị lọc
assert "evidence" not in M._pack({"summary": "x", "evidence_ids": ["d0_s1"], "long_doc": {"n_chunks": 8}},
                                 ["A b c d e. Câu hai rất quan trọng với mọi người."]), "long_doc: không có evidence"
print("evidence: lọc mẩu ngắn, bỏ khi tóm tắt phân cấp")
M.Ctx.svc = Stub(); M.Ctx.doc_root = M.Path(d).resolve(); M.Ctx.sem = threading.Semaphore(4)
srv = M.build_server("127.0.0.1", 8399)
threading.Thread(target=lambda: srv.run(transport="streamable-http", host="127.0.0.1", port=8399) if M._MCP_V2
                 else srv.run(transport="streamable-http"), daemon=True).start()
time.sleep(2)

async def main():
    try:
        from mcp.client.streamable_http import streamable_http_client
    except ImportError:  # mcp 1.x
        from mcp.client.streamable_http import streamablehttp_client as streamable_http_client
    from mcp import ClientSession
    async with streamable_http_client("http://127.0.0.1:8399/mcp") as conn:
        r, w = conn[0], conn[1]
        async with ClientSession(r, w) as s:
            await s.initialize()
            tools = await s.list_tools()
            print([t.name for t in tools.tools])
            
            for name, args in [("summarize", {"doc_paths": ["a.txt"], "style": "sapo"}),
                               ("summarize", {"doc_paths": ["a.txt"], "style": "sapo"}),
                               ("summarize", {"doc_paths": ["../etc/passwd"]}),
                               ("summarize_legal", {"text": "Điều 1."}),
                               ("summarize_auto", {"text": "abc. def.", "request": "nêu trách nhiệm"}),
                               ("check_summary", {"text": "abc. def.", "summary": "Bộ xử phạt."}),
                               ("service_status", {})]:
                res = await s.call_tool(name, args)
                out = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None) or res.content[0].text
                print(f"{name}: {str(out)[:160]}")
asyncio.run(main())
