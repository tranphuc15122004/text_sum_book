"""MCP server cho module tóm tắt tiếng Việt: để các agent harness (DeepSeek Harness, Claude Code, harness nội bộ...) gọi
SummService như một TOOL. Không sửa gì trong summ_agent/ hay models.json: chỉ bọc SummService sẵn có.

    pip install "mcp>=1.10"                         # hỗ trợ cả mcp 1.x (FastMCP) và 2.x (MCPServer)
    python3 mcp_server/summ_mcp.py --config models.json --transport http --host 0.0.0.0 --port 8310 --doc_root /data/docs
    python3 mcp_server/summ_mcp.py --config models.json --transport stdio        # harness tự chạy tiến trình con

Tool: summarize, summarize_legal, summarize_structured, extract_key_sentences, summarize_auto, check_summary,
service_status. Cổng mặc định 8310 (8300 là System One của jev_decide).
Đầu vào văn bản: `text` (một văn bản), `texts` (nhiều văn bản), hoặc `doc_paths` (đường dẫn TƯƠNG ĐỐI trong --doc_root:
harness không phải nhồi cả văn bản vào lời gọi tool). Đầu ra: JSON có summary, câu nguồn của trích dẫn (evidence),
kết quả kiểm chứng, model, route, độ trễ. Kết quả được nhớ theo (tool, nội dung, tham số) trong --cache_size lần gọi gần nhất.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # để import summ_agent khi chạy từ bất kỳ thư mục nào

from summ_agent.service import SummService  # noqa: E402
from summ_agent.styles import STYLES  # noqa: E402
from summ_agent.textutils import split_sentences  # noqa: E402

try:
    from summ_agent.styles import DATASET_STYLES  # noqa: E402
except ImportError:  # bản cũ
    DATASET_STYLES = {}
try:
    from summ_agent.persona import PERSONAS  # noqa: E402
except ImportError:
    PERSONAS = {}

try:  # mcp 2.x
    from mcp.server.mcpserver import MCPServer as _Server
    _MCP_V2 = True
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
    _MCP_V2 = False
import anyio  # đi kèm mcp

ALL_STYLES = list(STYLES) + list(DATASET_STYLES)
INSTRUCTIONS = (
    "Tóm tắt văn bản tiếng Việt bằng model chuyên biệt chạy tại chỗ (không gửi dữ liệu ra ngoài). Dùng khi cần tóm tắt "
    "bám sát văn bản, đúng độ dài / văn phong / người đọc, văn bản pháp luật có trích dẫn điều-khoản, hoặc báo cáo hành "
    "chính có bố cục. Mọi tool nhận text, texts hoặc doc_paths; kết quả có verification.passed (đã qua kiểm chứng không "
    "bịa số liệu / tên riêng, không bị cắt, đúng độ dài, từng câu được câu nguồn hỗ trợ), evidence (câu nguồn trong văn "
    "bản) và review (review.required = true: cần người xem trước khi dùng; review.items chỉ đúng câu / điều cần xem). "
    "Có bản tóm tắt sẵn (người viết, model khác) thì dùng check_summary để kiểm mà không sinh lại. Văn bản pháp luật: "
    "kết quả không phải tư vấn pháp lý, luôn cần người duyệt.")


class Ctx:
    svc: SummService
    doc_root: Path | None = None
    max_chars: int = 400_000
    cache: OrderedDict = OrderedDict()
    cache_size: int = 256
    lock = threading.Lock()
    sem: threading.Semaphore


# ------------------------------------------------------------------ tiện ích
def _load_texts(text: str | None, texts: list[str] | None, doc_paths: list[str] | None) -> list[str]:
    out: list[str] = []
    if text:
        out.append(text)
    out += [t for t in (texts or []) if t and t.strip()]
    for p in doc_paths or []:
        if Ctx.doc_root is None:
            raise ValueError("server chưa bật --doc_root nên không đọc được doc_paths; hãy gửi text")
        f = (Ctx.doc_root / p).resolve()
        if not str(f).startswith(str(Ctx.doc_root) + os.sep) or not f.is_file():
            raise ValueError(f"doc_paths không hợp lệ hoặc không tồn tại trong doc_root: {p}")
        out.append(f.read_text(encoding="utf-8", errors="replace"))
    if not out:
        raise ValueError("cần ít nhất một trong: text, texts, doc_paths")
    n = sum(len(t) for t in out)
    if n > Ctx.max_chars:
        raise ValueError(f"văn bản quá dài ({n} ký tự > {Ctx.max_chars}); chia nhỏ hoặc tăng --max_chars")
    return out


def _evidence(texts: list[str], ids) -> list[dict]:
    if not ids:
        return []
    sent = {f"d{k}_s{j}": s for k, t in enumerate(texts) for j, s in enumerate(split_sentences(t))}
    return [{"id": i, "sentence": sent[i]} for i in dict.fromkeys(ids) if i in sent]


def _verif(v: dict) -> dict:
    """Kiểm chứng gọn cho model điều phối: đạt / trượt, và tóm lược System One (faithful) + legal_facts."""
    out = {"passed": v.get("passed"), "failed": v.get("failed", []), "unsupported": v.get("unsupported", [])}
    f = v.get("faithful")
    if f:
        out["faithful"] = {"min": f.get("min"), "mean": f.get("mean"), "n": f.get("n")}
    lf = v.get("legal_facts")
    if lf:
        out["legal_facts"] = {"n_loi": lf.get("n_loi"), "n_canh_bao": lf.get("n_canh_bao")}
    return out


def _pack(res: dict, texts: list[str]) -> dict:
    v = res.get("verification") or {}
    out = {
        "summary": res.get("summary", ""),
        "verification": _verif(v) if v else None,
        "review": res.get("review"),
        "model": res.get("model_size"), "route": res.get("route"), "route_reason": res.get("route_reason"),
        "latency_s": res.get("latency_s"),
    }
    out = {k: v for k, v in out.items() if v is not None}
    for k in ("style", "persona", "length_ok", "n_units", "template", "doc_type", "truncated"):
        if res.get(k) is not None:
            out[k] = res[k]
    # văn bản dài (tóm tắt phân cấp) không có mã câu trích thật; dòng tiêu đề / mẩu ngắn không phải bằng chứng
    ev = [] if res.get("long_doc") else _evidence(texts, res.get("evidence_ids") or res.get("ids"))
    ev = [e for e in ev if len(e["sentence"].split()) >= 5]
    if ev:
        out["evidence"] = ev
    if res.get("long_doc"):
        ld = res["long_doc"]
        out["long_doc"] = {k: ld[k] for k in ("reason", "n_chunks", "n_parts") if k in ld}
    return out


async def _run(tool: str, texts: list[str], fn, **kw) -> dict:
    key = hashlib.sha256(json.dumps([tool, texts, kw], ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    with Ctx.lock:
        if key in Ctx.cache:
            Ctx.cache.move_to_end(key)
            return {**Ctx.cache[key], "cached": True}

    def call():
        with Ctx.sem:  # giới hạn số yêu cầu đồng thời gửi tới các server model
            t0 = time.time()
            res = fn(texts, **{k: v for k, v in kw.items() if v is not None})
            res.setdefault("latency_s", round(time.time() - t0, 3))
            return res

    try:
        res = _pack(await anyio.to_thread.run_sync(call), texts)
    except Exception as e:  # noqa: BLE001 - trả lỗi rõ ràng cho model điều phối thay vì làm hỏng phiên
        return {"error": f"{type(e).__name__}: {e}"[:500]}
    with Ctx.lock:
        Ctx.cache[key] = res
        while len(Ctx.cache) > Ctx.cache_size:
            Ctx.cache.popitem(last=False)
    return res


# ------------------------------------------------------------------ server + tool
def build_server(host: str, port: int):
    kw = {"instructions": INSTRUCTIONS}
    srv = _Server("summ-vi", **kw) if _MCP_V2 else _Server("summ-vi", host=host, port=port, **kw)

    @srv.tool(description=(
        "Tóm tắt viết lại văn bản tiếng Việt (một hoặc nhiều văn bản). request: yêu cầu độ dài tự nhiên, vd 'từ 3 đến 5 câu', "
        "'khoảng 120 từ'. style: " + ", ".join(ALL_STYLES) + " (sapo = kiểu sapo báo chí, huong_dan = các bước, sach = "
        "tóm tắt sách). persona (người đọc): " + ", ".join(PERSONAS) + ". size: cỡ model (mặc định theo models.json)."))
    async def summarize(text: str | None = None, texts: list[str] | None = None, doc_paths: list[str] | None = None,
                        request: str = "", style: str | None = None, persona: str | None = None,
                        size: str | None = None) -> dict[str, Any]:
        t = _load_texts(text, texts, doc_paths)
        return await _run("summarize", t, Ctx.svc.summarize, request=request, style=style, persona=persona, size=size)

    @srv.tool(description=(
        "Tóm tắt VĂN BẢN QUY PHẠM PHÁP LUẬT (luật, nghị định, thông tư, quyết định...) thành Markdown có trích dẫn "
        "Điều/khoản/điểm, số hiệu, ngày hiệu lực. template: auto | tong_quan | theo_dieu | sua_doi. status: tình trạng "
        "hiệu lực lấy từ cơ sở dữ liệu (nếu có) - model KHÔNG tự kết luận còn / hết hiệu lực."))
    async def summarize_legal(text: str | None = None, doc_paths: list[str] | None = None, template: str = "auto",
                              status: str | None = None, request: str = "", size: str | None = None) -> dict[str, Any]:
        t = _load_texts(text, None, doc_paths)
        return await _run("summarize_legal", t, Ctx.svc.summarize_legal, template=template, status=status,
                          request=request, size=size)

    @srv.tool(description=(
        "Tóm tắt hành chính CÓ BỐ CỤC (báo cáo, tờ trình): các mục **N. TIÊU ĐỀ** + gạch đầu dòng, số hiệu / ngày giữ "
        "đúng văn bản gốc. n_sections: số mục mong muốn; n_bullets: số dòng mỗi mục; domain: lĩnh vực (tuỳ chọn)."))
    async def summarize_structured(text: str | None = None, texts: list[str] | None = None,
                                   doc_paths: list[str] | None = None, n_sections: int | None = None,
                                   n_bullets: int | None = None, request: str = "", domain: str | None = None,
                                   size: str | None = None) -> dict[str, Any]:
        t = _load_texts(text, texts, doc_paths)
        return await _run("summarize_structured", t, Ctx.svc.summarize_structured, n_sections=n_sections,
                          n_bullets=n_bullets, request=request, domain=domain, size=size)

    @srv.tool(description="Trích NGUYÊN VĂN n_sentences câu quan trọng nhất của văn bản (theo thứ tự trong văn bản).")
    async def extract_key_sentences(text: str | None = None, texts: list[str] | None = None,
                                    doc_paths: list[str] | None = None, n_sentences: int = 5,
                                    size: str | None = None) -> dict[str, Any]:
        t = _load_texts(text, texts, doc_paths)
        return await _run("extract", t, Ctx.svc.extract, n_sentences=n_sentences, size=size)

    @srv.tool(description=(
        "Tóm tắt với yêu cầu TỰ DO của người dùng (vd 'nêu rõ trách nhiệm của các bộ ngành'): tự định tuyến - yêu cầu chỉ "
        "về độ dài / văn phong dùng model chuyên biệt, yêu cầu tự do dùng model tổng quát tại chỗ (nếu đã cấu hình). "
        "structured=true: bố cục hành chính Markdown. Kết quả có route cho biết đã đi đường nào."))
    async def summarize_auto(text: str | None = None, texts: list[str] | None = None, doc_paths: list[str] | None = None,
                             request: str = "", style: str | None = None, structured: bool = False) -> dict[str, Any]:
        t = _load_texts(text, texts, doc_paths)
        return await _run("summarize_auto", t, Ctx.svc.summarize_auto, request=request, style=style,
                          structured=structured)

    @srv.tool(description=(
        "KIỂM một bản tóm tắt CÓ SẴN so với văn bản nguồn, không sinh lại: System One (mô hình quyết định) kiểm từng câu "
        "có được câu nguồn hỗ trợ không; văn bản pháp luật thêm kiểm số liệu, ranh giới, nghĩa vụ, ngoại lệ, điều kiện "
        "bị bỏ. kind: auto | summarize | summarize_legal. Trả verification + review (câu / điều cần người xem)."))
    async def check_summary(summary: str, text: str | None = None, texts: list[str] | None = None,
                            doc_paths: list[str] | None = None, kind: str = "auto") -> dict[str, Any]:
        t = _load_texts(text, texts, doc_paths)

        def call():
            with Ctx.sem:
                t0 = time.time()
                r = Ctx.svc.check_summary(t, summary, kind=kind)
                return {"kind": r["kind"], "verification": _verif(r["verification"]), "review": r["review"],
                        "latency_s": round(time.time() - t0, 3)}
        try:
            return await anyio.to_thread.run_sync(call)
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"[:500]}

    @srv.tool(description=("Trạng thái các model tóm tắt (cỡ, vai trò, còn phản hồi không) và System One (decider). "
                           "Gọi khi tool khác báo lỗi."))
    async def service_status() -> dict[str, Any]:
        def call():
            st = {"models": Ctx.svc.status()}
            if hasattr(Ctx.svc, "decider_status"):
                st["decider"] = Ctx.svc.decider_status()
            return st
        return await anyio.to_thread.run_sync(call)

    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE.parent / "models.json"))
    ap.add_argument("--transport", choices=["stdio", "http"], default="http")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8310)  # 8300 = System One
    ap.add_argument("--doc_root", default=None, help="thư mục cho phép đọc doc_paths (không đặt = chỉ nhận text)")
    ap.add_argument("--max_chars", type=int, default=400_000)
    ap.add_argument("--max_concurrency", type=int, default=16)
    ap.add_argument("--cache_size", type=int, default=256)
    ap.add_argument("--export_openai_tools", default=None,
                    help="chỉ ghi định nghĩa tool dạng OpenAI function calling ra file JSON rồi thoát (cho harness không dùng MCP)")
    a = ap.parse_args()
    if a.export_openai_tools:
        tools = anyio.run(build_server(a.host, a.port).list_tools)
        spec = [{"type": "function", "function": {"name": t.name, "description": t.description,
                                                  "parameters": getattr(t, "input_schema", None) or getattr(t, "inputSchema")}}
                for t in tools]
        Path(a.export_openai_tools).write_text(json.dumps(spec, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(spec)} tool -> {a.export_openai_tools}")
        return
    Ctx.svc = SummService(a.config)
    Ctx.doc_root = Path(a.doc_root).resolve() if a.doc_root else None
    Ctx.max_chars, Ctx.cache_size = a.max_chars, a.cache_size
    Ctx.sem = threading.Semaphore(a.max_concurrency)
    srv = build_server(a.host, a.port)
    if a.transport == "stdio":
        srv.run(transport="stdio")
    else:
        print(f"MCP summ-vi: http://{a.host}:{a.port}/mcp  (mcp {'2.x' if _MCP_V2 else '1.x'})", file=sys.stderr)
        if _MCP_V2:
            srv.run(transport="streamable-http", host=a.host, port=a.port)
        else:
            srv.run(transport="streamable-http")


if __name__ == "__main__":
    main()
