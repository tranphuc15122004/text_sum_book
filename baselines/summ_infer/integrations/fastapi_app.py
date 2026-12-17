"""Lớp HTTP (FastAPI) cho service tóm tắt đã triển khai, có System One. Giữ hợp đồng cũ POST /summarize -> {"output"},
thêm các trường kiểm chứng; thêm POST /check (kiểm bản tóm tắt có sẵn) và GET /health.

    pip install fastapi uvicorn
    SUMM_CONFIG=models.json uvicorn integrations.fastapi_app:app --host 0.0.0.0 --port 8320 --workers 1

Ghép vào service đã có: hoặc chạy file này, hoặc chép 3 hàm xử lý vào app sẵn có (chỉ cần `svc = SummService(...)`).
Một tiến trình là đủ (SummService an toàn đa luồng, gọi các server model qua HTTP); FastAPI chạy hàm `def` trong threadpool.

POST /summarize   {"input": ["văn bản", ...], "query": "...", "attribute": ["..."], "style": "báo chí-công luận",
                   "length": 150, "legal": null}
  -> {"output": "...", "verification": {...}, "review": {...}, "model": "8b", "route": "...", "latency_s": 3.2}
POST /check       {"input": [...], "summary": "...", "kind": "auto"}  -> {"kind", "verification", "review"}
GET  /health      -> {"models": {...}, "decider": {...}}
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from summ_agent import decide as _decide  # noqa: E402
from summ_agent.service import SummService  # noqa: E402

# tên văn phong tiếng Việt của API cũ -> khoá văn phong của summ_agent
STYLE_VI = {"hành chính-công vụ": "administrative", "hành chính": "administrative", "khoa học": "scientific",
            "báo chí-công luận": "journalism", "báo chí": "journalism", "chính luận": "political",
            "sinh hoạt": "daily"}
MAX_CHARS = int(os.getenv("SUMM_MAX_CHARS", "400000"))

app = FastAPI(title="summ-vi", version="1.0")
svc = SummService(os.getenv("SUMM_CONFIG", str(ROOT / "models.json")))


class SummReq(BaseModel):
    input: list[str] = Field(..., min_length=1)
    query: str | None = None                  # trọng tâm tự do ("nêu rõ trách nhiệm của các bộ")
    attribute: list[str] | None = None        # các khía cạnh cần nêu
    style: str | None = None                  # tên tiếng Việt (STYLE_VI) hoặc khoá summ_agent (journalism, ...)
    length: int | None = None                 # số tiếng (âm tiết) mong muốn
    legal: bool | None = None                 # None: tự nhận văn bản pháp luật (có từ 2 "Điều N.")


class CheckReq(BaseModel):
    input: list[str] = Field(..., min_length=1)
    summary: str
    kind: str = "auto"                        # auto | summarize | summarize_legal


def _texts(xs: list[str]) -> list[str]:
    t = [x for x in xs if x and x.strip()]
    if not t:
        raise HTTPException(400, "input rỗng")
    if sum(map(len, t)) > MAX_CHARS:
        raise HTTPException(413, f"văn bản quá dài (> {MAX_CHARS} ký tự)")
    return t


def _verif(v: dict | None) -> dict | None:
    if not v:
        return None
    out = {"passed": v.get("passed"), "failed": v.get("failed", [])}
    if v.get("faithful"):
        out["faithful"] = {k: v["faithful"].get(k) for k in ("min", "mean", "n")}
    if v.get("legal_facts"):
        out["legal_facts"] = {k: v["legal_facts"].get(k) for k in ("n_loi", "n_canh_bao")}
    return out


@app.post("/summarize")
def summarize(r: SummReq):
    texts = _texts(r.input)
    style = STYLE_VI.get((r.style or "").strip().lower(), r.style or None)
    parts = [f"khoảng {r.length} từ"] if r.length else []
    focus = "; ".join(x.strip() for x in [r.query or "", *(r.attribute or [])] if x and x.strip())
    if focus:
        parts.append(f"tập trung vào: {focus}")
    request = ", ".join(parts)
    legal = r.legal if r.legal is not None else len(_decide.articles_of("\n\n".join(texts))) >= 2
    t0 = time.time()
    try:
        if legal:
            res = svc.summarize_legal(texts, request=request)
        elif focus:      # yêu cầu tự do: System One định tuyến (model chuyên biệt hay model tổng quát)
            res = svc.summarize_auto(texts, request=request, style=style)
        else:
            res = svc.summarize(texts, request=request, style=style)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"{type(e).__name__}: {e}"[:300])
    return {"output": res.get("summary", ""), "verification": _verif(res.get("verification")),
            "review": res.get("review"), "model": res.get("model_size"), "route": res.get("route"),
            "legal": legal, "latency_s": round(time.time() - t0, 3)}


@app.post("/check")
def check(r: CheckReq):
    if r.kind not in ("auto", "summarize", "summarize_legal"):
        raise HTTPException(400, "kind: auto | summarize | summarize_legal")
    out = svc.check_summary(_texts(r.input), r.summary, kind=r.kind)
    return {"kind": out["kind"], "verification": _verif(out["verification"]), "review": out["review"]}


@app.get("/health")
def health():
    return {"models": svc.status(), "decider": svc.decider_status()}
