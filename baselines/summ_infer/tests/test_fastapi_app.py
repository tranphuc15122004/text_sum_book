#!/usr/bin/env python3
"""Lớp FastAPI (integrations/fastapi_app.py) với SummService giả: hợp đồng /summarize cũ giữ "output", chọn đúng đường
(pháp luật / trọng tâm / thường), đổi văn phong tiếng Việt, /check và /health.   python tests/test_fastapi_app.py
(cần: pip install fastapi httpx)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402
import integrations.fastapi_app as A  # noqa: E402

calls = []


class Stub:
    def _r(self, name, texts, kw):
        calls.append((name, kw))
        return {"summary": f"{name} ok", "model_size": "8b", "verification": {"passed": True, "failed": [],
                "faithful": {"min": 0.97, "mean": 0.99, "n": 3, "low": []}}, "review": {"required": name == "legal",
                "reasons": [], "items": []}}
    def summarize(self, texts, **kw): return self._r("summarize", texts, kw)
    def summarize_auto(self, texts, **kw): return {**self._r("auto", texts, kw), "route": "trong_tam"}
    def summarize_legal(self, texts, **kw): return self._r("legal", texts, kw)
    def check_summary(self, texts, summary, kind="auto"):
        return {"kind": "summarize", "verification": {"passed": False, "failed": ["faithful"]},
                "review": {"required": True, "reasons": [], "items": [{"type": "faithful", "sentence": summary}]}}
    def status(self): return {"8b": {"healthy": True}}
    def decider_status(self): return {"configured": True, "healthy": True}


def ok(c, m):
    print(("ok   " if c else "FAIL ") + m)
    if not c:
        sys.exit(1)


A.svc = Stub()
c = TestClient(A.app)
r = c.post("/summarize", json={"input": ["Văn bản thường. Câu hai."], "style": "báo chí-công luận", "length": 120}).json()
ok(r["output"] == "summarize ok" and calls[-1][1] == {"request": "khoảng 120 từ", "style": "journalism"},
   f"thường: giữ 'output', đổi văn phong + độ dài: {calls[-1]}")
ok(r["verification"]["faithful"]["min"] == 0.97 and "low" not in r["verification"]["faithful"], "trả tóm lược System One")
r = c.post("/summarize", json={"input": ["Văn bản."], "query": "trách nhiệm các bộ", "attribute": ["kinh phí"]}).json()
ok(r["route"] == "trong_tam" and "tập trung vào: trách nhiệm các bộ; kinh phí" in calls[-1][1]["request"],
   f"có query / attribute -> summarize_auto: {calls[-1][1]}")
r = c.post("/summarize", json={"input": ["Điều 1. Phạm vi\nA.\nĐiều 2. Đối tượng\nB."]}).json()
ok(r["legal"] and r["output"] == "legal ok" and r["review"]["required"], "văn bản có Điều -> summarize_legal, cần duyệt")
r = c.post("/check", json={"input": ["Nguồn."], "summary": "Câu sai."}).json()
ok(not r["verification"]["passed"] and r["review"]["items"][0]["sentence"] == "Câu sai.", "/check chỉ ra câu cần xem")
ok(c.post("/check", json={"input": ["x"], "summary": "y", "kind": "bad"}).status_code == 400, "/check kind sai -> 400")
ok(c.post("/summarize", json={"input": ["  "]}).status_code == 400, "input rỗng -> 400")
ok(c.get("/health").json()["decider"]["healthy"], "/health có models + decider")
print("fastapi_app: all checks passed")
