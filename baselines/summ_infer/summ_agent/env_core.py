"""Lõi môi trường (không phụ thuộc verl): trạng thái một episode + 4 công cụ.

Dùng chung cho: tool của verl (RL), sinh quỹ đạo SFT theo luật, rejection sampling bằng teacher.
"""
import json
import re

from .textutils import BM25

SYSTEM_PROMPT = (
    "Bạn là trợ lý tóm tắt văn bản tiếng Việt, làm việc bằng công cụ. Nội dung văn bản KHÔNG có sẵn trong hội thoại, "
    "bạn phải dùng công cụ để đọc.\n"
    "Quy trình:\n"
    "1. Dùng read_document để đọc văn bản theo từng đoạn câu, dùng search để tìm thông tin cụ thể. "
    "Có thể có văn bản không liên quan tới chủ đề chung: hãy kiểm tra nhanh phần đầu và bỏ qua chúng.\n"
    "2. Dùng mark_evidence để đánh dấu các câu quan trọng nhất (mã câu dạng d0_s3) làm bằng chứng.\n"
    "3. Dùng submit_summary để nộp bản tóm tắt cuối cùng, đúng văn phong được yêu cầu, "
    "chỉ dựa trên thông tin đã đọc qua công cụ.\n"
    "Mỗi lượt chỉ gọi một công cụ. Số câu được đọc có giới hạn, hãy đọc có chọn lọc."
)

# Chỉ dùng các khoá mà OpenAIFunctionToolSchema của verl giữ lại (type, description) để schema
# trong dữ liệu SFT trùng khớp từng ký tự với schema lúc rollout RL.
TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "read_document",
        "description": "Đọc một đoạn câu liên tiếp của văn bản. Mỗi câu trả về kèm mã câu.",
        "parameters": {"type": "object", "properties": {
            "doc_id": {"type": "string", "description": "Mã văn bản, ví dụ d0"},
            "start": {"type": "integer", "description": "Chỉ số câu bắt đầu (mặc định 0)"},
            "count": {"type": "integer", "description": "Số câu cần đọc (mặc định 10, tối đa 20)"},
        }, "required": ["doc_id"]}}},
    {"type": "function", "function": {
        "name": "search",
        "description": "Tìm các câu liên quan tới truy vấn trong tất cả văn bản hoặc trong một văn bản.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "Truy vấn tìm kiếm"},
            "doc_id": {"type": "string", "description": "Giới hạn tìm trong văn bản này (không bắt buộc)"},
            "top_k": {"type": "integer", "description": "Số câu trả về (mặc định 5, tối đa 10)"},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "mark_evidence",
        "description": "Đánh dấu các câu đã đọc làm bằng chứng cho bản tóm tắt.",
        "parameters": {"type": "object", "properties": {
            "sentence_ids": {"type": "string", "description": "Danh sách mã câu, phân tách bằng dấu phẩy, ví dụ: d0_s1,d0_s4,d1_s2"},
        }, "required": ["sentence_ids"]}}},
    {"type": "function", "function": {
        "name": "submit_summary",
        "description": "Nộp bản tóm tắt cuối cùng. Sau khi nộp, phiên làm việc kết thúc.",
        "parameters": {"type": "object", "properties": {
            "summary": {"type": "string", "description": "Bản tóm tắt hoàn chỉnh"},
        }, "required": ["summary"]}}},
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]

MAX_READ = 20
MAX_TOPK = 10


class ToolError(Exception):
    pass


class Episode:
    def __init__(self, env: dict | str):
        env = json.loads(env) if isinstance(env, str) else env
        self.env = env
        self.docs = {d["doc_id"]: d for d in env["docs"]}
        self.sent = {}  # sid -> (doc_id, idx, text)
        for d in env["docs"]:
            for i, s in enumerate(d["sentences"]):
                self.sent[s["id"]] = (d["doc_id"], i, s["text"])
        self.all_ids = list(self.sent)
        self.budget = env.get("read_budget") or len(self.all_ids)
        self.read_ids: list[str] = []
        self._read_set: set[str] = set()
        self.marked: list[str] = []
        self.summary: str | None = None
        self.submitted = False
        self.n_calls = 0
        self.n_errors = 0
        self.calls: list[str] = []
        self._bm25 = None

    # ---------- tiện ích ----------
    def _doc_id(self, x) -> str:
        x = str(x).strip()
        if re.fullmatch(r"\d+", x):
            x = f"d{x}"
        if x not in self.docs:
            raise ToolError(f"Không có văn bản '{x}'. Các mã hợp lệ: {', '.join(self.docs)}")
        return x

    def _consume(self, ids: list[str]) -> tuple[list[str], bool]:
        """Ghi nhận câu được hiển thị; trả về (câu được hiển thị, có bị cắt do hết ngân sách không)."""
        shown, cut = [], False
        for sid in ids:
            if sid in self._read_set:
                shown.append(sid)
                continue
            if len(self.read_ids) >= self.budget:
                cut = True
                continue
            self._read_set.add(sid)
            self.read_ids.append(sid)
            shown.append(sid)
        return shown, cut

    def _budget_note(self) -> str:
        return f"(ngân sách còn {max(0, self.budget - len(self.read_ids))} câu)"

    # ---------- công cụ ----------
    def read_document(self, doc_id, start=0, count=10) -> str:
        did = self._doc_id(doc_id)
        sents = self.docs[did]["sentences"]
        start = max(0, int(start or 0))
        count = max(1, min(MAX_READ, int(count or 10)))
        if start >= len(sents):
            raise ToolError(f"{did} chỉ có {len(sents)} câu (chỉ số 0–{len(sents) - 1}).")
        ids = [s["id"] for s in sents[start:start + count]]
        shown, cut = self._consume(ids)
        lines = [f"[{sid}] {self.sent[sid][2]}" for sid in shown]
        end = start + len(ids)
        tail = f"\n— {did}: câu {start}–{end - 1} / tổng {len(sents)} câu"
        tail += f"; còn {len(sents) - end} câu phía sau" if end < len(sents) else "; đã hết văn bản"
        if cut:
            tail += "\n— HẾT NGÂN SÁCH ĐỌC: một số câu không được hiển thị."
        return "\n".join(lines) + tail + " " + self._budget_note()

    def search(self, query, doc_id=None, top_k=5) -> str:
        if not str(query or "").strip():
            raise ToolError("Truy vấn rỗng.")
        if self._bm25 is None:
            self._bm25 = BM25([self.sent[s][2] for s in self.all_ids])
        top_k = max(1, min(MAX_TOPK, int(top_k or 5)))
        did = self._doc_id(doc_id) if doc_id not in (None, "", "null") else None
        scored = [(sc, sid) for sc, sid in zip(self._bm25.scores(str(query)), self.all_ids)
                  if sc > 0 and (did is None or self.sent[sid][0] == did)]
        scored.sort(key=lambda x: -x[0])
        ids = [sid for _, sid in scored[:top_k]]
        if not ids:
            return "Không tìm thấy câu phù hợp. " + self._budget_note()
        shown, cut = self._consume(ids)
        out = "\n".join(f"[{sid}] {self.sent[sid][2]}" for sid in shown)
        if cut:
            out += "\n— HẾT NGÂN SÁCH ĐỌC: một số kết quả không được hiển thị."
        return out + "\n" + self._budget_note()

    def mark_evidence(self, sentence_ids) -> str:
        if isinstance(sentence_ids, str):
            ids = [x.strip() for x in re.split(r"[,\s;]+", sentence_ids) if x.strip()]
        else:
            ids = [str(x).strip() for x in (sentence_ids or [])]
        if not ids:
            raise ToolError("Chưa cung cấp mã câu.")
        unknown = [i for i in ids if i not in self.sent]
        unread = [i for i in ids if i in self.sent and i not in self._read_set]
        ok = [i for i in ids if i in self._read_set]
        for i in ok:
            if i not in self.marked:
                self.marked.append(i)
        msg = f"Đã đánh dấu {len(ok)} câu (tổng {len(self.marked)})."
        if unknown:
            msg += f" Mã không tồn tại: {', '.join(unknown[:5])}."
        if unread:
            msg += f" Chưa đọc nên không thể đánh dấu: {', '.join(unread[:5])}."
        if unknown or unread:
            self.n_errors += 1
        return msg

    def submit_summary(self, summary) -> str:
        summary = str(summary or "").strip()
        if len(summary) < 20:
            raise ToolError("Bản tóm tắt rỗng hoặc quá ngắn.")
        self.summary, self.submitted = summary, True
        return "Đã nhận bản tóm tắt. Phiên làm việc kết thúc."

    # ---------- dispatcher ----------
    def call(self, name: str, args: dict) -> str:
        self.n_calls += 1
        self.calls.append(name)
        if self.submitted:
            self.n_errors += 1
            return "Phiên đã kết thúc vì bản tóm tắt đã được nộp."
        fn = {"read_document": self.read_document, "search": self.search,
              "mark_evidence": self.mark_evidence, "submit_summary": self.submit_summary}.get(name)
        if fn is None:
            self.n_errors += 1
            return f"Không có công cụ '{name}'."
        try:
            return fn(**(args or {}))
        except ToolError as e:
            self.n_errors += 1
            return f"Lỗi: {e}"
        except (TypeError, ValueError) as e:
            self.n_errors += 1
            return f"Lỗi tham số: {e}"

    def state(self) -> dict:
        return {"read_ids": list(self.read_ids), "marked_ids": list(self.marked), "summary": self.summary or "",
                "submitted": self.submitted, "n_calls": self.n_calls, "n_errors": self.n_errors,
                "calls": list(self.calls)}
