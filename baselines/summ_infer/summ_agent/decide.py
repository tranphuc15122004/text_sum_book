"""System One (mô hình quyết định jev_decide) cho module tóm tắt — chỉ dùng thư viện chuẩn.

File này giống hệt nhau ở ba nơi (kiểm thử của jev_decide so từng byte):
  summ_infer_decide/summ_agent/decide.py      lúc suy luận: kiểm tra trung thực từng câu, định tuyến yêu cầu
  summ_agent_rl_decide/summ_agent/decide.py   lúc huấn luyện: thay LLM judge trong reward, ghi log nhãn judge
  jev_decide/jev_decide/integrations/summ_decide.py   lúc dựng dữ liệu huấn luyện mô hình quyết định
Câu hỏi và cách dựng trạng thái (state) phải giống hệt lúc huấn luyện mô hình quyết định; đổi câu chữ ở đây thì phải
sinh lại dữ liệu (scripts/import_summ_data.py của jev_decide) và huấn luyện lại.

Server: `python scripts/serve.py --model <export> --port 8300` của jev_decide (POST /v1/systemone).
Cấu hình qua tham số hoặc biến môi trường SUMM_DECIDER_URL, SUMM_DECIDER_KEY, SUMM_DECIDER_TIMEOUT.
Lỗi mạng / server -> trả None; nơi gọi tự quay về cách cũ (luật hoặc LLM judge), không bao giờ chặn việc tóm tắt.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request

VERSION = "summ-decide-1"

# ------------------------------------------------------------------------------------------------ câu hỏi
SCORE_1_5 = ["1 - rất kém", "2 - kém", "3 - trung bình", "4 - tốt", "5 - rất tốt"]

QUESTIONS = {
    # kiểm tra trung thực từng câu (suy luận) — state: faithful_sent_state()
    "faithful_sent": {"type": "noul", "instructions":
                      "Câu tóm tắt chỉ nêu thông tin có trong các câu nguồn và đúng với chúng: không thêm ý, không đổi "
                      "số liệu, tên riêng, thời gian, chủ thể, quan hệ hay mức độ khẳng định/phủ định."},
    # định tuyến yêu cầu người dùng — state: route_state()
    "route": {"type": "choice", "instructions": "Yêu cầu tóm tắt này cần được xử lý theo cách nào?",
              "criteria": {
                  "do_dai": "Chỉ nêu độ dài và/hoặc văn phong, người đọc (hoặc không yêu cầu gì thêm): tóm tắt văn "
                            "xuôi thông thường",
                  "trong_tam": "Có yêu cầu riêng về nội dung trọng tâm, góc nhìn hoặc cách trình bày tự do",
                  "bo_cuc": "Muốn bản tóm tắt theo bố cục văn bản hành chính, chia mục có tiêu đề",
                  "theo_dieu": "Văn bản pháp luật, muốn tóm tắt theo từng điều, khoản",
                  "trich_cau": "Muốn trích nguyên văn các câu quan trọng nhất"}},
    # chấm điểm thay LLM judge (huấn luyện) — state: judge_state()
    "coverage": {"type": "score", "instructions": "Mức đầy đủ: bản tóm tắt nêu đủ các ý chính của văn bản nguồn "
                 "(đối chiếu bản tham chiếu nếu có).", "criteria": SCORE_1_5},
    "faithfulness": {"type": "score", "instructions": "Mức trung thực: mọi thông tin đều đúng với văn bản nguồn, không "
                     "bịa, không sai số liệu, tên riêng.", "criteria": SCORE_1_5},
    "style": {"type": "score", "instructions": "Mức đúng văn phong yêu cầu.", "criteria": SCORE_1_5},
    "fluency": {"type": "score", "instructions": "Mức tự nhiên: tiếng Việt mạch lạc, không lặp.", "criteria": SCORE_1_5},
    # văn bản pháp luật (huấn luyện) — state: judge_state(kind="legal")
    "legal_coverage": {"type": "score", "instructions": "Mức đầy đủ: nêu đủ các quy định quan trọng (đối tượng, quyền/"
                       "nghĩa vụ, mức phạt, thời hạn, hiệu lực).", "criteria": SCORE_1_5},
    "legal_faithful": {"type": "score", "instructions": "Mức trung thực: mọi ý đúng nội dung điều khoản được trích, "
                       "không suy diễn.", "criteria": SCORE_1_5},
    # tóm tắt hành chính có cấu trúc (huấn luyện) — state: judge_state(kind="structured")
    "structured_coverage": {"type": "score", "instructions": "Mức đầy đủ thông tin chính của văn bản (tên, số hiệu, "
                            "ngày, cơ quan ban hành; mục đích, phạm vi; nội dung chính; kết luận, hiệu lực nếu có). "
                            "Không xét định dạng.", "criteria": SCORE_1_5},
}

JUDGE_SETS = {  # nhóm câu hỏi theo loại judge của summ_agent_rl
    "summary": ("coverage", "faithfulness", "style", "fluency"),
    "legal": ("legal_coverage", "legal_faithful"),
    "structured": ("structured_coverage",),
}
LLM_KEYS = {  # khoá JSON mà LLM judge trả về -> câu hỏi tương ứng
    "summary": {"coverage": "coverage", "faithfulness": "faithfulness", "style": "style", "fluency": "fluency"},
    "legal": {"coverage": "legal_coverage", "faithful": "legal_faithful"},
    "structured": {"coverage": "structured_coverage"},
}
PERSONA_GUESS_INSTR = "Bản tóm tắt này được viết cho người đọc nào?"   # trùng import_summ_data.py (persona_guess)
PERSONA_ITEM_PREFIX = "Bản tóm tắt đạt yêu cầu sau đối với người đọc này: "
STYLE_INSTR = "Bản tóm tắt này được viết theo văn phong nào?"          # trùng import_summ_data.py (style)


def persona_guess_question(catalog: dict) -> dict:
    """Đoán người đọc MÙ (state = chỉ bản tóm tắt, như persona_guess của import_summ_data.py).
    catalog: {mã: "tên — mô tả người đọc"}."""
    return {"type": "choice", "instructions": PERSONA_GUESS_INSTR, "criteria": dict(catalog)}


def persona_questions(checklist: list[str]) -> dict:
    """Checklist của persona (noul mỗi mục) + faithfulness; state = persona_state() (có thẻ người đọc)."""
    qs = {}
    for i, item in enumerate(checklist):
        qs[f"ck_{i}"] = {"type": "noul", "instructions": PERSONA_ITEM_PREFIX + item}
    qs["faithfulness"] = QUESTIONS["faithfulness"]
    return qs


def style_question(style_text: dict) -> dict:
    return {"type": "choice", "instructions": STYLE_INSTR, "criteria": dict(style_text)}


# ------------------------------------------------------------------------------------------------ văn bản
_SENT = re.compile(r"(?<=[.!?…])\s+(?=[\"“(\[]?[A-ZÀ-Ỹ0-9Đ])")
_WORD = re.compile(r"\w+", re.U)


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


def sentences(text: str) -> list[str]:
    """Tách câu (cùng quy tắc với textutils.split_sentences); bỏ dòng kẻ, đầu dòng Markdown và tiêu đề."""
    out = []
    for para in re.split(r"\n+", nfc(text)):
        para = para.strip()
        if not para or set(para) <= set("-_=*.# "):
            continue
        if re.match(r"^(\*\*|#+\s)", para) and len(para) < 120 and para.rstrip("*").isupper():
            continue  # tiêu đề mục (**1. THÔNG TIN VĂN BẢN**)
        para = re.sub(r"^(?:[-*+•]\s+|\d+[.)]\s+)", "", para).strip(" \t*")
        out += [s.strip() for s in _SENT.split(para) if s.strip()]
    return out


def unwrap(text: str) -> str:
    """Nối các dòng bị ngắt cứng giữa câu (văn bản chép từ PDF / bản in: "...đã được sửa đổi, bổ sung một số điều\n
    theo Luật số 57/2024/QH15, ...", "...nhưng đến ngày\nLuật này có hiệu lực...") và bỏ dòng chỉ có số trang.
    Không nối khi dòng trước đã kết thúc câu, khi dòng sau là mục mới (Điều 5., 2., a), -) hoặc khi một trong hai
    dòng là tiêu đề (Chương / Mục / Điều N. ..., dòng VIẾT HOA)."""
    def heading(x):
        x = x.strip()
        letters = [c for c in x if c.isalpha()]
        return bool(re.match(r"(?:Chương|Mục|Phần)\s+[\dIVXLC]+\b|Điều\s+\d+[a-zđ]?\.", x)) or \
            (len(letters) >= 4 and all(not c.islower() for c in letters))

    lines = nfc(text).split("\n")
    body = [x.strip() for x in lines if len(x.strip()) >= 20]
    # văn bản ngắt dòng cứng (PDF): đa số dòng dài không kết thúc câu. Chỉ khi đó mới nối cả dòng sau viết hoa
    # ("...đến ngày\nLuật này..."); báo / sách (mỗi dòng một đoạn) chỉ nối khi dòng sau viết thường, để tiêu đề, tên
    # tác giả, chú thích ảnh không dính vào đoạn kế tiếp
    wrapped = len(body) >= 10 and sum(not re.search(r"[.!?…:;\"”)\]]$", x) for x in body) / len(body) >= 0.4
    out = []
    for ln in lines:
        t = ln.strip()
        if re.fullmatch(r"\d{1,4}", t):          # số trang
            continue
        prev = out[-1].strip() if out else ""
        cont = t[:1].islower() or bool(re.match(r"\d+(?:[/,]\d|\s+[a-zà-ỹđ])", t)) or wrapped
        if prev and t and cont and not re.search(r"[.!?…:;\"”)\]]$", prev) and not heading(prev) \
                and not heading(t) and not re.match(r"(?:\d+[.)]|[a-zđ][)]|[-*+•])\s", t) \
                and not re.match(r"[(\[]", t):
            out[-1] = out[-1].rstrip() + " " + t
        else:
            out.append(ln)
    return "\n".join(out)


def _toks(s: str) -> list[str]:
    return _WORD.findall(nfc(s).lower())


def support_sentences(sentence: str, source_sents: list[str], cited: list[str] | None = None, k: int = 3,
                      max_chars: int = 1600, mode: str = "coverage") -> list[str]:
    """Các câu nguồn để đối chiếu một câu tóm tắt (tối đa k câu, giữ thứ tự trong văn bản, cắt ở max_chars).
    mode="coverage" (mặc định): câu model tự ghi ở 'Câu trích' trước, rồi lần lượt lấy câu nguồn che được nhiều phần
      CHƯA được che nhất của câu tóm tắt (từ và cặp từ; số liệu nặng gấp 3), dừng khi không câu nào thêm được gì đáng
      kể. Một câu tóm tắt ghép hai câu nguồn ("nhận 9 tỷ" + "được mua đất 80m2") nhận đủ cả hai, thay vì hai câu trùng
      từ nhất mà cùng nói một ý, hay câu cùng từ khoá nhưng nói về người khác.
    mode="overlap": k câu trùng từ nhiều nhất (tính cả cặp từ), cách cũ (dữ liệu jev-8b-r2 được dựng theo cách này)."""
    q = _toks(sentence)
    qs, qb = set(q), set(zip(q, q[1:]))
    toks = [_toks(x) for x in source_sents]
    cited_set = {nfc(c).strip() for c in (cited or [])}
    cited_ids = {i for i, x in enumerate(source_sents) if nfc(x).strip() in cited_set}
    if mode == "overlap":
        scored = []
        for i, t in enumerate(toks):
            if not t:
                continue
            uni = len(qs & set(t)) / (len(qs) or 1)
            bi = len(qb & set(zip(t, t[1:]))) / (len(qb) or 1)
            scored.append((uni + bi, i))
        keep = sorted({i for _, i in sorted(scored, reverse=True)[:k]} | cited_ids)
    else:
        weight = {u: (3.0 if any(ch.isdigit() for ch in u) else 1.0) for u in qs}
        weight.update({b: 1.0 for b in qb})
        need = dict(weight)

        def gain(i):
            t = toks[i]
            return sum(need.get(x, 0.0) for x in set(t) | set(zip(t, t[1:])))

        def take(i):
            t = toks[i]
            for x in set(t) | set(zip(t, t[1:])):
                need.pop(x, None)

        # 'Câu trích' của model là cho CẢ bản tóm tắt, không riêng câu đang xét: không ép đưa vào (trước đây một bản
        # trích 6 câu chiếm hết chỗ, câu cần đối chiếu không lọt vào), chỉ được ưu tiên nhẹ khi ngang điểm câu khác
        chosen = []
        total = sum(weight.values()) or 1.0
        added = 0
        while added < k:
            best = max((i for i in range(len(toks)) if toks[i] and i not in chosen),
                       key=lambda i: (gain(i) + (0.5 if i in cited_ids else 0.0), -len(source_sents[i])),
                       default=None)
            if best is None:
                break
            g = gain(best)
            if g <= 0 or (chosen and (g < 1.5 or g / total < 0.05)):   # không thêm được gì đáng kể
                break
            chosen.append(best)
            take(best)
            added += 1
        picked, n = [], 0                                  # cắt theo thứ tự chọn (quan trọng trước), rồi xếp lại
        for i in chosen:
            if n + len(source_sents[i]) > max_chars and picked:
                continue
            picked.append(i)
            n += len(source_sents[i])
        return [source_sents[i] for i in sorted(picked)]
    out, n = [], 0
    for i in keep:
        if n + len(source_sents[i]) > max_chars and out:
            break
        out.append(source_sents[i])
        n += len(source_sents[i])
    return out


def cap(text: str, n: int) -> str:
    text = nfc(text)
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"


# ------------------------------------------------------------------------------------------------ state
def faithful_sent_state(sentence: str, support: list[str]) -> dict:
    return {"câu nguồn": [nfc(s) for s in support], "câu tóm tắt": nfc(sentence)}


def route_state(request: str, document: str = "", n_docs: int = 1) -> dict:
    head = cap(document, 600)
    legal = bool(re.search(r"\b(Điều|Khoản|Chương)\s+\d+", document or "")) and \
        bool(re.search(r"\b(Luật|Nghị định|Thông tư|Quyết định|Nghị quyết)\b", document or ""))
    return {"yêu cầu": nfc(request or "").strip() or "(không có)", "đầu văn bản": head, "số văn bản": n_docs,
            "có điều khoản": legal}


def judge_state(source: str, summary: str, reference: str | None = None, style: str | None = None,
                note: str | None = None, kind: str = "summary", max_source: int = 12000) -> dict:
    st = {"văn bản nguồn": cap(source, max_source)}
    if reference:
        st["bản tham chiếu"] = cap(reference, 4000)
    if style:
        st["văn phong yêu cầu"] = nfc(style)
    if note:
        st["ghi chú"] = nfc(note).strip()
    st["bản tóm tắt"] = cap(summary, 6000)
    return st


def persona_state(card: str, source: str, summary: str) -> dict:
    return {"người đọc": nfc(card), "văn bản nguồn": cap(source, 12000), "bản tóm tắt": cap(summary, 6000)}


# ------------------------------------------------------------------------------------------------ client
class Decider:
    """Gọi /v1/systemone; ask() trả {qid: answer} hoặc None khi lỗi (nơi gọi tự quay về cách cũ)."""

    def __init__(self, url: str | None = None, api_key: str | None = None, timeout: float | None = None,
                 model: str | None = None, max_parallel: int = 16):
        url = url if url is not None else os.getenv("SUMM_DECIDER_URL", "")
        self.url = (url.rstrip("/") + "/v1/systemone") if url and not url.rstrip("/").endswith("/v1/systemone") \
            else (url or None)
        self.api_key = api_key if api_key is not None else os.getenv("SUMM_DECIDER_KEY")
        self.timeout = float(timeout if timeout is not None else os.getenv("SUMM_DECIDER_TIMEOUT", "10"))
        self.model = model or os.getenv("SUMM_DECIDER_MODEL")
        self._sem = threading.BoundedSemaphore(max_parallel)
        self.stats = {"calls": 0, "errors": 0, "seconds": 0.0}

    @property
    def enabled(self) -> bool:
        return bool(self.url)

    def ask(self, state, questions: dict) -> dict | None:
        if not self.url:
            return None
        body = {"state": state, "questions": questions}
        if self.model:
            body["model"] = self.model
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(self.url, data=json.dumps(body, ensure_ascii=False).encode(), headers=headers)
        t0 = time.time()
        with self._sem:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    ans = json.loads(r.read().decode()).get("answers") or {}
            except (urllib.error.URLError, OSError, ValueError, TimeoutError):
                self.stats["errors"] += 1
                return None
            finally:
                self.stats["calls"] += 1
                self.stats["seconds"] += time.time() - t0
        return ans if all(q in ans for q in questions) else None

    def ask_many(self, items: list[tuple]) -> list[dict | None]:
        """items: [(state, questions)]; gửi song song (server tự gộp batch)."""
        if not items:
            return []
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(min(16, len(items))) as ex:
            return list(ex.map(lambda it: self.ask(*it), items))


def p_true(ans: dict | None) -> float | None:
    return None if not ans else float(ans.get("noul", 0.0))


def level(ans: dict | None) -> float | None:
    """Câu score 1-5 -> giá trị kỳ vọng trên thang 1..5 (server trả 'score' là chỉ số kỳ vọng 0..4)."""
    return None if not ans else 1.0 + float(ans.get("score", 0.0))


# ------------------------------------------------------------------------------------------------ suy luận
_ART_HEAD = re.compile(r"^(?:Điều|Khoản|Điểm)\s+\d+[a-zđ]?\s*(?:\([^()]{0,200}\))?\s*:\s*", re.I)
_ART_CITE = re.compile(r"\s*\((?:theo\s+)?(?:Điều|khoản|điểm|Đ\.)\s*[^()]{0,80}\)", re.I)


def claim_of(sentence: str) -> str:
    """Phần nội dung của một câu tóm tắt pháp luật, bỏ nhãn điều ở đầu ("Điều 34 (Mua sắm tập trung): ") và trích
    dẫn ở cuối ("(Điều 34, khoản 6)"), ký hiệu Markdown. Trích dẫn đúng / sai đã có tiêu chí 'citations' và legal_facts
    kiểm bằng code; để nguyên thì System One thấy nguồn không có chữ "Điều 34, khoản 6" và trả lời "không được hỗ trợ"
    cho cả câu chép đúng nguyên văn (mô hình học faithful_sent trên câu tóm tắt tin tức, không có trích dẫn)."""
    t = nfc(sentence).replace("**", "").strip()
    t = _ART_HEAD.sub("", t)
    t = _ART_CITE.sub("", t).strip()
    return t if len(_toks(t)) >= 3 else nfc(sentence).replace("**", "").strip()


_ART_NUM = re.compile(r"\bĐiều\s+(\d+[a-zđ]?)\b")


def articles_of(source: str) -> dict:
    """{"34": [câu của Điều 34], ...} cho văn bản pháp luật (tách theo dòng "Điều N."); {} nếu không có điều nào."""
    arts, cur = {}, None
    for ln in nfc(source).split("\n"):
        m = re.match(r"\s*\**\s*Điều\s+(\d+[a-zđ]?)\s*\.", ln)
        if m:
            cur = m.group(1)
            arts.setdefault(cur, [])
        if cur is not None:
            arts[cur].append(ln)
    return {a: sentences("\n".join(lines)) for a, lines in arts.items()}


def claims_of(sentence: str) -> list[str]:
    """Một câu tóm tắt -> các ý cần kiểm. Câu liệt kê "Câu dẫn: ý 1; ý 2; ý 3" (từ 3 ý) -> "Câu dẫn: ý i" cho từng ý,
    để mỗi ý có đủ câu nguồn riêng (một câu 6 nghĩa vụ không gom đủ bằng chứng trong k câu) và lỗi chỉ đúng ý sai."""
    c = claim_of(sentence)
    parts = [x.strip() for x in re.split(r";\s+", c) if x.strip()]
    if len(parts) < 3:
        return [c]
    lead, first = "", parts[0]
    if ":" in first:
        lead, first = [x.strip() for x in first.split(":", 1)]
    items = [first] + parts[1:]
    out = [(f"{lead}: {it}" if lead else it).rstrip(".") + "." for it in items if len(_toks(it)) >= 3]
    return out or [c]


def faithful_check(decider: Decider, summary: str, source: str, cited: list[str] | None = None,
                   threshold: float = 0.5, k: int = 3) -> dict | None:
    """Hỏi từng câu của bản tóm tắt. -> {"min", "mean", "low": [(ý, p)], "n"}; None nếu không hỏi được.
    Văn bản pháp luật: câu có nhãn / trích dẫn "Điều N" chỉ đối chiếu với các câu của Điều N (không lấy nhầm câu
    giống chữ ở điều khác: "của nhà thầu" ở Điều 45 cho câu nói về nhà đầu tư ở Điều 47); câu liệt kê kiểm từng ý."""
    unwrapped = unwrap(source)
    src = sentences(unwrapped)
    arts = articles_of(unwrapped)
    # danh sách liệt kê trong một dòng ("...khi: 1. A; 2. B; 3. C") không bị cắt thành mảnh "A; 2." mất câu dẫn:
    # bỏ số thứ tự sau ";" / ":" để cả dòng là một câu, kiểm cùng ý dẫn của nó
    summary = re.sub(r"([;:])\s*\(?\d{1,2}[.)]\s+", r"\1 ", nfc(summary))
    # nhãn "Điều N (...):" ở đầu một dòng áp cho mọi câu của dòng đó; trích dẫn "Điều 19" trong thân câu KHÔNG giới hạn
    # vùng tìm (quy định ở Điều 20 hay dẫn chiếu Điều 19, bằng chứng nằm ở Điều 20)
    sents, labels = [], []
    for line in summary.split("\n"):
        ss = [x for x in sentences(line) if len(_toks(x)) >= 3]
        head = re.match(r"\W*Điều\s+(\d+[a-zđ]?)\b", ss[0]) if ss else None
        lab = head.group(1) if head and head.group(1) in arts else None
        sents += ss
        labels += [lab] * len(ss)
    if not sents or not src:
        return None
    q = {"faithful_sent": QUESTIONS["faithful_sent"]}
    jobs = []                                   # (chỉ số câu, ý, các câu nguồn)
    for si, (s, lab) in enumerate(zip(sents, labels)):
        pool = arts[lab] if lab else src
        for c in claims_of(s):
            sup = support_sentences(c, pool, cited, k)
            if lab and not sup:
                sup = support_sentences(c, src, cited, k)
            jobs.append((si, c, sup))
    answers = decider.ask_many([(faithful_sent_state(c, sup), q) for _, c, sup in jobs])
    ps = [p_true(a["faithful_sent"]) if a else None for a in answers]
    if any(p is None for p in ps):
        return None
    per_sent = {}
    for (si, _, _), p in zip(jobs, ps):
        per_sent[si] = min(p, per_sent.get(si, 1.0))
    sp = [per_sent[i] for i in range(len(sents))]
    return {"min": round(min(sp), 4), "mean": round(sum(sp) / len(sp), 4), "n": len(sp),
            "low": [(c, round(p, 4)) for (_, c, _), p in zip(jobs, ps) if p < threshold]}


def route(decider: Decider, request: str, texts: list[str], min_conf: float = 0.6) -> dict | None:
    a = decider.ask(route_state(request, "\n\n".join(texts), len(texts)), {"route": QUESTIONS["route"]})
    if not a:
        return None
    r = a["route"]
    return {"route": r["choice"], "confidence": float(r.get("confidence", 0)), "probabilities": r.get("probabilities"),
            "confident": float(r.get("confidence", 0)) >= min_conf}


# ------------------------------------------------------------------------------------------------ huấn luyện
def judge_record(kind: str, state: dict, llm: dict, meta: dict | None = None) -> dict | None:
    """Điểm 1-5 của LLM judge -> bản ghi huấn luyện jev_decide (gold là chỉ số mức 0..4)."""
    gold, qs = {}, {}
    for key, qid in LLM_KEYS[kind].items():
        try:
            v = int(round(min(5, max(1, float(llm[key])))))
        except (KeyError, TypeError, ValueError):
            continue
        gold[qid], qs[qid] = v - 1, QUESTIONS[qid]
    if not gold:
        return None
    rid = f"judge-{kind}-" + hashlib.md5(json.dumps(state, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    return {"id": rid, "state": state, "questions": qs, "gold": gold,
            "meta": {"lang": "vi", "source": "summ_judge_log", "usecase": f"summ_judge_{kind}", "version": VERSION,
                     **(meta or {})}}


_LOG_LOCK = threading.Lock()


def log_jsonl(path: str | None, rec: dict | None):
    if not path or not rec:
        return
    with _LOG_LOCK, open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
