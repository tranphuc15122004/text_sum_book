"""Tóm tắt văn bản quy phạm pháp luật (luật, nghị định, thông tư, quyết định...) có trích dẫn điều / khoản / điểm.

Ba khuôn (tự chọn theo văn bản, hoặc theo yêu cầu):
  tong_quan  THÔNG TIN VĂN BẢN / PHẠM VI ĐIỀU CHỈNH VÀ ĐỐI TƯỢNG ÁP DỤNG / NỘI DUNG CHÍNH / HIỆU LỰC THI HÀNH
  theo_dieu  THÔNG TIN VĂN BẢN / một mục cho mỗi chương (hoặc CÁC QUY ĐỊNH CHÍNH) - mỗi dòng một điều, có trích dẫn /
             HIỆU LỰC THI HÀNH
  sua_doi    THÔNG TIN VĂN BẢN (kèm văn bản được sửa) / NỘI DUNG SỬA ĐỔI, BỔ SUNG (sửa gì thành gì, trích đúng điều
             khoản của văn bản bị sửa) / NỘI DUNG BÃI BỎ / HIỆU LỰC THI HÀNH
Định dạng Markdown như structured.py (tiêu đề in đậm đánh số VIẾT HOA, gạch đầu dòng, '---' giữa các mục).
Trích dẫn viết tự nhiên: "(Điều 5)", "(khoản 2 Điều 5)", "(điểm a khoản 2 Điều 5)".

HIỆU LỰC - tách hai loại:
  * hiệu lực GHI TRONG văn bản ("có hiệu lực từ ngày...", "thay thế Nghị định số...") -> model trích ra (mục HIỆU LỰC);
  * TÌNH TRẠNG hiệu lực HIỆN TẠI (còn / hết hiệu lực, bị văn bản sau thay thế) KHÔNG có trong văn bản -> chỉ được nêu khi
    đầu vào có dòng "Tình trạng hiệu lực (theo cơ sở dữ liệu): ..."; khi đó mục đầu là TÌNH TRẠNG HIỆU LỰC. Không có dòng
    đó mà bản tóm tắt tự kết luận "còn/hết hiệu lực" -> bị phạt nặng (reward) / bị loại (dữ liệu teacher).

Kế hoạch trong <think>:  Khuôn: theo_dieu | Điều chính: 1, 2, 5, 12 | Tình trạng: có | không
"""
from __future__ import annotations

import re
import unicodedata

try:
    from .structured import _ACRONYMS, dates, doc_numbers, format_report, metadata_report, normalize_structured, \
        plain_text, sections_of
    from .harmony import harmony_to_think
    from .textutils import tokens
except ImportError:
    from summ_agent.structured import _ACRONYMS, dates, doc_numbers, format_report, metadata_report, \
        normalize_structured, plain_text, sections_of
    from summ_agent.harmony import harmony_to_think
    from summ_agent.textutils import tokens

TEMPLATES = ("tong_quan", "theo_dieu", "sua_doi")
DOC_TYPES = ["THÔNG TƯ LIÊN TỊCH", "NGHỊ QUYẾT LIÊN TỊCH", "VĂN BẢN HỢP NHẤT", "LUẬT", "BỘ LUẬT", "PHÁP LỆNH",
             "NGHỊ ĐỊNH", "NGHỊ QUYẾT", "THÔNG TƯ", "QUYẾT ĐỊNH", "CHỈ THỊ", "LỆNH", "HIẾN PHÁP", "CÔNG VĂN"]

# ------------------------------------------------------------------ tách cấu trúc
_CHUONG = re.compile(r"^\s*Chương\s+([IVXLC]+|\d+)\b\.?\s*(.*)$", re.I | re.M)
_MUC = re.compile(r"^\s*Mục\s+(\d+)\b\.?\s*(.*)$", re.M)
_DIEU = re.compile(r"^\s*Điều\s+(\d+)([a-zđ]?)\s*[.:]\s*(.*)$", re.M)
_KHOAN = re.compile(r"^\s*(\d{1,3})\s*[.)]\s+(?=\S)", re.M)
_DIEM = re.compile(r"^\s*([a-zđ])\s*\)\s+(?=\S)", re.M)
_AMEND_TITLE = re.compile(r"sửa đổi,?\s*bổ sung|sửa đổi một số|bổ sung một số|bãi bỏ một số", re.I)
_EFFECT = re.compile(r"(?:có|có hiệu lực|có hiệu lực thi hành)\s+(?:thi hành\s+)?(?:kể\s+)?từ\s+ngày|hiệu lực thi hành|"
                     r"thay thế\s+(?:cho\s+)?(?:Luật|Nghị định|Thông tư|Quyết định|Nghị quyết|Chỉ thị|Pháp lệnh)|"
                     r"(?:bãi bỏ|hết hiệu lực|chấm dứt hiệu lực)", re.I)
STATUS_CLAIM = re.compile(r"(?:văn bản|nghị định|luật|thông tư|quyết định|nghị quyết)?\s*(?:này\s+)?(?:đã\s+|hiện\s+|vẫn\s+)?"
                          r"(?:hết hiệu lực|còn hiệu lực|không còn hiệu lực|đang có hiệu lực|hết hiệu lực một phần|"
                          r"hết hiệu lực toàn bộ)", re.I)


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").replace("\u2011", "-").replace("\u00a0", " ")


def strip_markdown(md: str) -> str:
    """Bỏ ký hiệu Markdown mà vẫn giữ dòng (toàn văn của bản sao vbpl-vn ở dạng markdown): tiêu đề #, in đậm / nghiêng,
    trích dẫn >, ký tự thoát (1\\. -> 1.), dòng bảng | a | b | -> a b."""
    out = []
    for ln in _nfc(md).splitlines():
        ln = re.sub(r"^\s{0,3}#{1,6}\s*", "", ln)
        ln = re.sub(r"^\s*>\s?", "", ln)
        ln = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|])", r"\1", ln)
        ln = re.sub(r"(\*\*|__)(.+?)\1", r"\2", ln)
        ln = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", ln)
        ln = ln.replace("**", "")
        if re.match(r"^\s*\|.*\|\s*$", ln):
            ln = re.sub(r"\s*\|\s*", " ", ln).strip()
        out.append(ln)
    return "\n".join(out)


def parse_legal(text: str) -> dict:
    """Thông tin văn bản + cây Chương > Mục > Điều > Khoản > Điểm (tách bằng luật trên dòng; markdown được bỏ ký hiệu)."""
    text = strip_markdown(text)
    head = text[: (_DIEU.search(text).start() if _DIEU.search(text) else min(len(text), 1500))]
    up = head.upper()
    loai = next((t for t in DOC_TYPES if re.search(rf"(?:^|\n)\s*{t}\b", up)), None)
    nums = [m for m in re.finditer(r"Số\s*[:：]?\s*([0-9]{1,4}/[0-9A-ZĐ/\-]+)", head)]
    m_date = re.search(r"ngày\s+(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4})", head)
    trich_yeu = None
    if loai:
        m_t = re.search(rf"(?:^|\n)\s*{loai}\s*\n+\s*([^\n]{{8,300}})", up)
        if m_t:
            st = up.index(m_t.group(1))
            trich_yeu = head[st: st + len(m_t.group(1))].strip()
    arts, chuong, muc = [], None, None
    lines = text.splitlines()
    cur = None
    for ln in lines:
        mc, mm, md = _CHUONG.match(ln), _MUC.match(ln), _DIEU.match(ln)
        if mc:
            chuong, muc = mc.group(1).upper(), None
            continue
        if mm:
            muc = mm.group(1)
            continue
        if md:
            cur = {"dieu": int(md.group(1)), "suffix": md.group(2), "title": md.group(3).strip(), "chuong": chuong,
                   "muc": muc, "lines": []}
            arts.append(cur)
            continue
        if cur is not None and ln.strip():
            cur["lines"].append(ln.strip())
    for a in arts:
        body = "\n".join(a["lines"])
        a["text"] = f"{a['title']}\n{body}".strip()
        a["khoan"] = {}
        ks = list(_KHOAN.finditer(body))
        for i, k in enumerate(ks):
            seg = body[k.end(): ks[i + 1].start() if i + 1 < len(ks) else len(body)].strip()
            ds = list(_DIEM.finditer(seg))
            diem = {d.group(1): seg[d.end(): ds[j + 1].start() if j + 1 < len(ds) else len(seg)].strip()
                    for j, d in enumerate(ds)}
            a["khoan"][int(k.group(1))] = {"text": seg, "diem": diem}
        del a["lines"]
    effect = [s.strip() for a in arts if re.search(r"hiệu lực|thi hành", a["title"], re.I)
              for s in re.split(r"(?<=[.;])\s+", a["text"]) if _EFFECT.search(s)]
    if not effect:
        effect = [s.strip() for s in re.split(r"(?<=[.;])\s+", text[-3000:]) if _EFFECT.search(s)][:5]
    title_zone = (trich_yeu or "") + " " + head[:600]
    return {"loai": loai, "so_hieu": nums[0].group(1).strip() if nums else None,
            "ngay": tuple(int(x) for x in m_date.groups()) if m_date else None, "trich_yeu": trich_yeu,
            "articles": arts, "chuong": list(dict.fromkeys(a["chuong"] for a in arts if a["chuong"])),
            "is_amendment": bool(_AMEND_TITLE.search(title_zone)), "effect_sentences": effect,
            "effect_dates": sorted(dates(" ".join(effect)))}


def choose_template(info: dict, rng=None, want: str | None = None) -> str:
    if want in TEMPLATES:
        return want
    if info["is_amendment"]:
        return "sua_doi"
    if len(info["articles"]) < 3:
        return "tong_quan"
    import random

    return (rng or random.Random(0)).choice(["tong_quan", "theo_dieu"])


# ------------------------------------------------------------------ trích dẫn
_REF = re.compile(r"(?:điểm\s+([a-zđ])\s*,?\s+)?(?:khoản\s+(\d{1,3})\s*,?\s+)?Điều\s+(\d{1,4})([a-zđ]?)\b", re.I)
_OTHER_DOC = re.compile(r"^\s*(?:của\s+)?(?:Luật|Bộ luật|Nghị định|Thông tư|Quyết định|Nghị quyết|Pháp lệnh)\b"
                        r"(?:\s+(?:số\s+)?[0-9]{1,4}/[0-9A-ZĐ/\-]+|\s+[A-ZĐ][^\s,.;)]*)", re.I)


def refs_in(text: str) -> list[dict]:
    """Các trích dẫn 'điểm a khoản 2 Điều 5' trong một đoạn; other=True nếu ngay sau là tên văn bản khác."""
    out = []
    for m in _REF.finditer(_nfc(text)):
        tail = text[m.end(): m.end() + 60]
        out.append({"diem": m.group(1).lower() if m.group(1) else None, "khoan": int(m.group(2)) if m.group(2) else None,
                    "dieu": int(m.group(3)), "suffix": (m.group(4) or "").lower(), "raw": m.group(0),
                    "other": bool(_OTHER_DOC.match(tail))})
    return out


def _ref_key(r) -> str:
    return f"{r['dieu']}{r['suffix']}|{r['khoan'] or ''}|{r['diem'] or ''}"


def resolve(ref: dict, info: dict, source_low: str) -> tuple[bool, str]:
    """(hợp lệ?, đoạn văn bản được trích). Hợp lệ khi: đúng điều/khoản/điểm của chính văn bản; hoặc (văn bản sửa đổi /
    điều khoản trỏ sang văn bản khác) cụm trích dẫn đó xuất hiện nguyên văn trong văn bản gốc."""
    if not ref["other"]:
        art = next((a for a in info["articles"] if a["dieu"] == ref["dieu"] and a["suffix"] == ref["suffix"]), None)
        if art is not None:
            if ref["khoan"] is None:
                return True, art["text"]
            k = art["khoan"].get(ref["khoan"])
            if k is not None:
                if ref["diem"] is None:
                    return True, k["text"]
                if ref["diem"] in k["diem"]:
                    return True, k["diem"][ref["diem"]]
    pat = re.sub(r"\s+", " ", ref["raw"].lower())
    pos = source_low.find(pat)
    if pos < 0:  # cách viết khác trong văn bản sửa đổi: "bổ sung điểm c vào khoản 1 Điều 7"
        parts = [f"điểm {ref['diem']}" if ref["diem"] else None, f"khoản {ref['khoan']}" if ref["khoan"] else None,
                 f"điều {ref['dieu']}{ref['suffix']}"]
        rx = r"\b" + r"\b.{0,40}?\b".join(re.escape(x) for x in parts if x) + r"\b"
        m = re.search(rx, source_low)
        pos = m.start() if m else -1
    if pos >= 0:
        return True, source_low[max(0, pos - 200): pos + 400]
    return False, ""


# ------------------------------------------------------------------ prompt
SYSTEM_PROMPT_LEGAL = (
    "Bạn là trợ lý tóm tắt văn bản quy phạm pháp luật tiếng Việt (luật, nghị định, thông tư, quyết định...).\n"
    "Trước khi trả lời, suy nghĩ trong <think> theo đúng thứ tự:\n"
    "1. Dòng 'Khuôn: tong_quan' | 'Khuôn: theo_dieu' | 'Khuôn: sua_doi' theo yêu cầu.\n"
    "2. Dòng 'Điều chính: <số các điều sẽ nêu, cách nhau bởi dấu phẩy>'.\n"
    "3. Dòng 'Tình trạng: có' nếu đầu vào có dòng 'Tình trạng hiệu lực (theo cơ sở dữ liệu)', ngược lại 'Tình trạng: không'.\n"
    "Sau </think>, viết bản tóm tắt bằng Markdown: tiêu đề mục in đậm, đánh số, VIẾT HOA (vd **1. THÔNG TIN VĂN BẢN**); "
    "nội dung là các dòng gạch đầu dòng '- '; giữa hai mục có một dòng '---'; mục không có nội dung thì bỏ.\n"
    "- Mỗi ý về nội dung quy định ghi trích dẫn trong ngoặc: (Điều 5), (khoản 2 Điều 5), (điểm a khoản 2 Điều 5). "
    "Với văn bản sửa đổi, bổ sung: ghi đúng điều, khoản của văn bản bị sửa và nêu rõ sửa thành nội dung gì.\n"
    "- Số hiệu, ngày tháng, mức tiền, thời hạn, tên cơ quan phải đúng như văn bản; không thêm thông tin ngoài văn bản.\n"
    "- Mục HIỆU LỰC THI HÀNH chỉ nêu những gì văn bản ghi (ngày có hiệu lực, văn bản bị thay thế, bãi bỏ). KHÔNG tự kết "
    "luận văn bản hiện còn hay hết hiệu lực; chỉ khi đầu vào có dòng 'Tình trạng hiệu lực (theo cơ sở dữ liệu)' thì "
    "mục đầu tiên là **1. TÌNH TRẠNG HIỆU LỰC** nêu đúng thông tin đó (văn bản đã hết hiệu lực thì nói rõ để người đọc "
    "không áp dụng nhầm)."
)

TEMPLATE_TEXT = {
    "tong_quan": "Tóm tắt tổng quan văn bản theo các mục: THÔNG TIN VĂN BẢN (loại, số hiệu, ngày ban hành, cơ quan ban "
                 "hành, trích yếu); PHẠM VI ĐIỀU CHỈNH VÀ ĐỐI TƯỢNG ÁP DỤNG; NỘI DUNG CHÍNH (các nhóm quy định quan "
                 "trọng, có trích dẫn điều); HIỆU LỰC THI HÀNH.",
    "theo_dieu": "Tóm tắt văn bản theo từng điều: mục THÔNG TIN VĂN BẢN; sau đó mỗi chương một mục (tiêu đề là tên "
                 "chương), mỗi dòng tóm tắt một điều quan trọng, bắt đầu bằng trích dẫn, vd '- Điều 5 (Mức phạt): ...'; "
                 "cuối cùng mục HIỆU LỰC THI HÀNH.",
    "sua_doi": "Đây là văn bản sửa đổi, bổ sung. Tóm tắt theo các mục: THÔNG TIN VĂN BẢN (kèm văn bản được sửa đổi); "
               "NỘI DUNG SỬA ĐỔI, BỔ SUNG (mỗi dòng: điều/khoản bị sửa của văn bản gốc -> nội dung mới); NỘI DUNG BÃI "
               "BỎ (nếu có); HIỆU LỰC THI HÀNH.",
}
REQ_VARIANTS = {"tong_quan": ["Tóm tắt tổng quan văn bản pháp luật dưới đây.", "Tóm tắt văn bản sau."],
                "theo_dieu": ["Tóm tắt văn bản pháp luật dưới đây theo từng điều.", "Tóm tắt theo điều, khoản."],
                "sua_doi": ["Tóm tắt văn bản sửa đổi, bổ sung dưới đây.", "Văn bản này sửa đổi những gì?"]}


def build_legal_prompt(text: str, template: str, status: str | None = None, rng=None, request: str | None = None):
    import random

    rng = rng or random.Random(0)
    req = request or rng.choice(REQ_VARIANTS[template])
    st = f"\nTình trạng hiệu lực (theo cơ sở dữ liệu): {status}" if status else ""
    user = f"{req}\nKhuôn: {template}. {TEMPLATE_TEXT[template]}{st}\n\nVĂN BẢN:\n{_nfc(text).strip()}"
    return [{"role": "system", "content": SYSTEM_PROMPT_LEGAL}, {"role": "user", "content": user}]


def plan_text(template: str, articles: list[int], has_status: bool) -> str:
    return (f"Khuôn: {template}\nĐiều chính: {', '.join(str(x) for x in articles) or 'không'}\n"
            f"Tình trạng: {'có' if has_status else 'không'}")


def parse_legal_output(text: str) -> dict:
    text = harmony_to_think(text or "")
    has_think = "</think>" in text
    think, answer = (text.split("</think>", 1) + [""])[:2] if has_think else ("", text)
    think = think.split("<think>")[-1]
    mt = re.search(r"khuôn\s*[:：]\s*(\w+)", think, re.I)
    ma = re.search(r"điều chính\s*[:：]\s*([^\n]+)", think, re.I)
    ms = re.search(r"tình trạng\s*[:：]\s*(có|không)", think, re.I)
    return {"has_think": has_think, "template": mt.group(1).lower() if mt else None,
            "plan_articles": [int(x) for x in re.findall(r"\d+", ma.group(1))] if ma else [],
            "plan_status": (ms.group(1).lower() == "có") if ms else None, "answer": answer.strip()}


# ------------------------------------------------------------------ kiểm tra / chấm
def _prec(a: str, b: str) -> float:
    ta, tb = tokens(a), set(tokens(b))
    return sum(t in tb for t in ta) / len(ta) if ta else 0.0


def status_claims(md: str, source: str) -> list[str]:
    """Câu khẳng định tình trạng hiệu lực trong bản tóm tắt mà văn bản gốc không có nguyên cụm."""
    src = _nfc(source).lower()
    out = []
    for line in plain_text(md).splitlines():
        for m in STATUS_CLAIM.finditer(line):
            phrase = m.group(0).strip().lower()
            core = re.search(r"(hết hiệu lực|còn hiệu lực|không còn hiệu lực|đang có hiệu lực)", phrase).group(1)
            if core not in src:
                out.append(line.strip()[:120])
                break
    return out


def legal_report(md: str, source: str, template: str, status: str | None, info: dict | None = None) -> dict:
    """Mọi kiểm tra bằng luật cho một bản tóm tắt pháp luật (dùng cho reward và lọc dữ liệu teacher)."""
    info = info or parse_legal(source)
    src_low = re.sub(r"\s+", " ", _nfc(source)).lower()
    fmt = format_report(md)
    meta = metadata_report(md, source + ("\n" + status if status else ""))  # tình trạng (đầu vào) cũng là nguồn hợp lệ
    secs = [s for s in sections_of(md) if s["num"] is not None]
    titles = [s["title"].upper() for s in secs]
    content = [b for s in secs if not re.search(r"THÔNG TIN|TÌNH TRẠNG", s["title"].upper()) for b in s["bullets"]]
    n_cited, valid, grounded, bad_refs, cited_art = 0, 0, [], [], []
    for b in content:
        rs = refs_in(b)
        if rs:
            n_cited += 1
        for r in rs:
            ok, span = resolve(r, info, src_low)
            if ok:
                valid += 1
                body = re.sub(r"\([^)]*Điều[^)]*\)", "", b)
                grounded.append(_prec(body, span + " " + r["raw"]) if span else 0.0)
                if not r["other"]:
                    cited_art.append(r["dieu"])
            else:
                bad_refs.append(r["raw"])
    n_refs = valid + len(bad_refs)
    own = [a["dieu"] for a in info["articles"]]
    key_titles = [a["dieu"] for a in info["articles"] if re.search(r"phạm vi điều chỉnh|đối tượng áp dụng|hiệu lực",
                                                                     a["title"], re.I)]
    need = {"tong_quan": ["THÔNG TIN", "PHẠM VI", "NỘI DUNG", "HIỆU LỰC"],
            "theo_dieu": ["THÔNG TIN", "HIỆU LỰC"], "sua_doi": ["THÔNG TIN", "SỬA ĐỔI", "HIỆU LỰC"]}[template]
    if not info["effect_sentences"]:
        need = [x for x in need if x != "HIỆU LỰC"]
    if template == "tong_quan" and not key_titles and not re.search(r"phạm vi|đối tượng", src_low):
        need = [x for x in need if x != "PHẠM VI"]
    sec_ok = sum(any(n in t for t in titles) for n in need) / len(need) if need else 1.0
    eff_hit = (any(d in dates(md) for d in [tuple(x) for x in info["effect_dates"]]) if info["effect_dates"] else True)
    claims = status_claims(md, source) if not status else []
    status_ok = True
    if status:
        status_ok = bool(titles) and "TÌNH TRẠNG" in titles[0] and _prec(status, " ".join(secs[0]["bullets"])) >= 0.5
    if template == "theo_dieu":
        cover = len(set(cited_art) & set(own)) / min(len(own), 12) if own else 1.0
    else:
        cover = (len(set(cited_art) & set(key_titles)) / len(key_titles)) if key_titles and template == "tong_quan" else 1.0
    if template == "sua_doi":
        ak = lambda r: f"{r['dieu']}{r['suffix']}|{r['khoan'] or ''}"  # noqa: E731 (so ở mức điều + khoản)
        targets = {ak(r) for r in refs_in(source) if r["khoan"]}
        got = {ak(r) for b in content for r in refs_in(b)}
        cover = len(targets & got) / min(len(targets), 10) if targets else 1.0
    return {"format": fmt, "meta": meta, "sections_ok": sec_ok, "cite_rate": n_cited / len(content) if content else 0.0,
            "cite_valid": valid / n_refs if n_refs else (1.0 if template == "tong_quan" else 0.0),
            "cite_ground": sum(grounded) / len(grounded) if grounded else 0.0, "bad_refs": bad_refs,
            "coverage": min(1.0, cover), "effect_date": float(eff_hit), "status_claims": claims,
            "status_ok": float(status_ok), "cited_articles": sorted(set(cited_art)), "n_content": len(content)}


LEGAL_KEYS = ["is_legal", "lg_format", "lg_sections", "lg_meta", "lg_cite_rate", "lg_cite_valid", "lg_cite_ground",
              "lg_coverage", "lg_effect", "lg_status_ok", "lg_status_halluc", "lg_bad_refs", "lg_plan", "lg_judge"]
LEGAL_WEIGHTS = {"lg_format": 0.15, "lg_sections": 0.10, "lg_meta": 0.10, "lg_cite_rate": 0.10, "lg_cite_valid": 0.15,
                 "lg_cite_ground": 0.15, "lg_coverage": 0.10, "lg_effect": 0.05, "lg_judge": 0.10}
JUDGE_TMPL = """Bạn chấm bản tóm tắt một văn bản pháp luật tiếng Việt.

VĂN BẢN GỐC:
{source}

BẢN TÓM TẮT:
{summary}

Chấm 1-5: (a) "coverage": nêu đủ các quy định quan trọng (đối tượng, quyền/nghĩa vụ, mức phạt, thời hạn, hiệu lực);
(b) "faithful": mọi ý đúng nội dung điều khoản được trích, không suy diễn. Trả lời đúng JSON: {{"coverage": x, "faithful": y}}"""


async def legal_score(env: dict, solution_str: str, all_keys: list[str], unsupported, llm_json=None) -> dict:
    source, template, status = env["text"], env["template"], env.get("status")
    p = parse_legal_output(solution_str)
    out = {k: 0.0 for k in all_keys}
    out["is_legal"] = 1.0
    rep = legal_report(p["answer"], source, template, status)
    format_ok = p["has_think"] and p["template"] is not None and rep["format"]["n_sections"] > 0
    out["format_ok"] = float(format_ok)
    if not format_ok:
        out["score"] = -1.0 + 0.2 * p["has_think"] + 0.2 * (p["template"] is not None) + 0.2 * (rep["format"]["n_sections"] > 0)
        return out
    plan_ok = (p["template"] == template) and (p["plan_status"] == bool(status))
    comp = {"lg_format": rep["format"]["score"], "lg_sections": rep["sections_ok"],
            "lg_meta": 0.6 * rep["meta"]["precision"] + 0.4 * rep["meta"]["recall"],
            "lg_cite_rate": rep["cite_rate"], "lg_cite_valid": rep["cite_valid"], "lg_cite_ground": rep["cite_ground"],
            "lg_coverage": rep["coverage"], "lg_effect": rep["effect_date"]}
    if llm_json is not None:
        j = await llm_json(JUDGE_TMPL.format(source=source[:14000], summary=p["answer"][:6000]), max_tokens=80)
        if j and all(isinstance(j.get(k), (int, float)) for k in ("coverage", "faithful")):
            comp["lg_judge"] = ((float(j["coverage"]) - 1) / 4 + (float(j["faithful"]) - 1) / 4) / 2
    w = {k: v for k, v in LEGAL_WEIGHTS.items() if k in comp}
    score = sum(w[k] * comp[k] for k in w) / sum(w.values())
    bad = unsupported(plain_text(p["answer"]), source + ("\n" + status if status else ""))
    penalty = min(0.4, 0.1 * len(bad)) + min(0.3, 0.1 * len(rep["meta"]["wrong"])) + min(0.3, 0.1 * len(rep["bad_refs"]))
    penalty += 0.3 * bool(rep["status_claims"]) + 0.3 * (not rep["status_ok"])  # bịa / bỏ sót tình trạng hiệu lực
    penalty += 0.05 * sum(not v for v in rep["format"]["checks"].values()) + (0.05 if not plan_ok else 0.0)
    out.update({k: float(v) for k, v in comp.items()})
    out.update(lg_status_ok=rep["status_ok"], lg_status_halluc=float(bool(rep["status_claims"])),
               lg_bad_refs=float(len(rep["bad_refs"])), lg_plan=float(plan_ok), st_unsupported=float(len(bad)))
    out["score"] = max(-1.0, min(1.0, score - penalty))
    return out


def check_teacher(md: str, source: str, template: str, status: str | None, unsupported, max_unsupported: int = 0,
                  min_ground: float = 0.45) -> tuple[bool, str, dict]:
    """Lọc bản tóm tắt của teacher: (đạt?, lý do, báo cáo)."""
    rep = legal_report(md, source, template, status)
    if not rep["format"]["ok"]:
        return False, "định dạng: " + ",".join(k for k, v in rep["format"]["checks"].items() if not v), rep
    if rep["sections_ok"] < 1.0:
        return False, "thiếu mục bắt buộc", rep
    if rep["status_claims"]:
        return False, "tự kết luận tình trạng hiệu lực", rep
    if not rep["status_ok"]:
        return False, "thiếu / sai mục tình trạng hiệu lực", rep
    if rep["bad_refs"]:
        return False, f"trích dẫn không có trong văn bản: {rep['bad_refs'][:3]}", rep
    if rep["meta"]["wrong"]:
        return False, f"số hiệu / ngày sai: {rep['meta']['wrong'][:3]}", rep
    if template != "tong_quan" and rep["cite_rate"] < 0.7:
        return False, f"ít trích dẫn ({rep['cite_rate']:.2f})", rep
    if rep["cite_ground"] < min_ground and rep["n_content"]:
        return False, f"nội dung không khớp điều được trích ({rep['cite_ground']:.2f})", rep
    if not rep["effect_date"]:
        return False, "thiếu ngày có hiệu lực", rep
    bad = unsupported(plain_text(md), source + ("\n" + status if status else ""))
    if len(bad) > max_unsupported:
        return False, f"chi tiết không có trong văn bản: {bad[:3]}", rep
    return True, "đạt", rep


def split_long(text: str, max_syllables: int) -> list[str]:
    """Văn bản dài: phần đầu (thông tin văn bản) + từng nhóm chương vừa ngân sách; mỗi phần giữ phần đầu để biết số hiệu."""
    text = _nfc(text)
    m = _DIEU.search(text)
    if not m or len(text.split()) <= max_syllables:
        return [text]
    head = text[: m.start()]
    hs = len(head.split())
    starts = [x.start() for x in _CHUONG.finditer(text) if x.start() >= m.start() - 200] or \
             [x.start() for x in _DIEU.finditer(text)]
    starts = sorted(set([m.start()] + starts))
    blocks = [text[s: starts[i + 1] if i + 1 < len(starts) else len(text)] for i, s in enumerate(starts)]
    parts, cur, n = [], [], hs
    for b in blocks:
        k = len(b.split())
        if cur and n + k > max_syllables:
            parts.append(head + "\n" + "".join(cur))
            cur, n = [], hs
        cur.append(b)
        n += k
    if cur:
        parts.append(head + "\n" + "".join(cur))
    return parts


__all__ = ["TEMPLATES", "parse_legal", "choose_template", "refs_in", "resolve", "build_legal_prompt", "plan_text",
           "parse_legal_output", "legal_report", "legal_score", "check_teacher", "split_long", "LEGAL_KEYS",
           "SYSTEM_PROMPT_LEGAL", "normalize_structured", "doc_numbers", "_ACRONYMS"]
