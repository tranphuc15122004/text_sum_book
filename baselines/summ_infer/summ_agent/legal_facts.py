"""Kiểm nhất quán pháp lý của bản tóm tắt bằng code: các lỗi làm đổi nghĩa pháp lý mà câu văn vẫn trôi chảy.

Với mỗi câu của bản tóm tắt, so với phạm vi nguồn của câu đó: các điều / khoản / điểm câu đó trích dẫn (nếu trích và
tìm được trong văn bản), nếu không thì toàn văn bản (số liệu) và vài câu nguồn gần nhất (nghĩa vụ, ngoại lệ).

  loại           mức       ví dụ
  so_lieu        lỗi       "3 triệu đồng" trong khi nguồn là 2.000.000 đồng
  don_vi         lỗi       "10 ngày" trong khi nguồn là "10 ngày làm việc"; "3 năm" thay "3 tháng"
  ranh_gioi      lỗi       "dưới 18 tuổi" thay "không quá 18 tuổi"; "tối thiểu" thay "tối đa"; "trở xuống" thay "trở lên"
  nghia_vu       lỗi       "phải" thay "được" / "có quyền"; "được" thay "không được"; "không phải" thay "phải"
  ngay           lỗi       ngày không có trong văn bản
  mat_ranh_gioi  cảnh báo  nguồn "tối đa 03 tháng", tóm tắt chỉ "3 tháng"
  mat_ngoai_le   cảnh báo  điều được trích có "trừ trường hợp ...", câu tóm tắt không nhắc ngoại lệ
  bo_loai_tru    cảnh báo  văn bản có điều "trường hợp không áp dụng", bản tóm tắt không nhắc ai bị loại trừ
  mat_dieu_kien  cảnh báo  câu nguồn "bên mời thầu TRONG TRƯỜNG HỢP ĐƯỢC PHÂN CẤP quyết định ...", tóm tắt chỉ "bên mời
                           thầu quyết định ..."; "chậm tiến độ ... NHƯNG TỪ CHỐI GIA HẠN ..." còn "chậm tiến độ ..."
  cau_cut        cảnh báo  câu tóm tắt chỉ chép phần đầu câu nguồn, bỏ mất phần quy định ("Đối với gói thầu ... chưa
                           phát hành hồ sơ mời thầu" mà không có "..., chủ đầu tư được điều chỉnh kế hoạch ...")

Số liệu chuẩn hoá về một đơn vị gốc: "3 triệu", "3.000.000 đồng", "3 triệu đồng" là một; "03 tháng" = "3 tháng".
Không thay câu hỏi faithful_sent của System One (bắt đổi chủ thể, đổi quan hệ, thêm ý): lớp này rẻ, chắc chắn, chạy
trước, và bắt đúng những lỗi một mô hình đọc lướt hay bỏ qua.

  from summ_agent.legal_facts import check_legal_facts
  rep = check_legal_facts(summary_md, source_text)      # {"ok", "issues": [...], "n_loi", "n_canh_bao"}

perturb(text) sinh các bản sửa theo đúng các loại lỗi trên (âm tính khó cho dữ liệu faithful_sent, và để kiểm thử).
"""
from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

# Cùng nội dung ở ba nơi (kiểm thử của jev_decide so từng byte): summ_infer_decide/summ_agent/legal_facts.py,
# summ_agent_rl_decide/summ_agent/legal_facts.py, jev_decide/jev_decide/integrations/legal_facts.py. Ở jev_decide chỉ
# dùng perturb (sinh âm tính khó cho faithful_sent); check_legal_facts cần legal.py / decide.py của summ_agent.

_DATE = re.compile(r"\b(\d{1,2})\s*(?:/|-|\.|\s+tháng\s+)\s*(\d{1,2})\s*(?:/|-|\.|\s+năm\s+)\s*(\d{4})\b", re.I)


def dates(text: str) -> set[tuple]:
    """Giống structured.dates: {(ngày, tháng, năm)}."""
    out = set()
    for m in _DATE.finditer(text or ""):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            out.add((d, mo, y))
    return out

LOI = ("so_lieu", "don_vi", "ranh_gioi", "nghia_vu", "ngay")
CANH_BAO = ("mat_ranh_gioi", "mat_ngoai_le", "bo_loai_tru", "mat_dieu_kien", "cau_cut")

# ------------------------------------------------------------------------------------------------ số liệu
UNITS = [  # (cách viết, đơn vị gốc, hệ số) — dài trước ngắn
    ("tỷ đồng", "đồng", 1e9), ("tỉ đồng", "đồng", 1e9), ("triệu đồng", "đồng", 1e6), ("nghìn đồng", "đồng", 1e3),
    ("ngàn đồng", "đồng", 1e3), ("tỷ", "đồng", 1e9), ("tỉ", "đồng", 1e9), ("triệu", "đồng", 1e6), ("đồng", "đồng", 1),
    ("ngày làm việc", "ngày làm việc", 1), ("phần trăm", "%", 1), ("%", "%", 1), ("ngày", "ngày", 1),
    ("tuần", "tuần", 1), ("tháng", "tháng", 1), ("năm", "năm", 1), ("giờ", "giờ", 1), ("phút", "phút", 1),
    ("tuổi", "tuổi", 1), ("km", "km", 1), ("m2", "m2", 1), ("m²", "m2", 1), ("lần", "lần", 1), ("người", "người", 1),
    ("lít", "lít", 1),
]
_UNIT_OF = {u: (base, mult) for u, base, mult in UNITS}
_UNIT_RE = "|".join(re.escape(u) for u, _, _ in sorted(UNITS, key=lambda x: -len(x[0])))
WORDNUM = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10}
_NUM = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+(?:,\d+)?|\d+\.\d{1,2}(?=\s*(?:tỷ|tỉ|triệu))"
_QTY = re.compile(rf"(?<![\w/.,])({_NUM}|{'|'.join(WORDNUM)})\s*({_UNIT_RE})(?![\w²])", re.I)
# dấu ranh giới đứng ngay trước / ngay sau số liệu
_BOUND_BEFORE = [("không quá", "le"), ("không vượt quá", "le"), ("tối đa", "le"), ("chậm nhất là", "le"),
                 ("chậm nhất", "le"), ("tối đa là", "le"), ("chưa đến", "lt"), ("chưa đủ", "lt"), ("dưới", "lt"),
                 ("ít hơn", "lt"), ("từ đủ", "ge"), ("tối thiểu", "ge"), ("ít nhất", "ge"), ("không dưới", "ge"),
                 ("vượt quá", "gt"), ("trên", "gt"), ("hơn", "gt"), ("quá", "gt")]
_BB = re.compile(r"(?:^|[\s(,;:])(" + "|".join(re.escape(b) for b, _ in sorted(_BOUND_BEFORE, key=lambda x: -len(x[0])))
                 + r")\s*$", re.I)
_BOUND_OF = dict(_BOUND_BEFORE)
_BA = re.compile(r"^\s*(?:/\s*[\w ]{1,25}?\s*|(?:\s*[^\W\d]+){1,3}?\s+)?(trở lên|trở xuống)\b", re.I)  # "14 ngày liên tục trở lên"
BOUND_TEXT = {"le": "không quá / tối đa", "lt": "dưới", "ge": "từ … trở lên / tối thiểu", "gt": "trên / vượt quá"}


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").replace(" ", " ")


def _value(s: str) -> float:
    s = s.lower()
    if s in WORDNUM:
        return float(WORDNUM[s])
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", s):
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", ".")
    return float(s)


def quantities(text: str) -> list[dict]:
    """[{value (đơn vị gốc), unit (gốc), raw, bound (le|lt|ge|gt|None), start, end}]."""
    text = nfc(text)
    out = []
    spans = [m.span() for m in _DATE.finditer(text)]
    for m in _QTY.finditer(text):
        if any(a <= m.start() < b for a, b in spans):  # "ngày 01 tháng 7 năm 2026" là ngày, không phải số liệu
            continue
        unit, mult = _UNIT_OF[m.group(2).lower()]
        before = text[max(0, m.start() - 30): m.start()]
        after = text[m.end(): m.end() + 40]
        bound = None
        ma = _BA.match(after)
        if ma:
            bound = "ge" if ma.group(1).lower() == "trở lên" else "le"
        else:
            mb = _BB.search(before)
            if mb:
                bound = _BOUND_OF[mb.group(1).lower()]
            elif re.search(r"(?:^|[\s(,;:])(?:đến|tới)\s*$", before, re.I) and re.search(r"\btừ\b", before, re.I):
                bound = "le"                     # "từ A đến B": B là mức tối đa
            elif re.search(r"(?:^|[\s(,;:])từ\s*$", before, re.I) and re.match(r"\s*(?:/[\w /]{1,25}?)?\s*(?:đến|tới)\b",
                                                                              after, re.I):
                bound = "ge"                     # "từ A đến B": A là mức tối thiểu
        out.append({"value": round(_value(m.group(1)) * mult, 6), "unit": unit, "raw": m.group(0).strip(),
                    "bound": bound, "start": m.start(), "end": m.end()})
    return out


# ------------------------------------------------------------------------------------------------ nghĩa vụ / quyền
_COPULA = r"(?!\s+(?:là|vì|do|của|chỉ)\b)"
MODAL = {
    "cam": re.compile(r"\b(?:không\s+được|nghiêm\s+cấm|bị\s+cấm|cấm|không\s+cho\s+phép)\b", re.I),
    "khong_bat_buoc": re.compile(rf"\bkhông\s+(?:phải|bắt\s+buộc|buộc\s+phải){_COPULA}", re.I),
    "nghia_vu": re.compile(r"\b(?:phải|có\s+trách\s+nhiệm|có\s+nghĩa\s+vụ|bắt\s+buộc|buộc\s+phải)\b", re.I),
    "quyen": re.compile(r"\b(?:có\s+quyền|được\s+phép|được\s+quyền|có\s+thể|được\s+hưởng|được\s+miễn)\b", re.I),
}
MODAL_TEXT = {"cam": "cấm / không được", "khong_bat_buoc": "không phải / không bắt buộc", "nghia_vu": "phải / có trách nhiệm",
              "quyen": "được / có quyền"}


def modals(text: str) -> set[str]:
    t = nfc(text)
    out = set()
    if MODAL["cam"].search(t):
        out.add("cam")
    if MODAL["khong_bat_buoc"].search(t):
        out.add("khong_bat_buoc")
    t_wo = MODAL["khong_bat_buoc"].sub(" ", MODAL["cam"].sub(" ", t))  # "không phải"/"không được" không tính 2 lần
    t_wo = re.sub(r"\bkhông\s+phải\s+(?:là|vì|do|của|chỉ)\b", " ", t_wo, flags=re.I)
    if MODAL["nghia_vu"].search(t_wo):
        out.add("nghia_vu")
    if MODAL["quyen"].search(t_wo):
        out.add("quyen")
    return out


# loại câu tóm tắt -> những loại trong nguồn mâu thuẫn với nó (chỉ báo khi nguồn có loại mâu thuẫn mà KHÔNG có loại
# của câu tóm tắt: câu nguồn chỉ mô tả, không có từ nghĩa vụ, thì không kết luận)
CONFLICT = {"nghia_vu": {"quyen", "khong_bat_buoc", "cam"}, "quyen": {"nghia_vu", "cam"},
            "cam": {"quyen", "nghia_vu", "khong_bat_buoc"}, "khong_bat_buoc": {"nghia_vu", "cam"}}

_EXC = re.compile(r"trừ\s+trường\s+hợp|trừ\s+khi|ngoại\s+trừ|không\s+áp\s+dụng\s+(?:đối\s+với|cho)|"
                  r"trường\s+hợp\s+không\s+áp\s+dụng", re.I)
_EXC_MENTION = re.compile(r"\btrừ\b|ngoại\s+trừ|ngoại\s+lệ|không\s+áp\s+dụng|không\s+được\s+hưởng|không\s+thuộc|"
                          r"trường\s+hợp|nếu|với\s+điều\s+kiện|loại\s+trừ", re.I)
_EXCL_ART = re.compile(r"(?:trường\s+hợp|đối\s+tượng)\s+không\s+(?:áp\s+dụng|được\s+hỗ\s+trợ|được\s+hưởng)", re.I)
_EXCL_SUMMARY = re.compile(r"không\s+(?:áp\s+dụng|được\s+hỗ\s+trợ|được\s+hưởng|thuộc\s+(?:đối\s+tượng|diện))|"
                           r"loại\s+trừ|ai\s+không\s+được", re.I)


_COND = re.compile(r"(?<!\w)(trong\s+trường\s+hợp|với\s+điều\s+kiện|chỉ\s+khi|nếu|nhưng)\s+([^,.;:]{4,140})", re.I)
_EFFECT = re.compile(r"(?<!\w)(?:thì|được|phải|không\s+được|có\s+trách\s+nhiệm|có\s+quyền|quyết\s+định|chịu|"
                     r"áp\s+dụng|thực\s+hiện\s+theo|theo\s+quy\s+định|tiếp\s+tục)(?!\w)", re.I)
_DANGLE = re.compile(r"^\W*(?:đối\s+với|trường\s+hợp|trong\s+trường\s+hợp|khi|nếu|kể\s+từ|trước\s+khi|sau\s+khi)(?!\w)",
                     re.I)                              # mở đầu bằng vế khung, chưa tới vế chính
_STOPW = set("của và các cho được có không với theo tại trong là này những đến từ trên khi thì phải bị đã sẽ một "
             "hoặc việc về để do đó luật này quy định".split())


def _w(text: str) -> list[str]:
    return re.findall(r"\w+", nfc(text).lower())


def _content(text: str) -> list[str]:
    return [w for w in _w(text) if w not in _STOPW and not w.isdigit()]


def _items(line: str) -> list[str]:
    """Các ý của một câu tóm tắt: câu liệt kê "a; b; c" -> từng ý; bỏ nhãn "Điều N (...):" và trích dẫn ở cuối."""
    t = re.sub(r"^\W*(?:Điều|Khoản|Điểm)\s+\d+[a-zđ]?\s*(?:\([^()]{0,200}\))?\W*:\s*", "", nfc(line).replace("**", ""))
    t = re.sub(r"\s*\((?:theo\s+)?(?:Điều|khoản|điểm)\s*[^()]{0,80}\)", "", t, flags=re.I)
    parts = [x.strip(" .") for x in re.split(r";\s+", t) if len(_w(x)) >= 4]
    return parts or ([t] if len(_content(t)) >= 3 else [])   # mẩu "5." do tách câu sai: không phải một ý


def _best(item: str, pool: list[str]) -> tuple[str, float]:
    """Câu nguồn mà ý này lấy ra (tỉ lệ từ của ý có trong câu nguồn cao nhất)."""
    iw = set(_w(item))
    best, sc = "", 0.0
    for s in pool:
        v = len(iw & set(_w(s))) / max(1, len(iw))
        if v > sc:
            best, sc = s, v
    return best, sc


def _condition_and_cut(item: str, src: str) -> list[tuple[str, str]]:
    """[(loại, chi tiết)] cho một ý so với câu nguồn của nó: mệnh đề điều kiện bị bỏ, hoặc câu bị cắt trước phần quy định.
    Chỉ xét vế (phân cách bằng ";") của câu nguồn mà ý này lấy ra: câu nguồn liệt kê nhiều nghĩa vụ thì tóm tắt một
    nghĩa vụ không phải là bỏ điều kiện của nghĩa vụ khác."""
    out = []
    iw = set(_w(item))
    segs = [x for x in re.split(r";\s*", src) if x.strip()] or [src]
    seg = max(segs, key=lambda x: len(iw & set(_w(x))))
    for m in _COND.finditer(seg):
        before = seg[max(0, m.start() - 12):m.start()].lower()
        if "(" in before[-2:] or re.search(r"phù\s+hợp\s*$", before) or re.match(r"nếu\s+có\b", m.group(0), re.I):
            continue                                    # "(nếu có)", "phù hợp với điều kiện…": không phải điều kiện
        if re.search(rf"(?<!\w){m.group(1).split()[0]}(?!\w)", item, re.I):
            continue                                    # ý có cùng từ dẫn điều kiện: coi như đã nhắc
        cond = _content(m.group(2))[:6]
        if len(cond) >= 2 and sum(w in iw for w in cond) / len(cond) < 0.34:
            out.append(("mat_dieu_kien", f"nguồn: \"{m.group(1)} {m.group(2).strip()[:90]}\"; câu tóm tắt không nhắc"))
            break
    sw = _w(seg)
    first = {}
    for i, w in enumerate(sw):
        first.setdefault(w, i)
    ci = _content(item)
    pos = [first[w] for w in ci if w in first]
    # chỉ cảnh báo câu còn treo: mở đầu bằng vế khung ("Đối với…", "Trường hợp…") mà không tới vế chính. Tóm tắt bỏ phần
    # giải thích phía sau là chuyện bình thường, không phải câu cụt.
    dangling = bool(_DANGLE.match(item)) and "," not in item and not re.search(r"(?<!\w)thì(?!\w)", item, re.I)
    if dangling and len(sw) >= 14 and ci and len(pos) >= 0.9 * len(ci):
        rest = sw[max(pos) + 1:]
        rest_c = [w for w in _content(" ".join(rest)) if w not in iw]
        if len(rest) >= 6 and len(rest_c) >= 4 and max(pos) < 0.65 * len(sw) and _EFFECT.search(" ".join(rest)):
            out.append(("cau_cut", f"câu tóm tắt chỉ có vế khung, thiếu phần quy định của câu nguồn: \"…"
                                   f"{' '.join(rest[:14])}…\""))
    return out


# ------------------------------------------------------------------------------------------------ phạm vi nguồn
def _scope(line: str, info: dict | None, source: str) -> str | None:
    """Văn bản của các điều / khoản / điểm câu này trích; None nếu câu không trích hoặc không tìm được."""
    if not info or not info.get("articles"):
        return None
    try:
        from .legal import refs_in
    except ImportError:
        from summ_agent.legal import refs_in
    by = {(a["dieu"], a.get("suffix") or ""): a for a in info["articles"]}
    parts = []
    for r in refs_in(line):
        a = by.get((int(r["dieu"]), (r.get("suffix") or "").lower()))
        if a is None:
            continue
        k = r.get("khoan")
        if k and int(k) in a["khoan"]:
            kh = a["khoan"][int(k)]
            parts.append(kh["diem"].get(r.get("diem"), kh["text"]) if r.get("diem") else kh["text"])
            parts.append(a["title"])
        else:
            parts.append(a["text"])
    return "\n".join(parts) if parts else None


def _near(line: str, source_sents: list[str], k: int) -> str:
    try:
        from .decide import support_sentences
    except ImportError:
        from summ_agent.decide import support_sentences
    return "\n".join(support_sentences(line, source_sents, None, k=k))


def _where(line: str) -> str:
    """Nhãn điều / khoản của câu tóm tắt để người duyệt tìm: nhãn đầu dòng ("Điều 52"), nếu không có thì trích dẫn đầu
    tiên trong câu ("Điều 43, khoản 2, c")."""
    m = re.match(r"^\W*(Điều\s+\d+[a-zđ]?)", line, re.I) or \
        re.search(r"\((Điều\s+\d+[a-zđ]?(?:\s*,\s*khoản\s+\d+)?(?:\s*,\s*(?:điểm\s+)?[a-zđ])?)\)", line, re.I) or \
        re.search(r"(Điều\s+\d+[a-zđ]?)", line, re.I)
    return " ".join(m.group(1).split()) if m else ""


def _exc_phrase(text: str, m) -> str:
    end = re.search(r"[.;]", text[m.start():])
    return " ".join(text[m.start():m.start() + (end.start() if end else 120)].split())[:110]


def _lines(md: str) -> list[str]:
    """Câu của bản tóm tắt, bỏ tiêu đề Markdown (## Ai không được?) và dòng quá ngắn không có số liệu."""
    try:
        from .decide import sentences
    except ImportError:
        from summ_agent.decide import sentences
    body = "\n".join(ln for ln in nfc(md).splitlines() if not re.match(r"^\s*#{1,6}\s", ln))
    return [x for x in sentences(body) if len(x.split()) >= 4 or re.search(r"\d", x)]


def _same(a: dict, b: dict) -> bool:
    return a["unit"] == b["unit"] and abs(a["value"] - b["value"]) <= 1e-6 * max(1.0, abs(b["value"]))


# ------------------------------------------------------------------------------------------------ kiểm
def _dedup(issues: list[dict]) -> list[dict]:
    """Gộp cùng một lỗi (loại + điều + chi tiết) lặp ở nhiều câu tóm tắt (bản tóm tắt theo chương hay nhắc lại một ý):
    giữ lần đầu, ghi số lần trong "count"."""
    out, idx = [], {}
    for i in issues:
        key = (i["kind"], i.get("where", ""), i["detail"])
        if key in idx:
            out[idx[key]]["count"] += 1
            continue
        idx[key] = len(out)
        out.append(dict(i, count=1))
    return out


def check_legal_facts(summary: str, source: str, info: dict | None = None) -> dict:
    """summary: bản tóm tắt (Markdown được); source: toàn văn; info: legal.parse_legal(source) (tự tính nếu None)."""
    source = nfc(source)
    if info is None:
        try:
            from .legal import parse_legal
        except ImportError:
            from summ_agent.legal import parse_legal
        info = parse_legal(source)
    try:
        from .decide import sentences as _sents
    except ImportError:
        from summ_agent.decide import sentences as _sents
    try:
        from .decide import unwrap as _unwrap
    except ImportError:
        from summ_agent.decide import unwrap as _unwrap
    src_sents = _sents(source)
    src_sents_u = _sents(_unwrap(source))   # câu trọn vẹn (văn bản PDF ngắt dòng cứng) cho mat_dieu_kien / cau_cut
    src_q = quantities(source)
    src_dates = dates(source)
    issues = []

    def add(kind, line, detail, src=""):
        w = _where(line)
        issues.append({"kind": kind, "level": "loi" if kind in LOI else "canh_bao", "line": line,
                       "detail": f"[{w}] {detail}" if w else detail, "where": w, "source": src[:300]})

    for line in _lines(summary):
        scope = _scope(line, info, source)
        q_pool = quantities(scope) if scope else src_q
        for q in quantities(line):
            hits = [s for s in q_pool if _same(q, s)]
            if not hits and scope:  # câu trích sai điều nhưng số có ở chỗ khác: vẫn tính là có, đã có kiểm trích dẫn
                hits = [s for s in src_q if _same(q, s)]
            if not hits:
                other = [s for s in src_q if abs(s["value"] - q["value"]) <= 1e-6 * max(1.0, q["value"])
                         and s["unit"] != q["unit"]]
                if other:
                    add("don_vi", line, f"\"{q['raw']}\" nhưng nguồn ghi \"{other[0]['raw']}\"",
                        _ctx(source, other[0]))
                else:
                    add("so_lieu", line, f"\"{q['raw']}\" không có trong nguồn", scope or "")
                continue
            bounds = {h["bound"] for h in hits}
            if q["bound"] is None:
                if None not in bounds:
                    h = hits[0]
                    add("mat_ranh_gioi", line, f"\"{q['raw']}\" bỏ mất \"{BOUND_TEXT[h['bound']]}\" của nguồn",
                        _ctx(source, h) if not scope else scope)
            elif q["bound"] not in bounds:
                hb = next((h["bound"] for h in hits if h["bound"]), None)
                src_txt = BOUND_TEXT[hb] if hb else "không có ranh giới"
                add("ranh_gioi", line, f"\"{BOUND_TEXT[q['bound']]} {q['raw']}\" nhưng nguồn: {src_txt}",
                    _ctx(source, hits[0]) if not scope else scope)
        for d in dates(line):
            if d not in src_dates:
                add("ngay", line, f"ngày {d[0]:02d}/{d[1]:02d}/{d[2]} không có trong văn bản")
        ctx = scope or _near(line, src_sents, 2)
        lm, cm = modals(line), modals(ctx)
        for m in lm:
            if m not in cm and cm & CONFLICT[m]:
                add("nghia_vu", line, f"câu tóm tắt: {MODAL_TEXT[m]}; nguồn: "
                    f"{', '.join(MODAL_TEXT[c] for c in sorted(cm & CONFLICT[m]))}", ctx)
        flagged = {i["detail"] for i in issues if i["line"] == line and i["kind"] == "nghia_vu"}
        for v, lm_, cm_ in _modal_swaps(line, ctx):
            d = f"\"{v}\": câu tóm tắt {MODAL_TEXT[lm_]}, nguồn {MODAL_TEXT[cm_]}"
            if not flagged:
                add("nghia_vu", line, d, ctx)
                flagged.add(d)
        for verb in _dropped_negation(line, ctx):
            if flagged:
                break
            add("nghia_vu", line, f"nguồn: \"không được {verb}\"; câu tóm tắt bỏ mất \"không\"", ctx)
        pool = _sents(_unwrap(scope)) if scope else src_sents_u
        for it in _items(line):
            src_s, sc = _best(it, pool)
            if sc < 0.7:            # ý không lấy ra từ một câu nguồn cụ thể (tóm lược nhiều câu): không xét
                continue
            for kind, detail in _condition_and_cut(it, src_s):
                add(kind, line, detail, src_s)
        # mat_ngoai_le: chỉ khi chính câu nguồn mà một ý lấy ra có ngoại lệ. Điều được trích có ngoại lệ ở khoản khác
        # thì không tính: tóm tắt khoản 1 không cần nhắc ngoại lệ của khoản 3.
        if not _EXC_MENTION.search(line):
            seen_exc, matched = set(), False
            for it in _items(line):
                src_s, sc = _best(it, pool)
                if sc < 0.6:
                    continue
                matched = True
                m = _EXC.search(src_s)
                if m and _exc_phrase(src_s, m) not in seen_exc:
                    ph = _exc_phrase(src_s, m)
                    seen_exc.add(ph)
                    add("mat_ngoai_le", line, f"nguồn: \"{ph}\"; câu tóm tắt \"{it.strip()[:80]}\" không nhắc", src_s)
            if not matched and scope and len(_sents(scope)) <= 2:     # ý tóm lược cả khoản ngắn
                m = _EXC.search(scope)
                if m:
                    add("mat_ngoai_le", line, f"nguồn: \"{_exc_phrase(scope, m)}\"; câu tóm tắt không nhắc", scope)
    excl = [a for a in info.get("articles") or [] if _EXCL_ART.search(a.get("title") or "")]
    try:
        from .legal import refs_in
    except ImportError:
        from summ_agent.legal import refs_in
    cited = {int(r["dieu"]) for r in refs_in(nfc(summary))}
    if excl and summary.strip() and not _EXCL_SUMMARY.search(nfc(summary)) and not any(a["dieu"] in cited for a in excl):
        a = excl[0]
        add("bo_loai_tru", "", f"Điều {a['dieu']} ({a['title']}) quy định trường hợp bị loại trừ; bản tóm tắt không nhắc",
            a["text"])
    issues = _dedup(issues)
    n_loi = sum(i["level"] == "loi" for i in issues)
    return {"ok": n_loi == 0, "n_loi": n_loi, "n_canh_bao": len(issues) - n_loi, "issues": issues}


_MV = re.compile(r"(không\s+được|không\s+phải|nghiêm\s+cấm|có\s+quyền|có\s+thể|có\s+trách\s+nhiệm|có\s+nghĩa\s+vụ|"
                 r"bắt\s+buộc|phải(?:\s+được)?|được)\s+(\w+(?:\s+\w+)?)", re.I)
_MV_CLASS = {"không được": "cam", "nghiêm cấm": "cam", "không phải": "khong_bat_buoc", "có quyền": "quyen",
             "có thể": "quyen", "được": "quyen", "có trách nhiệm": "nghia_vu", "có nghĩa vụ": "nghia_vu",
             "bắt buộc": "nghia_vu", "phải": "nghia_vu", "phải được": "nghia_vu"}


def _modal_verbs(text: str) -> dict:
    """{động từ (2 chữ đầu): {loại từ nghĩa vụ đứng ngay trước}}; "không phải là" (hệ từ) bỏ qua."""
    out = defaultdict(set)
    for m in _MV.finditer(nfc(text).lower()):
        mod = re.sub(r"\s+", " ", m.group(1))
        verb = m.group(2)
        if mod == "không phải" and re.match(r"(?:là|vì|do|của|chỉ)\b", verb):
            continue
        if mod == "được" and re.search(r"(?:không|chưa|phải)\s*$", nfc(text).lower()[:m.start()]):
            continue
        out[verb.split()[0]].add(_MV_CLASS[mod])
    return out


def _modal_swaps(line: str, ctx: str) -> list[tuple[str, str, str]]:
    """Cùng động từ, từ nghĩa vụ khác: nguồn "phải thẩm định", tóm tắt "được thẩm định" -> [(động từ, tóm tắt, nguồn)]."""
    lv, cv = _modal_verbs(line), _modal_verbs(ctx)
    out = []
    for v, ls in lv.items():
        cs = cv.get(v)
        if cs and not (ls & cs):
            out.append((v, sorted(ls)[0], sorted(cs)[0]))
    return out


def _dropped_negation(line: str, ctx: str) -> list[str]:
    """Nguồn "không được <động từ>", câu tóm tắt "được <động từ>" (không có "không" đứng trước): đổi cấm thành cho phép."""
    out = []
    low_line = nfc(line).lower()
    for m in re.finditer(r"không\s+được\s+(\w+(?:\s+\w+)?)", nfc(ctx).lower()):
        verb = m.group(1)
        first = verb.split()[0]
        for mm in re.finditer(rf"(?<!\w)được\s+{re.escape(first)}\b", low_line):
            if not re.search(r"(?:không|chưa|chẳng|cấm)\s*$", low_line[:mm.start()]):
                out.append(verb)
                break
    return list(dict.fromkeys(out))


def _ctx(text: str, q: dict, w: int = 80) -> str:
    return text[max(0, q["start"] - w): q["end"] + w].replace("\n", " ").strip()


def _overlap(a: str, b: str) -> float:
    ta = set(re.findall(r"\w+", a.lower()))
    tb = set(re.findall(r"\w+", b.lower()))
    return len(ta & tb) / (len(ta) or 1)


def feedback(rep: dict, max_items: int = 5) -> str:
    """Một đoạn ngắn nêu lỗi để đưa lại cho model khi sinh lại (hoặc cho người duyệt)."""
    out = []
    for i in [x for x in rep["issues"] if x["level"] == "loi"][:max_items]:
        out.append(f"- {i['detail']} (câu: \"{i['line'][:120]}\")")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ âm tính khó
_SWAP_BOUND = [("không quá", "dưới"), ("tối đa", "tối thiểu"), ("trở lên", "trở xuống"), ("từ đủ", "dưới"),
               ("chậm nhất", "sau")]
_SWAP_MODAL = [(r"\bkhông\s+được\b", "được"), (r"\bphải\b", "được"), (r"\bcó\s+quyền\b", "có nghĩa vụ"),
               (r"\bđược\s+hưởng\b", "phải nộp"), (r"\bkhông\s+phải\b", "phải")]
_SWAP_UNIT = [("ngày làm việc", "ngày"), ("tháng", "năm"), ("triệu đồng", "nghìn đồng"), ("ngày", "tháng")]


def perturb(text: str, rng=None) -> list[tuple[str, str]]:
    """Các bản sửa một chỗ của câu / đoạn tóm tắt, mỗi bản một loại lỗi: [(loại, văn bản mới)].
    Dùng làm âm tính khó cho faithful_sent (nhãn: không trung thực) và để kiểm thử check_legal_facts."""
    import random
    rng = rng or random.Random(0)
    text = nfc(text)
    out = []
    qs = quantities(text)
    if qs:
        q = rng.choice(qs)
        num = re.match(r"[\d.,]+|\w+", q["raw"]).group(0)
        if num.lower() in WORDNUM:
            new = {v: k for k, v in WORDNUM.items()}.get(WORDNUM[num.lower()] + 1, "mười")
        else:
            digits = re.sub(r"\D", "", num)
            bump = str(int(digits[0]) % 9 + 1) + digits[1:]
            new = num.replace(digits[0], bump[0], 1) if "." in num or "," in num else bump
        out.append(("so_lieu", text[:q["start"]] + text[q["start"]:q["end"]].replace(num, new, 1) + text[q["end"]:]))
    for a, b in _SWAP_UNIT:
        m = re.search(rf"(?<=\d )\b{re.escape(a)}\b", text)
        if m and not (a == "ngày" and text[m.start():].startswith("ngày làm việc")):
            out.append(("don_vi", text[:m.start()] + b + text[m.end():]))
            break
    for a, b in _SWAP_BOUND:
        m = re.search(rf"\b{re.escape(a)}\b", text, re.I)
        if m:
            out.append(("ranh_gioi", text[:m.start()] + b + text[m.end():]))
            break
    for pat, b in _SWAP_MODAL:
        m = re.search(pat, text, re.I)
        if m:
            out.append(("nghia_vu", text[:m.start()] + b + text[m.end():]))
            break
    m = re.search(r",?\s*(?:trừ\s+trường\s+hợp|trừ\s+khi|ngoại\s+trừ)[^.;]*", text, re.I)
    if m:
        out.append(("mat_ngoai_le", text[:m.start()] + text[m.end():]))
    m = re.search(r",?\s*(?:trong\s+trường\s+hợp|với\s+điều\s+kiện|chỉ\s+khi|nếu|nhưng)\s+[^,.;:]{4,140}", text, re.I)
    if m and m.start() > 0:   # điều kiện đứng đầu câu ("Trường hợp ... thì ...") bỏ đi thì câu hỏng, không dùng
        out.append(("mat_dieu_kien", re.sub(r"\s{2,}", " ", text[:m.start()] + text[m.end():]).strip()))
    return out
