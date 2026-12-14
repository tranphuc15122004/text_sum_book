"""Tóm tắt hành chính có cấu trúc (bố cục văn bản nhà nước, Markdown).

Đầu ra (khung think; gpt-oss: kế hoạch ở kênh analysis):
    <think>
    Loại: văn bản | đoạn văn
    Số mục: 3-5            (hoặc "Số dòng: 5-10", hoặc "không yêu cầu")
    Câu trích: d0_s1, d0_s4, ...
    </think>
    **1. THÔNG TIN VĂN BẢN**
    - Nghị định số 12/2024/NĐ-CP ngày 05/02/2024 của Chính phủ.

    ---

    **2. NỘI DUNG CHÍNH**
    - ...
Quy tắc: tiêu đề in đậm + đánh số + VIẾT HOA; mỗi mục có gạch đầu dòng; '---' giữa hai mục liên tiếp; mục không có
nội dung thì bỏ (không ghi "không có thông tin"); không thêm thông tin ngoài văn bản. System prompt riêng.
Reward phần lớn bằng luật (định dạng, số hiệu / ngày tháng đúng văn bản gốc, số mục / số dòng, bám câu trích, khoá nội
dung); judge (nếu có SUMM_JUDGE_URL) chấm mức đầy đủ nội dung.
"""
from __future__ import annotations

import re
import unicodedata

try:
    from .extractive import render_docs
    from .harmony import harmony_to_think
except ImportError:
    from summ_agent.extractive import render_docs
    from summ_agent.harmony import harmony_to_think

SYSTEM_PROMPT_STRUCTURED = (
    "Bạn là trợ lý tóm tắt văn bản tiếng Việt theo bố cục hành chính. Mỗi câu trong văn bản có mã dạng [d0_s3].\n"
    "Trước khi trả lời, hãy suy nghĩ trong <think> theo đúng thứ tự:\n"
    "1. Dòng 'Loại: văn bản' (văn bản hoàn chỉnh: quyết định, nghị định, báo cáo, bài báo...) hoặc 'Loại: đoạn văn'.\n"
    "2. Dòng 'Số mục: <a-b>' hoặc 'Số dòng: <a-b>' theo yêu cầu; ghi 'Số mục: không yêu cầu' nếu không có.\n"
    "3. Dòng 'Câu trích: <mã các câu chứa thông tin cần đưa vào>'.\n"
    "Sau </think>, viết bản tóm tắt bằng Markdown:\n"
    "- Mỗi mục bắt đầu bằng tiêu đề in đậm, đánh số và VIẾT HOA, vd **1. THÔNG TIN VĂN BẢN**.\n"
    "- Nội dung mỗi mục trình bày bằng gạch đầu dòng '- '.\n"
    "- Giữa hai mục liên tiếp có một dòng '---'.\n"
    "- Với văn bản: nêu tên, số hiệu, ngày ban hành, cơ quan ban hành (nếu có); mục đích, phạm vi; các nội dung chính chia "
    "nhóm theo ý; kết luận, kiến nghị hoặc hiệu lực (nếu có). Với đoạn văn: các ý chính.\n"
    "- Mục nào văn bản không có thông tin thì BỎ, không ghi 'không có thông tin'.\n"
    "- Số hiệu, ngày tháng, số liệu, tên riêng phải đúng như văn bản; không thêm thông tin ngoài văn bản."
)

# ------------------------------------------------------------------ yêu cầu số mục / số dòng
_COUNT = re.compile(r"(?:từ\s*)?(\d+)\s*(?:(?:-|–|đến|tới)\s*(\d+))?\s*(mục|phần|dòng|ý|gạch đầu dòng)", re.I)


def parse_count_request(text: str | None):
    """'3-5 mục' -> {'unit': 'section', 'min': 3, 'max': 5}; '10 dòng' -> bullet; không có -> None."""
    if not text:
        return None
    m = _COUNT.search(text)
    if not m:
        return None
    a, b, u = int(m.group(1)), int(m.group(2) or m.group(1)), m.group(3).lower()
    unit = "section" if u in ("mục", "phần") else "bullet"
    return {"unit": unit, "min": min(a, b), "max": max(a, b)}


def count_text(spec) -> str:
    if not spec:
        return "không yêu cầu"
    rng = str(spec["min"]) if spec["min"] == spec["max"] else f"{spec['min']}-{spec['max']}"
    return f"{rng} {'mục' if spec['unit'] == 'section' else 'dòng'}"


def build_structured_prompt(docs, spec=None, domain=None, rng=None) -> list[dict]:
    import random

    rng = rng or random.Random(0)
    kind = "văn bản" if len(docs) == 1 else f"{len(docs)} văn bản"
    task = rng.choice([f"Tóm tắt {kind} dưới đây theo bố cục hành chính.",
                       f"Hãy tóm tắt {kind} sau theo cấu trúc văn bản hành chính.",
                       f"Trình bày tóm tắt {kind} dưới đây theo bố cục văn bản nhà nước."])
    if spec:
        task += f" Yêu cầu: {count_text(spec)}."
    if domain:
        task += f" (lĩnh vực: {domain})"
    return [{"role": "system", "content": SYSTEM_PROMPT_STRUCTURED},
            {"role": "user", "content": f"{task}\n\n{render_docs(docs)}"}]


# ------------------------------------------------------------------ phân tích đầu ra
_HEAD = re.compile(r"^\s*(?:#+\s*)?\*\*\s*(\d+)\s*[.)]?\s*([^*\n]+?)\s*\*\*\s*$")
_BULLET = re.compile(r"^\s*[-*•+]\s+\S")
_SEP = re.compile(r"^\s*---+\s*$")
_EMPTY = re.compile(r"không có (?:thông tin|nội dung|số hiệu|dữ liệu)|chưa có thông tin|không được (?:nêu|đề cập)", re.I)


def _is_upper(s: str) -> bool:
    letters = [c for c in s if c.isalpha()]
    return bool(letters) and all(c == c.upper() for c in letters)


def parse_structured_output(text: str) -> dict:
    text = harmony_to_think(text or "")
    out = {"has_think": "</think>" in text, "doc_type": None, "count_plan": None, "has_count": False, "plan_ids": [],
           "answer": ""}
    think, answer = (text.split("</think>", 1) + [""])[:2] if out["has_think"] else ("", text)
    think = think.split("<think>")[-1]
    mt = re.search(r"loại\s*[:：]\s*([^\n]+)", think, re.I)
    if mt:
        v = mt.group(1).lower()
        out["doc_type"] = "đoạn văn" if "đoạn" in v else ("văn bản" if "văn bản" in v else None)
    mc = re.search(r"số\s*(mục|dòng)\s*[:：]\s*([^\n]+)", think, re.I)
    if mc:
        out["has_count"] = True
        out["count_plan"] = parse_count_request(f"{mc.group(2)} {mc.group(1)}") if re.search(r"\d", mc.group(2)) else None
    me = re.search(r"câu trích\s*[:：]\s*([^\n]+)", think, re.I)
    if me:
        out["plan_ids"] = list(dict.fromkeys(re.findall(r"d\d+_s\d+", me.group(1))))
    out["answer"] = answer.strip()
    out["sections"] = sections_of(out["answer"])
    return out


def sections_of(md: str) -> list[dict]:
    """Tách Markdown thành các mục: tiêu đề, số, các dòng gạch đầu dòng, có '---' ngay trước không."""
    secs, cur, sep_pending = [], None, False
    for line in md.splitlines():
        if _SEP.match(line):
            sep_pending = True
            continue
        h = _HEAD.match(line)
        if h:
            cur = {"num": int(h.group(1)), "title": h.group(2).strip(), "bullets": [], "text": [], "sep_before": sep_pending}
            secs.append(cur)
            sep_pending = False
            continue
        if line.strip():
            if cur is None:  # nội dung trước tiêu đề đầu tiên
                cur = {"num": None, "title": "", "bullets": [], "text": [], "sep_before": False}
                secs.append(cur)
            (cur["bullets"] if _BULLET.match(line) else cur["text"]).append(re.sub(r"^\s*[-*•+]\s+", "", line).strip())
    return secs


def plain_text(md: str) -> str:
    """Nội dung không kèm tiêu đề / ký hiệu Markdown (dùng cho khoá nội dung, độ bám văn bản)."""
    return "\n".join(b for s in sections_of(md) for b in s["bullets"] + s["text"]).replace("**", "")


_ENUM = re.compile(r"^\s*(?:#+\s*)?(?:\(?\d+(?:\.\d+)*[.)]|\d+(?:\.\d+)+|[a-zđ][.)]|[IVX]+[.)])\s*", re.I)  # "3.1." "2)" "a)" "II."
_ACRONYMS = {"UBND": "ủy ban nhân dân", "HĐND": "hội đồng nhân dân", "TP": "thành phố", "CNTT": "công nghệ thông tin",
             "AI": "trí tuệ nhân tạo", "KT-XH": "kinh tế - xã hội", "KTXH": "kinh tế", "ĐBQH": "đại biểu quốc hội",
             "QH": "quốc hội", "TW": "trung ương", "BCH": "ban chấp hành", "MTTQ": "mặt trận tổ quốc",
             "GDP": "tổng sản phẩm", "ODA": "hỗ trợ phát triển", "FDI": "đầu tư trực tiếp nước ngoài",
             "DN": "doanh nghiệp", "NSNN": "ngân sách nhà nước", "BHXH": "bảo hiểm xã hội", "BHYT": "bảo hiểm y tế",
             "THPT": "trung học phổ thông", "THCS": "trung học cơ sở", "CSGT": "cảnh sát giao thông",
             "PCCC": "phòng cháy", "GPMB": "giải phóng mặt bằng", "XHCN": "xã hội chủ nghĩa",
             "GTVT": "giao thông vận tải", "VNĐ": "đồng", "VND": "đồng", "QL": "quốc lộ", "TL": "tỉnh lộ",
             "TNMT": "tài nguyên và môi trường", "TN&MT": "tài nguyên và môi trường", "KH&ĐT": "kế hoạch và đầu tư",
             "KHĐT": "kế hoạch và đầu tư", "LĐTBXH": "lao động", "LĐ-TB&XH": "lao động", "NN&PTNT": "nông nghiệp",
             "NNPTNT": "nông nghiệp", "GD&ĐT": "giáo dục và đào tạo", "GDĐT": "giáo dục và đào tạo",
             "VHTTDL": "văn hóa", "KH&CN": "khoa học và công nghệ", "KHCN": "khoa học và công nghệ",
             "TT&TT": "thông tin và truyền thông", "TTTT": "thông tin và truyền thông", "ATGT": "an toàn giao thông",
             "CSDL": "cơ sở dữ liệu", "ĐTM": "tác động môi trường", "KCN": "khu công nghiệp", "BQL": "ban quản lý",
             "HTX": "hợp tác xã", "THT": "tổ hợp tác", "CP": "chính phủ", "TTg": "thủ tướng", "BCĐ": "ban chỉ đạo",
             "CCHC": "cải cách hành chính", "DVC": "dịch vụ công", "PPP": "đối tác công tư",
             "TLĐVN": "tổng liên đoàn", "TLĐLĐVN": "tổng liên đoàn", "LĐLĐ": "liên đoàn lao động",
             "TP.HCM": "hồ chí minh", "TPHCM": "hồ chí minh", "HCM": "hồ chí minh", "TP.HN": "hà nội",
             "TS": "tiến sĩ", "PGS": "phó giáo sư", "GS": "giáo sư", "THS": "thạc sĩ", "BS": "bác sĩ",
             "UBMT": "mặt trận", "UBMTTQ": "mặt trận tổ quốc", "UBMTTQVN": "mặt trận tổ quốc", "CCB": "cựu chiến binh",
             "HLHPN": "hội liên hiệp phụ nữ", "ĐTN": "đoàn thanh niên", "TNCS": "thanh niên cộng sản"}

_VI_DIGIT = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def _vi_words(n: int) -> list[str]:
    """Cách đọc tiếng Việt thường gặp của số 1-99 và hàng trăm/nghìn tròn (để nhận '30' <-> 'ba mươi')."""
    if n <= 0:
        return []
    if n < 10:
        return [_VI_DIGIT[n]] + (["tư"] if n == 4 else [])
    if n < 100:
        t, u = divmod(n, 10)
        head = "mười" if t == 1 else f"{_VI_DIGIT[t]} mươi"
        if u == 0:
            return [head]
        tail = {1: ["mốt"] if t > 1 else ["một"], 4: ["bốn", "tư"], 5: ["lăm", "nhăm"]}.get(u, [_VI_DIGIT[u]])
        return [f"{head} {x}" for x in tail]
    if n % 1000 == 0 and n // 1000 < 100:
        return [f"{w} nghìn" for w in _vi_words(n // 1000)] + [f"{w} ngàn" for w in _vi_words(n // 1000)]
    if n % 100 == 0 and n < 1000:
        return [f"{_VI_DIGIT[n // 100]} trăm"]
    return []


from functools import lru_cache


@lru_cache(maxsize=256)
def _src_dates(src_low: str):
    """(ngày, tháng, năm|None) và (None, tháng, năm) xuất hiện trong văn bản gốc, mọi cách viết thường gặp."""
    out = set()
    for m in re.finditer(r"ngày\s*(\d{1,2})\s*(?:tháng|/|-|\.)\s*(\d{1,2})(?:\s*(?:năm|/|-|\.)\s*(\d{4}))?", src_low):
        out.add((int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None))
    for m in re.finditer(r"\b(\d{1,2})[/.-](\d{1,2})(?:[/.-](\d{4}))?\b", src_low):
        out.add((int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None))
    for m in re.finditer(r"tháng\s*(\d{1,2})\s*(?:năm|/|-)\s*(\d{4})", src_low):
        out.add((None, int(m.group(1)), int(m.group(2))))
    return frozenset(out)


def _date_ok(item: str, src_low: str) -> bool | None:
    """None: không phải dạng ngày; True/False: ngày có / không có trong văn bản gốc."""
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", item)
    m2 = re.fullmatch(r"(\d{1,2})/(\d{4})", item)
    if not (m or m2):
        return None
    ds = _src_dates(src_low)
    if m2:  # tháng/năm: có đúng cặp, hoặc có "tháng M" và năm Y ở đâu đó trong văn bản
        mo, y = int(m2.group(1)), int(m2.group(2))
        return any(x[1] == mo and x[2] == y for x in ds) or \
            bool(re.search(rf"tháng\s*0?{mo}\b", src_low) and str(y) in src_low)
    d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None
    if y is None:
        return any(x[0] == d and x[1] == mo for x in ds)
    return (d, mo, y) in ds or ((d, mo, None) in ds and str(y) in src_low)
_ALWAYS_OK = {"Việt Nam"}


def _num_forms(source: str) -> set:
    """Mọi số trong văn bản gốc, cả dạng bỏ dấu phân cách hàng nghìn (1.000.000 -> 1000000)."""
    forms = set()
    for m in re.finditer(r"\d[\d.,\s]*\d|\d", source):
        raw = m.group(0).strip()
        forms.add(raw)
        forms.add(re.sub(r"[.,\s]", "", raw))
        forms.update(re.split(r"[.,\s]+", raw))
    forms |= {f.lstrip("0") for f in forms if f.lstrip("0")}  # "08" <-> "8"
    return forms


def _acceptable(item: str, source: str, src_low: str, nums: set) -> bool:
    """Chi tiết bị bộ lọc gắn cờ nhưng thực ra có trong văn bản gốc dưới dạng khác."""
    if item in _ALWAYS_OK:
        return True
    dok = _date_ok(item, src_low)
    if dok is not None:
        return dok
    if re.fullmatch(r"\d{1,2}\.\d{1,2}", item):  # "3.2": số mục con (số thập phân tiếng Việt dùng dấu phẩy)
        return True
    digits = re.sub(r"[.,\s]", "", item)
    if digits.isdigit() and (digits in nums or item in nums or digits.lstrip("0") in nums):
        return True
    if digits.isdigit() and int(digits) != 5 and any(re.search(rf"\b{w}\b", src_low) for w in _vi_words(int(digits))):
        return True  # số viết bằng chữ trong văn bản gốc ('5' bỏ qua vì 'năm' còn nghĩa là năm)
    parts = re.split(r"[/:]", item)  # tỉ lệ / phân số: "1/200.000" -> mọi phần đều có trong văn bản
    if len(parts) > 1 and all(re.sub(r"[.,\s]", "", x).isdigit() and re.sub(r"[.,\s]", "", x) in nums for x in parts):
        return True
    exp = _ACRONYMS.get(item.upper())
    if exp and exp in src_low:
        return True
    words = item.split()  # cụm viết tắt / tên ghép: "UBND TP" -> từng phần đều có nguồn thì chấp nhận
    return len(words) > 1 and all(_acceptable(w, source, src_low, nums) or w.lower() in src_low for w in words)


def unsupported_in_md(md: str, source: str, unsupported) -> list:
    """Kiểm từng dòng nội dung riêng (tiêu đề VIẾT HOA không tính, không ghép chữ qua ranh giới dòng/câu); bỏ số thứ tự
    đầu dòng ('3.1.', '2)'); coi là có nguồn: số viết khác dấu phân cách, tháng/năm viết gọn, viết tắt thông dụng có
    dạng đầy đủ trong văn bản."""
    src = re.sub(r"\s+", " ", source)
    src_low, nums = src.lower(), _num_forms(src)
    bad = []
    for sec in sections_of(md):
        for line in sec["bullets"] + sec["text"]:
            line = _ENUM.sub("", line.replace("**", ""))
            for x in unsupported(line, src):
                if x not in bad and not _acceptable(str(x), src, src_low, nums):
                    bad.append(x)
    return bad


def normalize_structured(md: str) -> str:
    """Sửa ĐỊNH DẠNG (không đổi nội dung) cho đầu ra teacher theo prompt sản phẩm: bỏ lời dẫn trước tiêu đề đầu, bỏ mục
    rỗng / 'không có thông tin', đánh số lại 1..n, tiêu đề VIẾT HOA, dòng thường -> gạch đầu dòng, '---' giữa mọi mục."""
    md = md.replace("\u2011", "-").replace("\u2010", "-").replace("\u00a0", " ")  # gạch nối không ngắt dòng -> '-'
    secs = [x for x in sections_of(md) if x["num"] is not None]
    keep = []
    for x in secs:
        lines = [l for l in x["bullets"] + x["text"] if l and not _EMPTY.search(l)]
        if lines:
            keep.append((x["title"], lines))
    blocks = [f"**{i}. {t.upper()}**\n" + "\n".join(f"- {l}" for l in lines) for i, (t, lines) in enumerate(keep, 1)]
    return "\n\n---\n\n".join(blocks)


def format_report(md: str) -> dict:
    secs = [s for s in sections_of(md) if s["num"] is not None]
    stray = [s for s in sections_of(md) if s["num"] is None]
    n = len(secs)
    nums_ok = n > 0 and [s["num"] for s in secs] == list(range(1, n + 1))
    upper_ok = n > 0 and all(_is_upper(s["title"]) for s in secs)
    bullets_ok = n > 0 and all(s["bullets"] for s in secs)
    seps_ok = all(s["sep_before"] for s in secs[1:])
    empty = [s["title"] for s in secs if any(_EMPTY.search(b) for b in s["bullets"] + s["text"])
             or not (s["bullets"] or s["text"])]
    checks = {"has_sections": n > 0, "numbering": nums_ok, "uppercase": upper_ok, "bullets": bullets_ok,
              "separators": seps_ok, "no_empty_sections": not empty, "no_stray_text": not stray}
    return {"n_sections": n, "n_bullets": sum(len(s["bullets"]) for s in secs), "empty_sections": empty,
            "checks": checks, "score": sum(checks.values()) / len(checks), "ok": all(checks.values())}


# ------------------------------------------------------------------ số hiệu, ngày tháng
_DOCNUM = re.compile(r"\b\d{1,4}(?:/\d{4})?(?:/|-)[A-ZĐ]{1,8}(?:[-/][A-ZĐ0-9]{1,8})*\b")
_DATE = re.compile(r"\b(\d{1,2})\s*(?:/|-|\.|\s+tháng\s+)\s*(\d{1,2})\s*(?:/|-|\.|\s+năm\s+)\s*(\d{4})\b", re.I)


def _norm(s: str) -> str:
    return unicodedata.normalize("NFC", s).upper().replace(" ", "")


def doc_numbers(text: str) -> set[str]:
    return {_norm(m.group(0)) for m in _DOCNUM.finditer(text or "") if re.search(r"[A-ZĐ]", m.group(0))}


def dates(text: str) -> set[tuple]:
    out = set()
    for m in _DATE.finditer(text or ""):
        d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            out.add((d, mo, y))
    return out


def metadata_report(summary: str, source: str) -> dict:
    """precision: mọi số hiệu / ngày trong bản tóm tắt phải có trong văn bản gốc.
    recall: các số hiệu văn bản trong văn bản gốc (tối đa 3, ưu tiên xuất hiện sớm) nên có trong bản tóm tắt."""
    s_nums, s_dates = doc_numbers(summary), dates(summary)
    src_nums = doc_numbers(source)
    src_low = re.sub(r"\s+", " ", source).lower()
    wrong = sorted(x for x in s_nums - src_nums if not any(y.startswith(x) for y in src_nums)) \
        + [f"{d:02d}/{m:02d}/{y}" for d, m, y in sorted(s_dates) if not _date_ok(f"{d}/{m}/{y}", src_low)]
    first_nums = [_norm(m.group(0)) for m in _DOCNUM.finditer(source) if re.search(r"[A-ZĐ]", m.group(0))]
    key = list(dict.fromkeys(first_nums))[:3]
    recall = sum(k in s_nums for k in key) / len(key) if key else 1.0
    n_items = len(s_nums) + len(s_dates)
    precision = 1.0 - len(wrong) / n_items if n_items else 1.0
    return {"wrong": wrong, "precision": precision, "recall": recall, "source_numbers": key}


def count_score(rep: dict, spec) -> float:
    if not spec:
        return 1.0
    n = rep["n_sections"] if spec["unit"] == "section" else rep["n_bullets"]
    if spec["min"] <= n <= spec["max"]:
        return 1.0
    d = spec["min"] - n if n < spec["min"] else n - spec["max"]
    return 0.5 ** d if spec["unit"] == "section" else max(0.0, 1 - d / max(3, spec["max"]))


# ------------------------------------------------------------------ reward
STRUCT_KEYS = ["is_structured", "st_format", "st_meta_precision", "st_meta_recall", "st_count", "st_evidence",
               "st_consistency", "st_coverage", "st_unsupported", "st_n_sections", "st_n_bullets", "st_type_ok"]
STRUCT_WEIGHTS = {"st_format": 0.25, "st_meta": 0.15, "st_count": 0.15, "st_evidence": 0.10, "st_consistency": 0.15,
                  "st_coverage": 0.20}
COVERAGE_TMPL = """Bạn chấm bản tóm tắt hành chính của một văn bản tiếng Việt.

VĂN BẢN GỐC:
{source}

BẢN TÓM TẮT:
{summary}

Chấm từ 1 đến 5 mức ĐẦY ĐỦ: bản tóm tắt có nêu đủ các thông tin chính của văn bản (nếu có: tên, số hiệu, ngày, cơ quan
ban hành; mục đích, phạm vi; các nội dung chính; kết luận, hiệu lực) không. Không xét định dạng.
Trả lời đúng JSON: {{"coverage": <1-5>}}"""


def guess_doc_type(source: str) -> str:
    """Heuristic cho nhãn 'Loại' khi tạo dữ liệu: có số hiệu / cấu trúc điều khoản / đủ dài -> văn bản."""
    n_sent = len(re.findall(r"[.!?…](\s|$)", source))
    if doc_numbers(source) or re.search(r"\b(Điều|Chương|Khoản)\s+\d+", source) or n_sent >= 6:
        return "văn bản"
    return "đoạn văn"


async def structured_score(env: dict, solution_str: str, all_keys: list[str], soft_f1, grounding, unsupported,
                           llm_json=None) -> dict:
    text_of = {s["id"]: s["text"] for d in env["docs"] for s in d["sentences"]}
    source = "\n".join(s["text"] for d in env["docs"] for s in d["sentences"])
    spec = env.get("count_spec")
    p = parse_structured_output(solution_str)
    out = {k: 0.0 for k in all_keys}
    out["is_structured"] = 1.0
    rep = format_report(p["answer"])
    format_ok = p["has_think"] and p["doc_type"] is not None and p["has_count"] and rep["n_sections"] > 0
    out["format_ok"] = float(format_ok)
    if not format_ok:
        out["score"] = -1.0 + 0.2 * p["has_think"] + 0.2 * (p["doc_type"] is not None) + 0.2 * (rep["n_sections"] > 0)
        return out
    plain = plain_text(p["answer"])
    meta = metadata_report(p["answer"], source)
    valid_ids = [i for i in p["plan_ids"] if i in text_of]
    cited = [text_of[i] for i in valid_ids] or list(text_of.values())
    comp = {"st_format": rep["score"],
            "st_meta": 0.6 * meta["precision"] + 0.4 * meta["recall"],
            "st_count": count_score(rep, spec),
            "st_evidence": soft_f1(valid_ids, env.get("target_ids") or [], text_of) if env.get("target_ids") else 1.0,
            "st_consistency": grounding(plain, cited)}
    cov = None
    if llm_json is not None:
        j = await llm_json(COVERAGE_TMPL.format(source=source[:12000], summary=p["answer"][:6000]), max_tokens=60)
        if j and isinstance(j.get("coverage"), (int, float)):
            cov = (float(j["coverage"]) - 1) / 4
    w = dict(STRUCT_WEIGHTS)
    if cov is None:
        w.pop("st_coverage")
    else:
        comp["st_coverage"] = cov
    score = sum(w[k] * comp[k] for k in w) / sum(w.values())
    bad = unsupported_in_md(p["answer"], source, unsupported)
    type_ok = p["doc_type"] == env.get("doc_type") if env.get("doc_type") else True
    n_fail_fmt = sum(not v for v in rep["checks"].values())  # mỗi quy tắc định dạng bị vi phạm bị phạt thêm
    penalty = min(0.4, 0.1 * len(bad)) + min(0.3, 0.1 * len(meta["wrong"])) + 0.05 * len(rep["empty_sections"])
    penalty += 0.08 * n_fail_fmt
    penalty += 0.05 * (len(p["plan_ids"]) - len(valid_ids)) + (0.05 if not type_ok else 0.0)
    out.update(st_format=rep["score"], st_meta_precision=meta["precision"], st_meta_recall=meta["recall"],
               st_count=comp["st_count"], st_evidence=comp["st_evidence"], st_consistency=comp["st_consistency"],
               st_coverage=cov if cov is not None else 0.0, st_unsupported=float(len(bad)),
               st_n_sections=float(rep["n_sections"]), st_n_bullets=float(rep["n_bullets"]), st_type_ok=float(type_ok))
    out["score"] = max(-1.0, min(1.0, score - penalty))
    return out
