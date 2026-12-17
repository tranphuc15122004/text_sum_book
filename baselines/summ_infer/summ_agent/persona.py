"""Persona người đọc cho tóm tắt: danh mục, checklist, đo độ khó đọc, kiểm tra khoá nội dung.

Persona = NGƯỜI ĐỌC bản tóm tắt (không phải nhân vật model nhập vai). Persona ảnh hưởng cả nội dung được chọn
lẫn cách viết. Danh mục dưới đây là bản khởi đầu: chỉnh hồ sơ/checklist cho đúng nhu cầu sản phẩm.
"""
from __future__ import annotations

import json
import os
import re
import unicodedata

try:
    from .length_control import count_units
    from .textutils import VN_UPPER, split_sentences, tokens
except ImportError:
    from summ_agent.length_control import count_units
    from summ_agent.textutils import VN_UPPER, split_sentences, tokens

# reading_level: None | primary | secondary | teen | general | expert
# max_sim_neutral: ROUGE-L F tối đa so với bản trung tính (bản persona phải khác đủ nhiều); None = không kiểm tra
PERSONAS: dict[str, dict] = {
    "leader_assistant": {
        "name": "trợ lý lãnh đạo cấp cao",
        "reader": "Trợ lý/thư ký của lãnh đạo cấp cao (ví dụ trợ lý Tổng Bí thư, Bộ trưởng), cần báo cáo nhanh cho lãnh đạo.",
        "priorities": "kết luận, chủ trương, quyết định; số liệu then chốt; cơ quan/người chịu trách nhiệm và thời hạn; tác động, rủi ro",
        "voice": "trang trọng, cô đọng, câu chủ động, kết luận đặt ở câu đầu",
        "avoid": "suy diễn, bình luận chủ quan, tính từ cảm xúc; viết ở ngôi thứ nhất dưới danh nghĩa lãnh đạo; gán lời hay quan điểm cho nhân vật có thật",
        "reading_level": "expert", "default_style": "administrative", "default_length": "3-5 câu",
        "max_sim_neutral": 0.85,
        "checklist": [
            "Câu đầu tiên nêu kết luận hoặc quyết định quan trọng nhất",
            "Mọi số liệu, tên riêng, mốc thời gian khớp văn bản gốc",
            "Nêu rõ chủ thể chịu trách nhiệm hoặc thời hạn nếu văn bản gốc có",
            "Không có nhận định, đánh giá chủ quan không có trong văn bản gốc",
            "Không viết ở ngôi thứ nhất dưới danh nghĩa lãnh đạo, không gán phát ngôn cho nhân vật có thật",
        ],
    },
    "policy_expert": {
        "name": "chuyên gia, nhà nghiên cứu",
        "reader": "Chuyên gia hoặc nhà nghiên cứu trong lĩnh vực, đọc để nắm căn cứ và cơ chế.",
        "priorities": "căn cứ, cơ chế, nguyên nhân – kết quả, số liệu đầy đủ, điểm còn bỏ ngỏ",
        "voice": "chính xác, trung tính, dùng đúng thuật ngữ",
        "avoid": "đơn giản hoá làm sai bản chất, phóng đại",
        "reading_level": "expert", "default_style": "scientific", "default_length": None, "max_sim_neutral": 0.9,
        "checklist": [
            "Dùng đúng thuật ngữ chuyên ngành có trong văn bản gốc",
            "Trình bày quan hệ nguyên nhân – kết quả hoặc căn cứ – kết luận",
            "Số liệu đầy đủ đơn vị, khớp văn bản gốc",
            "Không phóng đại hay khái quát quá mức",
        ],
    },
    "business_manager": {
        "name": "nhà quản lý doanh nghiệp",
        "reader": "Chủ doanh nghiệp hoặc nhà quản lý, quan tâm ảnh hưởng tới hoạt động kinh doanh.",
        "priorities": "tác động tới doanh nghiệp, chi phí, cơ hội, nghĩa vụ phải thực hiện, thời hạn",
        "voice": "thực tế, gọn, hướng hành động",
        "avoid": "chi tiết thủ tục không liên quan tới doanh nghiệp",
        "reading_level": None, "default_style": "journalism", "default_length": None, "max_sim_neutral": 0.8,
        "checklist": [
            "Nêu rõ điều gì ảnh hưởng tới doanh nghiệp (nếu văn bản gốc có)",
            "Nêu nghĩa vụ hoặc việc cần làm và thời hạn (nếu có)",
            "Bỏ qua chi tiết không liên quan tới người kinh doanh",
            "Không đưa lời khuyên đầu tư hay kinh doanh không có trong văn bản gốc",
        ],
    },
    "local_official": {
        "name": "cán bộ cơ sở",
        "reader": "Cán bộ cấp xã/phường cần triển khai hoặc phổ biến nội dung tới người dân.",
        "priorities": "việc cần triển khai, đối tượng áp dụng, các bước, thời hạn, đầu mối",
        "voice": "rõ ràng, mạch lạc, hướng dẫn được",
        "avoid": "lý luận dài dòng, thuật ngữ không cần thiết",
        "reading_level": "general", "default_style": "administrative", "default_length": None, "max_sim_neutral": 0.8,
        "checklist": [
            "Nêu rõ việc cần làm và đối tượng áp dụng (nếu văn bản gốc có; nếu không, nêu điều người dân cần biết)",
            "Có thời hạn hoặc đầu mối nếu văn bản gốc có",
            "Diễn đạt đủ rõ để phổ biến lại cho người dân",
        ],
    },
    "journalist": {
        "name": "biên tập viên báo chí",
        "reader": "Phóng viên, biên tập viên cần nắm nhanh tin để viết bài.",
        "priorities": "ai – làm gì – khi nào – ở đâu – vì sao; điểm mới nhất; trích dẫn nguồn trong văn bản",
        "voice": "khách quan, kim tự tháp ngược",
        "avoid": "bình luận, suy đoán",
        "reading_level": None, "default_style": "journalism", "default_length": None, "max_sim_neutral": 0.9,
        "checklist": [
            "Câu đầu nêu sự kiện chính: ai, làm gì (thời gian, địa điểm nếu văn bản gốc có)",
            "Thông tin quan trọng trước, chi tiết sau",
            "Khách quan, không bình luận",
        ],
    },
    "general_public": {
        "name": "người dân phổ thông",
        "reader": "Người dân bình thường, không có chuyên môn.",
        "priorities": "chuyện gì xảy ra, ảnh hưởng tới đời sống người dân, người dân cần làm gì",
        "voice": "dễ hiểu, gần gũi, câu vừa phải",
        "avoid": "thuật ngữ không giải thích, viết tắt không giải thích",
        "reading_level": "general", "default_style": "daily", "default_length": None, "max_sim_neutral": 0.75,
        "checklist": [
            "Thuật ngữ và chữ viết tắt (nếu có) đều được giải thích hoặc thay bằng từ dễ hiểu",
            "Nêu rõ ảnh hưởng tới người dân (nếu văn bản gốc có)",
            "Câu văn dễ hiểu với người không có chuyên môn",
        ],
    },
    "elderly": {
        "name": "người cao tuổi",
        "reader": "Người cao tuổi, đọc chậm, không quen từ mượn tiếng nước ngoài và cách nói mạng.",
        "priorities": "ý chính, điều liên quan tới sức khoẻ, quyền lợi, thủ tục",
        "voice": "lễ độ, rõ ràng, câu ngắn",
        "avoid": "từ tiếng Anh, tiếng lóng, viết tắt, câu dài",
        "reading_level": "secondary", "default_style": "daily", "default_length": None, "max_sim_neutral": 0.75,
        "checklist": [
            "Không dùng từ tiếng Anh, tiếng lóng khi có từ tiếng Việt tương đương; tên riêng, chữ viết tắt phải giữ thì được giải thích",
            "Câu ngắn, mỗi câu một ý",
            "Giọng văn lễ độ, tôn trọng",
        ],
    },
    "secondary_student": {
        "name": "học sinh THCS/THPT",
        "reader": "Học sinh trung học, đọc để hiểu sự việc và ý nghĩa.",
        "priorities": "sự việc chính, nguyên nhân, ý nghĩa; liên hệ kiến thức phổ thông",
        "voice": "rõ ràng, sinh động vừa phải",
        "avoid": "thuật ngữ chuyên sâu không giải thích",
        "reading_level": "teen", "default_style": "daily", "default_length": None, "max_sim_neutral": 0.75,
        "checklist": [
            "Thuật ngữ chuyên sâu được giải thích ngắn gọn",
            "Nêu được sự việc chính và vì sao nó quan trọng",
            "Không có chi tiết không phù hợp lứa tuổi",
        ],
    },
    "primary_student": {
        "name": "học sinh tiểu học",
        "reader": "Học sinh tiểu học (6–11 tuổi).",
        "priorities": "chuyện gì đã xảy ra, vì sao quan trọng, bài học hoặc điều cần nhớ (nếu có)",
        "voice": "thân thiện, rất đơn giản, câu ngắn, có thể dùng ví dụ gần gũi",
        "avoid": "thuật ngữ, số liệu dày đặc, chữ viết tắt, chi tiết bạo lực hoặc gây sợ hãi",
        "reading_level": "primary", "default_style": "daily", "default_length": "4-8 câu", "max_sim_neutral": 0.6,
        "checklist": [
            "Không còn thuật ngữ hay chữ viết tắt nào chưa được giải thích bằng lời đơn giản",
            "Câu ngắn, từ ngữ quen thuộc với trẻ tiểu học",
            "Không có chi tiết bạo lực, đáng sợ hoặc không phù hợp trẻ em",
            "Đơn giản hoá nhưng không làm sai nội dung",
        ],
    },
    "youth": {
        "name": "người trẻ (giọng văn trẻ trung)",
        "reader": "Người trẻ 18–25 tuổi đọc trên mạng xã hội.",
        "priorities": "điểm đáng chú ý nhất, liên quan tới người trẻ ra sao",
        "voice": "trẻ trung, gần gũi, nhịp nhanh; có thể dùng tối đa 2 emoji; từ ngữ trẻ nhưng lịch sự",
        "avoid": "tiếng lóng thô tục, chế giễu, làm nhẹ vấn đề nghiêm trọng, giật tít sai sự thật",
        "reading_level": "general", "default_style": "daily", "default_length": None, "max_sim_neutral": 0.6,
        "checklist": [
            "Giọng văn trẻ trung, tự nhiên, không gượng ép",
            "Không có từ thô tục hay chế giễu; không làm nhẹ vấn đề nghiêm trọng",
            "Không giật tít hay phóng đại sai sự thật",
            "Tối đa 2 emoji",
        ],
    },
}
PERSONA_KEYS = list(PERSONAS)

# ngưỡng độ khó đọc theo mức: độ dài câu TB (âm tiết), tỉ lệ câu > 25 âm tiết, tỉ lệ viết tắt, mật độ số, tỉ lệ từ khó
# Ngưỡng theo âm tiết, đã hiệu chỉnh cho câu tiếng Việt (câu báo chí thường 25-35 âm tiết): độ dài câu TB, tỉ lệ câu
# dài hơn long_len, tỉ lệ viết tắt, mật độ số, tỉ lệ từ khó (cần --vocab). Ghi đè bằng biến môi trường
# PERSONA_READABILITY='{"general": {"avg_sent": 34}}' khi cần thử ngưỡng khác.
READABILITY_TARGETS = {
    "primary": {"avg_sent": 18, "long_len": 25, "long_ratio": 0.2, "acronym_ratio": 0.01, "number_density": 0.06,
                "hard_ratio": 0.10},
    "secondary": {"avg_sent": 26, "long_len": 34, "long_ratio": 0.3, "acronym_ratio": 0.02, "number_density": 0.08,
                  "hard_ratio": 0.20},
    # học sinh THCS/THPT đọc được câu báo chí ngắn; khó hơn ở thuật ngữ (checklist) chứ không ở độ dài câu
    "teen": {"avg_sent": 30, "long_len": 40, "long_ratio": 0.3, "acronym_ratio": 0.02, "number_density": 0.08,
             "hard_ratio": 0.25},
    "general": {"avg_sent": 32, "long_len": 42, "long_ratio": 0.30, "acronym_ratio": 0.05, "number_density": 0.12,
                "hard_ratio": None},
}
if os.getenv("PERSONA_READABILITY"):
    for _lv, _v in json.loads(os.environ["PERSONA_READABILITY"]).items():
        READABILITY_TARGETS.setdefault(_lv, {}).update(_v)

_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")
_DASHES.update(dict.fromkeys(map(ord, "\u00a0\u202f\u2009\u200b"), " "))
# bỏ dấu kiểu cũ <-> kiểu mới (Uỷ/Ủy, hoà/hòa): đưa về một dạng trước khi so khớp tên riêng
_TONE = {"òa": "oà", "óa": "oá", "ỏa": "oả", "õa": "oã", "ọa": "oạ", "òe": "oè", "óe": "oé", "ỏe": "oẻ", "õe": "oẽ",
         "ọe": "oẹ", "ùy": "uỳ", "úy": "uý", "ủy": "uỷ", "ũy": "uỹ", "ụy": "uỵ"}
_TONE_RE = re.compile("|".join(_TONE), re.I)


def tone_fold(s: str) -> str:
    return _TONE_RE.sub(lambda m: _TONE[m.group(0).lower()], (s or "").lower())


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "").translate(_DASHES)


def load_vocab(path: str | None) -> set[str] | None:
    """Danh sách từ thông dụng (mỗi dòng một từ, có thể nhiều âm tiết). Không có -> bỏ qua chỉ số 'từ khó'."""
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return {" ".join(tokens(line)) for line in f if line.strip()}


def readability(text: str, vocab: set[str] | None = None) -> dict:
    text = _nfc(text)
    sents = split_sentences(text) or [text]
    lens = [count_units(s, "word") for s in sents]
    words = [w for w in (text or "").split() if re.search(r"\w", w)]
    n = max(1, len(words))
    acr = sum(bool(re.fullmatch(r"[A-ZĐ]{2,}[\w.]*", w.strip(".,;:!?()\"“”"))) for w in words)
    nums = sum(bool(re.search(r"\d", w)) for w in words)
    out = {"avg_sent": sum(lens) / len(lens), "lens": lens,
           "acronym_ratio": acr / n, "number_density": nums / n, "hard_ratio": None}
    if vocab:
        syl = tokens(text)
        covered, i = [False] * len(syl), 0
        while i < len(syl):
            for L in (3, 2, 1):
                if " ".join(syl[i:i + L]) in vocab:
                    covered[i:i + L] = [True] * L
                    i += L
                    break
            else:
                i += 1
        out["hard_ratio"] = 1 - sum(covered) / max(1, len(syl))
    return out


def readability_hint(level: str | None) -> str:
    """Ràng buộc độ dài câu đưa thẳng vào prompt teacher (cùng ngưỡng với bộ lọc), rỗng nếu persona không có mức đọc."""
    t = READABILITY_TARGETS.get(level or "")
    if not t:
        return ""
    s = (f"Độ dễ đọc: câu trung bình không quá {t['avg_sent']} âm tiết (tiếng), hạn chế câu dài hơn {t['long_len']} "
         f"âm tiết; tách câu dài thành nhiều câu ngắn, mỗi câu một ý.")
    if t.get("acronym_ratio", 1) <= 0.02:
        s += " Viết đầy đủ thay cho chữ viết tắt (vd 'Ủy ban nhân dân' thay cho 'UBND')."
    if t.get("number_density", 1) <= 0.05:
        s += " Chỉ giữ số liệu thật cần thiết."
    return s + "\n"


def guess_match(g: dict | None, target: str, topk: int = 2) -> float:
    """Judge đoán persona: 1.0 nếu lựa chọn thứ nhất đúng, 0.5 nếu đúng ở lựa chọn thứ hai (khi topk >= 2), 0 nếu sai."""
    g = g or {}
    if str(g.get("persona", "")) == target:
        return 1.0
    return 0.5 if topk >= 2 and str(g.get("persona_2", "")) == target else 0.0


def readability_ok(metrics: dict, level: str | None) -> tuple[bool, list[str]]:
    tgt = READABILITY_TARGETS.get(level or "")
    if not tgt:
        return True, []
    m = dict(metrics)
    lens = m.pop("lens", None)
    if lens is not None:
        m["long_ratio"] = sum(x > tgt.get("long_len", 25) for x in lens) / max(1, len(lens))
    fails = [f"{k}={m[k]:.2f}>{v}" for k, v in tgt.items()
             if k != "long_len" and v is not None and m.get(k) is not None and m[k] > v]
    return not fails, fails


# ---------------------------------------------------------------- khoá nội dung
_NUM = re.compile(r"\d+(?:[.,/:-]\d+)*")
_CAP = re.compile(r"(?:[" + VN_UPPER + r"]\w*)(?:\s+[" + VN_UPPER + r"]\w*)+")  # >= 2 âm tiết viết hoa liên tiếp
_ACR = re.compile(r"\b[A-ZĐ]{2,}(?:[.-][A-ZĐ0-9]+)*\b")


# số thứ tự liệt kê: đầu dòng "1.", "2)", "(3)", "- 4." hoặc "Bước 2", "thứ 3" -> không phải số liệu cần có nguồn
_LIST_MARK = re.compile(r"^\s*(?:[-*•]\s*)?\(?\d{1,2}[.)]\s+|\b(?:[Bb]ước|[Tt]hứ|[Mm]ục|[Ýý])\s+\d{1,2}\b")


# viết tắt hay gặp ở đầu ra teacher (ngoài bảng _ACRONYMS của structured.py): mã -> các dạng đầy đủ chấp nhận
_EXTRA_ACR = {"STK": ("số tài khoản", "tài khoản"), "TV": ("ti vi", "tivi", "truyền hình"), "GD": ("giáo dục",),
              "ĐT": ("đào tạo",), "GD&ĐT": ("giáo dục và đào tạo",), "GD-ĐT": ("giáo dục và đào tạo",),
              "SĐT": ("số điện thoại", "điện thoại"), "ĐT DĐ": ("điện thoại",), "TAND": ("tòa án nhân dân", "toà án nhân dân"),
              "VKSND": ("viện kiểm sát nhân dân",), "CA": ("công an",), "HS": ("học sinh",), "SV": ("sinh viên",),
              "GV": ("giáo viên",), "NLĐ": ("người lao động",), "ĐH": ("đại học",), "BV": ("bệnh viện",), "TMCP": ("thương mại cổ phần",),
              "XNK": ("xuất nhập khẩu",), "SX": ("sản xuất",), "KD": ("kinh doanh",), "UBND": ("ủy ban nhân dân",),
              "HN": ("hà nội",), "HCM": ("hồ chí minh",), "TP.HCM": ("hồ chí minh",), "TPHCM": ("hồ chí minh",),
              "CRM": ("quản lý quan hệ khách hàng", "khách hàng"), "HD": ("hướng dẫn", "độ nét cao")}


# tên gọi khác: bản tóm tắt dùng khoá, văn bản gốc có một trong các dạng ở giá trị
_ALIASES = {"sài gòn": ("hồ chí minh", "tp.hcm", "tphcm"), "hồ chí minh": ("sài gòn", "tp.hcm", "tphcm", "hcm"),
            "hà nội": ("thủ đô", "tp.hn")}


def _vi_float(x: str) -> float:
    """'7,9' -> 7.9 (dấu phẩy thập phân); '1.200' -> 1200 (dấu chấm hàng nghìn); '2.5' -> 2.5."""
    if "," in x:
        return float(x.replace(".", "").replace(",", "."))
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", x):
        return float(x.replace(".", ""))
    return float(x)


def _strip0(x: str) -> str:
    """'08/2024' -> '8/2024', '01.7' -> '1.7': bỏ số 0 đầu ở từng thành phần của số ghép."""
    return re.sub(r"(?<!\d)0+(?=\d)", "", x)


def _norm_num(x: str) -> str:
    return re.sub(r"[.,]", "", x)


def locked_items(text: str) -> dict[str, list[str]]:
    text = _nfc(text)
    return {"numbers": sorted(set(_NUM.findall(text))), "names": sorted(set(_CAP.findall(text))),
            "acronyms": sorted(set(_ACR.findall(text)))}


def unsupported_items(summary: str, source: str) -> list[str]:
    """Số liệu/tên riêng/viết tắt trong bản tóm tắt nhưng không có trong văn bản gốc. Coi là có nguồn: số viết khác
    dấu phân cách / số 0 đầu ('08' = '8') / bằng chữ, ngày tháng viết kiểu khác ('15/11' = 'ngày 15 tháng 11'),
    viết tắt thông dụng có dạng đầy đủ trong văn bản, tên riêng khác kiểu bỏ dấu (Uỷ/Ủy), gạch nối Unicode."""
    try:
        from .structured import _ACRONYMS, _acceptable, _num_forms
    except ImportError:
        from summ_agent.structured import _ACRONYMS, _acceptable, _num_forms
    src = re.sub(r"\s+", " ", _nfc(source))
    src_low, src_fold = src.lower(), tone_fold(src)
    nums = _num_forms(src)
    src_nums = {_norm_num(x) for x in _NUM.findall(src)}
    src_nums |= {_strip0(x) for x in _NUM.findall(src)}
    # bỏ ** của Markdown trước khi gỡ số thứ tự: "**1. THÔNG TIN VĂN BẢN**" không phải số liệu cần có nguồn
    summary = "\n".join(_LIST_MARK.sub("", ln.replace("**", "")) for ln in _nfc(summary).splitlines())
    items = locked_items(summary)
    bad = [x for x in items["numbers"] if _norm_num(x) not in src_nums and _strip0(x) not in src_nums]
    bad += [x for x in items["acronyms"] if x not in src]
    for name in items["names"]:
        if name.lower() in src_low or tone_fold(name) in src_fold:
            continue
        parts = name.split()
        # bỏ qua trường hợp chỉ là từ đầu câu viết hoa ghép với tên riêng có thật (vd "Hôm nay Hà Nội")
        if len(parts) > 2 and tone_fold(" ".join(parts[1:])) in src_fold:
            continue
        if len(parts) == 2 and any(tone_fold(w) in src_fold.split() for w in parts[1:]) and \
                re.search(r"(?:^|[.!?:]\s+|\n)" + re.escape(name), _nfc(summary)):
            continue  # "Theo Sở", "Tại Huế": từ đầu câu + một tên có trong văn bản
        bad.append(name)
    src_acr = set(_ACR.findall(src))
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*(nghìn|ngàn|triệu|tỷ|tỉ)\b", src_low):  # "8 nghìn" <-> "8.000"
        v = _vi_float(m.group(1))
        mult = {"nghìn": 1e3, "ngàn": 1e3, "triệu": 1e6, "tỷ": 1e9, "tỉ": 1e9}[m.group(2)]
        for unit in (1, 1e3, 1e6, 1e9):  # vd "7,9 nghìn tỷ" -> 7.900 (tỷ) hoặc 7.900.000.000.000
            val = v * mult / unit
            if val >= 1 and abs(val - round(val)) < 1e-6:
                nums.add(str(int(round(val))))
                src_nums.add(str(int(round(val))))

    digit_runs = {re.sub(r"\D", "", m.group(0)) for m in re.finditer(r"\d[\d .\-]{5,}\d", src)}  # số điện thoại, tài khoản

    # tên đầy đủ trong bản tóm tắt <-> chữ viết tắt trong văn bản gốc ("Hồ Chí Minh" <-> "TP.HCM")
    src_tokens = set(re.findall(r"[A-ZĐ][A-ZĐa-z.&-]*[A-ZĐ]", src)) | src_acr
    expansions = [tone_fold(e) for a_ in src_tokens for e in
                  ([_ACRONYMS[a_.upper()]] if a_.upper() in _ACRONYMS else []) + list(_EXTRA_ACR.get(a_, ()))]
    for key, al in _ALIASES.items():
        if any(tone_fold(x_) in src_fold for x_ in al):
            expansions.append(key)

    def ok(x: str) -> bool:
        x = str(x)
        if x == "0" or _acceptable(x, src, src_low, nums):
            return True
        xf = tone_fold(x)
        if not any(c.isdigit() for c in x) and any(xf in e or (len(e) > 3 and e in xf) for e in expansions):
            return True
        d_only = re.sub(r"\D", "", x)
        if len(d_only) >= 7 and any(d_only in r for r in digit_runs):  # "0977-163-910" <-> "0977.163.910"
            return True
        if x.isdigit() and len(x) >= 3 and any(x in r for r in digit_runs):  # "0977 149 163" <-> "0977.149.163"
            return True
        acr = list(_EXTRA_ACR.get(x) or _EXTRA_ACR.get(x.replace("-", "&")) or ())
        if _ACRONYMS.get(x.upper()):
            acr.append(_ACRONYMS[x.upper()])
        if acr and any(tone_fold(e) in src_fold for e in acr):
            return True
        if re.fullmatch(r"[A-ZĐ]{2,}(?:[-&][A-ZĐ]{2,})+", x):  # "SX-XNK": từng phần đều có nguồn
            return all(ok(q) or q in src for q in re.split(r"[-&]", x))
        if " " in x and all(w[0].islower() or w in src or
                            any(e in src_low for e in _EXTRA_ACR.get(w, ())) for w in x.split()):
            return True  # "Sở GD" -> "Sở" có trong văn bản, "GD" = "giáo dục"
        if re.fullmatch(r"\d+(?:[.,/]\d+)*(?:-\d+(?:[.,/]\d+)*)+", x):  # khoảng: "8-12/1/2025", "2023-2025", "600-700"
            parts = x.split("-")
            tail = re.search(r"(/\d+(?:/\d+)?)$", parts[-1])
            return all(_acceptable(q, src, src_low, nums) or _strip0(q) in src_nums or
                       (tail and _acceptable(q + tail.group(1), src, src_low, nums)) for q in parts if q)
        words = x.split()
        if len(words) >= 2 and not any(c.isdigit() for c in x):  # "Viện Kiểm" <-> "VKSND" trong văn bản gốc
            ini = "".join(w[0] for w in words).upper()
            return any(a.upper().startswith(ini) for a in src_acr)
        return False

    return [x for x in bad if not ok(x)]


def fact_supported(fact: str, cited_texts: list[str], min_precision: float = 0.5) -> bool:
    f = tokens(fact)
    if not f:
        return False
    src = set(t for c in cited_texts for t in tokens(c))
    return sum(t in src for t in f) / len(f) >= min_precision


def persona_card(key: str) -> str:
    p = PERSONAS[key]
    return (f"Người đọc: {p['reader']}\nƯu tiên: {p['priorities']}\nGiọng văn: {p['voice']}\nTránh: {p['avoid']}")


def persona_catalog_text() -> str:
    return "\n".join(f"- {k}: {v['name']} — {v['reader']}" for k, v in PERSONAS.items())


# ---------------------------------------------------------------- prompt judge dùng chung (sinh dữ liệu + reward RL)
GUESS_TMPL = """Bản tóm tắt dưới đây được viết cho NGƯỜI ĐỌC nào phù hợp nhất? Chọn mã phù hợp nhất và mã phù hợp thứ hai
trong danh sách (hai mã khác nhau).
{catalog}

BẢN TÓM TẮT:
{summary}

Chỉ trả về JSON: {{"persona": "<mã phù hợp nhất>", "persona_2": "<mã phù hợp thứ hai>"}}"""

CHECK_TMPL = """Bạn là giám khảo. Kiểm tra bản tóm tắt viết cho người đọc sau.
{card}

VĂN BẢN GỐC:
{source}

BẢN TÓM TẮT:
{summary}

Với từng yêu cầu, trả lời true (đạt), false (không đạt) hoặc null (không áp dụng: yêu cầu ghi "nếu văn bản gốc có"
mà văn bản gốc không có nội dung đó). Lời giải thích ngắn cho thuật ngữ, chữ viết tắt không tính là ý ngoài văn bản.
{checklist}
Chấm thêm faithfulness 1–5 (5 = mọi thông tin đúng với văn bản gốc) và liệt kê các ý không có trong văn bản gốc.
Chỉ trả về JSON: {{"checklist": [true, false, null, ...], "faithfulness": x, "unsupported": ["..."]}}"""


def checklist_score(items, n: int) -> tuple[float, list]:
    """Điểm checklist trên các yêu cầu ÁP DỤNG ĐƯỢC (null = không áp dụng, bỏ khỏi mẫu số); thiếu kết quả -> 0."""
    items = list(items or [])[:n]
    if not items:
        return 0.0, []
    vals = [None if x is None or str(x).lower() in ("null", "none", "n/a") else bool(x) for x in items]
    app = [v for v in vals if v is not None]
    return (sum(app) / len(app) if app else 1.0), vals


def numbered(items) -> str:
    return "\n".join(f"{i + 1}. {x}" for i, x in enumerate(items))


def canon_persona(text: str):
    """Nhận mã persona từ dòng 'Người đọc: ...' (chấp nhận mã hoặc tên tiếng Việt)."""
    t = (text or "").lower()
    for k in sorted(PERSONAS, key=len, reverse=True):
        if k in t:
            return k
    for k, v in sorted(PERSONAS.items(), key=lambda kv: -len(kv[1]["name"])):
        if v["name"].lower() in t:
            return k
    return None


def readability_score(metrics: dict, level: str | None):
    """1.0 nếu đạt mọi ngưỡng của mức đọc; mỗi ngưỡng trượt trừ 0.25. None nếu persona không có mức đọc."""
    if level not in READABILITY_TARGETS:
        return None
    ok, fails = readability_ok(metrics, level)
    return max(0.0, 1.0 - 0.25 * len(fails))
