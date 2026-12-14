"""Persona người đọc cho tóm tắt: danh mục, checklist, đo độ khó đọc, kiểm tra khoá nội dung.

Persona = NGƯỜI ĐỌC bản tóm tắt (không phải nhân vật model nhập vai). Persona ảnh hưởng cả nội dung được chọn
lẫn cách viết. Danh mục dưới đây là bản khởi đầu: chỉnh hồ sơ/checklist cho đúng nhu cầu sản phẩm.
"""
from __future__ import annotations

import re
import unicodedata

try:
    from .length_control import count_units
    from .textutils import VN_UPPER, split_sentences, tokens
except ImportError:
    from summ_agent.length_control import count_units
    from summ_agent.textutils import VN_UPPER, split_sentences, tokens

# reading_level: None | primary | secondary | general | expert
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
        "reading_level": "general", "default_style": "journalism", "default_length": None, "max_sim_neutral": 0.8,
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
            "Nêu rõ việc cần làm và đối tượng áp dụng",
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
        "reading_level": "general", "default_style": "journalism", "default_length": None, "max_sim_neutral": 0.9,
        "checklist": [
            "Câu đầu nêu sự kiện chính với đủ ai/cái gì/khi nào",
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
            "Không dùng từ tiếng Anh, tiếng lóng, chữ viết tắt không giải thích",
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
        "reading_level": "secondary", "default_style": "daily", "default_length": None, "max_sim_neutral": 0.75,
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
        "reading_level": "primary", "default_style": "daily", "default_length": "3-6 câu", "max_sim_neutral": 0.6,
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
READABILITY_TARGETS = {
    "primary": {"avg_sent": 16, "long_ratio": 0.0, "acronym_ratio": 0.0, "number_density": 0.04, "hard_ratio": 0.10},
    "secondary": {"avg_sent": 22, "long_ratio": 0.2, "acronym_ratio": 0.01, "number_density": 0.06, "hard_ratio": 0.20},
    "general": {"avg_sent": 28, "long_ratio": 0.4, "acronym_ratio": 0.03, "number_density": 0.10, "hard_ratio": None},
}


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


def load_vocab(path: str | None) -> set[str] | None:
    """Danh sách từ thông dụng (mỗi dòng một từ, có thể nhiều âm tiết). Không có -> bỏ qua chỉ số 'từ khó'."""
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return {" ".join(tokens(line)) for line in f if line.strip()}


def readability(text: str, vocab: set[str] | None = None) -> dict:
    sents = split_sentences(text) or [text]
    lens = [count_units(s, "word") for s in sents]
    words = [w for w in (text or "").split() if re.search(r"\w", w)]
    n = max(1, len(words))
    acr = sum(bool(re.fullmatch(r"[A-ZĐ]{2,}[\w.]*", w.strip(".,;:!?()\"“”"))) for w in words)
    nums = sum(bool(re.search(r"\d", w)) for w in words)
    out = {"avg_sent": sum(lens) / len(lens), "long_ratio": sum(x > 25 for x in lens) / len(lens),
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


def readability_ok(metrics: dict, level: str | None) -> tuple[bool, list[str]]:
    tgt = READABILITY_TARGETS.get(level or "")
    if not tgt:
        return True, []
    fails = [f"{k}={metrics[k]:.2f}>{v}" for k, v in tgt.items()
             if v is not None and metrics.get(k) is not None and metrics[k] > v]
    return not fails, fails


# ---------------------------------------------------------------- khoá nội dung
_NUM = re.compile(r"\d+(?:[.,/:-]\d+)*")
_CAP = re.compile(r"(?:[" + VN_UPPER + r"]\w*)(?:\s+[" + VN_UPPER + r"]\w*)+")  # >= 2 âm tiết viết hoa liên tiếp
_ACR = re.compile(r"\b[A-ZĐ]{2,}(?:[.-][A-ZĐ0-9]+)*\b")


def _norm_num(x: str) -> str:
    return re.sub(r"[.,]", "", x)


def locked_items(text: str) -> dict[str, list[str]]:
    text = _nfc(text)
    return {"numbers": sorted(set(_NUM.findall(text))), "names": sorted(set(_CAP.findall(text))),
            "acronyms": sorted(set(_ACR.findall(text)))}


def unsupported_items(summary: str, source: str) -> list[str]:
    """Số liệu/tên riêng/viết tắt trong bản tóm tắt nhưng không có trong văn bản gốc."""
    src = _nfc(source)
    src_low = src.lower()
    src_nums = {_norm_num(x) for x in _NUM.findall(src)}
    items = locked_items(summary)
    bad = [x for x in items["numbers"] if _norm_num(x) not in src_nums]
    bad += [x for x in items["acronyms"] if x not in src]
    for name in items["names"]:
        if name.lower() in src_low:
            continue
        parts = name.split()
        # bỏ qua trường hợp chỉ là từ đầu câu viết hoa ghép với tên riêng có thật (vd "Hôm nay Hà Nội")
        if len(parts) > 2 and " ".join(parts[1:]).lower() in src_low:
            continue
        bad.append(name)
    return bad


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
GUESS_TMPL = """Bản tóm tắt dưới đây được viết cho NGƯỜI ĐỌC nào phù hợp nhất? Chọn đúng một mã trong danh sách.
{catalog}

BẢN TÓM TẮT:
{summary}

Chỉ trả về JSON: {{"persona": "<mã>"}}"""

CHECK_TMPL = """Bạn là giám khảo. Kiểm tra bản tóm tắt viết cho người đọc sau.
{card}

VĂN BẢN GỐC:
{source}

BẢN TÓM TẮT:
{summary}

Với từng yêu cầu, trả lời true (đạt) hoặc false (không đạt):
{checklist}
Chấm thêm faithfulness 1–5 (5 = mọi thông tin đúng với văn bản gốc) và liệt kê các ý không có trong văn bản gốc.
Chỉ trả về JSON: {{"checklist": [true, ...], "faithfulness": x, "unsupported": ["..."]}}"""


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
