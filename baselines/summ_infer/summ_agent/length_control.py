"""Điều khiển độ dài bản tóm tắt theo số từ hoặc số câu.

Spec độ dài (dict):
  {"unit": "word" | "sentence", "min": int, "max": int, "kind": "exact|approx|range|max|min"}

- parse_length_request(text): hiểu yêu cầu tự do của người dùng ("3 đến 5 câu", "khoảng 80 từ",
  "không quá 100 chữ", "ba câu", "tối đa 4 câu"...). Dùng được cho API /summarize.
- render_spec(spec, rng): sinh cách diễn đạt tự nhiên (nhiều biến thể) để đưa vào prompt huấn luyện.
- sample_spec(ref, rng, free): sinh spec cho 1 mẫu, hoặc khớp với bản tham chiếu (free=False), hoặc tự do.
- compliance(answer, spec): điểm tuân thủ 0..1.

Quy ước đếm: "từ" = âm tiết/cụm cách nhau bởi khoảng trắng (như cách Word đếm), bỏ ký hiệu đứng riêng;
"câu" = câu theo bộ tách câu tiếng Việt (mỗi dòng gạch đầu dòng cũng tính là 1 câu).
"""
import math
import random
import re

try:
    from .textutils import split_sentences
except ImportError:
    from summ_agent.textutils import split_sentences

_NUM_WORDS = {"một": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8,
              "chín": 9, "mười": 10}
_NW = "|".join(sorted(_NUM_WORDS, key=len, reverse=True))
_NUM = rf"(?:\d+|{_NW})"
_UNIT = r"(câu|từ|chữ)"
_SPAN = re.compile(rf"(?:({_NUM})\s*(?:-|đến|tới|hoặc)\s*)?({_NUM})\s*{_UNIT}(?!\w)")

_MAX_Q = ["không vượt quá", "không quá", "tối đa", "nhiều nhất", "ít hơn", "dưới", "gói gọn trong"]
_MIN_Q = ["không dưới", "không ít hơn", "ít nhất", "tối thiểu", "nhiều hơn", "trên"]
_APPROX_Q = ["khoảng", "tầm", "chừng", "xấp xỉ", "cỡ", "gần", "độ"]

WORD_TOL = 0.15  # "khoảng N từ" -> [0.85N, 1.15N]


def _num(x: str) -> int:
    return int(x) if x.isdigit() else _NUM_WORDS[x]


def _unit(u: str) -> str:
    return "sentence" if u == "câu" else "word"


def make_spec(unit, kind, a, b=None) -> dict:
    """Chuẩn hoá thành khoảng [min, max]."""
    if kind == "range":
        lo, hi = sorted((a, b))
    elif kind == "exact":
        lo = hi = a
        if unit == "word":  # "100 từ" gần như không ai đòi chính xác tuyệt đối
            kind = "approx"
    if kind == "approx":
        lo, hi = (max(1, a - 1), a + 1) if unit == "sentence" else (
            max(1, math.floor(a * (1 - WORD_TOL))), math.ceil(a * (1 + WORD_TOL)))
    elif kind == "max":
        lo, hi = (1, a) if unit == "sentence" else (max(1, round(a * 0.5)), a)
    elif kind == "min":
        lo, hi = (a, a * 2) if unit == "sentence" else (a, round(a * 1.6))
    return {"unit": unit, "min": int(lo), "max": int(hi), "kind": kind, "value": a if kind != "range" else None}


def parse_length_request(text: str):
    """Trả về spec hoặc None nếu không có yêu cầu độ dài."""
    t = (text or "").lower().replace("–", "-").replace("—", "-")
    t = re.sub(r"\s+", " ", t)
    m = _SPAN.search(t)
    if not m:
        return None
    a_str, b_str, u = m.groups()
    unit = _unit(u)
    if a_str:  # "3 đến 5 câu"
        return make_spec(unit, "range", _num(a_str), _num(b_str))
    n = _num(b_str)
    before = t[max(0, m.start() - 25):m.start()]
    for qs, kind in ((_MIN_Q, "min"), (_MAX_Q, "max"), (_APPROX_Q, "approx")):  # _MIN_Q trước để "không dưới" thắng "dưới"
        if any(re.search(rf"(?<!\w){re.escape(q)}\s*$", before) for q in qs):
            return make_spec(unit, kind, n)
    return make_spec(unit, "exact", n)


_TEMPLATES = {
    ("sentence", "exact"): ["đúng {a} câu", "gồm {a} câu", "trong {a} câu"],
    ("sentence", "approx"): ["khoảng {a} câu", "tầm {a} câu"],
    ("sentence", "range"): ["từ {a} đến {b} câu", "khoảng {a}-{b} câu", "trong {a} đến {b} câu"],
    ("sentence", "max"): ["không quá {a} câu", "tối đa {a} câu"],
    ("sentence", "min"): ["ít nhất {a} câu"],
    ("word", "approx"): ["khoảng {a} từ", "tầm {a} từ", "chừng {a} chữ"],
    ("word", "range"): ["từ {a} đến {b} từ", "trong khoảng {a}-{b} từ", "khoảng {a} đến {b} chữ"],
    ("word", "max"): ["không quá {a} từ", "tối đa {a} từ", "dưới {a} chữ"],
    ("word", "min"): ["ít nhất {a} từ"],
}


def render_spec(spec: dict, rng: random.Random | None = None) -> str:
    rng = rng or random.Random(0)
    k = (spec["unit"], spec["kind"])
    if spec["kind"] == "range":
        a, b = spec["min"], spec["max"]
    else:
        a, b = spec["value"], None
    return rng.choice(_TEMPLATES[k]).format(a=a, b=b)


def canonical(spec) -> str:
    """Cách viết chuẩn dùng trong dòng 'Độ dài:' của think."""
    if not spec:
        return "không yêu cầu"
    u = "câu" if spec["unit"] == "sentence" else "từ"
    return f"{spec['min']} câu" if spec["min"] == spec["max"] else f"{spec['min']}-{spec['max']} {u}"


def same_spec(a, b) -> bool:
    if not a or not b:
        return not a and not b
    return a["unit"] == b["unit"] and a["min"] == b["min"] and a["max"] == b["max"]


def count_units(text: str, unit: str) -> int:
    if unit == "sentence":
        return len(split_sentences(text))
    return sum(1 for w in (text or "").split() if re.search(r"\w", w))


def compliance(answer: str, spec: dict) -> float:
    n = count_units(answer, spec["unit"])
    lo, hi = spec["min"], spec["max"]
    if lo <= n <= hi:
        return 1.0
    if spec["unit"] == "sentence":
        return 0.5 ** (lo - n if n < lo else n - hi)  # lệch 1 câu -> 0.5
    d = (lo - n) / lo if n < lo else (n - hi) / hi
    return math.exp(-4.0 * d)  # lệch 10% -> 0.67


def relation(spec, ref: str) -> str:
    """Bản tham chiếu so với spec: fits | longer (tham chiếu dài hơn yêu cầu) | shorter."""
    if not spec:
        return "fits"
    n = count_units(ref, spec["unit"])
    return "fits" if spec["min"] <= n <= spec["max"] else ("longer" if n > spec["max"] else "shorter")


def sample_spec(ref: str, rng: random.Random, free: bool = False) -> dict:
    """free=False: spec mà bản tham chiếu thoả mãn (dùng được cho SFT). free=True: độ dài tuỳ ý (dạy điều khiển thật)."""
    for _ in range(20):
        spec = _sample_once(ref, rng, free)
        if free or relation(spec, ref) == "fits":
            return spec
    S, W = count_units(ref, "sentence"), count_units(ref, "word")  # dự phòng: khoảng bao quanh độ dài thật
    return make_spec("sentence", "range", max(1, S - 1), S + 1) if S <= 10 else make_spec(
        "word", "range", max(1, W // 10 * 10), (W + 19) // 10 * 10)


def _sample_once(ref, rng, free):
    S, W = count_units(ref, "sentence"), count_units(ref, "word")
    use_sent = rng.random() < 0.5 and (free or 1 <= S <= 10)
    if use_sent:
        if free:
            S = rng.randint(2, 8)
        kind = rng.choice(["exact", "range", "range", "max"])
        if kind == "exact":
            return make_spec("sentence", "exact", S)
        if kind == "range":
            lo = max(1, S - rng.randint(0, 2))
            return make_spec("sentence", "range", lo, max(lo + 1, S + rng.randint(0, 2)))
        return make_spec("sentence", "max", S + rng.randint(0, 2))
    if free:
        W = rng.randint(4, 25) * 10
    kind = rng.choice(["approx", "range", "range", "max"])
    if kind == "approx":
        return make_spec("word", "approx", max(10, round(W / 10) * 10))  # làm tròn chục, vẫn trong ±15% nếu W>=40
    if kind == "range":
        lo = max(10, (W - rng.randint(5, 30)) // 10 * 10)
        return make_spec("word", "range", lo, (W + rng.randint(5, 30) + 9) // 10 * 10)
    return make_spec("word", "max", (W + rng.randint(1, 30) + 9) // 10 * 10)
