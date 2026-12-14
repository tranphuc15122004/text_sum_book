"""Hai thủ thuật lúc suy diễn, không cần train lại:

1. Bám độ dài mục tiêu (length_target): yêu cầu "khoảng N từ" cho phép lệch ±15%, nên với bản tóm tắt dài (sách) một
   đầu ra "đạt" vẫn có thể lệch hàng chục âm tiết. Ở đây coi N là đích: nếu lệch quá dung sai, gọi lại model với yêu cầu
   độ dài HIỆU CHỈNH theo độ lệch đã thấy (model viết 650 khi được bảo 500 -> lần sau bảo ~385). Yêu cầu vẫn đúng dạng
   model đã học ("khoảng M từ"), nên không có prompt lạ. Giữ bản gần N nhất trong các bản đạt các tiêu chí khác.
   Tuỳ chọn trim: nếu bản tốt nhất vẫn dài quá, bỏ bớt câu cuối khi việc đó đưa độ dài gần N hơn.

2. MBR (minimum Bayes risk): sinh n bản (1 bản greedy + n-1 bản lấy mẫu), chọn bản có ROUGE-2 trung bình cao nhất so với
   các bản còn lại (bản "đồng thuận"). Thường tăng ROUGE so với greedy khi model đã tốt.
"""
from __future__ import annotations

from collections import Counter

from .length_control import count_units
from .textutils import split_sentences

DEFAULT_LENGTH_TARGET = {"enabled": False, "tol_abs": 15, "tol_rel": 0.03, "max_rounds": 3,
                         "min_ratio": 0.5, "max_ratio": 2.0, "trim": False}
DEFAULT_MBR = {"n": 8, "temperature": 0.7, "parallel": 8, "metric": "rouge2"}


def target_of(spec: dict | None) -> int | None:
    """Độ dài đích (âm tiết) của một yêu cầu theo từ: 'khoảng N từ' -> N; khoảng [a, b] -> giữa khoảng."""
    if not spec or spec.get("unit") != "word":
        return None
    if spec.get("kind") == "approx" and spec.get("value"):
        return int(spec["value"])
    return round((spec["min"] + spec["max"]) / 2)


def tolerance(target: int, cfg: dict) -> float:
    return max(cfg["tol_abs"], cfg["tol_rel"] * target)


def next_request(asked: int, target: int, got: int, cfg: dict) -> int:
    """Hiệu chỉnh tỉ lệ: model lệch theo hệ số got/asked -> lần sau xin target * asked/got (kẹp trong [min, max] ratio)."""
    if got <= 0:
        return asked
    r = min(cfg["max_ratio"], max(cfg["min_ratio"], asked / got))
    return max(1, round(target * r))


def trim_to(summary: str, target: int) -> str:
    """Bỏ câu cuối khi điều đó làm |độ dài - target| nhỏ đi (không bao giờ bỏ câu đầu)."""
    sents = split_sentences(summary)
    best, best_d = summary, abs(count_units(summary, "word") - target)
    while len(sents) > 1:
        sents = sents[:-1]
        cand = " ".join(sents)
        d = abs(count_units(cand, "word") - target)
        if d >= best_d:
            break
        best, best_d = cand, d
    return best


def _bigrams(text: str) -> Counter:
    w = text.lower().split()
    return Counter(zip(w, w[1:]))


def _unigrams(text: str) -> Counter:
    return Counter(text.lower().split())


def rouge_f(a: str, b: str, n: int = 2) -> float:
    x, y = (_bigrams(a), _bigrams(b)) if n == 2 else (_unigrams(a), _unigrams(b))
    if not x or not y:
        return 0.0
    ov = sum((x & y).values())
    if not ov:
        return 0.0
    p, r = ov / sum(x.values()), ov / sum(y.values())
    return 2 * p * r / (p + r)


def mbr_pick(summaries: list[str], metric: str = "rouge2") -> int:
    """Chỉ số bản có độ tương đồng trung bình cao nhất với các bản khác (rouge2 hoặc rouge1+2)."""
    if len(summaries) <= 1:
        return 0
    def sim(a, b):
        return rouge_f(a, b, 2) if metric == "rouge2" else (rouge_f(a, b, 1) + rouge_f(a, b, 2)) / 2
    scores = [sum(sim(s, t) for j, t in enumerate(summaries) if j != i) / (len(summaries) - 1)
              for i, s in enumerate(summaries)]
    return max(range(len(summaries)), key=lambda i: (scores[i], -i))  # hoà -> ưu tiên bản greedy (i = 0)
