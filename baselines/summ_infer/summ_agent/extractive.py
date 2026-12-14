"""Tóm tắt trích chọn: người dùng yêu cầu "đưa ra N câu quan trọng nhất".

Định dạng đầu ra (dùng chung khung think; gpt-oss: kế hoạch ở kênh analysis):
    <think>
    Số câu: 5                      (hoặc 3-5 câu / không yêu cầu)
    Câu trích: d0_s2, d0_s7, d1_s3  (các câu chọn, xếp theo mức quan trọng giảm dần)
    </think>
    [d0_s2] <nguyên văn câu>
    [d0_s7] <nguyên văn câu>
    ...                            (đầu ra theo THỨ TỰ TRONG VĂN BẢN để dễ đọc)

System prompt riêng cho nhiệm vụ này -> không ảnh hưởng dữ liệu/checkpoint tóm tắt viết lại đã có.
Không có nhãn xếp hạng: mức quan trọng của câu vàng lấy theo oracle tham lam (chọn dần câu làm tăng ROUGE
với bản tóm tắt abstractive nhiều nhất), nên "N câu quan trọng nhất" = N câu đầu theo oracle.
"""
from __future__ import annotations

import re

try:
    from .length_control import canonical, parse_length_request
    from .textutils import norm, rouge_l_f, tokens
except ImportError:
    from summ_agent.length_control import canonical, parse_length_request
    from summ_agent.textutils import norm, rouge_l_f, tokens

SYSTEM_PROMPT_EXTRACT = (
    "Bạn là trợ lý tóm tắt trích chọn văn bản tiếng Việt. Mỗi câu trong văn bản có mã dạng [d0_s3].\n"
    "Trước khi trả lời, hãy suy nghĩ trong <think> theo đúng thứ tự:\n"
    "1. Dòng 'Số câu: <số câu yêu cầu, ví dụ 5 hoặc 3-5 câu; ghi 'không yêu cầu' nếu không có>'.\n"
    "2. Dòng 'Câu trích: <mã các câu quan trọng nhất, xếp theo mức quan trọng giảm dần>'.\n"
    "Sau </think>, liệt kê NGUYÊN VĂN các câu đã chọn theo thứ tự xuất hiện trong văn bản, mỗi câu một dòng "
    "dạng '[mã] câu'. Không sửa, không rút gọn, không thêm câu nào không có trong văn bản."
)

_TEMPLATES_N = ["Trích ra {n} quan trọng nhất trong {kind} dưới đây.",
                "Hãy chọn {n} quan trọng nhất của {kind} sau.",
                "Đưa ra {n} thể hiện ý chính của {kind} dưới đây."]


def count_text(spec, rng=None) -> str:
    """'5 câu' / 'từ 3 đến 5 câu' / '3-5 câu' (dùng trong prompt; luôn kết thúc bằng 'câu')."""
    import random

    rng = rng or random.Random(0)
    if spec["min"] == spec["max"]:
        return f"{spec['min']} câu"
    return rng.choice([f"từ {spec['min']} đến {spec['max']} câu", f"{spec['min']}-{spec['max']} câu"])
_TEMPLATES_FREE = ["Trích ra các câu quan trọng nhất trong {kind} dưới đây.",
                   "Hãy chọn những câu thể hiện ý chính của {kind} sau."]


def render_docs(docs):
    parts = []
    for d in docs:
        head = f"### Văn bản {d['doc_id']}\n" if len(docs) > 1 else ""
        parts.append(head + "\n".join(f"[{s['id']}] {s['text']}" for s in d["sentences"]))
    return "\n\n".join(parts)


def build_extract_prompt(docs, count_text=None, domain=None, rng=None) -> list[dict]:
    import random

    rng = rng or random.Random(0)
    kind = "văn bản" if len(docs) == 1 else f"{len(docs)} văn bản"
    if count_text:
        task = rng.choice(_TEMPLATES_N).format(n=count_text, kind=kind)
    else:
        task = rng.choice(_TEMPLATES_FREE).format(kind=kind)
    if domain:
        task += f" (lĩnh vực: {domain})"
    return [{"role": "system", "content": SYSTEM_PROMPT_EXTRACT},
            {"role": "user", "content": f"{task}\n\n{render_docs(docs)}"}]


def oracle_rank(candidate_ids: list[str], text_of: dict, abstract: str) -> list[str]:
    """Xếp hạng câu theo oracle tham lam: mỗi bước chọn câu làm tăng độ trùng (ROUGE-2 + 0.5 ROUGE-1, F1) với bản
    abstractive nhiều nhất. Dùng đếm n-gram cộng dồn (O(độ dài)) thay cho LCS -> nhanh với văn bản / cụm nhiều câu."""
    from collections import Counter

    ref = tokens(abstract)
    r1, r2 = Counter(ref), Counter(zip(ref, ref[1:]))
    n_r1, n_r2 = max(1, len(ref)), max(1, len(ref) - 1)
    toks = {c: tokens(text_of[c]) for c in candidate_ids}
    grams = {c: (Counter(t), Counter(zip(t, t[1:]))) for c, t in toks.items()}

    def f1(hit, n_c, n_r):
        if not hit or not n_c:
            return 0.0
        p, r = hit / n_c, hit / n_r
        return 2 * p * r / (p + r)

    chosen, rest, cur = [], list(candidate_ids), 0.0
    c1, c2, len1, len2 = Counter(), Counter(), 0, 0
    while rest:
        best, gain, best_state = None, float("-inf"), None
        for c in rest:
            g1, g2 = grams[c]
            h1 = sum(min(c1[k] + v, r1[k]) for k, v in g1.items() if k in r1) + \
                sum(min(v, r1[k]) for k, v in c1.items() if k in r1 and k not in g1)
            h2 = sum(min(c2[k] + v, r2[k]) for k, v in g2.items() if k in r2) + \
                sum(min(v, r2[k]) for k, v in c2.items() if k in r2 and k not in g2)
            l1, l2 = len1 + len(toks[c]), len2 + max(0, len(toks[c]) - 1)
            sc = f1(h2, l2, n_r2) + 0.5 * f1(h1, l1, n_r1)
            if sc - cur > gain:
                best, gain, best_state = c, sc - cur, (l1, l2)
        chosen.append(best)
        rest.remove(best)
        g1, g2 = grams[best]
        c1.update(g1)
        c2.update(g2)
        len1, len2 = best_state
        cur += max(gain, 0.0)
    return chosen


def doc_order(ids: list[str]) -> list[str]:
    def key(i):
        d, s = re.match(r"d(\d+)_s(\d+)", i).groups()
        return int(d), int(s)

    return sorted(ids, key=key)


def make_target(gold_ranked: list[str], spec) -> list[str]:
    """Tập câu đích cho một yêu cầu: N câu đầu theo oracle (N = cận trên của yêu cầu, không vượt số câu vàng)."""
    if not spec:
        return list(gold_ranked)
    return list(gold_ranked[: max(1, min(spec["max"], len(gold_ranked)))])


def think_text(spec, ranked_ids):
    return f"Số câu: {canonical(spec)}\nCâu trích: {', '.join(ranked_ids)}"


def answer_text(ids, text_of):
    return "\n".join(f"[{i}] {text_of[i]}" for i in doc_order(ids))


_LINE = re.compile(r"^\s*[-*•]?\s*\[(d\d+_s\d+)\]\s*(.+?)\s*$")


def parse_extract_output(text: str) -> dict:
    try:
        from .harmony import harmony_to_think
    except ImportError:
        from summ_agent.harmony import harmony_to_think

    text = harmony_to_think(text or "")
    out = {"has_think": "</think>" in text, "count_plan": None, "has_count": False, "plan_ids": [], "lines": []}
    think, answer = (text.split("</think>", 1) + [""])[:2] if out["has_think"] else ("", text)
    think = think.split("<think>")[-1]
    mc = re.search(r"số câu\s*[:：]\s*([^\n]+)", think, re.I)
    if mc:
        out["has_count"] = True
        line = mc.group(1)
        if re.search(r"\d", line) and "không" not in line.lower():
            out["count_plan"] = parse_length_request(line if "câu" in line else f"{line} câu")
    me = re.search(r"câu trích\s*[:：]\s*([^\n]+)", think, re.I)
    if me:
        out["plan_ids"] = list(dict.fromkeys(re.findall(r"d\d+_s\d+", me.group(1))))
    for line in answer.splitlines():
        m = _LINE.match(line)
        if m:
            out["lines"].append((m.group(1), m.group(2)))
    return out


def _count_score(n: int, spec) -> float:
    if not spec:
        return 1.0
    if spec["min"] <= n <= spec["max"]:
        return 1.0
    return 0.5 ** (spec["min"] - n if n < spec["min"] else n - spec["max"])  # lệch 1 câu -> 0,5


EXTRACT_KEYS = ["ext_f1", "ext_verbatim", "ext_count", "ext_plan_consistency", "ext_n_lines", "ext_invalid",
                "ext_duplicate", "is_extract"]
EXTRACT_WEIGHTS = {"ext_f1": 0.45, "ext_verbatim": 0.25, "ext_count": 0.20, "ext_plan_consistency": 0.10}


def extract_score(env: dict, solution_str: str, all_keys: list[str], soft_f1) -> dict:
    """Reward hoàn toàn bằng luật (không cần judge)."""
    text_of = {s["id"]: s["text"] for d in env["docs"] for s in d["sentences"]}
    spec = env.get("count_spec")
    target = env.get("target_ids") or []
    p = parse_extract_output(solution_str)
    out = {k: 0.0 for k in all_keys}
    out["is_extract"] = 1.0
    ids = [i for i, _ in p["lines"]]
    valid = [(i, t) for i, t in p["lines"] if i in text_of]
    uniq = list(dict.fromkeys(i for i, _ in valid))
    out.update(ext_n_lines=float(len(ids)), ext_invalid=float(len(ids) - len(valid)),
               ext_duplicate=float(len(valid) - len(uniq)))
    format_ok = p["has_think"] and p["has_count"] and bool(p["plan_ids"]) and bool(uniq)
    out["format_ok"] = float(format_ok)
    if not format_ok:
        out["score"] = -1.0 + 0.2 * p["has_think"] + 0.2 * bool(p["plan_ids"]) + 0.2 * bool(uniq)
        return out
    # nguyên văn: so sau chuẩn hoá (chữ thường, bỏ ngoặc kép, gộp khoảng trắng)
    verb = [norm(t) == norm(text_of[i]) or rouge_l_f(tokens(t), tokens(text_of[i])) >= 0.98 for i, t in valid]
    exact = len(set(uniq) & set(target))
    exact_f1 = 2 * exact / (len(uniq) + len(target)) if target else 0.0
    comp = {"ext_f1": 0.5 * exact_f1 + 0.5 * soft_f1(uniq, target, text_of),  # đúng mã + gần nghĩa
            "ext_verbatim": sum(verb) / len(verb),
            "ext_count": _count_score(len(uniq), spec),
            "ext_plan_consistency": float(set(uniq) == set(p["plan_ids"]))}
    score = sum(EXTRACT_WEIGHTS[k] * v for k, v in comp.items())
    penalty = min(0.4, 0.2 * (len(ids) - len(valid))) + min(0.3, 0.1 * (len(valid) - len(uniq)))
    penalty += 0.6 * (1 - comp["ext_verbatim"])  # sửa câu gốc bị phạt nặng thêm
    out.update({k: float(v) for k, v in comp.items()})
    out["score"] = max(-1.0, min(1.0, score - penalty))
    return out
