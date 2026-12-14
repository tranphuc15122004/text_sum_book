"""Chế độ single-turn có suy nghĩ có cấu trúc:

<think>
Văn phong: <mã style>
...(phân tích văn phong)...
Câu trích: d0_s1, d0_s4, d1_s2
</think>
<bản tóm tắt abstractive>

Hai mode style:
  given : style được cho trong prompt -> think lập kế hoạch theo style đó (chấm: có khai báo đúng style yêu cầu)
  infer : model tự xác định style từ văn bản gốc -> chấm exact match với nhãn

Reward (verl): reward.custom_reward_function.path=summ_agent/think_mode.py, name=compute_score
"""
import json
import os
import re

try:
    from .length_control import count_units, compliance, parse_length_request, relation, same_spec
    from .reward import _grounding, _judge, _length_score, _soft_evidence_f1, _style_prob, length_note, RL_CAP
    from . import reward as _rw
    from .persona import (CHECK_TMPL, GUESS_TMPL, PERSONAS, canon_persona, numbered, persona_card,
                          persona_catalog_text, readability, readability_score, unsupported_items)
    from .styles import STYLES
    from .textutils import rouge_l_prf, tokens
except ImportError:  # verl nạp file theo đường dẫn
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from summ_agent.length_control import count_units, compliance, parse_length_request, relation, same_spec
    from summ_agent.reward import _grounding, _judge, _length_score, _soft_evidence_f1, _style_prob, length_note, RL_CAP
    import summ_agent.reward as _rw
    from summ_agent.persona import (CHECK_TMPL, GUESS_TMPL, PERSONAS, canon_persona, numbered, persona_card,
                                    persona_catalog_text, readability, readability_score, unsupported_items)
    from summ_agent.styles import STYLES
    from summ_agent.textutils import rouge_l_prf, tokens

STYLE_LIST = "; ".join(f"{k} ({v['name']})" for k, v in STYLES.items())
PERSONA_LIST = "; ".join(f"{k} ({v['name']})" for k, v in PERSONAS.items())

SYSTEM_PROMPT_THINK = (
    "Bạn là trợ lý tóm tắt văn bản tiếng Việt. Mỗi câu trong văn bản có mã dạng [d0_s3].\n"
    "Trước khi trả lời, hãy suy nghĩ trong <think> theo đúng thứ tự:\n"
    "0. Chỉ khi yêu cầu có nêu người đọc: dòng 'Người đọc: <mã người đọc>' rồi ghi ngắn người đọc cần gì.\n"
    "1. Dòng 'Văn phong: <mã>' rồi phân tích ngắn các đặc điểm văn phong cần thể hiện.\n"
    "2. Dòng 'Độ dài: <độ dài yêu cầu, ví dụ 3-5 câu hoặc 60-90 từ; ghi \'không yêu cầu\' nếu không có>'.\n"
    "3. Dòng 'Câu trích: <các mã câu quan trọng nhất, cách nhau bởi dấu phẩy>'.\n"
    "Sau </think>, viết bản tóm tắt dựa trên các câu đã trích, đúng văn phong và đúng độ dài, "
    "không thêm thông tin ngoài văn bản. Từ được đếm theo khoảng trắng.\n"
    f"Mã văn phong hợp lệ: {STYLE_LIST}.\n"
    f"Mã người đọc hợp lệ: {PERSONA_LIST}."
)

# chấp nhận cả mã tiếng Anh lẫn tên tiếng Việt
_ALIASES = {k: k for k in STYLES}
_ALIASES.update({v["name"]: k for k, v in STYLES.items()})
_ALIASES.update({"hành chính": "administrative", "hành chính công vụ": "administrative", "sinh hoạt": "daily",
                 "đời thường": "daily", "chính trị": "political"})


def render_docs(docs: list[dict]) -> str:
    parts = []
    for d in docs:
        head = f"### Văn bản {d['doc_id']}\n" if len(docs) > 1 else ""
        parts.append(head + "\n".join(f"[{s['id']}] {s['text']}" for s in d["sentences"]))
    return "\n\n".join(parts)


def build_prompt(docs: list[dict], style: str, mode: str, domain=None, length_text: str | None = None,
                 persona: str | None = None) -> list[dict]:
    kind = "văn bản" if len(docs) == 1 else f"{len(docs)} văn bản cùng chủ đề"
    dom = f" (lĩnh vực: {domain})" if domain else ""
    if mode == "given":
        task = (f"Hãy tóm tắt {kind} dưới đây{dom}.\n"
                f"Văn phong yêu cầu: {style} — {STYLES[style]['prompt']}.")
    else:
        task = (f"Hãy tóm tắt {kind} dưới đây{dom}. Tự xác định văn phong phù hợp nhất với văn bản gốc "
                f"(một trong các mã hợp lệ) và viết bản tóm tắt theo văn phong đó.")
    if length_text:
        task += f"\nĐộ dài yêu cầu: {length_text}."
    if persona:  # mã persona đã biết -> mô tả người đọc; chuỗi tự do (API) -> đưa nguyên văn
        task += f"\nNgười đọc: {PERSONAS[persona]['reader'] if persona in PERSONAS else persona}"
    return [{"role": "system", "content": SYSTEM_PROMPT_THINK},
            {"role": "user", "content": f"{task}\n\n{render_docs(docs)}"}]


def _canon_style(x: str):
    x = re.sub(r"[*_`\"'().:]", " ", (x or "").lower()).strip()
    x = re.sub(r"\s+", " ", x)
    for cand in (x, x.split(" ")[0] if x else ""):
        if cand in _ALIASES:
            return _ALIASES[cand]
    for alias, key in sorted(_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if alias in x:
            return key
    return None


def parse_output(text: str) -> dict:
    text = text or ""
    out = {"has_think": False, "style": None, "ids": [], "answer": "", "think": "", "order_ok": False,
           "has_length": False, "length_plan": None, "persona": None, "persona_first": False}
    if "</think>" not in text:
        out["answer"] = text.strip()
        return out
    think, answer = text.split("</think>", 1)
    think = think.split("<think>")[-1]
    out.update(has_think=True, think=think.strip(), answer=answer.strip())
    ms = re.search(r"văn phong\s*[:：]\s*([^\n]+)", think, re.I)
    me = re.search(r"câu trích\s*[:：]\s*([^\n]+(?:\n(?!\s*\w+\s*[:：])[^\n]+)*)", think, re.I)
    ml = re.search(r"độ dài\s*[:：]\s*([^\n]+)", think, re.I)
    if ml:
        out["has_length"] = True
        out["length_plan"] = parse_length_request(ml.group(1))
    mp = re.search(r"người đọc\s*[:：]\s*([^\n]+)", think, re.I)
    if mp:
        out["persona"] = canon_persona(mp.group(1))
        out["persona_first"] = bool(ms and mp.start() < ms.start())
    if ms:
        out["style"] = _canon_style(ms.group(1))
    if me:
        out["ids"] = list(dict.fromkeys(re.findall(r"d\d+_s\d+", me.group(1))))
    out["order_ok"] = bool(ms and me and ml and ms.start() < ml.start() < me.start())
    return out


WEIGHTS = {
    "infer": {"style_acc": 0.15, "evidence": 0.15, "consistency": 0.15, "quality": 0.25, "out_style": 0.10,
              "length": 0.15, "length_plan": 0.05},
    "given": {"style_acc": 0.05, "evidence": 0.15, "consistency": 0.15, "quality": 0.25, "out_style": 0.20,
              "length": 0.15, "length_plan": 0.05},
}

LENGTH_WEIGHT_WITH_SPEC = 0.30

# mẫu có persona: thêm các thành phần persona, giảm evidence (câu vàng không theo người đọc) và quality tham chiếu
WEIGHTS_PERSONA = {"style_acc": 0.03, "evidence": 0.05, "consistency": 0.10, "quality": 0.17, "out_style": 0.05,
                   "length": 0.10, "length_plan": 0.02, "persona_plan": 0.03, "persona_checklist": 0.20,
                   "readability": 0.10, "persona_guess": 0.10, "change": 0.05}
LENGTH_WEIGHT_WITH_SPEC_PERSONA = 0.15
PERSONA_KEYS_LOG = ["persona_plan", "persona_checklist", "readability", "persona_guess", "change", "content_lock_bad",
                    "persona_faith"]


async def _persona_judge(persona: str, source: str, answer: str) -> dict:
    """2 lượt judge: đoán persona MÙ + checklist/trung thực. Không cấu hình judge -> {}."""
    if os.getenv("SUMM_PERSONA_GUESS", "1") == "1":
        g = await _rw.llm_json(GUESS_TMPL.format(catalog=persona_catalog_text(), summary=answer), 60)
    else:
        g = None
    ck = await _rw.llm_json(CHECK_TMPL.format(card=persona_card(persona), source=source[:12000], summary=answer,
                                              checklist=numbered(PERSONAS[persona]["checklist"])), 400)
    out = {}
    if g:
        out["persona_guess"] = float(str(g.get("persona", "")) == persona)
    if ck:
        items = ck.get("checklist") or []
        n_items = len(PERSONAS[persona]["checklist"])
        out["persona_checklist"] = sum(bool(x) for x in items[:n_items]) / max(1, n_items)
        try:
            out["persona_faith"] = (min(5, max(1, float(ck.get("faithfulness", 1)))) - 1) / 4
        except (TypeError, ValueError):
            out["persona_faith"] = 0.0
    return out


async def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> dict:
    extra_info = extra_info or {}
    env = extra_info.get("env")
    env = json.loads(env) if isinstance(env, str) else env
    mode = env.get("style_mode", "given")
    gold_style = env["style"]
    text_of = {s["id"]: s["text"] for d in env["docs"] for s in d["sentences"]}

    p = parse_output(solution_str)
    valid_ids = [i for i in p["ids"] if i in text_of]
    keys = ["score", "format_ok", "style_acc", "evidence", "consistency", "quality", "out_style", "length",
            "rougeL", "n_extracted", "n_invalid_ids", "think_len", "has_judge", "length_plan", "len_units",
            "len_in_range"] + PERSONA_KEYS_LOG
    out = {k: 0.0 for k in keys}
    out.update(n_extracted=float(len(valid_ids)), n_invalid_ids=float(len(p["ids"]) - len(valid_ids)),
               think_len=float(len(tokens(p["think"]))))

    persona = env.get("persona")
    format_ok = p["has_think"] and p["order_ok"] and p["has_length"] and p["style"] is not None and valid_ids and len(tokens(p["answer"])) >= 5
    if persona:  # có người đọc -> bắt buộc dòng 'Người đọc' đứng trước 'Văn phong'
        format_ok = format_ok and p["persona"] is not None and p["persona_first"]
    out["format_ok"] = float(bool(format_ok))
    # style: infer -> đoán đúng nhãn; given -> khai báo đúng style được yêu cầu (tính nhất quán)
    out["style_acc"] = float(p["style"] == gold_style)
    if not format_ok:
        # vẫn cho tín hiệu nhỏ để thoát vùng 0 khi mới học format
        out["score"] = -1.0 + 0.2 * p["has_think"] + 0.2 * (p["style"] is not None) + 0.2 * bool(valid_ids)
        return out

    answer = p["answer"]
    comp = {"style_acc": out["style_acc"]}
    comp["evidence"] = _soft_evidence_f1(valid_ids, env.get("persona_source_ids") or env.get("gold_evidence_ids") or [],
                                         text_of)
    comp["consistency"] = _grounding(answer, [text_of[i] for i in valid_ids])  # bản tóm tắt bám câu đã trích
    spec = env.get("length_spec")
    rel = relation(spec, ground_truth)
    p_, r_, f_ = rouge_l_prf(tokens(answer), tokens(ground_truth))
    rl = {"fits": f_, "longer": p_, "shorter": r_}[rel]
    if persona and env.get("ref_type") == "neutral":
        rl = r_  # tham chiếu là bản trung tính: chỉ đo độ phủ nội dung, không phạt việc viết lại
    judge_env = {"docs": env["docs"], "source_doc_ids": [d["doc_id"] for d in env["docs"]], "style": gold_style}
    judge = await _judge(judge_env, answer, ground_truth, length_note(spec))
    lex_q = min(1.0, rl / RL_CAP)
    comp["quality"] = (0.4 * judge["coverage"] + 0.3 * judge["faithfulness"] + 0.1 * judge["fluency"] + 0.2 * lex_q
                       if judge else lex_q)
    # văn phong đầu ra luôn chấm theo nhãn vàng (infer: đoán sai style thì đầu ra cũng mất điểm)
    clf = _style_prob(answer, gold_style)
    if judge and clf is not None:
        comp["out_style"] = 0.7 * judge["style"] + 0.3 * clf
    elif judge:
        comp["out_style"] = judge["style"]
    elif clf is not None:
        comp["out_style"] = clf
    comp["length"] = compliance(answer, spec) if spec else _length_score(answer, ground_truth)
    comp["length_plan"] = float(same_spec(p["length_plan"], spec))
    if spec:
        out["len_units"] = float(count_units(answer, spec["unit"]))
        out["len_in_range"] = float(comp["length"] == 1.0)

    penalty = 0.0
    if persona:
        pc = PERSONAS[persona]
        source = "\n".join(text_of.values())
        comp["persona_plan"] = float(p["persona"] == persona)
        rs = readability_score(readability(answer), pc["reading_level"])
        if rs is not None:
            comp["readability"] = rs
        if pc["max_sim_neutral"] is not None and env.get("neutral_summary"):
            sim = rouge_l_prf(tokens(answer), tokens(env["neutral_summary"]))[2]
            comp["change"] = 1.0 if sim <= pc["max_sim_neutral"] else max(0.0, 1 - (sim - pc["max_sim_neutral"]) / 0.2)
        pjr = await _persona_judge(persona, source, answer)
        comp.update({k: v for k, v in pjr.items() if k != "persona_faith"})
        if "persona_faith" in pjr:  # trung thực theo judge persona: gộp vào consistency
            out["persona_faith"] = pjr["persona_faith"]
            comp["consistency"] = 0.5 * comp["consistency"] + 0.5 * pjr["persona_faith"]
        bad = unsupported_items(answer, source)  # khoá nội dung: số/tên riêng/viết tắt bịa
        out["content_lock_bad"] = float(len(bad))
        penalty += min(0.4, 0.1 * len(bad))
    w = dict(WEIGHTS_PERSONA if persona else WEIGHTS[mode])
    if spec:  # có yêu cầu độ dài -> coi trọng tuân thủ hơn
        w["length"] = LENGTH_WEIGHT_WITH_SPEC_PERSONA if persona else LENGTH_WEIGHT_WITH_SPEC
    score = sum(w[k] * v for k, v in comp.items()) / sum(w[k] for k in comp)
    penalty += 0.05 * min(4, len(p["ids"]) - len(valid_ids))  # mã câu bịa
    if out["think_len"] > 400:  # think lan man
        penalty += min(0.2, (out["think_len"] - 400) / 2000)
    out.update({k: float(v) for k, v in comp.items()})
    out.update(score=max(-1.0, min(1.0, score - penalty)), rougeL=rl, has_judge=float(judge is not None))
    return out


# ---------------------------------------------------------------- dùng khi suy luận / trong API /summarize
def prompt_from_request(texts: list[str], request: str = "", style: str | None = None, domain=None,
                        length: str | dict | None = None, persona: str | None = None):
    """texts: danh sách văn bản thô; request: câu yêu cầu tự do của người dùng (có thể chứa độ dài,
    ví dụ 'tóm tắt trong 3 đến 5 câu'); style=None -> mode infer; length: chuỗi hoặc spec, ưu tiên hơn request.
    Trả về (messages, spec)."""
    from .length_control import canonical
    from .textutils import split_sentences

    docs = [{"doc_id": f"d{i}", "sentences": [{"id": f"d{i}_s{j}", "text": s} for j, s in enumerate(split_sentences(t))]}
            for i, t in enumerate(texts)]
    spec = length if isinstance(length, dict) else parse_length_request(length or request)
    mode = "given" if style else "infer"
    persona = canon_persona(persona) or persona if persona else None  # mã, tên tiếng Việt hoặc mô tả tự do
    return build_prompt(docs, style, mode, domain, canonical(spec) if spec else None, persona), spec


def extract_answer(output: str) -> dict:
    """Tách bản tóm tắt + kế hoạch từ đầu ra của model."""
    p = parse_output(output)
    return {"summary": p["answer"], "style": p["style"], "evidence_ids": p["ids"], "length_plan": p["length_plan"],
            "persona": p["persona"]}
