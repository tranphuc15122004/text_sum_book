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
import math
import os
import re

try:
    from .length_control import count_units, compliance, parse_length_request, relation, same_spec
    from .reward import _grounding, _judge, _length_score, _soft_evidence_f1, _style_prob, length_note, RL_CAP
    from . import reward as _rw
    from .extractive import EXTRACT_KEYS, extract_score
    from .structured import STRUCT_KEYS, structured_score
    from .legal import LEGAL_KEYS, legal_score
    from .harmony import harmony_to_think
    from .persona import (CHECK_TMPL, GUESS_TMPL, PERSONAS, canon_persona, numbered, persona_card,
                          checklist_score, guess_match, persona_catalog_text, readability, readability_score, unsupported_items)
    from .styles import DATASET_STYLES, STYLES, STYLES_ALL
    from .textutils import rouge_l_prf, tokens
except ImportError:  # verl nạp file theo đường dẫn
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from summ_agent.length_control import count_units, compliance, parse_length_request, relation, same_spec
    from summ_agent.reward import _grounding, _judge, _length_score, _soft_evidence_f1, _style_prob, length_note, RL_CAP
    import summ_agent.reward as _rw
    from summ_agent.extractive import EXTRACT_KEYS, extract_score
    from summ_agent.structured import STRUCT_KEYS, structured_score
    from summ_agent.legal import LEGAL_KEYS, legal_score
    from summ_agent.harmony import harmony_to_think
    from summ_agent.persona import (CHECK_TMPL, GUESS_TMPL, PERSONAS, canon_persona, numbered, persona_card,
                                    checklist_score, guess_match, persona_catalog_text, readability, readability_score, unsupported_items)
    from summ_agent.styles import DATASET_STYLES, STYLES, STYLES_ALL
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
_ALIASES = {k: k for k in STYLES_ALL}
_ALIASES.update({k.replace("_", " "): k for k in STYLES_ALL})  # _canon_style thay '_' bằng khoảng trắng
_ALIASES.update({"hướng dẫn": "huong_dan", "hướng dẫn từng bước": "huong_dan", "sa pô": "sapo",
                 "sách": "sach", "tóm tắt sách": "sach", "book": "sach"})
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
                f"Văn phong yêu cầu: {style} — {STYLES_ALL[style]['prompt']}.")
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
    text = harmony_to_think(text or "")  # gpt-oss: kênh analysis/final -> <think>...</think>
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
# văn phong theo bộ dữ liệu (huong_dan, sapo): ROUGE-2 với bản tham chiếu là mục tiêu chính
WEIGHTS_DATASET = {"style_acc": 0.03, "evidence": 0.07, "consistency": 0.10, "quality": 0.15, "out_style": 0.05,
                   "length": 0.15, "length_plan": 0.05, "rouge2": 0.40}
R2_CAP = float(os.getenv("SUMM_R2_CAP", "0.45"))  # ROUGE-2 F1 >= mức này -> điểm tối đa
if os.getenv("SUMM_R2_WEIGHT"):  # vd 0.6: ưu tiên ROUGE-2 hơn nữa cho sapo / huong_dan (các trọng số khác tự chuẩn hoá)
    WEIGHTS_DATASET["rouge2"] = float(os.environ["SUMM_R2_WEIGHT"])


# ---------------------------------------------------------------- phần thưởng độ dài "nhọn"
# range (cũ): trong khoảng cho phép ±15% (có yêu cầu) hoặc 0.7-1.4 lần bản tham chiếu (không yêu cầu) đều được 1.0 ->
#   với bản dài (sách) model không bị đẩy về đúng độ dài, lệch vài chục âm tiết vẫn đủ điểm.
# peak (mặc định): 0.5 * điểm cũ + 0.5 * exp(-(lệch tương đối / sigma)^2), lệch đo so với ĐÍCH: N của "khoảng N từ"
#   (giữa khoảng nếu là khoảng), hoặc độ dài bản tham chiếu với văn phong theo bộ dữ liệu khi không có yêu cầu.
#   Yêu cầu theo câu ("3-5 câu") và văn phong thường không có yêu cầu giữ cách chấm cũ.
LEN_REWARD = os.getenv("SUMM_LEN_REWARD", "peak")
LEN_SIGMA = float(os.getenv("SUMM_LEN_SIGMA", "0.08"))  # có yêu cầu: lệch 4% -> 0.89, 8% -> 0.68, 15% -> 0.51
# không có yêu cầu (văn phong theo bộ dữ liệu): model phải tự ước lượng độ dài từ văn bản -> rộng hơn, nhưng gần như
# bỏ phần "phẳng" 0.7-1.4 lần: 0.2 * điểm cũ + 0.8 * phần nhọn; lệch 5% -> 0.95, 10% -> 0.71, 20% -> 0.34
LEN_SIGMA_REF = float(os.getenv("SUMM_LEN_SIGMA_REF", "0.15"))
# trọng số độ dài riêng cho văn phong theo bộ dữ liệu không có yêu cầu độ dài (chỉ tiêu Book đo đúng độ lệch này)
DATASET_LENGTH_WEIGHT = {"sach": float(os.getenv("SUMM_LEN_WEIGHT_SACH", "0.35"))}


def _word_target(spec) -> int | None:
    if not spec or spec.get("unit") != "word":
        return None
    if spec.get("kind") == "approx" and spec.get("value"):
        return int(spec["value"])
    return round((spec["min"] + spec["max"]) / 2)


def length_reward(answer: str, spec, ref: str, dataset_style: bool) -> tuple[float, float | None]:
    """(điểm độ dài, độ lệch âm tiết so với đích hoặc None)."""
    base = compliance(answer, spec) if spec else _length_score(answer, ref)
    n = count_units(answer, "word")
    if spec:
        target = _word_target(spec)
    elif dataset_style:
        target = max(1, count_units(ref, "word"))
    else:
        return base, None
    if target is None:
        return base, None
    dev = abs(n - target)
    if LEN_REWARD != "peak":
        return base, float(dev)
    rel = dev / target
    if spec:
        return 0.5 * base + 0.5 * math.exp(-(rel / LEN_SIGMA) ** 2), float(dev)
    return 0.2 * base + 0.8 * math.exp(-(rel / LEN_SIGMA_REF) ** 2), float(dev)


def rouge2_f(cand: list[str], ref: list[str]) -> float:
    from collections import Counter
    c = Counter(zip(cand, cand[1:]))
    r = Counter(zip(ref, ref[1:]))
    hit = sum((c & r).values())
    if not hit:
        return 0.0
    p, rc = hit / max(1, sum(c.values())), hit / max(1, sum(r.values()))
    return 2 * p * rc / (p + rc)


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
        out["persona_guess"] = guess_match(g, persona, int(os.getenv("SUMM_PERSONA_GUESS_TOPK", "2")))
    if ck:
        out["persona_checklist"] = checklist_score(ck.get("checklist"), len(PERSONAS[persona]["checklist"]))[0]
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
    gold_style = env.get("style", "administrative")
    text_of = {s["id"]: s["text"] for d in env.get("docs", []) for s in d["sentences"]}

    p = parse_output(solution_str)
    valid_ids = [i for i in p["ids"] if i in text_of]
    keys = ["score", "format_ok", "style_acc", "evidence", "consistency", "quality", "out_style", "length",
            "rougeL", "rouge2", "n_extracted", "n_invalid_ids", "think_len", "has_judge", "length_plan", "len_units",
            "len_in_range", "len_dev_syl"] + PERSONA_KEYS_LOG + EXTRACT_KEYS + STRUCT_KEYS + LEGAL_KEYS
    if env.get("task_type") == "extract":  # tóm tắt trích chọn: reward riêng, cùng bộ khoá log
        return extract_score(env, solution_str, keys, _soft_evidence_f1)
    if env.get("task_type") == "legal":  # tóm tắt văn bản pháp luật có trích dẫn điều / khoản / điểm
        import os as _os

        return await legal_score(env, solution_str, keys, unsupported_items,
                                 _rw.llm_json if _os.getenv("SUMM_JUDGE_URL") else None)
    if env.get("task_type") == "structured":  # tóm tắt hành chính có cấu trúc
        import os as _os

        return await structured_score(env, solution_str, keys, _soft_evidence_f1, _grounding, unsupported_items,
                                      _rw.llm_json if _os.getenv("SUMM_JUDGE_URL") else None)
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
    dataset_style = gold_style in DATASET_STYLES
    comp["length"], len_dev = length_reward(answer, spec, ground_truth, dataset_style)
    if len_dev is not None:
        out["len_dev_syl"] = len_dev  # theo dõi trên wandb: |âm tiết - đích| (chỉ tiêu length control của Book)
    comp["length_plan"] = float(same_spec(p["length_plan"], spec))
    if dataset_style:
        r2 = rouge2_f(tokens(answer), tokens(ground_truth))
        out["rouge2"] = r2
        comp["rouge2"] = min(1.0, r2 / R2_CAP)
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
    w = dict(WEIGHTS_PERSONA if persona else (WEIGHTS_DATASET if dataset_style else WEIGHTS[mode]))
    if spec:  # có yêu cầu độ dài -> coi trọng tuân thủ hơn
        w["length"] = LENGTH_WEIGHT_WITH_SPEC_PERSONA if persona else LENGTH_WEIGHT_WITH_SPEC
    elif dataset_style and gold_style in DATASET_LENGTH_WEIGHT:
        w["length"] = DATASET_LENGTH_WEIGHT[gold_style]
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
