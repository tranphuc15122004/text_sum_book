"""Reward cho agent tóm tắt. Dùng với verl: reward.custom_reward_function.path=<file này>, name=compute_score.

Thành phần (0..1, có trọng số):
  quality   : judge (bao phủ + lưu loát) kết hợp ROUGE-L so với bản tóm tắt tham chiếu
  style     : judge chấm đúng văn phong + (tuỳ chọn) bộ phân loại style
  faith     : bản tóm tắt bám vào các câu agent ĐÃ ĐỌC (từ vựng) + judge chấm tính trung thực
  evidence  : F1 mềm giữa câu agent đánh dấu và câu extractive vàng
  length    : độ dài so với bản tham chiếu
Phạt: không nộp bài, lỗi gọi tool, đọc/đánh dấu văn bản gây nhiễu.

Biến môi trường:
  SUMM_JUDGE_URL   base URL OpenAI-compatible, ví dụ http://10.0.0.5:8000/v1  (bỏ trống = không dùng judge)
  SUMM_JUDGE_MODEL tên model judge (mặc định: Qwen3-32B)
  SUMM_JUDGE_KEY   API key (mặc định EMPTY)
  SUMM_JUDGE_CONCURRENCY  số request judge đồng thời mỗi worker (mặc định 16)
  SUMM_JUDGE_MAX_TOKENS   max_tokens cho judge (mặc định 200; model có reasoning như gpt-oss cần >= 2048)
  SUMM_JUDGE_EXTRA_BODY   JSON gộp vào request, vd '{"reasoning_effort": "low"}' cho gpt-oss
  SUMM_STYLE_CLF   đường dẫn file .pkl của bộ phân loại style (scripts/train_style_clf.py)
"""
import asyncio
import json
import math
import os
import pickle
import re
import urllib.request

try:
    from .styles import STYLES
    from .length_control import canonical, compliance, relation
    from .textutils import bigrams, rouge_l_f, rouge_l_prf, split_sentences, tokens, unigram_f1
except ImportError:  # verl nạp file theo đường dẫn, không theo package
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from summ_agent.styles import STYLES
    from summ_agent.length_control import canonical, compliance, relation
    from summ_agent.textutils import bigrams, rouge_l_f, rouge_l_prf, split_sentences, tokens, unigram_f1

WEIGHTS = {"quality": 0.30, "style": 0.15, "faith": 0.25, "evidence": 0.15, "length": 0.15}
RL_CAP = 0.45  # ROUGE-L F >= RL_CAP coi như điểm tối đa

# ---------------------------------------------------------------- tiện ích


def _env_of(extra_info: dict) -> dict:
    tk = extra_info.get("tools_kwargs") or {}
    env = tk.get("__env__") if isinstance(tk, dict) else None
    if env is None:
        env = extra_info.get("env")
    return json.loads(env) if isinstance(env, str) else (env or {})


def _fallback_summary(solution_str: str) -> str:
    """Khi agent không gọi submit_summary: lấy lượt trả lời cuối, bỏ think/tool_call/tool_response."""
    s = re.sub(r"<think>.*?</think>", "", solution_str or "", flags=re.S)
    s = s.split("</tool_response>")[-1]
    s = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", s, flags=re.S)
    s = re.sub(r"^\s*(assistant|user)\s*\n", "", s.strip())
    return s.strip()


def _grounding(summary: str, read_texts: list[str]) -> float:
    """Tỉ lệ bigram của bản tóm tắt xuất hiện trong phần văn bản đã đọc, tính theo câu."""
    src = set()
    for t in read_texts:
        src.update(bigrams(tokens(t)))
    if not src:
        return 0.0
    tot, acc = 0, 0.0
    for sent in split_sentences(summary) or [summary]:
        bg = bigrams(tokens(sent))
        if not bg:
            continue
        p = sum(b in src for b in bg) / len(bg)
        acc += min(1.0, p / 0.7) * len(bg)
        tot += len(bg)
    return acc / tot if tot else 0.0


def _soft_evidence_f1(marked: list[str], gold: list[str], text_of: dict) -> float:
    if not gold:
        return 0.0
    if not marked:
        return 0.0
    mt = {m: tokens(text_of.get(m, "")) for m in marked}
    gt = {g: tokens(text_of.get(g, "")) for g in gold}

    def sim(a, b):
        return 1.0 if a == b else unigram_f1(mt.get(a) or tokens(text_of.get(a, "")), gt.get(b) or tokens(text_of.get(b, "")))

    p = sum(max(sim(m, g) for g in gold) for m in marked) / len(marked)
    r = sum(max(sim(m, g) for m in marked) for g in gold) / len(gold)
    return 2 * p * r / (p + r) if p + r else 0.0


def _length_score(summary: str, ref: str) -> float:
    ls, lr = len(tokens(summary)), max(1, len(tokens(ref)))
    ratio = ls / lr
    if 0.7 <= ratio <= 1.4:
        return 1.0
    edge = 0.7 if ratio < 0.7 else 1.4
    return math.exp(-2.0 * abs(math.log(max(ratio, 1e-3) / edge)))


def length_note(spec) -> str:
    if not spec:
        return ""
    return (f"ĐỘ DÀI YÊU CẦU: {canonical(spec)}. Đánh giá độ bao phủ tương xứng với độ dài này "
            "(bản ngắn hơn tham chiếu thì chỉ cần giữ các ý quan trọng nhất).\n")


# ---------------------------------------------------------------- style classifier (tuỳ chọn)
_CLF = None


def _style_prob(summary: str, style: str):
    global _CLF
    path = os.getenv("SUMM_STYLE_CLF")
    if not path:
        return None
    if _CLF is None:
        with open(path, "rb") as f:
            _CLF = pickle.load(f)
    classes = list(_CLF.classes_)
    if style not in classes:
        return None
    return float(_CLF.predict_proba([summary])[0][classes.index(style)])


# ---------------------------------------------------------------- LLM judge (tuỳ chọn)
_SEMS: dict = {}

JUDGE_TMPL = """Bạn là giám khảo chấm bản tóm tắt tiếng Việt. Chấm từng tiêu chí theo thang 1–5 (số nguyên).

VĂN BẢN NGUỒN:
{source}

BẢN TÓM TẮT THAM CHIẾU (do con người viết):
{reference}

VĂN PHONG YÊU CẦU: {style_name}. Tiêu chí văn phong: {rubric}
{note}
BẢN TÓM TẮT CẦN CHẤM:
{summary}

Tiêu chí:
- coverage: nêu đủ các ý chính của văn bản nguồn (đối chiếu với bản tham chiếu).
- faithfulness: mọi thông tin đều đúng với văn bản nguồn, không bịa, không sai số liệu/tên riêng.
- style: đúng văn phong yêu cầu.
- fluency: tiếng Việt tự nhiên, mạch lạc, không lặp.

Chỉ trả về JSON: {{"coverage": x, "faithfulness": x, "style": x, "fluency": x}}"""


def _judge_sync(prompt: str) -> dict | None:
    url = os.getenv("SUMM_JUDGE_URL", "").rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": os.getenv("SUMM_JUDGE_MODEL", "Qwen3-32B"),
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": int(os.getenv("SUMM_JUDGE_MAX_TOKENS", "200")),
        "chat_template_kwargs": {"enable_thinking": False},
        **json.loads(os.getenv("SUMM_JUDGE_EXTRA_BODY", "{}")),  # vd gpt-oss: {"reasoning_effort": "low"}
    }).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {os.getenv('SUMM_JUDGE_KEY', 'EMPTY')}"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                text = json.loads(r.read())["choices"][0]["message"].get("content") or ""
            m = re.search(r"\{.*?\}", re.sub(r"<think>.*?</think>", "", text, flags=re.S), re.S)
            d = json.loads(m.group(0))
            return {k: (min(5, max(1, float(d[k]))) - 1) / 4 for k in ("coverage", "faithfulness", "style", "fluency")}
        except Exception:  # noqa: BLE001 — judge lỗi thì bỏ qua, dùng điểm từ vựng
            continue
    return None


def _llm_sync(prompt: str, max_tokens: int) -> str | None:
    url = os.getenv("SUMM_JUDGE_URL", "").rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": os.getenv("SUMM_JUDGE_MODEL", "Qwen3-32B"), "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": max(max_tokens, int(os.getenv("SUMM_JUDGE_MAX_TOKENS", "0"))),
        "chat_template_kwargs": {"enable_thinking": False}, **json.loads(os.getenv("SUMM_JUDGE_EXTRA_BODY", "{}")),
    }).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json", "Authorization": f"Bearer {os.getenv('SUMM_JUDGE_KEY', 'EMPTY')}"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())["choices"][0]["message"].get("content") or ""
        except Exception:  # noqa: BLE001
            continue
    return None


async def llm_json(prompt: str, max_tokens: int = 300) -> dict | None:
    """Gọi judge, trả dict JSON hoặc None (không cấu hình judge / lỗi / không parse được)."""
    if not os.getenv("SUMM_JUDGE_URL"):
        return None
    loop = asyncio.get_running_loop()
    sem = _SEMS.setdefault(id(loop), asyncio.Semaphore(int(os.getenv("SUMM_JUDGE_CONCURRENCY", "16"))))
    async with sem:
        text = await asyncio.to_thread(_llm_sync, prompt, max_tokens)
    m = re.search(r"\{.*\}", re.sub(r"<think>.*?</think>", "", text or "", flags=re.S), re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


async def _judge(env: dict, summary: str, reference: str, note: str = "") -> dict | None:
    if not os.getenv("SUMM_JUDGE_URL"):
        return None
    loop = asyncio.get_running_loop()
    sem = _SEMS.setdefault(id(loop), asyncio.Semaphore(int(os.getenv("SUMM_JUDGE_CONCURRENCY", "16"))))
    src_ids = set(env.get("source_doc_ids") or [d["doc_id"] for d in env["docs"]])
    source = "\n\n".join(
        f"[{d['doc_id']}] " + " ".join(s["text"] for s in d["sentences"]) for d in env["docs"] if d["doc_id"] in src_ids
    )[:16000]
    st = STYLES.get(env.get("style"), {"name": env.get("style"), "rubric": ""})
    prompt = JUDGE_TMPL.format(source=source, reference=reference, style_name=st["name"], rubric=st["rubric"],
                               summary=summary, note=note)
    async with sem:
        return await asyncio.to_thread(_judge_sync, prompt)


# ---------------------------------------------------------------- reward chính


async def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs) -> dict:
    extra_info = extra_info or {}
    env = _env_of(extra_info)
    state = extra_info.get("summ_state") or {}
    text_of = {s["id"]: s["text"] for d in env.get("docs", []) for s in d["sentences"]}
    src_ids = set(env.get("source_doc_ids") or [d["doc_id"] for d in env.get("docs", [])])
    doc_of = {s["id"]: d["doc_id"] for d in env.get("docs", []) for s in d["sentences"]}

    submitted = bool(state.get("submitted"))
    summary = state.get("summary") if submitted else _fallback_summary(solution_str)
    read_ids = list(state.get("read_ids") or [])
    marked = list(state.get("marked_ids") or [])
    n_errors = int(state.get("n_errors") or 0)

    out = {"submitted": float(submitted), "n_tool_calls": float(state.get("n_calls") or 0),
           "n_tool_errors": float(n_errors), "n_read": float(len(read_ids)), "n_marked": float(len(marked)),
           "has_judge": 0.0, "rougeL": 0.0, "grounding": 0.0, "penalty": 0.0}

    if not summary or len(tokens(summary)) < 5:
        out.update(score=-1.0, quality=0.0, style=0.0, faith=0.0, evidence=0.0, length=0.0)
        return out

    stoks, rtoks = tokens(summary), tokens(ground_truth)
    spec = env.get("length_spec")
    rel = relation(spec, ground_truth)
    p_, r_, f_ = rouge_l_prf(stoks, rtoks)
    rl = {"fits": f_, "longer": p_, "shorter": r_}[rel]  # tham chiếu dài hơn yêu cầu -> chấm precision
    judge = await _judge(env, summary, ground_truth, length_note(spec))
    clf = _style_prob(summary, env.get("style"))

    comp = {}
    lex_q = min(1.0, rl / RL_CAP)
    comp["quality"] = 0.6 * judge["coverage"] + 0.2 * judge["fluency"] + 0.2 * lex_q if judge else lex_q
    if judge and clf is not None:
        comp["style"] = 0.7 * judge["style"] + 0.3 * clf
    elif judge:
        comp["style"] = judge["style"]
    elif clf is not None:
        comp["style"] = clf
    lex_f = _grounding(summary, [text_of[i] for i in read_ids if i in text_of])
    comp["faith"] = 0.5 * lex_f + 0.5 * judge["faithfulness"] if judge else lex_f
    comp["evidence"] = _soft_evidence_f1(marked, env.get("gold_evidence_ids") or [], text_of)
    comp["length"] = compliance(summary, spec) if spec else _length_score(summary, ground_truth)

    wsum = sum(WEIGHTS[k] for k in comp)
    score = sum(WEIGHTS[k] * v for k, v in comp.items()) / wsum

    # phạt
    penalty = 0.0
    if not submitted:
        penalty += 0.3
    # SUMM_ERROR_PENALTY: phạt lỗi tool ở mức cả quỹ đạo; đặt 0 khi đã dùng credit assignment theo token (MiMo)
    penalty += min(0.3, float(os.getenv("SUMM_ERROR_PENALTY", "0.05")) * n_errors)
    distractor_sents = [i for i in text_of if doc_of[i] not in src_ids]
    if distractor_sents:
        read_d = sum(doc_of.get(i) not in src_ids for i in read_ids)
        penalty += 0.2 * read_d / len(distractor_sents)
    if marked:
        penalty += 0.3 * sum(doc_of.get(i) not in src_ids for i in marked) / len(marked)
    if state and not any(doc_of.get(i) in src_ids for i in read_ids):
        penalty += 0.6  # nộp bài mà chưa đọc câu nào của văn bản nguồn -> bản tóm tắt không có căn cứ

    score = max(-1.0, min(1.0, score - penalty))
    out.update({k: float(comp.get(k, 0.0)) for k in WEIGHTS})
    out.update(score=score, rougeL=rl, grounding=lex_f, penalty=penalty, has_judge=float(judge is not None))
    return out
