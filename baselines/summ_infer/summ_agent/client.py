"""Client gọi model đã serve bằng vLLM (OpenAI-compatible) theo ĐÚNG định dạng lúc huấn luyện.

Chỉ dùng thư viện chuẩn của Python (urllib, json); không cần verl / torch / pandas. Dùng trong module khác:

    from summ_agent.client import SummClient
    c = SummClient("http://localhost:8001", "Qwen3-8B-VT")
    r = c.summarize([text], request="tóm tắt từ 3 đến 5 câu", style="journalism")   # chế độ think (A)
    r = c.extract([text], n_sentences=5)                                              # tóm tắt trích chọn
    r = c.summarize_agent([text], style="administrative")                             # chế độ B (agent dùng tool)
    print(r["summary"])

Serve:  think / trích chọn: vllm serve <ckpt>  (KHÔNG bật --reasoning-parser; nếu bật, client vẫn ghép lại được)
        agent:              vllm serve <ckpt> --enable-auto-tool-choice --tool-call-parser hermes
gpt-oss: SummClient(..., reasoning_effort="low") (giống lúc train).
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request

from .artifacts import detokenize, find_artifacts, strip_artifacts
from .env_core import SYSTEM_PROMPT, TOOL_SCHEMAS, Episode
from .extractive import build_extract_prompt, doc_order, parse_extract_output
from .length_control import compliance, count_units, parse_length_request, render_spec
from .styles import STYLES
from .textutils import norm, split_sentences
from .structured import (build_structured_prompt, format_report, metadata_report, parse_count_request,
                         parse_structured_output)
from .think_mode import extract_answer, prompt_from_request
from .legal import build_legal_prompt, choose_template, legal_report, parse_legal, parse_legal_output

_SPECIAL = ("<|im_end|>", "<|endoftext|>", "<|im_start|>", "<|return|>", "<|end|>", "<|eot_id|>")


def clean_special(text: str) -> str:
    """Bỏ token đặc biệt lọt vào văn bản (vd model có eos trong tokenizer là <|endoftext|> nên vLLM coi <|im_end|>
    chỉ là stop token và vẫn in ra khi skip_special_tokens=False)."""
    for t in _SPECIAL:
        text = text.replace(t, "")
    return text.strip()


class ContextLengthError(ValueError):
    """Prompt + max_tokens vượt --max-model-len của server (văn bản quá dài)."""


class RequestError(ValueError):
    """Server từ chối request (HTTP 4xx) vì nội dung request; không phải lỗi server."""


_TOOL_NAMES = {"read_document", "search", "mark_evidence", "submit_summary"}


def _parse_tool_call_text(content: str):
    """Lời gọi tool nằm lẫn trong văn bản (server không tách được) -> (lời dẫn, {"name", "arguments"}) | (content, None)."""
    dec = json.JSONDecoder()
    for i, ch in enumerate(content or ""):
        if ch != "{":
            continue
        try:
            obj, _ = dec.raw_decode(content[i:])
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("name") in _TOOL_NAMES:
            args = obj.get("arguments", obj.get("parameters", {}))
            return content[:i].replace("<tool_call>", "").strip(), {
                "name": obj["name"], "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}
    return content, None


class SummClient:
    def __init__(self, server: str, model: str, api_key: str = "EMPTY", timeout: float = 600,
                 reasoning_effort: str | None = None, sampling: dict | None = None, detok: bool = True):
        self.url = server.rstrip("/") + ("" if server.rstrip("/").endswith("/v1") else "/v1") + "/chat/completions"
        self.model, self.api_key, self.timeout, self.reasoning_effort = model, api_key, timeout, reasoning_effort
        self.sampling = dict(sampling or {})  # vd {"repetition_penalty": 1.1} -> thêm vào mọi request
        self.detok = detok  # gộp dấu câu bị tách ("Hiếu , người" -> "Hiếu, người"); tắt: "detokenize": false trong models.json

    # ------------------------------------------------------------------ gọi API
    def _chat(self, messages, temperature=0.0, max_tokens=3072, enable_thinking=True, tools=None) -> dict:
        kw = {"enable_thinking": enable_thinking}
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                "chat_template_kwargs": kw, "skip_special_tokens": False}
        if temperature == 0:
            body.update(top_p=1.0, top_k=-1)  # ghi đè sampling mặc định trong generation_config.json
        body.update(self.sampling)
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
            kw["reasoning_effort"] = self.reasoning_effort
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                resp = json.loads(r.read())
                choice = resp["choices"][0]
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:500]
            if e.code == 400 and any(k in detail.lower() for k in ("context length", "maximum context", "max_model_len",
                                                                  "too long", "longer than")):
                raise ContextLengthError(f"văn bản quá dài so với --max-model-len của server: {detail}") from e
            if 400 <= e.code < 500:
                raise RequestError(f"HTTP {e.code}: {detail}") from e
            raise
        msg = choice["message"]
        rc = msg.get("reasoning_content") or msg.get("reasoning")  # server bật reasoning parser / gpt-oss
        content = clean_special(msg.get("content") or "")
        raw = f"<think>\n{rc}\n</think>\n\n{content}" if rc else content
        return {"raw": raw, "content": content, "tool_calls": msg.get("tool_calls") or [],
                "truncated": choice.get("finish_reason") == "length", "usage": resp.get("usage") or {}}

    # ------------------------------------------------------------------ chế độ think (A)
    def summarize(self, texts: list[str], request: str = "", style: str | None = None, persona: str | None = None,
                  domain: str | None = None, length: str | dict | None = None, temperature: float = 0.0,
                  max_tokens: int = 3072) -> dict:
        """style=None -> model tự xác định văn phong. Độ dài lấy từ `length` hoặc từ câu `request`."""
        messages, spec = prompt_from_request(texts, request, style=style, domain=domain, length=length, persona=persona)
        out = self._chat(messages, temperature, max_tokens, enable_thinking=True)
        ans = extract_answer(out["raw"])
        summary = clean_special(ans["summary"])
        arts = find_artifacts(summary)  # kế hoạch / mã câu lọt vào bản tóm tắt -> gỡ, verify "clean" cho sinh lại
        summary = strip_artifacts(summary) if arts else summary
        res = {"summary": detokenize(summary) if self.detok else summary, "artifacts": arts, "style": ans["style"], "persona": ans.get("persona"), "length_plan": ans["length_plan"],
               "evidence_ids": ans["evidence_ids"], "has_plan": "</think>" in out["raw"], "truncated": out["truncated"],
               "length_request": spec, "raw": out["raw"], "usage": out["usage"]}
        if spec:
            res["n_units"] = count_units(res["summary"], spec["unit"])
            res["length_ok"] = compliance(res["summary"], spec) == 1.0
        return res

    # ------------------------------------------------------------------ model chat tổng quát + prompt sản phẩm
    def summarize_general(self, texts: list[str], request: str = "", template: str | None = None,
                          temperature: float = 0.0, max_tokens: int = 3072, enable_thinking: bool = False) -> dict:
        """Gọi model chat TỔNG QUÁT (vd Qwen3-8B gốc) với prompt sản phẩm. template có {yeucautomtat} và {vanban};
        mặc định là prompts/nghi_truong.txt. Dùng cho yêu cầu tự do / định dạng có cấu trúc mà model đã huấn luyện không học."""
        from pathlib import Path

        tpl = template or (Path(__file__).parent / "prompts" / "nghi_truong.txt").read_text(encoding="utf-8")
        doc = "\n\n".join(texts)
        prompt = tpl.replace("{yeucautomtat}", request or "").replace("{vanban}", doc) if "{vanban}" in tpl \
            else tpl.replace("{yeucautomtat}", request or "") + "\n\nVăn bản cần tóm tắt:\n" + doc
        out = self._chat([{"role": "user", "content": prompt}], temperature, max_tokens, enable_thinking=enable_thinking)
        text = out["content"]
        if "</think>" in text:  # model tổng quát bật thinking: bỏ phần suy nghĩ
            text = text.split("</think>", 1)[1]
        text = clean_special(text)
        return {"summary": detokenize(text) if self.detok else text, "truncated": out["truncated"], "request": request,
                "length_request": parse_length_request(request) if request else None, "raw": out["raw"]}

    # ------------------------------------------------------------------ tóm tắt hành chính có cấu trúc
    def summarize_structured(self, texts: list[str], n_sections: int | str | None = None, n_bullets: int | str | None = None,
                             request: str = "", domain: str | None = None, temperature: float = 0.0,
                             max_tokens: int = 3072) -> dict:
        """Model ĐÃ HỌC nhiệm vụ structured (gen_structured_data.py). n_sections / n_bullets: số hoặc '3-5';
        hoặc request kiểu 'từ 3 đến 5 mục' / '10 dòng'. Trả Markdown + báo cáo định dạng + số hiệu/ngày sai."""
        def spec_of(v, unit):
            if v is None:
                return None
            s = parse_count_request(f"{v} {'mục' if unit == 'section' else 'dòng'}")
            return s
        spec = spec_of(n_sections, "section") or spec_of(n_bullets, "bullet") or parse_count_request(request)
        docs = [{"doc_id": f"d{k}", "sentences": [{"id": f"d{k}_s{j}", "text": s} for j, s in enumerate(split_sentences(t))]}
                for k, t in enumerate(texts)]
        out = self._chat(build_structured_prompt(docs, spec, domain), temperature, max_tokens, enable_thinking=True)
        p = parse_structured_output(out["raw"])
        md = clean_special(p["answer"])
        arts = find_artifacts(md)
        md = strip_artifacts(md) if arts else md
        md = detokenize(md) if self.detok else md
        rep = format_report(md)
        meta = metadata_report(md, "\n".join(texts))
        return {"summary": md, "artifacts": arts, "doc_type": p["doc_type"], "count_plan": p["count_plan"], "evidence_ids": p["plan_ids"],
                "has_plan": p["has_think"], "count_request": spec, "format": rep, "metadata": meta,
                "truncated": out["truncated"], "raw": out["raw"]}

    # ------------------------------------------------------------------ văn bản pháp luật
    def summarize_legal(self, texts: list[str], template: str = "auto", status: str | None = None,
                        request: str | None = None, temperature: float = 0.0, max_tokens: int = 3072) -> dict:
        """Tóm tắt văn bản quy phạm pháp luật có trích dẫn điều/khoản/điểm (model đã học gen_legal_data.py).
        template: auto (văn bản sửa đổi -> sua_doi; request có 'theo điều' -> theo_dieu; còn lại tong_quan) |
        tong_quan | theo_dieu | sua_doi. status: tình trạng hiệu lực LẤY TỪ CƠ SỞ DỮ LIỆU (vd "Hết hiệu lực toàn bộ
        từ ngày 01/7/2025, thay thế bởi Nghị định số ..."); không truyền thì model không được tự kết luận tình trạng."""
        text = "\n\n".join(texts)
        info = parse_legal(text)
        if template == "auto":
            if request and re.search(r"theo (?:từng )?điều|từng điều|điều, khoản", request, re.I) and not info["is_amendment"]:
                template = "theo_dieu"
            elif info["is_amendment"]:
                template = "sua_doi"
            else:
                template = "tong_quan"
        template = choose_template(info, want=template)
        out = self._chat(build_legal_prompt(text, template, status, request=request), temperature, max_tokens,
                         enable_thinking=True)
        p = parse_legal_output(out["raw"])
        md = clean_special(p["answer"])
        arts = find_artifacts(md)
        md = strip_artifacts(md) if arts else md
        md = detokenize(md) if self.detok else md
        rep = legal_report(md, text, template, status, info)
        return {"summary": md, "artifacts": arts, "template": template, "plan_template": p["template"], "plan_articles": p["plan_articles"],
                "has_plan": p["has_think"], "status_input": status, "format": rep["format"], "metadata": rep["meta"],
                "legal": {k: rep[k] for k in ("sections_ok", "cite_rate", "cite_valid", "cite_ground", "bad_refs",
                                              "coverage", "effect_date", "status_claims", "status_ok", "cited_articles")},
                "document": {"loai": info["loai"], "so_hieu": info["so_hieu"], "ngay": info["ngay"],
                             "trich_yeu": info["trich_yeu"], "n_articles": len(info["articles"]),
                             "is_amendment": info["is_amendment"]},
                "truncated": out["truncated"], "raw": out["raw"]}

    # ------------------------------------------------------------------ trích chọn
    def extract(self, texts: list[str], n_sentences: int | None = None, request: str = "", temperature: float = 0.0,
                max_tokens: int = 2048, fallback_think: bool = True) -> dict:
        """Trả nguyên văn các câu quan trọng nhất (lấy lại từ văn bản gốc theo mã câu model chọn).
        fallback_think=True: model CHƯA học nhiệm vụ trích chọn (không ra dòng '[mã] câu') -> lấy dòng 'Câu trích'
        trong kế hoạch của chế độ think làm kết quả (trường "source" = "think_plan")."""
        docs = [{"doc_id": f"d{k}", "sentences": [{"id": f"d{k}_s{j}", "text": s} for j, s in enumerate(split_sentences(t))]}
                for k, t in enumerate(texts)]
        text_of = {s["id"]: s["text"] for d in docs for s in d["sentences"]}
        spec = parse_length_request(f"{n_sentences} câu") if n_sentences else (parse_length_request(request) if request else None)
        if spec and spec["unit"] != "sentence":
            spec = None
        count_text = None
        if spec:
            count_text = f"{spec['min']} câu" if spec["min"] == spec["max"] else f"từ {spec['min']} đến {spec['max']} câu"
        out = self._chat(build_extract_prompt(docs, count_text), temperature, max_tokens, enable_thinking=True)
        p = parse_extract_output(out["raw"])
        ids = doc_order(list(dict.fromkeys(i for i, _ in p["lines"] if i in text_of)))
        verb = [norm(t) == norm(text_of[i]) for i, t in p["lines"] if i in text_of]
        source = "extract"
        if not ids and fallback_think:  # dùng câu trích của kế hoạch think (model nào train chế độ think cũng có)
            t = self.summarize(texts, request=f"{spec['max']} câu" if spec else "", temperature=temperature)
            ids = doc_order([i for i in dict.fromkeys(t["evidence_ids"]) if i in text_of])
            if spec:  # giữ đúng số câu: ưu tiên thứ tự trong kế hoạch rồi xếp lại theo văn bản
                ids = doc_order([i for i in dict.fromkeys(t["evidence_ids"]) if i in text_of][: spec["max"]])
            source, verb = "think_plan", [True] * len(ids)
        sents = [detokenize(text_of[i]) if self.detok else text_of[i] for i in ids]  # câu gốc (văn bản vào có thể đã tách token)
        return {"sentences": sents, "ids": ids, "summary": "\n".join(sents),
                "verbatim_rate": sum(verb) / len(verb) if verb else 0.0, "truncated": out["truncated"], "raw": out["raw"],
                "source": source}

    # ------------------------------------------------------------------ chế độ B (agent dùng tool)
    def summarize_agent(self, texts: list[str], style: str = "journalism", request: str = "", domain: str | None = None,
                        max_turns: int = 16, temperature: float = 0.0, max_tokens: int = 2048,
                        enable_thinking: bool = True, lenient: bool = True) -> dict:
        """enable_thinking phải GIỐNG lúc train GRPO chế độ B (bản mới: True).
        lenient=True: tự tách lời gọi tool nằm lẫn trong văn bản nếu server không tách được."""
        docs = []
        for k, t in enumerate(texts):
            sents = [{"id": f"d{k}_s{j}", "text": s} for j, s in enumerate(split_sentences(t))]
            docs.append({"doc_id": f"d{k}", "title": sents[0]["text"][:120] if sents else "", "sentences": sents})
        spec = parse_length_request(request) if request else None
        budget = sum(len(d["sentences"]) for d in docs) + 5
        listing = "\n".join(f"- {d['doc_id']}: {d['title']} ({len(d['sentences'])} câu)" for d in docs)
        dom = f" (lĩnh vực: {domain})" if domain else ""
        user = (f"Hãy tóm tắt {'văn bản' if len(docs) == 1 else 'các văn bản cùng chủ đề'} dưới đây{dom} "
                f"theo {STYLES[style]['prompt']}.\n"
                + (f"Độ dài yêu cầu: {render_spec(spec)}.\n" if spec else "")
                + f"Ngân sách đọc: {budget} câu.\n\nDanh sách văn bản:\n{listing}")
        env = {"docs": docs, "source_doc_ids": [d["doc_id"] for d in docs], "gold_evidence_ids": [], "style": style,
               "domain": domain, "read_budget": budget, "length_spec": spec}
        ep = Episode(env)
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        n_text_parsed, last = 0, ""
        for turn in range(max_turns):
            out = self._chat(msgs, temperature, max_tokens, enable_thinking=enable_thinking, tools=TOOL_SCHEMAS)
            calls, content = out["tool_calls"], out["content"]
            if not calls and lenient:
                content, parsed = _parse_tool_call_text(content)
                if parsed:
                    calls, n_text_parsed = [{"id": f"call_{turn + 1}", "function": parsed}], n_text_parsed + 1
            if not calls:
                last = content
                msgs.append({"role": "assistant", "content": content})
                break
            c = calls[0]
            args_str = c["function"].get("arguments") or "{}"
            args_str = args_str if isinstance(args_str, str) else json.dumps(args_str, ensure_ascii=False)
            cid = c.get("id") or f"call_{turn + 1}"
            msgs.append({"role": "assistant", "content": content, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": c["function"]["name"], "arguments": args_str}}]})
            try:
                args = json.loads(args_str)
            except json.JSONDecodeError:
                args = None
            result = ep.call(c["function"]["name"], args) if isinstance(args, dict) else "Lỗi: tham số không phải JSON."
            msgs.append({"role": "tool", "content": result, "tool_call_id": cid})
            if ep.submitted:
                break
        st = ep.state()
        summary = clean_special(ep.summary or last)
        summary = detokenize(summary) if self.detok else summary
        res = {"summary": summary, "submitted": ep.submitted, "calls": st["calls"], "n_tool_errors": st["n_errors"],
               "n_read": len(st["read_ids"]), "evidence_ids": st["marked_ids"], "n_text_parsed": n_text_parsed,
               "length_request": spec, "trajectory": msgs[2:]}
        if spec:
            res["length_ok"] = compliance(summary, spec) == 1.0
        return res
