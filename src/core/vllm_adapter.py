"""Dual-Protocol OpenAI-compatible vLLM Client (Think + Agentic + Neutral Structured)."""
from __future__ import annotations

import json
import random
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

from src.indexing.vietnamese import strip_vi_accents

from src.core.config import BookSumV3Config
from src.core.think_policy import canonical_stage_group, resolve_think_mode
from src.core.think_protocol import (
    NEUTRAL_ANALYST_NOTE,
    build_think_messages_with_docs,
    clean_special,
    count_units,
    detokenize,
    find_artifacts,
    length_compliance,
    parse_think_output,
    render_numbered_docs,
    strip_artifacts,
)

T = TypeVar("T")
R = TypeVar("R")


class ContextLengthError(ValueError):
    """Prompt + max_tokens exceeded the served model's max_model_len."""


class RequestError(ValueError):
    """Client/HTTP 4xx error unrelated to transient server load."""


AGENT_SYSTEM_PROMPT = (
    "Bạn là trợ lý tóm tắt văn bản tiếng Việt, làm việc bằng công cụ. Nội dung văn bản KHÔNG có sẵn trong hội thoại, "
    "bạn phải dùng công cụ để đọc.\n"
    "Quy trình:\n"
    "1. Dùng read_document để đọc văn bản theo từng đoạn câu, dùng search để tìm thông tin cụ thể.\n"
    "2. Dùng mark_evidence để đánh dấu các câu quan trọng nhất (mã câu dạng d0_s3) làm bằng chứng.\n"
    "3. Dùng submit_summary để nộp bản tóm tắt cuối cùng, đúng yêu cầu và chỉ dựa trên thông tin đã đọc qua công cụ.\n"
    "Mỗi lượt chỉ gọi một công cụ."
)

AGENT_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read_document",
            "description": "Đọc một đoạn câu liên tiếp của văn bản. Mỗi câu trả về kèm mã câu.",
            "parameters": {
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "description": "Mã văn bản, ví dụ d0"},
                    "start": {"type": "integer", "description": "Chỉ số câu bắt đầu (mặc định 0)"},
                    "count": {"type": "integer", "description": "Số câu cần đọc (mặc định 10, tối đa 20)"},
                },
                "required": ["doc_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "Tìm các câu liên quan tới truy vấn trong tất cả văn bản hoặc trong một văn bản.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Truy vấn tìm kiếm"},
                    "doc_id": {"type": "string", "description": "Giới hạn tìm trong văn bản này (không bắt buộc)"},
                    "top_k": {"type": "integer", "description": "Số câu trả về (mặc định 5, tối đa 10)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_evidence",
            "description": "Đánh dấu các câu đã đọc làm bằng chứng cho bản tóm tắt.",
            "parameters": {
                "type": "object",
                "properties": {
                    "sentence_ids": {"type": "string", "description": "Danh sách mã câu cách nhau bởi dấu phẩy, vd: d0_s1,d0_s4"},
                },
                "required": ["sentence_ids"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_summary",
            "description": "Nộp bản tóm tắt cuối cùng. Sau khi nộp, phiên làm việc kết thúc.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Bản tóm tắt hoàn chỉnh"},
                },
                "required": ["summary"],
            },
        },
    },
]
_TOOL_NAMES = {"read_document", "search", "mark_evidence", "submit_summary"}


def _parse_tool_call_text(content: str) -> tuple[str, dict[str, Any] | None]:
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
            return (
                content[:i].replace("<tool_call>", "").strip(),
                {"name": obj["name"], "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)},
            )
    return content, None


class _LocalEpisode:
    """Lightweight offline episode executor matching `summ_agent/env_core.py`."""

    def __init__(self, docs: list[dict[str, Any]], read_budget: int | None = None) -> None:
        self.docs = {d["doc_id"]: d for d in docs}
        self.sent: dict[str, tuple[str, int, str]] = {}
        for d in docs:
            for idx, s in enumerate(d.get("sentences", [])):
                self.sent[s["id"]] = (d["doc_id"], idx, s["text"])
        self.budget = read_budget or max(20, len(self.sent) + 5)
        self.read_ids: list[str] = []
        self._read_set: set[str] = set()
        self.marked: list[str] = []
        self.summary: str | None = None
        self.submitted = False
        self.calls: list[str] = []
        self.n_errors = 0

    def call(self, name: str, args: dict[str, Any]) -> str:
        self.calls.append(name)
        if name == "read_document":
            did = str(args.get("doc_id", "d0")).strip()
            if did not in self.docs:
                self.n_errors += 1
                return f"Lỗi: không có văn bản {did}"
            try:
                start = max(0, int(args.get("start", 0) or 0))
                count = min(20, max(1, int(args.get("count", 10) or 10)))
            except (TypeError, ValueError):
                self.n_errors += 1
                return "Lỗi: start và count phải là số nguyên."
            sents = self.docs[did]["sentences"][start : start + count]
            lines = []
            for s in sents:
                if s["id"] not in self._read_set:
                    if len(self._read_set) >= self.budget:
                        break
                    self._read_set.add(s["id"])
                    self.read_ids.append(s["id"])
                lines.append(f"[{s['id']}] {s['text']}")
            return "\n".join(lines) if lines else "(Hết câu hoặc hết ngân sách đọc)"

        if name == "search":
            q_raw = strip_vi_accents(str(args.get("query", ""))).lower().split()
            target_did = args.get("doc_id")
            try:
                top_k = min(10, max(1, int(args.get("top_k", 5) or 5)))
            except (TypeError, ValueError):
                top_k = 5
            scored: list[tuple[int, str, str]] = []
            for sid, (did, _, txt) in self.sent.items():
                if target_did and did != target_did:
                    continue
                low = strip_vi_accents(txt).lower()
                hits = sum(1 for tok in q_raw if tok and tok in low)
                if hits > 0:
                    scored.append((hits, sid, txt))
            scored.sort(key=lambda x: -x[0])
            picks = scored[:top_k]
            for _, sid, _ in picks:
                if sid not in self._read_set and len(self._read_set) < self.budget:
                    self._read_set.add(sid)
                    self.read_ids.append(sid)
            return "\n".join(f"[{sid}] {txt}" for _, sid, txt in picks) or "(Không tìm thấy câu khớp)"

        if name == "mark_evidence":
            raw_ids = re.findall(r"d\d+_s\d+", str(args.get("sentence_ids", "")))
            valid = [sid for sid in raw_ids if sid in self.sent]
            for sid in valid:
                if sid not in self.marked:
                    self.marked.append(sid)
            return f"Đã đánh dấu {len(valid)} bằng chứng."

        if name == "submit_summary":
            self.summary = str(args.get("summary", "")).strip()
            self.submitted = bool(self.summary)
            return "Đã nộp bản tóm tắt."

        self.n_errors += 1
        return f"Lỗi: không hỗ trợ công cụ {name}"


class DualProtocolVLLMClient:
    """Thread-safe vLLM OpenAI client supporting Think, Agentic, and Parallel Map-Reduce."""

    def __init__(
        self,
        config: BookSumV3Config | None = None,
        transport: Callable[[dict[str, Any], str], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config or BookSumV3Config()
        self.transport = transport
        self._sem = threading.BoundedSemaphore(max(1, self.config.max_concurrency))
        self._log_lock = threading.Lock()
        self._http_lock = threading.Lock()
        self._http_client: Any = None

    def _get_http_client(self) -> Any:
        if self._http_client is not None:
            return self._http_client
        with self._http_lock:
            if self._http_client is not None:
                return self._http_client
            try:
                import httpx  # type: ignore

                mc = max(1, int(self.config.max_concurrency))
                limits = httpx.Limits(
                    max_connections=mc * 2 + 8,
                    max_keepalive_connections=mc + 4,
                )
                self._http_client = httpx.Client(
                    timeout=httpx.Timeout(float(self.config.timeout_seconds), connect=15.0),
                    limits=limits,
                )
            except ImportError:
                self._http_client = False
            return self._http_client

    def close(self) -> None:
        with self._http_lock:
            client = self._http_client
            self._http_client = None
        if client and client is not False:
            try:
                client.close()
            except Exception:
                pass

    @staticmethod
    def _completions_url(server: str) -> str:
        s = server.rstrip("/")
        return (s if s.endswith("/v1") else f"{s}/v1") + "/chat/completions"

    def map_parallel(
        self,
        fn: Callable[[T], R],
        items: list[T],
        max_workers: int | None = None,
    ) -> list[R]:
        """Execute `fn` concurrently over `items`, preserving exact input order."""
        if not items:
            return []
        workers = min(len(items), max(1, max_workers or self.config.max_concurrency))
        if workers == 1 or len(items) == 1:
            return [fn(it) for it in items]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(fn, items))

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_thinking: bool | None = None,
        think_mode: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        server: str | None = None,
        model: str | None = None,
        stage: str = "chat",
        call_logs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        temp = self.config.temperature if temperature is None else temperature
        raw_mtoks = self.config.max_output_tokens if max_tokens is None else max_tokens
        est_prompt_toks = int(sum(len(str(m.get("content", "")).split()) for m in messages) * 1.38 + 200)
        mtoks = min(raw_mtoks, max(128, int(self.config.max_model_len) - est_prompt_toks - 128))
        think_flag = self.config.enable_thinking if enable_thinking is None else enable_thinking
        target_url = self._completions_url(server or self.config.think_server)
        target_model = model or self.config.think_model

        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": mtoks,
            "chat_template_kwargs": {"enable_thinking": think_flag},
            "skip_special_tokens": False,
        }
        if temp == 0:
            payload["top_p"] = 1.0
            if self.config.send_vllm_top_k:
                payload["top_k"] = -1
        if tools:
            payload["tools"] = tools

        t0 = time.perf_counter()
        max_retries = max(0, int(self.config.http_max_retries))
        backoff_base = max(0.05, float(self.config.http_backoff_base_s))
        retryable_codes = {429, 500, 502, 503, 504}
        resp: dict[str, Any] = {}
        self._sem.acquire()
        try:
            if self.transport is not None:
                resp = self.transport(payload, target_url)
            else:
                encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                headers = {"Content-Type": "application/json", "Authorization": f"Bearer {self.config.api_key}"}
                http_client = self._get_http_client()
                for attempt in range(max_retries + 1):
                    if http_client and http_client is not False:
                        try:
                            r = http_client.post(target_url, content=encoded, headers=headers)
                            if r.status_code >= 400:
                                detail = r.text[:500]
                                low = detail.lower()
                                if r.status_code == 400 and any(k in low for k in ("context length", "maximum context", "max_model_len", "too long", "longer than")):
                                    raise ContextLengthError(f"Context length exceeded ({target_model}): {detail}")
                                if r.status_code in retryable_codes and attempt < max_retries:
                                    delay = backoff_base * (2 ** attempt) + random.uniform(0.0, 0.25)
                                    time.sleep(delay)
                                    continue
                                if 400 <= r.status_code < 500:
                                    raise RequestError(f"HTTP {r.status_code}: {detail}")
                                raise RuntimeError(f"HTTP {r.status_code}: {detail}")
                            resp = r.json()
                            break
                        except (ContextLengthError, RequestError):
                            raise
                        except Exception as exc:
                            # Retry transient httpx/network/timeout errors while failing cleanly on unexpected errors
                            exc_name = type(exc).__name__.lower()
                            is_transient = any(k in exc_name for k in ("timeout", "connect", "protocol", "network", "readerror", "writeerror", "remote")) or isinstance(exc, (ConnectionResetError, TimeoutError, OSError))
                            if is_transient and attempt < max_retries:
                                delay = backoff_base * (2 ** attempt) + random.uniform(0.0, 0.25)
                                time.sleep(delay)
                                continue
                            raise
                    else:
                        req = urllib.request.Request(target_url, data=encoded, headers=headers, method="POST")
                        try:
                            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as r:
                                resp = json.loads(r.read().decode("utf-8"))
                            break
                        except urllib.error.HTTPError as e:
                            detail = e.read().decode("utf-8", errors="replace")[:500]
                            low = detail.lower()
                            if e.code == 400 and any(k in low for k in ("context length", "maximum context", "max_model_len", "too long", "longer than")):
                                raise ContextLengthError(f"Context length exceeded ({target_model}): {detail}") from e
                            if e.code in retryable_codes and attempt < max_retries:
                                delay = backoff_base * (2 ** attempt) + random.uniform(0.0, 0.25)
                                time.sleep(delay)
                                continue
                            if 400 <= e.code < 500:
                                raise RequestError(f"HTTP {e.code}: {detail}") from e
                            raise
                        except (urllib.error.URLError, ConnectionResetError, TimeoutError, OSError):
                            if attempt < max_retries:
                                delay = backoff_base * (2 ** attempt) + random.uniform(0.0, 0.25)
                                time.sleep(delay)
                                continue
                            raise
        finally:
            self._sem.release()

        lat = round(time.perf_counter() - t0, 3)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        rc = msg.get("reasoning_content") or msg.get("reasoning")
        content = clean_special(msg.get("content") or "")
        raw = f"<think>\n{rc}\n</think>\n\n{content}" if rc else content
        usage = resp.get("usage") or {}
        if rc:
            thinking_chars = len(rc)
            answer_chars = len(content)
        elif "<think>" in content.lower():
            parsed_tel = parse_think_output(content)
            thinking_chars = len(parsed_tel.get("think") or "")
            answer_chars = len(parsed_tel.get("summary") or "")
        else:
            thinking_chars = 0
            answer_chars = len(content)

        if call_logs is not None:
            with self._log_lock:
                call_logs.append(
                    {
                        "call_idx": len(call_logs) + 1,
                        "model": target_model,
                        "stage": stage,
                        "stage_group": canonical_stage_group(stage),
                        "enable_thinking": bool(think_flag),
                        "think_mode": think_mode or ("full" if think_flag else "off_clean"),
                        "latency_s": lat,
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                        "total_tokens": usage.get("total_tokens"),
                        "thinking_chars": thinking_chars,
                        "answer_chars": answer_chars,
                        "finish_reason": choice.get("finish_reason"),
                        "truncated": choice.get("finish_reason") == "length",
                        "prompt_chars": sum(len(str(m.get("content", ""))) for m in messages),
                    }
                )
        return {
            "raw": raw,
            "content": content,
            "tool_calls": msg.get("tool_calls") or [],
            "truncated": choice.get("finish_reason") == "length",
            "usage": usage,
        }

    def summarize_think(
        self,
        texts: list[str],
        request: str = "",
        *,
        style: str | None = "sach",
        domain: str | None = None,
        length_text: str | None = None,
        persona: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        neutral_framing: bool = True,
        force_synth: bool = False,
        stage: str = "think",
        call_logs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        think_mode = resolve_think_mode(self.config, stage, is_structured=False)
        enable_think = think_mode in ("full", "lite")
        messages, spec, docs = build_think_messages_with_docs(
            texts,
            request=request,
            style=style,
            domain=domain,
            length_text=length_text,
            persona=persona,
            neutral_framing=neutral_framing,
            think_mode=think_mode,
        )
        # Hybrid routing: explicit `force_synth=True` always escalates to `synth_server`;
        # when `decider_cascade_enabled=True`, keep initial pass on `think_server` so Decider gates escalation;
        # otherwise keep legacy static 90/10 routing on `mode2_l3_*` / `mode3_aspect_*`.
        use_synth = bool(
            self.config.synth_server
            and (
                force_synth
                or (
                    not self.config.decider_cascade_enabled
                    and stage.startswith(("mode2_l3_", "mode3_aspect_"))
                )
            )
        )
        out = self.chat(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_think,
            think_mode=think_mode,
            server=self.config.synth_server if use_synth else None,
            model=self.config.synth_model if use_synth else None,
            stage=stage,
            call_logs=call_logs,
        )
        parsed = parse_think_output(out["raw"])
        # Resolve GRPO `[d0_sN]` IDs back to exact verbatim source sentences (Extract-S provenance)
        sid_to_text: dict[str, str] = {}
        for d in docs:
            for s_obj in d.get("sentences") or []:
                if s_obj.get("id") and s_obj.get("text"):
                    sid_to_text[str(s_obj["id"])] = str(s_obj["text"]).strip()
        evidence_sents = [sid_to_text[sid] for sid in (parsed["evidence_ids"] or []) if sid in sid_to_text]
        summary = clean_special(parsed["summary"])
        arts = find_artifacts(summary)
        if parsed.get("has_unclosed_think"):
            arts = list(dict.fromkeys(arts + ["unclosed_think"]))
        if arts:
            summary = strip_artifacts(summary)
        if self.config.detokenize:
            summary = detokenize(summary)
        res: dict[str, Any] = {
            "summary": summary.strip(),
            "artifacts": arts,
            "style": parsed["style"],
            "length_plan": parsed["length_plan"],
            "evidence_ids": parsed["evidence_ids"],
            "evidence_sentences": evidence_sents,
            "has_plan": parsed["has_think"],
            "truncated": bool(out["truncated"] or parsed.get("has_unclosed_think")),
            "length_request": spec,
            "raw": out["raw"],
            "usage": out["usage"],
        }
        if spec:
            res["n_units"] = count_units(res["summary"], spec["unit"])
            res["length_compliance"] = length_compliance(res["summary"], spec)
        return res

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        enable_thinking: bool = False,
        neutral_framing: bool = True,
        force_synth: bool = False,
        stage: str = "structured",
        call_logs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        think_mode = resolve_think_mode(
            self.config,
            stage,
            is_structured=True,
            explicit_enable_thinking=enable_thinking,
        )
        eff_enable = think_mode in ("full", "lite")
        sys_eff = system_prompt
        eff_max_tokens = max_tokens
        if think_mode == "lite":
            sys_eff = (
                f"{system_prompt}\n\n"
                "Trước khi trả lời, suy luận rất ngắn gọn (tối đa 2-3 câu) trong <think>...</think>, "
                "sau </think> trả lời đúng định dạng yêu cầu."
            )
            eff_max_tokens = max_tokens + max(0, int(self.config.lite_think_max_tokens))
        sys_full = f"{sys_eff}\n\n{NEUTRAL_ANALYST_NOTE}" if neutral_framing else sys_eff
        use_synth = bool(force_synth and self.config.synth_server)
        out = self.chat(
            [{"role": "system", "content": sys_full}, {"role": "user", "content": user_prompt}],
            temperature=temperature,
            max_tokens=eff_max_tokens,
            enable_thinking=eff_enable,
            think_mode=think_mode,
            server=self.config.synth_server if use_synth else None,
            model=self.config.synth_model if use_synth else None,
            stage=stage,
            call_logs=call_logs,
        )
        text = out["content"]
        if not text and out["raw"] and "</think>" in out["raw"]:
            text = out["raw"].split("</think>", 1)[1]
        if "</think>" in text:
            text = text.split("</think>", 1)[1]
        elif "<think>" in text.lower():
            parsed = parse_think_output(text)
            text = parsed["summary"]
        text = clean_special(text)
        text = strip_artifacts(text)
        if self.config.detokenize:
            text = detokenize(text)
        return {"text": text.strip(), "raw": out["raw"], "truncated": out["truncated"], "usage": out["usage"]}

    def run_agentic(
        self,
        texts: list[str],
        request: str = "",
        *,
        max_turns: int = 16,
        max_tokens: int = 2048,
        call_logs: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Execute 4-tool agentic loop (`read_document`, `search`, `mark_evidence`, `submit_summary`)."""
        _, docs = render_numbered_docs(texts)
        ep = _LocalEpisode(docs)
        listing = "\n".join(
            f"- {d['doc_id']}: {d['sentences'][0]['text'][:100]} ({len(d['sentences'])} câu)"
            for d in docs if d.get("sentences")
        )
        user_msg = (
            f"Yêu cầu: {request}\n"
            f"Ngân sách đọc: {ep.budget} câu.\n\nDanh sách văn bản:\n{listing}"
        )
        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        agent_srv = self.config.agent_server or self.config.think_server
        agent_mdl = self.config.agent_model or self.config.think_model
        last_text = ""

        for turn in range(max_turns):
            out = self.chat(
                msgs,
                temperature=0.0,
                max_tokens=max_tokens,
                enable_thinking=True,
                tools=AGENT_TOOL_SCHEMAS,
                server=agent_srv,
                model=agent_mdl,
                stage=f"agent_turn_{turn + 1}",
                call_logs=call_logs,
            )
            calls = out["tool_calls"]
            content = out["content"]
            if not calls:
                content, parsed = _parse_tool_call_text(content)
                if parsed:
                    calls = [{"id": f"call_{turn + 1}", "function": parsed}]
            if not calls:
                last_text = content
                msgs.append({"role": "assistant", "content": content})
                break

            tool_msgs: list[dict[str, Any]] = []
            assistant_calls: list[dict[str, Any]] = []
            for ci, c in enumerate(calls):
                fn_obj = c.get("function") or {}
                fname = fn_obj.get("name", "")
                raw_args = fn_obj.get("arguments") or "{}"
                args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False)
                cid = c.get("id") or f"call_{turn + 1}_{ci + 1}"
                assistant_calls.append({"id": cid, "type": "function", "function": {"name": fname, "arguments": args_str}})
                try:
                    args = json.loads(args_str) if isinstance(args_str, str) else args_str
                except json.JSONDecodeError:
                    args = {}
                tool_out = ep.call(fname, args if isinstance(args, dict) else {})
                tool_msgs.append({"role": "tool", "content": tool_out, "tool_call_id": cid})
            msgs.append({"role": "assistant", "content": content, "tool_calls": assistant_calls})
            msgs.extend(tool_msgs)
            if ep.submitted:
                break

        summary = strip_artifacts(clean_special(ep.summary or last_text))
        if self.config.detokenize:
            summary = detokenize(summary)
        return {
            "summary": summary.strip(),
            "submitted": ep.submitted,
            "calls": ep.calls,
            "n_tool_errors": ep.n_errors,
            "evidence_ids": ep.marked,
            "read_ids": ep.read_ids,
        }
