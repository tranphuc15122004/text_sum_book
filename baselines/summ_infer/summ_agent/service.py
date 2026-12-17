"""Dịch vụ tóm tắt nhiều cỡ model (vd 0.6B / 1.7B / 8B), mỗi model một server vLLM.

    from summ_agent.service import SummService
    svc = SummService("models.json")
    r = svc.summarize([text], size="1.7b", request="tóm tắt 3 câu", style="journalism")
    r = svc.summarize([text])                       # size mặc định trong cấu hình
    r = svc.summarize_agent([text], size="8b")      # cần một entry có "agent": true
    print(r["summary"], r["model_size"], r["latency_s"])

Cấu hình models.json:
{
  "default": "8b",
  "fallback": ["8b", "1.7b", "0.6b"],          # thứ tự thử khi model được chọn không trả lời
  "models": {
    "0.6b": {"server": "http://localhost:8106", "model": "summ-0.6b"},
    "1.7b": {"server": "http://localhost:8117", "model": "summ-1.7b"},
    "8b":   {"server": "http://localhost:8180", "model": "summ-8b"},
    "8b-agent": {"server": "http://localhost:8181", "model": "summ-8b-agent", "agent": true}
  }
}
Mỗi entry có thể thêm "reasoning_effort" (gpt-oss), "timeout", "enable_thinking" (agent cũ train với false).
Model chat TỔNG QUÁT (cho yêu cầu tự do / định dạng có cấu trúc, vd prompt nghị trường): entry có "general": true, vd
    "general": {"server": "http://localhost:8190", "model": "qwen3-8b", "general": true, "template": "prompts/nghi_truong.txt"}
-> svc.summarize_general(...) hoặc svc.summarize_auto(...) (tự chọn: chỉ có độ dài/văn phong -> model đã huấn luyện;
   có yêu cầu tự do hoặc structured=True -> model tổng quát với prompt sản phẩm).

Kiểm chứng rồi thử lại (mặc định bật; khoá "verify" trong models.json hoặc tham số verify=... mỗi lần gọi):
  "verify": {"enabled": true, "max_attempts": 3, "retry_temperature": 0.7, "max_unsupported": 0,
             "require": null, "grow_max_tokens": 1.5}
  -> lần 1 sinh theo temperature yêu cầu (mặc định 0); không đạt (thiếu kế hoạch, sai độ dài, bị cắt, có số liệu/tên
     không có trong văn bản gốc, agent không nộp bài) thì sinh lại với temperature 0.7 (bị cắt thì tăng max_tokens);
     trả bản đạt đầu tiên, hoặc bản tốt nhất nếu không bản nào đạt. Kết quả có trường "verification".
  require = danh sách tiêu chí (xem verify.py); null = mặc định theo loại yêu cầu.

Văn bản dài (khoá "long_doc"): {"enabled": true, "max_syllables": 4000, "chunk_syllables": 3000}
  Tổng độ dài vượt max_syllables (~6k token, độ dài lúc train) hoặc server báo vượt --max-model-len
  -> tóm tắt phân cấp: chia văn bản theo câu thành các đoạn ~chunk_syllables âm tiết, tóm tắt từng đoạn,
     rồi tóm tắt các bản tóm tắt đoạn (như tóm tắt đa văn bản) theo yêu cầu gốc. Áp dụng cho summarize().

System One (khoá "decider", cần server mô hình quyết định của jev_decide; xem decide.py):
  "decider": {"url": "http://localhost:8300", "api_key": null, "timeout": 10,
              "faithful": true, "faithful_threshold": 0.5, "support_k": 3,
              "route": true, "route_min_conf": 0.6}
  "cascade": {"enabled": false, "order": ["1.7b", "8b", "14b"], "accept": 0.8}
  - faithful: thêm tiêu chí 'faithful' vào kiểm chứng (từng câu tóm tắt được câu nguồn hỗ trợ); không đạt -> sinh lại
    như các tiêu chí khác; MBR tự chỉ chọn trong các bản đạt.
  - route: summarize_auto hỏi System One yêu cầu thuộc loại nào thay cho luật is_free_form (luật vẫn dùng khi System One
    không trả lời hoặc chưa đủ tin cậy).
  - cascade: summarize() không truyền size -> thử model nhỏ trước; chỉ lên model lớn hơn khi bản tóm tắt không đạt
    kiểm chứng hoặc P(trung thực) của câu kém nhất < accept.
  Không có "decider" hoặc url rỗng -> hành vi giống hệt bản cũ.

Kho văn bản pháp luật ("legal_kb": "/data/legal_kb.sqlite", dựng bằng scripts/legal_build_kb.py của jev_decide):
  summarize_legal không truyền status -> lấy tình trạng hiệu lực của văn bản (theo số hiệu) từ kho, kèm ngày ảnh chụp.
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import re
import socket
import urllib.error

from .client import ContextLengthError, RequestError, SummClient
from . import decide as _decide

_SERVER_ERRORS = (urllib.error.URLError, ConnectionError, TimeoutError, socket.timeout, json.JSONDecodeError)
from .textutils import split_sentences
from .verify import build_review, check
from .decoding import (DEFAULT_LENGTH_TARGET, DEFAULT_MBR, mbr_pick, next_request, target_of, tolerance,
                       trim_to)
from .length_control import count_units

DEFAULT_VERIFY = {"enabled": True, "max_attempts": 3, "retry_temperature": 0.7, "max_unsupported": 0,
                  "require": None, "grow_max_tokens": 1.5, "max_attempts_long": 1}
# max_attempts_long: số lần sinh cho MỖI PHẦN của văn bản pháp luật dài (chia theo chương). Sinh lại cả chục phần tốn
# nhiều phút mà phần khó vẫn hay trượt; trả bản tốt nhất kèm "review" (đúng câu / lỗi cần xem) cho người duyệt.
DEFAULT_DECIDER = {"url": None, "api_key": None, "timeout": 10, "model": None, "faithful": True,
                   "faithful_threshold": 0.5, "support_k": 3, "route": True, "route_min_conf": 0.6}
DEFAULT_CASCADE = {"enabled": False, "order": ["1.7b", "8b", "14b"], "accept": 0.8}
def _role(m: dict) -> str:
    return "agent" if m.get("agent") else ("general" if m.get("general") else "think")


# từ ngữ không mang yêu cầu riêng: bỏ đi rồi xem còn gì -> còn nội dung thì là yêu cầu tự do
_FILLER = re.compile(r"\b(?:hãy|giúp|cho|tôi|mình|em|anh|chị|bạn|vui lòng|làm ơn|tóm tắt|tóm lược|văn bản|đoạn văn|"
                     r"bài viết|bài|tài liệu|nội dung|này|sau|dưới đây|trên|thành|bằng|trong|vào|với|khoảng|tầm|"
                     r"chừng|không quá|tối đa|dưới|ít nhất|đúng|gồm|từ|đến|câu|chữ|ngắn gọn|ngắn|giúp tôi|nhé|ạ)\b", re.I)


def is_free_form(request: str) -> bool:
    """True nếu yêu cầu có nội dung ngoài độ dài (trọng tâm, cách trình bày...) -> model đã huấn luyện không làm được."""
    if not request or not request.strip():
        return False
    rest = re.sub(r"\d+\s*(?:[-–]\s*\d+)?", " ", request.lower())
    rest = _FILLER.sub(" ", rest)
    rest = re.sub(r"[^\wà-ỹ]+", " ", rest).split()
    return len(rest) >= 2


DEFAULT_LONG_DOC = {"enabled": True, "max_syllables": 4000, "chunk_syllables": 3000,
                    "max_depth": 3,            # số tầng tóm tắt tối đa (tầng sau phải ngắn hơn tầng trước >= 20%)
                    "part_sections": "2-4",    # số mục cho bản tóm tắt có cấu trúc của TỪNG ĐOẠN
                    "part_mode": "structured", # "think": các đoạn (trừ đoạn đầu) tóm tắt văn xuôi với độ dài part_length
                    "part_length": "khoảng 150 từ",
                    "parallel": 8,             # số đoạn gửi server cùng lúc (vLLM tự gộp batch)
                    "part_max_tokens": 1536,   # đầu ra tối đa cho bản tóm tắt TỪNG ĐOẠN (ngắn hơn -> nhanh hơn)
                    "part_attempts": 1}        # số lần thử cho từng đoạn (bản cuối vẫn theo cấu hình verify)
_DEFAULT_MAX_TOKENS = {"summarize": 3072, "extract": 2048, "summarize_agent": 2048, "summarize_general": 3072,
                       "summarize_structured": 3072, "summarize_legal": 3072}


class SummService:
    def __init__(self, config: str | dict, health_ttl: float = 30.0):
        cfg = json.loads(Path(config).read_text(encoding="utf-8")) if isinstance(config, (str, Path)) else dict(config)
        self.models: dict = cfg["models"]
        self.default = cfg.get("default") or next(iter(self.models))
        self.fallback = cfg.get("fallback", [])
        self.verify_cfg = {**DEFAULT_VERIFY, **cfg.get("verify", {})}
        self.long_cfg = {**DEFAULT_LONG_DOC, **cfg.get("long_doc", {})}
        self.length_target_cfg = {**DEFAULT_LENGTH_TARGET, **cfg.get("length_target", {})}
        self.mbr_cfg = {**DEFAULT_MBR, **cfg.get("mbr", {}), "enabled": bool(cfg.get("mbr", {}).get("enabled", False))}
        self.decide_cfg = {**DEFAULT_DECIDER, **(cfg.get("decider") or {})}
        self.cascade_cfg = {**DEFAULT_CASCADE, **(cfg.get("cascade") or {})}
        self.legal_kb = None
        if cfg.get("legal_kb"):  # kho văn bản SQLite (jev_decide scripts/legal_build_kb.py)
            from .legal_kb import LegalKB
            self.legal_kb = LegalKB(cfg["legal_kb"])
        dc = self.decide_cfg
        self.decider = _decide.Decider(dc["url"], dc["api_key"], dc["timeout"], dc["model"]) if dc["url"] else None
        self._dcfg = {"decider": self.decider, "threshold": dc["faithful_threshold"], "k": dc["support_k"]} \
            if self.decider and dc["faithful"] else None
        self.health_ttl = health_ttl
        self._health: dict[str, tuple[float, bool]] = {}
        self._clients = {
            name: SummClient(m["server"], m["model"], timeout=m.get("timeout", 600), reasoning_effort=m.get("reasoning_effort"),
                             sampling=m.get("sampling"), detok=m.get("detokenize", True))
            for name, m in self.models.items()}

    # ------------------------------------------------------------ trạng thái
    def healthy(self, size: str) -> bool:
        """GET /v1/models; kết quả được nhớ health_ttl giây để không kiểm tra lại mỗi request."""
        now = time.time()
        if size in self._health and now - self._health[size][0] < self.health_ttl:
            return self._health[size][1]
        url = self.models[size]["server"].rstrip("/")
        url = (url if url.endswith("/v1") else url + "/v1") + "/models"
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                ok = r.status == 200
        except Exception:  # noqa: BLE001
            ok = False
        self._health[size] = (now, ok)
        return ok

    def status(self) -> dict:
        return {name: {"healthy": self.healthy(name), "role": _role(m), "server": m["server"]}
                for name, m in self.models.items()}

    def decider_status(self) -> dict:
        """System One: đã cấu hình chưa, còn trả lời không (GET /health), số lần gọi / lỗi từ lúc chạy."""
        if not self.decider:
            return {"configured": False}
        url = self.decider.url.rsplit("/v1/systemone", 1)[0] + "/health"
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                info = json.loads(r.read().decode())
            ok = info.get("status") == "ok"
        except (urllib.error.URLError, OSError, ValueError):
            ok, info = False, {}
        return {"configured": True, "url": self.decider.url, "healthy": ok, "model": info.get("model"),
                "faithful": bool(self._dcfg), "threshold": self.decide_cfg["faithful_threshold"],
                "route": bool(self.decide_cfg.get("route")), "stats": dict(self.decider.stats)}

    def check_summary(self, texts, summary: str, kind: str = "auto") -> dict:
        """Kiểm một bản tóm tắt CÓ SẴN (do sản phẩm khác, người viết, hay model ngoài sinh) so với văn bản nguồn, không
        sinh lại: System One kiểm trung thực từng câu; văn bản pháp luật thêm legal_facts. kind: auto | summarize |
        summarize_legal (auto: văn bản có các "Điều N." -> pháp luật). Trả {"kind", "verification", "review"}."""
        texts = [texts] if isinstance(texts, str) else [t for t in texts if t and t.strip()]
        src = "\n\n".join(texts)
        if kind == "auto":
            kind = "summarize_legal" if len(_decide.articles_of(src)) >= 2 else "summarize"
        v: dict = {"failed": [], "notes": []}
        if self._dcfg and summary.strip():
            f = _decide.faithful_check(self.decider, summary, src, None, self._dcfg["threshold"], self._dcfg["k"])
            if f is None:
                v["notes"].append("System One không trả lời: chưa kiểm trung thực")
            else:
                v["faithful"] = f
                if f["min"] < self._dcfg["threshold"]:
                    v["failed"].append("faithful")
        elif not self._dcfg:
            v["notes"].append("chưa cấu hình System One (decider): chưa kiểm trung thực")
        if kind == "summarize_legal" and summary.strip():
            from .legal_facts import check_legal_facts
            lf = check_legal_facts(summary, src)
            v["legal_facts"] = lf
            if lf["n_loi"]:
                v["failed"].append("legal_facts")
        v["passed"] = not v["failed"] and bool(summary.strip())
        if not summary.strip():
            v["failed"].append("nonempty")
        return {"kind": kind, "verification": v, "review": build_review(kind, v, list(v["notes"]))}

    def _order(self, size: str | None, role: str, allow_fallback: bool) -> list[str]:
        if size is None:  # mặc định của đúng loại model
            size = self.default if _role(self.models.get(self.default, {})) == role else \
                next((s for s, m in self.models.items() if _role(m) == role), None)
            if size is None:
                raise ValueError(f'cấu hình chưa có model loại "{role}"')
        if size not in self.models:
            raise ValueError(f"không có model '{size}'. Có: {list(self.models)}")
        order = [size] + ([s for s in self.fallback if s != size] if allow_fallback else [])
        if allow_fallback:  # thêm mọi model cùng loại chưa có trong danh sách dự phòng
            order += [s for s, m in self.models.items() if _role(m) == role and s not in order]
        return [s for s in order if s in self.models and _role(self.models[s]) == role]

    def _attempts(self, client, fn_name, texts, kw, vcfg, ltcfg=None, mbrcfg=None):
        """Sinh -> kiểm chứng -> sinh lại; trả bản đạt đầu tiên hoặc bản tốt nhất.
        mbrcfg: sinh n bản, chọn bản đồng thuận trong các bản đạt. ltcfg: bám độ dài đích (xem decoding.py)."""
        kw = dict(kw)
        if mbrcfg and mbrcfg.get("enabled") and fn_name == "summarize":
            res, v, history = self._mbr(client, texts, kw, vcfg, mbrcfg)
        else:
            best, history = None, []
            n = max(1, int(vcfg["max_attempts"])) if vcfg["enabled"] else 1
            for k in range(n):
                res = getattr(client, fn_name)(texts, **kw)
                v = check(fn_name, res, texts, vcfg["require"], vcfg["max_unsupported"], decide=self._dcfg)
                history.append(v["failed"])
                if best is None or v["rank"] > best[1]["rank"]:
                    best = (res, v)
                if v["passed"]:
                    break
                kw["temperature"] = vcfg["retry_temperature"]  # lần sau lấy mẫu để có đầu ra khác
                if "not_truncated" in v["failed"]:
                    kw["max_tokens"] = int(kw.get("max_tokens", _DEFAULT_MAX_TOKENS.get(fn_name, 3072)) * vcfg["grow_max_tokens"])
            res, v = best
        if ltcfg and ltcfg.get("enabled") and fn_name == "summarize":
            res, v = self._length_target(client, texts, kw, vcfg, ltcfg, res, v)
        res["verification"] = {"passed": v["passed"], "failed": v["failed"], "attempts": len(history),
                               "history": history, **{k: v[k] for k in ("length_compliance", "unsupported", "faithful", "legal_facts") if k in v}}
        res["review"] = build_review(fn_name, res["verification"])
        return res

    def _mbr(self, client, texts, kw, vcfg, mcfg):
        """1 bản greedy + (n-1) bản lấy mẫu; chọn bản đồng thuận (ROUGE) trong các bản đạt kiểm chứng."""
        from concurrent.futures import ThreadPoolExecutor

        n = max(1, int(mcfg["n"]))
        kws = [dict(kw, temperature=0.0)] + [dict(kw, temperature=mcfg["temperature"]) for _ in range(n - 1)]
        with ThreadPoolExecutor(max(1, min(n, int(mcfg.get("parallel", n))))) as ex:
            outs = list(ex.map(lambda k: client.summarize(texts, **k), kws))
        checks = [check("summarize", r, texts, vcfg["require"], vcfg["max_unsupported"], decide=self._dcfg) for r in outs]
        ok = [i for i, c in enumerate(checks) if c["passed"]] or \
             [max(range(n), key=lambda i: checks[i]["rank"])]
        pick = ok[mbr_pick([outs[i]["summary"] for i in ok], mcfg.get("metric", "rouge2"))]
        res = outs[pick]
        res["mbr"] = {"n": n, "n_passed": len([c for c in checks if c["passed"]]), "picked": pick,
                      "picked_is_greedy": pick == 0}
        return res, checks[pick], [c["failed"] for c in checks]

    def _length_target(self, client, texts, kw, vcfg, cfg, res, v):
        """Gọi lại với yêu cầu độ dài hiệu chỉnh tới khi lệch đích <= dung sai; giữ bản gần đích nhất trong các bản
        đạt các tiêu chí khác (không tính 'length', vì đích chặt hơn khoảng cho phép)."""
        spec = res.get("length_request")
        target = target_of(spec)
        if not target:
            return res, v
        tol = tolerance(target, cfg)
        req_others = [c for c in (vcfg["require"] or []) if c != "length"] or None
        def dev(r):
            return abs(count_units(r["summary"], "word") - target)
        trace = [{"asked": target, "got": count_units(res["summary"], "word")}]
        best, best_v, asked = res, v, target
        for _ in range(int(cfg["max_rounds"])):
            if dev(best) <= tol:
                break
            asked = next_request(asked, target, trace[-1]["got"], cfg)
            r = client.summarize(texts, **{**kw, "length": f"khoảng {asked} từ", "temperature": 0.0})
            r["length_request"] = spec  # báo cáo / kiểm chứng theo yêu cầu gốc
            c = check("summarize", r, texts, req_others, vcfg["max_unsupported"], decide=self._dcfg)
            trace.append({"asked": asked, "got": count_units(r["summary"], "word"), "passed": c["passed"]})
            if c["passed"] and dev(r) < dev(best):
                best, best_v = r, check("summarize", r, texts, vcfg["require"], vcfg["max_unsupported"], decide=self._dcfg)
        if cfg.get("trim") and count_units(best["summary"], "word") > target + tol:
            cut = trim_to(best["summary"], target)
            if cut != best["summary"]:
                best = {**best, "summary": cut, "trimmed": True}
                best_v = check("summarize", best, texts, vcfg["require"], vcfg["max_unsupported"], decide=self._dcfg)
        best["n_units"] = count_units(best["summary"], spec["unit"])
        best["length_target"] = {"target": target, "tol": round(tol, 1), "final": count_units(best["summary"], "word"),
                                 "rounds": trace}
        return best, best_v

    def _call(self, size, role, allow_fallback, fn_name, *args, verify=None, length_target=None, mbr=None, **kw):
        vcfg = dict(self.verify_cfg)
        ltcfg = self._opt(self.length_target_cfg, length_target)
        mbrcfg = self._opt(self.mbr_cfg, mbr)
        if verify is False:
            vcfg["enabled"] = False
        elif isinstance(verify, dict):
            vcfg.update(verify)
        tried, last_err = [], None
        for s in self._order(size, role, allow_fallback):
            if not self.healthy(s):
                tried.append(f"{s}: không phản hồi")
                continue
            t0 = time.time()
            try:
                res = self._attempts(self._clients[s], fn_name, args[0], kw, vcfg, ltcfg, mbrcfg)
            except (ContextLengthError, RequestError):
                raise  # lỗi do request (vd văn bản quá dài), không phải server hỏng -> không chuyển model
            except _SERVER_ERRORS as e:  # CHỈ lỗi mạng / server mới coi là model hỏng; lỗi code thì báo thẳng
                self._health[s] = (time.time(), False)
                tried.append(f"{s}: {type(e).__name__}: {e}"[:200])
                last_err = e
                continue
            res.update(model_size=s, latency_s=round(time.time() - t0, 3), tried=tried)
            return res
        raise RuntimeError(f"không model nào trả lời được ({'; '.join(tried) or 'không có model phù hợp'})") from last_err

    def _long_cfg(self, size) -> dict:
        """Cấu hình long_doc chung, ghi đè bởi "long_doc" của entry model (vd model đã train ngữ cảnh dài bằng YaRN
        đặt max_syllables lớn để ít chia đoạn)."""
        entry = self.models.get(size or self.default, {})
        return {**self.long_cfg, **(entry.get("long_doc") or {})}

    @staticmethod
    def _opt(base: dict, override) -> dict:
        """Ghép cấu hình mặc định với tham số mỗi lần gọi: True/False bật/tắt, dict ghi đè, None giữ nguyên."""
        cfg = dict(base)
        if override is True:
            cfg["enabled"] = True
        elif override is False:
            cfg["enabled"] = False
        elif isinstance(override, dict):
            cfg.update({"enabled": True, **override})
        return cfg

    # ------------------------------------------------------------ API
    def summarize(self, texts, size: str | None = None, allow_fallback: bool = True, long_doc=None, **kw) -> dict:
        """Chế độ think. kw: request, style, persona, domain, length, temperature, max_tokens,
        verify (dict ghi đè cấu hình, hoặc False để tắt kiểm chứng). long_doc: dict ghi đè / False để tắt.
        length_target: True/dict -> bám sát độ dài đích N của "khoảng N từ" (xem decoding.py).
        mbr: True/dict -> sinh n bản, chọn bản đồng thuận ROUGE. Văn bản dài: cả hai chỉ áp dụng cho bản cuối."""
        if size is None and self.cascade_cfg.get("enabled") and kw.pop("_cascade", True):
            return self._summarize_cascade(texts, allow_fallback, long_doc, kw)
        kw.pop("_cascade", None)
        lcfg = self._long_cfg(size)
        if long_doc is False:
            lcfg["enabled"] = False
        elif isinstance(long_doc, dict):
            lcfg.update(long_doc)
        n_syl = sum(len(t.split()) for t in texts)
        t0 = time.time()
        if lcfg["enabled"] and n_syl > lcfg["max_syllables"]:
            res = self._summarize_long(texts, size, allow_fallback, lcfg, kw, reason=f"{n_syl} âm tiết > {lcfg['max_syllables']}")
            res["latency_s"] = round(time.time() - t0, 3)  # tổng thời gian mọi đoạn, không chỉ lần gọi cuối
            return res
        try:
            return self._call(size, "think", allow_fallback, "summarize", texts, **kw)
        except ContextLengthError:
            if not lcfg["enabled"]:
                raise
            res = self._summarize_long(texts, size, allow_fallback, lcfg, kw, reason="server báo vượt độ dài ngữ cảnh")
            res["latency_s"] = round(time.time() - t0, 3)
            return res

    def _summarize_cascade(self, texts, allow_fallback, long_doc, kw) -> dict:
        """Model nhỏ trước; lên model lớn khi chưa đạt kiểm chứng hoặc System One chưa đủ tin bản tóm tắt trung thực."""
        order = [s for s in self.cascade_cfg["order"] if s in self.models and _role(self.models[s]) == "think"]
        if not order:
            raise ValueError("cascade.order không có model chế độ think nào trong models")
        accept, trace, best = float(self.cascade_cfg["accept"]), [], None
        for s in order:
            try:
                res = self.summarize(texts, size=s, allow_fallback=False, long_doc=long_doc, _cascade=False, **kw)
            except (ContextLengthError, RequestError):
                raise
            except RuntimeError as e:  # server của cỡ này không trả lời -> thử cỡ tiếp theo
                trace.append({"size": s, "error": str(e)[:200]})
                continue
            v = res.get("verification") or {"passed": True}
            f = (v.get("faithful") or {}).get("min")
            ok = v.get("passed", True) and (f is None or f >= accept)
            trace.append({"size": s, "passed": v.get("passed", True), "faithful_min": f, "accepted": ok,
                          "latency_s": res.get("latency_s")})
            key = (v.get("passed", True), -1 if f is None else f)
            if best is None or key > best[0]:
                best = (key, res)
            if ok:
                break
        if best is None:
            raise RuntimeError(f"cascade: không model nào trả lời được ({trace})")
        res = best[1]
        res["cascade"] = {"order": order, "accept": accept, "trace": trace, "picked": res.get("model_size")}
        return res

    @staticmethod
    def _parallel(fn, items, lcfg):
        """Gọi fn cho từng đoạn, tối đa lcfg['parallel'] đoạn cùng lúc; giữ đúng thứ tự; lỗi ở đoạn nào thì ném ra."""
        from concurrent.futures import ThreadPoolExecutor

        n = max(1, min(int(lcfg.get("parallel", 1)), len(items)))
        if n == 1:
            return [fn(x) for x in items]
        with ThreadPoolExecutor(n) as ex:
            return list(ex.map(fn, items))

    @staticmethod
    def _pack(texts, chunk_syllables):
        """Gom các văn bản ngắn liên tiếp thành nhóm <= chunk_syllables âm tiết (để tầng sau ÍT đoạn hơn tầng trước)."""
        groups, cur, n = [], [], 0
        for t in texts:
            w = len(t.split())
            if cur and n + w > chunk_syllables:
                groups.append("\n\n".join(cur))
                cur, n = [], 0
            cur.append(t)
            n += w
        if cur:
            groups.append("\n\n".join(cur))
        return groups

    @staticmethod
    def _fit_budget(texts, budget):
        """Cắt bớt từng phần theo tỉ lệ (giữ các câu đầu) để tổng <= budget âm tiết."""
        tot = sum(len(t.split()) for t in texts)
        if tot <= budget:
            return texts
        out = []
        for t in texts:
            keep = max(20, int(len(t.split()) * budget / tot))
            acc, n = [], 0
            for sent in split_sentences(t):
                w = len(sent.split())
                if acc and n + w > keep:
                    break
                acc.append(sent)
                n += w
            out.append(" ".join(acc))
        return out

    @staticmethod
    def _chunks(texts, chunk_syllables):
        out = []
        for t in texts:
            cur, n = [], 0
            for s in split_sentences(t):
                w = len(s.split())
                if cur and n + w > chunk_syllables:
                    out.append(" ".join(cur))
                    cur, n = [], 0
                cur.append(s)
                n += w
            if cur:
                out.append(" ".join(cur))
        return out

    def _summarize_long(self, texts, size, allow_fallback, lcfg, kw, reason, depth=0):
        """Tóm tắt phân cấp: từng đoạn -> tóm tắt các bản tóm tắt đoạn theo yêu cầu gốc."""
        chunks = self._chunks(texts, lcfg["chunk_syllables"])
        part_kw = {k: v for k, v in kw.items() if k in ("style", "persona", "domain", "temperature")}
        part_kw["max_tokens"] = lcfg["part_max_tokens"]
        part_kw["verify"] = {**(kw.get("verify") or {}), "max_attempts": lcfg["part_attempts"]} \
            if kw.get("verify") is not False else False
        try:  # bản tóm tắt từng đoạn: giữ văn phong, không ép độ dài; gửi song song
            parts = [r["summary"] for r in self._parallel(
                lambda c: self._call(size, "think", allow_fallback, "summarize", [c], **part_kw), chunks, lcfg)]
        except ContextLengthError:  # đoạn vẫn vượt ngữ cảnh của server -> chia nhỏ gấp đôi
            if lcfg["chunk_syllables"] < 200:
                raise
            smaller = {**lcfg, "chunk_syllables": lcfg["chunk_syllables"] // 2,
                       "max_syllables": min(lcfg["max_syllables"], lcfg["chunk_syllables"] // 2)}
            return self._summarize_long(texts, size, allow_fallback, smaller, kw, reason=reason + " (chia nhỏ hơn)",
                                        depth=depth)
        part_texts = [p for p in parts if p.strip()]
        n_in, n_out = sum(len(t.split()) for t in texts), sum(len(p.split()) for p in part_texts)
        if n_out > lcfg["max_syllables"] and depth + 1 < lcfg.get("max_depth", 3) and n_out < 0.8 * n_in:
            # vẫn quá dài nhưng đã ngắn đi rõ rệt -> thêm một tầng, gom các bản tóm tắt đoạn thành ít nhóm hơn
            res = self._summarize_long(self._pack(part_texts, lcfg["chunk_syllables"]), size, allow_fallback, lcfg, kw,
                                       reason="tầng tiếp theo", depth=depth + 1)
        else:
            part_texts = self._fit_budget(part_texts, lcfg["max_syllables"])  # không giảm được nữa -> cắt vừa ngân sách
            final_kw = dict(kw)
            final_kw["verify"] = {**(kw.get("verify") or {}), "require": ["nonempty", "plan", "not_truncated", "length"]} \
                if kw.get("verify") is not False else False
            res = self._call(size, "think", allow_fallback, "summarize", part_texts, **final_kw)
            # kiểm chi tiết không có nguồn và độ trung thực từng câu so với VĂN BẢN GỐC (không phải bản tóm tắt đoạn)
            if kw.get("verify") is not False:
                req = ["supported"] + (["faithful"] if self._dcfg else [])
                v = check("summarize", res, texts, req, self.verify_cfg["max_unsupported"], decide=self._dcfg)
                res["verification"]["unsupported"] = v.get("unsupported", [])
                if "faithful" in v:
                    res["verification"]["faithful"] = v["faithful"]
                bad = [f for f in v["failed"] if f not in res["verification"]["failed"]]
                if bad:
                    res["verification"]["passed"] = False
                    res["verification"]["failed"] = res["verification"]["failed"] + bad
                res["review"] = build_review("summarize", res["verification"],
                                             ["văn bản dài: tóm tắt phân cấp, kiểm chứng so với văn bản gốc"])
        res["long_doc"] = {"reason": reason, "n_chunks": len(chunks), "partial_summaries": parts}
        return res

    def extract(self, texts, size: str | None = None, allow_fallback: bool = True, long_doc=None, **kw) -> dict:
        """Trích chọn câu. kw: n_sentences, request.
        Văn bản dài (> max_syllables hoặc server báo vượt ngữ cảnh): 2 vòng — trích từng đoạn (song song),
        rồi trích lần cuối trên tập câu ứng viên. Kết quả vẫn là câu NGUYÊN VĂN của văn bản gốc."""
        lcfg = self._long_cfg(size)
        if long_doc is False:
            lcfg["enabled"] = False
        elif isinstance(long_doc, dict):
            lcfg.update(long_doc)
        n_syl = sum(len(t.split()) for t in texts)
        if not (lcfg["enabled"] and n_syl > lcfg["max_syllables"]):
            try:
                return self._call(size, "think", allow_fallback, "extract", texts, **kw)
            except ContextLengthError:
                if not lcfg["enabled"]:
                    raise
        return self._extract_long(texts, size, allow_fallback, lcfg, kw)

    def _extract_long(self, texts, size, allow_fallback, lcfg, kw):
        from .textutils import norm

        t0 = time.time()
        chunks = self._chunks(texts, lcfg["chunk_syllables"])
        try:
            parts = self._parallel(lambda c: self._call(size, "think", allow_fallback, "extract", [c], **kw), chunks, lcfg)
        except ContextLengthError:
            if lcfg["chunk_syllables"] < 200:
                raise
            half = lcfg["chunk_syllables"] // 2
            return self._extract_long(texts, size, allow_fallback, {**lcfg, "chunk_syllables": half}, kw)
        cands = list(dict.fromkeys(s for p in parts for s in p.get("sentences", []) if s.strip()))
        if not cands:
            raise RuntimeError("không trích được câu nào từ các đoạn")
        pool = self._fit_budget([" ".join(cands)], lcfg["max_syllables"])[0] \
            if sum(len(s.split()) for s in cands) > lcfg["max_syllables"] else " ".join(cands)
        res = self._call(size, "think", allow_fallback, "extract", [pool], **kw)
        # đưa câu về thứ tự xuất hiện trong văn bản gốc
        order = {norm(s): i for i, s in enumerate(cands)}
        res["sentences"] = sorted(res.get("sentences", []), key=lambda s: order.get(norm(s), 10 ** 9))
        res["summary"] = "\n".join(res["sentences"])
        res["ids"] = None  # mã câu của vòng cuối không trùng mã câu văn bản gốc
        res["latency_s"] = round(time.time() - t0, 3)
        res["long_doc"] = {"n_chunks": len(chunks), "n_candidates": len(cands)}
        return res

    def summarize_legal(self, texts, size: str | None = None, allow_fallback: bool = True, **kw) -> dict:
        """Tóm tắt văn bản pháp luật (entry think có "legal": true; không có thì model think mặc định).
        kw: template (auto|tong_quan|theo_dieu|sua_doi), status (tình trạng hiệu lực từ cơ sở dữ liệu), request, verify.
        Văn bản dài: chia theo chương (mỗi phần giữ phần đầu có số hiệu), tóm tắt theo_dieu từng phần rồi GHÉP bằng
        luật (không gọi thêm model): một mục THÔNG TIN VĂN BẢN, các mục chương nối tiếp, một mục HIỆU LỰC THI HÀNH."""
        from .legal import split_long

        long_doc = kw.pop("long_doc", None)
        if kw.get("status") is None and self.legal_kb is not None:  # tình trạng hiệu lực lấy từ kho, không để model đoán
            from .legal import parse_legal
            so_hieu = parse_legal("\n\n".join(texts)).get("so_hieu")
            st = self.legal_kb.status_text(so_hieu) if so_hieu else None
            if st:
                kw["status"] = st
        if size is None:
            size = next((s for s, m in self.models.items() if _role(m) == "think" and m.get("legal")), None)
        lcfg = self._long_cfg(size)
        if long_doc is False:
            lcfg["enabled"] = False
        elif isinstance(long_doc, dict):
            lcfg.update(long_doc)
        text = "\n\n".join(texts)
        parts = split_long(text, lcfg["max_syllables"]) if lcfg["enabled"] else [text]
        if len(parts) == 1:
            return self._legal_review(self._call(size, "think", allow_fallback, "summarize_legal", [text], **kw))
        status = kw.get("status")
        tmpl = "sua_doi" if kw.get("template") == "sua_doi" else "theo_dieu"
        part_kw = dict(kw)
        if kw.get("verify") is not False:  # mỗi chương sinh ít lần hơn; phần trượt để người duyệt
            part_kw["verify"] = {**(kw.get("verify") or {}),
                                 "max_attempts": int(self.verify_cfg.get("max_attempts_long", 1))}
        res = self._parallel(lambda ip: self._call(size, "think", allow_fallback, "summarize_legal", [ip[1]],
                                                    **{**part_kw, "template": tmpl, "status": status if ip[0] == 0 else None}),
                             list(enumerate(parts)), lcfg)
        merged = self._merge_legal([r["summary"] for r in res])
        out = dict(res[0])
        out.update(summary=merged, long_doc={"n_parts": len(parts), "partial_summaries": [r["summary"] for r in res]},
                   verification=self._merge_verifications([r["verification"] for r in res]))
        return self._legal_review(out, n_parts=len(parts))

    def _legal_review(self, res: dict, n_parts: int = 1) -> dict:
        notes = []
        m = self.models.get(res.get("model_size") or res.get("model") or "", {})
        if not m.get("legal"):
            notes.append(f"model {res.get('model_size') or res.get('model')} chưa được huấn luyện cho văn bản pháp luật "
                         f'("legal": true trong models.json): dễ rút gọn làm mất điều kiện / phạm vi')
        if n_parts > 1:
            notes.append(f"văn bản dài: {n_parts} phần, mỗi phần sinh tối đa "
                         f"{int(self.verify_cfg.get('max_attempts_long', 1))} lần")
        res["review"] = build_review("summarize_legal", res.get("verification") or {"passed": True}, notes)
        return res

    @staticmethod
    def _merge_verifications(vs: list[dict]) -> dict:
        """Gộp kiểm chứng của các phần (văn bản dài chia theo chương): đạt khi mọi phần đạt; giữ chi tiết
        faithful (câu kém nhất qua mọi phần), legal_facts (cộng lỗi / cảnh báo), unsupported; ghi lỗi theo phần."""
        out = {"passed": all(v.get("passed", True) for v in vs),
               "failed": sorted({f for v in vs for f in v.get("failed", [])}),
               "by_part": [{"part": i, "passed": v.get("passed", True), "failed": v.get("failed", [])}
                           for i, v in enumerate(vs)]}
        fs = [v["faithful"] for v in vs if v.get("faithful")]
        if fs:
            n = sum(f["n"] for f in fs)
            out["faithful"] = {"min": min(f["min"] for f in fs), "n": n,
                               "mean": round(sum(f["mean"] * f["n"] for f in fs) / max(1, n), 4),
                               "low": [x for f in fs for x in f.get("low", [])]}
        lfs = [v["legal_facts"] for v in vs if v.get("legal_facts")]
        if lfs:
            merged = {"ok": all(x.get("ok", True) for x in lfs)}
            for key in ("n_loi", "n_canh_bao"):
                merged[key] = sum(x.get(key, 0) for x in lfs)
            for key in ("loi", "canh_bao", "issues"):
                items = [y for x in lfs for y in (x.get(key) or [])]
                if items:
                    merged[key] = items
            out["legal_facts"] = merged
        uns = [u for v in vs for u in (v.get("unsupported") or [])]
        if uns:
            out["unsupported"] = uns
        return out

    @staticmethod
    def _merge_legal(mds: list[str]) -> str:
        from .structured import sections_of

        first_info, status, body, effect = None, None, [], None
        for md in mds:
            for sct in sections_of(md):
                if sct["num"] is None:
                    continue
                t = sct["title"].upper()
                lines = sct["bullets"] + sct["text"]
                if "TÌNH TRẠNG" in t:
                    status = status or (sct["title"], lines)
                elif "THÔNG TIN" in t:
                    first_info = first_info or (sct["title"], lines)
                elif "HIỆU LỰC" in t:
                    effect = (sct["title"], lines)  # phần cuối chứa điều khoản thi hành
                else:
                    body.append((sct["title"], lines))
        secs = [x for x in (status, first_info) if x] + body + ([effect] if effect else [])
        return "\n\n---\n\n".join(f"**{i}. {t.upper()}**\n" + "\n".join(f"- {l}" for l in ls)
                                     for i, (t, ls) in enumerate(secs, 1))

    def summarize_structured(self, texts, size: str | None = None, allow_fallback: bool = True, **kw) -> dict:
        """Tóm tắt hành chính có cấu trúc bằng model ĐÃ HỌC nhiệm vụ này (entry think có "structured": true; nếu không
        entry nào khai báo thì thử model think mặc định). kw: n_sections, n_bullets, request, domain, verify."""
        long_doc = kw.pop("long_doc", None)
        if size is None:
            size = next((s for s, m in self.models.items() if _role(m) == "think" and m.get("structured")), None)
        lcfg = self._long_cfg(size)
        if long_doc is False:
            lcfg["enabled"] = False
        elif isinstance(long_doc, dict):
            lcfg.update(long_doc)
        n_syl = sum(len(t.split()) for t in texts)
        if lcfg["enabled"] and n_syl > lcfg["max_syllables"]:
            return self._structured_long(texts, size, allow_fallback, lcfg, kw, f"{n_syl} âm tiết > {lcfg['max_syllables']}")
        try:
            return self._call(size, "think", allow_fallback, "summarize_structured", texts, **kw)
        except ContextLengthError:
            if not lcfg["enabled"]:
                raise
            return self._structured_long(texts, size, allow_fallback, lcfg, kw, "server báo vượt độ dài ngữ cảnh")

    def _structured_long(self, texts, size, allow_fallback, lcfg, kw, reason, depth=0):
        """Văn bản dài: tóm tắt có cấu trúc từng đoạn (giữ số hiệu, ngày, số liệu) -> lấy nội dung các gạch đầu dòng
        làm 'văn bản' đầu vào -> tóm tắt có cấu trúc lần cuối theo yêu cầu gốc. Kiểm chứng lại với VĂN BẢN GỐC."""
        from .structured import metadata_report, plain_text, unsupported_in_md
        from .persona import unsupported_items

        chunks = self._chunks(texts, lcfg["chunk_syllables"])
        part_kw = {k: v for k, v in kw.items() if k in ("domain", "temperature")}
        part_kw["max_tokens"] = lcfg["part_max_tokens"]
        part_kw["n_sections"] = lcfg.get("part_sections", "2-4")  # bản tóm tắt đoạn phải NGẮN hơn đoạn rõ rệt
        part_kw["verify"] = {"require": ["nonempty", "not_degenerate", "plan", "metadata", "supported"],
                             "max_attempts": lcfg["part_attempts"]}
        try:
            think_kw = {k: v for k, v in part_kw.items() if k in ("domain", "temperature", "max_tokens", "verify")}
            think_kw["verify"] = {**(think_kw.get("verify") or {}), "require": ["nonempty", "not_degenerate", "supported"]}

            def one(ic):
                i, c = ic
                # đoạn ĐẦU luôn tóm tắt có cấu trúc (giữ tên, số hiệu, ngày, cơ quan ban hành); các đoạn sau có thể dùng
                # chế độ think với độ dài cố định (kiểm soát độ dài tốt hơn -> ít tầng hơn, nhanh hơn)
                if lcfg.get("part_mode", "structured") == "think" and i > 0:
                    return self._call(size, "think", allow_fallback, "summarize", [c],
                                      request=lcfg.get("part_length", "khoảng 150 từ"), style="administrative",
                                      **think_kw)["summary"]
                return plain_text(self._call(size, "think", allow_fallback, "summarize_structured", [c], **part_kw)["summary"])

            parts = self._parallel(one, list(enumerate(chunks)), lcfg)
        except ContextLengthError:
            if lcfg["chunk_syllables"] < 200:
                raise
            smaller = {**lcfg, "chunk_syllables": lcfg["chunk_syllables"] // 2,
                       "max_syllables": min(lcfg["max_syllables"], lcfg["chunk_syllables"] // 2)}
            return self._structured_long(texts, size, allow_fallback, smaller, kw, reason + " (chia nhỏ hơn)", depth)
        part_texts = [p for p in parts if p.strip()]
        n_in, n_out = sum(len(t.split()) for t in texts), sum(len(p.split()) for p in part_texts)
        if n_out > lcfg["max_syllables"] and depth + 1 < lcfg.get("max_depth", 3) and n_out < 0.8 * n_in:
            res = self._structured_long(self._pack(part_texts, lcfg["chunk_syllables"]), size, allow_fallback, lcfg, kw,
                                        "tầng tiếp theo", depth + 1)
        else:
            part_texts = self._fit_budget(part_texts, lcfg["max_syllables"])
            res = self._call(size, "think", allow_fallback, "summarize_structured", part_texts, **kw)
        # đối chiếu số hiệu / ngày / chi tiết với VĂN BẢN GỐC, không phải bản tóm tắt đoạn
        src = "\n".join(texts)
        res["metadata"] = metadata_report(res["summary"], src)
        bad = unsupported_in_md(res["summary"], src, unsupported_items)
        v = res.setdefault("verification", {"passed": True, "failed": []})
        v["unsupported"] = bad
        for name, cond in (("metadata", bool(res["metadata"]["wrong"])), ("supported", len(bad) > self.verify_cfg["max_unsupported"])):
            if cond and name not in v["failed"]:
                v["failed"] = v["failed"] + [name]
                v["passed"] = False
        inner = res.get("long_doc", {})
        res["long_doc"] = {"reason": reason, "n_chunks": len(chunks), "partial_summaries": parts,
                           "depth": inner.get("depth", depth) if inner else depth}
        return res

    def summarize_agent(self, texts, size: str | None = None, allow_fallback: bool = True, **kw) -> dict:
        """Chế độ B; chỉ dùng các entry có "agent": true."""
        if size is None:
            size = next((s for s, m in self.models.items() if m.get("agent")), None)
            if size is None:
                raise ValueError('cấu hình chưa có model chế độ B ("agent": true)')
        m = self.models.get(size, {})
        kw.setdefault("enable_thinking", m.get("enable_thinking", True))
        return self._call(size, "agent", allow_fallback, "summarize_agent", texts, **kw)

    def summarize_general(self, texts, request: str = "", size: str | None = None, allow_fallback: bool = True,
                          **kw) -> dict:
        """Model chat tổng quát + prompt sản phẩm (entry "general": true). kw: template, temperature, max_tokens, verify."""
        name = size or next((s for s, m in self.models.items() if _role(m) == "general"), None)
        if name is None:
            raise ValueError('cấu hình chưa có model tổng quát ("general": true)')
        m = self.models[name]
        if "template" not in kw and m.get("template"):
            tp = Path(m["template"])
            tp = tp if tp.is_absolute() or tp.exists() else Path(__file__).parent / tp
            kw["template"] = tp.read_text(encoding="utf-8")
        kw.setdefault("enable_thinking", m.get("enable_thinking", False))
        return self._call(name, "general", allow_fallback, "summarize_general", texts, request=request, **kw)

    def summarize_auto(self, texts, request: str = "", style: str | None = None, structured: bool = False,
                       size: str | None = None, **kw) -> dict:
        """Tự định tuyến: yêu cầu chỉ gồm độ dài (+ style tham số) -> model đã huấn luyện (summarize);
        yêu cầu tự do, hoặc structured=True (bố cục hành chính Markdown) -> model tổng quát (summarize_general).
        Kết quả có "route" và "route_reason"."""
        has_general = any(_role(m) == "general" for m in self.models.values())
        free = is_free_form(request)
        decided = None
        if self.decider and self.decide_cfg["route"] and kw.pop("route", True):
            decided = _decide.route(self.decider, request, texts, float(self.decide_cfg["route_min_conf"]))
        else:
            kw.pop("route", None)
        if decided and decided["confident"]:
            r = decided["route"]
            if r == "trich_cau":
                res = self.extract(texts, request=request, **{k: v for k, v in kw.items() if k in ("verify", "n_sentences")})
                res.update(route="trained_extract", route_reason="System One: trích câu quan trọng", route_decision=decided)
                return res
            if r == "theo_dieu" and any(m.get("legal") for m in self.models.values()):
                legal_size = next(s for s, m in self.models.items() if m.get("legal"))
                res = self.summarize_legal(texts, size=legal_size, template="theo_dieu", request=request,
                                           **{k: v for k, v in kw.items() if k in ("status", "verify")})
                res.update(route="trained_legal", route_reason="System One: văn bản pháp luật, theo từng điều",
                           route_decision=decided)
                return res
            free = r == "trong_tam"
            structured = structured or r in ("bo_cuc", "theo_dieu")
        res = self._route_auto(texts, request, style, structured, size, free, has_general, kw)
        if decided is not None:
            res["route_decision"] = decided
            res["route_source"] = "system_one" if decided["confident"] else "luật (System One chưa đủ tin cậy)"
        else:
            res["route_source"] = "luật"
        return res

    def _route_auto(self, texts, request, style, structured, size, free, has_general, kw) -> dict:
        trained_structured = any(_role(m) == "think" and m.get("structured") for m in self.models.values())
        if structured and not free and trained_structured:  # bố cục hành chính bằng model đã học nhiệm vụ này
            res = self.summarize_structured(texts, request=request, **{k: v for k, v in kw.items()
                                                                       if k in ("n_sections", "n_bullets", "domain", "verify")})
            res.update(route="trained_structured", route_reason="bố cục hành chính (model đã học)")
            return res
        if (structured or free) and has_general:
            res = self.summarize_general(texts, request=request, **{k: v for k, v in kw.items()
                                                                     if k in ("template", "temperature", "max_tokens", "verify")})
            res.update(route="general", route_reason="định dạng có cấu trúc" if structured else "yêu cầu tự do")
            return res
        res = self.summarize(texts, size=size, request=request, style=style, **kw)
        res.update(route="trained", route_reason=("yêu cầu tự do nhưng chưa cấu hình model tổng quát -> chỉ áp dụng độ dài"
                                                  if (structured or free) else "chỉ có yêu cầu độ dài / văn phong"))
        return res
