#!/usr/bin/env python3
"""Lightweight OpenAI-compatible HTTP server for T4 smoke testing (Qwen/Qwen3-4B)."""
from __future__ import annotations

import argparse
import json
import signal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", default="Qwen/Qwen3-4B")
    ap.add_argument("--served-name", default="Qwen/Qwen3-4B")
    ap.add_argument("--port", type=int, default=18001)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--load-in-4bit", action="store_true", help="Load model in 4-bit NF4 via bitsandbytes (fits 7B/8B on T4)")
    args = ap.parse_args()

    print(f"Loading {args.model_id} (local_files_only=True, 4bit={args.load_in_4bit}) on T4...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model_id, local_files_only=True)
    load_kwargs = dict(
        local_files_only=True,
        torch_dtype=torch.float16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model_id, **load_kwargs).eval()
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def _send(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": args.served_name, "object": "model"}]})
                return
            self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send(404, {"error": "not found"})
                return
            try:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                messages = payload["messages"]
                max_tokens = int(payload.get("max_tokens", 1024))
                temp = float(payload.get("temperature", 0.0))
                ctk = payload.get("chat_template_kwargs") or {}
                enable_thinking = bool(ctk.get("enable_thinking", False))

                try:
                    prompt_out = tok.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        enable_thinking=enable_thinking,
                        return_dict=True,
                    )
                except TypeError:
                    prompt_out = tok.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                    )
                if hasattr(prompt_out, "get") and "input_ids" in prompt_out:
                    prompt_ids = list(prompt_out["input_ids"])
                elif isinstance(prompt_out, str):
                    prompt_ids = tok(prompt_out, add_special_tokens=False)["input_ids"]
                else:
                    prompt_ids = list(prompt_out)
                n_prompt = len(prompt_ids)
                if n_prompt + max_tokens > args.max_model_len:
                    self._send(
                        400,
                        {
                            "error": {
                                "message": (
                                    f"This model's maximum context length is {args.max_model_len} tokens. "
                                    f"However, you requested {n_prompt + max_tokens} tokens "
                                    f"({n_prompt} in the messages, {max_tokens} in the completion)."
                                ),
                                "type": "BadRequestError",
                            }
                        },
                    )
                    return

                with lock, torch.inference_mode():
                    input_tensor = torch.tensor([prompt_ids], device=model.device)
                    gen_kwargs = {
                        "max_new_tokens": max_tokens,
                        "pad_token_id": tok.pad_token_id or tok.eos_token_id,
                    }
                    if temp > 0:
                        gen_kwargs["do_sample"] = True
                        gen_kwargs["temperature"] = temp
                        gen_kwargs["top_p"] = float(payload.get("top_p", 0.9))
                    else:
                        gen_kwargs["do_sample"] = False
                    out_ids = model.generate(input_tensor, **gen_kwargs)
                gen_tokens = out_ids[0][n_prompt:].tolist()
                del input_tensor, out_ids
                if torch.cuda.is_available() and n_prompt > 2048:
                    torch.cuda.empty_cache()
                eos_id = tok.eos_token_id
                truncated = len(gen_tokens) >= max_tokens and (not gen_tokens or gen_tokens[-1] != eos_id)
                text = tok.decode(gen_tokens, skip_special_tokens=False)
                # Strip trailing eos token if present
                if tok.eos_token and text.endswith(tok.eos_token):
                    text = text[: -len(tok.eos_token)]
                self._send(
                    200,
                    {
                        "id": "t4-local",
                        "object": "chat.completion",
                        "model": args.served_name,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text.strip()},
                                "finish_reason": "length" if truncated else "stop",
                            }
                        ],
                        "usage": {
                            "prompt_tokens": n_prompt,
                            "completion_tokens": len(gen_tokens),
                            "total_tokens": n_prompt + len(gen_tokens),
                        },
                    },
                )
            except Exception as e:
                self._send(500, {"error": str(e)})

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    def _handle_term(*_):
        import threading
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, _handle_term)
    print(f"READY http://127.0.0.1:{args.port}/v1 (model={args.served_name}, 4bit={args.load_in_4bit})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
