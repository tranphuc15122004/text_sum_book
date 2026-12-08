"""Loopback generation for the pinned Qwen checkpoint on the local T4."""

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Condition, Thread
from time import perf_counter

import torch
from transformers import AutoModelForCausalLM


MODEL = 'Qwen/Qwen3-4B'
CONTEXT = 8192


@dataclass
class Request:
    payload: dict
    future: Future
    submitted: float


class QwenBatcher:
    def __init__(self, tokenizer, revision: str, batch_size: int):
        torch.set_num_threads(2)
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        root = Path.home() / '.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots'
        self.model = AutoModelForCausalLM.from_pretrained(
            root / revision, local_files_only=True, dtype=torch.float16,
            device_map={'': 'cuda:0'}, attn_implementation='sdpa',
        ).eval()
        self.device = self.model.device
        self.pad = tokenizer.pad_token_id
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])
        self.condition = Condition()
        self.requests = deque()
        self.closed = False
        self.worker = Thread(target=self.run, daemon=True)
        self.worker.start()

    def submit(self, payload: dict) -> dict:
        item = Request(payload, Future(), perf_counter())
        with self.condition:
            self.requests.append(item)
            self.condition.notify()
        return item.future.result()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify()
        self.worker.join()

    def run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.closed or self.requests)
                if self.closed and not self.requests:
                    return
                self.condition.wait_for(lambda: len(self.requests) >= self.batch_size, timeout=0.12)
                batch = [self.requests.popleft()]
                # Limit left-padding and long requests blocking short ones.
                max_tokens = batch[0].payload['max_tokens']
                for item in list(self.requests):
                    if len(batch) == self.batch_size:
                        break
                    budget = item.payload['max_tokens']
                    if max(budget, max_tokens) <= 2.5 * min(budget, max_tokens):
                        self.requests.remove(item)
                        batch.append(item)
            self.complete(batch)

    def complete(self, batch):
        try:
            outputs = self.generate(batch)
        except torch.OutOfMemoryError as error:
            message = str(error)
            outputs = None
        except Exception as error:
            for item in batch:
                item.future.set_exception(error)
            return
        if outputs is None:
            torch.cuda.empty_cache()
            if len(batch) > 1:
                middle = len(batch) // 2
                self.complete(batch[:middle])
                self.complete(batch[middle:])
            else:
                batch[0].future.set_exception(RuntimeError(message))
            return
        for item, output in zip(batch, outputs, strict=True):
            item.future.set_result(output)

    @torch.inference_mode()
    def generate(self, batch):
        ids = [
            self.tokenizer.apply_chat_template(
                r.payload['messages'], tokenize=True, add_generation_prompt=True,
                enable_thinking=False, return_dict=True,
            )['input_ids']
            for r in batch
        ]
        budgets = [r.payload['max_tokens'] for r in batch]
        if any(len(seq) + budget > CONTEXT for seq, budget in zip(ids, budgets, strict=True)):
            raise ValueError('request exceeds endpoint context')
        width = max(map(len, ids))
        token_ids = torch.tensor([[self.pad] * (width - len(row)) + row for row in ids], device=self.device)
        mask = torch.tensor([[0] * (width - len(row)) + [1] * len(row) for row in ids], device=self.device)
        positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 0)
        lengths = mask.sum(dim=-1, keepdim=True)
        rng = [
            torch.Generator(device=self.device).manual_seed(r.payload['seed'])
            for r in batch
        ]
        output = [[] for _ in batch]
        ended = [False] * len(batch)
        cache = None
        start = perf_counter()
        for step in range(max(budgets)):
            forward = self.model(input_ids=token_ids, attention_mask=mask, position_ids=positions,
                                 past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = forward.past_key_values
            top_logits, top_ids = torch.topk(forward.logits[:, -1, :].float(), k=20, dim=-1)
            probs = (top_logits / 0.7).softmax(dim=-1)
            keep = probs.cumsum(dim=-1) - probs < 0.8
            probs = probs * keep
            picks = torch.cat([torch.multinomial(probs[i], 1, generator=rng[i]) for i in range(len(batch))])
            token_ids = top_ids.gather(1, picks[:, None])
            chosen = token_ids[:, 0].tolist()
            for i, token in enumerate(chosen):
                if ended[i] or len(output[i]) >= budgets[i]:
                    continue
                output[i].append(token)
                ended[i] = token in self.eos
            if all(stop or len(row) == budget for stop, row, budget in zip(ended, output, budgets, strict=True)):
                break
            mask = torch.cat((mask, torch.ones_like(token_ids)), dim=-1)
            positions = lengths + step
        elapsed = perf_counter() - start
        return [
            {'choices': [{'message': {'content': self.tokenizer.decode(tokens, skip_special_tokens=True).strip()},
                          'finish_reason': 'stop' if stop else 'length'}],
             'usage': {'prompt_tokens': len(seq), 'completion_tokens': len(tokens)},
             'batch': {'size': len(batch), 'seconds': elapsed, 'service_seconds': perf_counter()-item.submitted}}
            for item, tokens, seq, stop in zip(batch, output, ids, ended, strict=True)
        ]


def start_server(batcher):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            try:
                if not self.path.endswith('/v1/chat/completions'):
                    self.send_error(404)
                    return
                payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
                if (payload['model'] != MODEL or payload['chat_template_kwargs'] != {'enable_thinking': False}
                        or payload['temperature'] != 0.7 or payload['top_p'] != 0.8 or payload['top_k'] != 20):
                    raise ValueError('unexpected inference settings')
                result = batcher.submit(payload)
                code = 200
            except Exception as error:
                result, code = {'error': str(error)}, 500
            body = json.dumps(result, ensure_ascii=False).encode('utf-8')
            try:
                self.send_response(code)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server
