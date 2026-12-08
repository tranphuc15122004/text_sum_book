import argparse
import json
from pathlib import Path
from threading import Event

import torch
import transformers

from backend import QwenBatcher, start_server
from src.config.settings import DEFAULT_QWEN3_REVISION, Settings
from src.llm.token_budget import HuggingFaceTokenCounter


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('ready', type=Path)
    parser.add_argument('--batch-size', type=int, default=6)
    args = parser.parse_args()
    counter = HuggingFaceTokenCounter.from_settings(Settings(local_files_only=True))
    batcher = QwenBatcher(counter.tokenizer, DEFAULT_QWEN3_REVISION, args.batch_size)
    server = start_server(batcher)
    ready = dict(port=server.server_port, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                 transformers=transformers.__version__, revision=DEFAULT_QWEN3_REVISION,
                 template_sha256=counter.chat_template_sha256, precision='fp16', max_batch_size=args.batch_size)
    args.ready.write_text(json.dumps(ready, indent=2) + '\n')
    print(json.dumps(ready), flush=True)
    try:
        Event().wait()
    finally:
        server.shutdown()
        server.server_close()
        batcher.close()


if __name__ == '__main__':
    main()
