import json
import os

import httpx
import pytest

from src.llm.vllm_client import LLMError, SharedVLLMClient


def test_client_formats_openai_compatible_request_and_disables_thinking():
    captured = {}

    def handle(request: httpx.Request) -> httpx.Response:
        captured.update(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "category: political"}}]})

    client = SharedVLLMClient(
        base_url="http://vllm.test/v1",
        model="Qwen/Qwen3-4B",
        transport=httpx.MockTransport(handle),
    )

    answer = client.chat(
        [{"role": "user", "content": "Classify this book."}],
        max_output_tokens=128,
    )

    assert answer == "category: political"
    assert captured["model"] == "Qwen/Qwen3-4B"
    assert captured["max_tokens"] == 128
    assert captured["chat_template_kwargs"] == {"enable_thinking": False}


def test_client_retries_timeout_once_before_returning_completion():
    request_count = 0

    def handle(_: httpx.Request) -> httpx.Response:
        nonlocal request_count
        request_count += 1
        if request_count == 1:
            raise httpx.ReadTimeout("simulated timeout")
        return httpx.Response(200, json={"choices": [{"message": {"content": "ready"}}]})

    client = SharedVLLMClient(
        base_url="http://vllm.test/v1",
        model="Qwen/Qwen3-4B",
        transport=httpx.MockTransport(handle),
    )

    answer = client.chat([{"role": "user", "content": "Reply with ready."}], max_output_tokens=16)

    assert answer == "ready"
    assert request_count == 2


def test_client_reports_malformed_completion_response():
    client = SharedVLLMClient(
        base_url="http://vllm.test/v1",
        model="Qwen/Qwen3-4B",
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"choices": []})),
    )

    with pytest.raises(LLMError, match="invalid response"):
        client.chat([{"role": "user", "content": "Reply with ready."}], max_output_tokens=16)


@pytest.mark.skipif(not os.getenv("TEXTSUM_RUN_VLLM_INTEGRATION"), reason="set TEXTSUM_RUN_VLLM_INTEGRATION=1 with a running Qwen3-4B vLLM endpoint")
def test_local_qwen3_endpoint_returns_profile_text():
    client = SharedVLLMClient(
        base_url=os.getenv("TEXTSUM_VLLM_BASE_URL", "http://127.0.0.1:8000/v1"),
        model="Qwen/Qwen3-4B",
    )

    answer = client.chat(
        [{"role": "user", "content": "Reply with the word ready."}],
        max_output_tokens=16,
    )

    assert answer.strip().casefold() == "ready"
