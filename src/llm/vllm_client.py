import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx


class LLMError(RuntimeError):
    """Raised when the configured model endpoint cannot return a completion."""


@dataclass(frozen=True, slots=True)
class ChatResult:
    text: str
    finish_reason: str | None


_SEMAPHORE_LOCK = threading.Lock()
_MODEL_SEMAPHORES: dict[tuple[str, str], threading.BoundedSemaphore] = {}


class SharedVLLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        model_revision: str | None = None,
        api_key: str = "EMPTY",
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        transport: httpx.BaseTransport | None = None,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
    ) -> None:
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
        self.model_revision = model_revision
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.transport = transport
        self.client_factory = client_factory
        semaphore_key = (self.endpoint, self.model)
        with _SEMAPHORE_LOCK:
            self._semaphore = _MODEL_SEMAPHORES.setdefault(
                semaphore_key,
                threading.BoundedSemaphore(1),
            )

    def chat(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> str:
        return self.chat_result(messages, max_output_tokens=max_output_tokens).text

    def chat_result(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> ChatResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_output_tokens,
            "temperature": 0.7,
            "top_p": 0.8,
            "seed": 42,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        last_error: Exception | None = None

        self._semaphore.acquire()
        try:
            for attempt in range(self.max_retries + 1):
                try:
                    with self.client_factory(
                        timeout=self.timeout_seconds,
                        transport=self.transport,
                    ) as client:
                        response = client.post(self.endpoint, headers=headers, json=payload)
                    if response.status_code == 429 or response.status_code >= 500:
                        response.raise_for_status()
                    response.raise_for_status()
                    body = response.json()
                    choice = body["choices"][0]
                    content = choice["message"]["content"]
                    finish_reason = choice.get("finish_reason")
                    if not isinstance(content, str) or not content.strip():
                        raise LLMError("The model endpoint returned an empty completion.")
                    if not isinstance(finish_reason, str) or not finish_reason.strip():
                        raise LLMError("The model endpoint returned an invalid finish reason.")
                    return ChatResult(content.strip(), finish_reason)
                except (httpx.TimeoutException, httpx.TransportError, httpx.HTTPStatusError) as error:
                    last_error = error
                    status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
                    retryable = status is None or status == 429 or status >= 500
                    if not retryable or attempt == self.max_retries:
                        break
                except (KeyError, IndexError, TypeError, ValueError) as error:
                    raise LLMError(f"The model endpoint returned an invalid response: {error}") from error
        finally:
            self._semaphore.release()

        raise LLMError(f"The model endpoint request failed: {last_error}") from last_error

