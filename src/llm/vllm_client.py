import threading
from collections.abc import Callable
from typing import Any

import httpx


class LLMError(RuntimeError):
    """Raised when the configured model endpoint cannot return a completion."""


_SEMAPHORE_LOCK = threading.Lock()
_MODEL_SEMAPHORES: dict[tuple[str, str], threading.BoundedSemaphore] = {}


class SharedVLLMClient:
    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        transport: httpx.BaseTransport | None = None,
        client_factory: Callable[..., httpx.Client] = httpx.Client,
    ) -> None:
        self.endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self.model = model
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
                    content = body["choices"][0]["message"]["content"]
                    if not isinstance(content, str) or not content.strip():
                        raise LLMError("The model endpoint returned an empty completion.")
                    return content.strip()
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

