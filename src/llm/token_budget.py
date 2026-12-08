from dataclasses import dataclass
import hashlib
from typing import Any, Protocol, Sequence

from src.config.settings import Settings
from src.llm.pyramid_prompts import PyramidPromptBuilder
from src.models.schemas import TaskConstitution


class Tokenizer(Protocol):
    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]: ...

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
    ) -> Any: ...


class TokenBudgetError(ValueError):
    """Raised when mandatory prompt content cannot fit the model context."""


class HuggingFaceTokenCounter:
    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        tokenizer_name: str | None = None,
        tokenizer_revision: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.tokenizer_name = tokenizer_name
        self.tokenizer_revision = tokenizer_revision
        self.chat_template_sha256 = hashlib.sha256(
            str(getattr(tokenizer, "chat_template", None) or "unavailable-template").encode("utf-8")
        ).hexdigest()

    @classmethod
    def from_settings(cls, settings: Settings) -> "HuggingFaceTokenCounter":
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            settings.tokenizer_name,
            revision=settings.tokenizer_revision,
            local_files_only=settings.offline or settings.local_files_only,
        )
        return cls(
            tokenizer,
            tokenizer_name=settings.tokenizer_name,
            tokenizer_revision=settings.tokenizer_revision,
        )

    def count_text(self, text: str) -> int:
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        tokens = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if hasattr(tokens, "input_ids"):
            tokens = tokens.input_ids
        elif isinstance(tokens, dict):
            tokens = tokens["input_ids"]
        return len(tokens)


@dataclass(frozen=True, slots=True)
class PromptBudget:
    target_body_tokens: int
    max_model_len: int
    max_output_tokens: int

    @property
    def max_prompt_tokens(self) -> int:
        return self.max_model_len - self.max_output_tokens


class TokenBudget:
    def __init__(
        self,
        counter: HuggingFaceTokenCounter,
        *,
        target_body_tokens: int,
        max_model_len: int,
        max_output_tokens: int,
    ) -> None:
        self.counter = counter
        self.budget = PromptBudget(
            target_body_tokens=target_body_tokens,
            max_model_len=max_model_len,
            max_output_tokens=max_output_tokens,
        )

    def build_l1_messages(
        self,
        content: str,
        context_envelope: str,
        constitution: TaskConstitution,
        *,
        protected_source_refs: Sequence[str] = (),
        deferred_source_refs: Sequence[str] = (),
    ) -> list[dict[str, str]]:
        return PyramidPromptBuilder.build_extract(
            content,
            context_envelope,
            constitution,
            protected_source_refs=protected_source_refs,
            deferred_source_refs=deferred_source_refs,
        )

    def count_prompt_tokens(self, messages: list[dict[str, str]]) -> int:
        return self.counter.count_messages(messages)

    def require_mandatory_prompt_fits(self, constitution: TaskConstitution) -> None:
        messages = self.build_l1_messages("", "", constitution)
        count = self.count_prompt_tokens(messages)
        if count > self.budget.max_prompt_tokens:
            raise TokenBudgetError(
                f"Mandatory L1 instructions need {count} prompt tokens, exceeding the "
                f"{self.budget.max_prompt_tokens}-token prompt allowance."
            )

    def fit_context_envelope(
        self,
        content: str,
        context_envelope: str,
        constitution: TaskConstitution,
        *,
        protected_source_refs: Sequence[str] = (),
        deferred_source_refs: Sequence[str] = (),
    ) -> tuple[str, int]:
        minimum_context = self._minimum_context(context_envelope)
        messages = self.build_l1_messages(
            content,
            context_envelope,
            constitution,
            protected_source_refs=protected_source_refs,
            deferred_source_refs=deferred_source_refs,
        )
        prompt_tokens = self.count_prompt_tokens(messages)
        if prompt_tokens <= self.budget.max_prompt_tokens:
            return context_envelope, prompt_tokens

        compressed = self._compress_context(context_envelope)
        messages = self.build_l1_messages(
            content,
            compressed,
            constitution,
            protected_source_refs=protected_source_refs,
            deferred_source_refs=deferred_source_refs,
        )
        prompt_tokens = self.count_prompt_tokens(messages)
        if prompt_tokens > self.budget.max_prompt_tokens:
            messages = self.build_l1_messages(
                content,
                minimum_context,
                constitution,
                protected_source_refs=protected_source_refs,
                deferred_source_refs=deferred_source_refs,
            )
            prompt_tokens = self.count_prompt_tokens(messages)
        else:
            minimum_context = compressed

        if prompt_tokens > self.budget.max_prompt_tokens:
            raise TokenBudgetError(
                f"L1 prompt needs {prompt_tokens} tokens, exceeding the "
                f"{self.budget.max_prompt_tokens}-token prompt allowance."
            )
        return minimum_context, prompt_tokens

    @staticmethod
    def _compress_context(context_envelope: str) -> str:
        lines = context_envelope.splitlines()
        return "\n".join(line for index, line in enumerate(lines) if index in {0, 1, 2, 5})

    @staticmethod
    def _minimum_context(context_envelope: str) -> str:
        lines = context_envelope.splitlines()
        return "\n".join(line for index, line in enumerate(lines) if index in {0, 1})

