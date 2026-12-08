"""Conservative, token-bounded section editing for Phase 3."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

from src.phase3_finish.markdown import _mask_code, _restore_code


class PromptCounter(Protocol):
    def count_text(self, text: str) -> int: ...

    def count_messages(self, messages: list[dict[str, str]]) -> int: ...


class EditClient(Protocol):
    def chat(self, messages: list[dict[str, str]], *, max_output_tokens: int) -> str: ...


@dataclass(slots=True)
class SectionPolishResult:
    text: str
    changed: bool
    calls: int = 0
    prompt_tokens: int = 0
    attempted_prompt_tokens: int = 0
    output_tokens: int = 0
    elapsed_ms: float = 0.0
    fallback_reasons: list[str] = field(default_factory=list)


class SectionPolisher:
    """Edit prose units independently while retaining approved facts and markers."""

    VERSION = "finish_polish_v2"
    _PLACEHOLDER = re.compile(r"\ue000\d+\ue001")
    _CODE_PLACEHOLDER = re.compile(r"\ue100\d+\ue101")
    _NUMBER = re.compile(
        r"(?<![\w])[-+−]?\d+(?:[.,]\d+)*(?:[eE][-+]?\d+)?(?:\s?(?:%|[A-Za-z]{1,8}))?(?![\w])"
    )
    _NEGATION = re.compile(
        r"(?iu)\b(?:not|never|no|without|cannot|can't|isn't|aren't|doesn't|don't|didn't|"
        r"không|chưa|chẳng|chả|đừng|không-thể)\b"
    )
    _CONTEXT_WORD = re.compile(r"(?u)\b[\w]+(?:['’][\w]+)?\b")
    _QUOTED_SPAN = re.compile(
        r"“[^”\n]+”|‘[^’\n]+’|«[^»\n]+»|„[^”\n]+”|(?<!\w)\"[^\"\n]+\"|'[^'\n]+'(?!\w)"
    )

    def __init__(
        self,
        *,
        counter: PromptCounter,
        client: EditClient,
        max_input_tokens: int,
        max_new_tokens: int,
        endpoint_context_tokens: int,
    ) -> None:
        if min(max_input_tokens, max_new_tokens, endpoint_context_tokens) < 1:
            raise ValueError("Finish token budgets must be positive")
        self.counter = counter
        self.client = client
        self.max_input_tokens = max_input_tokens
        self.max_new_tokens = max_new_tokens
        self.endpoint_context_tokens = endpoint_context_tokens

    def polish(
        self,
        *,
        section_id: str,
        text: str,
        tone_profile: str,
        approved_claims: list[str],
        glossary_terms: list[str] | None = None,
    ) -> SectionPolishResult:
        started = time.perf_counter()
        masked_text, code = _mask_code(text)
        paragraphs = masked_text.split("\n\n")
        edited_paragraphs: list[str] = []
        result = SectionPolishResult(text=text, changed=False)
        for paragraph_index, paragraph in enumerate(paragraphs):
            if not paragraph.strip() or self._is_structured(paragraph):
                edited_paragraphs.append(paragraph)
                continue
            units = self._split_paragraph(paragraph)
            edited_units: list[str] = []
            for unit_index, unit in enumerate(units):
                unit_id = f"{section_id}_{paragraph_index:03d}_{unit_index:03d}"
                relevant_claims = self._relevant_context(unit, approved_claims, limit=8)
                relevant_glossary = self._relevant_context(unit, glossary_terms or [], limit=12)
                edited, reason, prompt_tokens, output_tokens, called = self._edit_unit(
                    unit_id=unit_id,
                    text=unit,
                    tone_profile=tone_profile,
                    approved_claims=relevant_claims,
                    glossary_terms=relevant_glossary,
                )
                result.calls += int(called)
                result.attempted_prompt_tokens += prompt_tokens
                if called:
                    result.prompt_tokens += prompt_tokens
                result.output_tokens += output_tokens
                if reason:
                    result.fallback_reasons.append(f"{unit_id}: {reason}")
                edited_units.append(edited)
            edited_paragraphs.append(" ".join(edited_units))
        result.text = _restore_code("\n\n".join(edited_paragraphs), code)
        result.changed = result.text != text
        result.elapsed_ms = (time.perf_counter() - started) * 1000
        return result

    def _edit_unit(
        self,
        *,
        unit_id: str,
        text: str,
        tone_profile: str,
        approved_claims: list[str],
        glossary_terms: list[str],
    ) -> tuple[str, str | None, int, int, bool]:
        messages = [
            {
                "role": "system",
                "content": (
                    "FINISH_EDIT_V1. Edit this approved summary unit for clear, natural prose in the requested tone. "
                    "Keep every fact, qualification, number, unit, negation, and required idea unchanged. "
                    "Use restrained Markdown emphasis: italicize only a short central idea when warranted, "
                    "aim for 1-2 short italic spans per section and about 3-8% of editable words, use bold "
                    "only for a brief key term or list label, and never combine bold with italics. "
                    "Do not add claims or remove information. Preserve every private placeholder exactly "
                    "once. Return JSON only with the supplied unit_id and the edited text."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "unit_id": unit_id,
                        "tone_profile": tone_profile,
                        "approved_claims": approved_claims,
                        "glossary_terms": glossary_terms,
                        "text": text,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            },
        ]
        prompt_tokens = int(self.counter.count_messages(messages))
        if prompt_tokens > self.max_input_tokens:
            return text, "rendered prompt exceeds the Finish input budget", prompt_tokens, 0, False
        if prompt_tokens + self.max_new_tokens > self.endpoint_context_tokens:
            return text, "prompt and output budget exceed the model context", prompt_tokens, 0, False
        try:
            chat_result = getattr(self.client, "chat_result", None)
            if callable(chat_result):
                response = chat_result(messages, max_output_tokens=self.max_new_tokens)
                raw = getattr(response, "text", "")
                finish_reason = getattr(response, "finish_reason", None)
                if finish_reason not in {None, "stop", "eos", "end_turn"}:
                    output_tokens = self._count_output(raw) if isinstance(raw, str) else 0
                    return text, f"model output was truncated ({finish_reason})", prompt_tokens, output_tokens, True
            else:
                raw = self.client.chat(messages, max_output_tokens=self.max_new_tokens)
            payload = self._parse_response(raw)
        except Exception as error:
            return text, f"model request or response failed ({type(error).__name__})", prompt_tokens, 0, True
        output_text = payload.get("text")
        if payload.get("unit_id") != unit_id or not isinstance(output_text, str) or not output_text.strip():
            return text, "model returned a missing or mismatched unit", prompt_tokens, self._count_output(raw), True
        output_text = output_text.strip()
        if Counter(self._PLACEHOLDER.findall(output_text)) != Counter(self._PLACEHOLDER.findall(text)):
            return text, "model changed or dropped a protected placeholder", prompt_tokens, self._count_output(raw), True
        if self._number_context(output_text) != self._number_context(text):
            return text, "model changed a numeric value, unit, or its associated statement", prompt_tokens, self._count_output(raw), True
        if Counter(self._QUOTED_SPAN.findall(output_text)) != Counter(self._QUOTED_SPAN.findall(text)):
            return text, "model changed or removed quoted source text", prompt_tokens, self._count_output(raw), True
        if Counter(token.casefold() for token in self._NEGATION.findall(output_text)) != Counter(
            token.casefold() for token in self._NEGATION.findall(text)
        ):
            return text, "model changed a negation", prompt_tokens, self._count_output(raw), True
        return output_text, None, prompt_tokens, self._count_output(raw), True

    @classmethod
    def _number_context(cls, text: str) -> Counter[tuple[str, tuple[str, ...], tuple[str, ...]]]:
        facts: Counter[tuple[str, tuple[str, ...], tuple[str, ...]]] = Counter()
        for match in cls._NUMBER.finditer(text):
            before = tuple(
                word.casefold()
                for word in cls._CONTEXT_WORD.findall(text[max(0, match.start() - 96) : match.start()])
            )[-4:]
            after = tuple(
                word.casefold()
                for word in cls._CONTEXT_WORD.findall(text[match.end() : match.end() + 96])
            )[:4]
            facts[(match.group(0).casefold(), before, after)] += 1
        return facts

    @classmethod
    def _relevant_context(cls, text: str, values: list[str], *, limit: int) -> list[str]:
        """Keep only nearby claim and glossary hints in each bounded edit prompt."""
        text_tokens = set(cls._CONTEXT_WORD.findall(text.casefold()))
        scored: list[tuple[int, int, str]] = []
        for position, value in enumerate(values):
            value_tokens = set(cls._CONTEXT_WORD.findall(value.casefold()))
            overlap = len(text_tokens & value_tokens)
            if overlap:
                scored.append((overlap, -position, value))
        scored.sort(reverse=True)
        return [item[2] for item in scored[:limit]]

    def _split_paragraph(self, paragraph: str) -> list[str]:
        sentences = re.split(r"(?<=[.!?])\s+(?=[A-ZÀ-Ỹ0-9“\"'])", paragraph.strip())
        if len(sentences) < 2:
            return [paragraph.strip()]
        max_unit_tokens = max(1, self.max_input_tokens // 10)
        units: list[str] = []
        current: list[str] = []
        for sentence in sentences:
            candidate = " ".join([*current, sentence])
            if current and self.counter.count_text(candidate) > max_unit_tokens:
                units.append(" ".join(current))
                current = [sentence]
            else:
                current.append(sentence)
        if current:
            units.append(" ".join(current))
        return units

    @staticmethod
    def _is_structured(paragraph: str) -> bool:
        stripped = paragraph.lstrip()
        return (
            bool(re.match(r"(?:#{1,6}\s|[-*+]\s|\d+[.)]\s|>|\|)", stripped))
            or "```" in paragraph
            or "~~~" in paragraph
            or bool(SectionPolisher._PLACEHOLDER.search(paragraph))
            or bool(SectionPolisher._CODE_PLACEHOLDER.search(paragraph))
            or "\\(" in paragraph
            or "\\[" in paragraph
            or "$" in paragraph
            or "`" in paragraph
            or bool(re.search(r"['\"]\S.{0,200}['\"]", paragraph))
        )

    def _count_output(self, text: str) -> int:
        return int(self.counter.count_text(text))

    @staticmethod
    def _parse_response(raw: object) -> dict[str, object]:
        if not isinstance(raw, str):
            raise ValueError("model response is not text")
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
        value = json.loads(cleaned)
        if not isinstance(value, dict):
            raise ValueError("model response is not a JSON object")
        return value
