from __future__ import annotations

import json
from types import SimpleNamespace

from src.phase3_finish.polisher import SectionPolisher


class Counter:
    def count_text(self, text: str) -> int:
        return len(text.split())

    def count_messages(self, messages: list[dict[str, str]]) -> int:
        return self.count_text(" ".join(message["content"] for message in messages))


class RewriteClient:
    def __init__(self, replacement: str):
        self.replacement = replacement
        self.calls = 0

    def chat(self, messages, *, max_output_tokens):
        self.calls += 1
        payload = json.loads(messages[-1]["content"])
        return json.dumps({"unit_id": payload["unit_id"], "text": self.replacement})


def _polisher(client, *, input_cap: int = 500, output_cap: int = 128):
    return SectionPolisher(
        counter=Counter(),
        client=client,
        max_input_tokens=input_cap,
        max_new_tokens=output_cap,
        endpoint_context_tokens=input_cap + output_cap + 32,
    )


def test_polisher_accepts_style_change_but_rejects_changed_number():
    original = "The policy reduced operating costs by 10% for local teams."
    changed = "The policy cut operating costs by 12% for local teams."
    client = RewriteClient(changed)

    result = _polisher(client).polish(
        section_id="chapter",
        text=original,
        tone_profile="formal_objective",
        approved_claims=["The policy reduced operating costs by 10% for local teams."],
    )

    assert result.text == original
    assert not result.changed
    assert "numeric" in result.fallback_reasons[0]
    assert client.calls == 1


def test_polisher_rejects_a_changed_negation():
    original = "The policy did not reduce operating costs."
    client = RewriteClient("The policy reduced operating costs.")

    result = _polisher(client).polish(
        section_id="chapter",
        text=original,
        tone_profile="formal_objective",
        approved_claims=[original],
    )

    assert result.text == original
    assert any("negation" in reason for reason in result.fallback_reasons)


def test_polisher_rejects_numbers_reassigned_to_different_groups():
    original = "The first group received 10 mg and the second group received 20 mg."
    swapped = "The first group received 20 mg and the second group received 10 mg."
    result = _polisher(RewriteClient(swapped)).polish(
        section_id="chapter",
        text=original,
        tone_profile="formal_objective",
        approved_claims=[],
    )

    assert result.text == original
    assert any("numeric" in reason for reason in result.fallback_reasons)


def test_polisher_preserves_curly_quoted_source_text():
    original = "The author says “results hold in steady state” in the appendix."
    changed = "The author says “results hold under steady-state conditions” in the appendix."
    result = _polisher(RewriteClient(changed)).polish(
        section_id="chapter",
        text=original,
        tone_profile="formal_objective",
        approved_claims=[],
    )

    assert result.text == original
    assert any("quoted" in reason for reason in result.fallback_reasons)


def test_polisher_never_sends_protected_source_placeholders_to_the_model():
    text = "Approved narrative.\n\n\ue0000\ue001"
    client = RewriteClient("Changed narrative.")

    result = _polisher(client).polish(
        section_id="chapter",
        text=text,
        tone_profile="technical_precise",
        approved_claims=[],
    )

    assert client.calls == 1  # only the editable paragraph is sent
    assert "\ue0000\ue001" in result.text


def test_polisher_keeps_fenced_code_with_blank_lines_out_of_model_edits():
    class CodeMutatingClient:
        def __init__(self):
            self.submitted = []

        def chat(self, messages, *, max_output_tokens):
            payload = json.loads(messages[-1]["content"])
            self.submitted.append(payload["text"])
            text = payload["text"].replace("return allowed", "return denied")
            return json.dumps({"unit_id": payload["unit_id"], "text": text})

    original = (
        "Opening prose.\n\n"
        "```python\n\nreturn allowed\n\nreturn also_allowed\n```\n\n"
        "Closing prose."
    )
    client = CodeMutatingClient()

    result = _polisher(client).polish(
        section_id="chapter",
        text=original,
        tone_profile="technical_precise",
        approved_claims=[],
    )

    assert all("return allowed" not in submitted and "return also_allowed" not in submitted for submitted in client.submitted)
    assert "```python\n\nreturn allowed\n\nreturn also_allowed\n```" in result.text
    assert "return denied" not in result.text


def test_polisher_rejects_a_missing_or_extra_placeholder_from_a_model_response():
    for replacement in ("Rewritten prose.", "Rewritten prose. \ue0000\ue001 \ue0009\ue001"):
        client = RewriteClient(replacement)
        text, reason, _prompt_tokens, _output_tokens, called = _polisher(client)._edit_unit(
            unit_id="chapter_000_000",
            text="Approved prose. \ue0000\ue001",
            tone_profile="formal_objective",
            approved_claims=[],
            glossary_terms=[],
        )
        assert called
        assert text == "Approved prose. \ue0000\ue001"
        assert reason == "model changed or dropped a protected placeholder"


def test_polisher_rejects_mismatched_segment_identifiers():
    original = "The policy reduced costs.\n\nThe result followed one year later."

    class WrongUnitClient:
        def chat(self, messages, *, max_output_tokens):
            return json.dumps({"unit_id": "different_unit", "text": "The policy cut costs."})

    result = _polisher(WrongUnitClient()).polish(
        section_id="chapter",
        text=original,
        tone_profile="formal_objective",
        approved_claims=[],
    )

    assert result.text == original
    assert any("mismatched unit" in reason for reason in result.fallback_reasons)


def test_polisher_prompt_carries_the_three_tone_profiles_and_emphasis_rule():
    class PromptCapture:
        def __init__(self):
            self.system_prompts = []
            self.tones = []

        def chat(self, messages, *, max_output_tokens):
            self.system_prompts.append(messages[0]["content"])
            payload = json.loads(messages[-1]["content"])
            self.tones.append(payload["tone_profile"])
            return json.dumps({"unit_id": payload["unit_id"], "text": payload["text"]})

    client = PromptCapture()
    for tone in ("formal_objective", "narrative_engaging", "technical_precise"):
        result = _polisher(client).polish(
            section_id="chapter",
            text="The central idea remains grounded in the source.",
            tone_profile=tone,
            approved_claims=[],
        )
        assert result.text == "The central idea remains grounded in the source."

    assert client.tones == ["formal_objective", "narrative_engaging", "technical_precise"]
    assert all("3-8%" in prompt and "1-2 short italic spans" in prompt for prompt in client.system_prompts)


def test_polisher_splits_long_paragraph_and_honors_rendered_prompt_budget():
    first = "The opening argument explains the policy clearly."
    second = "The final paragraph describes the evidence carefully."

    class UppercaseClient:
        calls = 0

        def chat(self, messages, *, max_output_tokens):
            self.calls += 1
            payload = json.loads(messages[-1]["content"])
            return json.dumps({"unit_id": payload["unit_id"], "text": payload["text"].upper()})

    client = UppercaseClient()
    result = _polisher(client, input_cap=120, output_cap=64).polish(
        section_id="chapter",
        text=f"{first} {second}",
        tone_profile="formal_objective",
        approved_claims=[],
    )
    assert result.calls >= 2
    assert result.prompt_tokens <= result.calls * 120
    assert "OPENING ARGUMENT" in result.text
    assert "FINAL PARAGRAPH" in result.text

    too_small_client = UppercaseClient()
    limited = _polisher(too_small_client, input_cap=10, output_cap=8).polish(
        section_id="chapter",
        text=first,
        tone_profile="formal_objective",
        approved_claims=[],
    )
    assert too_small_client.calls == 0
    assert limited.text == first
    assert limited.fallback_reasons
    assert limited.attempted_prompt_tokens > 0
    assert limited.prompt_tokens == 0


def test_polisher_falls_back_on_truncated_output_and_timeout():
    original = "A short approved statement remains unchanged."

    class TruncatedClient:
        def chat_result(self, messages, *, max_output_tokens):
            return SimpleNamespace(text="{\"unit_id\":", finish_reason="length")

    truncated = _polisher(TruncatedClient()).polish(
        section_id="chapter",
        text=original,
        tone_profile="narrative_engaging",
        approved_claims=[],
    )
    assert truncated.text == original
    assert any("truncated" in reason for reason in truncated.fallback_reasons)
    assert truncated.output_tokens > 0

    class TimeoutClient:
        def chat(self, messages, *, max_output_tokens):
            raise TimeoutError("slow endpoint")

    timed_out = _polisher(TimeoutClient()).polish(
        section_id="chapter",
        text=original,
        tone_profile="narrative_engaging",
        approved_claims=[],
    )
    assert timed_out.text == original
    assert any("TimeoutError" in reason for reason in timed_out.fallback_reasons)


def test_oversized_sentence_does_not_block_editing_neighboring_sentences():
    long_sentence = "This unusually long sentence contains many words " * 40 + "and remains intact."
    original = f"A brief first sentence. {long_sentence} Another brief sentence follows."
    client = RewriteClient("A concise sentence was edited.")
    polisher = _polisher(client, input_cap=200, output_cap=40)

    result = polisher.polish(
        section_id="chapter",
        text=original,
        tone_profile="formal_objective",
        approved_claims=[],
    )

    assert client.calls == 2
    assert result.text.count("A concise sentence was edited.") == 2
    assert long_sentence in result.text
    assert result.changed

