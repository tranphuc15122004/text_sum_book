"""Per-stage Think Policy Engine for BookSum v3.7 Think Ablation & Adaptive Thinking.

Keeps `baseline` / `A0` 100% backward-compatible with `v3.7.0-baseline` while allowing
clean, confounder-free per-stage ablations across Modes 1-4 (`full`, `lite`, `off_clean`, `off_raw`).
"""
from __future__ import annotations

import hashlib
import json
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Literal

if TYPE_CHECKING:
    from src.core.config import BookSumV3Config

ThinkMode = Literal["full", "lite", "off_clean", "off_raw"]
PolicyValue = Literal["full", "lite", "off_clean", "off_raw", "escalate"]

_VALID_POLICY_VALUES = {"full", "lite", "off_clean", "off_raw", "escalate"}
_RETRY_STATE = threading.local()

GENERATION_STAGE_GROUPS = (
    "mode1_gen",
    "mode2_fast_path",
    "mode2_l1_map",
    "mode2_l2_reduce",
    "mode2_l3_cap",
    "mode2_l3_synthesis",
    "mode2_conclusion_align",
    "mode2_decider_fix",
    "mode3_aspect",
    "mode4_synthesis",
)

ALL_STAGE_GROUPS = GENERATION_STAGE_GROUPS + (
    "mode1_spoiler_audit",
    "mode1_audience_fix",
    "verify_conclusion",
    "mode3_auto_themes",
    "mode4_query_expand",
    "mode4_rel",
    "mode4_grounding_gate",
)


def get_retry_attempt() -> int:
    """Return 1-indexed active retry attempt for the current thread (default 1)."""
    return int(getattr(_RETRY_STATE, "attempt", 1))


@contextmanager
def retry_attempt_context(attempt: int) -> Iterator[None]:
    """Track 1-indexed retry attempt across `call_with_retry` without altering lambdas."""
    prev = getattr(_RETRY_STATE, "attempt", 1)
    _RETRY_STATE.attempt = max(1, int(attempt))
    try:
        yield
    finally:
        _RETRY_STATE.attempt = prev


def canonical_stage_group(stage: str) -> str:
    """Normalize dynamic stage names (`mode2_l1_ch12_p3`, `mode4_rel_5`, ...) into stable groups."""
    s = (stage or "unknown").strip()
    if s in ("mode1_intro_gen", "mode1_intro_spoiler_rewrite", "mode1_intro_spoiler_rewrite_len"):
        return "mode1_gen"
    if s.startswith("mode1_intro_spoiler_rewrite"):
        return "mode1_gen"
    if s in ("mode1_spoiler_audit", "mode1_audience_fix"):
        return s
    if s.startswith("mode2_fast_path"):
        return "mode2_fast_path"
    if s.startswith("mode2_l3_cap_"):
        return "mode2_l3_cap"
    if s.startswith("mode2_l3_synthesis"):
        return "mode2_l3_synthesis"
    if s.startswith("mode2_conclusion_align"):
        return "mode2_conclusion_align"
    if s.startswith("mode2_decider_fix"):
        return "mode2_decider_fix"
    if s.startswith("mode2_l2_") or "_reduce" in s or "_grp" in s:
        return "mode2_l2_reduce"
    if s.startswith("mode2_l1_ch"):
        return "mode2_l1_map"
    if s.startswith("verify_conclusion"):
        return "verify_conclusion"
    if s.startswith("mode3_auto_themes"):
        return "mode3_auto_themes"
    if s.startswith("mode3_aspect_"):
        return "mode3_aspect"
    if s.startswith("mode4_query_expand"):
        return "mode4_query_expand"
    if s.startswith("mode4_rel_"):
        return "mode4_rel"
    if s.startswith("mode4_synthesis"):
        return "mode4_synthesis"
    if s.startswith("mode4_grounding_gate"):
        return "mode4_grounding_gate"
    if s.startswith("agent_turn_"):
        return "agent_turn"
    return s


# Named experiment arms (E1-E4). Values map canonical `stage_group` -> `PolicyValue`.
THINK_POLICY_PRESETS: dict[str, dict[str, str]] = {
    "baseline": {},
    "A0": {},
    # E1: Mode-level screening (generation stages)
    "A1_all_off_clean": {g: "off_clean" for g in GENERATION_STAGE_GROUPS},
    "A1_all_off_raw": {g: "off_raw" for g in GENERATION_STAGE_GROUPS},
    "A2_all_lite": {g: "lite" for g in GENERATION_STAGE_GROUPS},
    # E2: Mode 2 layer decomposition
    "M2_S1_l1_off": {"mode2_l1_map": "off_clean"},
    "M2_S2_l1_l2_off": {
        "mode2_l1_map": "off_clean",
        "mode2_l2_reduce": "off_clean",
        "mode2_l3_cap": "off_clean",
    },
    "M2_S3_l1_lite_l2_off": {
        "mode2_l1_map": "lite",
        "mode2_l2_reduce": "off_clean",
        "mode2_l3_cap": "off_clean",
    },
    "M2_S4_escalate": {
        "mode2_l1_map": "escalate",
        "mode2_l2_reduce": "escalate",
        "mode2_l3_cap": "escalate",
    },
    # E3: Reverse gate ablations (auxiliary gates currently OFF)
    "G1_m1_audit_lite": {"mode1_spoiler_audit": "lite"},
    "G2_m4_gate_lite": {"mode4_grounding_gate": "lite"},
    "G3_m3_themes_lite": {"mode3_auto_themes": "lite"},
    # E4: Prior combined policy candidate (to validate / replace after R5/R6)
    "P_opt_prior": {
        "mode1_gen": "lite",
        "mode2_fast_path": "lite",
        "mode2_l1_map": "off_clean",
        "mode2_l2_reduce": "off_clean",
        "mode2_l3_cap": "off_clean",
        "mode2_l3_synthesis": "lite",
        "mode2_conclusion_align": "off_clean",
        "mode2_decider_fix": "off_clean",
        "mode3_aspect": "lite",
        "mode4_synthesis": "full",
    },
    # BookSum v3.8 Balanced Production Preset: fast off_clean intermediate steps with retry escalation,
    # concise lite reasoning on primary synthesis, and full reasoning on high-stakes Mode 4 QA.
    "v38_balanced": {
        "mode1_gen": "lite",
        "mode2_fast_path": "lite",
        "mode2_l1_map": "escalate",
        "mode2_l2_reduce": "escalate",
        "mode2_l3_cap": "off_clean",
        "mode2_l3_synthesis": "lite",
        "mode2_conclusion_align": "off_clean",
        "mode2_decider_fix": "off_clean",
        "mode3_aspect": "lite",
        "mode4_synthesis": "full",
    },
}


def resolve_think_mode(
    config: "BookSumV3Config",
    stage: str,
    *,
    is_structured: bool = False,
    explicit_enable_thinking: bool | None = None,
) -> ThinkMode:
    """Resolve effective `ThinkMode` for a given LLM call stage."""
    policy_name = (getattr(config, "think_policy", "baseline") or "baseline").strip()
    overrides: dict[str, str] = getattr(config, "think_stage_overrides", None) or {}
    preset_map = THINK_POLICY_PRESETS.get(policy_name, {})
    group = canonical_stage_group(stage)

    raw_choice: str | None = None
    if stage in overrides:
        raw_choice = overrides[stage]
    elif group in overrides:
        raw_choice = overrides[group]
    elif stage in preset_map:
        raw_choice = preset_map[stage]
    elif group in preset_map:
        raw_choice = preset_map[group]

    if raw_choice is not None:
        choice = str(raw_choice).strip().lower()
        if choice not in _VALID_POLICY_VALUES:
            raise ValueError(f"Invalid think policy value {raw_choice!r} for stage {stage!r}")
        if choice == "escalate":
            return "full" if get_retry_attempt() >= 2 else "off_clean"
        return choice  # type: ignore[return-value]

    # Exact v3.7.0-baseline fallback
    if is_structured:
        return "full" if bool(explicit_enable_thinking) else "off_clean"
    return "full" if bool(config.enable_thinking) else "off_raw"


def effective_cache_version(
    base_version: str,
    think_policy: str = "baseline",
    overrides: dict[str, str] | None = None,
) -> str:
    """Isolate L1 cache keys per think policy arm while preserving baseline cache version."""
    pol = (think_policy or "baseline").strip()
    ov = dict(sorted((overrides or {}).items()))
    if pol in ("baseline", "A0") and not ov:
        return base_version
    suffix = pol
    if ov:
        digest = hashlib.sha256(json.dumps(ov, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:6]
        suffix = f"{pol}_{digest}"
    return f"{base_version}|{suffix}"
