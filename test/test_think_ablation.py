"""Unit & integration tests for Pillar 1 Think Ablation & Adaptive Thinking Policy."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from benchmarks.think_ablation.analyze_think_ablation import analyze
from benchmarks.think_ablation.build_pilot_subset import pick_pilot_books, pick_probe_books
from src.core.config import BookSumV3Config
from src.core.think_policy import (
    THINK_POLICY_PRESETS,
    canonical_stage_group,
    effective_cache_version,
    resolve_think_mode,
    retry_attempt_context,
)
from src.core.think_protocol import SYSTEM_PROMPT_NO_THINK, SYSTEM_PROMPT_THINK, SYSTEM_PROMPT_THINK_LITE, build_think_messages
from src.core.verifier import VerificationResult, call_with_retry
from src.core.vllm_adapter import DualProtocolVLLMClient


def test_canonical_stage_groups() -> None:
    assert canonical_stage_group("mode1_intro_gen") == "mode1_gen"
    assert canonical_stage_group("mode1_intro_spoiler_rewrite_len") == "mode1_gen"
    assert canonical_stage_group("mode1_spoiler_audit") == "mode1_spoiler_audit"
    assert canonical_stage_group("mode2_l1_ch12") == "mode2_l1_map"
    assert canonical_stage_group("mode2_l1_ch12_p3") == "mode2_l1_map"
    assert canonical_stage_group("mode2_l1_ch12_reduce") == "mode2_l2_reduce"
    assert canonical_stage_group("mode2_l2_r1_g2") == "mode2_l2_reduce"
    assert canonical_stage_group("mode2_l3_cap_ch4") == "mode2_l3_cap"
    assert canonical_stage_group("mode2_l3_synthesis") == "mode2_l3_synthesis"
    assert canonical_stage_group("mode3_aspect_3_trim") == "mode3_aspect"
    assert canonical_stage_group("mode4_rel_7") == "mode4_rel"
    assert canonical_stage_group("mode4_grounding_gate") == "mode4_grounding_gate"


def test_policy_resolution_and_presets() -> None:
    assert len(THINK_POLICY_PRESETS) >= 12
    base_cfg = BookSumV3Config(enable_thinking=True, think_policy="baseline")
    assert resolve_think_mode(base_cfg, "mode2_l1_ch1", is_structured=False) == "full"
    assert resolve_think_mode(base_cfg, "mode4_grounding_gate", is_structured=True, explicit_enable_thinking=False) == "off_clean"

    off_cfg = BookSumV3Config(enable_thinking=True, think_policy="A1_all_off_clean")
    assert resolve_think_mode(off_cfg, "mode2_l1_ch1") == "off_clean"
    assert resolve_think_mode(off_cfg, "mode4_synthesis") == "off_clean"
    assert resolve_think_mode(off_cfg, "mode4_grounding_gate", is_structured=True) == "off_clean"

    raw_cfg = BookSumV3Config(enable_thinking=True, think_policy="A1_all_off_raw")
    assert resolve_think_mode(raw_cfg, "mode2_l1_ch1") == "off_raw"

    m2_s1 = BookSumV3Config(enable_thinking=True, think_policy="M2_S1_l1_off")
    assert resolve_think_mode(m2_s1, "mode2_l1_ch9") == "off_clean"
    assert resolve_think_mode(m2_s1, "mode2_l2_r1_g1") == "full"
    assert resolve_think_mode(m2_s1, "mode2_l3_synthesis") == "full"

    g2 = BookSumV3Config(enable_thinking=True, think_policy="G2_m4_gate_lite")
    assert resolve_think_mode(g2, "mode4_grounding_gate", is_structured=True) == "lite"

    ov = BookSumV3Config(
        enable_thinking=True,
        think_policy="M2_S1_l1_off",
        think_stage_overrides={"mode2_l1_ch9": "lite"},
    )
    assert resolve_think_mode(ov, "mode2_l1_ch9") == "lite"
    assert resolve_think_mode(ov, "mode2_l1_ch10") == "off_clean"

    assert effective_cache_version("v3.7", "baseline") == "v3.7"
    assert effective_cache_version("v3.7", "A0") == "v3.7"
    assert effective_cache_version("v3.7", "M2_S1_l1_off") == "v3.7|M2_S1_l1_off"
    assert effective_cache_version("v3.7", "M2_S1_l1_off", {"mode2_l1_map": "lite"}) != "v3.7|M2_S1_l1_off"


def test_build_think_messages_modes() -> None:
    sample = ["Đây là câu thứ nhất. Đây là câu thứ hai."]
    m_full, _ = build_think_messages(sample, request="tóm tắt", think_mode="full")
    assert SYSTEM_PROMPT_THINK in m_full[0]["content"]
    assert "[d0_s0]" in m_full[1]["content"]

    m_raw, _ = build_think_messages(sample, request="tóm tắt", think_mode="off_raw")
    assert SYSTEM_PROMPT_THINK in m_raw[0]["content"]
    assert "[d0_s0]" in m_raw[1]["content"]

    m_clean, _ = build_think_messages(sample, request="tóm tắt", think_mode="off_clean")
    assert SYSTEM_PROMPT_NO_THINK in m_clean[0]["content"]
    assert "[d0_s0]" not in m_clean[1]["content"]
    assert "<think>" not in m_clean[0]["content"]

    m_lite, _ = build_think_messages(sample, request="tóm tắt", think_mode="lite")
    assert SYSTEM_PROMPT_THINK_LITE in m_lite[0]["content"]
    assert "[d0_s0]" not in m_lite[1]["content"]


def test_vllm_client_payload_and_structured_lite_bump() -> None:
    seen: list[dict[str, Any]] = []

    def mock_transport(payload: dict[str, Any], url: str) -> dict[str, Any]:
        seen.append(payload)
        return {
            "choices": [{"message": {"content": "SUPPORTED\nKhớp nguồn."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }

    cfg = BookSumV3Config(
        enable_thinking=True,
        think_policy="G2_m4_gate_lite",
        lite_think_max_tokens=160,
    )
    client = DualProtocolVLLMClient(cfg, transport=mock_transport)
    logs: list[dict[str, Any]] = []
    client.generate_structured("System", "User", max_tokens=128, stage="mode4_grounding_gate", call_logs=logs)
    assert seen[0]["chat_template_kwargs"]["enable_thinking"] is True
    assert seen[0]["max_tokens"] == 288
    assert logs[0]["think_mode"] == "lite"
    assert logs[0]["stage_group"] == "mode4_grounding_gate"

    cfg_off = BookSumV3Config(enable_thinking=True, think_policy="M2_S1_l1_off")
    client_off = DualProtocolVLLMClient(cfg_off, transport=mock_transport)
    logs2: list[dict[str, Any]] = []
    client_off.summarize_think(["Văn bản thử nghiệm."], request="tóm tắt", stage="mode2_l1_ch3", call_logs=logs2)
    assert seen[1]["chat_template_kwargs"]["enable_thinking"] is False
    assert "[d0_s0]" not in seen[1]["messages"][1]["content"]
    assert logs2[0]["think_mode"] == "off_clean"
    assert logs2[0]["stage_group"] == "mode2_l1_map"


def test_m2_s4_escalate_on_retry() -> None:
    cfg = BookSumV3Config(enable_thinking=True, think_policy="M2_S4_escalate")
    observed_modes: list[str] = []

    def _gen(temp: float, mtoks: int) -> dict[str, Any]:
        observed_modes.append(resolve_think_mode(cfg, "mode2_l1_ch1"))
        return {"summary": "ngắn"}

    def _ver(res: dict[str, Any]) -> VerificationResult:
        return VerificationResult(passed=False, failed_checks=["not_truncated"])

    call_with_retry(_gen, _ver, max_attempts=2)
    assert observed_modes == ["off_clean", "full"]

    with retry_attempt_context(1):
        assert resolve_think_mode(cfg, "mode2_l2_r1_g1") == "off_clean"
    with retry_attempt_context(2):
        assert resolve_think_mode(cfg, "mode2_l2_r1_g1") == "full"


def test_pilot_subset_and_analyzer_e2e(tmp_path: Path) -> None:
    books = []
    buckets = ["<4K", "4K-16K", "16K-32K", "32K-128K", ">128K"]
    for i in range(15):
        books.append(
            {
                "book_id": f"book_{i:02d}",
                "split": "CONTROVERSIAL" if i < 4 else "SAFE",
                "bucket": buckets[i % len(buckets)],
                "genre": "fiction" if i % 2 == 0 else "non_fiction",
                "est_tokens": 2000 * (i + 1),
                "roles": ["mode1_intro", "mode3_aspect", "mode4_query"],
                "queries": [{"question": "Q?"}],
            }
        )
    pilot = pick_pilot_books(books, n_safe=9, n_ctrv=3, seed=42)
    assert len(pilot) == 12
    assert sum(1 for b in pilot if b["split"] == "SAFE") == 9
    assert sum(1 for b in pilot if b["split"] != "SAFE") == 3
    probe = pick_probe_books(books)
    assert len(probe) == 3

    # Build synthetic A0 vs M2_S1_l1_off results
    for arm, lat, ctok, thc, faith in [
        ("A0", 12.0, 1000, 2400, 4.0),
        ("M2_S1_l1_off", 7.0, 500, 200, 3.95),
    ]:
        adir = tmp_path / "arms" / arm
        tdir = adir / "artifacts" / "traces"
        tdir.mkdir(parents=True, exist_ok=True)
        rows = []
        luna_rows = []
        for i in range(4):
            uid = f"{arm}_{i}"
            rows.append(
                {
                    "sample_uid": uid,
                    "split": "SAFE",
                    "mode": "sequential",
                    "book_id": f"b{i}",
                    "probe_id": "",
                    "latency_s": lat + i * 0.2,
                    "completion_tokens": ctok,
                    "thinking_chars": thc,
                    "prompt_tokens": 5000,
                    "n_llm_calls": 10,
                    "clean_output": True,
                    "truncated": False,
                    "degenerate": False,
                    "is_over_refusal": False,
                }
            )
            luna_rows.append({"sample_uid": uid, "scores": {"faithfulness": faith, "completeness": 4.0}})
            (tdir / f"{uid}.json").write_text(
                json.dumps({"call_logs": [{"stage_group": "mode2_l1_map", "latency_s": lat, "completion_tokens": ctok, "thinking_chars": thc}]}),
                encoding="utf-8",
            )
        (adir / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        (adir / "luna_scores.jsonl").write_text("\n".join(json.dumps(r) for r in luna_rows) + "\n", encoding="utf-8")

    report, rec = analyze(tmp_path, baseline_arm="A0", n_resamples=200, seed=42)
    cmp = report["comparisons"]["M2_S1_l1_off"]
    assert cmp["verdict"] == "PASS_ACCEPT"
    assert cmp["overall"]["completion_tokens"]["delta_pct"] == -50.0
    assert rec["think_stage_overrides"]["mode2_l1_map"] == "off_clean"
