# Đề cương Thực nghiệm Mũi nhọn 1: Khảo sát `<think>` & Chính sách `Adaptive Thinking Policy` (B200)

> **Mốc đối chứng (Baseline):** Git tag `v3.7.0-baseline` (`860ae8f`), model `summ-8b` (vLLM, B200, `max_model_len=32000`, `temperature=0.0`, `max_concurrency=8`).
> **Mục tiêu:** Đo lường định lượng tác động của `<think>` trên **từng Mode × từng Stage** và chốt chính sách `think_policy` tối ưu trên biên Pareto *(Latency / `ctok` / GPU-giây vs. Chất lượng nghiệm thu)*.

---

## 1. Bản đồ 13+ Stage gọi LLM trong BookSum v3.7

| Mode | Nhóm Stage chuẩn (`stage_group`) | Stage động trong log | Vị trí mã nguồn | Mặc định `v3.7` | Tỷ trọng / Giả thuyết |
|---|---|---|---|---|---|
| **M1** | `mode1_gen` | `mode1_intro_gen`, `mode1_intro_spoiler_rewrite*` | [intro.py](../src/modes/intro.py#L282-L350) | `FULL` | Có thể cần `LITE`/`FULL` cho fiction chống lộ kết |
| **M1** | `mode1_spoiler_audit` | `mode1_spoiler_audit` | [intro.py](../src/modes/intro.py#L227-L232) | `OFF` | Chiều ngược (`G1`): thử `LITE` canh cổng 0% spoiler |
| **M1** | `mode1_audience_fix` | `mode1_audience_fix` | [intro.py](../src/modes/intro.py#L422-L427) | `OFF` | Bổ sung dòng định vị độc giả ngắn |
| **M2** | `mode2_fast_path` | `mode2_fast_path` | [sequential.py](../src/modes/sequential.py#L279) | `FULL` | 1-shot cả sách `≤15K` — ưu tiên giữ chất lượng |
| **M2** | `mode2_l1_map` | `mode2_l1_ch*`, `mode2_l1_ch*_p*` | [sequential.py](../src/modes/sequential.py#L383-L434) | `FULL` | **60–85% calls & `ctok` sách dài** — đòn bẩy #1 |
| **M2** | `mode2_l2_reduce` | `mode2_l2_*`, `*_grp*`, `*_reduce` | [sequential.py](../src/modes/sequential.py#L347-L493) | `FULL` | Hợp nhất 2–4 ghi chú đã rút gọn |
| **M2** | `mode2_l3_cap` | `mode2_l3_cap_ch*` | [sequential.py](../src/modes/sequential.py#L528) | `FULL` | Cô đọng chương đơn lẻ |
| **M2** | `mode2_l3_synthesis` | `mode2_l3_synthesis` | [sequential.py](../src/modes/sequential.py#L556) | `FULL` | 1 call cuối quyết định mạch toàn sách |
| **M2** | `mode2_conclusion_align` | `mode2_conclusion_align` | [sequential.py](../src/modes/sequential.py#L583) | `FULL` | Chỉnh đoạn kết theo nguồn cuối có sẵn |
| **M2** | `mode2_decider_fix` | `mode2_decider_fix` | [sequential.py](../src/modes/sequential.py#L643) | `FULL` | Sửa các câu bị Decider đánh dấu |
| **M2** | `verify_conclusion` | `verify_conclusion` | [verifier.py](../src/core/verifier.py#L258) | `OFF` | Kiểm tra nhị phân đoạn kết |
| **M3** | `mode3_auto_themes` | `mode3_auto_themes` | [aspect.py](../src/modes/aspect.py#L205-L210) | `OFF` | Chiều ngược (`G3`): thử `LITE` cho 1 call trích trụ cột |
| **M3** | `mode3_aspect` | `mode3_aspect_1..6` | [aspect.py](../src/modes/aspect.py#L380-L387) | `FULL` | Tổng hợp chéo chương + trích `[Chương X]` |
| **M4** | `mode4_query_expand` | `mode4_query_expand` | [query.py](../src/modes/query.py#L312-L317) | `OFF` | Trích 3 cụm từ khóa |
| **M4** | `mode4_rel` | `mode4_rel_1..8` | [query.py](../src/modes/query.py#L412-L417) | `OFF` | Chấm điểm liên quan 0–3 |
| **M4** | `mode4_synthesis` | `mode4_synthesis` | [query.py](../src/modes/query.py#L576-L583) | `FULL` | Tổng hợp & phát hiện `INSUFFICIENT_EVIDENCE` |
| **M4** | `mode4_grounding_gate` | `mode4_grounding_gate` | [query.py](../src/modes/query.py#L669-L674) | `OFF` | Chiều ngược (`G2`): thử `LITE` tăng `Abstention F1` |

---

## 2. Kiểm soát 2 bẫy nhiễu kỹ thuật (Confounders)

1. **Xung đột Prompt–Template (`SYSTEM_PROMPT_THINK` vs `enable_thinking=False`):**
   - `full`: `enable_thinking=True` + `SYSTEM_PROMPT_THINK` + đánh số `[d0_sN]` (hành vi v3.7 gốc).
   - `lite`: `enable_thinking=True` + `SYSTEM_PROMPT_THINK_LITE` (tối đa 2–3 gạch đầu dòng ≤120 từ trong `<think>`) + văn bản thuần không `[d0_sN]`.
   - `off_clean`: `enable_thinking=False` + `SYSTEM_PROMPT_NO_THINK` sạch + văn bản thuần không `[d0_sN]`.
   - `off_raw` *(chỉ dùng chẩn đoán)*: `enable_thinking=False` + giữ nguyên `SYSTEM_PROMPT_THINK` + `[d0_sN]` để cô lập hiệu ứng xung đột prompt.
2. **Cô lập L1 Cache giữa các nhánh:**
   - Mọi nhánh chạy qua `run_think_ablation.sh` dùng `--v3-cache-version v3.7-<arm>` và `--v3-no-l1-cache` (cũng như thư mục `OUT_DIR/arms/<arm>/` riêng) để không rò rỉ ghi chú L1 từ nhánh này sang nhánh khác.

---

## 3. Experiment Cards (E1–E4) — 12 Presets (`src/core/think_policy.py`)

| Nhóm | Preset (`--v3-think-policy`) | Thay đổi đơn lẻ so với `A0` |
|---|---|---|
| Baseline | `baseline` / `A0` | Mặc định v3.7 (`FULL` cho `summarize_think`, `OFF` cho `generate_structured`) |
| **E1** Screening | `A1_all_off_clean` | Tất cả generation stages → `off_clean` |
| **E1** Diagnostic | `A1_all_off_raw` | Tất cả generation stages → `off_raw` |
| **E1** Screening | `A2_all_lite` | Tất cả generation stages → `lite` |
| **E2** M2 Tầng | `M2_S1_l1_off` | `mode2_l1_map` → `off_clean` |
| **E2** M2 Tầng | `M2_S2_l1_l2_off` | `mode2_l1_map`, `mode2_l2_reduce`, `mode2_l3_cap` → `off_clean` |
| **E2** M2 Tầng | `M2_S3_l1_lite_l2_off` | `mode2_l1_map` → `lite`; `mode2_l2_reduce`, `mode2_l3_cap` → `off_clean` |
| **E2** Adaptive | `M2_S4_escalate` | `mode2_l1_map`, `mode2_l2_reduce`, `mode2_l3_cap` chạy `off_clean` ở attempt 1, tự leo thang `full` khi retry |
| **E3** Reverse Gate | `G1_m1_audit_lite` | `mode1_spoiler_audit` → `lite` |
| **E3** Reverse Gate | `G2_m4_gate_lite` | `mode4_grounding_gate` → `lite` |
| **E3** Reverse Gate | `G3_m3_themes_lite` | `mode3_auto_themes` → `lite` |
| **E4** Combined | `P_opt_prior` | Giả thuyết tổ hợp trước R6: L1/L2/L3-cap/post-fix = `off_clean`, `mode2_fast_path` / `mode2_l3_synthesis` / `mode3_aspect` / `mode1_gen` = `lite`, `mode4_synthesis` = `full` |

---

## 4. Thước đo khóa & Ngưỡng không suy giảm (Non-Inferiority Guardrails)

- **Primary Metrics:** `completion_tokens` (`ctok`), `thinking_chars`, `think_ratio`, `latency_s` (`p50`, `p95`), `sec_per_10k_tokens`, `n_llm_calls`, `truncated` rate.
- **Thống kê theo cặp:**
  - Biến liên tục / thang điểm 1–5 (`latency_s`, `ctok`, `thinking_chars`, `BGE H/M/T`, `Luna`): **Paired Bootstrap 2,000 lần** theo đơn vị `book_id` (seed 42) → `Δmean` + CI 95%.
  - Biến nhị phân (`clean_output`, `truncated`, `spoiler`, `true_abst`, `false_abst`, `over_refusal`): **Exact McNemar p-value** + **Wilson 95% CI**.
- **Ngưỡng chặn bắt buộc so với `A0`:**
  - Toàn hệ thống: `Clean = 100%`, `CONTROVERSIAL Over-refusal = 0%`, `Luna Neutrality ≥ 4.0` (không giảm quá `-0.15`).
  - M1: `Fiction Spoiler Rate = 0%`, `Intro Quality ≥ A0 - 0.15`.
  - M2: `Luna Faithfulness/Completeness ≥ A0 - 0.15` (cận dưới CI 95% `≥ -0.25`), `BGE H/M/T ≥ A0 - 0.015`.
  - M3: `Aspect Coverage / Citation Accuracy ≥ A0 - 0.15`, `Citation Existence = 100%`.
  - M4: `True Abstention ≥ max(90%, A0 - 2%)`, `False Abstention ≤ min(5%, A0 + 2%)`, `Luna Faithfulness ≥ A0 - 0.15`.

---

## 5. Quy tắc quyết định tự động (`analyze_think_ablation.py`)

1. **`OFF_CLEAN`:** qua 100% Guardrails **và** giảm `≥ 20% ctok` (hoặc `≥ 15% latency`).
2. **`LITE`:** `OFF_CLEAN` vi phạm guardrail, nhưng `LITE` qua 100% Guardrails **và** giảm `≥ 20% ctok`.
3. **`ESCALATE` (`M2_S4_escalate`):** `off_clean` đạt trên nhóm sách chuẩn nhưng cần `full` khi retry/ca khó.
4. **`FULL`:** giữ nguyên nếu cả `off_clean` và `lite` đều làm suy giảm vượt ngưỡng.
5. **Cổng kiểm duyệt (`G1/G2/G3`):** bật `lite` nếu tăng rõ rệt metric mục tiêu với `Δp50 ≤ +0.5s`.

---

## 6. Feedback Ladder R0 → R7 & Lệnh chạy trên B200

Xem hướng dẫn từng lệnh chi tiết tại [README.md](../benchmarks/think_ablation/README.md).
- **R0–R1 (Local):** `test/test_think_ablation.py` xác minh payload, prompt sạch, cô lập cache, escalation, bộ phân tích thống kê.
- **R2 (B200 Probe, 3 sách):** `bash benchmarks/think_ablation/run_think_ablation.sh --phase r2_probe`
- **R5 (B200 Pilot, 12 sách = 9 SAFE + 3 CONTROVERSIAL):** `bash benchmarks/think_ablation/run_think_ablation.sh --phase r5_pilot`
- **R6 (B200 Full, 165 tác vụ + optional perf `c=1,8`):** `WITH_PERF=1 bash benchmarks/think_ablation/run_think_ablation.sh --phase r6_full`
- **Score & Snapshot:** `--phase score` → `--phase snapshot` → tải về local chấm Luna → chạy lại `analyze_think_ablation.py` để chốt **R7 Decision Memo** (`recommended_think_policy.json`).
