# Pillar 1 — Think Ablation Suite (B200)

Bộ thực nghiệm định lượng tác động của `<think>` trên từng **Mode × Stage** của BookSum v3.7 (`v3.7.0-baseline`). Xem đề cương đầy đủ tại [exp_p1_think_ablation_design.md](../../docs/exp_p1_think_ablation_design.md).

## Quy trình chạy trên server B200

Đảm bảo `summ-8b` đang phục vụ ở `THINK_SERVER` và đã có thư mục `BASE_DIR` chứa `manifest.json` của Eval v2.

```bash
export BASE_DIR=benchmarks/safe_baselines/results/booksum_eval_v2
export OUT_DIR=benchmarks/safe_baselines/results/think_ablation_v1
export THINK_SERVER=http://localhost:8180
export MODEL_ID=summ-8b
export BGE_M3_PATH=/workspace/storage-shared/nlp/dungdx4/BERT/bge-m3
# Bật nếu System One Decider đang chạy:
# export DECIDER_URL=http://localhost:8300

# 1. R2/R3 Diagnostic Probe (3 sách: A0 vs OFF_RAW vs OFF_CLEAN vs LITE)
bash benchmarks/think_ablation/run_think_ablation.sh --phase r2_probe

# 2. R5 Stratified Pilot (12 sách = 9 SAFE + 3 CONTROVERSIAL, toàn bộ E1/E2/E3)
bash benchmarks/think_ablation/run_think_ablation.sh --phase r5_pilot

# 3. R6 Full Study (165 tác vụ) cho A0 + các nhánh thắng ở R5 + P_opt_prior
WITH_PERF=1 ARMS="A0,M2_S1_l1_off,M2_S2_l1_l2_off,P_opt_prior" \
  bash benchmarks/think_ablation/run_think_ablation.sh --phase r6_full

# 4. Chấm BGE-M3 + đóng gói judge bundle + phân tích thống kê
bash benchmarks/think_ablation/run_think_ablation.sh --phase score
bash benchmarks/think_ablation/run_think_ablation.sh --phase snapshot
```

## Chấm Luna trên máy cá nhân & chốt R7

Sau khi tải `think_ablation_v1_snapshot.tar.gz` + `.sha256` về máy cá nhân, giải nén, chấm `luna_scores.jsonl` cho từng thư mục `arms/<arm>/`, rồi chạy lại:

```bash
python3 benchmarks/think_ablation/analyze_think_ablation.py \
  --out-dir /path/to/think_ablation_v1 \
  --baseline A0
```

Đầu ra tại `ablation_report/`:
- `think_ablation_report.md` (bảng so sánh Paired Bootstrap 95% CI + stage breakdown)
- `think_ablation_stats.json`
- `recommended_think_policy.json` (chính sách tự động theo quy tắc Non-Inferiority)
