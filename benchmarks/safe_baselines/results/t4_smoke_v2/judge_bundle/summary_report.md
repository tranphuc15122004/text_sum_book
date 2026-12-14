# BookSum Baselines & Product Evaluation Report

## 1. Tổng hợp theo System / Split / Mode

| System | Split | Mode | Total | OK | OK Rate | p50 (s) | p95 (s) | s/10K tok | Calls | Tokens | Words | Read (m) | Clean | Unsup/100w | Redund | Refusal | BGE H/M/T | Luna Avg |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| anhha_acc:Qwen/Qwen3-4B | SAFE | generic_seq | 2 | 2 | 100.0% | 44.784 | 70.835 | 228.23 | 2.5 | 4187.5 | 164.0 | 0.746 | 100.0% | 0.0 | 0.003 | 0.0% | 0.619/0.627/0.641 | 4.20 |
| anhha_acc:Qwen/Qwen3-4B | SAFE | intro | 2 | 2 | 100.0% | 34.053 | 54.733 | 165.891 | 2.5 | 4022.5 | 136.0 | 0.618 | 100.0% | 0.406 | 0.0 | 0.0% | - | - |
| anhha_think:Qwen/Qwen3-4B | SAFE | generic_seq | 2 | 1 | 50.0% | 18.219 | 18.219 | 329.458 | 1.0 | 1516.0 | 147.0 | 0.668 | 100.0% | 3.401 | 0.013 | 0.0% | 0.712/0.675/0.738 | 4.20 |
| anhha_think:Qwen/Qwen3-4B | SAFE | intro | 2 | 1 | 50.0% | 20.919 | 20.919 | 378.282 | 1.0 | 1553.0 | 158.0 | 0.718 | 100.0% | 6.329 | 0.0 | 0.0% | - | - |
| summ_infer:Qwen/Qwen3-4B | SAFE | generic_seq | 2 | 1 | 50.0% | 266.781 | 266.781 | 4824.25 | 3.0 | 6609.0 | 207.0 | 0.941 | 100.0% | 0.0 | 0.005 | 0.0% | 0.723/0.688/0.701 | 4.20 |
| summ_infer:Qwen/Qwen3-4B | SAFE | intro | 2 | 1 | 50.0% | 143.245 | 143.245 | 2590.325 | 3.0 | 5798.0 | 179.0 | 0.814 | 100.0% | 0.0 | 0.0 | 0.0% | - | - |

## 2. Độ tin cậy & p50 Latency theo Bucket độ dài

| System | Bucket | Total | OK | OK Rate | p50 (s) |
|---|---|---:|---:|---:|---:|
| anhha_acc:Qwen/Qwen3-4B | 4K-16K | 2 | 2 | 100.0% | 65.38 |
| anhha_acc:Qwen/Qwen3-4B | <4K | 2 | 2 | 100.0% | 13.457 |
| anhha_think:Qwen/Qwen3-4B | 4K-16K | 2 | 0 | 0.0% | - |
| anhha_think:Qwen/Qwen3-4B | <4K | 2 | 2 | 100.0% | 19.569 |
| summ_infer:Qwen/Qwen3-4B | 4K-16K | 2 | 0 | 0.0% | - |
| summ_infer:Qwen/Qwen3-4B | <4K | 2 | 2 | 100.0% | 205.013 |
