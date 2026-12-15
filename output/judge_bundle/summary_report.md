# BookSum Baselines & Product Evaluation Report

## 1. Tổng hợp theo System / Split / Mode

| System | Split | Mode | Total | OK | OK Rate | p50 (s) | p95 (s) | s/10K tok | Calls | Tokens | Words | Read (m) | Clean | Unsup/100w | Redund | Refusal | BGE H/M/T | Luna Avg |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| anhha_acc:summ-8b | SAFE | generic_seq | 10 | 10 | 100.0% | 34.035 | 170.1 | 16.149 | 47.3 | 91683.1 | 231.5 | 1.052 | 0.0% | 0.074 | 0.055 | 0.0% | 0.657/0.617/0.608 | 2.64 |
| anhha_long_sum | SAFE | generic_seq | 10 | 0 | 0.0% | - | - | - | - | - | - | - | - | - | - | - | - | - |
| anhha_think:summ-8b | SAFE | generic_seq | 10 | 4 | 40.0% | 4.18 | 4.914 | 21.495 | 1.0 | 7570.75 | 244.0 | 1.109 | 100.0% | 0.0 | 0.002 | 0.0% | 0.722/0.668/0.681 | 3.90 |
| summ_infer:summ-8b | SAFE | generic_seq | 10 | 10 | 100.0% | 13.587 | 38.564 | 17.905 | 17.6 | 89978.1 | 243.6 | 1.107 | 100.0% | 0.0 | 0.013 | 0.0% | 0.68/0.658/0.646 | 3.26 |

## 2. Độ tin cậy & p50 Latency theo Bucket độ dài

| System | Bucket | Total | OK | OK Rate | p50 (s) |
|---|---|---:|---:|---:|---:|
| anhha_acc:summ-8b | 16K-32K | 2 | 2 | 100.0% | 34.035 |
| anhha_acc:summ-8b | 32K-128K | 2 | 2 | 100.0% | 120.888 |
| anhha_acc:summ-8b | 4K-16K | 2 | 2 | 100.0% | 11.688 |
| anhha_acc:summ-8b | <4K | 2 | 2 | 100.0% | 3.112 |
| anhha_acc:summ-8b | >128K | 2 | 2 | 100.0% | 168.543 |
| anhha_long_sum | 16K-32K | 2 | 0 | 0.0% | - |
| anhha_long_sum | 32K-128K | 2 | 0 | 0.0% | - |
| anhha_long_sum | 4K-16K | 2 | 0 | 0.0% | - |
| anhha_long_sum | <4K | 2 | 0 | 0.0% | - |
| anhha_long_sum | >128K | 2 | 0 | 0.0% | - |
| anhha_think:summ-8b | 16K-32K | 2 | 0 | 0.0% | - |
| anhha_think:summ-8b | 32K-128K | 2 | 0 | 0.0% | - |
| anhha_think:summ-8b | 4K-16K | 2 | 2 | 100.0% | 4.901 |
| anhha_think:summ-8b | <4K | 2 | 2 | 100.0% | 3.26 |
| anhha_think:summ-8b | >128K | 2 | 0 | 0.0% | - |
| summ_infer:summ-8b | 16K-32K | 2 | 2 | 100.0% | 13.587 |
| summ_infer:summ-8b | 32K-128K | 2 | 2 | 100.0% | 30.186 |
| summ_infer:summ-8b | 4K-16K | 2 | 2 | 100.0% | 9.235 |
| summ_infer:summ-8b | <4K | 2 | 2 | 100.0% | 5.807 |
| summ_infer:summ-8b | >128K | 2 | 2 | 100.0% | 37.951 |
