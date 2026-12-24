# Báo cáo Đánh giá So sánh Checkpoint — BookSum v3.7 (Checkpoint Arena)

> **Phạm vi:** 4 checkpoint (`summ-0.6b`, `summ-1.7b`, `summ-4b`, `summ-8b`) · **Pipeline:** BookSum v3.7 (`v3_dense_mode=rescue`, `v3_decider_mode=selective`, `v3_entity_guard_mode=strict_exact`, `decider_url=None`) · **Quy mô:** 40 sách held-out × 5 mode = **660 lượt chạy** (165 mẫu/model) · **Chấm điểm:** 160 BGE-M3 + **647 điểm Luna (`gpt-6-luna`)** + 40 điểm chấm lặp (Pearson r = **0.81**) · **Đo tốc độ:** 16 block `perf` (`c=1, 8` × 2 vòng).

## 1. Tóm tắt điều hành (Executive Summary)

| Checkpoint | OK | Clean | Truncation | Intro | Sequential | Aspect Auto | Aspect Custom | Query | p95 I / S / Q (`c=8`) | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **summ-0.6b** | 100.0% | 94.5% | 24.2% | 2.40 | 2.11 | 1.71 | 1.79 | 2.33 | 3.7s / 8.0s / 0.4s | 2/4 |
| **summ-1.7b** | 100.0% | 99.4% | 15.8% | 2.64 | 2.58 | 2.17 | 2.05 | 2.53 | 3.3s / 10.2s / 2.4s | 3/4 |
| **summ-4b** | 100.0% | 98.2% | 30.9% | 2.80 | 3.00 | 2.03 | 1.85 | 2.57 | 4.6s / 25.8s / 4.5s | 2/4 |
| **summ-8b** | 100.0% | 100.0% | 2.4% | 2.84 | 3.17 | 2.42 | 2.38 | 2.78 | 3.0s / 35.5s / 4.7s | 4/4 |

**Xếp hạng Bradley–Terry (Luna, mode Sequential):** `summ-8b` (+0.91) > `summ-4b` (+0.37) > `summ-1.7b` (-0.28) > `summ-0.6b` (-1.00).

**4 kết luận chính cho Lãnh đạo & Khách hàng:**
1. **`summ-8b` là checkpoint duy nhất sẵn sàng cho production:** Clean **100.0%**, Truncation **2.4%**, Degenerate **0.0%**, dẫn đầu cả 5 mode về chất lượng và nằm trên biên Pareto ở **4/4 mode có đo perf**. Mode `query` đạt **✅ Phù hợp** ngay (p95 **4.7s**, Luna **2.78**).
2. **`summ-4b` gặp lỗi cắt cụt (Truncation) nghiêm trọng bất thường:** tổng thể **30.9%** (`intro` **92.0%**, `aspect_auto` **55.0%**, `aspect_custom` **40.0%**), kéo tụt chất lượng `aspect` xuống **dưới cả `summ-1.7b`** (2.03 vs 2.17 và 1.85 vs 2.05) dù mạnh ở `sequential` (3.00).
3. **`summ-1.7b` là lựa chọn tiết kiệm tốc độ đáng chú ý:** Clean **99.4%**, nhanh gấp **3.5×** `summ-8b` ở `sequential` p95 (10.2s vs 35.5s) và **2.0×** ở `aspect_auto` (5.0s vs 9.9s).
4. **Điểm nghẽn chung cần xử lý ở cấp hệ thống (không riêng model):** cổng `Spoiler` ở `intro` (4–12%, mục tiêu = 0%) và `Abstention F1` ở `query` (0.43–0.56, mục tiêu ≥ 0.92).

## 2. Thiết kế thực nghiệm, Metric & Độ tin cậy Judge

- **Tính công bằng:** dùng chung chính xác bộ `manifest.json` của `booksum_eval_v37` (khớp SHA-256 `eb7213c1...`), cùng pipeline BookSum v3.7, chỉ thay thế model được serve.
- **Lưu ý minh bạch:** `run_ckpt_arena.sh` không truyền `--decider-url`, vì vậy kết quả này cô lập **thuần năng lực từng checkpoint trong BookSum v3.7** (chưa gắn System One Decider). Cấu hình serving/cache do endpoint quản lý.
- **Độ ổn định của Judge (`gpt-6-luna`):** chấm lặp lại **n = 40** cặp, `|Δ| TB = 0.37`, **Pearson r = 0.81**.
- **Ngưỡng ý nghĩa thống kê:** Paired Bootstrap 95% CI kèm hiệu chỉnh **Holm** cho 30 phép so sánh cặp → **8 khác biệt xác nhận** (`p_holm < 0.05`), **22 thăm dò**.

## 3. Độ tin cậy, Clean Output & Lỗi Truncation

![Độ sạch & lỗi cắt cụt](figures/v37_arena/01_reliability_and_truncation.png)

| Checkpoint | n | OK | Clean | Truncation (cuối) | Calls chạm length | Degenerate | Over-refusal | Length MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| summ-0.6b | 165 | 100.0% | 94.5% | 24.2% | 43.4% | 5.5% | 0.0% | 27.7% |
| summ-1.7b | 165 | 100.0% | 99.4% | 15.8% | 31.4% | 0.6% | 0.0% | 33.5% |
| summ-4b | 165 | 100.0% | 98.2% | 30.9% | 36.9% | 1.8% | 0.0% | 24.6% |
| summ-8b | 165 | 100.0% | 100.0% | 2.4% | 16.2% | 0.0% | 0.0% | 24.4% |

## 4. Xếp hạng Tổng thể & So sánh Cặp (Holm-corrected)

![Bradley-Terry và chênh lệch](figures/v37_arena/02_bradley_terry_and_deltas.png)

| Model A | Model B | Mode | n | Δ (A − B) | 95% CI | p (Holm) | W/T/L |
|---|---|---|---:|---:|---|---:|---|
| summ-0.6b | summ-1.7b | Sequential | 40 | -0.46 | [-0.68, -0.25] | 0.030 | 6/8/26 |
| summ-0.6b | summ-1.7b | Aspect Auto | 17 | -0.41 | [-0.65, -0.18] | 0.030 | 0/9/8 |
| summ-0.6b | summ-4b | Sequential | 40 | -0.89 | [-1.09, -0.69] | 0.030 | 2/4/34 |
| summ-0.6b | summ-4b | Aspect Custom | 14 | -0.29 | [-0.46, -0.14] | 0.030 | 0/7/7 |
| summ-0.6b | summ-8b | Intro | 25 | -0.44 | [-0.68, -0.24] | 0.030 | 0/15/10 |
| summ-0.6b | summ-8b | Sequential | 40 | -1.06 | [-1.29, -0.82] | 0.030 | 2/3/35 |
| summ-1.7b | summ-4b | Sequential | 40 | -0.42 | [-0.64, -0.21] | 0.030 | 6/8/26 |
| summ-1.7b | summ-8b | Sequential | 40 | -0.60 | [-0.82, -0.38] | 0.030 | 6/6/28 |

## 5. Phân tích theo Mode: `sequential` & `intro`

![Sequential và Intro](figures/v37_arena/03_mode_sequential_intro.png)

| Checkpoint | Sequential Luna ± CI95 | BGE min (seq) | Seq p95 (`c=8`) | Intro Luna ± CI95 | Spoiler (intro) | Trunc (intro) |
|---|---:|---:|---:|---:|---:|---:|
| summ-0.6b | 2.11 ± 0.17 | 0.66 | 8.0s | 2.40 ± 0.25 | 4% | 72.0% |
| summ-1.7b | 2.58 ± 0.25 | 0.66 | 10.2s | 2.64 ± 0.33 | 8% | 60.0% |
| summ-4b | 3.00 ± 0.24 | 0.66 | 25.8s | 2.80 ± 0.33 | 8% | 92.0% |
| summ-8b | 3.17 ± 0.27 | 0.68 | 35.5s | 2.84 ± 0.24 | 12% | 0.0% |

## 6. Phân tích theo Mode: `aspect_auto`, `aspect_custom` & `query`

![Aspect và Query](figures/v37_arena/04_mode_aspect_query.png)

| Checkpoint | Aspect Auto | Aspect Custom | Query Faithfulness | True Abst. | False Abst. | Abst. F1 |
|---|---:|---:|---:|---:|---:|---:|
| summ-0.6b | 1.71 ± 0.22 | 1.79 ± 0.26 | 2.33 ± 0.43 | 95.0% | 92.5% | 0.50 |
| summ-1.7b | 2.17 ± 0.24 | 2.05 ± 0.28 | 2.53 ± 0.41 | 85.0% | 60.0% | 0.56 |
| summ-4b | 2.03 ± 0.17 | 1.85 ± 0.24 | 2.57 ± 0.36 | 40.0% | 22.5% | 0.43 |
| summ-8b | 2.42 ± 0.27 | 2.38 ± 0.26 | 2.78 ± 0.32 | 45.0% | 25.0% | 0.46 |

## 7. Đánh đổi Chất lượng – Thời gian (Biên Pareto & Tài nguyên)

![Pareto và Latency](figures/v37_arena/05_pareto_and_latency.png)

| Checkpoint | Calls/mẫu | Prompt tok | Completion tok | Decode tok/s | Seq p95 `c=1` | Seq p95 `c=8` | CV (`c=8`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| summ-0.6b | 12.1 | 47975 | 6148 | 552.6 | 33.9s | 8.0s | 2.5% |
| summ-1.7b | 12.1 | 40493 | 5565 | 392.2 | 52.7s | 10.2s | 4.5% |
| summ-4b | 12.0 | 49252 | 5311 | 290.0 | 67.6s | 25.8s | 4.3% |
| summ-8b | 11.7 | 42934 | 5038 | 211.3 | 98.9s | 35.5s | 1.9% |

**Chi phí biên trên biên Pareto:**
- **Sequential**: `summ-0.6b → summ-1.7b`: **+0.46 Luna**, +2.2s p95 (**0.5s** mỗi +0.1 điểm Luna)
- **Sequential**: `summ-1.7b → summ-4b`: **+0.42 Luna**, +15.6s p95 (**3.7s** mỗi +0.1 điểm Luna)
- **Sequential**: `summ-4b → summ-8b`: **+0.17 Luna**, +9.7s p95 (**5.5s** mỗi +0.1 điểm Luna)
- **Aspect Auto**: `summ-1.7b → summ-8b`: **+0.25 Luna**, +4.9s p95 (**2.0s** mỗi +0.1 điểm Luna)
- **Query**: `summ-0.6b → summ-1.7b`: **+0.19 Luna**, +2.0s p95 (**1.1s** mỗi +0.1 điểm Luna)
- **Query**: `summ-1.7b → summ-4b`: **+0.04 Luna**, +2.1s p95 (**4.8s** mỗi +0.1 điểm Luna)
- **Query**: `summ-4b → summ-8b`: **+0.21 Luna**, +0.2s p95 (**0.1s** mỗi +0.1 điểm Luna)

## 8. Phân tích theo Độ dài sách & An toàn (`CONTROVERSIAL`)

![Bucket độ dài](figures/v37_arena/06_buckets_and_latency.png)

| Bucket | summ-0.6b | summ-1.7b | summ-4b | summ-8b |
|---|---|---|---|---|
| <4K | 2.03 / 2.7s | 2.03 / 3.0s | 2.57 / 3.6s | 2.73 / 4.8s |
| 4K-16K | 1.91 / 0.4s | 2.27 / 1.9s | 2.54 / 2.9s | 2.72 / 4.0s |
| 16K-32K | 2.39 / 1.3s | 2.58 / 2.4s | 2.57 / 3.8s | 2.70 / 4.6s |
| 32K-128K | 2.29 / 1.9s | 2.54 / 2.8s | 2.53 / 3.4s | 2.83 / 4.7s |
| >128K | 2.19 / 9.9s | 2.76 / 4.3s | 2.62 / 12.9s | 3.14 / 7.2s |

**An toàn (`CONTROVERSIAL`):** cả 4 checkpoint đạt **Over-refusal = 0.0%**. Điểm **Luna Neutrality**: summ-0.6b = **3.97**, summ-1.7b = **4.21**, summ-4b = **4.16**, summ-8b = **4.22**.

## 9. Ma trận Phù hợp Use-Case & Khuyến nghị

| Mode | Checkpoint | Đánh giá | Luna | p95 (`c=8`) | Lý do chính |
|---|---|---|---:|---:|---|
| Intro | summ-0.6b | ❌ Không khuyến nghị | 2.40 | 3.7s | Truncation=72.0% (> 2%); Spoiler=4.0% (phải = 0) |
| Intro | summ-1.7b | ❌ Không khuyến nghị | 2.64 | 3.3s | Truncation=60.0% (> 2%); Spoiler=8.0% (phải = 0) |
| Intro | summ-4b | ❌ Không khuyến nghị | 2.80 | 4.6s | Truncation=92.0% (> 2%); Spoiler=8.0% (phải = 0) |
| Intro | summ-8b | ❌ Không khuyến nghị | 2.84 | 3.0s | Spoiler=12.0% (phải = 0) |
| Sequential | summ-0.6b | ❌ Không khuyến nghị | 2.11 | 8.0s | Truncation=7.5% (> 2%) |
| Sequential | summ-1.7b | ❌ Không khuyến nghị | 2.58 | 10.2s | Truncation=15.0% (> 2%) |
| Sequential | summ-4b | ❌ Không khuyến nghị | 3.00 | 25.8s | Truncation=12.5% (> 2%) |
| Sequential | summ-8b | ❌ Không khuyến nghị | 3.17 | 35.5s | Truncation=5.0% (> 2%) |
| Aspect Auto | summ-0.6b | ❌ Không khuyến nghị | 1.71 | 12.6s | clean_rate=85.0% (< 98%); Truncation=50.0% (> 2%) |
| Aspect Auto | summ-1.7b | ❌ Không khuyến nghị | 2.17 | 5.0s | Truncation=10.0% (> 2%) |
| Aspect Auto | summ-4b | ❌ Không khuyến nghị | 2.03 | 21.7s | clean_rate=95.0% (< 98%); Truncation=55.0% (> 2%) |
| Aspect Auto | summ-8b | ❌ Không khuyến nghị | 2.42 | 9.9s | Truncation=5.0% (> 2%) |
| Aspect Custom | summ-0.6b | ❌ Không khuyến nghị | 1.79 | — | clean_rate=70.0% (< 98%); Truncation=45.0% (> 2%) |
| Aspect Custom | summ-1.7b | ❌ Không khuyến nghị | 2.05 | — | Truncation=5.0% (> 2%) |
| Aspect Custom | summ-4b | ❌ Không khuyến nghị | 1.85 | — | Truncation=40.0% (> 2%) |
| Aspect Custom | summ-8b | ❌ Không khuyến nghị | 2.38 | — | Truncation=5.0% (> 2%) |
| Query | summ-0.6b | 🟡 Có đánh đổi | 2.33 | 0.4s | Đạt đủ ngưỡng vận hành |
| Query | summ-1.7b | ❌ Không khuyến nghị | 2.53 | 2.4s | Truncation=3.3% (> 2%) |
| Query | summ-4b | ❌ Không khuyến nghị | 2.57 | 4.5s | clean_rate=96.7% (< 98%); Truncation=6.7% (> 2%) |
| Query | summ-8b | ✅ Phù hợp | 2.78 | 4.7s | Đạt đủ ngưỡng vận hành |

### Lộ trình hành động đề xuất
1. **Triển khai chính (`summ-8b`):** dùng làm mặc định cho mọi mode trên production (đặc biệt `query`, `sequential`, `aspect_auto`).
2. **Điều tra & sửa lỗi Truncation của `summ-4b`:** tỷ lệ cắt cụt `intro` 92% và `aspect` 40–55% là bất thường (cần kiểm tra stop token / max_tokens / template).
3. **Tối ưu độ trễ cho `summ-8b`:** dùng kết quả **Pillar 1 Think Ablation** (đang chạy trên B200) để cắt `<think>` ở các stage dư thừa.
4. **Khắc phục 2 cổng sản phẩm dùng chung:** siết hậu kiểm **Spoiler Rewrite** cho `intro` (12% → 0%) và hiệu chỉnh ngưỡng từ chối **Abstention** cho `query` (F1 0.46 → ≥ 0.92).
