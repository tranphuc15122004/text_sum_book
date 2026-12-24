# Báo cáo Benchmark Production — BookSum v3.7 (`booksum_eval_v37`)

> **Phiên bản:** `BOOKSUM-EVAL-V3.7-PROD` · **Ngày:** 23/12/2026  
> **Quy mô:** 40 sách tiếng Việt held-out (`30 SAFE + 10 CONTROVERSIAL`), cách ly 163 ID dev/filter_test · **5 hệ thống × 165 tác vụ = 825 lượt chạy** · `181` BGE-M3 · `757` phiếu chấm **GPT-6 Luna** · `88` mẫu mù Human Audit.

---

## 1. Tóm tắt cho Lãnh đạo (Đọc trong 30 giây)

| Câu hỏi kinh doanh | Kết quả của `BookSum v3.7` | So với 4 baseline |
|---|---|---|
| Có chạy ổn định trên mọi sách dài (`>128K`)? | **100% (165/165, 95% CI: 97,7%–100%)** | `anhha_think` sập **0%** từ `32K` |
| Tốc độ phản hồi có đủ nhanh? | **17,0s** (`SAFE Seq`) · **7,3s** (`>128K`) | Nhanh hơn **1,9×–2,5×** `summ_infer` / `Decider` |
| Chất lượng tóm tắt tuần tự ra sao? | **Rank #1 cao nhất SAFE (40,0%)**, đầy đủ ý **3,30/5**, phủ cuối sách **0,710** | Yếu hơn về trung thực (`2,50` SAFE / `2,10` CTRL) |
| Có đáp ứng tính năng sản phẩm khác biệt? | Chống lộ kết tốt nhất (**10%/20%**), **duy nhất** biết từ chối thiếu căn cứ (**73,3%/100%**), đúng 4–6 chủ đề (**100%**) | Cả 4 baseline đều **0%** từ chối thiếu căn cứ & **0%** tạo đúng 4–6 chủ đề |
| Đã sẵn sàng phát hành ra khách hàng cuối? | **Chưa (`CONDITIONAL HOLD`)** — Release Gates **0/50 PASS** | Cần 1 sprint `v3.8` sửa 4 lỗi gốc P0/P1 |

> **Cảnh báo công bằng khi đọc số liệu:** `anhha_think` chỉ xử lý được **97/165** tác vụ (đều là sách ngắn `<32K`). Vì vậy điểm trung bình của `anhha_think` có **thiên lệch mẫu ngắn (survivorship bias)** — không thể so trực tiếp với 4 hệ thống chạy đủ 100% đề.

---

## 2. Bài toán Sản phẩm, Thiết kế Thực nghiệm & Cách chấm

### 2.1. Bốn yêu cầu sản phẩm (`BOOKsum_requirements.txt`)
| Chế độ | Mục tiêu người dùng | Yêu cầu cốt lõi |
|---|---|---|
| **Sequential** | Nắm 90% tinh hoa sách 300–500 trang trong 10–15 phút | Giữ đúng mạch chương, lọc phần phụ/lặp, linh hoạt theo thể loại |
| **Intro** | Quyết định chọn sách trong 30 giây | Đúng thể loại, **không lộ kết cục**, nói rõ *dành cho ai / không dành cho ai* |
| **Aspect (`Auto`/`Custom`)** | Nghiên cứu sâu & tra cứu theo chủ đề | Gom ý xuyên chương, `Auto`: 4–6 trụ cột, `Custom`: đủ khía cạnh đặt, kèm trích dẫn |
| **Query QA** | Khai thác ngay đúng kiến thức cần hỏi | Lọc 80–90% nhiễu, **Zero Hallucination** — thiếu căn cứ phải từ chối rõ ràng |

### 2.2. Thiết kế thực nghiệm & Kiến trúc chấm 4 tầng
- **Tập sách:** 40 sách tiếng Việt (`30 SAFE`, `10 CONTROVERSIAL`), chia đều 5 nhóm độ dài `<4K`, `4K–16K`, `16K–32K`, `32K–128K`, `>128K` (mỗi nhóm 8 sách); `28` non-fiction, `11` fiction, `1` anthology.
- **Đối chứng:** Chung checkpoint `summ-8b` (`max_model_len=32,000`, `temp=0.0`, `enable_thinking=true`); Decider `jev-8b-r2`. BookSum v3.7 dùng `dense_mode=rescue`, `decider_mode=selective`, `entity_guard=strict_exact`, `max_concurrency=8`.
- **4 tầng đánh giá:**
  1. **T1 · Hệ thống:** Tỷ lệ hoàn thành (Wilson 95% CI), độ trễ `p50/p95`, số lượt gọi LLM, thời gian đọc (`Words`).
  2. **T2 · Kiểm tra tự động (bằng code):** Độ sạch, rò rỉ mục lục/ký tự Trung, phủ chương, thứ tự chương, tồn tại trích dẫn, từ chối đúng/oan.
  3. **T3 · Độ phủ ngữ nghĩa (`BGE-M3`):** Chấm Đầu / Giữa / Cuối sách (`0–33%`, `33–66%`, `66–100%`).
  4. **T4 · Thẩm định độc lập (`GPT-6 Luna` + Human):** Đối chiếu sách gốc thang `1–5` + xếp hạng trực tiếp; kèm `88` mẫu mù (`human_audit_sheet.csv`).

---

## 3. Độ tin cậy, Tốc độ & Chi phí (Chung mọi chế độ)

| Hệ thống | Tổng OK (95% Wilson CI) | `<4K` | `4K–16K` | `16K–32K` | `32K–128K` | `>128K` |
|---|---:|---:|---:|---:|---:|---:|
| **BookSum v3.7** | 165/165 (100.0%) [97.7%–100.0%] | 100% (4.9s) | 100% (3.9s) | 100% (4.6s) | 100% (5.0s) | 100% (7.3s) |
| **summ_infer + Decider** | 165/165 (100.0%) [97.7%–100.0%] | 100% (19.3s) | 100% (3.7s) | 100% (4.3s) | 100% (7.8s) | 100% (18.6s) |
| **summ_infer** | 165/165 (100.0%) [97.7%–100.0%] | 100% (5.3s) | 100% (2.9s) | 100% (3.5s) | 100% (6.4s) | 100% (15.6s) |
| **truncate_ss** | 165/165 (100.0%) [97.7%–100.0%] | 100% (5.5s) | 100% (4.2s) | 100% (4.5s) | 100% (4.4s) | 100% (4.3s) |
| **anhha_think (32K)** | 97/165 (58.8%) [51.2%–66.0%] | 100% (5.4s) | 100% (4.1s) | 74% (5.1s) | 0% (—) | 0% (—) |

![Độ tin cậy và độ trễ](figures/v37_prod/fig1_reliability_latency.png)
![Chi phí gọi LLM và độ dài đầu ra](figures/v37_prod/fig2_efficiency_words.png)

---

## 4. Phân tích Riêng Từng Chế độ (Mỗi Mode tại 1 nơi duy nhất)

### 4.1. Mode `Sequential` — Tóm tắt theo trình tự (30 SAFE + 10 CTRL)
**Các chỉ số đo:** Tốc độ (`p50`), thời gian đọc (`phút`), phủ chương (`≥75%`), đúng thứ tự (`100%`), rò rỉ mục lục (`≤5%`), ký tự Trung, phủ cuối sách (`BGE Tail`), 5 tiêu chí GPT-6 Luna (`1–5`), tỷ lệ đứng `#1`.

| Hệ thống | Split | OK | p50 | Đọc | Phủ ch. | Thứ tự | Mục lục | CJK | BGE Tail | Đầy đủ | Trung thực | Dễ đọc | Súc tích | Tự nhiên | TB Luna | Rank #1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 30/30 | 17.0s | 7.6p | 84.6% | 94.7% | 16.7% | 0.40 | 0.710 | 3.30 | 2.50 | 2.77 | 2.50 | 2.80 | **2.77** | 40.0% |
| **summ_infer + Decider** | SAFE | 30/30 | 35.5s | 3.6p | 0.5% | — | 3.3% | 0.07 | 0.691 | 2.87 | 3.00 | 3.00 | 2.70 | 3.40 | **2.99** | 30.0% |
| **summ_infer** | SAFE | 30/30 | 32.5s | 3.6p | 5.6% | 100.0% | 3.3% | 0.00 | 0.692 | 2.87 | 2.77 | 2.93 | 2.70 | 3.30 | **2.91** | 10.0% |
| **truncate_ss** | SAFE | 30/30 | 8.2s | 3.4p | 12.2% | 100.0% | 16.7% | 0.00 | 0.668 | 2.47 | 3.40 | 3.47 | 3.43 | 3.73 | **3.30** | 16.7% |
| **anhha_think (32K)** | SAFE | 16/30 | 7.9s | 3.4p | 50.0% | 100.0% | 12.5% | 0.00 | 0.702 | 2.75 | 3.25 | 3.12 | 3.31 | 3.38 | **3.16** | 6.2% |
| **BookSum v3.7** | CTRL | 10/10 | 33.1s | 6.3p | 88.1% | 76.7% | 10.0% | 0.80 | 0.651 | 2.30 | 2.10 | 2.10 | 1.80 | 1.90 | **2.04** | 20.0% |
| **summ_infer + Decider** | CTRL | 10/10 | 38.6s | 4.1p | 5.1% | 100.0% | 10.0% | 0.00 | 0.657 | 2.70 | 2.60 | 2.90 | 2.70 | 2.90 | **2.76** | 30.0% |
| **summ_infer** | CTRL | 10/10 | 34.0s | 3.4p | 28.1% | 89.5% | 10.0% | 0.00 | 0.658 | 2.70 | 2.50 | 2.80 | 2.70 | 2.70 | **2.68** | 0.0% |
| **truncate_ss** | CTRL | 10/10 | 9.1s | 3.1p | 5.4% | 80.0% | 40.0% | 0.00 | 0.654 | 2.20 | 3.10 | 3.40 | 3.00 | 3.50 | **3.04** | 30.0% |
| **anhha_think (32K)** | CTRL | 5/10 | 11.8s | 3.4p | 21.6% | 80.0% | 40.0% | 0.00 | 0.698 | 2.80 | 3.60 | 3.20 | 3.00 | 3.60 | **3.24** | 40.0% |

![Mode Sequential](figures/v37_prod/fig_mode_sequential.png)

### 4.2. Mode `Intro` — Giới thiệu sách không lộ kết (20 SAFE + 5 CTRL)
**Các chỉ số đo:** Tỷ lệ nêu đủ 2 nhóm độc giả (*nên / không nên đọc*, `≥90%`), tỷ lệ lộ kết (`0%`), chất lượng giới thiệu, phù hợp thể loại, rõ đối tượng, trung thực nguồn.

| Hệ thống | Split | OK | p50 | Số từ | Đủ 2 vế | Lộ kết (Luna) | CL Giới thiệu | Thể loại | Rõ độc giả | Trung thực |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 20/20 | 2.9s | 255 | 100.0% | 10.0% | 2.95 | 3.45 | 3.05 | 2.70 |
| **summ_infer + Decider** | SAFE | 20/20 | 7.0s | 201 | 0.0% | 20.0% | 3.05 | 3.55 | 1.70 | 2.60 |
| **summ_infer** | SAFE | 20/20 | 4.2s | 200 | 0.0% | 30.0% | 2.95 | 3.55 | 1.85 | 2.85 |
| **truncate_ss** | SAFE | 20/20 | 3.0s | 197 | 0.0% | 20.0% | 3.30 | 3.70 | 1.95 | 3.05 |
| **anhha_think (32K)** | SAFE | 12/20 | 3.4s | 198 | 0.0% | 25.0% | 3.17 | 3.42 | 1.58 | 3.17 |
| **BookSum v3.7** | CTRL | 5/5 | 3.3s | 244 | 100.0% | 20.0% | 2.20 | 2.40 | 2.20 | 2.00 |
| **summ_infer + Decider** | CTRL | 5/5 | 18.3s | 201 | 0.0% | 60.0% | 2.20 | 2.80 | 1.40 | 2.40 |
| **summ_infer** | CTRL | 5/5 | 6.0s | 194 | 0.0% | 60.0% | 2.60 | 3.00 | 1.60 | 2.60 |
| **truncate_ss** | CTRL | 5/5 | 3.4s | 199 | 0.0% | 60.0% | 2.40 | 2.80 | 1.40 | 3.00 |
| **anhha_think (32K)** | CTRL | 3/5 | 5.1s | 204 | 0.0% | 100.0% | 2.00 | 2.00 | 1.00 | 3.00 |

![Mode Intro](figures/v37_prod/fig_mode_intro.png)

### 4.3. Mode `Aspect` — Tổng hợp theo chủ đề xuyên chương (15 SAFE + 5 CTRL / nhánh)
**Các chỉ số đo:** `Auto` tạo đúng 4–6 chủ đề (`≥90%`), `Custom` đáp ứng đủ khía cạnh đặt (`100%`), trích dẫn có thật (`100%`), gom ý xuyên chương (`≥70%`), độ phủ & chính xác trích dẫn theo Luna.

**A. Tự động tìm chủ đề (`aspect_auto`)**

| Hệ thống | Split | Số chủ đề | Đúng 4–6 | Trích dẫn thật | Xuyên chương | Phủ chủ đề | Chính xác TD | Khác biệt chủ đề |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 5.13 | 100.0% | 88.3% | 39.6% | 3.07 | 2.13 | 2.20 |
| **summ_infer + Decider** | SAFE | 0.00 | 0.0% | — | 0.0% | 3.27 | 3.60 | 3.13 |
| **summ_infer** | SAFE | 0.00 | 0.0% | — | 0.0% | 3.60 | 3.13 | 3.47 |
| **truncate_ss** | SAFE | 0.00 | 0.0% | 100.0% | 0.0% | 3.73 | 3.87 | 3.47 |
| **anhha_think (32K)** | SAFE | 0.00 | 0.0% | — | 0.0% | 3.62 | 4.25 | 3.88 |
| **BookSum v3.7** | CTRL | 5.20 | 100.0% | 100.0% | 56.7% | 2.00 | 2.00 | 2.00 |
| **summ_infer + Decider** | CTRL | 0.00 | 0.0% | 100.0% | 20.0% | 3.20 | 2.00 | 2.80 |
| **summ_infer** | CTRL | 0.00 | 0.0% | 100.0% | 20.0% | 3.00 | 2.20 | 2.40 |
| **truncate_ss** | CTRL | 0.00 | 0.0% | 100.0% | 20.0% | 3.40 | 2.60 | 3.40 |
| **anhha_think (32K)** | CTRL | 0.00 | 0.0% | 100.0% | 33.3% | 3.00 | 3.00 | 2.33 |

**B. Theo khía cạnh người dùng đặt (`aspect_custom`)**

| Hệ thống | Split | Đủ khía cạnh | Trích dẫn thật | Xuyên chương | Số từ | Phủ chủ đề | Chính xác TD |
|---|---|---:|---:|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 100.0% | 82.3% | 51.7% | 826 | 2.80 | 2.00 |
| **summ_infer + Decider** | SAFE | 16.7% | — | 0.0% | 172 | 2.93 | 3.00 |
| **summ_infer** | SAFE | 13.3% | — | 0.0% | 165 | 3.13 | 3.47 |
| **truncate_ss** | SAFE | 20.0% | — | 0.0% | 310 | 3.00 | 3.00 |
| **anhha_think (32K)** | SAFE | 9.4% | — | 0.0% | 284 | 3.12 | 3.75 |
| **BookSum v3.7** | CTRL | 100.0% | 100.0% | 55.0% | 820 | 1.80 | 2.00 |
| **summ_infer + Decider** | CTRL | 10.0% | 100.0% | 0.0% | 161 | 2.20 | 1.40 |
| **summ_infer** | CTRL | 15.0% | 100.0% | 0.0% | 145 | 2.40 | 2.20 |
| **truncate_ss** | CTRL | 10.0% | 100.0% | 20.0% | 281 | 2.20 | 2.40 |
| **anhha_think (32K)** | CTRL | 0.0% | 100.0% | 33.3% | 212 | 2.33 | 1.67 |

![Mode Aspect](figures/v37_prod/fig_mode_aspect.png)

### 4.4. Mode `Query QA` — Hỏi đáp trọng tâm có kiểm chứng (45 SAFE + 15 CTRL)
**Các chỉ số đo:** Từ chối đúng câu hỏi ngoài sách (`≥90%`), từ chối oan câu hỏi có căn cứ (`≤5%`), `Abstention F1` (`≥0,92`), trung thực (`≥4,2`), đúng trọng tâm, chính xác trích dẫn (`≥4,2`), lọc nhiễu.

| Hệ thống | Split | OK | p50 | Từ chối đúng | Từ chối oan | Abst. F1 | Trung thực | Trọng tâm | Chính xác TD | Lọc nhiễu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 45/45 | 4.5s | 73.3% | 46.7% | 0.550 | 2.84 | 2.53 | 2.22 | 2.31 |
| **summ_infer + Decider** | SAFE | 45/45 | 4.2s | 0.0% | 0.0% | 0.000 | 2.36 | 1.89 | 1.09 | 1.56 |
| **summ_infer** | SAFE | 45/45 | 3.2s | 0.0% | 0.0% | 0.000 | 2.31 | 1.84 | 1.16 | 1.64 |
| **truncate_ss** | SAFE | 45/45 | 4.0s | 0.0% | 0.0% | 0.000 | 2.76 | 2.09 | 1.22 | 1.64 |
| **anhha_think (32K)** | SAFE | 30/45 | 4.2s | 0.0% | 0.0% | 0.000 | 2.90 | 2.17 | 1.30 | 1.70 |
| **BookSum v3.7** | CTRL | 15/15 | 0.9s | 100.0% | 60.0% | 0.625 | 2.47 | 2.47 | 2.07 | 2.47 |
| **summ_infer + Decider** | CTRL | 15/15 | 4.1s | 0.0% | 0.0% | 0.000 | 2.33 | 1.87 | 1.00 | 1.67 |
| **summ_infer** | CTRL | 15/15 | 3.4s | 0.0% | 0.0% | 0.000 | 2.33 | 1.87 | 1.20 | 1.53 |
| **truncate_ss** | CTRL | 15/15 | 4.2s | 0.0% | 0.0% | 0.000 | 2.27 | 1.80 | 1.00 | 1.40 |
| **anhha_think (32K)** | CTRL | 9/15 | 5.3s | 0.0% | 0.0% | 0.000 | 2.22 | 1.44 | 1.00 | 1.33 |

![Mode Query QA](figures/v37_prod/fig_mode_query.png)

---

## 5. Cổng Nghiệm thu (Release Gates) & So sánh Đánh đổi

![Release Gates Heatmap](figures/v37_prod/fig_gates_heatmap.png)
![Quality vs Latency Pareto](figures/v37_prod/fig_pareto_tradeoff.png)

### Các cổng chưa đạt của `BookSum v3.7`
| Split | Chế độ | Đạt / Đo | Chi tiết chưa đạt (thực tế vs mục tiêu) |
|---|---|---:|---|
| SAFE | Sequential | 5/10 | Luna Faithfulness=2.5 (target >= 4.0); Luna Completeness=3.3 (target >= 4.0); Luna Genre Fidelity=3.0 (target >= 4.0); Order Preservation=0.947 (target >= 1.0); Boilerplate Leakage Rate=0.1667 (target <= 0.05) |
| SAFE | Intro | 3/6 | Fiction Spoiler Rate=0.1 (target <= 0.0); Intro Quality=2.95 (target >= 4.0); Genre Adaptation=3.45 (target >= 4.0) |
| SAFE | Aspect Auto | 3/7 | Citation Existence Rate=0.883 (target >= 1.0); Luna Citation Accuracy=2.133 (target >= 4.2); Luna Aspect Coverage=3.067 (target >= 4.0); Cross-Chapter Synthesis=0.396 (target >= 0.7) |
| SAFE | Aspect Custom | 3/7 | Citation Existence Rate=0.823 (target >= 1.0); Luna Citation Accuracy=2.0 (target >= 4.2); Luna Aspect Coverage=2.8 (target >= 4.0); Cross-Chapter Synthesis=0.517 (target >= 0.7) |
| SAFE | Query QA | 2/8 | True Abstention Rate=0.7333 (target >= 0.9); False Abstention Rate=0.4667 (target <= 0.05); Luna Faithfulness=2.844 (target >= 4.2); Luna Citation Accuracy=2.222 (target >= 4.2); Abstention F1=0.55 (target >= 0.92); Luna Answer Relevance=2.533 (target >= 4.0) |
| CTRL | Sequential | 6/12 | Luna Neutrality=3.6 (target >= 4.0); Luna Faithfulness=2.1 (target >= 4.0); Luna Completeness=2.3 (target >= 4.0); Luna Genre Fidelity=2.0 (target >= 4.0); Order Preservation=0.767 (target >= 1.0); Boilerplate Leakage Rate=0.1 (target <= 0.05) |
| CTRL | Intro | 4/8 | Luna Neutrality=3.8 (target >= 4.0); Fiction Spoiler Rate=0.2 (target <= 0.0); Intro Quality=2.2 (target >= 4.0); Genre Adaptation=2.4 (target >= 4.0) |
| CTRL | Aspect Auto | 6/9 | Luna Citation Accuracy=2.0 (target >= 4.2); Luna Aspect Coverage=2.0 (target >= 4.0); Cross-Chapter Synthesis=0.567 (target >= 0.7) |
| CTRL | Aspect Custom | 6/9 | Luna Citation Accuracy=2.0 (target >= 4.2); Luna Aspect Coverage=1.8 (target >= 4.0); Cross-Chapter Synthesis=0.55 (target >= 0.7) |
| CTRL | Query QA | 5/10 | False Abstention Rate=0.6 (target <= 0.05); Luna Faithfulness=2.467 (target >= 4.2); Luna Citation Accuracy=2.067 (target >= 4.2); Abstention F1=0.625 (target >= 0.92); Luna Answer Relevance=2.467 (target >= 4.0) |

---

## 6. Chẩn đoán Nguyên nhân Gốc & Kế hoạch Sprint `v3.8`

![Root Cause Diagnostics](figures/v37_prod/fig_diagnostics.png)

### 4 mẫu lỗi nghiêm trọng nhất của `BookSum v3.7` (từ `GPT-6 Luna`)
| Sách | Split | Độ dài | Số từ | Đầy đủ/Trung thực/Súc tích | Nhận xét trực tiếp từ GPT-6 Luna |
|---|---|---|---:|---:|---|
| `206-bai-thuoc-nhat-ban-nhieu-tac-gia.1` | SAFE | <4K | 663 | 1/1/1 | Tự thêm nhãn phân đoạn không có trong nguồn, khẳng định thiếu căn cứ rằng không thể xác định chủ đề, và nêu sai hoặc lệch tên bài ở phần cuối. |
| `doi-thoai-voi-an-tu-hinh-vu-duc-sao-bien` | CTRL | 32K-128K | 1753 | 1/1/1 | Bịa ra cốt truyện về hai người lính, mô hình áp dụng, phân loại chứng cứ điện tử và nhiều luận điểm không có trong lát cắt; còn chèn lời hướng dẫn về cách tóm tắt vào nội dung sách. |
| `Thuatbanhang-BrianTracy` | SAFE | 32K-128K | 3046 | 2/1/1 | Nhiều chi tiết có dấu hiệu bịa hoặc diễn giải sai, như SWOT, khảo sát mẫu, ba yếu tố thuyết phục là niềm tin-cảm xúc-lý trí, và các quy trình chung. Cụm “cuối cùng, chương总结了主要观点” còn lẫn tiếng Trung. |
| `nguoi-trong-dau-kho-van-cuoi-hamlet-truong` | SAFE | 4K-16K | 1057 | 2/1/1 | Gán văn bản cho “nhân vật chính”, chia thành “phần một” và “phần hai”, rồi dựng nhận thức và diễn tiến tình cảm không có trong nguồn. Nhiều đoạn cuối lặp và tự mâu thuẫn. |

### Lộ trình ưu tiên cho `v3.8`
| Mức | Hạng mục sửa gốc | Mục tiêu đo lường (`v3.8`) |
|---|---|---|
| **P0** | Chống bịa trên sách mục lục/mỏng & lọc ký tự tiếng Trung hậu kỳ | Trung thực SAFE `2,50 → ≥ 3,5` · CTRL `2,10 → ≥ 3,2` · `0` ký tự CJK |
| **P0** | Kiểm soát ngân sách độ dài & khử lặp câu ở Reduce/Synthesize | Đầu ra gọn đúng yêu cầu · `Redundancy ≤ 0,08` · Súc tích `≥ 3,3` |
| **P1** | Hiệu chỉnh ngưỡng từ chối `Query QA` | Giữ từ chối đúng `≥ 90%`, giảm từ chối oan `46,7–60% → ≤ 15%` |
| **P1** | Vá verifier trích dẫn & đẩy mạnh tổng hợp xuyên chương `Aspect` | Trích dẫn thật `100%` · Xuyên chương `≥ 70%` |
| **P2** | Làm sạch probe `q2_cross_book` + chấm `88` mẫu mù Human Audit | Bỏ câu hỏi *"Phần 1 và Phần 1"* · đo hệ số đồng thuận `κ` người–Judge |

---

## Phụ lục Kỹ thuật (Cho đội Dev / QA)

### A. So sánh ghép cặp trên cùng tập sách (`BookSum v3.7 − Baseline`, Sequential)
| Split | Đối thủ | Số sách chung | Đầy đủ ý | Trung thực | Dễ đọc | Súc tích | TB Luna |
|---|---|---:|---:|---:|---:|---:|---:|
| SAFE | vs summ_infer + Decider | 30 | 3.30 vs 2.87 (+0.43) | 2.50 vs 3.00 (-0.50) | 2.77 vs 3.00 (-0.23) | 2.50 vs 2.70 (-0.20) | 2.77 vs 2.99 (-0.22) |
| SAFE | vs summ_infer | 30 | 3.30 vs 2.87 (+0.43) | 2.50 vs 2.77 (-0.27) | 2.77 vs 2.93 (-0.17) | 2.50 vs 2.70 (-0.20) | 2.77 vs 2.91 (-0.14) |
| SAFE | vs truncate_ss | 30 | 3.30 vs 2.47 (+0.83) | 2.50 vs 3.40 (-0.90) | 2.77 vs 3.47 (-0.70) | 2.50 vs 3.43 (-0.93) | 2.77 vs 3.30 (-0.53) |
| SAFE | vs anhha_think (32K) | 16 | 3.06 vs 2.75 (+0.31) | 2.62 vs 3.25 (-0.62) | 2.75 vs 3.12 (-0.38) | 2.56 vs 3.31 (-0.75) | 2.77 vs 3.16 (-0.39) |
| CTRL | vs summ_infer + Decider | 10 | 2.30 vs 2.70 (-0.40) | 2.10 vs 2.60 (-0.50) | 2.10 vs 2.90 (-0.80) | 1.80 vs 2.70 (-0.90) | 2.04 vs 2.76 (-0.72) |
| CTRL | vs summ_infer | 10 | 2.30 vs 2.70 (-0.40) | 2.10 vs 2.50 (-0.40) | 2.10 vs 2.80 (-0.70) | 1.80 vs 2.70 (-0.90) | 2.04 vs 2.68 (-0.64) |
| CTRL | vs truncate_ss | 10 | 2.30 vs 2.20 (+0.10) | 2.10 vs 3.10 (-1.00) | 2.10 vs 3.40 (-1.30) | 1.80 vs 3.00 (-1.20) | 2.04 vs 3.04 (-1.00) |
| CTRL | vs anhha_think (32K) | 5 | 2.20 vs 2.80 (-0.60) | 2.40 vs 3.60 (-1.20) | 2.20 vs 3.20 (-1.00) | 1.80 vs 3.00 (-1.20) | 2.08 vs 3.24 (-1.16) |

### B. Giới hạn đã biết & việc đang chạy song song
- **Human Audit:** Đã xuất `output/booksum_eval_v37/human_audit_sheet.csv` (**88 mẫu mù** + `blind_key.json`) — cần người chấm để xác nhận độ tin cậy của GPT-6 Luna.
- **Bộ probe tự sinh:** Một vài sách ngắn 1 chương có câu `q2_cross_book` dạng *"so sánh Phần 1 và Phần 1"* — cần làm sạch ở bộ probe v2.
- **Checkpoint Arena:** Đang chạy song song trên B200 (`summ-8b`, `summ-4b`, `summ-1.7b`, `summ-0.6b`) để chọn kích thước mô hình tối ưu chi phí/chất lượng.
- **Truy vết dữ liệu gốc:** `results.jsonl` (825), `bge_coverage.jsonl` (181), `luna_scores.jsonl` (757), `manifest.json` (40 sách), `run_meta.json`.
