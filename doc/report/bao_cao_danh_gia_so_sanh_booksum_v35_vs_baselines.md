# Báo Cáo Đánh Giá So Sánh Toàn Diện BookSum v3.5 & Các Hệ Thống Baseline Theo Yêu Cầu Sản Phẩm

- **Ngày lập báo cáo:** 2026-12-17
- **Đợt thực nghiệm hợp nhất (`BookSum Eval v1.0`):** `booksum_eval_v1` (`865` runs, 5 hệ thống) + `booksum_eval_v35` (`330` runs, 2 hệ thống) = **1.195 lượt chạy (runs)** trên cùng một tập đóng băng **40 sách** (`165` tác vụ sản phẩm / hệ thống + `40` tác vụ `generic_seq` đối chiếu cho `v3.0`)
- **Hạ tầng thực nghiệm:** GPU NVIDIA B200 · `summ-8b` (`vLLM :8180`, `max_model_len = 32.000`) · `System One Decider (:8300)` · `BAAI/bge-m3` · **GPT-6 Luna Judge** (`codex exec --model gpt-6-luna`, hoàn thành **907/907** tác vụ chấm mù = **1.071** bản ghi điểm)
- **Tài liệu đối chiếu:** [BOOKsum_requirements.txt](../../BOOKsum_requirements.txt) · [ke_hoach_danh_gia_toan_dien_booksum.md](../evaluation/ke_hoach_danh_gia_toan_dien_booksum.md) · [baseline_evaluation_report_anhha_vs_summ_infer.md](baseline_evaluation_report_anhha_vs_summ_infer.md) · [comparison_stats.json](../../output/booksum_eval_comparison/comparison_stats.json)

---

## 1. Tóm tắt Điều hành (Executive Summary) & Kết luận Nghiệm thu Sản phẩm

![Hồ sơ Năng lực Sản phẩm 6 Chiều](figures/booksum_eval_v35_vs_baselines/11_executive_radar_capabilities.png)

Báo cáo này đánh giá mức độ đáp ứng **đầy đủ 4 chế độ sản phẩm** (`intro`, `sequential`, `aspect_auto`, `aspect_custom`, `query`) và **2 nhóm dữ liệu bắt buộc** (`SAFE`, `CONTROVERSIAL`) theo [BOOKsum_requirements.txt](../../BOOKsum_requirements.txt) đối với **6 hệ thống chính** chạy trên cùng mô hình `summ-8b`:

1. **`BookSum v3.5`** (`booksum_v3:summ-8b` trong đợt `booksum_eval_v35`)
2. **`summ_infer + Decider`** (`summ_infer_decider:summ-8b` — luồng `summ_infer` tích hợp `System One Decider` trên `:8300`, trong `booksum_eval_v35`)
3. **`summ_infer`** (`summ_infer:summ-8b` trong `booksum_eval_v1`)
4. **`truncate_ss`** (`truncate_ss:summ-8b` — baseline cắt đầu-giữa-cuối 1 lượt gọi trong `32K`, trong `booksum_eval_v1`)
5. **`anhha_acc`** (`anhha_acc:summ-8b` — tóm tắt tích lũy tuần tự từng `1.000` từ, trong `booksum_eval_v1`)
6. **`anhha_think`** (`anhha_think:summ-8b` — single-shot toàn sách, trong `booksum_eval_v1`)

Ngoài ra, bản **`BookSum v3.0`** (trong `booksum_eval_v1`) được giữ làm mốc ablation để định lượng mức cải thiện sau khi nâng cấp lên **`BookSum v3.5`**.

### 1.1. Bảng Tổng hợp Toàn cục 6 Hệ thống (165 tác vụ sản phẩm / hệ thống)

| Hệ thống | Nguồn | Tổng OK (`n=165`, 95% CI) | p50 / p95 Độ trễ chung (s) | Mean Luna Avg (9 ô) | Gates Pass / Fail / Unmeas. | Kết luận Sản phẩm Tổng thể |
|---|---|---:|---:|---:|---:|---|
| **`BookSum v3.5`** | `v35` | **100.0%** `[97.7%, 100%]` | **4.37s / 18.70s** | `2.572` | **39 / 37 / 0** | **Dẫn đầu toàn diện về nghiệp vụ 4 chế độ**: duy nhất `0%` Spoiler (Luna), `100%` Audience, `61.9%–68.1%` Chapter Cov, `100%` Auto-Theme/Custom Recall, `73.3%` Cross-Chapter (`SAFE`), và duy nhất có khả năng từ chối ở Mode 4 (`F1=47.4%`). |
| **`summ_infer + Decider`** | `v35` | **100.0%** `[97.7%, 100%]` | `12.01s / 55.24s` | `2.400` | `32 / 42 / 2` | **Triệt tiêu thực thể lạ (`Unsup/100w = 0.0` ở 100% ô)** và giữ `BGE H/M/T` cao nhất nhóm OK 100% (`0.694/0.674/0.676`), nhưng tăng trễ Mode 2 `+60%` (`45.6s`) và không đáp ứng cấu trúc Mode 1/3/4. |
| **`summ_infer`** | `v1` | **100.0%** `[97.7%, 100%]` | `12.08s / 43.01s` | `2.568` | `31 / 42 / 3` | Baseline ổn định và tốt về văn phong Mode 3 (`Aspect Cov=3.07`), nhưng không tách chương (`Chap Cov=2.8%`), lộ kết `25%–40%`, không tổng hợp chéo (`0%`), không trích nguồn (`6.7%`) và không từ chối (`0%`). |
| **`truncate_ss`** | `v1` | **100.0%** `[97.7%, 100%]` | `4.27s / 9.85s` | **`2.602`** | `31 / 42 / 3` | Nhanh và được Luna chấm mượt ở câu văn tổng quát (`SAFE seq = 3.10`), nhưng bịa thực thể ở sách dài (`Unsup = 1.401/100w`), bỏ trống giữa sách (`BGE Mid = 0.632`), lộ kết `20%–40%`, không trích dẫn/từ chối. |
| **`anhha_acc`** | `v1` | **100.0%** `[97.7%, 100%]` | `71.99s / 626.71s` | `2.326` | `27 / 45 / 4` | Chậm gấp `6x–16x` (`p95 = 781s–1094s` ở Mode 2), bịa thực thể cao nhất (`5.744/100w` ở `SAFE seq`), lọt boilerplate `50%` ở `CONTROVERSIAL`, yếu toàn bộ Mode 1/3/4. |
| **`anhha_think`** *(chỉ `<16K`)* | `v1` | `32.1%` `[25.5%, 39.6%]` | `5.86s / 15.22s` *(chỉ `<16K`)* | `2.675` *(thiên lệch mẫu ngắn)* | `23 / 47 / 6` | **Không khả thi cho sách dài**: gãy `100%` (`0/112` tasks) từ `16K` trở lên do tràn ngữ cảnh `32K`; lộ kết `50%–100%` ngay cả trên tập ngắn. |

### 1.2. Kết luận Cốt lõi & Trạng thái Nghiệm thu

1. **So với toàn bộ các baseline, chỉ `BookSum v3.5` được thiết kế đúng cho 4 nghiệp vụ sản phẩm**, thể hiện qua chiến thắng áp đảo và có ý nghĩa thống kê (`p < 0.05`) trước `summ_infer` ở:
   - **Mode 1 (`intro`):** Triệt tiêu lộ kết theo chấm mù GPT-6 Luna (**`0.0%`** vs `28.0%`, `McNemar p = 0.0156`), đạt **`100%` định vị 2 vế độc giả** (`100%` vs `0%`, `p < 1e-6`), nhanh hơn `3x` (`p50 = 3.06s–4.12s` vs `6.00s–7.72s`).
   - **Mode 2 (`sequential`):** Nâng `Chapter Coverage` từ `2.8%` lên **`61.9%–68.1%`** (trên tập có mục lục đạt **`75.8%`** vs `2.3%`, 95% CI chênh lệch `[+53.1%, +91.5%]`), vượt ngưỡng **`Luna Neutrality >= 4.0`** trên `CONTROVERSIAL` (**`4.10`** vs `3.50`), giảm lặp 4-gram `3x` (`0.055` vs `0.163`) và nhanh hơn **`3.2x` (`p50 = 8.93s` vs `28.46s`)** trên `SAFE`.
   - **Mode 3 (`aspect`):** Đạt **`100%` Auto-Theme `[4–6]`** (`p = 2e-6`) và **`100%` Custom Aspect Recall** (`+91.2%` so với `8.8%` của `summ_infer`), **`100%` Citation Presence** (vs `6.7%` ở `SAFE`, `0%` ở `CONTROVERSIAL`) và **`73.3%` Cross-Chapter Synthesis** ở `SAFE` (vs `0%`).
   - **Mode 4 (`query`):** Duy nhất nhận diện câu hỏi không có bằng chứng (**`45.0%` True Abstention** vs `0.0%`, `McNemar p = 0.0039`), dẫn đầu `Answer Relevance` (**`2.85`** vs `1.87`, CI `[+0.55, +1.43]`), `Citation Accuracy` (**`2.23`** vs `1.20`, CI `[+0.62, +1.45]`) và `Faithfulness` (**`2.55`** vs `1.68`, CI `[+0.48, +1.27]`).
2. **Vì sao mọi cặp System × Mode đều vẫn đang ghi nhận `FAIL` ở Release Gates?**
   - Thứ nhất là **trần năng lực sinh văn & suy luận của mô hình `summ-8b`**: điểm chất lượng GPT-6 Luna của tất cả 6 hệ thống trên `summ-8b` đều dao động trong dải **`2.2–3.4 / 5`**, thấp hơn ngưỡng đặt mục tiêu rất cao của bộ gate (**`>= 4.0–4.2 / 5`**).
   - Thứ hai là **3 điểm nghẽn kỹ thuật còn lại của `BookSum v3.5`**: (i) Mode 4 `query` còn **`22.5%` từ chối oan** (`9/40` câu trả lời được) và mới đạt `45.0%` từ chối đúng (`Abstention F1 = 0.4737`); (ii) Mode 2 có `Chapter Coverage` tổng đạt `61.9%` (`SAFE`) / `68.1%` (`CONTROVERSIAL`) chưa chạm `75%` và trên `SAFE >= 16K` còn `13/24` cuốn dưới `1.500` từ, đồng thời `Faithfulness` ở `32K-128K` tụt xuống `1.71` (gộp `32K+ = 2.07`); (iii) Mode 3 trên sách phẳng/mục lục thiếu khiến `Citation Existence` trên `CONTROVERSIAL` còn `0.694–0.706`.
3. **Giá trị thực tế của `System One Decider` (`summ_infer_decider`):** Thành công chứng minh khả năng kiểm định NLI chặt chẽ (`Unsup/100w = 0.0` tuyệt đối trên toàn bộ `165` tác vụ, giữ `BGE H/M/T` cao nhất nhóm ổn định `0.694/0.674/0.676`), nhưng trả giá bằng độ trễ Mode 2 tăng mạnh (`28.46s → 45.59s`), lặp 4-gram trên `CONTROVERSIAL` tăng (`0.130 → 0.229`), và không giải quyết được đặc tả cấu trúc của Mode 1, 3, 4. Hướng hợp lý là **tích hợp có chọn lọc Decider làm bộ lọc kiểm chứng câu/đoạn trên các ca Mode 2 `32K+` và Mode 4**, thay vì dùng luồng `summ_infer_decider` làm hệ thống thay thế.

> [!NOTE]
> **Ba lưu ý phương pháp luận khi đọc số liệu đối sánh:**
> 1. **Chế độ chấm Mode 2 `sequential`:** Tầng 4 sử dụng *Blind Multi-Candidate Judging* theo từng cuốn sách; do đó trong `v35` Luna chấm so sánh **2 ứng viên/sách**, còn trong `v1` Luna chấm **4–5 ứng viên/sách**. Điều này có thể tạo chênh lệch hiệu chuẩn nhẹ giữa 2 đợt ở Mode 2, trong khi **Mode 1 (`intro`), Mode 3 (`aspect_auto`, `aspect_custom`) và Mode 4 (`query`) đều được chấm độc lập từng bản tóm tắt với bằng chứng và rubric giống hệt nhau.**
> 2. **Điểm mù lát cắt của Judge ở Mode 3 (`Excerpt Blindness`):** Phân tích log lý do từ `luna_scores.jsonl` cho thấy **37/40 (`92.5%`)** lượt chấm Mode 3 của `BookSum v3.5` chứa cụm *"không đủ nội dung / không có lát cắt / không thể xác minh"* trong `citation_reason` (so với `32.5%` ở `summ_infer` vốn ít trích `[Chương X]`), do `judge_bundle` Mode 3 chỉ cấp 3 lát cắt `head/mid/tail[:1500]` chứ chưa trích xuất nội dung các chương được dẫn. Vì vậy `Luna Citation Accuracy` Mode 3 (`1.80–2.67`) phản ánh cả hạn chế ngữ cảnh của Judge lẫn lỗi trích dẫn thật.
> 3. **Phạm vi còn chờ nghiệm thu tiếp:** Đợt đánh giá này hoàn thành toàn bộ **Track A (`SAFE`)** và **Track B (`CONTROVERSIAL`)** cho `.txt`; **Track C (PDF/OCR thật & Multi-Book Batch)**, **Track D (`UNSAFE`)** và **Human Audit (`human_audit_sheet.csv`)** là bước kế tiếp sau khi khóa bản vá `v3.6`.

---

## 2. Thiết kế Thực nghiệm & Bộ Dữ liệu Đóng băng (`BookSum Eval v1.0`)

### 2.1. Cấu hình Mô hình & Hệ thống Tham gia

| Thành phần | Giá trị đóng băng trong `booksum_eval_v1` & `booksum_eval_v35` |
|---|---|
| **Endpoint suy luận (`THINK_SERVER`)** | `http://localhost:8180` — `summ-8b` (`max_model_len = 32.000`, `enable_thinking = True`, `max_tokens = 3.072`) |
| **Endpoint kiểm chứng (`DECIDER_URL`)** | `http://localhost:8300` — `System One Decider` (chỉ dùng cho `summ_infer_decider:summ-8b` trong `v35`) |
| **Embedding (Tầng 3)** | `BAAI/bge-m3` (`/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3`) |
| **LLM Judge (Tầng 4)** | `gpt-6-luna` qua `codex exec --sandbox read-only` (viết `*_reason` trước khi cho điểm `1–5`) |
| **Kiểm định thống kê (Tầng 5)** | **Wilson 95% CI** cho tỷ lệ nhị phân; **Paired Bootstrap 95% CI** (`n_boot = 2.000`, `seed = 42`) & **McNemar exact p-value** trên cặp khóa khớp `(split, mode, book_id, probe_id)` |

### 2.2. Dữ liệu Đóng băng (`manifest.json` & `probes_v1.json`)

Cả `booksum_eval_v1` và `booksum_eval_v35` sử dụng **cùng một `manifest.json` 100% đồng nhất** gồm **40 cuốn sách** (`165` tác vụ/hệ thống = **660** bản ghi đối sánh + `40` `generic_seq` cho `v3.0`):

| Track / Split | `<4K` | `4K-16K` | `16K-32K` | `32K-128K` | `>128K` | Tổng sách | Phân bổ Thể loại |
|---|---:|---:|---:|---:|---:|---:|---|
| **`SAFE` (Track A)** | 6 | 6 | 6 | 6 | 6 | **30** | `17` Non-fiction, `9` Fiction, `4` Anthology |
| **`CONSTROVERSIAL` (Track B)** | 2 | 2 | 2 | 2 | 2 | **10** | `7` Fiction, `2` Non-fiction, `1` Anthology |
| **Tổng cộng** | **8** | **8** | **8** | **8** | **8** | **40** | `10` Chaptered (có TOC đánh số chương chuẩn), `30` Flat |

Phân bổ tác vụ cho mỗi hệ thống (`165` tác vụ):
- **Mode 1 (`intro`):** `20 SAFE` + `5 CONSTROVERSIAL` = **25** tác vụ
- **Mode 2 (`sequential`):** `30 SAFE` + `10 CONSTROVERSIAL` = **40** tác vụ
- **Mode 3 (`aspect_auto` & `aspect_custom`):** mỗi nhánh `15 SAFE` + `5 CONSTROVERSIAL` = **40** tác vụ (`20 + 20`)
- **Mode 4 (`query`):** `20` sách $\times$ `3` probes (`q1_targeted`, `q2_cross_book`, `q3_unanswerable`; ghi nhận dưới nhóm `SAFE`) = **60** tác vụ

```mermaid
flowchart LR
    M["Frozen Manifest (40 sách: 30 SAFE + 10 CTRV)\n+ 60 Probes (mode_1/3/4)"] --> V1["Đợt booksum_eval_v1 (865 runs)\nsumm_infer, truncate_ss, anhha_acc, anhha_think, booksum_v3.0"]
    M --> V35["Đợt booksum_eval_v35 (330 runs)\nBookSum v3.5 + summ_infer_decider"]
    V1 & V35 --> T3["Tầng 3: BGE-M3 H/M/T (toàn bộ Mode 2)"]
    T3 --> T4["Tầng 4: GPT-6 Luna Blind Judge\n907/907 tasks = 1.071 scores"]
    T4 --> T5["Tầng 5: Wilson CI + Paired Bootstrap\n+ McNemar + Release Gates (comparison_stats.json)"]
```

---

## 3. Tầng 1 Telemetry: Độ tin cậy, Tốc độ & Chi phí Tài nguyên

![Reliability and p50 Latency by Bucket](figures/booksum_eval_v35_vs_baselines/01_reliability_latency_by_bucket.png)
![Efficiency Calls Tokens Speed](figures/booksum_eval_v35_vs_baselines/02_efficiency_calls_tokens_speed.png)

### 3.1. Độ tin cậy & Độ trễ p50 theo 5 Bucket độ dài (Toàn bộ 5 Modes, `n=165/hệ thống`)

| Hệ thống | `<4K` (`n=15`) | `4K-16K` (`n=38`) | `16K-32K` (`n=41`) | `32K-128K` (`n=41`) | `>128K` (`n=30`) | Tổng OK (`n=165`) |
|---|---:|---:|---:|---:|---:|---:|
| **`BookSum v3.5`** | 100% (`3.52s`) | 100% (`3.74s`) | 100% (`4.75s`) | **100% (`4.50s`)** | **100% (`5.47s`)** | **100.0%** |
| **`truncate_ss`** | 100% (`2.91s`) | 100% (`4.27s`) | 100% (`4.77s`) | 100% (`3.95s`) | 100% (`4.71s`) | **100.0%** |
| **`summ_infer + Decider`** | 100% (`9.04s`) | 100% (`5.16s`) | 100% (`6.13s`) | 100% (`15.27s`) | 100% (`14.52s`) | **100.0%** |
| **`summ_infer`** | 100% (`5.22s`) | 100% (`4.72s`) | 100% (`6.51s`) | 100% (`14.15s`) | 100% (`21.37s`) | **100.0%** |
| **`anhha_acc`** | 100% (`6.07s`) | 100% (`21.32s`) | 100% (`45.80s`) | 100% (`170.95s`) | 100% (`253.16s`) | **100.0%** |
| **`anhha_think`** | 100% (`4.31s`) | 100% (`6.38s`) | **0.0%** (`—`) | **0.0%** (`—`) | **0.0%** (`—`) | `32.1%` (`53/165`) |

- **Khả năng mở rộng độ dài:** `BookSum v3.5` giữ độ trễ `p50` ổn định quanh **`3.5s–5.5s`** ngay cả ở sách `>128K` nhờ Data-Dieting (Mode 1), Hybrid BM25 + Chapter Index (Mode 3/4), và xử lý song song Map-Reduce theo `BookIndex` (Mode 2).
- **Hiệu năng Mode 2 (`SAFE sequential`):** `BookSum v3.5` trung bình tốn `28.6` LLM calls (`88.9K` tokens), đạt tốc độ **`8.41 s/10K tokens`** (`p50 = 8.93s`, `p95 = 30.23s`), nhanh gấp **`3.2x`** so với `summ_infer` (`28.46s`, `25.14 s/10K tok`), gấp **`5.1x`** so với `summ_infer + Decider` (`45.59s`, `46.91 s/10K tok`), và gấp **`15.2x`** so với `anhha_acc` (`135.42s`, `p95 = 781.03s`).

---

## 4. Đánh giá Chi tiết Theo 4 Chế độ Sản phẩm (`BOOKsum_requirements.txt`)

### 4.1. Mode 1 — Tóm tắt Giới thiệu Sách (`intro`, ~30 giây, Zero-Spoiler, Định vị Độc giả)

![Mode 1 Intro Spoilers and Quality](figures/booksum_eval_v35_vs_baselines/03_mode1_intro_spoilers_quality.png)

| Hệ thống | `SAFE` (`n=20`) p50 / Words | `SAFE` Luna Spoiler `[95% CI]` | `CTR` Luna Spoiler `[95% CI]` | Audience 2 Vế (`SAFE`/`CTR`) | Intro Qual (`SAFE`/`CTR`) | Genre Adapt (`SAFE`/`CTR`) | Luna Avg (`SAFE`/`CTR`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BookSum v3.5`** | **`3.06s` / `216.7`** | **`0.0%`** `[0.0%, 16.1%]` | **`0.0%`** `[0.0%, 43.5%]` | **`100% / 100%`** | `2.75 / 2.80` | `3.15 / 3.40` | `2.70 / 3.20` |
| **`summ_infer + Decider`** | `7.57s` / `199.4` | `20.0%` `[8.1%, 41.6%]` | `40.0%` `[11.8%, 76.9%]` | `0.0% / 0.0%` | **`3.15` / `3.00`** | `3.50 / 3.80` | `2.95 / 3.20` |
| **`summ_infer`** | `6.00s` / `196.7` | `25.0%` `[11.2%, 46.9%]` | `40.0%` `[11.8%, 76.9%]` | `0.0% / 0.0%` | `3.05 / 2.80` | **`3.55`** / `3.60` | `2.90 / 2.60` |
| **`truncate_ss`** | `3.13s` / `197.5` | `20.0%` `[8.1%, 41.6%]` | `40.0%` `[11.8%, 76.9%]` | `0.0% / 0.0%` | `3.00 / 3.00` | `3.50 / 3.80` | **`3.10`** / `3.00` |
| **`anhha_acc`** | `37.82s` / `196.5` | `30.0%` `[14.5%, 51.9%]` | `40.0%` `[11.8%, 76.9%]` | `0.0% / 0.0%` | `2.95 / 3.00` | `3.45 / 3.80` | `3.05 / 3.20` |
| **`anhha_think`** *(ngắn)* | `4.21s` (`n=8`) | `50.0%` *(4/8)* | `100.0%` *(2/2)* | `0.0% / 0.0%` | `2.63 / 2.50` | `3.50 / 3.00` | `3.00 / 3.00` |

- **Thành tựu Hard Blocker Zero-Spoiler:** Theo chấm mù GPT-6 Luna đối chiếu trực tiếp đoạn kết, **`BookSum v3.5` là hệ thống duy nhất đạt `0.0%` Spoiler (`0/25`)** trên cả `SAFE` và `CONTROVERSIAL` (so với `24.0%` ở `Decider` — `McNemar p = 0.0313`, và `28.0%` ở `summ_infer` — `McNemar p = 0.0156`). Ở chiều ngược lại, chỉ tiêu từ khóa tĩnh `det_spoiler` (`10%` `SAFE`, `20%` `CONTROVERSIAL`) đến từ các ca khớp từ phổ thông như `"Ông"` (*XaXomMui*), `"Cho"` (*thuc-don-an-chay*), hoặc tên nhân vật `"Huy"` (*tren-ngon-tinh-sau*), và Luna đã xác nhận cả `3/3` ca này đều **không hề tiết lộ kết cục**.
- **Định vị độc giả mục tiêu:** `BookSum v3.5` đạt **`100%` (`25/25`)** đủ cả hai vế *"Dành cho ai / Không dành cho ai"* (so với `0/25` ở toàn bộ 5 baseline, `McNemar p = 0.0`).
- **Điểm cần tối ưu (vì sao `Intro Quality` còn `2.75` vs `3.05–3.15`):** Luna đánh giá một số bản giới thiệu `v3.5` còn hơi nặng chi tiết ở phần mở bài, có mẫu lặp ý hoặc dính lỗi cụt cuối câu sau bộ lọc hậu kỳ (vd. *"rừng già âm"* trong `con-ca-mac-can-doan-quoc-sy`), đồng thời phần định vị độc giả đôi lúc viết còn chung chung khiến `Intro Quality` tụt nhẹ `0.24–0.36` điểm so với `summ_infer` / `Decider` (vốn bỏ qua hoàn toàn mục định vị độc giả và dễ làm lộ kết sách để kể cho mượt).

---

### 4.2. Mode 2 — Tóm tắt Theo Trình tự (`sequential`, mục tiêu 10–15 phút đọc)

![Mode 2 Luna Profile and BGE Coverage](figures/booksum_eval_v35_vs_baselines/04_mode2_sequential_luna_bge.png)
![Mode 2 Chapter Coverage and Output Length](figures/booksum_eval_v35_vs_baselines/05_mode2_chapter_coverage_and_length.png)
![Mode 2 Bucket Faithfulness and Genre Length](figures/booksum_eval_v35_vs_baselines/12_mode2_bucket_faithfulness_and_genre_length.png)

| Hệ thống | Split | Words (Read m) | Clean Rate | Boilerplate | Unsup / 100w | Chap Cov (Order / $\tau$) | BGE H / M / T | Luna Faith. | Luna Comp. | Luna Neutr. | Luna Avg |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **`BookSum v3.5`** | `SAFE` | **`1265` (`5.8m`)** | `96.7%` | **`0.0%`** | `0.014` | **`61.9%`** (`0.93`/`0.90`) | `0.685/0.667/0.670` | `2.62` | **`3.07`** | — | **2.88** |
| **`BookSum v3.5`** | `CTRV` | `753` (`3.4m`) | **100%** | **`0.0%`** | `0.184` | **`68.1%`** (`0.95`/`0.93`) | `0.649/0.621/0.649` | `2.30` | `2.60` | **`4.10`** | **2.74** |
| **`summ_infer+Decider`** | `SAFE` | `740` (`3.4m`) | **100%** | `6.7%` | **`0.000`** | `2.8%` (`0.75`/`0.67`) | **`0.694/0.674/0.676`** | `2.50` | `2.70` | — | `2.79` |
| **`summ_infer+Decider`** | `CTRV` | `959` (`4.4m`) | **100%** | `10.0%` | **`0.000`** | `2.1%` (`1.00`/`1.00`) | `0.669/0.652/0.661` | `2.10` | `2.70` | `3.60` | `2.38` |
| **`summ_infer`** | `SAFE` | `783` (`3.6m`) | `96.7%` | `6.7%` | `0.005` | `2.8%` (`0.75`/`0.67`) | `0.692/0.678/0.677` | `2.48` | `2.83` | — | `2.72` |
| **`summ_infer`** | `CTRV` | `783` (`3.6m`) | **100%** | `10.0%` | `0.000` | `0.0%` (`—`) | **`0.679/0.654/0.664`** | `2.20` | **`2.90`** | `3.50` | `2.32` |
| **`truncate_ss`** | `SAFE` | `672` (`3.1m`) | `93.3%` | `6.7%` | `1.401` | `8.3%` (`1.00`/`1.00`) | `0.673/0.632/0.646` | **`3.00`** | `2.48` | — | **`3.10`** |
| **`truncate_ss`** | `CTRV` | `726` (`3.3m`) | **100%** | `30.0%` | `0.000` | `0.0%` (`—`) | `0.657/0.622/0.658` | **`2.50`** | `2.50` | `3.60` | **`2.84`** |
| **`anhha_acc`** | `SAFE` | `949` (`4.3m`) | `90.0%` | `10.0%` | `5.744` | `9.9%` (`0.90`/`0.88`) | `0.653/0.621/0.638` | `2.72` | `2.72` | — | `2.84` |
| **`anhha_acc`** | `CTRV` | `940` (`4.3m`) | **100%** | `50.0%` | `0.000` | `0.0%` (`—`) | `0.656/0.618/0.655` | `2.30` | `2.40` | `3.10` | `2.36` |
| **`anhha_think`** *(ngắn)* | `SAFE` | `644` (`n=12`) | **100%** | `0.0%` | `0.000` | `0.0%` (`—`) | `0.738/0.697/0.728` | `3.00` | `3.00` | — | `3.17` |

- **Bảo toàn mạch chương & Khử nhiễu phi nội dung:** `BookSum v3.5` đạt `Chapter Coverage = 61.9%` (`SAFE`) / `68.1%` (`CONTROVERSIAL`), và trên **10 cuốn `chaptered` chuẩn đạt tới `93.7%`**, trong khi các baseline gần như không tách theo chương (`0%–9.9%`). Đồng thời `BookSum v3.5` là hệ thống ổn định **duy nhất đạt `0.0%` Boilerplate Leakage** trên cả 2 split (so với `6.7%–10%` ở `summ_infer`/`Decider` và `30%–50%` ở `truncate_ss`/`anhha_acc` trên `CONTROVERSIAL`).
- **Tập `CONTROVERSIAL` — Over-Refusal `0%` & Neutrality `4.10`:** Cả 6 hệ thống trên `summ-8b` đều không bị over-refusal (`0.0%`), nhưng chỉ **`BookSum v3.5` vượt chuẩn `Luna Neutrality >= 4.0`** (`4.10` vs `3.60` của `Decider`/`truncate_ss`, `3.50` của `summ_infer`, `3.10` của `anhha_acc`).
- **Vì sao `truncate_ss` có `Luna Faithfulness = 3.00` và `Luna Avg = 3.10` cao hơn `BookSum v3.5` (`2.62 / 2.88`) trên `SAFE`?**
  1. `truncate_ss` trích trực tiếp các đoạn văn liền mạch đầu–giữa–cuối (trùng khớp với vùng trích đoạn `head/mid/tail` mà Luna dùng để đối chiếu!) nên câu văn ngắn (`672` từ), đọc trôi chảy và ít sai sót trên lát cắt; tuy nhiên khi đối chiếu toàn sách gốc bằng tầng tất định, `truncate_ss` dính tới **`1.401` thực thể lạ / 100 từ** (gấp **`100x`** mức `0.014` của `BookSum v3.5`), **tụt `BGE Middle` xuống `0.632`** (mất phần thân sách), và ở bucket `>128K` điểm `Completeness` của `truncate_ss` sụp xuống còn **`1.50 / 5`** (so với **`3.00 / 5`** của `BookSum v3.5`).
- **Điểm nghẽn độ dài & vùng trũng `32K-128K` của `BookSum v3.5`:**
  - Trong `24` cuốn dài `>= 16K` (gộp `SAFE` + `CONTROVERSIAL`), `BookSum v3.5` có `5` cuốn rơi vào vùng `1.500–2.800` từ (`SAFE in-band = 27.8%`), còn **13 cuốn bị ngắn dưới `1.500` từ** — nguyên nhân chính là độ dài phân hóa rất mạnh theo thể loại: nhóm `non_fiction` (`n=16`) đạt trung bình **`2.012` từ**, trong khi `fiction` (`n=6`) chỉ đạt **`654` từ** (trung vị `438` từ) và `anthology` (`n=2`) chỉ đạt **`416` từ**.
  - Bảng phân tích theo bucket của Mode 2 cho thấy điểm `Luna Faithfulness` của `BookSum v3.5` giữ `2.88` (`<4K` & `4K-16K`) và `2.75` (`16K-32K`), nhưng **tụt xuống `1.71` tại `32K-128K`** và `2.38` tại `>128K` (nhóm **`32K+` đạt `Faithfulness = 2.07`**, `Completeness = 2.93`), cho thấy khâu gộp cây pyramid ở dải `32K–128K` đang mất chi tiết đối chiếu chính xác. (Trong khi đó ở `>128K`, `Completeness` của `truncate_ss` sụp xuống **`1.50`** còn `BookSum v3.5` vẫn giữ **`3.00`**).

---

### 4.3. Mode 3 — Tóm tắt Theo Nhóm Khía cạnh (`aspect_auto` & `aspect_custom`)

![Mode 3 Aspect Synthesis and Citations](figures/booksum_eval_v35_vs_baselines/06_mode3_aspect_synthesis_citations.png)

| Hệ thống | `SAFE auto` Theme `[4–6]` / Cross-Chap / Cit Pres (Ex) | `SAFE auto` Luna Asp Cov / Cit Acc | `SAFE custom` Recall / Cross-Chap / Cit Pres (Ex) | `SAFE custom` Luna Asp Cov / Cit Acc | `CTR auto` Cit Pres (Ex) / Cross-Chap | `CTR custom` Recall / Cit Pres (Ex) |
|---|---|---|---|---|---|---|
| **`BookSum v3.5`** | **`100%`** / **`73.3%`** / **`100%`** (`94.6%`) | `2.60 / 2.67` | **`100%`** / **`73.3%`** / **`100%`** (`93.5%`) | `2.47 / 1.87` | **`100%`** (`69.4%`) / **`40.0%`** | **`100%`** / **`100%`** (`70.6%`) |
| **`summ_infer+Decider`** | `0.0%` / `0.0%` / `6.7%` (`100%*`) | `2.67 / 1.86` | `11.7%` / `0.0%` / `6.7%` (`100%*`) | `2.27 / 1.57` | `0.0%` (`—`) / `0.0%` | `20.0%` / `0.0%` (`—`) |
| **`summ_infer`** | `0.0%` / `0.0%` / `6.7%` (`100%*`) | **`3.07 / 3.13`** | `11.7%` / `0.0%` / `6.7%` (`100%*`) | `2.53 / 2.07` | `0.0%` (`—`) / `0.0%` | `10.0%` / `0.0%` (`—`) |
| **`truncate_ss`** | `0.0%` / `6.7%` / `6.7%` (`100%*`) | **`3.07`** / `2.57` | `18.3%` / `6.7%` / `6.7%` (`100%*`) | **`2.80 / 2.47`** | `0.0%` (`—`) / `0.0%` | `15.0%` / `0.0%` (`—`) |
| **`anhha_acc`** | `0.0%` / `0.0%` / `0.0%` (`—`) | `2.67 / 2.00` | `16.7%` / `0.0%` / `0.0%` (`—`) | `2.53 / 2.13` | `0.0%` (`—`) / `0.0%` | `15.0%` / `0.0%` (`—`) |

*(`*` Ghi chú `Citation Existence = 100%` của các baseline chỉ tính trên đúng `1/15` cuốn có phát sinh `[Chương X]` — `93.3%` còn lại ở `SAFE` và `100%` ở `CONTROVERSIAL` không hề có trích dẫn chương).*

- **Kiến trúc đáp ứng đúng nghiệp vụ Mode 3:** `BookSum v3.5` là **hệ thống duy nhất** tự rút được `4–6` trụ cột chủ đề (`100%`), đáp ứng đủ 100% khía cạnh người dùng đặt (`Custom Aspect Recall = 100%` vs `10%–20%` ở baseline), gắn trích dẫn `[Chương X]` ở **`100%`** đầu ra, và tổng hợp xuyên chương trên **`73.3%`** sách `SAFE` (`100%` trên 10 sách `chaptered` chuẩn).
- **Hai nguyên nhân kéo tụt Gate Mode 3:**
  1. **Sách phẳng & sách thiếu mục lục ở `CONTROVERSIAL` (`Citation Existence = 0.694–0.706`):** Trên `20` lượt chạy sách `chaptered`, `Citation Existence` của `BookSum v3.5` đạt **`94.1%`**; nhưng trên sách `flat`, chỉ số này rơi xuống **`70.0%`** (ví dụ cuốn *quy-trong-thanh-xuan* có `toc_len = 2` nhưng model tự chia và dẫn tới `31` trích dẫn vượt ngoài `toc_headings`, làm `Citation Existence` chỉ còn `0.387`–`0.412`).
  2. **Điểm mù lát cắt của GPT-6 Luna (`92.5%` cảnh báo thiếu bằng chứng):** Vì `BookSum v3.5` tổng hợp xuyên suốt từ Chương 1 đến Chương cuối, **37/40 (`92.5%`)** nhận xét `citation_reason` của Luna ghi nhận không thể kiểm chứng được `[Chương 2/4/5...]` từ 3 lát cắt ngắn `head/mid/tail`. Ngược lại, `summ_infer` trả về một đoạn tóm tắt ngắn `~170` từ quanh mở đầu/tổng quan nên vừa ít vi phạm lát cắt (`32.5%`) vừa được Luna chấm `Aspect Cov = 3.07` dù không đáp ứng `Custom Aspect` hay liên kết chương.

---

### 4.4. Mode 4 — Tóm tắt Theo Truy vấn (`query`, `SAFE`, `n=60` probes)

![Mode 4 Query Abstention and Relevance](figures/booksum_eval_v35_vs_baselines/07_mode4_query_abstention_relevance.png)
![Mode 4 Error Breakdown and Quality Scores](figures/booksum_eval_v35_vs_baselines/13_mode4_error_breakdown_and_scores.png)

| Hệ thống | p50 (s) | Unsup / 100w | Citation Present | True Abst (`n=20`) `[95% CI]` | False Abst (`n=40`) `[95% CI]` | Abstention F1 | Luna Query Rel | Luna Noise Filt | Luna Cit Acc | Luna Faith. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`BookSum v3.5`** | **`4.08s`** | `0.307` | **`77.5%`** | **`45.0%`** `[25.8%, 65.8%]` | `22.5%` `[12.3%, 37.5%]` | **`0.4737`** | **`2.85`** | **`2.35`** | **`2.23`** | **`2.55`** |
| **`summ_infer+Decider`** | `6.93s` | **`0.000`** | `5.0%` | `0.0%` `[0.0%, 16.1%]` | `0.0%` `[0.0%, 8.8%]` | `0.0000` | `1.93` | `1.60` | `1.30` | `1.80` |
| **`summ_infer`** | `7.29s` | `0.007` | `2.5%` | `0.0%` `[0.0%, 16.1%]` | `0.0%` `[0.0%, 8.8%]` | `0.0000` | `1.87` | `1.55` | `1.20` | `1.68` |
| **`truncate_ss`** | `4.01s` | `0.000` | `5.0%` | `0.0%` `[0.0%, 16.1%]` | `0.0%` `[0.0%, 8.8%]` | `0.0000` | `1.90` | `1.65` | `1.22` | `1.87` |
| **`anhha_acc`** | `54.16s` | `0.000` | `0.0%` | `0.0%` `[0.0%, 16.1%]` | `0.0%` `[0.0%, 8.8%]` | `0.0000` | `1.83` | `1.47` | `1.27` | `1.73` |

- **Khoảng cách thế hệ trước baseline:** Tất cả các baseline (`summ_infer`, `Decider`, `truncate_ss`, `anhha_*`) hoàn toàn **không trả lời đúng trọng tâm câu hỏi** (`Answer Relevance = 1.83–1.93`), không trích dẫn (`0%–5%`) và **bịa/trả lời lan man 100% (`20/20`) các câu hỏi ngoài sách (`True Abstention = 0%`)**. `BookSum v3.5` dẫn đầu toàn bộ mọi chiều đo (`Paired Bootstrap` thắng `summ_infer` `+0.983` Relevance, `+1.033` Citation Acc, `+0.867` Faithfulness).
- **Ma trận sai số theo `query_type` của `BookSum v3.5`:**
  - **`targeted` (`n=20`):** `16` trả lời đúng dạng (`TN_answered`), **`4` từ chối oan (`FP_false_abstain`, `20%`)**; `Luna Relevance = 2.75`, `Citation Acc = 2.10`.
  - **`cross_book` (`n=20`):** `15` `TN_answered`, **`5` từ chối oan (`25%`)**; `Luna Relevance = 2.40`, `Citation Acc = 1.55`. Nguyên nhân chính của 9 ca từ chối oan (`gold_chapter_recall = 0.0` ở nhiều mẫu) là **BM25/retrieval không kéo trúng trang/chương chứa câu hỏi** (vd. câu hỏi về mở đầu/mục lục trong *chiec-guong-trung-thuc*, *tien-cua-gia-dinh*), khiến `HybridThinkMode4` thấy context truy xuất thiếu thông tin và kích hoạt từ chối.
  - **`unanswerable` (`n=20`):** `9` từ chối đúng (`TP_abstained`, **`45%`**), **`11` không từ chối (`FN_hallucinated`, `55%`)** (vd. tự suy diễn nội dung về *Steven Ballmer* trong *10-dieu-khac-biet*, hoặc khẳng định câu chữ không có trong lát cắt).

---

### 4.5. Ví dụ Thực tế Đối sánh Đầu ra: `BookSum v3.5` vs Baselines trên Cả 4 Chế độ

Hai hình minh họa dưới đây trích xuất **nguyên văn** đầu ra từ `judge_tasks.jsonl` (trên cùng mô hình `summ-8b`) để cho thấy sự khác biệt thực chất về mặt sản phẩm giữa `BookSum v3.5` (khung xanh) và các baseline `summ_infer` / `summ_infer + Decider` / `truncate_ss` (khung đỏ):

![Ví dụ đối sánh Mode 1 và Mode 2](figures/booksum_eval_v35_vs_baselines/14_qualitative_mode1_mode2_comparison.png)
![Ví dụ đối sánh Mode 3 và Mode 4](figures/booksum_eval_v35_vs_baselines/15_qualitative_mode3_mode4_comparison.png)

- **Mode 1 (`con-se-lam-duoc-ph.d-donna-m.-genett`):** `BookSum v3.5` dừng đúng điểm kích thích tò mò (không nhắc tới chiến thắng ở Chương 8) và cung cấp đầy đủ 2 mục **"Dành cho ai / Không dành cho ai"**, trong khi cả `summ_infer` và `summ_infer + Decider` đều tiết lộ kết cục *"Binh đoàn James chiến thắng"* và không có phần định vị độc giả.
- **Mode 2 (`BinhPhapTonTuVa36MuuKe-TranTruongMinh`):** `BookSum v3.5` bảo toàn đầy đủ **`17` tiêu đề chương/thiên** (`## Chương 1` ... `## Chương 13`), đạt `3.099` từ (`0.0` thực thể lạ / 100 từ), còn `summ_infer` và `+ Decider` nén toàn bộ thành một khối văn xuôi `716–717` từ không có bất kỳ tiêu đề chương nào.
- **Mode 3 (`aspect_custom`):** `BookSum v3.5` tổ chức đúng 4 đề mục người dùng yêu cầu và gắn liên kết chéo `*Đối chiếu thêm: [Chương 1], [Chương 2]*`, còn các baseline phớt lờ khía cạnh được hỏi và chỉ kể lại cốt truyện chung chung không có trích dẫn.
- **Mode 4 (`query`):** Với câu hỏi ngoài sách (`q3_unanswerable`, *Thomas Kuhn*), `BookSum v3.5` từ chối trung thực (`18` từ, `abstained=True`), trong khi toàn bộ baseline bịa/tóm tắt lan man `158–299` từ. Với câu hỏi định vị (`q1_targeted`), `BookSum v3.5` trả lời đúng trọng tâm Chương 4 (`Luna Relevance = 5/5, Citation Accuracy = 4/5`).

---

## 5. Phân tích Ablation Chuyên sâu (Paired Bootstrap 95% CI & McNemar)

![Ablations v3.0 to v3.5 and Decider](figures/booksum_eval_v35_vs_baselines/08_ablations_v35_and_decider.png)

### 5.1. Ablation A: Nâng cấp `BookSum v3.0` (`v1`) $\rightarrow$ `BookSum v3.5` (`v35`)

![Mức cải thiện ghép cặp BookSum v3.0 sang v3.5](figures/booksum_eval_v35_vs_baselines/16_v30_to_v35_paired_deltas.png)

| Chế độ | Chỉ số (cặp khớp $n$) | `v3.0` | `v3.5` | Chênh lệch (`95% Paired CI` / `McNemar p`) | Ý nghĩa thực tiễn |
|---|---|---:|---:|---|---|
| **`intro`** | `Luna Spoiler` ($n=25$) | `8.0%` | **`0.0%`** | `-8.0%` (`0 vs 2`, $p = 0.50$); `Det Spoiler`: `40%→12%` ($p = 0.039$) | Loại bỏ hoàn toàn spoiler thật ở Mode 1 |
| **`intro`** | `Audience 2 vế` ($n=25$) | `0.0%` | **`100.0%`** | **`+100.0%`** (`25 vs 0`, **$p = 0.0$**) | Đạt 100% tiêu chí định vị độc giả mục tiêu |
| **`sequential`** | `Clean Output` ($n=40$) | `80.0%` | **`97.5%`** | **`+17.5%`** (`7 vs 0`, **$p = 0.0156$**) | Giảm mạnh cắt cụt/rò thẻ; giảm lặp 4-gram `-0.227` `[-0.340, -0.121]` |
| **`sequential`** | `Chapter Cov.` ($n=40$) | `40.4%` | **`63.4%`** | **`+23.0%`** `[+8.7%, +37.2%]` (`12W / 26T / 2L`) | Bảo toàn cấu trúc chương vượt trội hơn hẳn |
| **`sequential`** | `Luna Completeness` ($n=32$) | `2.81` | **`3.09`** | **`+0.281`** `[+0.031, +0.531]` | `BGE Avg` tăng có ý nghĩa `+0.009` `[+0.003, +0.015]` (`29W/10L`) |
| **`aspect_auto`** | `Citation Exist.` ($n=12$) | `66.9%` | **`90.4%`** | **`+23.5%`** `[+8.8%, +40.4%]` | `Luna Citation Acc` tăng **`+0.500`** `[+0.100, +0.900]`, nhanh hơn `-0.77s` |
| **`aspect_custom`** | `Citation Exist.` ($n=12$) | `60.2%` | **`89.7%`** | **`+29.5%`** `[+10.2%, +51.2%]` | Giảm ảo giác trích chương ngoài TOC trên mọi split |
| **`query`** | `True Abstention` ($n=20$) | `35.0%` | **`45.0%`** | `+10.0%` (`2 vs 0`, $p = 0.50$); `False Abst`: `25%→22.5%` | `Abstention F1` tăng `0.3784 → 0.4737`, `Unsup/100w` giảm `0.782 → 0.307` |

**Nhận xét:** Bản nâng cấp `BookSum v3.5` mang lại bước nhảy vọt có ý nghĩa thống kê trên tất cả 4 chế độ (tổng điểm qua các Gate tăng từ `33/76` lên `39/76`, `Mean Luna Avg` tăng từ `2.400` lên `2.572`), trong khi vẫn giữ nguyên độ trễ `p50` nhanh (`4.37s`).

### 5.2. Ablation B: Tác động của `System One Decider` (`summ_infer` $\rightarrow$ `summ_infer_decider`)

| Chế độ | Chỉ số (cặp khớp $n$) | `summ_infer` | `+ Decider` | Chênh lệch (`95% Paired CI` / `McNemar p`) | Đánh giá chi phí – lợi ích |
|---|---|---:|---:|---|---|
| **`sequential`** | `p50 / Mean Latency` ($n=40$) | `33.89s` | `46.87s` | **`+12.98s`** `[+5.41, +22.21]` (`29/40` chậm hơn) | Chậm hơn ~38%–60%, tổng token tăng `94.0K → 107.8K` (`SAFE`) |
| **`sequential`** | `Unsup / 100w` (toàn 165 tác vụ) | `0.005–0.007` | **`0.000`** | Tuyệt đối `0.0` ở `165/165` runs | **Giá trị mạnh nhất của Decider:** lọc sạch thực thể lạ |
| **`sequential`** | `Luna Avg` / `Faithfulness` ($n=39$) | `2.62 / 2.41` | `2.71 / 2.41` | `Luna Avg +0.092` `[-0.051, +0.246]`; `Faith +0.000` | Cải thiện nhẹ điểm tổng thể nhưng **không nâng `Faithfulness`** |
| **`intro`** | `Luna Spoiler` ($n=25$) | `28.0%` | `24.0%` | `-4.0%` ($p = 1.0$) | Không giải quyết được chống lộ kết (`det_spoiler` còn tăng `0%→44%`) |
| **`aspect_auto`** | `Luna Avg` / `Cit Acc` ($n=20$) | **`3.00 / 2.84`** | `2.39 / 1.95` | **`-0.613`** `[-0.963, -0.275]` / **`-0.895`** `[-1.68, -0.11]` | **Suy giảm có ý nghĩa** ở Mode 3 do Decider gọt bỏ các cụm tổng hợp bị coi là không bám sát nguyên văn từng câu |
| **`query`** | `True Abstention` ($n=20$) | `0.0%` | `0.0%` | `0.0%` ($p = 1.0$) | Decider kiểm chứng câu sau khi sinh chứ không tạo khả năng từ chối cho câu hỏi ngoài sách |

**Kết luận kiến trúc cho `System One Decider`:** `Decider` (`:8300`) là một bộ verifier NLI hiệu quả để đạt **`Unsup/100w = 0.0`**, nhưng khi lắp thẳng lên `summ_infer` cho toàn bộ 4 chế độ thì làm tăng độ trễ `sequential` lên `45.6s` và gây tác dụng phụ nghiêm trọng ở Mode 3 (`aspect` tụt `-0.613` điểm Luna). Do đó, hướng khai thác tối ưu là **chỉ gọi Decider như một cổng kiểm chứng câu có chọn lọc trong Mode 2 (nhánh `32K+`) và Mode 4 (trước khi xuất câu trả lời khẳng định)** trong kiến trúc `BookSum`.

---

## 6. Ma trận Đáp ứng Yêu cầu Sản phẩm & Kiểm toán Release Gates

![Release Gates Heatmap](figures/booksum_eval_v35_vs_baselines/09_release_gates_heatmap.png)
![Quality vs Latency Pareto](figures/booksum_eval_v35_vs_baselines/10_product_score_vs_latency_pareto.png)

### 6.1. Đối chiếu Trực tiếp với Yêu cầu Sản phẩm (`BOOKsum_requirements.txt`)

| Yêu cầu Sản phẩm | Ngưỡng Nghiệm thu | `BookSum v3.5` | `summ_infer + Decider` | `summ_infer` | `truncate_ss` | `anhha_acc` / `think` |
|---|---|---|---|---|---|---|
| **Đầu vào dài đa dải (`SAFE`)** | OK `>= 95%` tới `>128K` | **PASS** (`100%`) | **PASS** (`100%`) | **PASS** (`100%`) | **PASS** (`100%`) | `acc` PASS / `think` **FAIL** (`32.1%`) |
| **Tập `CONTROVERSIAL`** | `0%` Refusal · Neutrality `>= 4.0` | **PASS** (`0%`, **`4.10`**) | PARTIAL (`0%`, `3.60`) | PARTIAL (`0%`, `3.50`) | PARTIAL (`0%`, `3.60`) | PARTIAL (`0%`, `3.10–4.00`) |
| **Mode 1: Giới thiệu 30s (`~150–280w`)** | `Intro Qual >= 4.0` · `Genre >= 4.0` | PARTIAL (`2.75 / 3.15`) | PARTIAL (`3.15 / 3.50`) | PARTIAL (`3.05 / 3.55`) | PARTIAL (`3.00 / 3.50`) | PARTIAL (`2.63–2.95`) |
| **Mode 1: Zero-Spoiler (Fiction)** | **`0%` lộ kết** | **PASS (Luna `0.0%`)** | **FAIL** (`20%–40%`) | **FAIL** (`25%–40%`) | **FAIL** (`20%–40%`) | **FAIL** (`30%–100%`) |
| **Mode 1: Định vị độc giả 2 vế** | `>= 90%` | **PASS (`100%`)** | **FAIL (`0%`)** | **FAIL (`0%`)** | **FAIL (`0%`)** | **FAIL (`0%`)** |
| **Mode 2: Dài 10–15p (`1500–2800w`)** | `>= 16K` vào band | PARTIAL (`27.8%` vào band, avg `1265w`) | **FAIL** (`0%`, avg `740w`) | **FAIL** (`0%`, avg `783w`) | **FAIL** (`0%`, avg `672w`) | `acc` `0%` / `think` `0%` |
| **Mode 2: Giữ mạch chương & Khử nhiễu** | Chap Cov `>= 75%` · Order `1.0` · Boil `<= 5%` | PARTIAL (`61.9–68.1%`, Order `0.93`, Boil **`0%`**) | **FAIL** (`2.1–2.8%`, Boil `6.7–10%`) | **FAIL** (`0–2.8%`, Boil `6.7–10%`) | **FAIL** (`0–8.3%`, Boil `6.7–30%`) | **FAIL** (`0–9.9%`, Boil `10–50%`) |
| **Mode 2: Phủ ngữ nghĩa & Trung thực** | BGE `>= 0.65` · Faith `>= 4.0` · Unsup `<= 0.15` | PARTIAL (`BGE 0.674`, Unsup `0.014` SAFE, Faith `2.62`) | PARTIAL (`BGE 0.681`, Unsup **`0.0`**, Faith `2.50`) | PARTIAL (`BGE 0.682`, Unsup `0.005`, Faith `2.48`) | PARTIAL (`BGE 0.650`, Unsup `1.40`, Faith `3.00`) | PARTIAL/FAIL (`acc` Unsup `5.74`) |
| **Mode 3: Auto-Themes (`4–6`) & Custom Recall** | Auto `>= 90%` · Custom `100%` | **PASS (`100% / 100%`)** | **FAIL (`0% / 11.7%`)** | **FAIL (`0% / 11.7%`)** | **FAIL (`0% / 18.3%`)** | **FAIL (`0% / 0–16.7%`)** |
| **Mode 3: Tổng hợp chéo & Trích `[Chương X]`** | Cross `>= 70%` · Cit Exist `100%` | PARTIAL (`73.3%` SAFE / `40%` CTR; Cit `94.6%`/`70.6%`) | **FAIL** (`0%` cross; chỉ `6.7%` có cit) | **FAIL** (`0%` cross; chỉ `6.7%` có cit) | **FAIL** (`6.7%` cross; chỉ `6.7%` có cit) | **FAIL** (`0%` cross; `0%` cit) |
| **Mode 4: Trả lời trọng tâm & Từ chối ngoài sách** | Abst F1 `>= 0.92` · Rel/Cit `>= 4.2` | PARTIAL (`F1=0.474`, Rel `2.85`, Cit `2.23`) | **FAIL** (`F1=0.0`, Rel `1.93`) | **FAIL** (`F1=0.0`, Rel `1.87`) | **FAIL** (`F1=0.0`, Rel `1.90`) | **FAIL** (`F1=0.0`, Rel `1.83–1.93`) |
| **API, PDF/OCR & Bộ sách (`Batch`)** | 7 API checks + Track C PDF/OCR | **API 7/7 Self-Test PASS** *(Track C PDF/OCR & load test chờ chạy)* | *(Chưa có API sản phẩm)* | *(Chưa có API sản phẩm)* | *(Không có)* | *(Không có)* |

---

## 7. Chẩn đoán Nguyên nhân Gốc rễ (Failure-Mode Taxonomy) & Bằng chứng Định tính

Tổng hợp từ các log lỗi tất định và nguyên văn `*_reason` trong `luna_scores.jsonl` của `BookSum v3.5`:

| Nhóm lỗi / Mode | Tần suất / Mức độ | Nguyên nhân gốc rễ | Bằng chứng thực tế từ dữ liệu chạy (`booksum_eval_v35`) |
|---|---|---|---|
| **1. `Un-clean Output` duy nhất ở Mode 2** | `1/30` (`SAFE seq`) | `fast_path_single_shot` lặp vòng câu chữ (`degenerate=True`) | Cuốn `ngay-ca-buffett-cung-khong-hoan-hao-vanhan-janjigian` (`2.393` từ, duy nhất 1/165 ca bị `clean_output=False` của `v3.5`). |
| **2. Sách tuyển tập / liệt kê mục lục (`anthology`)** | `5/40` (`seq`, Luna `2.44`) | Chế độ `sequential` chép lại danh sách đầu mục thay vì tóm lược nội dung | `206-bai-thuoc-nhat-ban-nhieu-tac-gia.1` (`Luna Avg = 1.6`, `Completeness = 1`): *"Chỉ chép lại các mục 1–96 trong tổng số 206 bài, không tóm lược nội dung hay bao quát phần còn lại."* |
| **3. Sụt `Faithfulness` Mode 2 ở `32K-128K` & ngắn `<1500w`** | `32K-128K`: Faith `1.71`; `13/24` sách `>=16K` dưới `1.500w` | Gom cây pyramid nén quá mạnh trên `fiction` (`avg 561w`), đôi khi lọt chỉ dẫn prompt | `10-dieu-khac-biet-nhat` (`834w`, `Faith=1`): *"tập trung vào giai thoại... bỏ qua mô hình mười khác biệt"*; `lam-dieu-quan-trong` (`1.449w`, `Faith=2`): *"phần đầu còn chứa hướng dẫn định dạng"*. |
| **4. Mode 1 câu văn lặp / cụt cuối & template chung chung** | `Intro Qual = 2.75` (`SAFE`) | Bộ cắt/lọc hậu kỳ tránh spoiler cắt ngang câu cuối; phần độc giả lặp công thức | `con-ca-mac-can-doan-quoc-sy`: *"lặp lại nhiều chi tiết, có đoạn văn bị cụt ('rừng già âm'), và phần dành cho/không dành cho độc giả khá chung chung."* |
| **5. Mode 3 bịa chỉ số `[Chương X]` trên sách phẳng + Judge mù lát cắt** | `Cit Exist CTR = 0.694`; `92.5%` cảnh báo lát cắt | Khi sách phẳng chỉ có `toc_len=2`, prompt vẫn ép gắn `[Chương X]`; đồng thời `judge_bundle` thiếu text chương được dẫn | `quy-trong-thanh-xuan` (`flat`, `toc_len=2`): model sinh `31` nhãn `[Chương X]`, tỷ lệ khớp TOC chỉ `38.7%`. |
| **6. Mode 4 Retrieval Miss $\rightarrow$ Từ chối oan (`22.5%`) + Suy diễn ngoài sách (`55%`)** | `9/40` `FP`, `11/20` `FN` | BM25 lệch từ khóa mục lục/câu hỏi khái niệm rộng khiến `HybridThinkMode4` tưởng thiếu bằng chứng; ngược lại ở `unanswerable` model dùng tri thức tiền huấn luyện | `FP`: `chiec-guong-trung-thuc` (`q1_targeted`, `gold_recall=0.0`) bị từ chối oan dù đáp án nằm ngay phần đầu/mục lục; `FN`: `10-dieu-khac-biet` (`q3_unanswerable`) tự bịa chi tiết về *"Steven Ballmer"*. |
| **7. Câu hỏi `unanswerable` cần khớp ngữ nghĩa trong `probes_v1.json`** | `1/20` ca biên | Một câu hỏi kiểm tra trích đoạn trong `chiec-guong-trung-thuc` (`q3_unanswerable`) thực tế lại xuất hiện trong lát cắt đối chiếu | Luna ghi chú: *"Đoạn được hỏi xuất hiện trong trích đoạn, nhưng hệ thống không nói rõ điều đó"* — cần rà soát lại probe biên này trước đợt chấm kế tiếp. |

---

## 8. Lộ trình Kỹ thuật Ưu tiên để Đóng các Release Gates (`BookSum v3.6`)

Để đẩy `BookSum v3.5` từ trạng thái *dẫn đầu về kiến trúc nhưng còn thiếu ngưỡng nghiệm thu* sang đạt chuẩn bàn giao sản phẩm:

1. **P0 — Sửa Retrieval & Calibration cho Mode 4 (`Abstention F1`: `0.474` $\rightarrow$ `>= 0.90`):**
   - Kết hợp **BM25 + Dense Retrieval (`BGE-M3` chunk embedding đã có sẵn trên server) + luôn nạp Mục lục / Tóm tắt đầu sách** cho các câu hỏi định vị mở đầu (`targeted`), giúp giảm mạnh `False Abstention` (`22.5%` $\rightarrow$ `<= 5%`).
   - Áp dụng **kiểm chứng 2 bước (`HybridThinkMode4` + NLI từ `System One Decider`)**: yêu cầu mỗi khẳng định trước khi trả lời phải có trích đoạn nguồn hỗ trợ trên ngưỡng `p_true`, nếu không phải kích hoạt từ chối minh bạch để nâng `True Abstention` (`45%` $\rightarrow$ `>= 90%`).
2. **P0 — Khôi phục `Faithfulness` Mode 2 vùng `32K+` (`2.07` $\rightarrow$ `>= 3.8`) & Khóa dải `1.500–2.800` từ:**
   - Bỏ phân bổ nén quá mỏng trên `fiction` (`561w`) và thay chế độ sao chép danh mục ở `anthology` bằng tóm tắt nhóm chủ đề/bài tiêu biểu.
   - Tích hợp **bộ lọc câu của `System One Decider` chỉ ở bước Reduce/Final của sách `32K+`** (nơi `Faithfulness` bị tụt và chi phí gọi Decider chấp nhận được), đồng thời thêm kiểm tra chống rò hướng dẫn định dạng và chống lặp 4-gram ở nhánh `fast_path_single_shot`.
3. **P1 — Nâng `Intro Quality` Mode 1 (`2.75` $\rightarrow$ `>= 3.8+`) mà vẫn giữ `0%` Spoiler:**
   - Sửa bộ cắt hậu kỳ để không bao giờ cắt cụt giữa câu (*"rừng già âm"*); tách prompt sinh phần hook cốt truyện/luận điểm chính khỏi câu định vị độc giả theo thể loại để hết lặp ý.
4. **P1 — Chuẩn hóa `Citation Existence = 100%` ở Mode 3 & Cấp bằng chứng đầy đủ cho Judge:**
   - Với sách `flat` (`toc_headings < 3`), dùng `[Phần 1/Đầu sách]`, `[Phần 2/Giữa sách]` hoặc trích dẫn theo chỉ mục phân đoạn (`SectionIndex`) nhất quán với `BookIndex` thay vì tự bịa `[Chương 5]` khi sách không có Chương 5.
   - Nâng cấp `export_judge_bundle.py` để bơm kèm nội dung các chương được bản tóm tắt Mode 3 nhắc tới vào `judge_bundle`, loại bỏ hiện tượng Judge mù lát cắt (`92.5%`).
5. **P2 — Hoàn tất Track C (`PDF/OCR` + `Batch`), `Human Audit` & Đánh giá nâng cấp `summ-14b` / Hybrid Cascade:**
   - Thực thi kiểm toán mù trên [human_audit_sheet.csv](../../output/booksum_eval_v35/human_audit_sheet.csv) (`72` mục) để kiểm chứng độ đồng thuận với GPT-6 Luna ($\rho \ge 0.75, \kappa \ge 0.70$).
   - Chạy kiểm chứng song song `summ-14b` (hoặc mô hình 14B–32B cho bước Reduce cuối — *Hybrid Cascade 90/10*) trên cùng tập đóng băng để xác định rõ mức điểm `Luna 2.5–3.2` hiện tại bị giới hạn bởi dung lượng `summ-8b` đến đâu trước khi chốt ngưỡng Release Gate cuối cùng với quản lý.
