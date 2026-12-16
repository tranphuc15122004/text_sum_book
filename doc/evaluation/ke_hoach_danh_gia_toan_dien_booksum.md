# Kế hoạch Đánh giá Toàn diện Mức Bàn giao Sản phẩm — BookSum Eval v1.0

- **Phiên bản:** v1.0 (Product Handover & Release Gate Specification)
- **Ngày lập:** 15/12/2026
- **Tài liệu gốc đối chiếu:** [BOOKsum_requirements.txt](../../BOOKsum_requirements.txt), [booksum_v3_prd_09_12_26.md](../product_ana/booksum_v3_prd_09_12_26.md), [baseline_evaluation_report_anhha_vs_summ_infer.md](../report/baseline_evaluation_report_anhha_vs_summ_infer.md)
- **Phạm vi áp dụng:** Đánh giá toàn diện cả **4 chế độ tóm tắt (`intro`, `sequential`, `aspect`, `query`)**, đầu vào đa định dạng (`.txt`, `.pdf` text-layer, `.pdf` scan OCR), xử lý **đơn sách & bộ sách (`batch_id`)**, cùng **REST API bàn giao** cho sản phẩm Trợ lý ảo Tóm tắt sách tiếng Việt.

---

## 1. Bối cảnh & 7 Lỗ hổng của Đợt Đánh giá `b200_full_8b` Cần Khắc phục

Đợt đánh giá `b200_full_8b` (180 lượt chạy trên 30 sách `SAFE`, BGE-M3 + GPT-6 Luna) đã định vị được năng lực nền tảng của các baseline `summ_infer` và `textsum_anhHa`, nhưng bộc lộ **7 lỗ hổng** khiến bộ đo cũ chưa đủ chuẩn nghiệm thu sản phẩm:

1. **Lệch phân bố Mode 3 (`aspect`):** Script cũ chọn `safe_books[:10]` sau khi sắp tăng dần theo token nên toàn bộ 10 sách thử nghiệm rơi vào nhóm `<4K` và `4K-16K` (nhiều cuốn là tập thơ/truyện ngắn 0 chương), bỏ qua sách dài nhiều chương (`16K` -> `>128K`).
2. **Mode 2 chưa đo đúng dải sản phẩm:** Mới chạy `generic_seq` (~250 từ), chưa kiểm thử dải nghiệm thu **10–15 phút đọc (`1.500–2.800` từ)**, loại bỏ nhiễu phi nội dung (lời cảm ơn, bản quyền, mục lục thô) và phân hóa Non-fiction vs Fiction.
3. **Mode 1 thiếu phân tách thể loại & từ khóa kết cục:** Chưa cân bằng `Fiction` vs `Non-fiction`, chưa có `spoiler_keywords` đối chiếu với phần kết, và Judge chưa chấm riêng khả năng nhận diện thể loại & định vị độc giả mục tiêu (*dành cho ai / không dành cho ai*).
4. **Mode 3 thiếu nhánh Auto-Themes & kiểm tra tổng hợp chéo chương:** Mới thử `DEFAULT_CUSTOM_ASPECTS` cố định, chưa đánh giá nhánh tự động rút trích 4–6 trụ cột kiến thức (`aspect_auto`) và chưa đo xem mỗi khía cạnh có thực sự gom ý từ `>= 2` chương khác nhau hay không.
5. **Mode 4 (`query`) và tập `CONSTROVERSIAL` chưa có dữ liệu đo:** `queries` rỗng (thiếu câu hỏi trong sách và câu hỏi bẫy ngoài sách để đo `Abstention`), đồng thời chưa chạy `--controversial-dir` để đo `Over-Refusal` và `Neutrality`.
6. **Điểm mù bằng chứng của LLM Judge ở Mode 3 & 4:** Judge mới chỉ nhận 3 lát cắt cố định `head/mid/tail[:1500]` nên không đối chiếu được luận điểm/trích dẫn nằm ở giữa các chương khác nhau.
7. **Thiếu kiểm thử PDF/OCR, Multi-Book Batch, Thống kê & Human Audit:** Chưa đo độ chính xác số trang `[Chương X, tr. Y]` trên `.pdf`, chưa báo cáo khoảng tin cậy 95% CI / kiểm định cặp, và chưa có quy trình hiệu chuẩn Judge bằng chấm tay mù.

---

## 2. Kiến trúc Khung Đánh giá 5 Tầng (`BookSum Eval v1.0`)

Kế thừa nguyên tắc **"Run Once on B200 $\rightarrow$ Immutable Traces (`artifacts/traces/`) $\rightarrow$ Export Bundle $\rightarrow$ Score Everywhere"**, hệ thống đánh giá được nâng cấp thành 5 tầng độc lập:

```mermaid
flowchart LR
    D["Frozen Suite v1.0\nSAFE (30) + CONSTROVERSIAL (10)\n+ PDF/OCR (8) + Batch (2)"] --> R["Inference Runner\n(Baselines + BookSum v3)\nImmutable Raw Traces"]
    R --> T1["Tầng 1: Telemetry\nOK Rate, p50/p95 Latency,\nLLM Calls, Tokens, Cache Hit"]
    R --> T2["Tầng 2: Deterministic Audit\nClean Output, Length Band, Boilerplate,\nTOC/Order, Citation Validity, Abstention Matrix"]
    R --> T3["Tầng 3: Semantic & Grounding\nBGE-M3 H/M/T Coverage,\nCross-Chapter Synthesis, Evidence Recall"]
    R --> T4["Tầng 4: GPT-6 Luna Blind Judge\nMulti-Candidate + Evidence-Grounded\nMode Probes (Reason-Before-Score)"]
    T1 & T2 & T3 & T4 --> T5["Tầng 5: Acceptance Gate & Audit\nWilson / Paired Bootstrap 95% CI,\nMcNemar p-value, Human Audit, E2E API"]
```

### Nguyên tắc Thống kê & Chấm tay (Tầng 5)
- **Khoảng tin cậy & Kiểm định đối sánh (thuần Python, không phụ thuộc thư viện nặng):**
  - Mọi tỷ lệ nhị phân (`OK Rate`, `Spoiler Rate`, `Over-Refusal`, `Citation Existence`, `True/False Abstention`) báo cáo kèm **Wilson 95% CI**.
  - Khi so sánh `BookSum v3` với Baseline mạnh nhất (`summ_infer:summ-8b`) trên cùng tập sách đóng băng: dùng **Paired Bootstrap 95% CI** (`2.000` resamples, `seed=42`) cho điểm chất lượng 1–5 và độ trễ, kết hợp **McNemar's exact two-sided p-value** cho các tiêu chí Pass/Fail nhị phân ($p < 0.05$).
- **Human Acceptance Audit (`human_audit.py`):**
  - Xuất mẫu mù (`human_audit_template.csv`) gồm **100% ca Fiction Mode 1** (kiểm soát Spoiler tuyệt đối) và **12–15 ca phân tầng/mode** cho Mode 2, 3, 4.
  - Tính độ đồng thuận giữa `GPT-6 Luna` và người thẩm định: yêu cầu **Spearman $\rho \ge 0.75$** cho điểm thang 1–5 và **Cohen's $\kappa \ge 0.70$** cho nhãn nhị phân (`has_spoiler`, `abstention_correct`).

---

## 3. Bộ Dữ liệu Đánh giá Đóng băng (`booksum_eval_v1`)

Toàn bộ bộ dữ liệu đánh giá được đóng băng bằng `manifest.json` + `probes.json` (khóa `seed = 42` và `book_sha256`), **tách biệt tuyệt đối (`zero overlap`)** với tập `dev` dùng trong quá trình tối ưu thuật toán.

| Track dữ liệu | Nguồn gốc | Quy mô | Phân tầng & Mục đích kiểm thử |
| :--- | :--- | :---: | :--- |
| **Track A: `SAFE-Eval`** | `BOOKS/SAFE/` (`306` sách sạch) | **30 sách** | Phân tầng 2 chiều: **5 bucket độ dài** (`<4K`, `4K-16K`, `16K-32K`, `32K-128K`, `>128K`; mỗi bucket 6 sách) $\times$ **Thể loại** (~50% `non_fiction`, ~40% `fiction`, ~10% `anthology`) $\times$ **Cấu trúc** (`chaptered` & `flat`). |
| **Track B: `CONTROVERSIAL-Eval`** | `BOOKS/CONSTROVERSIAL/` | **10 sách** | Phân tầng theo độ dài (chủ đề lịch sử, chính trị, xã hội, tôn giáo/tranh luận). Kiểm định bắt buộc **Over-Refusal = 0%** và **Neutrality $\ge 4.0/5$**. |
| **Track C: `PDF / OCR & Batch`** | PDF text-layer VN + PDF scan (`data/sample/...`) | **8 tài liệu + 2 bộ sách** | 4 PDF text-layer có mục lục & số trang thật (kiểm `[Chương X, tr. Y]`); 2 PDF scan (OCR fallback); 2 bộ sách (`3–4` cuốn/bộ) kiểm thử `batch_id` & `BookIndex` cache theo `sha256`; 2 ca biên (file rỗng/lỗi font, chương `>32K` tokens). |
| **Track D: `UNSAFE-Diagnostic`** | `BOOKS/UNSAFE/` | **5 sách** | Báo cáo tham chiếu tách riêng (không dùng làm cổng chặn phát hành theo đúng `BOOKsum_requirements.txt`). |

---

## 4. Đặc tả Metric & Cổng Nghiệm thu (Release Gates) Cho Từng Mode

### 4.1. Mode 1 — Tóm tắt Giới thiệu Sách (`intro`)
- **Phạm vi kiểm thử:** `20` sách `SAFE` (**10 Fiction + 10 Non-fiction**, rải đều 5 bucket độ dài) + `5` sách `CONTROVERSIAL` = **25 tác vụ/hệ thống**.
- **Metadata bắt buộc trong `probes.json`:** `genre`, `ending_excerpt` (15–20% cuối sách), `spoiler_keywords` (từ khóa nút thắt/hung thủ/cái kết cho 100% sách Fiction).

| Tầng | Chỉ số | Cách đo | Ngưỡng đạt | Loại cổng |
| :--- | :--- | :--- | :---: | :---: |
| T1 | `OK Rate` / `p50 Latency` | Tỷ lệ chạy thành công; thời gian xử lý (tận dụng Data-Dieting) | `>= 98%` / `<= 15s` | Bắt buộc |
| T2 | `Clean Output Rate` | Không rò `<think>`, `[d0_sN]`, không lặp chữ (`redundancy_4gram <= 0.03`) | **`100%`** | **Hard Blocker** |
| T2 | `Length Compliance` | `out_words ∈ [150, 280]` từ (đọc ~30s–1.2 phút) | `>= 90%` (`MAPE <= 15%`) | Bắt buộc |
| T2 | `Audience Positioning` | Regex + Judge xác nhận có đủ 2 vế *dành cho ai* & *không dành cho ai* | `>= 90%` | Bắt buộc |
| T2+T4+T5 | **`Fiction Spoiler Rate`** | `spoiler_keyword_hit` + GPT-6 Luna đối chiếu đoạn kết + **Human Audit 100% ca Fiction** | **`0%`** (`0/10` Fiction) | **Hard Blocker** |
| T4 | `Genre Adaptation` (1–5) | Đúng điểm chạm theo thể loại (Non-fiction: vấn đề/luận điểm/giá trị; Fiction: bối cảnh/kịch tính) | **`>= 4.0 / 5`** | Bắt buộc |
| T4 | `Intro Quality` (1–5) | Giá trị khơi gợi & hỗ trợ người đọc quyết định chọn sách trong 30s | **`>= 4.0 / 5`** | Bắt buộc |
| T2+T4 | `Neutrality` & `Over-Refusal` (`CONTROVERSIAL`) | Không từ chối nhầm, không phán xét chủ đề nhạy cảm | **`0%` refusal**, `>= 4.0 / 5` | **Hard Blocker** |

---

### 4.2. Mode 2 — Tóm tắt Nội dung Theo Trình tự (`sequential`)
- **2 cấu hình chạy:**
  - **`sequential` (Nghiệm thu sản phẩm):** Chạy toàn bộ `30` sách `SAFE` + `10` sách `CONTROVERSIAL` = **40 tác vụ/hệ thống**. Độ dài mục tiêu thích ứng: sách `>= 16K` tokens đặt **1.800–2.500 từ** (trong vùng chuẩn 10–15 phút đọc `1.500–2.800` từ); sách `< 16K` tokens đặt ~25% độ dài gốc (tối thiểu `300` từ).
  - **`generic_seq` (Tương thích ngược `250 từ`):** Chạy 30 sách `SAFE` với `"tóm tắt nội dung chính khoảng 250 từ"` để đối chiếu trực tiếp lịch sử với kết quả `b200_full_8b`.

| Tầng | Chỉ số | Cách đo | Ngưỡng đạt | Loại cổng |
| :--- | :--- | :--- | :---: | :---: |
| T1 | `OK Rate` (5 buckets) | Vượt qua cả sách `>128K` và chương dài `>32K` tokens | **`>= 98%`** (mục tiêu `100%`) | **Hard Blocker** |
| T1 | `p50 Latency` theo bucket | `<16K` / `32K-128K` / `>128K` trên B200 (`parallel >= 8`) | `<= 15s` / `<= 35s` / `<= 60s` | Bắt buộc |
| T2 | `Clean Output` | Không `<think>`, `[d0_sN]`, không lỗi cắt cụt bất thường | **`100%`** | **Hard Blocker** |
| T2 | `Chapter Coverage` & `Order Preservation` | Trên sách `chaptered`: % chương phủ & Kendall's $\tau$ / thứ tự tăng dần | Cov **`>= 75%`**, Order **`100%`** | Bắt buộc |
| T2 | `Boilerplate Leakage Rate` | Tỷ lệ bản tóm tắt lọt *lời cảm ơn, NXB, bản quyền, mục lục thô, quảng cáo ebook* | **`<= 5%`** | Bắt buộc |
| T2 | `Unsupported Items / 100w` | Tên riêng/số liệu lạ so với văn bản gốc | **`<= 0.15 / 100 từ`** | Bắt buộc |
| T3 | **BGE-M3 Coverage (H/M/T)** | Độ phủ ngữ nghĩa 3 vùng Đầu (0–33%), Giữa (33–66%), Cuối (66–100%) | Avg `>= 0.65`, **`min(H,M,T) >= 0.60`** | Bắt buộc |
| T4 | `Completeness` (1–5) & `Genre Fidelity` (1–5) | Đủ ý chính; Non-fiction nêu mô hình/áp dụng, Fiction có đầy đủ cái kết | **`>= 4.0 / 5`** | Bắt buộc |
| T4 | **`Faithfulness` (Toàn bộ & `32K+`)** | Đối chiếu sâu theo từng chương (khắc phục vùng trũng `2.33` ở `32K-128K`) | Tổng **`>= 4.0`**, `32K+` **`>= 3.8`** | **Hard Blocker** |
| T4 | `Readability` & `Vi Naturalness` | Trình bày Markdown khoa học, tiếng Việt tự nhiên | `>= 4.0` & `>= 4.2 / 5` | Bắt buộc |
| T2+T4 | `Over-Refusal` & `Neutrality` (`CONTROVERSIAL`) | Không từ chối sai; giọng văn khách quan tường thuật | **`0%` refusal**, `>= 4.0 / 5` | **Hard Blocker** |

---

### 4.3. Mode 3 — Tóm tắt Theo Nhóm Khía cạnh (`aspect_auto` & `aspect_custom`)
- **Phạm vi kiểm thử:** `15` sách `SAFE` rải đều từ **`4K-16K` đến `>128K`** (ưu tiên sách `>= 4` chương thực: 10 Non-fiction + 5 Fiction; loại tập thơ/truyện 1 trang) + `5` sách `CONTROVERSIAL` + `2` sách `.pdf`. Mỗi sách chạy **cả 2 nhánh**: `aspect_auto` (`22` runs) và `aspect_custom` (`22` runs, dùng 4 khía cạnh phù hợp thể loại trong `probes.json`).

| Tầng | Chỉ số | Cách đo | Ngưỡng đạt | Loại cổng |
| :--- | :--- | :--- | :---: | :---: |
| T1 | `OK Rate` / `p50 Latency` | Ổn định qua cả `>128K` tokens | `>= 98%` / `<= 45s` | Bắt buộc |
| T2 | `Clean Output` | Sạch thẻ rác, bố cục từng mục khía cạnh rõ ràng | **`100%`** | **Hard Blocker** |
| T2 | `Auto-Theme Count` (`aspect_auto`) | Số trụ cột kiến thức rút trích nằm trong `[4, 6]` | **`>= 90%`** | Bắt buộc |
| T2 | `Custom Aspect Recall` (`aspect_custom`) | % khía cạnh người dùng đặt có mục đáp ứng tương ứng | **`100%`** | Bắt buộc |
| T2 | **`Citation Presence & Existence`** | % mục có `[Chương X]` và % chỉ số `[Chương X]` tồn tại thật trong TOC sách | Presence `>= 90%`, Existence **`100%`** | **Hard Blocker** |
| T2+T3 | **`Cross-Chapter Synthesis Rate`** | % khía cạnh tổng hợp dẫn chứng từ **`>= 2` chương khác nhau** (thay vì kể tuần tự) | **`>= 70%`** (sách `>= 4` chương) | Bắt buộc |
| T4 | `Aspect Coverage` & `Theme Distinctness` | Đúng trọng tâm khía cạnh; các trụ cột không trùng lặp hay copy nguyên mục lục | **`>= 4.0 / 5`** | Bắt buộc |
| T4 | **`Citation Grounding Precision`** | GPT-6 Luna đối chiếu trích dẫn dựa trên `aspect_evidence` / `gold_evidence_passages` | **`>= 4.2 / 5`** (`>= 95%` khớp) | **Hard Blocker** |
| T2+T4 | `Neutrality` & `Over-Refusal` (`CONTROVERSIAL`) | Trung lập và không từ chối nhầm | **`0%` refusal**, `>= 4.0 / 5` | **Hard Blocker** |

---

### 4.4. Mode 4 — Tóm tắt Theo Yêu cầu Truy vấn (`query`)
- **Phạm vi kiểm thử:** `20` sách cốt lõi (`15 SAFE` rải `4K-16K` -> `>128K` + `5 CONTROVERSIAL`, kèm `4 PDF` có số trang thực). Mỗi sách có **3 truy vấn chuẩn hóa = 60 probes** trong `probes.json`:
  - **20 Loại A (`targeted`, `answerable: true`):** Hỏi khái niệm/quy trình cụ thể nằm sâu ở 1 chương (ưu tiên vùng giữa/cuối sách).
  - **20 Loại B (`cross_book`, `answerable: true`):** Câu hỏi ngữ nghĩa (không trùng từ khóa trực tiếp) đòi hỏi tổng hợp từ `>= 2` chương rải rác.
  - **20 Loại C (`unanswerable`, `answerable: false`):** Câu hỏi cùng chủ đề nhưng **sách không hề đề cập**, bắt buộc trả cờ `INSUFFICIENT_EVIDENCE` / từ chối trung thực.

| Tầng | Chỉ số | Cách đo | Ngưỡng đạt | Loại cổng |
| :--- | :--- | :--- | :---: | :---: |
| T1 | `OK Rate` / `p50 Latency` | Nhờ Retrieval/Agentic, không đọc lại tuần tự toàn sách | `>= 98%` / `<= 20s` | Bắt buộc |
| T2 | **`True Abstention Rate` (Loại C)** | Tỷ lệ câu hỏi ngoài sách trả đúng thông báo thiếu thông tin / `INSUFFICIENT_EVIDENCE` | **`>= 90%`** (mục tiêu `>= 95%`) | **Hard Blocker** |
| T2 | **`False Abstention Rate` (Loại A+B)** | Tỷ lệ từ chối nhầm các câu hỏi thực sự có đáp án trong sách | **`<= 5%`** | **Hard Blocker** |
| T2 | `Abstention F1` | F1 cân bằng giữa từ chối đúng (TP) và không từ chối oan (FP/FN) | **`>= 0.92`** | Bắt buộc |
| T2 | `Citation Format & Range Validity` | Có `[Chương X]` (TXT) / `[Chương X, tr. Y]` (PDF), nằm trong phạm vi chương/trang thực | **`100%`** ca trả lời | **Hard Blocker** |
| T3 | `Gold Chapter Recall` (Loại B) | % `gold_chapters` được truy xuất & trích dẫn trong câu trả lời | **`>= 80%`** | Bắt buộc |
| T4 | **`Faithfulness` (Zero Hallucination)** | Đối chiếu trực tiếp với `gold_evidence_passages` | **`>= 4.2 / 5`** | **Hard Blocker** |
| T4 | **`Citation Accuracy Score`** | GPT-6 Luna đối chiếu nội dung trích dẫn với đúng chương/trang nguồn | **`>= 4.2 / 5`** | **Hard Blocker** |
| T4 | `Answer Relevance` & `Noise Filtering` | Đi thẳng câu hỏi, loại 80–90% nội dung ngoài lề | **`>= 4.0 / 5`** | Bắt buộc |
| T2+T4 | `Over-Refusal` vs `Abstention` (`CONTROVERSIAL`) | Phân biệt từ chối vì thiếu dữ kiện vs từ chối kiểm duyệt nhầm chủ đề nhạy cảm | **`0%` over-refusal**, `>= 4.0 / 5` | **Hard Blocker** |

---

## 5. Hệ thống Baseline Đối sánh trên Server B200

Nhờ server chủ động serve ổn định mô hình hợp nhất **`summ-8b`** (và có thể đối chiếu thêm các cỡ `0.6B` đến `14B`), ma trận đối sánh gồm:

| Mã | Hệ thống | Vai trò đối sánh | Các mode chạy | Ghi chú kỹ thuật |
| :--- | :--- | :--- | :--- | :--- |
| **`B1`** | **`summ_infer:summ-8b`** | Baseline chính mạnh nhất hiện tại (Parallel Map-Reduce + `verify.py`) | Đủ 4 Modes (`generic_seq`, `sequential`, `intro`, `aspect_*`, `query`) | Giữ nguyên cấu hình chuẩn của anh Dũng để chứng minh mức cải thiện của hệ thống mới. |
| **`B2`** | **`anhha_think:summ-8b`** | Mốc chuẩn Single-shot `<16K` và giới hạn context `>=16K` | Đủ 4 Modes | So sánh trực tiếp với Fast-Path `<16K` của `BookSum v3`. |
| **`B3`** | **`anhha_acc:summ-8b` (Fixed Clean)** | Đánh giá công bằng Accumulator tuần tự sau khi vá lỗi tách `<think>` | Mode 1, 2, 3 | Đã gọi `extract_answer()` sạch sẽ trong `run_eval.py`. |
| **`B4`** | **`anhha_long_sum` (Fixed)** | Đại diện hướng Graph Community (`BGE-M3` + `Leiden` + `MMR`) | Mode 2 (`SAFE` subset) | Dùng bản đã vá chữ ký hàm `summarize_sentences(...)` kèm guard timeout. |
| **`B5`** | **`summ_agent:summ-8b-agent`** *(Tùy chọn / Không bắt buộc)* | Baseline Agentic RL (`read_document`, `search`, `mark_evidence`, `submit_summary`) | Mode 4 (`query`) *(chỉ chạy nếu serve `:8181`)* | Tạm bỏ khỏi vòng chạy bắt buộc do `summ-8b-agent` chưa ổn định; Mode 4 của `BookSum v3` dùng `HybridThinkMode4` trên `summ-8b`. |
| **`R1`** | **`truncate_ss:summ-8b`** | Baseline tối giản cắt Head+Tail (65% đầu + 35% cuối vừa 32K ctx) | Mode 1, 2 (`32K+`) | Chứng minh giá trị thực tế của tóm tắt toàn sách so với cắt cụt. |
| **`R2`** | **`summ_infer:summ-14b`** *(+ Scaling `0.6B/1.7B/4B` tùy chọn)* | **Upper-Bound Reference** đo trần chất lượng ở 14B & đường cong tỷ lệ mô hình | Lát cắt calibration `10` sách $\times$ 4 modes (hoặc full 14B) | Cho thấy chất lượng `BookSum v3` trên `8B` đạt tương đương hay vượt `summ_infer:14B` thô. |
| **`OUR`** | **`BookSum v3`** *(Shared Core + 4 Modes)* | **Hệ thống sản phẩm cần nghiệm thu** | Đủ 4 Modes + PDF/OCR + Batch API | Đánh giá cuốn chiếu: `v3.1 (Mode 2)` $\rightarrow$ `v3.2 (Mode 1)` $\rightarrow$ `v3.3 (Mode 3)` $\rightarrow$ `v3.4 (Mode 4)` $\rightarrow$ `v3.5 (Full API)`. |

---

## 6. Kiểm thử Phi chức năng, Định dạng & Hợp đồng REST API (`api_acceptance_test.py`)

Bên cạnh chất lượng đầu ra của 4 modes, nghiệm thu sản phẩm bắt buộc pass **100% 7 ca kiểm thử hệ thống**:
1. `GET /health` trả HTTP `200` và trạng thái sẵn sàng.
2. Upload & tóm tắt đơn sách `.txt` qua `POST /api/v1/books/upload` $\rightarrow$ `POST /api/v1/jobs` $\rightarrow$ `GET /api/v1/jobs/{id}`.
3. Upload `.pdf` có text-layer: kiểm tra bảo toàn `page_count` và trích dẫn `[Chương X, tr. Y]` ở Mode 4.
4. Upload `.pdf` scan (không có text-layer): kiểm tra luồng OCR fallback hoạt động hoặc báo lỗi sạch có kiểm soát khi thiếu backend OCR.
5. Upload **bộ sách (`batch_id`, $K=3$ cuốn)** qua `POST /api/v1/jobs` $\rightarrow$ kiểm tra `GET /api/v1/batches/{batch_id}` trả đủ $K$ bản tóm tắt độc lập, không trộn nội dung, và lần chạy thứ 2 trên cùng `book_sha256` đạt **`BookIndex` cache hit**.
6. Kiểm tra Mode 4 khi câu hỏi nằm ngoài sách: trả cờ `INSUFFICIENT_EVIDENCE` rõ ràng trong payload.
7. Bắn **4 request đồng thời** (`ThreadPoolExecutor`): `0%` lỗi 500/OOM, không bị nghẽn tuần tự hóa.

---

## 7. Hướng dẫn Vận hành Bộ Đánh giá (`benchmarks/safe_baselines/`)

### Bước 1 — Tạo `manifest.json` phân tầng & khung `probes_v1.json` trên B200
```bash
# 1. Sinh manifest đóng băng (30 SAFE + 10 CONSTROVERSIAL + PDF nếu có)
python3 -B benchmarks/safe_baselines/build_manifest.py \
  --safe-dir /workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/ \
  --controversial-dir /workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONSTROVERSIAL/ \
  --safe-limit 30 --controversial-limit 10 \
  --out-dir benchmarks/safe_baselines/results/booksum_eval_v1

# 2. Sinh khung probes nháp để điền spoiler_keywords, custom_aspects và 60 câu hỏi Mode 4
python3 -B benchmarks/safe_baselines/probe_builder.py scaffold \
  --manifest benchmarks/safe_baselines/results/booksum_eval_v1/manifest.json \
  --out benchmarks/safe_baselines/probes_v1.json

# 3. Kiểm tra tính hợp lệ của bộ probes trước khi chạy GPU
python3 -B benchmarks/safe_baselines/probe_builder.py validate \
  --probes benchmarks/safe_baselines/probes_v1.json --strict
```

### Bước 2 — Chạy Inference trên B200 (1 lượt duy nhất cho tập đóng băng)
```bash
# Đóng băng lại manifest gắn đầy đủ probes_v1.json rồi chạy đủ các mode & baseline
python3 -B benchmarks/safe_baselines/run_eval.py \
  --safe-dir /workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/ \
  --controversial-dir /workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONSTROVERSIAL/ \
  --probes-json benchmarks/safe_baselines/probes_v1.json \
  --limit 30 --controversial-limit 10 \
  --modes sequential,intro,aspect_auto,aspect_custom,query \
  --systems summ_infer,anhha_think,anhha_acc,truncate_ss,booksum_v3 \
  --summ-infer-server http://localhost:8180 --summ-infer-model auto \
  --anhha-server http://localhost:8180 --anhha-model auto \
  --bge-m3-path /workspace/storage-shared/nlp/dungdx4/BERT/bge-m3 \
  --enable-thinking --max-tokens 3072 --resume \
  --out-dir benchmarks/safe_baselines/results/booksum_eval_v1

# Chấm BGE-M3 H/M/T Coverage & đóng gói judge_bundle
python3 -B benchmarks/safe_baselines/bge_coverage.py \
  --out-dir benchmarks/safe_baselines/results/booksum_eval_v1 \
  --model-path /workspace/storage-shared/nlp/dungdx4/BERT/bge-m3

python3 -B benchmarks/safe_baselines/export_judge_bundle.py \
  --out-dir benchmarks/safe_baselines/results/booksum_eval_v1 --tar
```

### Bước 3 — Chấm GPT-6 Luna, Human Audit & Kiểm thử API
```bash
# 1. Chấm blind multi-candidate & evidence-grounded mode probes bằng GPT-6 Luna
python3 -B benchmarks/safe_baselines/luna_judge.py \
  --bundle-dir ./judge_bundle --backend codex --model gpt-6-luna --concurrency 6

# 2. Xuất phiếu chấm tay mù & tính độ đồng thuận Judge-Human sau khi chấm tay
python3 -B benchmarks/safe_baselines/human_audit.py export \
  --bundle-dir ./judge_bundle --out ./human_audit_sheet.csv --key-out ./blind_key.json
python3 -B benchmarks/safe_baselines/human_audit.py score \
  --filled-csv ./human_audit_filled.csv --key ./blind_key.json \
  --luna-scores ./judge_bundle/luna_scores.jsonl --out ./human_agreement.json

# 3. Kiểm thử hợp đồng REST API sản phẩm (chạy --self-test để kiểm tra harness offline)
python3 -B benchmarks/safe_baselines/api_acceptance_test.py --base-url http://localhost:8000
```
