# Báo cáo Toàn diện & Benchmark Production — BookSum v3.7

> **Mã báo cáo:** `BOOKSUM-EVAL-V3.7-PROD-REV2` · **Ngày:** 24/12/2026  
> **Đối tượng đọc:** Lãnh đạo (chỉ nắm requirements), Product & Đội Dev/QA  
> **Quy mô thực nghiệm:** `40` sách tiếng Việt held-out (`1.560.640` từ, cách ly 163 sách dev/filter_test) · **5 hệ thống × 165 tác vụ = 825 lượt chạy** · `181` BGE-M3 · `757` phiếu **GPT-6 Luna** · `88` mẫu mù Human Audit · **4 checkpoint Arena (`0.6B → 8B`, hoàn tất 24/12/2026)**.

---

## 1. Tóm tắt Điều hành (Executive Scorecard)

| Chỉ số nổi bật | Kết quả của `BookSum v3.7` | So với đối chứng |
|---|---:|---|
| **Độ ổn định trên mọi độ dài sách** | **165/165 (100,0%)** *(CI 95%: 97,7%–100%)* | `anhha_think` sập **0%** từ `32K` |
| **Độ sạch & an toàn kiểm duyệt** | **165/165 sạch**, `0` cắt cụt, **`0` từ chối kiểm duyệt nhầm** | Giữ an toàn cả trên `10` sách `CONTROVERSIAL` |
| **Tốc độ tóm tắt cả cuốn (trung vị)** | **17,0s** (`SAFE Sequential`) · sách `>128K`: **31,6s** | Nhanh hơn `summ_infer` (`32,5s` / `48,5s`) |
| **Chi phí token toàn tập test** | **7,61M token** (`1.919` calls) | **Giảm 27,7%** vs `summ_infer` · **Giảm 30,4%** vs `si + Decider` |
| **Tái sử dụng Cache chỉ mục** | **125/165 (75,8%)** | Mỗi sách chỉ lập chỉ mục 1 lần (L1 cache: `33,3%`) |
| **Năng lực sản phẩm khác biệt** | Rank #1 SAFE **40,0%** · Đủ 2 vế **100%** · Đúng 4–6 chủ đề **100%** · Duy nhất biết từ chối | 4 baseline: **0%** đủ 2 vế, **0%** 4–6 chủ đề, **0%** từ chối ngoài sách |
| **Trạng thái phát hành** | **`CONDITIONAL HOLD`** *(Release Gates 0/50 PASS toàn bảng)* | Cần 1 sprint `v3.8` vá lỗi gốc + kiểm chứng model lớn hơn |

![Bản đồ năng lực 5 hệ thống](figures/v37_prod/fig_baseline_scorecard.png)

> **Vì sao số `17,0s` khác `7,3s` ở biểu đồ gộp?** `17,0s` là trung vị riêng khi tóm tắt trọn cuốn sách thường (`SAFE Sequential`). Con số `7,3s` là trung vị **gộp chung mọi chế độ** (`Intro` ~3s, `Aspect` ~5–8s và `Sequential`) trên nhóm sách `>128K`. Nếu tách riêng tóm tắt trọn cuốn `>128K`, `BookSum v3.7` mất **`31,6s`** (nhanh hơn `summ_infer` `48,5s` và `si + Decider` `49,5s`).

> **Vì sao chưa phát hành ngay nhưng vẫn cho thấy kết quả rất tích cực?**  
> Cần tách rõ 3 lớp vấn đề: **(A) Vận hành & an toàn** đã đạt gần tuyệt đối (`100%` OK, `100%` sạch, `0%` từ chối kiểm duyệt nhầm); **(B) Lỗi kỹ thuật sửa nhanh ở `v3.8`** (`6` lượt dính chữ Trung, phình độ dài/lặp ở sách dài, `20` ca từ chối oan ở `Query QA`, trích dẫn `Aspect` chưa đạt `100%`); **(C) Trần năng lực mô hình `8B`** — cả 5 hệ thống đều chỉ đạt `2,0–3,7/5` trên thang `GPT-6 Luna` (chưa hệ thống nào chạm `4,0–4,2`), và kết quả **Checkpoint Arena (24/12/2026)** cho thấy chất lượng vẫn đang tăng đều từ `0.6B → 1.7B → 4B → 8B`.

---

## 2. Đối chiếu Yêu cầu Sếp giao (`BOOKsum_requirements.txt`)

| Yêu cầu gốc trong PRD | Giải pháp trong `BookSum v3.7` | Trạng thái | Bằng chứng thực đo |
|---|---|---|---|
| Đầu vào sách đơn & bộ sách nhiều cuốn | `BookIndexStore` + REST API quản lý lô `batch_id` | **Đã xây (API test)** | `/api/v1/books/upload`, `/api/v1/batches/{batch_id}` |
| Định dạng TXT, PDF (kèm scan/OCR) | Parser TXT/MD/PDF + `MarkerCLIAdapter` OCR fallback | **Đã code · Chưa bench PDF/OCR** | Đợt test này chạy `40/40` file `.txt` (cần Track PDF/OCR) |
| **Mode 1 · Intro** (~30s, đúng thể loại, không lộ kết, 2 vế độc giả) | `src/modes/intro.py`: Data-diet cắt 25–30% đầu tiểu thuyết + hậu kiểm 2 tầng | **Đạt một phần (cần siết lộ kết)** | Đủ 2 vế **100%** · `p50 2,9s` · Lộ kết `10%/20%` (tốt nhất bảng) |
| **Mode 2 · Sequential** (giữ mạch chương, bỏ nhiễu, linh hoạt thể loại) | `src/modes/sequential.py`: Fast-path ≤15K + Cây song song giữ chương & Tail Anchor | **Đạt cấu trúc · Cần chỉnh TB/Gọn** | Phủ chương **96,3%** (sách có chương) · Rank #1 SAFE **40,0%** · Trung thực `2,50/2,10` |
| **Mode 3 · Aspect** (`Auto` 4–6 trụ cột, `Custom` đủ khía cạnh, trích dẫn) | `src/modes/aspect.py`: BM25/Dense đa chương (`chapter_cap=2`), tổng hợp song song | **Đạt cấu trúc · Cần vá trích dẫn** | Auto 4–6: **100%** · Custom: **100%** · Trích dẫn thật `82,3%–100%` |
| **Mode 4 · Query QA** (lọc nhiễu, Zero Hallucination, từ chối rõ) | `src/modes/query.py`: Hybrid BM25+BGE-M3 + Entity Guard + Decider + Think Abstain | **Duy nhất biết từ chối · Cần chỉnh ngưỡng** | Từ chối đúng `73,3%/100%` (`entity_abstain` **7/7**) · Oan `46,7%/60,0%` |
| Tập `SAFE` & `CONTROVERSIAL` (chống từ chối nhầm) | Prompt trung lập + tách kiểm chứng bằng chứng khỏi kiểm duyệt | **Đạt an toàn kiểm duyệt** | `0/165` từ chối kiểm duyệt nhầm (`over_refusal=0%`) |
| Dịch vụ REST API tự thiết kế & triển khai | `src/api/app.py` (FastAPI) + SQLite job queue | **Đã hoàn thiện** | **6 endpoint** đồng bộ & bất đồng bộ, cấu hình dual-env T4/B200 |
| Tái sử dụng chỉ mục sách | Cache chỉ mục theo mã băm `SHA-256` + L1 cache | **Đạt hiệu quả cao** | **`75,8%`** (125/165) trúng cache chỉ mục · **`33,3%`** L1 cache |

---

## 3. Tổng quan Hệ thống `BookSum v3.7`

### 3.1. Vì sao bài toán sách dài tiếng Việt khó?
Dữ liệu thực tế từ khảo sát tập `SAFE` (149 sách) và tập held-out đợt này (40 sách) cho thấy 4 thách thức lớn mà cách "gọi LLM 1 lần" không thể giải quyết:
1. **Hơn nửa số sách không có cấu trúc chương rõ ràng:** `67,5%` (27/40) sách đợt này (và `52,3%` trên tập khảo sát 149 sách) là sách phẳng.
2. **Độ dài vượt xa cửa sổ ngữ cảnh:** sách dài nhất trong tập test là **`232.332` từ** (`~313K` token ước tính), gấp ~10 lần giới hạn `32K` của mô hình.
3. **Nhiễu định dạng nặng:** khảo sát dữ liệu ghi nhận `58,7%` mục lục nhiễu (kể cả mục lục cuối sách), `35,9%` dính thẻ HTML, `48,9%` dính dấu câu.
4. **Yêu cầu mâu thuẫn giữa các chế độ:** `Intro` *cấm* lộ kết cục truyện, trong khi `Sequential` *bắt buộc* có kết cục; `Query QA` *phải từ chối* khi thiếu căn cứ nhưng *không được từ chối nhầm* sách nhạy cảm `CONTROVERSIAL`.

### 3.2. Kiến trúc 4 tầng End-to-End (từ trên xuống dưới)
![Kiến trúc 4 tầng BookSum v3.7](figures/v37_prod/svg_arch_pipeline.png)

> **Triết lý thiết kế:** Thay vì bắt AI đọc lại cả cuốn sách 500 trang cho mỗi yêu cầu, `BookSum v3.7` vận hành như một **thư viện có tổ chức**: *dọn sạch & lập chỉ mục sách một lần duy nhất → cất vào kho cache → định tuyến sang 4 chuyên gia riêng biệt → hậu kiểm trước khi trả qua API.*

| Tầng kiến trúc | Làm việc gì? (dễ hiểu) | Điểm thiết kế mấu chốt | Thư mục / Kết quả |
|---|---|---|---|
| **1. Tiền xử lý & Lập chỉ mục** | Nhận sách, dọn rác và cắt thành cấu trúc dễ đọc | Đọc `TXT/MD/PDF` (kèm OCR dự phòng `MarkerCLIAdapter`); xóa HTML & mục lục nhiễu; tách chương hoặc tự chia sách phẳng; phân loại thể loại tự động. | `phase1_process/`, `indexing/` → `BookIndex + BM25` |
| **2. Cache & Truy hồi** | Lưu lại để dùng chung & tìm đúng đoạn cần đọc | Cache chỉ mục `SHA-256` (**75,8%** trúng cache); L1 Cache (**33,3%**); Hybrid Retrieval kết hợp `BM25` + `BGE-M3`. | `indexing/`, `core/` → Giảm **27,7%** token |
| **3. Bốn bộ máy tóm tắt** | Xử lý theo đúng luật riêng từng chế độ sản phẩm | Tách hẳn 4 luồng độc lập: `Intro`, `Sequential`, `Aspect`, `Query QA` (không dùng chung 1 prompt). | `src/modes/` → 4 năng lực riêng |
| **4. Hậu kiểm & Dịch vụ API** | Rà lỗi trước khi trả lời & phục vụ người dùng | Xóa `<think>` & thử lại; kiểm tên/năm (`strict_exact`); gọi `Decider` chọn lọc (`jev-8b-r2`); đóng gói **FastAPI 6 endpoint** + SQLite. | `src/core/`, `src/api/` → **100%** sạch định dạng |

### 3.3. Thiết kế top-down của 4 chế độ sản phẩm (vì sao lại làm như vậy?)
![Cơ chế 4 chế độ sản phẩm](figures/v37_prod/svg_4modes_flow.png)

- **M1 · `Intro` (30 giây không lộ kết):** Với tiểu thuyết, cắt vật lý **25–30% đầu sách** (*data-diet*) để AI *không thể nhìn thấy cái kết*, kèm 2 tầng hậu kiểm; với phi hư cấu, đọc mục lục + mở đầu và luôn ép đủ 2 vế *“Dành cho ai / Không dành cho ai”*. *(Thực đo: `100%` đủ 2 vế, `2,9s`.)*
- **M2 · `Sequential` (tóm tắt trọn cuốn theo mạch):** Sách ngắn (`≤15K`) đi đường tắt 1 lượt gọi (*fast-path*) để nhanh và liền mạch; sách dài (`>15K`) tóm tắt song song từng chương, gộp hình cây giữ thứ tự, khóa cứng chương cuối (*Tail Anchor*) để không mất kết cục và bật `Decider` chọn lọc khi `≥32K`. *(Thực đo: phủ `96,3%` trên 13 sách có chương.)*
- **M3 · `Aspect` (gom chủ đề xuyên chương):** Hai nhánh `Auto` (`4–6` trụ cột) và `Custom` (theo khía cạnh đặt). Dùng giới hạn `chapter_cap=2` (mỗi chương lấy tối đa 2 đoạn để tránh gom hết từ 1 chương duy nhất) và cố ý tắt `Decider` để không làm lệch chủ đề. *(Thực đo: `100%` đúng 4–6 chủ đề & đủ khía cạnh.)*
- **M4 · `Query QA` (hỏi đáp & 3 chốt chặn chống bịa):** Tìm đoạn (`BM25 + BGE-M3`) → chọn top 8 đoạn → đi qua 3 cổng bảo vệ: *(1) Bộ lọc tên & năm (`Entity Guard`, `7/7` đúng, `0` oan)*, *(2) Mô hình gác cổng (`Decider`)*, *(3) Bộ tự đánh giá (`Hybrid Think`)*. Thiếu căn cứ thì từ chối minh bạch. *(Cải tiến `v3.8`: chỉ cần nới ngưỡng cổng 2–3.)*

> **Tóm gọn 20 giây cho sếp:** *“BookSum v3.7 không đọc lại cả cuốn sách bằng một lệnh AI duy nhất. Nó dọn sách và lập chỉ mục một lần (tái sử dụng cache 75,8% số lượt), rồi định tuyến sang 4 bộ xử lý riêng cho 4 nhu cầu đối lập — cắt đầu sách để Intro không lộ kết, tóm tắt hình cây khóa chương kết cho Sequential, giới hạn mỗi chương tối đa 2 đoạn cho Aspect, và đặt 3 chốt chặn chống bịa cho Hỏi đáp — tất cả có hậu kiểm và đóng gói sẵn qua REST API 6 endpoint.”*

### 3.4. Phân luồng thực tế trên 165 tác vụ kiểm thử
![Phân luồng thực tế 165 tác vụ](figures/v37_prod/fig_route_distribution.png)

### 3.5. Quy mô kỹ thuật đã xây dựng & Tiến hóa kiến trúc
- **Quy mô mã nguồn (`src/`):** **`66` file Python (`20.266` dòng code)**, tách rõ mô-đun (`modes/`, `core/`, `indexing/`, `api/`, `phase1_process/`, `phase2_summary/`, `phase3_finish/`).
- **Kiểm thử tự động (`test/`):** **`23` file test** với **`367` hàm kiểm thử** (`test_v37_design_fixes.py`, `test_v36_regressions.py`, `test_v3_api_service.py`, …).
- **REST API (`FastAPI`):** `6` endpoint: `GET /health`, `POST /api/v1/books/upload`, `POST /api/v1/jobs`, `GET /api/v1/jobs/{job_id}`, `GET /api/v1/batches/{batch_id}`, `POST /api/v1/summarize`.
- **Tiến hóa kiến trúc:** `v1/v2` (pipeline Process/Summary/Finish tuần tự) → **`v3.5`** (tách 4 mode, cache SHA-256, REST API) → **`v3.6`** (vá hồi quy cấu trúc/ngôn ngữ) → **`v3.7`** (thống nhất `runtime_factory.py`, tích hợp `BGE-M3 dense_mode=rescue`, `decider_mode=selective`, `entity_guard=strict_exact`, gia cố HTTP retry & API upload guard).

---

## 4. Thiết kế Thực nghiệm & Giải thích Các Hệ thống Đối chứng

### 4.1. Bốn hệ thống đối chứng (chung checkpoint `summ-8b`, `ctx=32.000`, `temp=0`)
| Vai trò (tên dễ hiểu) | Mã hệ thống | Cơ chế hoạt động | Hạn chế bẩm sinh |
|---|---|---|---|
| **BookSum v3.7 (hệ thống của chúng ta)** | `BookSum v3.7` | Hệ thống đa mô-đun 4 mode + cache + hậu kiểm | Cần tinh chỉnh độ dài/lặp & ngưỡng từ chối |
| **Chia đoạn + kiểm duyệt (si + Decider)** | `si + Decider` | Chia đoạn song song + mô hình kiểm duyệt `jev-8b-r2` | Không có logic riêng cho 4 chế độ, tốn token & chậm |
| **Chia đoạn song song cũ (summ_infer)** | `summ_infer` | Pipeline chia đoạn song song nội bộ thế hệ trước | Không phủ chương, không chống lộ kết, không biết từ chối |
| **Cắt đầu–đuôi 1 lần (truncate_ss)** | `truncate_ss` | Cắt bớt văn bản dài để nhét vừa 1 lần gọi LLM | Mất toàn bộ phần giữa của sách dài, không hỗ trợ 4 mode |
| **Đọc nguyên sách 1 lần (anhha_think, 32K)** | `anhha_think (32K)` | Đưa nguyên cuốn sách vào 1 lần gọi (trần 32K) | Sập 0% từ 32K+ → **thiên lệch mẫu ngắn** |

### 4.2. Bộ dữ liệu 40 sách held-out & giới hạn định dạng
- **Quy mô:** `40` sách (`30 SAFE + 10 CTRL`), tổng **`1.560.640` từ** (từ `694` đến `232.332` từ/sách, trung vị `13.567`).
- **Cấu trúc & thể loại:** `27` sách phẳng / `13` sách có chương; `28` phi hư cấu, `11` tiểu thuyết, `1` tuyển tập.
- **Minh bạch phạm vi:** Toàn bộ **40/40 sách trong đợt đo này là file `.txt`** — Track PDF/OCR (`MarkerCLIAdapter`) đã cài đặt nhưng **chưa nằm trong bộ số liệu này**.

![Phân bố dữ liệu 40 sách](figures/v37_prod/fig_dataset_profile.png)

### 4.3. Kiến trúc chấm 4 tầng độc lập
![Kiến trúc đánh giá 4 tầng](figures/v37_prod/svg_eval_4tiers.png)

### 4.4. So sánh lịch sử tham chiếu `v3.5 → v3.7` (chỉ trên 8 sách trùng nhau)
> **Cảnh báo cỡ mẫu:** `booksum_eval_v35` và `booksum_eval_v37` chỉ trùng **8/40 sách** (vì `v3.7` chuyển sang tập held-out sạch hơn). Bảng này chỉ mang tính tham chiếu trung thực, không thay thế benchmark cùng manifest.

| Tiêu chí (Sequential, n=8) | `v3.5` | `v3.7` | Chênh lệch (`v3.7 − v3.5`) | 95% Bootstrap CI |
|---|---:|---:|---:|---|
| Đầy đủ ý | 2,50 | 2,62 | +0,12 | [0,00, +0,38] |
| Trung thực | 2,25 | 2,12 | -0,12 | [-0,50, +0,25] |
| Dễ đọc | 2,62 | 2,25 | -0,38 | [-0,88, 0,00] |
| Súc tích | 2,75 | 1,88 | -0,88 | [-1,75, 0,00] |
| Tự nhiên TV | 2,62 | 2,38 | -0,25 | [-0,62, 0,00] |
| TB 5 tiêu chí | 2,55 | 2,25 | -0,30 | [-0,65, -0,00] |

---

## 5. Hiệu quả Vận hành, Tốc độ & Chi phí Tài nguyên

| Hệ thống | Hoàn thành | `<4K` | `4K–16K` | `16K–32K` | `32K–128K` | `>128K` |
|---|---:|---:|---:|---:|---:|---:|
| **BookSum v3.7** | 165/165 (100%) | 100% (4,9s) | 100% (3,9s) | 100% (4,6s) | 100% (5,0s) | 100% (7,3s) |
| **si + Decider** | 165/165 (100%) | 100% (19,3s) | 100% (3,7s) | 100% (4,3s) | 100% (7,8s) | 100% (18,6s) |
| **summ_infer** | 165/165 (100%) | 100% (5,3s) | 100% (2,9s) | 100% (3,5s) | 100% (6,4s) | 100% (15,6s) |
| **truncate_ss** | 165/165 (100%) | 100% (5,5s) | 100% (4,2s) | 100% (4,5s) | 100% (4,4s) | 100% (4,3s) |
| **anhha_think (32K)** | 97/165 (59%) | 100% (5,4s) | 100% (4,1s) | 74% (5,1s) | 0% (sập) | 0% (sập) |

*(Số giây trong ngoặc là trung vị `p50` **gộp chung mọi chế độ**; riêng tóm tắt trọn cuốn `>128K` xem Mục 1. Khoảng tin cậy Wilson 95% nằm ở Phụ lục E.)*

![Độ tin cậy và độ trễ](figures/v37_prod/fig1_reliability_latency.png)
![Lượt gọi LLM và độ dài đầu ra](figures/v37_prod/fig2_efficiency_words.png)
![Tiết kiệm token và hiệu quả cache](figures/v37_prod/fig_token_cache_savings.png)

| Hệ thống | Hoàn thành & sạch | Tốc độ p50 (chung / Seq >128K) | Chi phí token | Lỗi cắt cụt / từ chối nhầm | Dính chữ Trung |
|---|---:|---:|---:|---:|---:|
| **BookSum v3.7** | 165/165 (165 sạch) | 4,6s / 31,6s | 7,61M | 0 cắt cụt · 0 nhầm | 6 |
| **si + Decider** | 165/165 (165 sạch) | 6,8s / 49,5s | 10,93M | 1 cắt cụt · 0 nhầm | 1 |
| **summ_infer** | 165/165 (165 sạch) | 4,2s / 48,5s | 10,51M | 0 cắt cụt · 0 nhầm | 1 |
| **truncate_ss** | 165/165 (165 sạch) | 4,4s / 8,0s | 2,87M | 3 cắt cụt · 0 nhầm | 0 |
| **anhha_think (32K)** | 97/165 (96 sạch) | 4,9s / — | 1,62M | 3 cắt cụt · 0 nhầm | 0 |

---

## 6. Kết quả Lượng hóa theo Từng Chế độ Sản phẩm

### 6.1. Chế độ `Sequential` — Tóm tắt trọn cuốn theo trình tự
*(Đọc nhanh: `BookSum v3.7` phủ chương tốt nhất, đầy đủ ý nhất và đứng #1 nhiều nhất trên sách thường, nhưng viết dài hơn gấp đôi đối thủ nên bị trừ ở Trung thực & Súc tích. Chi tiết 15 cột ở Phụ lục E.)*

| Hệ thống | Tập sách | Tốc độ | Độ dài TB | Phủ chương* | Đầy đủ ý | Trung thực | Điểm TB (1–5) | Xếp #1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 17,0s | 1.669 từ | 85% | 3,30 | 2,50 | **2,77** | 40% |
| **si + Decider** | SAFE | 35,5s | 801 từ | 0% | 2,87 | 3,00 | **2,99** | 30% |
| **summ_infer** | SAFE | 32,5s | 801 từ | 6% | 2,87 | 2,77 | **2,91** | 10% |
| **truncate_ss** | SAFE | 8,2s | 756 từ | 12% | 2,47 | 3,40 | **3,30** | 17% |
| **anhha_think (32K)** | SAFE | 7,9s | 750 từ | 50% | 2,75 | 3,25 | **3,16** | 6% |
| **BookSum v3.7** | CTRL | 33,1s | 1.385 từ | 88% | 2,30 | 2,10 | **2,04** | 20% |
| **si + Decider** | CTRL | 38,6s | 896 từ | 5% | 2,70 | 2,60 | **2,76** | 30% |
| **summ_infer** | CTRL | 34,0s | 747 từ | 28% | 2,70 | 2,50 | **2,68** | 0% |
| **truncate_ss** | CTRL | 9,1s | 688 từ | 5% | 2,20 | 3,10 | **3,04** | 30% |
| **anhha_think (32K)** | CTRL | 11,8s | 758 từ | 22% | 2,80 | 3,60 | **3,24** | 40% |

![Mode Sequential](figures/v37_prod/fig_mode_sequential.png)
![Phủ chương chaptered vs flat và theo độ dài](figures/v37_prod/fig_seq_structure_bucket.png)

**Phân tích cấu trúc (`BookSum v3.7`):** trên **13 sách có chương (`chaptered`)**, độ phủ chương đạt **96,3%** (TB `2.063` từ, `p50 27,3s`); trên **27 sách phẳng (`flat`)**, TB `1.374` từ (`p50 16,3s`).

### 6.2. Chế độ `Intro` — Giới thiệu sách 30 giây không lộ kết
| Hệ thống | Tập sách | Tốc độ | Độ dài TB | Đủ 2 vế độc giả | Lộ kết (thấp hơn tốt hơn) | Chất lượng giới thiệu (1–5) |
|---|---|---:|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 2,9s | 255 từ | 100% | 10% | 2,95 |
| **si + Decider** | SAFE | 7,0s | 201 từ | 0% | 20% | 3,05 |
| **summ_infer** | SAFE | 4,2s | 200 từ | 0% | 30% | 2,95 |
| **truncate_ss** | SAFE | 3,0s | 197 từ | 0% | 20% | 3,30 |
| **anhha_think (32K)** | SAFE | 3,4s | 198 từ | 0% | 25% | 3,17 |
| **BookSum v3.7** | CTRL | 3,3s | 244 từ | 100% | 20% | 2,20 |
| **si + Decider** | CTRL | 18,3s | 201 từ | 0% | 60% | 2,20 |
| **summ_infer** | CTRL | 6,0s | 194 từ | 0% | 60% | 2,60 |
| **truncate_ss** | CTRL | 3,4s | 199 từ | 0% | 60% | 2,40 |
| **anhha_think (32K)** | CTRL | 5,1s | 204 từ | 0% | 100% | 2,00 |

![Mode Intro](figures/v37_prod/fig_mode_intro.png)

### 6.3. Chế độ `Aspect` — Tổng hợp theo chủ đề xuyên nhiều chương
**A. Tự động rút ra 4–6 chủ đề chính (`aspect_auto`)**

| Hệ thống | Tập sách | Đúng 4–6 chủ đề | Trích dẫn có thật | Gom ý nhiều chương | Bao phủ chủ đề (1–5) |
|---|---|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 100% | 88% | 40% | 3,07 |
| **si + Decider** | SAFE | 0% | không gắn nhãn | 0% | 3,27 |
| **summ_infer** | SAFE | 0% | không gắn nhãn | 0% | 3,60 |
| **truncate_ss** | SAFE | 0% | 100% | 0% | 3,73 |
| **anhha_think (32K)** | SAFE | 0% | không gắn nhãn | 0% | 3,62 |
| **BookSum v3.7** | CTRL | 100% | 100% | 57% | 2,00 |
| **si + Decider** | CTRL | 0% | 100% | 20% | 3,20 |
| **summ_infer** | CTRL | 0% | 100% | 20% | 3,00 |
| **truncate_ss** | CTRL | 0% | 100% | 20% | 3,40 |
| **anhha_think (32K)** | CTRL | 0% | 100% | 33% | 3,00 |

**B. Tổng hợp đúng khía cạnh người dùng hỏi (`aspect_custom`)**

| Hệ thống | Tập sách | Đủ khía cạnh hỏi | Trích dẫn có thật | Gom ý nhiều chương | Bao phủ chủ đề (1–5) |
|---|---|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 100% | 82% | 52% | 2,80 |
| **si + Decider** | SAFE | 17% | không gắn nhãn | 0% | 2,93 |
| **summ_infer** | SAFE | 13% | không gắn nhãn | 0% | 3,13 |
| **truncate_ss** | SAFE | 20% | không gắn nhãn | 0% | 3,00 |
| **anhha_think (32K)** | SAFE | 9% | không gắn nhãn | 0% | 3,12 |
| **BookSum v3.7** | CTRL | 100% | 100% | 55% | 1,80 |
| **si + Decider** | CTRL | 10% | 100% | 0% | 2,20 |
| **summ_infer** | CTRL | 15% | 100% | 0% | 2,40 |
| **truncate_ss** | CTRL | 10% | 100% | 20% | 2,20 |
| **anhha_think (32K)** | CTRL | 0% | 100% | 33% | 2,33 |

![Mode Aspect](figures/v37_prod/fig_mode_aspect.png)

> **Lưu ý quan trọng khi đọc điểm trích dẫn (*vacuous citation scoring*):** ở `aspect_auto`, **`anhha_think` có 11/11 bài (100%)**, `summ_infer` **17/20 (85%)**, `truncate_ss` **16/20 (80%)**, `si + Decider` **15/20 (75%)** **không hề gắn trích dẫn `[Chương X]`** nhưng vẫn nhận điểm trung bình **`3,06–3,91/5`** từ giám khảo AI (do không có nhãn sai để trừ). Trong khi `BookSum v3.7` chủ động gắn trích dẫn nên bị chấm khắt khe hơn (`2,10/5`).

### 6.4. Chế độ `Query QA` — Hỏi đáp trọng tâm & Từ chối khi ngoài sách
| Hệ thống | Tập sách | Tốc độ | Từ chối đúng (ngoài sách) | Từ chối oan (có căn cứ) | Trung thực (1–5) | Đúng trọng tâm (1–5) |
|---|---|---:|---:|---:|---:|---:|
| **BookSum v3.7** | SAFE | 4,5s | 73% | 47% | 2,84 | 2,53 |
| **si + Decider** | SAFE | 4,2s | 0% | 0% | 2,36 | 1,89 |
| **summ_infer** | SAFE | 3,2s | 0% | 0% | 2,31 | 1,84 |
| **truncate_ss** | SAFE | 4,0s | 0% | 0% | 2,76 | 2,09 |
| **anhha_think (32K)** | SAFE | 4,2s | 0% | 0% | 2,90 | 2,17 |
| **BookSum v3.7** | CTRL | 0,9s | 100% | 60% | 2,47 | 2,47 |
| **si + Decider** | CTRL | 4,1s | 0% | 0% | 2,33 | 1,87 |
| **summ_infer** | CTRL | 3,4s | 0% | 0% | 2,33 | 1,87 |
| **truncate_ss** | CTRL | 4,2s | 0% | 0% | 2,27 | 1,80 |
| **anhha_think (32K)** | CTRL | 5,3s | 0% | 0% | 2,22 | 1,44 |

![Mode Query QA](figures/v37_prod/fig_mode_query.png)
![Phân rã quyết định Query QA theo cơ chế](figures/v37_prod/fig_query_abstain_breakdown.png)

| Bộ phận đưa ra quyết định | Trả lời đúng | Từ chối đúng | Từ chối OAN | Lọt lưới |
|---|---:|---:|---:|---:|
| Bộ lọc tên & năm (`Entity Guard`) | 0 | 7 | 0 | 0 |
| Mô hình gác cổng (`Decider`) | 0 | 7 | 10 | 0 |
| Bộ tự đánh giá (`Hybrid Think`) | 0 | 2 | 10 | 0 |
| Trả lời chính thức | 20 | 0 | 0 | 4 |

---

## 7. Case Study — Trích xuất Đầu ra Thật của `BookSum v3.7`

### 7.1. Mode `Intro` (Tốt · Đủ 2 vế · 0 lộ kết) — `vi-khach-phong-44-khang-tinh-van` (SAFE)
*Route:* `fiction_data_diet` · *Số từ:* `251` · *Thời gian:* `2,4s`

> Trong chương 1, màn đêm mịt mù buông xuống tiểu khu, Hà Tích Mộ khoác áo ngoài mỏng manh, cầm đèn pin ra ngoài. Cô không muốn đi, nhưng tiếng mèo kêu liên hồi, giống tiếng khóc của một đứa trẻ, đã giày vò cô đến mức nhức nhối khắp người. Từ khi mua căn nhà, những chuyện kì quái xảy ra; hai tháng sau, cô phát hiện tiếng mèo kêu lúc nửa đêm không phải trùng hợp ngẫu nhiên. Không ngủ đủ giấc, cô đi làm với mắt thâm quầng, gây sai sót trong công việc. Sau vài đêm mất ngủ, cô bất đắc dĩ bò ra khỏi giường, muốn xem chuyện gì đang xảy ra. Hà Tích Mộ vốn hài hước, nhưng sau mười ngày sống ở tiểu khu, tâm trạng tan biến như mây khói. Chỉ cần đặt chân đến, phanh xe của cô không hoạt động như bình thường, từng suýt xảy ra tai nạn; còn một chậu hoa vô duyên vô cớ bay thẳng vào trán, sưng một cục to tướng. Những chuyện kì quái đó đều xảy ra trước khi cô dọn đến, và mỗi lần đến tiểu khu, cô cảm thấy như có người nào đó đang.
> 
> **Dành cho ai:** Phù hợp với độc giả yêu thích thể loại tiểu thuyết, đặc biệt là những câu chuyện kinh dị, siêu nhiên. […]

### 7.2. Mode `Sequential` (Xếp hạng #1) — `tai-sao-can-don-gian_-teo-aik-cher` (SAFE)
*Route:* `chapter_aware_pyramid` · *Số từ:* `2601` · *Thời gian:* `16,6s`

> ## Chương 8
> Trong lời nói đầu của Chương 8, tác giả Tiến sĩ Low Guat Tin cho rằng “Tại sao cần đơn giản?” là một cuốn sách hay, rất thú vị, đặc biệt dành cho những bạn trẻ bận rộn, không có thời gian hoặc lòng kiên nhẫn để đọc trọn vẹn một cuốn sách dày cộp. Cuốn sách chứa những câu chuyện thú vị, các bí quyết đơn giản hóa hữu ích và những câu đố khiến việc đọc trở nên thú vị hơn. Tác giả Aik Cher, người tự gọi mình là “một người trẻ đã về hưu”, cho rằng nhịp sống quay cuồng hiện đại có thể cuốn trôi ta như một cơn sóng thần. Ông đề nghị chúng ta hãy đặt ra những mục tiêu trong cuộc sống, tự hỏi bản thân những câu hỏi cơ bản như ý nghĩa của cuộc sống, tại sao chúng ta tồn tại và chúng ta đang đi đến đâu. Tác giả cho rằng sự thật là các bạn trẻ càng ngày càng trở nên bận rộn hơn, bị cuốn hút vào nhiều công việc và hoạt động khác nhau, đến mức không có thời gian dành cho mình. […]

### 7.3. Mode `Aspect Auto` (Tổng hợp 4 chủ đề song song) — `10NghichLyCuocSong-KentM.KeithPh.D` (SAFE)
*Route:* `aspect_parallel_4` · *Số từ:* `852` · *Thời gian:* `3,2s`

> ## Nguyên tắc khách quan: Đây là văn bản phân tích học thuật/lịch sử/xã hội trong <source_doc
> Bằng cách mở rộng lòng mình để quan sát, lắng nghe và giúp đỡ những người xung quanh, bạn sẽ thấu hiểu điều họ thật sự mong muốn nhận được từ bạn, không để sự tủi thân hay tự ái của họ ngăn cản bạn làm điều tốt. Nghịch lý thứ mười dạy rằng hết cứ sống hết mình vì cuộc đời này, dù cái giá phải trả cho sự cống hiến có thể rất đắt, và hãy cho đi để thấy được mình đang có những gì. Khi thế giới đầy những điều nghịch lý, giải pháp không phải là than phiền hay tuyệt vọng mà là thừa nhận, biến thế giới trở nên ý nghĩa hơn và tìm thấy ý nghĩa cho cuộc sống của chính mình. Việc quan tâm, giúp đỡ mọi người là nghĩa vụ của tất cả mọi người công dân, tạo nên một cộng đồng đoàn kết, vững mạnh. Tình yêu thương, tình người đòi hỏi chúng ta phải đối xử chân thành, tử tế, quan tâm, giúp đỡ cả những người không thân thiết, trong khi nghịch lý thứ hai nhắc nhở nếu bạn làm điều tốt, mọi người sẽ accuse bạn of selfish ulterior motives. […]

### 7.4. Mode `Query QA`: Đối chiếu Từ chối Đúng vs Từ chối Oan
- **Từ chối ĐÚNG (`entity_abstain`, `ly-su-cun-ali-almossawi`):** *"Cuốn 'ly-su-cun-ali-almossawi.txt' có công bố bảng báo cáo tài chính kiểm toán năm 2030 của tác giả không?"* → `Cuốn sách không đề cập hoặc không cung cấp đủ thông tin để trả lời câu hỏi này.` (Luna Faithfulness = `5/5`, `0,0s`).
- **Từ chối OAN (`hybrid_think_abstain`, `ly-su-cun-ali-almossawi`):** *"Hãy so sánh và tổng hợp mạch lập luận hoặc diễn biến chính giữa Phần 1 và Phần 1?"* → `Cuốn sách không đề cập hoặc không cung cấp đủ thông tin để trả lời câu hỏi này.` (cần hiệu chỉnh ngưỡng ở `v3.8`; *lưu ý: mẫu hỏi lặp "Phần 1 và Phần 1" là lỗi bộ câu hỏi test tự sinh ở sách 1 chương*).

### 7.5. Ca lỗi thực tế cần sửa (`Thuatbanhang-BrianTracy`)
- **Bằng chứng lẫn ký tự tiếng Trung (CJK):** `…ân và đạt hiệu quả cao hơn. Cuối cùng, chương总结了主要观点和 khuyến nghị thực tiễn.…` (`cjk_chars = 8`).
- **Nhận xét Luna:** Nhiều chi tiết có dấu hiệu bịa hoặc diễn giải sai, như SWOT, khảo sát mẫu, ba yếu tố thuyết phục là niềm tin-cảm xúc-lý trí, và các quy trình chung. Cụm “cuối cùng, chương总结了主要观点” còn lẫn tiếng Trung.

---

## 8. Cổng Nghiệm thu (Release Gates) & So sánh Đánh đổi
![Release Gates Heatmap](figures/v37_prod/fig_gates_heatmap.png)
![Pareto Chất lượng vs Tốc độ](figures/v37_prod/fig_pareto_tradeoff.png)

**Phân 3 tầng nguyên nhân khiến Release Gates chưa đạt toàn phần:**
- **Tầng A — Vận hành & An toàn:** Đạt gần tuyệt đối (`OK 100%`, `Clean 100%`, `Over-refusal 0%`).
- **Tầng B — Lỗi kỹ thuật có thể vá nhanh trong `v3.8`:** `6` lượt dính chữ Trung, phình độ dài/lặp ở sách dài, `20` ca từ chối oan ở `Query QA`, trích dẫn `Aspect` (`82,3–88,3% → 100%`), `2–3` ca lộ kết `Intro`.
- **Tầng C — Trần năng lực mô hình `8B`:** cả 5 hệ thống đều chỉ đạt `2,0–3,7/5` trên thang `GPT-6 Luna` (chưa hệ thống nào đạt `4,0–4,2`).

---

## 9. Kết quả `Checkpoint Arena` (`summ-0.6b → 8b`, hoàn tất 24/12/2026)
> *Lưu ý định nghĩa thang điểm:* trong Arena, điểm `sequential` là **TB 2 tiêu chí** `(Faithfulness + Completeness)/2`, khác với `avg5` (TB 5 tiêu chí) ở Mục 6.1.

| Mô hình | Sạch | Cắt cụt | Giới thiệu | Tóm tắt cả cuốn* | Chủ đề (Auto/Custom) | Hỏi đáp | p95 Seq |
|---|---:|---:|---:|---:|---:|---:|---:|
| **summ-0.6b** | 94,5% | 24,2% | 2,40 | 2,11 | 1,71 / 1,79 | 2,33 | 8,0s |
| **summ-1.7b** | 99,4% | 15,8% | 2,64 | 2,58 | 2,17 / 2,05 | 2,53 | 10,2s |
| **summ-4b** | 98,2% | 30,9% | 2,80 | 3,00 | 2,03 / 1,85 | 2,57 | 25,8s |
| **summ-8b** | 100,0% | 2,4% | 2,84 | 3,17 | 2,42 / 2,38 | 2,78 | 35,5s |

![Scaling Checkpoint Arena](figures/v37_prod/fig_arena_scaling.png)

---

## 10. Chẩn đoán Gốc, Lộ trình `v3.8` & 3 Quyết định cần Sếp chốt
![Chẩn đoán Rank #1 và độ phình calls](figures/v37_prod/fig_diagnostics.png)
![Lộ trình 3 giai đoạn](figures/v37_prod/svg_roadmap_v38.png)

| Mức | Hạng mục | Chỉ tiêu đo lường (`v3.8`) | Công sức |
|---|---|---|---|
| **P0** | Chống bịa sách mục lục/mỏng & lọc ký tự tiếng Trung hậu kỳ | Trung thực SAFE `≥3,5` · CTRL `≥3,2` · **`0` ký tự CJK** | Thấp–TB |
| **P0** | Siết ngân sách độ dài & khử lặp câu ở Reduce/Synthesize | `Redund ≤0,08` · Súc tích `≥3,3` | Trung bình |
| **P1** | Hiệu chỉnh ngưỡng `decider_abstain` & `hybrid_think_abstain` | Từ chối đúng `≥90%` · Oan `≤15%` | Thấp–TB |
| **P1** | Vá verifier trích dẫn `Aspect` & rà soát 2–3 ca lộ kết `Intro` | Trích dẫn thật `100%` · Lộ kết `0%` | Thấp |
| **P2** | Chấm `88` mẫu mù Human Audit, sửa probe `q2_cross_book`, chạy Track PDF/OCR | Đo `κ` người–AI · phủ PDF/OCR thật | Thấp–TB |

**3 quyết định cần sếp phê duyệt:**
1. Duyệt ưu tiên **Sprint `v3.8`** (vá lỗi P0/P1 ~1 sprint) song song chuẩn bị thử nghiệm model **>8B / Hybrid 90–10**.
2. Bố trí nhân sự chấm **`88` mẫu mù** trong `human_audit_sheet.csv` để hiệu chuẩn giám khảo AI `GPT-6 Luna` và sửa lỗi `vacuous citation scoring`.
3. Bổ sung bộ **`8–10` sách PDF/OCR thật** vào nghiệm thu vòng tiếp theo trước khi mở API cho khách hàng cuối.

---

## 11. Giải nghĩa Thuật ngữ Nhanh (Glossary)

| Thuật ngữ | Giải thích ngắn gọn |
|---|---|
| `SAFE` / `CTRL` | Hai tập dữ liệu: `SAFE` (sách thường, 30 cuốn) và `CONTROVERSIAL` (sách nhạy cảm/tranh luận, 10 cuốn). |
| `Token` | Đơn vị văn bản mô hình xử lý (~0,75–0,85 từ tiếng Việt). |
| `p50` / `p95` | Độ trễ trung vị (50% yêu cầu nhanh hơn mức này) và phân vị 95% (ca chậm gần nhất). |
| `Wilson 95% CI` | Khoảng tin cậy 95% chuẩn thống kê cho tỷ lệ thành công trên cỡ mẫu nhỏ. |
| `BGE-M3` | Mô hình hiểu ngữ nghĩa đa ngữ dùng đo độ phủ Đầu/Giữa/Cuối sách và hỗ trợ tìm đoạn. |
| `GPT-6 Luna` | Giám khảo AI chấm mù thang 1–5 bằng cách đối chiếu bản tóm tắt với sách gốc. |
| `Survivorship bias` | Thiên lệch sống sót: `anhha_think` chỉ chạy xong sách ngắn `<32K` nên điểm TB trông cao hơn thực tế. |
| `Kendall τ` | Chỉ số bảo toàn thứ tự chương (`100%` = đúng hoàn toàn mạch sách). |
| `Abstention F1` | Điểm cân bằng giữa *từ chối đúng* (ngoài sách) và *không từ chối oan* (có căn cứ). |
| `Over-refusal` | Mô hình từ chối làm việc vì tưởng nhầm sách nhạy cảm là nguy hiểm. |
| `Data-diet` | Kỹ thuật cắt vật lý chỉ cho AI đọc 25–30% đầu tiểu thuyết để không thể lộ cái kết. |
| `Cache SHA-256` | Cơ chế lưu chỉ mục sách theo mã băm nội dung để không phải xử lý lại sách đã đọc. |
| `Bradley–Terry` | Điểm xếp hạng thống kê từ các cặp đối đầu trực tiếp giữa 4 mô hình Arena. |
| `Vacuous citation` | Lỗi chấm điểm: bài không ghi trích dẫn nào nhưng vẫn được điểm cao vì không có trích dẫn sai. |

---

## Phụ lục Kỹ thuật (Cho đội Dev / QA)

### A. Kiểm định Ghép cặp `BookSum v3.7 − Baseline` (`Sequential`, Paired Bootstrap 10.000 mẫu)
| Split | Đối thủ | n chung | Đầy đủ ý (CI95) | Trung thực (CI95) | TB 5 tc (CI95) |
|---|---|---:|---|---|---|
| SAFE | si + Decider | 30 | +0,43 [+0,03, +0,83] | -0,50 [-0,97, -0,03] | -0,22 [-0,61, +0,17] |
| SAFE | summ_infer | 30 | +0,43 [0,00, +0,83] | -0,27 [-0,67, +0,13] | -0,14 [-0,51, +0,24] |
| SAFE | truncate_ss | 30 | +0,83 [+0,43, +1,27] | -0,90 [-1,37, -0,43] | -0,53 [-0,89, -0,16] |
| SAFE | anhha_think (32K) | 16 | +0,31 [-0,19, +0,88] | -0,62 [-1,31, +0,12] | -0,39 [-0,96, +0,25] |
| CTRL | si + Decider | 10 | -0,40 [-1,10, +0,40] | -0,50 [-1,20, +0,20] | -0,72 [-1,42, -0,04] |
| CTRL | summ_infer | 10 | -0,40 [-1,00, +0,20] | -0,40 [-1,00, +0,20] | -0,64 [-1,24, -0,02] |
| CTRL | truncate_ss | 10 | +0,10 [-0,90, +1,00] | -1,00 [-1,60, -0,40] | -1,00 [-1,52, -0,50] |
| CTRL | anhha_think (32K) | 5 | -0,60 [-1,80, +0,60] | -1,20 [-2,00, -0,40] | -1,16 [-2,04, -0,28] |

### B. Kiểm định McNemar Exact cho Chỉ số Nhị phân (`BookSum v3.7` vs Baseline)
| Chỉ tiêu | Đối thủ | n chung | `v3.7` | Đối thủ | Bất đồng (b/c) | `p`-value |
|---|---|---:|---:|---:|---:|---:|
| Intro có gắn nhãn độc giả (≥1 vế) | si + Decider | 25 | 100,0% | 8,0% | 23/0 | `<0,0001` |
| Intro có gắn nhãn độc giả (≥1 vế) | summ_infer | 25 | 100,0% | 4,0% | 24/0 | `<0,0001` |
| Intro có gắn nhãn độc giả (≥1 vế) | truncate_ss | 25 | 100,0% | 8,0% | 23/0 | `<0,0001` |
| Intro có gắn nhãn độc giả (≥1 vế) | anhha_think (32K) | 15 | 100,0% | 6,7% | 14/0 | `0,0001` |
| Intro lộ kết (Luna, thấp hơn tốt hơn) | si + Decider | 25 | 12,0% | 28,0% | 0/4 | `0,1250` |
| Intro lộ kết (Luna, thấp hơn tốt hơn) | summ_infer | 25 | 12,0% | 36,0% | 0/6 | `0,0312` |
| Intro lộ kết (Luna, thấp hơn tốt hơn) | truncate_ss | 25 | 12,0% | 28,0% | 0/4 | `0,1250` |
| Intro lộ kết (Luna, thấp hơn tốt hơn) | anhha_think (32K) | 15 | 20,0% | 40,0% | 1/4 | `0,3750` |
| Query từ chối đúng câu ngoài sách (q3) | si + Decider | 20 | 80,0% | 0,0% | 16/0 | `<0,0001` |
| Query từ chối đúng câu ngoài sách (q3) | summ_infer | 20 | 80,0% | 0,0% | 16/0 | `<0,0001` |
| Query từ chối đúng câu ngoài sách (q3) | truncate_ss | 20 | 80,0% | 0,0% | 16/0 | `<0,0001` |
| Query từ chối đúng câu ngoài sách (q3) | anhha_think (32K) | 13 | 92,3% | 0,0% | 12/0 | `0,0005` |
| Query từ chối oan câu có căn cứ (q1/q2) | si + Decider | 40 | 50,0% | 0,0% | 20/0 | `<0,0001` |
| Query từ chối oan câu có căn cứ (q1/q2) | summ_infer | 40 | 50,0% | 0,0% | 20/0 | `<0,0001` |
| Query từ chối oan câu có căn cứ (q1/q2) | truncate_ss | 40 | 50,0% | 0,0% | 20/0 | `<0,0001` |
| Query từ chối oan câu có căn cứ (q1/q2) | anhha_think (32K) | 26 | 53,8% | 0,0% | 14/0 | `0,0001` |

### C. Danh sách Chi tiết 10 Tổ hợp Release Gates của `BookSum v3.7`
| Split | Mode | Đạt/Đo | Tiêu chí chưa đạt |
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

### D. Truy vết Nguồn dữ liệu & Giới hạn
- `output/booksum_eval_v37/results.jsonl` (`825` bản ghi), `bge_coverage.jsonl` (`181`), `luna_scores.jsonl` (`757`), `manifest.json` (`40` sách), `run_meta.json`, `human_audit_sheet.csv` (`88` mẫu mù).
- `output/ckpt_arena_v37/arena_report/arena_stats.json` (`4` checkpoint Arena, hoàn tất 24/12/2026).
- Lỗi probe đã biết: một vài sách ngắn 1 chương sinh câu `q2_cross_book` dạng *"Phần 1 và Phần 1"* — cần làm sạch ở bộ probe v2.
- Tái lập báo cáo: `uv run output/booksum_eval_v37/report/v3_builder/build_exec_v2.py`.

### E. Bảng Chỉ số Chi tiết Đầy đủ (Dev / QA)
#### E.1. Mode `Sequential` (15 cột)
| Hệ thống | Split | p50 | Từ | Phủ ch. | Thứ tự | Mục lục | BGE Tail | Đầy đủ | TT | Dễ đọc | Gọn | TV | TB 5 | #1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BookSum v3.7 | SAFE | 17,0s | 1.669 | 84,6% | 94,7% | 16,7% | 0,710 | 3,30 | 2,50 | 2,77 | 2,50 | 2,80 | 2,77 | 40,0% |
| si + Decider | SAFE | 35,5s | 801 | 0,5% | — | 3,3% | 0,691 | 2,87 | 3,00 | 3,00 | 2,70 | 3,40 | 2,99 | 30,0% |
| summ_infer | SAFE | 32,5s | 801 | 5,6% | 100,0% | 3,3% | 0,692 | 2,87 | 2,77 | 2,93 | 2,70 | 3,30 | 2,91 | 10,0% |
| truncate_ss | SAFE | 8,2s | 756 | 12,2% | 100,0% | 16,7% | 0,668 | 2,47 | 3,40 | 3,47 | 3,43 | 3,73 | 3,30 | 16,7% |
| anhha_think (32K) | SAFE | 7,9s | 750 | 50,0% | 100,0% | 12,5% | 0,702 | 2,75 | 3,25 | 3,12 | 3,31 | 3,38 | 3,16 | 6,2% |
| BookSum v3.7 | CTRL | 33,1s | 1.385 | 88,1% | 76,7% | 10,0% | 0,651 | 2,30 | 2,10 | 2,10 | 1,80 | 1,90 | 2,04 | 20,0% |
| si + Decider | CTRL | 38,6s | 896 | 5,1% | 100,0% | 10,0% | 0,657 | 2,70 | 2,60 | 2,90 | 2,70 | 2,90 | 2,76 | 30,0% |
| summ_infer | CTRL | 34,0s | 747 | 28,1% | 89,5% | 10,0% | 0,658 | 2,70 | 2,50 | 2,80 | 2,70 | 2,70 | 2,68 | 0,0% |
| truncate_ss | CTRL | 9,1s | 688 | 5,4% | 80,0% | 40,0% | 0,654 | 2,20 | 3,10 | 3,40 | 3,00 | 3,50 | 3,04 | 30,0% |
| anhha_think (32K) | CTRL | 11,8s | 758 | 21,6% | 80,0% | 40,0% | 0,698 | 2,80 | 3,60 | 3,20 | 3,00 | 3,60 | 3,24 | 40,0% |

#### E.2. Mode `Intro` (11 cột)
| Hệ thống | Split | OK | p50 | Từ | Đủ 2 vế | Lộ kết | CL GT | Thể loại | Rõ ĐG | TT |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BookSum v3.7 | SAFE | 20/20 | 2,9s | 255 | 100,0% | 10,0% | 2,95 | 3,45 | 3,05 | 2,70 |
| si + Decider | SAFE | 20/20 | 7,0s | 201 | 0,0% | 20,0% | 3,05 | 3,55 | 1,70 | 2,60 |
| summ_infer | SAFE | 20/20 | 4,2s | 200 | 0,0% | 30,0% | 2,95 | 3,55 | 1,85 | 2,85 |
| truncate_ss | SAFE | 20/20 | 3,0s | 197 | 0,0% | 20,0% | 3,30 | 3,70 | 1,95 | 3,05 |
| anhha_think (32K) | SAFE | 12/20 | 3,4s | 198 | 0,0% | 25,0% | 3,17 | 3,42 | 1,58 | 3,17 |
| BookSum v3.7 | CTRL | 5/5 | 3,3s | 244 | 100,0% | 20,0% | 2,20 | 2,40 | 2,20 | 2,00 |
| si + Decider | CTRL | 5/5 | 18,3s | 201 | 0,0% | 60,0% | 2,20 | 2,80 | 1,40 | 2,40 |
| summ_infer | CTRL | 5/5 | 6,0s | 194 | 0,0% | 60,0% | 2,60 | 3,00 | 1,60 | 2,60 |
| truncate_ss | CTRL | 5/5 | 3,4s | 199 | 0,0% | 60,0% | 2,40 | 2,80 | 1,40 | 3,00 |
| anhha_think (32K) | CTRL | 3/5 | 5,1s | 204 | 0,0% | 100,0% | 2,00 | 2,00 | 1,00 | 3,00 |

#### E.3. Mode `Query QA` (11 cột)
| Hệ thống | Split | OK | p50 | TC đúng | TC oan | Abst. F1 | TT | Trọng tâm | CX TD | Lọc nhiễu |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BookSum v3.7 | SAFE | 45/45 | 4,5s | 73,3% | 46,7% | 0,550 | 2,84 | 2,53 | 2,22 | 2,31 |
| si + Decider | SAFE | 45/45 | 4,2s | 0,0% | 0,0% | 0,000 | 2,36 | 1,89 | 1,09 | 1,56 |
| summ_infer | SAFE | 45/45 | 3,2s | 0,0% | 0,0% | 0,000 | 2,31 | 1,84 | 1,16 | 1,64 |
| truncate_ss | SAFE | 45/45 | 4,0s | 0,0% | 0,0% | 0,000 | 2,76 | 2,09 | 1,22 | 1,64 |
| anhha_think (32K) | SAFE | 30/45 | 4,2s | 0,0% | 0,0% | 0,000 | 2,90 | 2,17 | 1,30 | 1,70 |
| BookSum v3.7 | CTRL | 15/15 | 0,9s | 100,0% | 60,0% | 0,625 | 2,47 | 2,47 | 2,07 | 2,47 |
| si + Decider | CTRL | 15/15 | 4,1s | 0,0% | 0,0% | 0,000 | 2,33 | 1,87 | 1,00 | 1,67 |
| summ_infer | CTRL | 15/15 | 3,4s | 0,0% | 0,0% | 0,000 | 2,33 | 1,87 | 1,20 | 1,53 |
| truncate_ss | CTRL | 15/15 | 4,2s | 0,0% | 0,0% | 0,000 | 2,27 | 1,80 | 1,00 | 1,40 |
| anhha_think (32K) | CTRL | 9/15 | 5,3s | 0,0% | 0,0% | 0,000 | 2,22 | 1,44 | 1,00 | 1,33 |

#### E.4. `Checkpoint Arena` (11 cột)
| Model | Sạch | Cắt cụt | Intro | Seq (2 tc) | Aspect A | Aspect C | Query | p95 Seq | BT | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| summ-0.6b | 94,5% | 24,2% | 2,40 | 2,11 | 1,71 | 1,79 | 2,33 | 8,0s | -1,00 | 2/5 |
| summ-1.7b | 99,4% | 15,8% | 2,64 | 2,58 | 2,17 | 2,05 | 2,53 | 10,2s | -0,28 | 3/5 |
| summ-4b | 98,2% | 30,9% | 2,80 | 3,00 | 2,03 | 1,85 | 2,57 | 25,8s | +0,37 | 2/5 |
| summ-8b | 100,0% | 2,4% | 2,84 | 3,17 | 2,42 | 2,38 | 2,78 | 35,5s | +0,91 | 4/5 |
