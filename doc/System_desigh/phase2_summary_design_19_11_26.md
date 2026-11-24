# Thiết kế Chi tiết Phase 2: `Summary` (Tóm tắt Kim tự tháp Co giãn & Vòng lặp 3-Strike Checker)

- **Ngày tạo:** 19/11/2026
- **Phiên bản:** v1.0
- **Tài liệu Master:** [multi_agent_workflow_19_11_26.md](./multi_agent_workflow_19_11_26.md)
- **Tài liệu Bộ nhớ Tĩnh:** [static_memory_design_19_11_26.md](./static_memory_design_19_11_26.md)
- `SummaryOrchestrator` hiện nhận handoff v2 gồm ledger, constitution, chapter manifest, pyramid plan và L0. Mã đã thực thi pyramid theo ngân sách và ghi bản nháp L4. Checker ngữ nghĩa và vòng 3-Strike bên dưới mô tả mục tiêu thiết kế. [Hợp đồng bàn giao v2](./adaptive_pyramid_design.md#4-hợp-đồng-bàn-giao)

---

## 1. Mục tiêu của Phase `Summary`

Từ các chunk sạch `pyramid/L0_chunks/` và bản hiến pháp ràng buộc `01_TASK_CONSTITUTION.md` do Phase `Process` bàn giao, Phase `Summary` thực hiện:
1. **Tóm tắt thu nhỏ dần theo Kim tự tháp Co giãn (`Adaptive Pyramid: L1 → L2 → L3 → L4`)** theo ngân sách token của từng tầng. Cấu hình phát triển đầu tiên dùng **Qwen3-4B trên T4 16 GB**.
2. **Bảo toàn dữ kiện chi tiết vào `Preserved Vault`** ở từng tầng để phục vụ truy xuất ngược.
3. **Kiểm soát và chỉnh sửa liên tục bằng vòng lặp `SummaryCheckerAgent ↔ 3-Strike Provenance Refiner`** cho đến khi bản nháp `L4` đạt toàn bộ yêu cầu về nội dung, cấu trúc và độ dài.

```mermaid
flowchart TD
    IN["Đọc 00_ACTIVE_LEDGER.md + 01_TASK_CONSTITUTION.md\n+ pyramid/L0_chunks/"] --> L1["Bước 2.1: L1 Chunk Swarm (Song song qua Semaphore)\n(Đọc read-only Glossary Hub -> Ghi L1_chunk_*.md + Preserved Vault)"]
    L1 --> SEAM1["Seam Aggregator: Cập nhật tập trung thuật ngữ mới\ntừ L1 vào 02_DOMAIN_GLOSSARY_AND_ARC.md (Tránh Race Condition)"]
    SEAM1 --> ROUTE{"Bước 2.2: Adaptive Pyramid Router\n(Theo Mode & Số chương/chunk)"}

    ROUTE -- "Mode 1 (Quick Overview)" --> M1["Gộp nhanh L1 -> L3 (Cụm) -> L4_draft_v1.md"]
    ROUTE -- "Sách <= 8 chương (Mode 2/3)" --> SHORT["Gộp L1 -> L2 (Chương) -> L4_draft_v1.md (Bỏ qua L3)"]
    ROUTE -- "Sách dài > 8 chương (Mode 2/3)" --> FULL["Gộp L1 -> L2 (Chương) -> L3 (Cụm) -> L4_draft_v1.md"]

    M1 --> CHK["Bước 2.3: SummaryCheckerAgent\n(Hard Checks + Soft Semantic Rubric)"]
    SHORT --> CHK
    FULL --> CHK

    CHK -- "Đạt tất cả (?NN = rỗng)" --> DONE["Fold ✓MM vào 00_ACTIVE_LEDGER.md\n& Bàn giao L4_verified sang Phase Finish"]
    CHK -- "Phát hiện lỗi -> Mở ?NN" --> REF["Bước 2.4: 3-Strike Provenance Refiner\n(Strike 1: L2 Vault -> Strike 2: L1 Vault -> Strike 3: L0 / Stall Stop)"]
    REF -- "Ghi L4_draft_v{k+1}.md" --> CHK
```

---

## 2. Chi tiết Các Quy trình Thuật toán trong Phase `Summary`

### 2.1. Điều phối `L1 Chunk Swarm` & Cơ chế Chống Xung đột Bộ nhớ Ngang
1. **Kiểm soát Đồng thời trên GPU T4:**
   - Dùng `asyncio.Semaphore` theo giới hạn đã đo của endpoint. Bắt đầu kiểm chứng với một request đồng thời rồi tăng sau khi đo tải trên T4. [Cấu hình phát triển](../Implementation/phase1_process_plan_21_11_26.md)
2. **Chống Race Condition trên `02_DOMAIN_GLOSSARY_AND_ARC.md`:**
   - Khi các `L1 Subagents` chạy song song: Chúng chỉ được phép **ĐỌC (`read-only`)** file `02_DOMAIN_GLOSSARY_AND_ARC.md`.
   - Nếu phát hiện nhân vật, thuật ngữ chính trị hoặc ký hiệu toán học mới trong chunk, subagent ghi cục bộ vào mục `## 4. New Glossary Candidates` của chính file `pyramid/L1_chunk_summaries/L1_chunk_{i}.md`.
   - **Tại điểm chuyển Seam (`L1 → L2`):** Một hàm hợp nhất tuần tự duy nhất (**Seam Glossary Aggregator**) gom các ứng viên thuật ngữ mới, khử trùng lặp và cập nhật tập trung vào `02_DOMAIN_GLOSSARY_AND_ARC.md`.
3. **Cấu trúc bắt buộc của mỗi file `L1_chunk_{i}.md` (kèm `Fuzzy Section Parser`):**
   - Dùng các mã nguồn trong `protected_source_refs` để lấy bảng và công thức nguyên văn cho `Preserved Vault`. Đưa `deferred_source_refs` vào danh sách phải xác minh khi chúng liên quan đến yêu cầu bắt buộc. [Đặc tả bàn giao](../Implementation/phase1_process_impl_20_11_26.md)
   - `## 1. Condensed Narrative Summary` (~200–250 từ).
   - `## 2. Preserved Vault` (Giữ nguyên văn công thức LaTeX, bảng số liệu, trích dẫn hoặc sự kiện bước ngoặt).
   - `## 3. Importance Candidates` (1–2 mệnh đề ứng viên `*in nghiêng*` và từ khóa ứng viên `**in đậm**`).
   - *Lưu ý kỹ thuật cho model 4B/8B:* Hệ thống dùng **Fuzzy Markdown Section Parser** (bắt theo từ khóa `Summary`, `Vault`, `Importance`, `Glossary` không phân biệt cấp `#`/`##`/`###`) kết hợp khung template mẫu ở cuối prompt (**Attention Recitation Hook**) để không bao giờ lỗi parse.
4. **Ngưỡng chịu lỗi Swarm:** Nếu số chunk lỗi sau retry vượt quá `20%` → dừng job ngay với **Status `5`**.

---

### 2.2. Thuật toán Kim tự tháp Co giãn Độ sâu (`Adaptive Pyramid Reduction`)

Tuyến dưới đây mô tả baseline v1. Khi job có kế hoạch v2, dùng [quy tắc lập tuyến theo ngân sách](./adaptive_pyramid_design.md#3-thuật-toán-lập-tuyến). Các yêu cầu về bố cục của từng mode tiếp tục áp dụng.

Để tối ưu thời gian phản hồi trên 1 GPU T4 và tránh gọi LLM dư thừa, độ sâu của kim tự tháp tự động co giãn theo **Chế độ tóm tắt (`mode`)** và **Quy mô tài liệu**:

| Trường hợp | Đường đi trên Kim tự tháp | Lý do & Chi tiết Xử lý |
| :--- | :--- | :--- |
| **1. Chế độ 1 (`quick_overview`)** | `L1` → `L3 (Clusters)` → `L4` *(Bỏ qua `L2`)* | Chế độ 1 chỉ cần bản giới thiệu nhanh `200–450` từ cho toàn sách. Việc gộp trực tiếp mỗi 6–8 file `L1` thành cụm `L3` rồi tổng hợp lên `L4` giúp giảm ~20 lần gọi LLM mà vẫn nắm trọn bức tranh lớn. |
| **2. Sách vừa/ngắn ($\le 8$ chương hoặc $\le 10$ chunks) ở Mode 2 & 3** | `L1` → `L2 (Chapters)` → `L4` *(Bỏ qua `L3`)* | Tổng số từ của toàn bộ `L2` chỉ khoảng `1.500 – 2.500` từ, vừa khít trong 1 prompt để tổng hợp thẳng lên `L4` mà không cần tầng trung gian `L3`. |
| **3. Sách dài ($> 8$ chương, 200–350 trang) ở Mode 2 & 3** | `L1` → `L2 (Chapters)` → `L3 (Clusters)` → `L4` | Chạy đầy đủ các tầng và kiểm tra giới hạn ngữ cảnh cho từng request. |

#### Logic Hợp nhất Đỉnh Tháp (`L4_draft_v1.md`) theo 3 Chế độ:
- **Mode 1 (`quick_overview`):** Sinh 4 mục chuẩn (*Tổng quan & Mục đích*, *Đối tượng Độc giả*, *Các Luận điểm / Giá trị Cốt lõi*, *Kết luận*).
- **Mode 2 (`book_structure`):**
  - Với mỗi chương `c`, từ `L2_chap_{c}.md` (kết hợp `Condensed Summary` + công thức/bảng trọng tâm trong `Preserved Vault`), biên tập thành mục chương tương ứng đúng ngân sách từ `per_section_word_range`.
  - Dùng `L3` để viết phần *Mở đầu tổng quan* và *Tổng kết xuyên suốt* ở đầu/cuối bài.
  - Gắn thẻ truy vết `<!-- source: L2_chap_{c} -->` dưới mỗi mục chương.
- **Mode 3 (`synthesized_structure`):**
  - *Bước A (Outline Planner):* Đọc các file `L3` (hoặc `L2#Condensed-Summary`) + `01_TASK_CONSTITUTION.md` để tự sinh **4–7 đề mục tổng hợp hợp lý** (luôn kết thúc bằng mục **Đại ý / Thông điệp & Bài học Cốt lõi**) và gán danh sách file `L2_chap_*` làm nguồn cho từng đề mục.
  - *Bước B (Section Synthesizer):* Tổng hợp nội dung cho từng đề mục từ các file `L2` đã được ánh xạ, kèm thẻ `<!-- source: L2_chap_x, L2_chap_y -->`.

---

### 2.3. Vòng lặp `SummaryCheckerAgent` ↔ `3-Strike Provenance Refiner`

#### A. Quy trình Kiểm định Hai Tầng của `SummaryCheckerAgent`
1. **Tầng 1 — Deterministic Hard Checks (Python, 0 LLM call):**
   - Kiểm tra tổng số từ so với `[target_word_min, target_word_max]`.
   - Kiểm tra sự hiện diện của toàn bộ các chương bắt buộc (Mode 2) hoặc đề mục + phần Đại ý (Mode 3).
   - Kiểm tra cân bằng cặp dấu công thức `$` / `$$` và cấu trúc bảng Markdown.
2. **Tầng 2 — Semantic Soft Rubric (LLM Judge — kết hợp tiêu chí mạch lạc từ `BooookScore`):**
   - Đối chiếu với danh sách `REQ_01..K` từ `user_prompt` trong `01_TASK_CONSTITUTION.md`.
   - Đối chiếu xem các công thức/bảng trụ cột trong `L2 Preserved Vault` đã được đưa vào các mục trọng tâm chưa.
   - **Kiểm tra Mạch lạc Chuyển tiếp (`BooookScore Coherence Check`):** Rà soát sự nhất quán nhân vật/ký hiệu theo `02_DOMAIN_GLOSSARY_AND_ARC.md` (*Entity/Coreference Consistency*), độ mượt khi chuyển giữa 2 chương/mục liền kề (*Transition Smoothness*), và không bỏ lửng tình tiết/bài toán đã mở (*Unresolved Thread*).
3. **Mở lỗi `?NN` có địa chỉ rõ ràng:**
   - Nếu tất cả đạt → đóng Phase `Summary`, chuyển sang Phase `Finish`.
   - Nếu có lỗi → ghi từng lỗi thành dòng `?01 [section_id]`, `?02 [section_id]` vào `00_ACTIVE_LEDGER.md` kèm `source` (`L2_chap_xx.md`).

#### B. Giao thức Sửa lỗi Cục bộ `3-Strike Provenance Escalation` & Nén `Chain-of-Density`
`TargetedRefinerAgent` **chỉ sửa riêng các mục bị đánh dấu `?NN`** (giữ nguyên 100% các mục đã đạt) và bắt buộc leo thang nguồn dữ liệu qua tối đa 3 lần thử (ghi vào `03_PROGRESS_AND_STRIKES.md`). Khi gặp tình huống *"thiếu ý/công thức nhưng độ dài đã sát trần `max_words`"*, Refiner áp dụng kỹ thuật **Chain-of-Density (CoD)**: hợp nhất câu văn rườm rà để nhường chỗ cho thực thể/công thức mới mà không làm phình tổng số từ:

- **Strike 1 (Truy xuất 1 bậc — `L2`):**
  - Nạp mục lỗi trong `L4` (~150 từ) + chỉ dẫn của Checker + file `L2_chap_xx.md` (`Condensed Summary` + `Preserved Vault`, ~350 từ) → viết lại mục lỗi.
- **Strike 2 (Truy xuất 2 bậc — `L1`):**
  - Nếu sau Strike 1 mà Checker vẫn báo thiếu chi tiết/công thức, Controller tự động đọc `child_ids` của `L2_chap_xx.md` để nạp trực tiếp `L1_chunk_yyy.md#Preserved-Vault` (~250 từ) kèm chiến lược prompt mới.
- **Strike 3 (Truy xuất Đáy `L0` hoặc Ngắt An toàn `Stall Detector`):**
  - Nếu vẫn lỗi, trích xuất đoạn văn bản gốc từ `L0_chunk_yyy.md` để sửa lần cuối.
  - Nếu chạm `Strike 3` (hoặc `STALL_RUN = 3` seams liên tiếp không giảm số lỗi): Kích hoạt cơ chế dừng an toàn — chọn phiên bản `L4_draft` có điểm cao nhất (`best_draft_so_far`), ghi nhận cờ cảnh báo vào `03_PROGRESS_AND_STRIKES.md` (để Phase `Finish` gán **Status `3`** hoặc **Status `1`** nếu lệch nặng độ dài) và kết thúc Phase `Summary`.
