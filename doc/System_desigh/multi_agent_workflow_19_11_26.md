# [MASTER] Thiết kế Tổng thể Hệ thống Multi-Agent Tóm tắt Sách

- **Ngày cập nhật:** 19/11/2026
- **Phiên bản:** v2.0 (Master Index — Ngắn gọn, điều hướng tới các tài liệu thành phần)
- **Tài liệu Yêu cầu Sản phẩm (PRD):** [doc/product_ana/19_11_26.md](../product_ana/19_11_26.md)

---

## 1. Ý tưởng Cốt lõi của Hệ thống

Hệ thống tóm tắt sách dài **200–350 trang (60.000–100.000 từ)**, dùng một endpoint model cho mỗi job. Dải mục tiêu là **2B–20B**, bắt đầu phát triển với **Qwen3-4B qua vLLM trên T4 16 GB**. Kiến trúc có ba thành phần chính.

1. **Chia thành 3 Phân hệ Độc lập (`Process` → `Summary` → `Finish`):**
   - **`Process`:** Biến dữ liệu thô & yêu cầu người dùng thành các chunk sạch (`L0`), lượng hóa toàn bộ ràng buộc và dựng cấu hình kiểm tra cho Checker.
   - **`Summary`:** Tóm tắt thu nhỏ dần theo **Kim tự tháp co giãn (`L1 → L2 → L3 → L4`)** phù hợp context window nhỏ, kết hợp vòng lặp **Checker ↔ Refiner** kiểm soát chất lượng chặt chẽ.
   - **`Finish`:** Tinh chỉnh văn phong tự nhiên theo 3 thể loại sách, gắn nhấn mạnh (`*in nghiêng*`, `**in đậm**`), chuẩn hóa Markdown/LaTeX và kiểm tra chốt chặn cuối trước khi trả mã trạng thái `0..5`.
2. **Kim tự tháp 2 Chiều có Lưu vết (`Bidirectional Pyramid`):**
   - *Chiều đi lên (Chia để trị):* Thu nhỏ dần từ `L0` (Chunk gốc) → `L1` (Chunk Summary) → `L2` (Chương) → `L3` (Cụm chương) → `L4` (Bản nháp cuối).
   - *Chiều đi xuống (Truy xuất ngược sửa lỗi):* Mỗi nút `L1`/`L2` đều lưu kèm **Kho dữ kiện tĩnh (`Preserved Vault`: công thức, bảng, trích dẫn)**. Khi đỉnh tháp `L4` thiếu ý, `Refiner` chỉ cần lùi 1–2 bậc xuống `L2`/`L1` (~300 từ) để lấy lại dữ kiện thay vì tìm trong 100.000 từ gốc.
3. **Bộ nhớ Tĩnh bằng File Markdown (`Static Markdown Memory Bank`):**
   - Toàn bộ trạng thái điều phối Swarm, suy luận, từ điển thuật ngữ/nhân vật và các tầng tóm tắt phụ đều lưu thành file **`YAML Frontmatter + Markdown`** trong `jobs/{job_id}/`. Mọi Subagent đều *stateless*, đọc/ghi theo lát cắt nhỏ, không bao giờ vỡ JSON vì LaTeX và phục hồi tức thì nếu gián đoạn.

---

## 2. Sơ đồ Tổng quan Kiến trúc

```mermaid
flowchart LR
    IN["Input\n(.txt/.md/.pdf, Mode 1/2/3,\nuser_prompt)"] --> P1["PHASE 1: PROCESS\n(Clean, Chunk L0,\nQuantify Constraints)"]
    P1 <--> MEM[("STATIC MEMORY BANK\n00_ACTIVE_LEDGER.md\n01_TASK_CONSTITUTION.md\n02_DOMAIN_GLOSSARY_AND_ARC.md\n03_PROGRESS_AND_STRIKES.md\npyramid/L0..L4")]
    P1 --> P2["PHASE 2: SUMMARY\n(Adaptive Pyramid L1..L4\n+ Checker/Refiner Loop)"]
    P2 <--> MEM
    P2 --> P3["PHASE 3: FINISH\n(Tone Polish, Bold/Italic,\n'ship' Audit & Status 0..5)"]
    P3 <--> MEM
    P3 --> OUT["Output\n(FINAL_SUMMARY.md\n+ Status Code 0..5)"]
```

---

## 3. Bản đồ Điều hướng Tài liệu Chi tiết (System Design Modules)

Mỗi thành phần của hệ thống được đặc tả chi tiết trong một tài liệu riêng dưới đây:

Process v2 và trình thực thi Summary v2 đã có trong mã. Sơ đồ tổng quan bao gồm cả Checker, Refiner và Finish theo thiết kế của hệ thống. [Thiết kế pyramid thích nghi](./adaptive_pyramid_design.md) · [Trạng thái triển khai](../Implementation/adaptive_pyramid_plan.md)

| Thành phần Hệ thống                                   | Tài liệu Chi tiết                                                    | Nội dung Trọng tâm trong Tài liệu                                                                                                                                                                                                                                                                             |
| :-------------------------------------------------------- | :---------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **1. Cơ chế Bộ nhớ Tĩnh & Điều phối Swarm** | [static_memory_design_19_11_26.md](./static_memory_design_19_11_26.md)   | Cấu trúc thư mục `jobs/{job_id}/`, 4 file Memory Bank (`00..03`), chuẩn file nút Kim tự tháp (`Summary` + `Preserved Vault`), 5 giao thức (`Seam Ledger`, `Broadcast Hub`, `Recency Hook`, `3-Strike Escalation`, `ship Audit`) và cơ chế chống xung đột ghi khi chạy song song. |
| **2. Phân hệ 1: Phase `Process`**               | [phase1_process_design_19_11_26.md](./phase1_process_design_19_11_26.md) | Ingestion/OCR Router, thuật toán lọc rác deterministic (header/footer, lặp đề mục), nhận diện 3 loại sách, tách cấu trúc chương 2 tầng, chia chunk `L0` bảo toàn công thức/bảng, thứ tự ưu tiên ràng buộc (`user_prompt` vs `mode`) và dựng cấu hình Checker.               |
| **3. Phân hệ 2: Phase `Summary`**               | [phase2_summary_design_19_11_26.md](./phase2_summary_design_19_11_26.md) | Thuật toán Kim tự tháp co giãn độ sâu (*Adaptive Pyramid*) theo Mode & độ dài sách, điều phối `L1/L2 Swarm` trên T4, logic tổng hợp riêng cho 3 Chế độ, vòng lặp `SummaryCheckerAgent ↔ 3-Strike Provenance Refiner` và `Fuzzy Markdown Parser`.                                 |
| **4. Phân hệ 3: Phase `Finish`**                | [phase3_finish_design_19_11_26.md](./phase3_finish_design_19_11_26.md)   | Quy trình tinh chỉnh văn phong tự nhiên theo 3 thể loại kết hợp định dạng nhấn mạnh (`*in nghiêng*` 5–8%, `**in đậm**` cấu trúc), chuẩn hóa bảng/LaTeX, cổng kiểm tra rò rỉ `ship` Register Audit và bảng quyết định Mã trạng thái `0..5`.                              |
| **5. Khảo sát Open-Source Repos & Kinh nghiệm** | [oss_repo_survey_20_11_26.md](./oss_repo_survey_20_11_26.md)             | Tổng hợp bài học từ `PageIndex`, `pymupdf4llm`, `docling`, `marker`, `unstructured`, `LLM_MapReduce`, `BooookScore` và `Chain-of-Density` để nâng cấp lọc PDF, tách TOC/Heading, lặp header bảng quá khổ và kiểm tra mạch lạc.                                 |

---

## 4. Tóm tắt Chuyển giao giữa các Phân hệ

1. **Input → Process.** Nhận TXT, Markdown hoặc PDF cùng mode và yêu cầu. Khi thành công, ghi chunk L0, nguồn truy vết và bốn tệp điều phối. Lỗi định dạng/OCR trả mã `4`, nguồn rỗng hoặc không đủ nội dung trả mã `0`, vượt giới hạn độ dài trả mã `1`.
2. **Process → Summary.** Process mặc định dùng v1. `SummaryOrchestrator` yêu cầu job v2, do đó bên gọi cần bật `pyramid_plan_version=2` và cung cấp hồ sơ model. Summary đọc ledger, constitution, `pyramid/chapter_manifest.json`, `pyramid/pyramid_plan.json` và L0 để tạo bản nháp L4 cùng kế hoạch thực thi. Checker, Refiner và cập nhật glossary qua các điểm bàn giao là phần thiết kế Summary. [Hợp đồng bàn giao v2](./adaptive_pyramid_design.md#4-hợp-đồng-bàn-giao)
3. **`Phase 2` → `Phase 3 (Finish)`:** Nhận bản `L4_draft` đã duyệt + danh sách `Importance Candidates` → Chuẩn hóa văn phong, gắn Bold/Italic, chạy cổng kiểm tra `ship` → Xuất `FINAL_SUMMARY.md` kèm **Status `2`** (Thành công), **`3`** (Thành công kèm cảnh báo) hoặc **`1`** (Lỗi độ dài đầu ra).
