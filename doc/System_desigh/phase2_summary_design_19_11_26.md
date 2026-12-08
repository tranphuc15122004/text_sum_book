# Thiết kế Chi tiết Phase 2: `Summary` (Tóm tắt Kim tự tháp Co giãn & Vòng lặp 3-Strike Checker)

- **Ngày tạo:** 19/11/2026
- **Phiên bản:** v1.0
- **Tài liệu Master:** [multi_agent_workflow_19_11_26.md](./multi_agent_workflow_19_11_26.md)
- **Tài liệu Bộ nhớ Tĩnh:** [static_memory_design_19_11_26.md](./static_memory_design_19_11_26.md)
- `SummaryOrchestrator` nhận handoff v2 gồm ledger, constitution, chapter manifest, pyramid plan và L0. Executor, kiểm tra theo nguồn, Refiner tối đa ba lượt, báo cáo có fingerprint và cổng handoff đã được triển khai; các mục chi tiết bên dưới là thiết kế sản phẩm rộng hơn, cần được đối chiếu với hợp đồng v2 trước khi mở rộng. Nghiệm thu model thật và tập held-out còn mở. [Hợp đồng bàn giao v2](./adaptive_pyramid_design.md#4-hợp-đồng-bàn-giao) · [Trạng thái triển khai](../Implementation/phase2_summary_plan.md)

[Ví dụ từng bước](./adaptive_pyramid_walkthrough.md) · [Đặc tả thuật toán và hợp đồng bàn giao](./phase2_summary_algorithm.md) · [Kế hoạch triển khai Phase 2](../Implementation/phase2_summary_plan.md)

---

## 1. Mục tiêu của Phase `Summary`

Phase `Summary` nhận các chunk sạch L0, thứ tự chương, yêu cầu người dùng và kế hoạch ban đầu từ Phase `Process`. Nó thực hiện ba việc.

1. **Tạo L1 và gộp theo từng nhánh.** Mỗi node cha tổng hợp một nhóm node con vừa ngân sách. Các nhánh có thể đi qua số lượt gộp khác nhau.
2. **Soạn và ghép L4.** Viết từng mục theo mode rồi ghép thành một bản nháp toàn sách. Lưu tham chiếu để truy từ mỗi mục về nguồn.
3. **Kiểm tra và sửa theo nguồn.** Checker và Refiner dùng bằng chứng L0/source để kiểm tra yêu cầu, citation, cấu trúc và độ dài; tối đa ba lượt sửa mỗi mục và giữ lại ứng viên tốt nhất. Khối bảng/công thức được bảo toàn nguyên văn theo constitution. Report ghi hash bản được chọn và trạng thái handoff. Đối chiếu ngữ nghĩa model thật vẫn cần hiệu chuẩn/held-out.

Cấu hình phát triển đầu tiên dùng **Qwen3-4B trên T4 16 GB**.

```mermaid
flowchart TD
    IN["Nhận L0 và kế hoạch Process v2"] --> L1["Viết bản L1 cho từng chunk"]
    L1 --> FIT{"Prompt của bước đích vừa ngân sách?"}
    FIT -- "Vượt cận" --> MERGE["Gom node con và tạo một node cha mỗi nhóm"]
    MERGE --> FIT
    FIT -- "Vừa cận" --> DRAFT["Soạn từng mục và ghép thành bản nháp L4"]
    DRAFT --> CHECK["Checker: cấu trúc, độ dài, yêu cầu và nguồn"]
    CHECK -- "Đạt" --> FINISH["Bàn giao bản đã duyệt cho Finish"]
    CHECK -- "Còn lượt sửa" --> REFINE["Truy nguồn và sửa mục lỗi"]
    REFINE --> CHECK
    CHECK -- "Còn lỗi và hết lượt" --> WARN["Giữ bản tốt nhất kèm lỗi còn mở"]
```

---

## 2. Chi tiết Các Quy trình Thuật toán trong Phase `Summary`

### 2.1. Điều phối `L1 Chunk Swarm` & Cơ chế Chống Xung đột Bộ nhớ Ngang

Mỗi chunk L0 hiện tạo một bản L1. Các phần trong mục này mô tả hướng mở rộng L1 thành agent song song; implementation hiện tại chạy theo phụ thuộc trong executor Python và chưa có multi-agent/concurrency tuning.

1. **Kiểm soát Đồng thời trên GPU T4:**
   - Dùng `asyncio.Semaphore` theo giới hạn đã đo của endpoint. Bắt đầu kiểm chứng với một request đồng thời rồi tăng sau khi đo tải trên T4. [Cấu hình phát triển](../Implementation/phase1_process_plan_21_11_26.md)
2. **Chống Race Condition trên `02_DOMAIN_GLOSSARY_AND_ARC.md`:**
   - Khi các `L1 Subagents` chạy song song: Chúng chỉ được phép **ĐỌC (`read-only`)** file `02_DOMAIN_GLOSSARY_AND_ARC.md`.
   - Nếu phát hiện nhân vật, thuật ngữ chính trị hoặc ký hiệu toán học mới trong chunk, subagent ghi cục bộ vào mục `## 4. New Glossary Candidates` của chính file `pyramid/L1_chunk_summaries/L1_chunk_{i}.md`.
   - **Tại điểm chuyển Seam (`L1 → L2`):** Một hàm hợp nhất tuần tự duy nhất (**Seam Glossary Aggregator**) gom các ứng viên thuật ngữ mới, khử trùng lặp và cập nhật tập trung vào `02_DOMAIN_GLOSSARY_AND_ARC.md`.
3. **Cấu trúc bắt buộc của mỗi file `L1_chunk_{i}.md` (kèm `Fuzzy Section Parser`):**
   - Dùng đường dẫn trong `protected_source_refs` để lấy bảng và công thức nguyên văn từ `pyramid/L0_sources/`. Đưa `deferred_source_refs` vào danh sách cần Checker xác minh khi chúng liên quan đến yêu cầu bắt buộc. [Đặc tả bàn giao](../Implementation/phase1_process_impl_20_11_26.md)
   - `## 1. Condensed Narrative Summary`. Khoảng 200–250 từ là mốc tham chiếu của thiết kế ban đầu. V2 dùng ngân sách riêng của từng node.
   - `## 2. Preserved Vault` (Giữ nguyên văn công thức LaTeX, bảng số liệu, trích dẫn hoặc sự kiện bước ngoặt).
   - `## 3. Importance Candidates` (1–2 mệnh đề ứng viên `*in nghiêng*` và từ khóa ứng viên `**in đậm**`).
   - *Thiết kế bộ đọc Markdown cho đầu ra model:* Dò các từ khóa `Summary`, `Vault`, `Importance`, `Glossary` với các cấp heading `#`, `##` hoặc `###`. Đặt mẫu đầu ra ở cuối prompt để model có cấu trúc tham chiếu.
4. **Khi một chunk bắt buộc bị lỗi:** Sau retry, giữ lỗi theo ID nguồn để chạy lại hoặc xử lý nhánh. Job chỉ đủ điều kiện bàn giao khi kiểm tra được phạm vi nguồn và các dữ kiện bắt buộc.

---

### 2.2. Thuật toán Kim tự tháp Co giãn Độ sâu (`Adaptive Pyramid Reduction`)

#### Cách tạo node cha trong v2

1. Thử dựng prompt cho bước đích, ví dụ soạn một mục của L4. Nếu prompt vừa ngân sách, thực hiện bước đích ngay.
2. Nếu vượt ngân sách, duyệt các node con theo thứ tự nguồn. Ví dụ, nếu ba node vừa một prompt gộp, tạo `m1` từ `[n1, n2, n3]` và `m2` từ `[n4, n5, n6]`.
3. Thử lại bước đích bằng `[m1, m2]`. Nếu vẫn vượt cận, tính lượt gộp tiếp theo cho nhánh đó. Mỗi lượt phải giảm số node đang chờ và giữ đủ tham chiếu nguồn. [Ví dụ có số token](./adaptive_pyramid_walkthrough.md) · [Quy tắc lập tuyến](./adaptive_pyramid_design.md#3-thuật-toán-lập-tuyến)

#### Cách soạn bản nháp theo từng mode

| Mode | Các mục trong L4 | Nguồn dùng để soạn |
| --- | --- | --- |
| 1 · `quick_overview` | Bốn mục gồm tổng quan và mục đích, độc giả, luận điểm chính và kết luận | Các bản tóm tắt đại diện cho toàn sách |
| 2 · `book_structure` | Một mục cho mỗi chương theo thứ tự nguồn | Các bản L1 và node gộp của chương đó |
| 3 · `synthesized_structure` | Từ bốn đến bảy đề mục, kết thúc bằng đại ý hoặc thông điệp | Dàn ý ánh xạ mỗi đề mục về một hoặc nhiều chương |

Summary soạn từng mục theo ngân sách đã chia, ghép thành `L4_draft_v1.md` và ghi các ID chunk L0 dưới mỗi mục. [Cách ghép bản nháp trong mã](../../src/phase2_summary/pyramid_executor.py)

#### Tuyến baseline v1 dùng để đối chứng

| Trường hợp | Tuyến cũ |
| --- | --- |
| Mode 1 | L1 → cụm L3 → L4 |
| Mode 2 hoặc 3, tối đa 8 chương hoặc tối đa 10 chunk | L1 → bản tóm tắt chương L2 → L4 |
| Mode 2 hoặc 3, hơn 8 chương và hơn 10 chunk | L1 → L2 → L3 → L4 |

Baseline dùng số chương hoặc số chunk để chọn tuyến. V2 dùng ngân sách của prompt thực tế để quyết định khi nào một nhánh cần thêm lượt gộp. [Kế hoạch so sánh hai cách lập tuyến](../Implementation/adaptive_pyramid_evaluation.md#3-so-sánh-cách-lập-pyramid)

---

### 2.3. Vòng lặp `SummaryCheckerAgent` ↔ `3-Strike Provenance Refiner`

#### A. Checker kiểm tra bản nháp

1. **Kiểm tra bằng Python.** Kiểm tra độ dài theo từ hoặc token như constitution quy định, cấu trúc theo mode, cú pháp bảng và công thức, phạm vi tham chiếu nguồn.
2. **Đối chiếu ngữ nghĩa với nguồn.** Kiểm tra từng `REQ_*`, các bảng và công thức trụ cột, tính nhất quán về tên và ký hiệu, đoạn nối và các ý còn bỏ lửng. Dùng glossary khi có.
3. **Ghi lỗi để sửa.** Ghi `section_id`, nguồn, dữ kiện cần sửa và mức độ lỗi trong báo cáo. Ledger và nhật ký tiến độ trỏ đến phiên bản bản nháp đã kiểm.

#### B. Refiner sửa theo nguồn

1. Sửa riêng mục bị lỗi dựa trên bản gộp gần mục đó nhất. Nếu nhánh đi thẳng từ L1, bắt đầu ở L1.
2. Nếu cần thêm bằng chứng, theo `child_ids` về bản L1 hoặc chunk và nguồn nguyên văn ở L0. Khi độ dài gần trần, nén câu dư để dành chỗ cho dữ kiện cần thêm.
3. Kiểm tra lại toàn bản sau mỗi lượt. Mỗi mục có tối đa ba lượt sửa; giữ ứng viên theo thứ tự blocker, yêu cầu chưa xác minh rồi sai lệch độ dài. Khi hết lượt, ghi lỗi còn mở. Bản không còn blocker được bàn giao sang Finish; bản còn blocker giữ ở `SUMMARY_REVIEW`. [Đặc tả kiểm tra, sửa và bàn giao](./phase2_summary_algorithm.md#4-thiết-kế-kiểm-tra-và-sửa-bản-nháp)
