# Thiết kế Chi tiết Phase 3: `Finish` (Tinh chỉnh Văn phong, Định dạng Markdown & Chốt chặn Xuất xưởng)

- **Ngày tạo:** 19/11/2026
- **Phiên bản:** v1.2 (30/11/2026)
- **Tài liệu Master:** [multi_agent_workflow_19_11_26.md](./multi_agent_workflow_19_11_26.md)
- **Tài liệu Bộ nhớ Tĩnh:** [static_memory_design_19_11_26.md](./static_memory_design_19_11_26.md)
- **Kế hoạch triển khai:** [phase3_finish_plan.md](../Implementation/phase3_finish_plan.md)

> **Trạng thái triển khai 30/11/2026:** luồng offline đã được triển khai và kiểm thử qua điểm vào Process → Summary → Finish. Toàn bộ suite đạt `298 passed, 2 skipped`; các ca mới bao phủ giá tiền, công thức trong danh sách và blockquote, văn bản sát bảng, cùng ranh giới Markdown với code span và Unicode. Hai ca bỏ qua cần Marker OCR và endpoint vLLM đang chạy. Các ca biên tập dùng client giả lập; nghiệm thu trên vLLM thật và tập held-out chưa chạy, nên profile vẫn ở trạng thái provisional.

---

## 1. Mục tiêu của Phase `Finish`

Phase `Finish` nhận bản nháp toàn sách đã được Phase `Summary` chọn, báo cáo kiểm tra, constitution và glossary. Các `Importance Candidates` có thể đi kèm từ các node đã tạo trong nhánh. Gói bàn giao theo đúng phiên bản do ledger ghi. [Hợp đồng bàn giao Phase 2](./phase2_summary_algorithm.md#5-đầu-ra-và-trạng-thái-bàn-giao)

Biên tập và xuất bản chỉ bắt đầu khi ledger ở `SUMMARY_TO_FINISH` và báo cáo có verdict `passed` hoặc `passed_with_warning`. Điểm vào sản phẩm cũng đưa job `SUMMARY_REVIEW` qua cổng đọc/xác minh handoff của Finish: report, draft, execution plan và fingerprint Process phải hợp lệ mới trả trạng thái chờ; gói thiếu hoặc sai hash trả lỗi. Không gọi model hoặc xuất bản trong trạng thái review.

Phase `Finish` thực hiện các bước hoàn thiện để tạo `pyramid/FINAL_SUMMARY.md` và đóng gói phản hồi API.

1. **Chuẩn hóa văn phong tự nhiên, đúng sắc thái của 3 thể loại sách** (Chính trị, Bình dân/Truyện, Công thức toán).
2. **Áp dụng quy tắc nhấn mạnh (`*in nghiêng*`, `**in đậm**`) hài hòa** và chuẩn hóa định dạng Markdown / LaTeX / Bảng biểu.
3. **Chạy cổng kiểm tra rò rỉ `ship` Register Audit** và quyết định **Mã trạng thái sản phẩm (`status_code: 0..5`)**.

```mermaid
flowchart LR
    IN["Xác minh gói Summary theo ledger"] --> F1["Biên tập theo mục trong ngân sách token\n(Làm mượt giọng văn và nhấn mạnh ý chính)"]
    F1 --> F2["Bước 3.2: Deterministic Markdown, Table & LaTeX Normalizer\n(Chuẩn hóa $, $$, bảng pipe-table, phân cấp heading)"]
    F2 --> F3["Kiểm tra nội dung thay đổi, khối nguồn, định dạng và độ dài"]
    F3 --> OUT["Xuất pyramid/FINAL_SUMMARY.md\n& Trả JSON Response qua API"]
```

---

## 2. Chi tiết Các Quy trình Thuật toán trong Phase `Finish`

### 2.1. Hợp nhất Tinh chỉnh Văn phong & Định dạng Nhấn mạnh (`Unified Tone & Typography Pass`)
Bước làm mượt văn phong và gắn `*in nghiêng*` / `**in đậm**` dùng một lượt biên tập cho mỗi mục vừa ngân sách. Mục dài được chia đoạn và đo trên prompt đã dựng. Phần viết lại cần qua kiểm tra dữ kiện và độ phủ yêu cầu. Nếu bản sửa không đạt, giữ phần đã duyệt rồi kiểm tra lại bản ghép. [Mốc biên tập bằng model](../Implementation/phase3_finish_plan.md#mốc-4-biên-tập-theo-mục-và-kiểm-tra-phần-thay-đổi)

#### A. Quy chuẩn Giọng văn theo 3 Thể loại Sách (`Tone Profile`)
- **Chính trị (`political` — `formal_objective`):**
  - Câu văn chuẩn mực, khách quan, lập luận chặt chẽ; sử dụng chính xác thuật ngữ trong `02_DOMAIN_GLOSSARY_AND_ARC.md`; tuyệt đối không thêm bình luận cảm tính ngoài nguyên tác.
- **Bình dân / Truyện (`general_fiction` — `narrative_engaging`):**
  - Văn phong tự nhiên, mạch kể cuốn hút, chuyển ý mềm mại; làm nổi bật diễn biến tâm lý/xung đột và rút ra đại ý/bài học câu chuyện một cách sâu sắc.
- **Công thức toán (`math_technical` — `technical_precise`):**
  - Diễn giải gãy gọn, rõ ràng; mỗi công thức LaTeX được dẫn dắt tự nhiên trong câu (nêu rõ ý nghĩa biến số theo `02_DOMAIN_GLOSSARY_AND_ARC.md`).
- **Khử văn phong máy móc:** Xóa bỏ hoàn toàn các cụm lặp kiểu *"In this chunk..."*, *"This section summarizes..."*, *"According to the provided text..."*.

#### B. Quy tắc Đánh giá Độ quan trọng & Gắn `*In nghiêng*` / `**In đậm**`
Hệ thống dùng `Importance Candidates` nếu các node trong gói bàn giao có cung cấp. Các quy tắc định lượng áp dụng cho bản hoàn thiện.

| Định dạng | Đối tượng Áp dụng | Quy tắc Mật độ & Kiểm soát |
| :--- | :--- | :--- |
| **`*In nghiêng (Italics)*`** | Đại ý, luận điểm trung tâm, kết luận quan trọng hoặc trích dẫn nguyên văn tiêu biểu. | Ưu tiên **1–2 câu hoặc mệnh đề ngắn** mỗi mục. Mục tiêu **3–8%** số từ trong phần được phép định dạng. |
| **`**In đậm (Bold)**`** | **Quy tắc cấu trúc phụ trợ (`Structural & Key Terms`):**<br>- Từ khóa/nhãn mở đầu danh sách bullet (`- **Luận điểm / Khái niệm:** ...`).<br>- Tên định lý toán học (**Theorem / Lemma**), học thuyết chính trị hoặc nhân vật/sự kiện mốc khi được định nghĩa lần đầu. | - Dùng nhất quán ở đầu các ý liệt kê hoặc cụm danh từ ngắn (`2–5` từ).<br>- Không lồng chéo `***vừa đậm vừa nghiêng***` để giữ giao diện Markdown thanh thoát. |

---

### 2.2. Chuẩn hóa Markdown, Công thức LaTeX & Bảng biểu (`Deterministic Normalizer` — 0 LLM Call)
Sau lượt duyệt của LLM, một bộ lọc Python thuần thực hiện chuẩn hóa kỹ thuật:
1. **Bảo toàn khối nguồn đã kiểm chứng:** Trước khi polish hoặc chuẩn hóa, nhận diện các khối `TEXTSUM_PRESERVED_SOURCE` trong bản nháp và lưu nguyên byte nội dung cùng SHA-256. Thay nội dung bằng placeholder trong lúc biến đổi, sau đó khôi phục chính xác payload và xác minh hash trước khi xuất. LLM polisher và normalizer không sửa công thức hoặc bảng nằm trong khối này. Quy tắc đổi bảng nhiều cột thành bullet chỉ áp dụng cho bảng ngoài khối nguồn đã bảo vệ. Nếu payload sau khi khôi phục khác nguồn Phase 2 đã kiểm tra, Finish dừng ở bước chốt và yêu cầu tạo lại bản nháp.
2. **Phân cấp Heading chuẩn:** `#` duy nhất cho Tiêu đề bài tóm tắt, `##` cho các Phần/Chương/Đề mục lớn, `###` cho mục con; luôn có dòng trống trước và sau heading.
3. **Chuẩn hóa Công thức Toán:**
   - Trong phần có thể sửa, chuyển `\(...\)` về `$...$` và `\[...\]` về block `$$...$$` có dòng trống bao quanh.
   - Sửa các lỗi khoảng trắng sát dấu `$` khiến trình render Markdown không nhận diện được inline math.
4. **Chuẩn hóa Bảng biểu:**
   - Kiểm tra cấu trúc hàng và dòng phân cách `| :--- |` ở các bảng ngoài khối bảo vệ.
   - Giữ dạng bảng khi phù hợp và có tối đa sáu cột. Chuyển bảng còn lại thành danh sách nếu giữ được giá trị và quan hệ hàng/cột. Trường hợp không xác định được cấu trúc cần xem xét trước khi xuất.

---

### 2.3. Cổng Kiểm tra Rò rỉ `ship` Register Audit & Quyết định Mã trạng thái (`Final Gatekeeper`)

Học hỏi trực tiếp từ cơ chế `jspace.py ship FILE` của skill `j-space`, trước khi xuất bản `pyramid/FINAL_SUMMARY.md`, hệ thống chạy cổng kiểm tra chốt chặn cuối cùng:

#### A. Danh sách Kiểm tra tại Cổng `ship` Audit
1. **Quét & Xóa Ký hiệu Nội bộ (`Zero Inner-Register Leakage`):**
   - Xóa sạch mọi comment truy vết `<!-- source: L2_... -->`.
   - Phát hiện các mã quản lý nội bộ còn sót như `✓01`, `?02`, `[FORMULA_02_A]`, `[TABLE_01_A]` và `REQ_01`. Nhận diện ngữ cảnh LaTeX, code và khối bảo vệ trước khi kiểm tra. Giữ ký hiệu toán có nghĩa trong công thức.
2. **Kiểm tra Độ dài & Mật độ Định dạng Cuối cùng:**
   - Đếm trên nội dung `FINAL_SUMMARY.md` theo đơn vị từ hoặc token và giữ đúng khoảng trong constitution. Nếu bản biên tập vượt cận, thử bản đã duyệt sau chuẩn hóa và kiểm tra lại trước khi công bố.
   - Kiểm tra tỷ lệ `*in nghiêng*` và tính cân bằng 100% của cặp dấu `$` / `$$`.

#### B. Bảng Quyết định Mã trạng thái Sản phẩm (`Status Code 0..5`)

| Mã `status_code` | Tên trạng thái | Điều kiện Quyết định Chính thức |
| :---: | :--- | :--- |
| **`0`** | Không tóm tắt được | Đã chặn ở Phase 1: Nội dung sau lọc rác quá ngắn (`< 150` từ) hoặc toàn ký tự vô nghĩa. |
| **`1`** | Lỗi độ dài | Phase 1 chặn do độ dài nguồn, hoặc bản dự phòng của Finish chỉ còn lỗi độ dài. |
| **`2`** | **Thành công** | Bản cuối qua mọi kiểm tra bắt buộc và không có cảnh báo. |
| **`3`** | **Thành công kèm cảnh báo** | Bản cuối qua mọi kiểm tra bắt buộc và có cảnh báo, chẳng hạn Finish dùng lại một đoạn đã duyệt sau khi loại bản biên tập. |
| **`4`** | Lỗi đọc file / OCR | Đã chặn ở Phase 1: File đầu vào hỏng, sai định dạng (không phải `.txt`/`.pdf`), hoặc module OCR thất bại. |
| **`5`** | Lỗi hệ thống / model | Có lỗi toàn vẹn, lỗi thực thi hoặc lỗi bắt buộc khiến hệ thống không tạo được bản cuối hợp lệ. |

Finish ghi bản cuối và report trước khi chuyển ledger sang `FINISH_COMPLETE`. Trường `finish_status_code` lưu mã sản phẩm của Finish. Job `SUMMARY_REVIEW` chưa có mã công bố cuối. [Điểm vào, trạng thái và phục hồi](../Implementation/phase3_finish_plan.md#1-hợp-đồng-tích-hợp)
