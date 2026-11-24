# Thiết kế Chi tiết Phase 3: `Finish` (Tinh chỉnh Văn phong, Định dạng Markdown & Chốt chặn Xuất xưởng)

- **Ngày tạo:** 19/11/2026
- **Phiên bản:** v1.0
- **Tài liệu Master:** [multi_agent_workflow_19_11_26.md](./multi_agent_workflow_19_11_26.md)
- **Tài liệu Bộ nhớ Tĩnh:** [static_memory_design_19_11_26.md](./static_memory_design_19_11_26.md)

---

## 1. Mục tiêu của Phase `Finish`

Nhận bản tóm tắt `L4_draft` đã được kiểm chứng từ Phase `Summary` cùng bộ nhớ tĩnh (`01_TASK_CONSTITUTION.md`, `02_DOMAIN_GLOSSARY_AND_ARC.md` và các mục `Importance Candidates` từ `L2`), Phase `Finish` thực hiện các bước hoàn thiện cuối cùng để tạo ra file `pyramid/FINAL_SUMMARY.md` và đóng gói phản hồi API:
1. **Chuẩn hóa văn phong tự nhiên, đúng sắc thái của 3 thể loại sách** (Chính trị, Bình dân/Truyện, Công thức toán).
2. **Áp dụng quy tắc nhấn mạnh (`*in nghiêng*`, `**in đậm**`) hài hòa** và chuẩn hóa định dạng Markdown / LaTeX / Bảng biểu.
3. **Chạy cổng kiểm tra rò rỉ `ship` Register Audit** và quyết định **Mã trạng thái sản phẩm (`status_code: 0..5`)**.

```mermaid
flowchart LR
    IN["Nhận L4_verified + 01_TASK_CONSTITUTION.md\n+ 02_DOMAIN_GLOSSARY_AND_ARC.md\n+ L2 Importance Candidates"] --> F1["Bước 3.1: Unified Tone Polisher & Importance Typography Agent\n(Làm mượt giọng văn + Gắn *in nghiêng* 5-8% & **in đậm** cấu trúc)"]
    F1 --> F2["Bước 3.2: Deterministic Markdown, Table & LaTeX Normalizer\n(Chuẩn hóa $, $$, bảng pipe-table, phân cấp heading)"]
    F2 --> F3["Bước 3.3: J-Space 'ship' Register Audit & Final Gatekeeper\n(Quét rò rỉ ký hiệu nội bộ, kiểm tra độ dài cuối & Gán Status Code 0..5)"]
    F3 --> OUT["Xuất pyramid/FINAL_SUMMARY.md\n& Trả JSON Response qua API"]
```

---

## 2. Chi tiết Các Quy trình Thuật toán trong Phase `Finish`

### 2.1. Hợp nhất Tinh chỉnh Văn phong & Định dạng Nhấn mạnh (`Unified Tone & Typography Pass`)
Để tiết kiệm 50% số lần gọi LLM trên GPU T4 ở Phase `Finish` mà vẫn đảm bảo câu chữ và định dạng hòa quyện tự nhiên, bước làm mượt văn phong và gắn `*in nghiêng*` / `**in đậm**` được hợp nhất trong **1 lượt duyệt theo từng mục (Section-by-Section Polish & Emphasize)**:

#### A. Quy chuẩn Giọng văn theo 3 Thể loại Sách (`Tone Profile`)
- **Chính trị (`political` — `formal_objective`):**
  - Câu văn chuẩn mực, khách quan, lập luận chặt chẽ; sử dụng chính xác thuật ngữ trong `02_DOMAIN_GLOSSARY_AND_ARC.md`; tuyệt đối không thêm bình luận cảm tính ngoài nguyên tác.
- **Bình dân / Truyện (`general_fiction` — `narrative_engaging`):**
  - Văn phong tự nhiên, mạch kể cuốn hút, chuyển ý mềm mại; làm nổi bật diễn biến tâm lý/xung đột và rút ra đại ý/bài học câu chuyện một cách sâu sắc.
- **Công thức toán (`math_technical` — `technical_precise`):**
  - Diễn giải gãy gọn, rõ ràng; mỗi công thức LaTeX được dẫn dắt tự nhiên trong câu (nêu rõ ý nghĩa biến số theo `02_DOMAIN_GLOSSARY_AND_ARC.md`).
- **Khử văn phong máy móc:** Xóa bỏ hoàn toàn các cụm lặp kiểu *"In this chunk..."*, *"This section summarizes..."*, *"According to the provided text..."*.

#### B. Quy tắc Đánh giá Độ quan trọng & Gắn `*In nghiêng*` / `**In đậm**`
Hệ thống thừa kế danh sách `## 3. Importance Candidates` đã được chắt lọc sẵn ở tầng `L2` và áp dụng bộ quy tắc định lượng rõ ràng:

| Định dạng | Đối tượng Áp dụng | Quy tắc Mật độ & Kiểm soát |
| :--- | :--- | :--- |
| **`*In nghiêng (Italics)*`** | **Chỗ quan trọng cốt lõi cần người đọc đặc biệt chú ý:**<br>- Đại ý / thông điệp đắt giá rút ra từ câu chuyện.<br>- Luận điểm trung tâm hoặc mệnh đề kết luận quan trọng nhất của mục.<br>- Trích dẫn nguyên văn mang tính biểu tượng. | - Chỉ chọn **1–2 câu hoặc mệnh đề ngắn** đắt giá nhất trong mỗi mục.<br>- Tổng số từ in nghiêng nằm trong khoảng **`3% – 8%`** tổng số từ (không bao giờ in nghiêng cả một đoạn văn dài). |
| **`**In đậm (Bold)**`** | **Quy tắc cấu trúc phụ trợ (`Structural & Key Terms`):**<br>- Từ khóa/nhãn mở đầu danh sách bullet (`- **Luận điểm / Khái niệm:** ...`).<br>- Tên định lý toán học (**Theorem / Lemma**), học thuyết chính trị hoặc nhân vật/sự kiện mốc khi được định nghĩa lần đầu. | - Dùng nhất quán ở đầu các ý liệt kê hoặc cụm danh từ ngắn (`2–5` từ).<br>- Không lồng chéo `***vừa đậm vừa nghiêng***` để giữ giao diện Markdown thanh thoát. |

---

### 2.2. Chuẩn hóa Markdown, Công thức LaTeX & Bảng biểu (`Deterministic Normalizer` — 0 LLM Call)
Sau lượt duyệt của LLM, một bộ lọc Python thuần thực hiện chuẩn hóa kỹ thuật:
1. **Phân cấp Heading chuẩn:** `#` duy nhất cho Tiêu đề bài tóm tắt, `##` cho các Phần/Chương/Đề mục lớn, `###` cho mục con; luôn có dòng trống trước và sau heading.
2. **Chuẩn hóa Công thức Toán:**
   - Chuyển mọi `\(...\)` còn sót về `$...$` và `\[...\]` về block `$$...$$` có dòng trống bao quanh.
   - Sửa các lỗi khoảng trắng sát dấu `$` khiến trình render Markdown không nhận diện được inline math.
3. **Chuẩn hóa Bảng biểu:**
   - Kiểm tra cấu trúc dòng phân cách `| :--- |` của mọi bảng Markdown.
   - Đảm bảo bảng chỉ được giữ dạng bảng khi có $\le 6$ cột và chứa thông tin đối chiếu cốt lõi; các bảng bị lỗi cột được tự động chuyển về danh sách bullet sạch.

---

### 2.3. Cổng Kiểm tra Rò rỉ `ship` Register Audit & Quyết định Mã trạng thái (`Final Gatekeeper`)

Học hỏi trực tiếp từ cơ chế `jspace.py ship FILE` của skill `j-space`, trước khi xuất bản `pyramid/FINAL_SUMMARY.md`, hệ thống chạy cổng kiểm tra chốt chặn cuối cùng:

#### A. Danh sách Kiểm tra tại Cổng `ship` Audit
1. **Quét & Xóa Ký hiệu Nội bộ (`Zero Inner-Register Leakage`):**
   - Xóa sạch mọi comment truy vết `<!-- source: L2_... -->`.
   - Kiểm tra đảm bảo **0%** mã quản lý nội bộ (`✓01`, `?02`, `[FORMULA_02_A]`, `[TABLE_01_A]`, `REQ_01`, ký hiệu tốc ký `⇒`, `⟹`, `∴`) còn xuất hiện trong văn bản người dùng đọc.
2. **Kiểm tra Độ dài & Mật độ Định dạng Cuối cùng:**
   - Đếm `final_word_count` trên `FINAL_SUMMARY.md` và đối chiếu với `[target_word_min, target_word_max]` trong `01_TASK_CONSTITUTION.md` (cho phép biên dung sai nhẹ $\pm 10\%$ sau khi polish).
   - Kiểm tra tỷ lệ `*in nghiêng*` và tính cân bằng 100% của cặp dấu `$` / `$$`.

#### B. Bảng Quyết định Mã trạng thái Sản phẩm (`Status Code 0..5`)

| Mã `status_code` | Tên trạng thái | Điều kiện Quyết định Chính thức |
| :---: | :--- | :--- |
| **`0`** | Không tóm tắt được | Đã chặn ở Phase 1: Nội dung sau lọc rác quá ngắn (`< 150` từ) hoặc toàn ký tự vô nghĩa. |
| **`1`** | Lỗi độ dài | Đã chặn ở Phase 1 (đầu vào vượt ngưỡng tối đa) **HOẶC** ở cuối Phase 3: `final_word_count` vẫn lệch quá xa khoảng `[target_word_min, target_word_max]` (vượt ngoài biên dung sai) dù đã qua vòng lặp 3-Strike Refiner. |
| **`2`** | **Thành công** | Vượt qua 100% kiểm tra ở cả 3 Phase và cổng `ship`, không có bất kỳ lỗi `?NN` nào tồn đọng và không có cảnh báo trong `03_PROGRESS_AND_STRIKES.md`. |
| **`3`** | **Thành công kèm cảnh báo** | Sinh được `FINAL_SUMMARY.md` hoàn chỉnh, đạt cổng `ship`, nhưng trong `03_PROGRESS_AND_STRIKES.md` có ghi nhận cảnh báo nhẹ (VD: một số trang PDF scan quá mờ bị skip, hoặc 1 mục phụ chạm Strike 3 / độ dài nằm ở biên dung sai $\pm 10\%$). |
| **`4`** | Lỗi đọc file / OCR | Đã chặn ở Phase 1: File đầu vào hỏng, sai định dạng (không phải `.txt`/`.pdf`), hoặc module OCR thất bại. |
| **`5`** | Lỗi hệ thống / Model | Đã chặn ở Phase 1/2/3: vLLM API timeout/mất kết nối hoặc tỷ lệ chunk subagent thất bại `> 20%`. |
