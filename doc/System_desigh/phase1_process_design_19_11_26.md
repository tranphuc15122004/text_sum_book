# Thiết kế Chi tiết Phase 1: `Process` (Chuẩn bị Dữ kiện, Ràng buộc & Cấu hình Checker)

- **Ngày tạo:** 19/11/2026
- **Phiên bản:** v1.0
- **Tài liệu Master:** [multi_agent_workflow_19_11_26.md](./multi_agent_workflow_19_11_26.md)
- **Tài liệu Bộ nhớ Tĩnh:** [static_memory_design_19_11_26.md](./static_memory_design_19_11_26.md)
- **Tài liệu Thiết kế Triển khai (Low-Level Implementation):** [../Implementation/phase1_process_impl_20_11_26.md](../Implementation/phase1_process_impl_20_11_26.md)
- **Kế hoạch thực hiện** [Phase 1 với Qwen3-4B](../Implementation/phase1_process_plan_21_11_26.md)
- Process v2 đã triển khai theo cấu hình opt-in. `SummaryOrchestrator` hiện yêu cầu handoff v2 với manifest chương và kế hoạch theo ngân sách từng node. [Hợp đồng bàn giao v2](./adaptive_pyramid_design.md#4-hợp-đồng-bàn-giao)

---

## 1. Mục tiêu của Phase `Process`

Nhận đầu vào thô của người dùng (`file .txt/.pdf`, `mode` 1/2/3, `user_prompt`, `category_hint`) và chuyển thành dữ kiện có cấu trúc trong Static Memory cho `Summary` và `Finish`. Cấu hình phát triển đầu tiên dùng Qwen3-4B.

```mermaid
flowchart TD
    IN["Input: File (.txt/.pdf), Mode (1/2/3), user_prompt, category_hint"] --> S1["1.1 Input Guard & Ingestion/OCR Router"]
    S1 -- "File hỏng / OCR lỗi" --> ST4["Trả Status 4: Lỗi đọc file / OCR"]
    S1 --> S2["1.2 Deterministic Noise Cleaner\n(Khử Header/Footer, lặp đề mục, bảo vệ LaTeX/Bảng)"]
    S2 -- "Nội dung sạch < ngưỡng tối thiểu" --> ST0["Trả Status 0: Không tóm tắt được"]
    S2 -- "Vượt ngưỡng trang/từ tối đa" --> ST1["Trả Status 1: Lỗi độ dài"]
    S2 --> S3["1.3 Hybrid Category Profiler & 2-Tier Structure Extractor"]
    S3 --> S4["1.4 Small-Context L0 Chunker & Initial Glossary Seeder"]
    S4 --> S5["1.5 Constraint Quantifier & Checker Rubric Builder\n(Xử lý ưu tiên user_prompt vs Mode)"]
    S5 --> OUT["Ghi bộ nhớ 00..03 và pyramid/L0_chunks/\nV2 ghi thêm chapter_manifest.json và pyramid_plan.json"]
```

---

## 2. Chi tiết Các Quy trình Thuật toán trong Phase `Process`

### 2.1. Input Guard & Ingestion / OCR Router
1. **Kiểm tra hợp lệ ban đầu.** Process nhận `.txt`, `.md` và `.pdf` với `mode` thuộc 1, 2 hoặc 3. Tệp sai định dạng hoặc PDF không đọc được trả mã `4`. TXT hoặc Markdown rỗng trả mã `0` sau khi làm sạch. Giới hạn độ dài đầu vào áp dụng trên số từ đã làm sạch.
2. **Định tuyến trích xuất văn bản:**
   - **TXT và Markdown.** Đọc UTF-8 có hỗ trợ BOM. Nếu giải mã thất bại, đọc bằng CP1252 và ghi cảnh báo.
   - **File `.pdf`:** Kiểm tra từng trang xem có text-layer hợp lệ hay không:
     - *Fast Path (0 VRAM):* Nếu `has_text_layer = True` và tỷ lệ ký tự lỗi thấp → trích xuất văn bản theo block tọa độ (giữ đúng thứ tự đọc đa cột) và chuyển sang Markdown sơ bộ.
     - *OCR Path (Module tách biệt):* Nếu là PDF scan (`has_text_layer = False`) hoặc PDF toán học có nhiều công thức/bảng bị vỡ glyph → đẩy qua **OCR Adapter** (API bên thứ 3 hoặc engine OCR nhẹ tách biệt) để nhận về **Markdown + LaTeX (`$...$` / `$$...$$`) + Bảng Markdown**.

---

### 2.2. Thuật toán Làm sạch Nhiễu (`Deterministic Noise Cleaner` — 0 LLM Call)
Xử lý trực tiếp dữ liệu bẩn bằng thuật toán Python trước khi chạm tới LLM:
1. **Khử Running Headers / Footers & Số trang:**
   - Lấy 2 dòng đầu và 2 dòng cuối mỗi trang PDF, chuẩn hóa chữ số thành `<NUM>`.
   - Mọi mẫu dòng lặp lại trên **$\ge 40\%$ số trang** hoặc dòng chỉ chứa số trang độc lập (`Page 15`, `- 15 -`) đều bị loại bỏ.
2. **Khử Lặp Đề mục (Duplicate Headings):**
   - Xóa các tiêu đề chương/mục bị lặp lại liên tiếp ngay sau ngắt trang mà không có nội dung văn bản ở giữa.
3. **Nối dòng gãy & Bảo vệ Công thức / Bảng biểu:**
   - Gộp các dòng bị ngắt cứng giữa câu thành đoạn văn hoàn chỉnh.
   - **Khoanh vùng bảo vệ (Protected Zones):** Tuyệt đối không nối dòng bên trong block công thức `$$...$$`, bảng Markdown `|...|`, danh sách bullet hoặc khối trích dẫn.
   - Chuẩn hóa toàn bộ ký hiệu toán `\(...\)` → `$...$` và `\[...\]` → `$$...$$`.
4. **Kiểm tra Ngưỡng Độ dài Đầu vào:**
   - Nếu `clean_word_count < MIN_INPUT_WORDS` (mặc định `150` từ) hoặc tỷ lệ ký tự có nghĩa quá thấp → dừng job, trả **Status `0`** (*Không tóm tắt được*).
   - Nếu `clean_word_count > MAX_INPUT_WORDS` (mặc định `120.000` từ cho ngưỡng ~350 trang) → dừng job, trả **Status `1`** (*Lỗi độ dài*).

---

### 2.3. Nhận diện Thể loại (`Hybrid Category Profiler`) & Tách Cấu trúc Chương 2 Tầng
1. **Nhận diện 3 nhóm sách (`political`, `general_fiction`, `math_technical`):**
   - Nếu người dùng truyền `category_hint` $\neq$ `auto` → ưu tiên sử dụng và xác thực nhanh.
   - Nếu `category_hint == auto`:
     - *Bước thống kê:* Đo mật độ công thức LaTeX (`$`, `\frac`, `\sum`, `Theorem`, `Proof`) và bảng biểu. Nếu vượt ngưỡng → gán `math_technical`.
     - *Bước LLM (1 call ngắn):* Lấy 3 đoạn mẫu (đầu, giữa, cuối sách ~1.200 từ tổng cộng) gửi vào vLLM để phân loại chính xác thể loại + xác định `tone_profile` và trích xuất **Initial Glossary Seed** (các nhân vật/ký hiệu/thuật ngữ trung tâm ban đầu) ghi vào `02_DOMAIN_GLOSSARY_AND_ARC.md`.
2. **Tách cấu trúc Chương / Mục 2 Tầng (`2-Tier Structure Extractor`):**
   - **Tầng 1 (Deterministic):** Bắt PDF Outline/Bookmarks, Markdown Headings (`#`, `##`, `###`) hoặc regex tiêu đề chương (`PART I`, `Chapter 1`, `CHAPTER IV`, tiêu đề IN HOA đứng riêng).
   - **Tầng 2.** Với văn bản dài thiếu chương rõ ràng, tìm các điểm ngắt đoạn lớn (`***`, khoảng trống kép) cách nhau khoảng 3.000–4.500 từ. Đánh số các phần theo thứ tự nguồn và ghi `inferred_sections` để Chế độ 2 hiển thị đúng nguồn gốc cấu trúc.

---

### 2.4. Chia Chunk Đáy Tháp (`Small-Context L0 Chunker`)
- Chia nội dung từng `ChapterNode` thành các file `pyramid/L0_chunks/L0_chunk_{id}.md`:
  - **Ngân sách.** Đếm token của toàn bộ prompt sau khi áp dụng chat template và chừa token đầu ra. Thử mức 768 và 1.536 token thân chunk với Qwen3-4B. [Kế hoạch thực hiện](../Implementation/phase1_process_plan_21_11_26.md)
  - **Giữ cấu trúc nguồn.** Mỗi chunk thuộc một chương. Giữ nguyên công thức, chia bảng lớn theo hàng và lặp tiêu đề. Khối nguyên tử vượt trần được lưu nguyên văn với tham chiếu nguồn.
  - Ghi đầy đủ YAML Frontmatter cho từng file `L0_chunk_{id}.md` (`chapter_id`, `chapter_title`, `word_count`, `has_math`, `has_table`) và lập **Bảng chỉ mục Kim tự tháp (`Bidirectional Pyramid Index`)** vào `00_ACTIVE_LEDGER.md`.

---

### 2.5. Lượng hóa Ràng buộc, Giải quyết Xung đột & Dựng Cấu hình Checker (`01_TASK_CONSTITUTION.md`)

#### A. Thứ tự Ưu tiên khi `user_prompt` xung đột với `mode` (`Constraint Precedence Hierarchy`)
Khi người dùng nhập `user_prompt` có yêu cầu khác với mặc định của chế độ đã chọn (ví dụ: chọn `Mode 1` nhưng prompt ghi *"hãy tóm tắt khoảng 1000 từ tập trung vào công thức"*):
1. **Ưu tiên 1 (Bất biến):** Tính trung thực với nội dung sách + Chuẩn định dạng Markdown/LaTeX + Giới hạn an toàn hệ thống (`MAX_OUTPUT_WORDS`).
2. **Ưu tiên 2 (`user_prompt` Override):** Các yêu cầu cụ thể trong `user_prompt` về **trọng tâm nội dung (`Must-Cover Topics`)**, **đối tượng độc giả**, hoặc **độ dài mong muốn** sẽ ghi đè thông số mặc định của Mode (và được ghi chú tường minh vào `01_TASK_CONSTITUTION.md`).
3. **Ưu tiên 3 (Mặc định của Mode):** Các thông số baseline của Mode 1 / 2 / 3 cho những chiều không được chỉ định trong `user_prompt`.

#### B. Bảng Lượng hóa Ràng buộc ghi vào `01_TASK_CONSTITUTION.md`
- **Ngân sách độ dài (`Length Budget`):**
  - *Mode 1 (`quick_overview`):* `[200, 450]` từ (4 mục cố định).
  - *Mode 2 (`book_structure`).* Với `C` chương, cận dưới mặc định là `min(3500, max(1200, 85*C))` và cận trên là `min(5000, max(2000, 180*C))` từ. Process phân bổ theo trọng số nguồn và giữ thứ tự chương.
  - *Mode 3 (`synthesized_structure`).* Mặc định 800–1.600 từ khi nguồn có tối đa 30.000 từ, hoặc 1.200–2.500 từ khi nguồn dài hơn. Summary phân bổ ngân sách cho 4–7 mục sau khi có outline hợp lệ.
- **Danh sách Điều kiện Nội dung (`User Prompt Must-Haves`):** Tách `user_prompt` thành các mã kiểm tra `REQ_01`, `REQ_02`...
- **Lập tuyến pyramid.** V1 mô tả tuyến theo mode, số chương và số chunk trong constitution. V2 ghi đồ thị theo ngân sách token vào `pyramid/pyramid_plan.json`. [Thuật toán v2](./adaptive_pyramid_design.md#3-thuật-toán-lập-tuyến)
- **Cấu hình kiểm tra.** Process bàn giao giới hạn độ dài, yêu cầu cấu trúc, các mã `REQ_*` và cờ giữ bảng, công thức. Checker ngữ nghĩa và vòng sửa theo nguồn thuộc thiết kế Summary. [Thiết kế Checker](./phase2_summary_design_19_11_26.md#23-vòng-lặp-summarycheckeragent--3-strike-provenance-refiner)
