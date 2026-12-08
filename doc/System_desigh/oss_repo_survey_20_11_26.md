# Khảo sát Các Open-Source Repo Liên quan & Bài học Cải tiến Hệ thống

- **Ngày tạo:** 20/11/2026
- **Mục tiêu:** Tổng hợp các repo mã nguồn mở tiêu biểu trong lĩnh vực xử lý PDF phức tạp, tách cấu trúc sách, chunking bảo toàn công thức/bảng và tóm tắt sách dài bằng Multi-Agent/Map-Reduce; từ đó rút ra các cải tiến kỹ thuật cụ thể cho Phase 1, Phase 2 và Phase 3 của dự án.

[Khảo sát bổ sung riêng cho Phase 2 ngày 25/11/2026](./phase2_summary_survey.md) đối chiếu các hệ thống gộp, sản phẩm trích dẫn và nghiên cứu đánh giá mới hơn với thuật toán v2.

---

## 1. Bảng Tổng hợp Các Repo Đã Khảo sát

| Nhóm Bài toán | Repo / Dự án Tiêu biểu | Điểm Mạnh Kỹ thuật Học hỏi được |
| :--- | :--- | :--- |
| **Tách Cấu trúc Sách & Indexing Không Vector** | **`VectifyAI/PageIndex`**<br>*(Vectorless Hierarchical Tree Index)* | - Không cắt mù PDF thành chunk phẳng.<br>- Quét **20 trang đầu tiên tìm Mục lục in (Printed TOC)** + đọc **PDF Outline (`get_toc`)**, sau đó dùng LLM/heuristic ánh xạ TOC thành cây chương/mục theo dải trang trước khi chia nhỏ.<br>- Khi không có TOC, dùng layout-to-outline heuristic để dựng pseudo-TOC tree. |
| **PDF Parsing, Header/Footer & Toán/Bảng** | **`pymupdf4llm`**, **`DS4SD/docling`**, **`VikParuchuri/marker`** | - **`pymupdf4llm`:** Dùng **Font-Size Histogram (`IdentifyHeaders`)** trên toàn PDF (cỡ chữ phổ biến nhất = body text; cỡ lớn hơn/in đậm = Heading H1/H2/H3) — chạy CPU 0 VRAM cực nhanh.<br>- **`docling` / `marker`:** Lọc header/footer bằng **vùng tọa độ lề trang (`bounding-box margins` top/bottom ~7%)** thay vì chỉ so sánh chuỗi thuần túy; `marker` chuyên xử lý công thức LaTeX cho PDF khoa học. |
| **Chunking Bảo toàn Bảng, Công thức & Ngữ cảnh** | **`Unstructured-IO/unstructured`**, **`verloop/md2chunks`**, **`datapizza-labs/contextual-retrieval-experiments`** | - **`unstructured`:** Coi Bảng (`Table`) và Công thức là phần tử nguyên tử; có cơ chế **`repeat_table_headers=True`** (tự động lặp lại dòng tiêu đề bảng nếu một bảng quá lớn buộc phải tách qua 2 chunk).<br>- **`md2chunks` / Contextual Retrieval:** Dùng **Markdown AST** (như `markdown-it-py`) để parse khối chuẩn xác và chèn **Header Inheritance + Situational Preface** vào đầu mỗi chunk. |
| **Map-Reduce & Độ Mạch lạc Tóm tắt Sách Dài** | **`Godskid89/LLM_MapReduce`**, **`lilakk/BooookScore`**, **`richawo/chain-of-density`** | - **`LLM_MapReduce`:** Tầng **`Collapse` linh hoạt** theo ngưỡng token thực tế + giao thức thông tin có cấu trúc giữa các tầng.<br>- **`BooookScore`** mô tả tám nhóm lỗi mạch lạc. Dự án tham khảo để kiểm tra tính nhất quán, đoạn chuyển và các tình tiết bị bỏ sót. [Bài báo BooookScore](https://arxiv.org/abs/2310.00785)<br>- **`Chain-of-Density (CoD)`:** Nén câu chữ thừa để tăng mật độ thực thể/luận điểm mà **không làm phình tổng độ dài**. |

---

## 2. Các Cải tiến Cụ thể Áp dụng ngay vào Hệ thống của Chúng ta

### 2.1. Nâng cấp cho Phase 1 (`Process`) — Đưa vào `phase1_process_impl_20_11_26.md`
1. **Lọc Header/Footer theo Tọa độ Bounding-Box kết hợp Tần suất (`docling` + `pymupdf4llm`):**
   - Trong `FastPDFExtractor` (dùng `PyMuPDF`), ngoài việc so sánh tần suất dòng lặp $\ge 40\%$, ta lọc trực tiếp các text block nằm cố định ở mép trên (`y0 < 0.07 * page_height`) hoặc mép dưới (`y1 > 0.93 * page_height`) lặp qua nhiều trang. Điều này xử lý sạch các header có số trang hoặc tiêu đề chương thay đổi theo trang chẵn/lẻ.
2. **Nhận diện Cấp Tiêu đề bằng Font-Size Histogram (`pymupdf4llm`):**
   - Khi đọc PDF text-layer ở *Fast Path* (ví dụ file PDF chưa có đánh dấu `#`), quét nhanh phân bố `(font_size, is_bold)` trên toàn sách trong `< 0.2s` để xác định `body_font_size` (mode) và nâng các dòng có `font_size > body_font_size` hoặc `bold` đứng độc lập thành `#` / `##` / `###` Markdown trước khi đưa vào `TwoTierStructureExtractor`.
3. **Quét Mục lục Đầu sách + PDF Outline (`VectifyAI/PageIndex`):**
   - Bổ sung vào Tầng 1 của `TwoTierStructureExtractor`: Ưu tiên kiểm tra `doc.get_toc()` (PDF Bookmarks) **và** quét 20 trang đầu tiên tìm `Table of Contents` để trích xuất danh sách tên chương chuẩn, giúp đối chiếu và bắt chính xác ranh giới chương trong thân sách (đặc biệt hữu ích cho truyện và sách chính trị không đánh số `Chapter`).
4. **Xử lý Bảng Quá Khổ (`repeat_table_headers` từ `unstructured`):**
   - Trong `SmallContextL0Chunker`, nếu gặp một bảng Markdown đơn lẻ vượt quá ngưỡng `MAX_CHUNK_WORDS`, thay vì để nguyên thành chunk khổng lồ làm tràn context Qwen3-4B/8B, thuật toán tách bảng theo nhóm dòng và **tự động lặp lại 2 dòng header (`| Col |` + `| --- |`)** vào đầu phần bảng tiếp theo.

### 2.2. Nâng cấp cho Phase 2 (`Summary`) — Đưa vào `phase2_summary_design_19_11_26.md`
1. **Tiêu chí Kiểm tra Mạch lạc Chuyển tiếp (`BooookScore Coherence Check`):**
   - Bổ sung vào Rubric của `SummaryCheckerAgent` một hạng mục kiểm tra chuyên biệt cho sách dài: rà soát **Entity/Symbol Consistency** (không trôi tên nhân vật/ký hiệu toán), **Transition Smoothness** (không chuyển ý đột ngột giữa 2 chương/mục liền kề) và **Unresolved Thread Check** (không bỏ lửng tình tiết/bài toán đã mở ở đầu bài).
2. **Kỹ thuật Nén Giữ Ý (`Chain-of-Density Compression`) cho Mode 1 & Refiner:**
   - Khi chạy **Mode 1 (`quick_overview`, 200–450 từ)** hoặc khi `TargetedRefinerAgent` gặp tình huống *"thiếu ý `REQ_01` nhưng số từ đã sát trần `max_words`"*, prompt hướng dẫn model hợp nhất câu văn rườm rà và thay thế từ nối thừa bằng thông tin/công thức còn thiếu thay vì kéo dài thêm số từ.

---

## 3. Tham khảo Triển khai Thực tế (Cấu hình Thư viện Phase 1)
Từ khảo sát trên, bộ thư viện tối ưu cho Phase 1 trên môi trường CPU/GPU nhẹ của chúng ta gồm:
- **`pymupdf` (`fitz`) + `pymupdf4llm` (hoặc logic Font-Size Histogram tự viết trên `fitz`):** Xử lý Fast Path PDF siêu nhanh, 0 VRAM, lấy được cả `get_toc()`, tọa độ bounding-box `y0/y1` và cỡ chữ từng span.
- **`markdown-it-py` (hoặc Block State-Machine Parser):** Đảm bảo không cắt đôi bảng và block `$$...$$`.
- **`PluggableOCRAdapter`:** Tách riêng để cắm `marker` / `MinerU` / API OCR ngoài cho PDF scan hoặc PDF toán vỡ text-layer.
