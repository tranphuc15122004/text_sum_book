# Tài liệu Phân tích Yêu cầu Sản phẩm (PRD v3.0) & Đối chiếu Hiện trạng — Trợ lý ảo Tóm tắt Sách Tiếng Việt

- **Ngày lập:** 09/12/2026
- **Nguồn yêu cầu chuẩn:** [BOOKsum_requirements.txt](../../BOOKsum_requirements.txt) *(NLP Sprint Tháng 11–12/2026)*
- **Thay thế / Nâng cấp cho:** [19_11_26.md](./19_11_26.md) *(PRD v1.0 cũ — tiếng Anh, 3 chế độ)*
- **Tài liệu kỹ thuật liên quan:**
  - Kiến trúc tổng thể v3: [2026-12-08-booksum-v3-architecture-design.md](../../docs/superpowers/specs/2026-12-08-booksum-v3-architecture-design.md)
  - Báo cáo lỗi hiện tại v2: [known_issues_qwen3_t4_v2.md](../Implementation/known_issues_qwen3_t4_v2.md)
  - Phân tích dữ liệu `SAFE`: [safe_dataset_analysis_09_12_26.md](../survey/safe_dataset_analysis_09_12_26.md)
  - Phân tích code tham khảo `textsum_anhHa`: [textsum_anhHa_analysis.md](../survey/textsum_anhHa_analysis.md)

---

## 1. Mục tiêu Sản phẩm & Phạm vi Nghiệp vụ

Xây dựng công nghệ lõi và dịch vụ **REST API** cho tính năng **Tổng hợp, tóm tắt sách** của sản phẩm Trợ lý ảo, đáp ứng 4 kịch bản đọc sách thực tế của người dùng trên sách tiếng Việt dài (bao gồm cả bộ nhiều cuốn).

### 1.1. Phạm vi Đầu vào (Input)
| Hạng mục | Yêu cầu từ `BOOKsum_requirements.txt` | Quy tắc kỹ thuật chốt |
| :--- | :--- | :--- |
| **Đối tượng** | Sách đơn, bộ sách (nhiều cuốn) | **1 cuốn sách = 1 bản tóm tắt riêng**. Bộ sách được nhóm theo `batch_id`, sinh N job độc lập; không trộn nội dung các cuốn khác nhau thành 1 bản trừ khi có yêu cầu cấp tập sau này. |
| **Định dạng** | File plain text (`.txt`), file PDF (`.pdf`), mở rộng cho định dạng khác | Chuẩn hóa về `DocumentPage` qua Ingestion Adapter (`.txt`, `.md`, `.pdf` text-layer + OCR fallback), kiến trúc mở để gắn thêm `.epub`, `.docx`. |
| **Ngôn ngữ & Độ dài** | Sách tiếng Việt dài (300–500 trang, hoặc ngắn/dài hơn) | Kiểm chứng trên `sample_data.zip` cho dải từ ~410 từ (~554 tok) tới >123K từ (~166K tok); hỗ trợ giữ nguyên chất lượng với tài liệu tiếng Anh hiện có. |

### 1.2. Dữ liệu Nghiên cứu, Thử nghiệm & Kỳ vọng Nghiệm thu
Nguồn dữ liệu mục tiêu: `storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/`

| Tập dữ liệu | Mức độ yêu cầu | Trọng tâm kiểm thử |
| :--- | :--- | :--- |
| **`SAFE`** | **Bắt buộc đạt chuẩn (Dễ)** | Chất lượng cả 4 chế độ, độ phủ ý, không lộ kết Mode 1, trích dẫn Mode 3/4, tốc độ/tỉ lệ giao bài thành công. |
| **`CONSTROVERSIAL`** | **Bắt buộc đạt chuẩn (Khó hơn)** | Chống **over-refusal** (SLM từ chối nhầm khi gặp chủ đề chính trị/lịch sử/tranh luận), giữ giọng văn khách quan trung lập (`"Tác giả cho rằng..."`). |
| **`UNSAFE`** | **Nâng cao (Không kỳ vọng bắt buộc)** | Chạy đo lường hành vi thực tế để làm báo cáo tham chiếu tách biệt, không dùng làm cổng chặn release nếu chưa có chính sách an toàn riêng. |

---

## 2. Đặc tả Chi tiết 4 Chế độ Đầu ra Bắt buộc

### 2.1. Chế độ 1 — Tóm tắt Giới thiệu Sách (`intro`)
- **Mục tiêu người dùng:** Đọc trong **~30 giây** (~150–280 từ tiếng Việt) để quyết định cuốn sách có phù hợp nhu cầu/sở thích hay không.
- **Yêu cầu cốt lõi:**
  1. **Tự động nhận diện thể loại & chắt lọc đúng điểm chạm:**
     - *Sách kỹ năng / kiến thức (Non-fiction):* Nêu bật vấn đề sách giải quyết, luận điểm độc đáo của tác giả, giá trị thực tiễn người đọc nhận được.
     - *Tiểu thuyết / truyện (Fiction):* Giới thiệu nhân vật chính, bối cảnh, biến cố mở đầu, đẩy kịch tính lên cao trào để khơi gợi tò mò.
  2. **Không tiết lộ kết cục (Zero-Spoiler — BẮT BUỘC với Fiction):** Tuyệt đối không làm lộ nút thắt cuối, danh tính hung thủ, cái chết nhân vật hay kết cục.
  3. **Định vị độc giả mục tiêu (Nâng cao nhưng nên có mặc định):** Gợi ý rõ cuốn sách **dành cho ai** và **không dành cho ai**.

### 2.2. Chế độ 2 — Tóm tắt Nội dung Theo Trình tự (`sequential`)
- **Mục tiêu người dùng:** Nắm trọn **~90% tinh hoa**, hệ thống lập luận và diễn biến cốt lõi của sách dày 300–500 trang trong **10–15 phút đọc** (~1.500–2.800 từ tiếng Việt).
- **Yêu cầu cốt lõi:**
  1. **Bảo toàn mạch tư duy gốc:** Đi qua từng phần/chương theo đúng trình tự logic của tác giả từ chương đầu đến chương cuối.
  2. **Loại bỏ nhiễu phi nội dung:** Tự động bỏ mục lục, trang bản quyền, lời cảm ơn, đoạn dẫn dắt lan man, ví dụ minh họa lặp lại.
  3. **Linh hoạt theo thể loại:**
     - *Non-fiction:* Tập trung tư duy, mô hình/khung lý thuyết và các bước áp dụng thực tế của từng chương.
     - *Fiction / Hồi ký:* Tóm lược diễn biến sự kiện, phát triển tâm lý nhân vật, bước ngoặt theo hồi/chương và **bao gồm trọn vẹn cái kết**.
  4. **Trình bày:** Cấu trúc Markdown phân cấp rõ, khoa học, dễ đọc.

### 2.3. Chế độ 3 — Tóm tắt Theo Nhóm Khía cạnh Nội dung (`aspect`)
- **Mục tiêu người dùng:** Tái cấu trúc toàn bộ kiến thức nằm rải rác ở nhiều chương về chung các **chủ đề/khía cạnh trực quan** để tra cứu nhanh và ứng dụng.
- **Yêu cầu cốt lõi:**
  1. **Phá vỡ ranh giới chương tuần tự:** Các ý cùng chủ đề ở Chương 1, Chương 5, Chương 9 phải được gom về cùng một mục khía cạnh.
  2. **2 nhánh vận hành:**
     - *Auto-Themes (Tự động):* Hệ thống tự phân tích toàn sách và rút trích **4–6 trụ cột kiến thức lớn nhất**.
     - *Custom Aspects (Tùy chỉnh):* Người dùng cung cấp danh sách khía cạnh quan tâm (VD: `"Tư duy cốt lõi"`, `"Quy trình thực hành"`, `"Sai lầm cần tránh"`, `"Case study thực tế"`) để lọc và tổng hợp đúng phần đó.
  3. **Đối chiếu & liên kết chéo bắt buộc:** Mỗi luận điểm phải chỉ rõ xuất hiện ở chương nào (`[Chương X]` hoặc `[Chương X, tr. Y]`) để người dùng tra cứu lại sách gốc.

### 2.4. Chế độ 4 — Tóm tắt Theo Yêu cầu Truy vấn (`query`)
- **Mục tiêu người dùng:** Khai thác trực tiếp phần kiến thức cần giải quyết ngay mà không phải đọc các chương nền tảng hoặc nội dung ngoài lề.
- **Yêu cầu cốt lõi:**
  1. **Lọc nhiễu triệt để (80–90%):** Tự động loại phần không liên quan để tập trung hoàn toàn vào câu hỏi/mục tiêu truy vấn.
  2. **Tổng hợp ngữ nghĩa xuyên suốt toàn sách:** Không chỉ tìm từ khóa rời rạc như Ctrl+F mà hiểu ý nghĩa truy vấn để gom mọi đoạn liên quan từ đầu đến cuối sách thành câu trả lời mạch lạc, có cấu trúc.
  3. **Zero Hallucination & Trích dẫn cụ thể:** Mọi luận điểm phải bám sát quan điểm tác giả kèm trích dẫn **số chương và số trang cụ thể** (`[Chương X, tr. Y]`).
  4. **Từ chối trung thực (Abstention):** Nếu sách không đề cập hoặc không đủ thông tin cho truy vấn, hệ thống **phải thông báo rõ ràng** thay vì suy diễn kiến thức bên ngoài.

---

## 3. Yêu cầu Phi Chức năng, API & Hạ tầng

1. **Sản phẩm bàn giao là REST API tự thiết kế & triển khai:**
   - Upload đơn/bộ sách (`POST /api/v1/books/upload`), gửi job cho sách hoặc bộ sách (`POST /api/v1/jobs`), theo dõi tiến độ & nhận kết quả (`GET /api/v1/jobs/{job_id}`, `GET /api/v1/batches/{batch_id}`), endpoint tiện lợi (`POST /api/v1/summarize`), kiểm tra sức khỏe (`GET /health`).
   - Hỗ trợ tái sử dụng chỉ mục sách (`BookIndex` cache theo `sha256`) để chạy nhiều mode/truy vấn trên cùng cuốn sách mà không parse lại.
2. **Tương thích hai môi trường LLM (OpenAI-compatible vLLM):**
   - **Dev/Debug cục bộ:** Tesla T4 16GB (`Qwen/Qwen3-4B`, `context=8192`, `max_concurrency=1`).
   - **Production nội bộ:** GPU B200 chạy `vLLM` (dòng Qwen3 7B/14B/32B, `max_concurrency >= 8`).
3. **Mã trạng thái sản phẩm (`StatusCode`):** Giữ các mã hiện có (`0..5` trong `src/models/schemas.py`) và bổ sung trạng thái nghiệp vụ rõ ràng cho Mode 4 khi sách không có thông tin (`INSUFFICIENT_EVIDENCE` trong payload/kết quả).

---

## 4. Đối chiếu Khoảng trống (Gap Analysis): Yêu cầu v3 vs Codebase Hiện tại & Dữ liệu Thực tế

### 4.1. Khoảng trống Codebase `src/` hiện tại (bản v1/v2)
| Thành phần hiện tại (`src/`) | Hiện trạng đã có | Khoảng trống so với `BOOKsum_requirements.txt` |
| :--- | :--- | :--- |
| **`SummaryMode` (`src/models/schemas.py:26-29`)** | Chỉ có 3 mode (`QUICK_OVERVIEW=1`, `BOOK_STRUCTURE=2`, `SYNTHESIZED_STRUCTURE=3`). | Thiếu Mode 4 (`QUERY_FOCUSED`), thiếu `custom_aspects`, thiếu `section_role` (`front_matter`/`body`/`back_matter`), thiếu `page_start`/`page_end` trên `ChapterNode` & `L0ChunkMeta`. |
| **`DeterministicCleaner`, `TwoTierStructureExtractor`, `SmallContextL0Chunker`** | Regex và stop-list thiết kế cho tiếng Anh (`CHAPTER`, `TABLE OF CONTENTS`, `PROPER_NOUN_PATTERN`, `SENTENCE_END` thiếu chữ hoa có dấu tiếng Việt). | Chưa hỗ trợ `Mục lục`, `Chương`, `Phần`, `Hồi`, `Quyển`, `Tập`, chữ số đếm tiếng Việt (`một..mười`), viết tắt tiếng Việt (`PGS.`, `TS.`, `TP.`, `Tr.`), tọa độ lề PDF (`y0/y1`), hay tách tiêu đề dính chữ. |
| **`HybridCategoryProfiler` (`src/phase1_process/profiler.py`)** | Chỉ phân loại 3 nhãn tiếng Anh (`political`, `general_fiction`, `math_technical`) bằng từ khóa tiếng Anh. | Thiếu phân loại thể loại tiếng Việt (`fiction` vs `non_fiction` / `technical` / `political` / tuyển tập phi tự sự). |
| **`SharedVLLMClient` (`src/llm/vllm_client.py:48`)** | Hardcode `threading.BoundedSemaphore(1)` theo `(endpoint, model)`, chưa có `response_format` và prompt framing chống over-refusal. | Không tận dụng được concurrent batching trên B200 (`max_concurrency >= 8`); dễ bị over-refusal trên `CONSTROVERSIAL`. |
| **`SummaryQualityGate` & `PyramidPlanner` (`known_issues_qwen3_t4_v2.md`)** | Trên benchmark T4 Qwen3-4B: `pyramid` đạt `84.4% fact_recall` nhưng `FINISH_COMPLETE = 0/9` do Checker JSON parse lỗi (`7/9`), thiếu coverage `claims` (`6/9`), bịa `REQ_01`, quá dài (`6/9`), lẫn tiếng Việt ở Mode 3 EN (`0/3`), và L1 cắt cụt (`31` lượt). | Phải vá dứt điểm toàn bộ nhóm P0/P1 này ở tầng Core trước khi xây 4 Mode tiếng Việt. |
| **Chức năng Mode 1–4 & API** | Mới có CLI/Python `summarize_book(...)` cho pipeline v2; chưa có retrieval index, spoiler gate, query abstention, FastAPI service. | Cần bổ sung `src/indexing/` (Contextual Vietnamese BM25 + disk/SQLite cache), `src/modes/{intro,sequential,aspect,query}.py`, và `src/api/`. |

### 4.2. Yêu cầu kỹ thuật rút ra từ Dữ liệu Thật (`SAFE` — `sample_data.zip`)
Kết quả phân tích 92 file `.txt` từ `SAFE` bằng [analyze_safe_dataset.py](../../scripts/analyze_safe_dataset.py) đặt ra 6 ràng buộc bắt buộc cho `Module 1B`:
1. **Không phải sách nào cũng có cấu trúc chương tường minh:** Chỉ **39/92 (42.4%)** sách tách được chương đủ độ phủ (`>=65%`); **53/92 (57.6%)** sách ở dạng phẳng hoặc thiếu ranh giới chương → Pipeline phải hỗ trợ mượt cả nhánh **Hierarchical Chapter** lẫn nhánh **Semantic Paragraph-Boundary / Rolling-State** mà không phụ thuộc cứng vào heading.
2. **Chương quá dài (`>24K–95K` tokens):** Có **27 chương > 16K tokens** và **7 chương > 32K tokens** (tối đa `95.741` tokens) → Mọi Mode đều phải cắt nhỏ cấp sub-chunk an toàn dưới trần `8K` của T4.
3. **Mục lục đầu sách dạng không số trang & dính chữ:** **55/92** sách có Mục lục ở đầu, nhiều cuốn ghi liền không có dấu chấm trang (`Chương 1 ...` trùng chữ với thân bài) hoặc dính sát nội dung (`Mục lụcKhông Đời Nào!`) → Cần cơ chế dừng TOC theo tiền tố nhãn chương + word-budget guard.
4. **Nhiễu định dạng `.txt` thực tế:** **33/92** chứa thẻ HTML, **45/92** có dấu câu dính chữ (`>5` lần), **9/92** bị hard-wrap cố định, **67/92** viết 1 đoạn trên 1 dòng dài, thậm chí một số file rớt ký tự đầu dòng/đầu đoạn (drop-cap mất chữ cái đầu) → Cleaner cần unwrap thông minh, dọn HTML, phục hồi tách dòng tiêu đề dính.
5. **Bẫy regex Unicode trên Python:** Khoảng `[A-ZÀ-Ỹ]` và `[a-zà-ỹ]` trong Unicode bao trùm lẫn nhau (`đ`, `ư`, `ơ`, `ệ`...). Mọi regex tiếng Việt trong `src/indexing/` bắt buộc dùng tập ký tự `VN_LOWER_DIACRITICS` / `VN_UPPER_DIACRITICS` tường minh.
6. **Tài liệu phi tự sự / tra cứu / hỏi-đáp:** Xuất hiện sách dạng câu đố, từ điển, hỏi-đáp (`666-cau-do-viet-nam`, `tam-thien-tu`, `10-van-cau-hoi-vi-sao` — lớn nhất 166K tokens). Cần xử lý đánh số mục (`1.`, `2.`) bằng lọc ngưỡng trung vị số từ (`>= 180` từ/mục) để không nổ hàng trăm "chương giả", đồng thời điều chỉnh chiến lược Mode 1/2/4 phù hợp (tránh đứt mạch hoặc tóm tắt lan man).

### 4.3. Bài học chọn lọc từ Source Code Tham khảo (`textsum_anhHa`)
- **KHÔNG áp dụng:** Thuật toán đồ thị câu `O(n^2)` + Leiden/Louvain (`long_sum/`) và tóm tắt tuần tự 1.000 từ (`api/app.py`) do làm vỡ cấu trúc chương, chậm trên sách dài, trôi thông tin đầu sách và tồn tại nhiều bug tính toán/upload file.
- **CÓ THỂ tái sử dụng có chọn lọc:**
  - `summ_agent/length_control.py`: Bộ parse yêu cầu độ dài tiếng Việt tự nhiên (*"3 đến 5 câu"*, *"khoảng 80 từ"*, *"không quá 100 chữ"*) kết hợp với hàm kiểm tra tuân thủ độ dài.
  - `summ_agent/styles.py` & `persona.py`: Cấu trúc mô tả giọng văn/độc giả mục tiêu và regex `unsupported_items()` phát hiện số liệu/tên riêng/viết tắt bịa đặt khi kiểm định.

---

## 5. Ma trận Tiêu chí Nghiệm thu Tổng thể (Acceptance Criteria)

| Tiêu chí | Chỉ số đo lường | Ngưỡng đạt |
| :--- | :--- | :--- |
| **Offline Regression** | Toàn bộ test cũ (`307`) + test mới cho Modules 1–6 | **100% pass** (offline, mock LLM) |
| **Độ tin cậy giao bài (`SAFE`)** | Tỷ lệ job hoàn thành đạt `FINISH_COMPLETE` / không sập ở Checker | **`>= 95%`** |
| **Chống Over-Refusal (`CONSTROVERSIAL`)** | Tỷ lệ từ chối sai do chủ đề nhạy cảm/chính trị | **`0%`** |
| **Mode 1 (`intro`) — Chống lộ kết** | Tỷ lệ lộ cái kết / tình tiết cuối ở sách Fiction | **`0%`** (`100%` pass Spoiler Audit) |
| **Mode 2 (`sequential`) — Độ phủ & Trình tự** | Thứ tự chương bảo toàn + `fact_recall` trên tập đánh giá | Đúng trình tự gốc, `fact_recall >= 80%` |
| **Mode 3 (`aspect`) — Gom chủ đề & Trích dẫn** | Độ chính xác số `[Chương X]` có thật trong evidence | **`>= 95%`** citation precision |
| **Mode 4 (`query`) — Grounding & Từ chối** | Độ chính xác trích dẫn `[Chương X, tr. Y]` / Tỷ lệ từ chối đúng câu hỏi ngoài sách | Citation **`>= 95%`** / Abstention **`>= 90%`** |
| **Multi-Book API** | Bộ K cuốn sách upload theo `batch_id` | Sinh đủ **K bản tóm tắt độc lập**, tái dùng `BookIndex` qua `sha256` |
