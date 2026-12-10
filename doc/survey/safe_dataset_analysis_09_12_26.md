# Báo cáo Phân tích Dữ liệu Mẫu Tiếng Việt (`SAFE` — `sample_data.zip` & `SAFE_ana.zip`)

- **Ngày cập nhật:** 09/12/2026
- **Nguồn dữ liệu:** `sample_data.zip` (`92` file `.txt` từ `Vietnamese/BOOKS/SAFE/`, `seed=42`) và kết quả chạy trên server tại [SAFE_ana.zip](../../server_artifacts/SAFE_ana.zip) + [log.txt](../../server_artifacts/log.txt)
- **Cấu hình thực thi trên server:** Tokenizer + LLM **Qwen3.5-4B** (`--exact_tokens` và dữ liệu profiling 54 cột từ `--use_llm`)

---

## 1. Level 1 — Quy mô Corpus, Exact Tokenizer & Vệ sinh Dữ liệu (Macro)

### 1.1. Quy mô & So sánh `exact_tokenizer` (Qwen3.5-4B) vs `heuristic_1.35`
- **Tổng quy mô (`92` sách):** `20.00 MB` | `3,490,574` từ | `137,074` câu | **`4,183,835` tokens chính xác** *(so với `4,712,274` ở chế độ ước lượng `1.35×` — ước lượng cao hơn thực tế `+12.6%`)*
- **Tỷ lệ token/word thực tế của Qwen3.5-4B:** `min = 1.092` | **`median = 1.208`** | `mean = 1.244` | `max = 2.034`
  - Văn xuôi tiếng Việt hiện đại chuẩn (kinh doanh, kỹ năng, bình luận văn học): chỉ tốn `1.09 – 1.25` tokens/từ.
  - Sách thơ, tự vị Hán-Nôm, cổ học song ngữ, câu đố có từ hiếm/nhiều dấu xuống dòng token hóa dày hơn hẳn: `tam-thien-tu-quyen-1.txt` (`2.034`), `mua-co-dien-quach-tan.txt` (`1.722`), `666-cau-do-viet-nam-mai-chi.txt` (`1.660`), `au-hoc-khai-mong-truong-minh-ky.txt` (`1.646`), `cong-an-cua-to-su-dat-ma.txt` (`1.495`).

| Thước đo (`exact_tokenizer`) | Min | P10 | P25 | Median | Mean | P75 | P90 | P95 | P99 | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Số từ (words)** | 410 | 3,223 | 9,089 | 24,536 | 37,941 | 67,274 | 81,829 | 97,214 | 113,736 | 123,113 |
| **Số tokens (Qwen3.5-4B)** | 552 | 4,617 | 11,452 | **32,205** | 45,477 | 76,674 | **98,263** | 112,002 | 142,784 | **146,847** |
| **Số câu (sentences)** | 17 | 116 | 445 | 1,151 | 1,490 | 2,319 | 3,201 | 3,859 | 4,350 | 4,439 |

- **Phân bố Context Bucket (theo Qwen3.5-4B tokenizer):**
  - `< 4K`: `9` (`9.8%`) | `4K - 16K`: `21` (`22.8%`) | `16K - 32K`: `16` (`17.4%`)
  - `32K - 64K`: `15` (`16.3%`) | `64K - 128K`: `29` (`31.5%`) | **`> 128K`: `2` (`2.2%`)**
  - Hai cuốn vượt 128K: `10-van-cau-hoi-vi-sao-thuc-vat-nguyen-van-mau.txt` (`146,847` tok) và `sinh-hoc-co-the-pgs.-ts.-nguyen-nhu-hien-ths.-vu-xuan-dung.txt` (`142,382` tok).
  - Tuyến `< 8K` (`Single-Pass Direct`) tăng từ `17` lên **`18` cuốn** (ví dụ `nang-trong-vuon-thach-lam.txt` thực tế chỉ `7,631` tokens).

### 1.2. Hiện trạng định dạng & Vệ sinh dữ liệu (Data Hygiene)
- **Trùng lặp nội dung (`md5_normalized`):** `0` | **Lỗi UTF-8:** `0`
- **Kiểu xuống dòng:** `paragraph_per_line`: `67/92` (`72.8%`) | `short_or_mixed_lines`: `16/92` (`17.4%`) | `hard_wrap_fixed_width`: `9/92` (`9.8%`)
- **Nhiễu trích xuất:**
  - `has_front_toc`: **`54/92` (`58.7%`)**
  - `books_with_glued_punct` (`>5` lần): **`45/92` (`48.9%`)**
  - `books_with_html_tags`: **`33/92` (`35.9%`)**
  - `books_with_glued_boundaries` (`>5` lần): `1/92` (`tuyen-tap-tho-victor-hugo-victor-hugo.txt`: `9` hits), ngoài ra có hiện tượng dính tiêu đề (`Chương Mở ĐầuChương Mở Đầu`, `Mục lụcKhông Đời Nào!`) và rớt ký tự đầu drop-cap (`hị trường...`, `laude Monet...`).

---

## 2. Level 2 — Cấu trúc Chương & Phát hiện Lỗi Mục lục Cuối Sách (Meso)

- **Sách có ranh giới chương:** **`40/92` (`43.5%`)**, gồm `468` chương với độ phủ trung bình `83.9%`:
  - `explicit_chapter_heading`: `28` | `part_heading`: `6` | `numbered_or_roman_heading`: `6`
- **Sách phẳng / không rõ chương (`none`):** **`52/92` (`56.5%`)**
- **Phân bố độ dài chương (`exact_tokenizer`):**
  - Min: `2` tok | P10: `17.4` tok | P25: `237.5` tok | **Median: `1,262` tok** | Mean: `4,387.2` tok | P90: `11,008` tok | **Max: `85,697` tok**
  - **22 chương `> 16K` tokens**, **7 chương `> 32K` tokens** (6 sách đi tuyến `Chapter + Sub-Chunk Hybrid Hierarchical`):
    1. `Cuonsachso1vetimviec-LynnWilliams.txt` (`#4 Chương 5`): `85,697` tok (`70,919` từ)
    2. `lam-ra-lam-choi-ra-choi-cal-newport.txt` (`#3 Chương ba`): `77,615` tok (`67,975` từ)
    3. `du-hoc-0-dong-nhieu-tac-gia.txt` (`#2 Phần 2`): `62,002` tok (`51,831` từ)
    4. `dinh-gia-thong-minh,-chinh-phuc-nguoi-dung-madhavan-ramanujam.1.txt` (`#11 Chương 12`): `45,117` tok (`39,256` từ)
    5. `sinh-hoc-co-the...txt` (`#6 Chương 2 -`): `36,830` tok (`29,180` từ)
    6. `cam-nang-scrum-cho-nguoi-moi-bat-dau-hoc-vien-agile.txt` (`#2 Phần 2`): `35,874` tok (`27,555` từ)

### Phát hiện quan trọng: `62/468` (13.2%) "chương siêu nhỏ" (`<= 30` tokens)
Kiểm tra chi tiết `03_chapter_breakdown.csv` chỉ ra 2 hiện tượng thực tế của ebook Việt Nam làm phình số lượng chương giả:
1. **Mục lục đặt ở cuối sách (Back-matter TOC):** Ebook chuyển đổi từ EPUB/PDF thường đặt mục lục ở cuối file. Ví dụ `xay-dung-chien-luoc-noi-dung...txt` có 7 chương thật (`4.9K–14.3K` tok) rồi cuối sách (`L2312+`) xuất hiện lại danh sách `Chương 1`, `Chương 2`, `Chương 3`... chỉ `15–28` tok/mục; tương tự ở `dich-chuyen-hoat-dong-theo-mo-hinh-inbound.txt` (`L1370+`).
2. **Mục lục đầu sách bị ngắt nửa chừng:** Ví dụ `yeu-con-la-ban-nang...txt` có `41` chương với trung vị `24` tok (`7–24` tok/chương) hoặc `danh-cho-quyen-luc-chinh-tri...txt` (`4` chương `5–25` tok, `coverage = 0.26%`) do bộ lọc mục lục đầu sách dừng sớm trước khi hết danh sách tiêu đề chương.

→ **Hệ quả kỹ thuật bắt buộc cho `Module 1B`:** Phải phát hiện và loại bỏ cụm dòng heading dày đặc (`>= 3` heading liên tiếp mỗi đoạn `< 30` từ) ở **cả đầu sách lẫn cuối sách (`back_matter` TOC)** thay vì chỉ quét 15% đầu file.

---

## 3. Level 3 — Đánh giá Phân tích Ngữ nghĩa bằng Qwen3.5-4B (`92/92` sách)

### 3.1. Điểm khả năng tóm tắt (`llm_summarizability_score`)
- **Score 5/5:** `83` (`90.2%`) | **Score 4/5:** `5` (`5.4%`) | **Score 3/5:** `1` | **Score 2/5:** `2` | **Score 1/5:** `1`
- Các sách bị đánh điểm thấp phản ánh khá đúng bản chất phi tự sự / tuyển tập rời rạc:
  - `phuong-hoang-dat.txt` (`Score 1`): tập hợp nhiều truyện ngắn thiếu nhi rời rạc không liên kết cốt truyện.
  - `danh-cho-quyen-luc-chinh-tri...txt` (`Score 2`): tuyển tập hồ sơ từng nhân vật rời của J.K. Rowling.
  - `tam-thien-tu-quyen-1.txt` (`Score 3`): tác phẩm Hán-Nôm/lục bát học chữ rời rạc theo cặp chữ (`MATTR = 0.737`).
  - `tue-phat-trien-dinh-ajahn-maha-bua.txt` (`Score 2`): bị tụt điểm do mâu thuẫn nội tại khi model tự gán nhầm nhãn `"Kinh doanh / Tài chính"` rồi phản bác chính nhãn đó trong phần premise.

### 3.2. Độ lệch giữa Heuristic vs Qwen3.5-4B & Lỗi **Autoregressive JSON Ordering**
Tỷ lệ khớp nhãn thể loại chính (`primary_genre == llm_genre`) chỉ đạt **`35/92` (`38.0%`)**, bộc lộ hai vấn đề đối nghịch:

1. **Điểm mạnh của LLM trong sửa lỗi Heuristic từ khóa/tỷ lệ câu hỏi:**
   - `666-cau-do-viet-nam-mai-chi.txt`: Heuristic xếp `Tuyển tập / Câu đố`; LLM nhìn đúng là câu đố dân gian (`Văn học thiếu nhi`).
   - `toi-da-lay-mieng-pho-mat-cua-anh-deepak-malhotra.txt`: Heuristic đoán nhầm sang `Tuyển tập / Câu đố` (do nhiều câu hỏi tu từ `"tại sao"`), trong khi LLM đọc hiểu chuẩn xác là sách ngụ ngôn quản trị & tư duy đổi mới tổ chức.
2. **Điểm yếu chí mạng của Qwen3.5-4B khi ép JSON xuất `llm_genre` ĐẦU TIÊN:**
   - Khi Structured Outputs buộc sinh `llm_genre` (thuộc 7 nhãn) ngay token đầu tiên **trước** `llm_core_premise` và `enable_thinking=False` tắt suy luận:
     - **Nhiễu sang `"Kinh doanh / Tài chính"` (34/92 sách):** Kinh điển Phật giáo (`tue-phat-trien-dinh`, `cong-an-cua-to-su-dat-ma`) và chuyện Kinh Thánh (`dong-hanh-cung-vi-nhan`) bị gắn nhãn `Kinh doanh / Tài chính`, kéo theo `llm_core_premise` của `cong-an-cua-to-su-dat-ma` và `cam-nang-scrum` bị **ảo giác** sang *"Quản trị rủi ro và kiểm soát nội bộ"* dù nội dung sách không hề nói về kiểm soát nội bộ!
     - **Dồn tiểu thuyết/hồi ký sang `"Triết học / Tôn giáo"` (23/92 sách):** **`10/13` sách `Văn học / Tiểu thuyết`** theo heuristic (như *Tôi là Bêtô*, *Nắng trong vườn*, *Chiếc gương trung thực*, *Con cá mắc cạn*, *Cung oán ngâm khúc*) và tiểu sử *Claude Monet là ai?* đều bị Qwen3.5-4B đẩy vào `Triết học / Tôn giáo` vì 3 lát cắt ngắn chứa nhiều suy ngẫm nhân sinh.

---

## 4. Khuyến nghị Trực tiếp cho Triển khai BookSum v3

1. **Quy tắc Schema JSON cho mọi tác vụ SLM 4B (`Module 1A`, `Module 2`):**
   - Trong JSON schema có phân loại (`genre`, `relevance`, `verdict`), **bắt buộc đặt trường mô tả/dẫn chứng (`core_premise` / `evidence_cue` / `reason`) TRƯỚC trường nhãn phân loại (`genre` / `label`)**, tuyệt đối tránh kiểu bắt model 4B đoán nhãn ngay ở token JSON đầu tiên khi tắt thinking.
   - Bổ sung tín hiệu tiêu đề sách/tên file & cấu trúc chương vào prompt phân loại thể loại để không biến truyện văn học thành `"Triết học / Tôn giáo"`.
2. **Cứng hóa `Module 1B` trước các dị biệt của `SAFE`:**
   - Thêm bước **dọn Back-matter TOC & cụm heading rỗng** (cụm `>= 3` heading liên tiếp dài `< 30` từ ở cả đầu lẫn cuối file).
   - Bắt buộc nhánh fallback cho **sách phẳng (`52/92`)** và nhánh sub-chunk cho **chương dài (`22` chương `> 16K`, tối đa `85.7K` tok)**.
   - Dùng trực tiếp tokenizer của model mục tiêu (`median 1.208` tok/từ với văn xuôi, nhưng tới `2.03` với Hán-Nôm/thơ) thay cho hằng số cứng `1.35`.
3. **Lựa chọn bộ kiểm thử đại diện từ `92` sách `SAFE`:**
   - **Ngắn `< 8K`:** `nang-trong-vuon-thach-lam.txt` (`7,631` tok, có 4 Phần), `phuong-hoang-dat.txt` (`7,206` tok, truyện rời).
   - **Trung bình nhiều chương `16K–32K`:** `dich-chuyen-hoat-dong-theo-mo-hinh-inbound.txt` (test lọc back-matter TOC).
   - **Sách phẳng dài `64K–128K`:** `tinh-hoa-xu-the-phuong-dong-hong-ung-minh.txt` (`92,493` tok, dính punctuation), `trong-lai-ngan-xua-nguyen-khac-thuan.txt` (`68,915` tok, nhiều tên riêng lịch sử `14.23%`).
   - **Sách siêu dài `> 128K` / chương `> 32K`:** `sinh-hoc-co-the...txt` (`142,382` tok, thuật ngữ khoa học), `Cuonsachso1vetimviec-LynnWilliams.txt` (`Chương 5` dài `85,697` tok), `10-van-cau-hoi-vi-sao-thuc-vat...txt` (`146,847` tok, hỏi-đáp tra cứu).
