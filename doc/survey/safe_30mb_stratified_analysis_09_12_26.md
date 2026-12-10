# Báo cáo Phân tích Tập Dữ liệu Phân tầng 30MB (`sample_data_30mb.zip`)

- **Ngày phân tích:** 09/12/2026
- **Nguồn dữ liệu:** [sample_data_30mb.zip](../../server_artifacts/sample_data_30mb.zip) (gồm `149` sách `.txt`, `dataset_summary_30mb.json`, `dataset_manifest_30mb.csv` kèm `dev_subset_manifest.csv` / `dev_subset_summary.json` tham chiếu)
- **Chuẩn token:** `exact_tokenizer` (từ `dataset_manifest_30mb.csv`, 149/149 sách)

---

## 1. Cấu trúc Phân tầng & Splits (`149` sách — `30.00 MB`)

- **Tổng quy mô:** `149` sách | `30.00 MB` | `5,244,097` từ | **`6,294,928` exact tokens**
- **Phân bố token (`exact_tokenizer`):** `Min = 552` | `P25 = 13,924` | `Median = 30,250` | `Mean = 42,247.8` | `P90 = 98,997` | **`Max = 214,855`**
- **Độ chồng lấn với tập `92` sách cũ (`dev_subset_manifest.csv`):** `45/149` sách (bổ sung `104` sách mới để cân bằng thể loại và tách rạch ròi `dev` vs `eval`).

| Split | Số sách | Dung lượng | Tổng từ | Exact Tokens | Mục đích |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`dev`** | **104** | `20.94 MB` | `3,663,019` | `4,390,805` | Phát triển, tinh chỉnh prompt & rule `Module 1B`–`5` |
| **`eval`** | **43** | `8.89 MB` | `1,550,978` | `1,858,623` | Đánh giá held-out cả 4 mode & độ dài đa bucket |
| **`filter_test`** | **2** | `0.16 MB` | `30,100` | `45,500` | Kiểm thử bộ lọc từ chối/xử lý sách phi tự sự (`666-cau-do-viet-nam-mai-chi.txt`, `numagician-danh-thuc-hoa-si-sang-tao-trong-ban...txt`) |

---

## 2. Phân bố Theo Bucket, Thể loại & Tuyến Pipeline

### 2.1. Context Bucket (`exact_tokenizer`)
| Bucket | Tổng (`149`) | `dev` (`104`) | `eval` (`43`) | `filter_test` (`2`) |
| :--- | ---: | ---: | ---: | ---: |
| `< 4K` | 17 (`11.4%`) | 11 | 6 | 0 |
| `4K - 16K` | 30 (`20.1%`) | 23 | 6 | 1 |
| `16K - 32K` | 32 (`21.5%`) | 23 | 9 | 0 |
| `32K - 64K` | 30 (`20.1%`) | 18 | 11 | 1 |
| `64K - 128K` | 36 (`24.2%`) | 26 | 10 | 0 |
| `> 128K` | 4 (`2.7%`) | 3 | 1 | 0 |

Bốn sách dài nhất (`> 128K` exact tokens):
1. `[dev]` `giai-dieu-bi-an-va-con-nguoi-da-tao-ra-vu-tru-trinh-xuan-thuan.txt` — **`214,855` tok** (`21` chương, max `83,646` tok)
2. `[dev]` `luoc-su-khoa-hoc-william-bynum-&-duc-long-(dich).txt` — **`146,147` tok** (`99` chương, max `6,931` tok)
3. `[eval]` `12-phuong-phap-khich-le-nhan-vien-tien-khong-lam-duoc-tich-tong-long.txt` — **`141,048` tok** (`22` chương, max `60,942` tok)
4. `[dev]` `10-van-cau-hoi-vi-sao-khoa-hoc-vu-tru-nguyen-van-mau.txt` — **`140,844` tok** (`0` chương, phẳng/hỏi-đáp)

### 2.2. Thể loại & Định tuyến (`dataset_summary_30mb.json`)
- **Thể loại (`primary_genre`):** Tâm lý / Kỹ năng sống (`48`), Kinh doanh / Tài chính (`27`), Văn học / Tiểu thuyết (`26` — tăng gấp đôi so với `13` ở tập 20MB!), Khoa học / Công nghệ (`20` — tăng từ `6` lên `20`!), Tổng hợp / Khác (`10`), Lịch sử / Văn hóa / Xã hội (`8`), Triết học / Tôn giáo (`8`), Tuyển tập / Câu đố / Tra cứu (`2`).
- **Tuyến xử lý đề xuất:**
  - `Semantic Paragraph-Boundary Map-Reduce`: `47` (`31.5%`)
  - `Chapter-by-Chapter Hierarchical`: `43` (`28.9%`)
  - `Single-Pass Direct Summarization (<8K)`: `24` (`16.1%`)
  - `Sequential Narrative Rolling-State Window`: `17` (`11.4%`)
  - `Chapter + Sub-Chunk Hybrid Hierarchical`: `16` (`10.7%`)
  - `Exclude / Item-level Extraction`: `2` (`1.3%`)

---

## 3. Đặc thù Vệ sinh Dữ liệu & Cấu trúc Mới Phát hiện ở Tập 30MB

1. **Dính chữ & Lỗi OCR hoa-thường cục bộ (`11` sách `glued_boundary_hits > 5`):**
   - Nổi bật nhất là `206-bai-thuoc-nhat-ban-nhieu-tac-gia.1.txt` (`343` hits) với kiểu gõ/OCR lỗi hoa-thường xen kẽ (`CáT CǍN`, `GIA Vị ÔN ĐảM THANG`, `GIA Vị QUY Tì`), và các sách bị dính tên tác giả/tiêu đề (`79/149` sách `glued_punct_hits > 5`, `55/149` sách có thẻ HTML).
   - **Kiểu ngắt dòng:** `paragraph_per_line` (`115`), `short_or_mixed_lines` (`25`), `hard_wrap_fixed_width` (`9`).
2. **Sách nhiều chương / mục siêu nhỏ (`>= 40` chương hoặc `chapter_tokens_min <= 30`):**
   - `71/149` (`47.7%`) tách được `>= 2` chương (`43` `explicit_chapter_heading`, `16` `numbered_or_roman_heading`, `12` `part_heading`), còn **`78/149` (`52.3%`)** là sách phẳng.
   - Có **`68` sách** chứa chương `> 16K` (`83` chương) và **`37` sách** chứa chương `> 32K` (`38` chương).
   - Ngược lại, có **`18` sách** xuất hiện chương `<= 30` tokens — điển hình:
     - `206-bai-thuoc-nhat-ban-nhieu-tac-gia.1.txt`: `185` "chương" theo từ khóa `"Bài \d+"`, trung vị chỉ **`27` tokens** (thực chất là 206 bài thuốc ngắn, không phải chương sách).
     - `thay-doi-ti-hon-hieu-qua-bat-ngo.txt`: `60` chương, trung vị **`22` tokens** (dính mục lục / bảng tổng kết chương).
     - `ke-hoach-lam-giau-365-ngay-napoleon-hill.txt`: `169` mục đánh số (`421` tokens/mục — cấu trúc sách 365 ngày).
3. **Trường hợp `filter_test` đáng chú ý:**
   - `666-cau-do-viet-nam-mai-chi.txt` đúng là sách câu đố dân gian (`Excluded`).
   - `numagician-danh-thuc-hoa-si-sang-tao-trong-ban...txt` bị xếp vào `filter_test` do mở đầu bằng đoạn đố vui (*"Xin chào, đố bạn tôi là con gì?"*) đẩy `question_ratio` lên cao, nhưng thực chất là sách kỹ năng ghi nhớ/sáng tạo qua hình ảnh — một case test tốt để kiểm chứng khả năng phân biệt bằng LLM/nội dung thay vì chỉ dựa vào tỷ lệ câu hỏi `?`.
