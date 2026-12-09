# Phân tích Source Code Tham khảo: `textsum_anhHa`

**Ngày phân tích:** 09/12/2026  
**Nguồn:** `textsum_anhHa.zip` (package `textsum` v0.1.0, Python >= 3.10)  
**Mục tiêu:** Đánh giá kiến trúc, thuật toán, chất lượng cài đặt và mức độ khả dụng để tham khảo/tái sử dụng cho `textsum_book`.

---

## 1. Tổng quan cấu trúc & Stack công nghệ

`textsum_anhHa` gồm hai nhánh code có mức độ hoàn thiện khác nhau rõ rệt:

```text
textsum_anhHa/src/textsum/
├── long_sum/                   # Nhánh thử nghiệm tóm tắt văn bản dài (Graph + Community Detection)
│   ├── community_detection.py  # Tách đoạn theo đồ thị câu + PageRank/MMR + Map-Reduce LLM
│   ├── score.py                # Hàm tính link_score (semantic + proximity + suppression)
│   ├── util.py                 # Gom nhóm segment theo ngưỡng từ (batch_segments)
│   └── llm.py                  # Client vLLM (Qwen3-8B-VT) gọi trực tiếp & qua think_mode
├── api/                        # FastAPI wrapper (/summarize/text, /summarize/file)
│   ├── app.py
│   └── api_models.py
├── summ_agent/                 # Nhánh framework tóm tắt có cấu trúc (GRPO/verl + vLLM)
│   ├── think_mode.py           # Prompt [d0_sN], <think> có cấu trúc, extract_answer, compute_score
│   ├── styles.py               # 5 văn phong chuẩn tiếng Việt (prompt + rubric)
│   ├── persona.py              # Hồ sơ người đọc (priorities, voice, avoid, checklist, readability)
│   ├── length_control.py       # Parser yêu cầu độ dài tự nhiên tiếng Việt & hàm compliance()
│   ├── reward.py               # Hàm chấm grounding, judge LLM, style classifier, ROUGE-L
│   └── textutils.py            # Tách câu, chuẩn hóa NFC, ROUGE-L, BM25 thuần Python
└── llm_summarize_folder.py     # Script batch chạy vLLM đúng format huấn luyện của summ_agent
```

**Dependencies chính (`pyproject.toml`):** `fastapi`, `uvicorn`, `openai`, `pymupdf`, `python-docx`, `networkx`, `igraph`, `leidenalg`, `scikit-learn`, `sentence-transformers`, `faiss-cpu`, `langgraph`, `langchain-core`, `pydantic`.

---

## 2. Phân tích chi tiết từng nhánh

### 2.1. Nhánh `long_sum/` — Tóm tắt văn bản dài bằng Community Detection

#### Luồng xử lý (`summarize_sentences` trong `community_detection.py`)
1. **Tách câu:** Dùng `underthesea.sent_tokenize(text)` trên toàn bộ văn bản.
2. **Mã hóa & Tính tương đồng:** Encode từng câu bằng `BGEM3FlagModel` (`bge-m3`), tính ma trận `cosine_similarity`.
3. **Xây đồ thị câu (`split`):**
   - Tính `rel_matrix[i][j] = link_score(i, j, similarity)`.
   - Thêm cạnh vô hướng `(i, j)` nếu `rel_matrix[i][j] > max(threshold, mean_rel)` (mặc định `threshold=0.7`).
4. **Phân cụm & Chia đoạn:** Chạy `leidenalg` (`Modularity` / `Significance` / `Surprise`) hoặc `louvain`, sau đó dùng `communities_to_boundaries()` cắt văn bản thành các đoạn liên tiếp tại điểm chuyển cụm.
5. **Rút gọn trích xuất (Extractive Pruning):** Trên mỗi đoạn (`len > 1`), chạy `nx.pagerank` + lọc MMR, lấy top `percentage=20%` câu.
6. **Map-Reduce qua LLM:** Gom các đoạn đã rút gọn bằng `batch_segments(..., max_tokens=2000)` (đếm thô bằng `len(seg.split())`). Nếu `num_batch > 1`, tóm tắt từng batch rồi gộp và gọi `summarize()` thêm một lượt cuối.

#### Các lỗi & hạn chế kỹ thuật đã phát hiện
| Vị trí | Vấn đề | Tác động |
|---|---|---|
| `score.py:19` | `result = sim + 1.0 / 2.0` (thiếu ngoặc) | Tính thành `sim + 0.5` thay vì `(sim + 1.0) / 2.0`, làm sai thang chuẩn hóa `[0, 1]`. |
| `score.py:10` | `math.exp(-(x - sigma)**2 / (2 * sigma**2))` | Đỉnh Gaussian nằm tại `dist == sigma` thay vì `dist == 0`; câu gần nhau nhất không có proximity cao nhất. |
| `community_detection.py:98,181` | `for j in range(1 + 1, n):` | Hardcode `1 + 1` thay vì `i + 1`; lặp thừa và sai logic tam giác trên. |
| `community_detection.py:93-105` | Ma trận & vòng lặp Python `O(n^2)` | Với sách dài `32K–128K` tokens (hàng nghìn câu), bước `BGEM3` + xây đồ thị `O(n^2)` cực chậm và tốn RAM. |
| `community_detection.py:21` | Load model từ đường dẫn cứng khi `import` | `/workspace/storage-shared/nlp/dungdx4/BERT/bge-m3` trên `cuda:0` gây lỗi ngay nếu chạy ở môi trường khác hoặc không có GPU. |
| `community_detection.py:149,163` | `lam = 1`, `sentences.index(x)`, `// 100` | `lam = 1` vô hiệu hóa MMR diversity; `sentences.index(x)` sai thứ tự nếu có câu trùng; `len(sub_G) * 20 // 100` ra `0` với đoạn < 5 câu. |
| `community_detection.py` | Phẳng hóa cấu trúc sách | Phá bỏ ranh giới chương/mục tự nhiên của sách; không có cơ chế giữ ngữ cảnh liên chương hoặc kiểm tra factual consistency. |

### 2.2. Nhánh `api/` — FastAPI Service (`app.py`, `api_models.py`)

- `POST /summarize/text`: Gọi `summarize_acc(..., chunk_words=1000)` — **Refinement tuần tự** (cắt mỗi `1000` từ, ghép `summary + "\n\n" + chunk` rồi gọi LLM tóm tắt lại). Nhược điểm: với sách dài (`50K–120K` từ), chạy tuần tự 50–120 lượt sẽ rất chậm và dễ trôi thông tin đầu sách (catastrophic forgetting).
- `POST /summarize/file`:
  - **Bug xử lý file upload (`app.py:126-133`):** Dùng `pymupdf.open(file.filename)` và `Document(file.filename)` (tìm file trên ổ đĩa thay vì đọc stream bytes của `UploadFile`), và `await file.read()` trả về `bytes` chưa decode UTF-8 trước khi đưa vào `underthesea.sent_tokenize`.

### 2.3. Nhánh `summ_agent/` & `llm_summarize_folder.py` — Framework Tóm tắt Có Cấu Trúc

Đây là phần **chín muồi và có giá trị tham khảo cao nhất** trong codebase, được thiết kế đồng bộ cho quá trình huấn luyện RL/GRPO (`verl`) và inference trên `Qwen3-8B-VT` (`enable_thinking=True`):

- **`think_mode.py`**:
  - Chuẩn hóa đầu vào bằng `render_docs()`: gắn ID từng câu dạng `[d0_s0]`, `[d0_s1]`...
  - Ép model lập kế hoạch trong `<think>...</think>` theo đúng thứ tự:
    1. `Người đọc: <mã>` (chỉ khi có persona)
    2. `Văn phong: <mã>` + phân tích ngắn
    3. `Độ dài: <spec hoặc 'không yêu cầu'>`
    4. `Câu trích: d0_s1, d0_s4, ...` (grounding evidence)
  - `extract_answer(output)` tách sạch `summary`, `style`, `evidence_ids`, `length_plan`, `persona`.
  - `compute_score()` chấm đa thành phần: `format_ok`, `style_acc`, `evidence` (soft F1), `consistency` (bigram grounding trên câu đã trích), `quality` (LLM judge + ROUGE-L), `out_style`, `length` & `length_plan`, cùng bộ phạt nếu bịa ID câu hoặc `<think>` quá dài (`> 400` tokens).
- **`length_control.py`**:
  - `parse_length_request(text)` bắt tốt các diễn đạt tiếng Việt tự nhiên (`"3 đến 5 câu"`, `"khoảng 80 từ"`, `"không quá 100 chữ"`, `"ba câu"`, `"tối thiểu 4 câu"`).
  - `compliance(answer, spec)` trả về điểm `0..1` theo số từ (khoảng trắng) hoặc số câu.
- **`styles.py` & `persona.py`**:
  - `STYLES`: 5 văn phong chuẩn (`daily`, `journalism`, `scientific`, `administrative`, `political`), mỗi loại có cả `prompt` lẫn `rubric` chấm điểm.
  - `PERSONAS`: định nghĩa theo **người đọc** (`leader_assistant`, `policy_expert`, `business_manager`, ...) gồm `priorities`, `voice`, `avoid`, `reading_level`, `checklist`, và `unsupported_items()` (kiểm tra bịa số liệu/tên riêng/viết tắt).
- **`llm_summarize_folder.py`**:
  - Mẫu inference thực tế với vLLM: kiểm tra `n_prompt > max_prompt_tokens`, `finish_reason == "length"` (bị cắt), thiếu `</think>`, và ghi log `_meta.jsonl`.

---

## 3. So sánh với `textsum_book` & Đề xuất ứng dụng

| Khía cạnh | `textsum_anhHa` (`long_sum` / `api`) | `textsum_book` (Adaptive Pyramid) | Hướng xử lý |
|---|---|---|---|
| **Chiến lược chia đoạn** | Đồ thị câu `O(n^2)` + Leiden/Louvain (`long_sum`) hoặc cắt cứng 1000 từ (`api`) | Phase 1: Bảo toàn cấu trúc chương/mục + chunking theo token budget | **Giữ kiến trúc `textsum_book`**, không dùng `long_sum`. |
| **Chất lượng & Độ ổn định** | Nhiều bug toán học/vòng lặp/IO, chưa có recovery & quality gate | Phase 2–3: Pyramid tree, Checker/Refiner, Markdown normalization, atomic recovery | **Giữ `textsum_book`**. |
| **Điều khiển độ dài** | `summ_agent/length_control.py` (tiếng Việt tự nhiên, `compliance()`) | Theo token budget cố định ở từng tầng | **Có thể tái sử dụng** `length_control.py` cho yêu cầu độ dài đầu ra của người dùng. |
| **Văn phong & Người đọc** | `styles.py` (5 styles) + `persona.py` (checklist + `unsupported_items`) | Tóm tắt chuẩn mực chung | **Tham khảo** để mở rộng tùy chọn style/persona ở Phase 3 nếu sản phẩm yêu cầu. |
| **Grounding & Thinking** | `think_mode.py` (`[d0_sN]` + `evidence_ids`) cho `Qwen3-8B-VT` | Prompt pyramid cho model base/instruct (`Qwen3-4B`) | **Chỉ áp dụng** format `[d0_sN]` + `<think>` nếu `textsum_book` dùng checkpoint `Qwen3-8B-VT`. |

---

## 4. Ghi chú về dữ liệu kiểm thử đi kèm (`sample_data.zip`)

`sample_data.zip` (trích từ `/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/`, `seed=42`) gồm **92 file `.txt`** (`20.0 MB`, `3,490,574` từ, `~4.71M` est_tokens) trải đều 5 bucket (`<4K`: 9, `4K-16K`: 18, `16K-32K`: 19, `32K-128K`: 41, `>128K`: 5), không có ground-truth summary.

Đặc điểm dữ liệu quan trọng cần kiểm tra trên Phase 1 của `textsum_book`:
- **100% file (`92/92`)** có lỗi dính ranh giới thường–hoa (`[a-zà-ỹ][A-ZÀ-Ỹ]`, vd: `Chương Mở ĐầuChương Mở Đầu`).
- **Tỉ lệ dòng trống = `0.000`** (toàn bộ đoạn dính liền, độ dài trung vị `190.6` ký tự/dòng).
- Chỉ `35/92` có dòng `Chương/Chapter` và `42/92` có dòng `Phần/Part` tường minh.

Đây là tập dev/stress-test phù hợp để kiểm chứng độ bền của `phase1_process` ([cleaner.py](file:///home/tuantb/textsum_book/src/phase1_process/cleaner.py), [structure.py](file:///home/tuantb/textsum_book/src/phase1_process/structure.py)) và hiệu năng Adaptive Pyramid trên sách dài `32K–128K+` tokens.
