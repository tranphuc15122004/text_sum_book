# Phân tích Insights Thực nghiệm & Mã nguồn 3 Hệ thống: Định hướng Xây dựng Hệ thống Tóm tắt Sách 4 Modes trên Checkpoint `think` / `agentic` (vLLM)

**Ngày lập tài liệu:** 2026-12-15  
**Bối cảnh áp dụng:** Serving các checkpoint đã được huấn luyện theo chế độ **`think`** và **`agentic`** qua **vLLM** để triển khai sản phẩm API Tóm tắt sách đáp ứng đầy đủ **4 chế độ nghiệp vụ** trong [BOOKsum_requirements.txt](../../BOOKsum_requirements.txt).  
**Cơ sở thực nghiệm đối chiếu:** [baseline_evaluation_report_anhha_vs_summ_infer.md](baseline_evaluation_report_anhha_vs_summ_infer.md) (`b200_full_8b`, 180 runs trên `summ-8b`, 86 judge tasks GPT-6 Luna).

---

## 1. Bối cảnh Sản phẩm & Khoảng trống Cốt lõi của Checkpoint RL Hiện tại

Theo [BOOKsum_requirements.txt](../../BOOKsum_requirements.txt), hệ thống API cần phục vụ **đơn sách hoặc bộ sách** (định dạng `.txt`, `.pdf`) cho **4 chế độ đầu ra hoàn toàn khác nhau**:

| Mode sản phẩm | Yêu cầu nghiệp vụ cốt lõi (`BOOKsum_requirements.txt`) | Độ khớp tự nhiên của checkpoint RL `think` / `agentic` hiện tại |
|---|---|---|
| **Mode 1: Giới thiệu (`intro`)** | ~30 giây đọc (~150–250 từ); phân hóa Non-fiction vs Fiction; **tuyệt đối không tiết lộ kết cục (Zero-Spoiler)** với truyện/tiểu thuyết; định vị *dành cho ai / không dành cho ai*. | **Rủi ro cao (`50–67%` Spoiler trong thử nghiệm):** checkpoint được train tóm tắt trọn mạch (`styles.py:57-65`, style `sach`) nên nếu đưa nguyên cuốn sẽ tự động kéo kết thúc vào phần giới thiệu. |
| **Mode 2: Theo trình tự (`sequential`)** | Nắm ~90% tinh hoa (10–15 phút đọc), **bảo toàn thứ tự chương/phần**, loại bỏ lời cảm ơn/dẫn dắt lan man; Non-fiction tập trung mô hình/áp dụng, Fiction có mạch diễn biến + kết thúc. | **Khớp khá tốt ở cấp đoạn, nhưng mù cấu trúc ở cấp sách:** `summ_infer` viết mượt (`Readability=3.67, Vi Nat=3.63`), nhưng cắt chunk cơ học làm mất tiêu đề chương (`Mode2 Chap Cov = 4.7%`) và tụt `Faithfulness=2.33` ở `32K-128K`. |
| **Mode 3: Nhóm khía cạnh (`aspect`)** | Phá vỡ cấu trúc chương để gom ý cùng chủ đề (**Auto-Themes 4–6 trụ cột** hoặc **Custom Aspects** do người dùng đặt); **trích dẫn chéo số chương**. | **Không khớp sẵn (`2.10–2.40 / 5`):** hàm `is_free_form()` (`service.py:72`) đánh dấu yêu cầu khía cạnh là ngoài phạm vi model `think`, dẫn tới fallback về tóm tắt kể chuyện chung chung (`134.8` từ ở `summ_infer`). |
| **Mode 4: Truy vấn (`query`)** | Lọc bỏ 80–90% ngoài lề, tổng hợp ngữ nghĩa xuyên suốt toàn sách, **Zero Hallucination**, **trích dẫn số chương & số trang**, từ chối trung thực khi sách không đề cập. | **Chưa tận dụng `agentic` (`read_document`, `search`, `mark_evidence`, `submit_summary`) & `extract`:** checkpoint `agentic` trong `env_core.py` có đúng công cụ `search` và `read_budget`, nhưng chưa được nối vào cấu trúc `[Chương X, tr. Y]`. |

---

## 2. Sáu Insights Chiến lược Rút ra từ Thực nghiệm `b200_full_8b`

### Insight 1: Ranh giới Vàng `<16K` cho Single-Shot (`anhha_think`) -> Cần **Fast-Path Router**
- Ở hai bucket `<4K` và `4K-16K` (`n=12` sách trên `generic_seq`), gọi 1 lần duy nhất qua `prompt_from_request` (`anhha_think`) đạt điểm chất lượng tổng hợp cao nhất toàn bảng: **`Luna Avg = 3.52 / 5`** (`Completeness = 3.50`, `Conciseness = 3.83`, `Faithfulness = 3.00`, `BGE H/M/T = 0.696 / 0.656 / 0.687`) và chỉ tốn **`1.0` call**.
- Nhưng ngay từ **`16K-32K`**, vì format `[d0_sN]` đội tổng token lên ~1.25–1.4×, `anhha_think` fail **`100%` (`22/22` tasks overflow)** trên endpoint `32.000` tokens.
- **Hàm ý kiến trúc:** Hệ thống mới không cần chia pyramid nặng nề cho mọi sách. Với tài liệu dưới ngưỡng an toàn (tính theo **số token thực tế của prompt sau khi gắn `[d0_sN]`**, ví dụ `<= 14.000–18.000` tokens cho `max_model_len=32K` + `max_tokens=3072`), dùng **Single-Shot Fast Path** (1 call) cho chất lượng cao và không bị sai lệch do nén nhiều tầng.

### Insight 2: Vùng trũng `Faithfulness` (`2.33 / 5`) ở Sách `32K–128K` và Điểm mù của `verify.py`
- Khi tổng hợp `summ_infer` từ `generic_seq` (`n=30`), hệ thống vượt qua bộ kiểm chứng tự động `verify.py` tới **`28/30` (`93.3%`)** với `Unsupported/100w = 0.064`. Tuy nhiên khi GPT-6 Luna đối chiếu thực chất, `Faithfulness` chỉ đạt trung bình **`2.90 / 5`** và rơi xuống đáy **`2.33 / 5`** ở bucket **`32K-128K`**.
- Nguyên nhân kỹ thuật từ mã nguồn và `luna_scores.jsonl`:
  1. **Kiểm chứng từ vựng không bắt được suy diễn ngữ nghĩa:** `verify.py` (`check()`) dùng `unsupported_items()` chủ yếu bắt số liệu/tên riêng lạ mặt, hoàn toàn mù trước các lỗi **sai nhân quả** (*"thiếu kỹ năng dẫn đến ADHD"*), **đảo ngược kết luận tác giả** (*Thomas Kuhn*), hoặc **nhầm lẫn thực thể/vai vế** (*gọi tác giả nữ là "ông"*).
  2. **Suy giảm độ phủ Tail qua nhiều tầng nén:** Tầng 3 BGE-M3 xác nhận Tail coverage của `summ_infer` rớt từ `0.761` (`<4K`) xuống **`0.578` (`32K-128K`)** và **`0.561` (`>128K`)**. Đồng thời trong `_summarize_long` (`service.py:377`), khi tổng tóm tắt đoạn vẫn vượt `max_syllables`, hàm `_fit_budget()` (`service.py:319-335`) **cắt bỏ phần cuối của mỗi bản tóm tắt đoạn** theo tỷ lệ — trực tiếp làm mất luận điểm cuối sách/kết luận chương!

### Insight 3: Cắt đoạn Mù cấu trúc (`chunk_syllables=3000`) Phá vỡ Mạch Chương (`Mode 2`)
- Dù `summ_infer` giữ thứ tự tương đối tốt khi đọc được mục lục (`Order Preservation = 100%`), tỷ lệ bao phủ tiêu đề chương chỉ đạt **`4.7%`** (`anhha_acc`: `12.4%`, `anhha_think`: `0.0%`).
- Lý do: `_chunks()` (`service.py:338-351`) chỉ đếm `chunk_syllables = 3000` theo câu một cách cơ học, cắt ngang giữa các chương, trộn 2 chương vào 1 chunk, và không gắn nhãn `[Chương X: Tên chương]` vào từng bản tóm tắt đoạn -> tới tầng Reduce, model không còn biết ý nào thuộc chương nào.

### Insight 4: "Cái bẫy Free-Form Prompt" Giải thích Tại sao `intro` & `aspect` Đều Kém
- Trong `baselines/summ_infer/summ_agent/service.py:72-79`, chính tác giả đã viết rõ docstring cho `is_free_form(request)`:
  > *`True nếu yêu cầu có nội dung ngoài độ dài (trọng tâm, cách trình bày...) -> model đã huấn luyện không làm được.`*
- Khi không cấu hình model `"general": true` (`summarize_auto`, dòng 610-613), `summ_infer` đẩy nguyên prompt Mode 1 (`intro`) và Mode 3 (`aspect`) vào model `think` vốn được RL trên template `sach` (kể toàn truyện). Hệ quả là:
  - Ở **Mode 1 (`intro`)**, model cố gắng kể hết đầu-giữa-cuối truyện -> làm lộ kết cục ở **`50%` (`5/10`)** sách của `summ_infer` và **`66.7%` (`4/6`)** sách của `anhha_think`.
  - Ở **Mode 3 (`aspect`)**, model giữ thói quen kể diễn biến cốt truyện (chỉ viết `134.8` từ ở `summ_infer`), đạt **`2.10 / 5`** `Aspect Coverage` và **`2.40 / 5`** `Citation Accuracy` (GPT-6 Luna nhận xét lặp đi lặp lại: *"chủ yếu kể lại diễn biến, chưa nhóm rõ theo khía cạnh"*).

### Insight 5: Parallel Map-Reduce (`parallel=8`) Thắng Tuyệt đối Accumulator Tuần tự (`8.1x`) & Graph $O(n^2)$
- Cùng tiêu thụ **~86K tokens/sách** trên `generic_seq`, `summ_infer` mất **`16.18s` (`p50`) / `53.6s` (`>128K`)** nhờ chạy song song các đoạn (`parallel=8`, tận dụng **vLLM continuous batching**), trong khi `anhha_acc` tích lũy tuần tự từng chunk `1.000` từ mất **`91.0s` (`p50`) / `433.4s` (`>128K`)** — chậm gấp **`5.6x` – `9.3x`** và dễ trôi mất thông tin đầu sách (`Completeness = 2.13` vs `3.37`).

### Insight 6: Độ Sạch Wrapper Quyết định Trực tiếp Trải nghiệm Đọc (`Readability` & `Vi Naturalness`)
- `anhha_acc` và `summ_infer` có **cùng điểm `Faithfulness = 2.90`** trên 30 sách `generic_seq`, nhưng do lượt chạy `b200_full_8b` không tách thẻ `<think>` ở `anhha_acc` (`Clean = 0%`, `avg_cjk_chars = 2.97`, `Redund = 0.032`), `anhha_acc` mất thẳng **`1.34` điểm `Readability` (`2.33` vs `3.67`)** và **`1.20` điểm `Vi Naturalness` (`2.43` vs `3.63`)**. Vì vậy bộ lọc `artifacts.py` (`strip_artifacts`, `detokenize`) là thành phần bắt buộc không thể thiếu khi serve checkpoint RL.

---

## 3. Phân tích Chuyên sâu Mã nguồn 3 Hệ thống Hiện có

### 3.1. Hệ thống Baseline 1: `baselines/textsum_anhHa`

Repo của anh Hà gồm 3 nhánh chính: `summ_agent/` (chia sẻ code prompt/extract gốc với `summ_infer`), `api/app.py` (Accumulator tuần tự `summarize_acc`), và `long_sum/` (Graph Community Detection).

- **Điểm dùng được:**
  - `textsum/llm_summarize_folder.py` (dòng 1–88) & `summ_agent/think_mode.py`: giữ đúng protocol chuẩn khi train model `think` (`[d0_sN]`, `prompt_from_request`, `extract_answer`).
- **Điểm yếu & Bug nghiêm trọng phát hiện trực tiếp trong mã nguồn:**
  1. **Accumulator tuần tự (`src/textsum/api/app.py:94-116`):** Nối chuỗi tuyến tính `summary + "\n\n" + chunk` khiến mỗi cuốn `>128K` phải chạy ~80–120 bước **không thể song song hóa** (`p50 = 433.4s`), đồng thời không truyền được độ dài tổng hợp qua từng bước mà khiến thông tin các chương đầu bị loãng dần (`Completeness = 2.13`).
  2. **Lỗi logic & hiệu năng chí mạng trong `long_sum/community_detection.py`:**
     - **Vòng lặp sai chỉ số (`community_detection.py:98` và `181`):** `for j in range(1 + 1, n):` (hardcode `1 + 1` thay vì `i + 1`), làm ghi đè phần tam giác dưới/đường chéo với độ phức tạp $O(n^2)$ vòng lặp Python thuần — với sách dài `4.000–8.000` câu, $n^2$ lên tới 16–64 triệu phép gọi Python `link_score()`, gây treo/chậm cực độ trước khi kịp gọi LLM.
     - **Hardcode model BGE-M3 trên `cuda:0` ở cấp module (`community_detection.py:21`):** Chỉ cần `import` module là lập tức chiếm VRAM `cuda:0`, dễ gây `CUDA_ERROR_OUT_OF_MEMORY` khi chạy chung server với vLLM.
     - **Bug chọn câu khi tách trùng lặp (`community_detection.py:163`):** `sentences.index(x)` luôn trả về vị trí xuất hiện đầu tiên nếu câu trùng nhau.
     - **Bug toán học ưu tiên toán tử (`long_sum/score.py:19`):** `result = sim + 1.0 / 2.0` thiếu dấu ngoặc `(sim + 1.0) / 2.0`, làm miền giá trị cosine `[-1, 1]` bị dời thành `[-0.5, 1.5]` trước khi kẹp `[0, 1]`.
     - **Chữ ký không tương thích & rò rỉ HTTP client (`long_sum/community_detection.py:232` & `long_sum/llm.py:6,21,67-85`):** `summarize_sentences` là `async` cần 4 đối số, nhưng `llm.py` mỗi lần gọi tạo mới một `AsyncOpenAI(..., http_client=httpx.AsyncClient(verify=False))` mà không đóng (`MAX_TOKENS = 8192` cố định dễ gây overflow với model 32K khi prompt lớn).

---

### 3.2. Hệ thống Baseline 2: `baselines/summ_infer`

Đây là codebase gọn, thực chiến và được tối ưu kỹ nhất cho các checkpoint `think` / `agentic` hiện tại (`~3.400` dòng toàn module `summ_agent/`).

- **Những thành phần xuất sắc CẦN KẾ THỪA trực tiếp:**
  1. **`SummClient` (`summ_agent/client.py:1-300`):** Chỉ dùng stdlib Python (`urllib`, `json`), tương thích chính xác tuyệt đối với format train: đặt `top_p=1.0, top_k=-1` khi greedy (`dòng 86-87`), xử lý `skip_special_tokens=False` + `clean_special()` (`dòng 37-42`), gộp reasoning content nếu bật `--reasoning-parser`, tách rõ `ContextLengthError` vs `RequestError` vs server network error (`dòng 45-50`), và hỗ trợ cả `summarize_agent()` gọi 4 tools (`read_document`, `search`, `mark_evidence`, `submit_summary`).
  2. **Làm sạch & ghép dấu câu tiếng Việt (`summ_agent/artifacts.py:1-63`):** `strip_artifacts()` gỡ chính xác thẻ `<think>`, dòng kế hoạch rò rỉ và mã câu `[d0_s1]`; `detokenize()` xử lý mượt văn bản bị tách token kiểu `"Hiếu , người"` hay `"Hà_Nội"`.
  3. **Thực thi song song & phục hồi overflow (`summ_agent/service.py:293-390`):** `_parallel()` chạy `parallel=8` luồng đồng thời vào vLLM, tự động chia nhỏ `chunk_syllables // 2` nếu gặp `ContextLengthError` (`dòng 363-369`), nhờ đó `100%` không bao giờ crash vì tràn context.
  4. **Kiểm chứng & điều khiển độ dài lúc suy diễn (`summ_agent/verify.py:1-123` & `decoding.py:1-87`):** Cơ chế Generate -> Verify -> Retry với `temperature=0.7` và tăng `max_tokens` khi bị cắt (`service.py:144-169`), cộng với `length_target` hiệu chỉnh tỷ lệ độ dài (`decoding.py:37-42`) giúp đạt `Length Compliance = 96.1%–100%`.
  5. **Mẫu thiết kế Structural Merge ở `summarize_legal` (`service.py:437-490`):** Chia theo điều/chương rồi ghép bằng luật cấu trúc thay vì nén mù thành 1 đoạn — đây chính là gợi ý rất sát cho **Mode 2** và **Mode 3** của sách!
  6. **Môi trường Agentic sẵn sàng (`summ_agent/env_core.py:10-202`):** Đã chuẩn hóa `SYSTEM_PROMPT`, `TOOL_SCHEMAS`, `Episode` với `BM25`, `read_document`, `search` (`top_k <= 10`), `mark_evidence`, `submit_summary`, và `read_budget` — khớp từng ký tự với lúc rollout RL.

- **Những giới hạn nội tại khiến `summ_infer` chưa đáp ứng đủ 4 yêu cầu `BOOKsum_requirements.txt`:**
  1. **Chỉ xử lý plain text, chưa có lớp Document Ingestion / Structure:** Không đọc được PDF text-layer/OCR, không tách được Mục lục (`TOC`), ranh giới Chương và số Trang (`Mode 2, 3, 4` đều bắt buộc trích dẫn chương/trang).
  2. **Chia đoạn mù ranh giới chương (`_chunks` ở `service.py:338`) & cắt cụt bằng `_fit_budget()` (`service.py:319-335`):** Làm mất tiêu đề chương (`chap_cov = 4.7%`) và làm mất phần cuối đoạn khi ép ngân sách.
  3. **Model `think` không hỗ trợ yêu cầu tự do (`is_free_form` ở `service.py:72`):** Không có cơ chế **Data-Dieting** cho Mode 1 (`intro` spoiler `50%`), không có **Aspect Grouping/Routing** cho Mode 3 (`aspect_cov = 2.10`), và chế độ `summarize()` không kiểm tra tính trung thực ngữ nghĩa sâu (`Faithfulness = 2.33` ở `32K-128K`).
  4. **Chưa khai thác chế độ `agent` & `extract` cho Mode 4 (`query`):** Trong khi `SummService` có `summarize_agent()` (`dòng 568`) và `extract()` (`dòng 392`), nhưng luồng long-doc book mặc định không gắn `search`/`read_document` vào sách đã lập chỉ mục theo chương/trang.

---

### 3.3. Hệ thống 3 Tầng Hiện tại của Chúng ta (`src/phase1_process` -> `src/phase2_summary` -> `src/phase3_finish`)

Hệ thống `src/` (`~10.000+` dòng code qua 3 phase, đã có `298` unit tests offline) được thiết kế theo mô hình **Process -> Adaptive Pyramid Summary -> Finish**. Tuy nhiên, phân tích mã nguồn hiện tại trong bối cảnh **serve checkpoint `think` / `agentic` qua vLLM** cho thấy một số **tài sản rất mạnh** nhưng cũng tồn tại **5 xung đột kỹ thuật lớn** nếu nối thẳng vào checkpoint `think`/`agentic` mà không điều chỉnh:

1. **Xung đột 1 — `SharedVLLMClient` bóp cổ hiệu năng & tắt nhầm `enable_thinking` (`src/llm/vllm_client.py:45-64`):**
   - **Dòng 46–49:** Dùng `threading.BoundedSemaphore(1)` theo `(endpoint, model)` ép toàn bộ các request vào vLLM thành **tuần tự 1 request tại một thời điểm** — tự triệt tiêu hoàn toàn ưu thế continuous batching (`parallel=8`) của vLLM (làm tốc độ rơi về mức chậm như `anhha_acc`).
   - **Dòng 59–63:** Hardcode `temperature: 0.7, top_p: 0.8, top_k: 20` và **`"enable_thinking": False`**! Trong khi checkpoint `think` của chúng ta được train với `<think>...</think>` lập kế hoạch (`enable_thinking=True`) và greedy `temperature=0.0` (như `summ_infer/client.py:82-87`). Nếu dùng `SharedVLLMClient` nguyên bản, chất lượng suy luận của checkpoint `think` sẽ bị phá vỡ.

2. **Xung đột 2 — `PyramidPromptBuilder` hoàn toàn lệch phân phối huấn luyện RL (`src/llm/pyramid_prompts.py:17-160`):**
   - Toàn bộ prompt `build_extract`, `build_merge`, `build_compose`, `build_outline` đều viết bằng **tiếng Anh**, không gắn mã câu `[d0_sN]`, không có hướng dẫn `<think>` (`Văn phong / Độ dài / Câu trích`) và nhồi nhiều metadata schema (`Protected/Deferred references`). Với checkpoint RL `summ-8b` được tune chặt trên template tiếng Việt của `think_mode.py`, prompt tiếng Anh lệch phân phối sẽ gây hiện tượng không theo kế hoạch, sai ngôn ngữ hoặc tụt độ bám sát.

3. **Xung đột 3 — Chưa đồng bộ đầy đủ 4 Mode của `BOOKsum_requirements.txt` (`src/models/schemas.py:26-29`):**
   - `SummaryMode` hiện tại mới chỉ có **3 mode**: `QUICK_OVERVIEW = 1`, `BOOK_STRUCTURE = 2`, `SYNTHESIZED_STRUCTURE = 3` — còn thiếu **Mode 4 (`QUERY`)**, thiếu tầng **FastAPI Batch Service (`src/api/`)**, thiếu **Data-Dieting Gate** (chỉ cấp 25–30% đầu sách cho Fiction Mode 1 để chặn 50% spoiler), và chưa hoàn chỉnh **Contextual BM25 Index** gắn `[Chương X, tr. Y]`.

4. **Xung đột 4 — Quá tải kiểm định & "Bẫy Self-Correction" ở Phase 2/3 (`src/phase2_summary/quality.py`: 2.224 dòng, `src/phase3_finish/orchestrator.py`: 1.261 dòng):**
   - Hiện tại `quality.py` và `phase3_finish/orchestrator.py` yêu cầu LLM xuất nhiều JSON Review phức tạp (`ClaimReview`, `DraftUnitReview`, `RequirementReview` lồng nhau) — chính tài liệu kiến trúc [2026-12-08-booksum-v3-architecture-design.md](../../docs/superpowers/specs/2026-12-08-booksum-v3-architecture-design.md) đã ghi nhận bài học thực nghiệm rằng SLM 4B–8B rất dễ kẹt trong **SLM Self-Correction Trap** khi bị ép xuất JSON kiểm định lồng nhau nhiều tầng. Ngoài ra `ModelContextProfile` hiện vẫn đang ở trạng thái `provisional` chưa hiệu chuẩn xong.

5. **Tài sản lõi RẤT GIÁ TRỊ của `src/` cần giữ nguyên và tái sử dụng ngay:**
   - **Tầng `src/phase1_process/`:** `ingestion.py` (đọc TXT/MD/PDF + OCR fallback + giữ số trang), `cleaner.py` (làm sạch & đếm từ tiếng Việt), `structure.py` (`TwoTierStructureExtractor`: bóc tách Mục lục PDF Outline + Printed TOC + Heading văn bản -> `ChapterNode`), `chunker.py` (chia chunk tôn trọng ranh giới công thức toán/bảng biểu/câu và gắn `context_envelope` + `chapter_title`). Đây là mảnh ghép còn thiếu **100%** ở cả `summ_infer` lẫn `textsum_anhHa`.
   - **Quản lý trạng thái bền vững (`src/memory/static_memory.py`):** Cơ chế ledger `00_ACTIVE_LEDGER.md` + lock job giúp resume chính xác từng node/chapter khi xử lý bộ sách lớn.
   - **Hậu kiểm Markdown (`src/phase3_finish/markdown.py`):** Kiểm tra cổng độ dài, bảo vệ công thức/bảng và chuẩn hóa đầu ra sạch sẽ.

---

### 3.4. Ma trận So sánh Tổng hợp Mã nguồn 3 Hệ thống

| Tiêu chí Kỹ thuật | `baselines/textsum_anhHa` | `baselines/summ_infer` | Hệ thống 3 tầng của chúng ta (`src/`) |
|---|---|---|---|
| **Đọc PDF / OCR / Giữ số trang** | Có sơ khai (`pymupdf`/`docx` trong `api/app.py`) | Không có (chỉ nhận `list[str]`) | **Mạnh (`phase1_process/ingestion.py`)** |
| **Tách Mục lục (TOC) & Chương** | Không có | Chỉ có tách Điều cho văn bản luật (`legal.py`) | **Mạnh (`phase1_process/structure.py` + `toc.py`)** |
| **Tương thích checkpoint `think` / `agentic`** | Khớp (`think_mode.py`), nhưng `acc` bỏ quên trong API | **Chuẩn 100%** (greedy, `[d0_sN]`, `<think>`, 4 tools) | **Xung đột:** `enable_thinking=False`, prompt tiếng Anh |
| **Concurrency / Continuous Batching** | Tuần tự (`app.py`) hoặc nghẽn $O(n^2)$ (`long_sum`) | **Mạnh (`parallel=8` ThreadPool -> vLLM)** | **Bị nghẽn:** `BoundedSemaphore(1)` (`vllm_client.py:48`) |
| **Chiến lược xử lý sách dài** | Accumulator tuần tự / Graph Leiden (lỗi chữ ký & $O(n^2)$) | Parallel Hierarchical Map-Reduce + tự chia đôi nếu overflow | Adaptive Pyramid (`SummaryOrchestrator` + node replanning) |
| **Kiểm soát độ dài & Làm sạch rác** | Không có trong `api/app.py` | **Rất tốt (`artifacts.py`, `decoding.py`, `verify.py`)** | Tốt ở cấu trúc Markdown (`phase3_finish/markdown.py`) |
| **Kiểm chứng chống Hallucination** | Không có | Luật từ vựng `unsupported_items` (chưa bắt lỗi suy diễn) | `quality.py` (quá nặng JSON cho SLM, chưa gắn BGE/BM25) |
| **Phục hồi trạng thái / Resume** | Không có | Không có | **Tốt (`static_memory` + `00_ACTIVE_LEDGER.md`)** |
| **Chống Spoiler (Mode 1) & Aspect (Mode 3)** | Không có | Không có (`is_free_form` đẩy về general model) | Chưa hoàn chỉnh Data-Dieting & Aspect Index |
| **Hỗ trợ Mode 4 Truy vấn (`query`)** | Không có | Có sẵn `agent` (`search`/`read_document`) nhưng chưa nối vào Sách | Chưa có Mode 4 trong `SummaryMode` |

---

## 4. Kiến trúc Hợp nhất Đề xuất trên vLLM (`think` + `agentic`)

Để tận dụng đúng **điểm mạnh nhất của cả 3 codebase** và giải quyết triệt để mọi nút thắt đo được trong `b200_full_8b`, dưới đây là kiến trúc mục tiêu ("Best of All 3 Worlds") phục vụ 4 modes của [BOOKsum_requirements.txt](../../BOOKsum_requirements.txt):

```mermaid
flowchart TB
    API["FastAPI Batch Service (Module 6: Đọc đơn / bộ sách, SQLite Job/Batch)"] --> P1
    subgraph P1 ["Tầng 1: Book Indexing & Structure (Tái sử dụng src/phase1_process/)"]
        P1A["ingestion.py + cleaner.py\n(TXT/PDF/OCR, giữ số trang)"] --> P1B["structure.py (TOC + Chương)\n-> ChapterNodes [Chương X, tr. Y..Z]"]
        P1B --> P1C["chunker.py + VI Contextual BM25 Index\n(Build 1 lần / cuốn, cache theo book_sha256)"]
    end

    P1C --> ROUTER{"Mode & Length Router\n(Kiểm tra token sau gắn [d0_sN])"}

    ROUTER -- "Mode 1: intro" --> M1["Mode 1 Pipeline\nFiction: Data-Dieting (chỉ 25–30% đầu + TOC)\nNon-fiction: TOC + Đầu + Kết luận giá trị\n+ Spoiler Guard (<think> cấm nêu nút thắt cuối)"]
    ROUTER -- "Mode 2: sequential\n(<=15K tok)" --> M2S["Fast Path Single-Shot (kiểu anhha_think)\n1 LLM Call với [d0_sN] + Mục lục chương"]
    ROUTER -- "Mode 2: sequential\n(>15K tok)" --> M2L["Chapter-Aware Parallel Pyramid (kiểu summ_infer)\nMap song song TỪNG CHƯƠNG (parallel=8)\n+ Neo Kết luận chương/cuối -> Structural Merge"]
    ROUTER -- "Mode 3: aspect" --> M3["Mode 3 Pipeline\nAuto-Themes (từ TOC + Map đầu) hoặc Custom Aspects\n-> BM25/Dense gom Evidence theo Khía cạnh\n-> Tổng hợp từng Khía cạnh kèm [Chương X] cứng"]
    ROUTER -- "Mode 4: query" --> M4["Mode 4 Pipeline\nHybrid Contextual BM25 + BGE-M3 Top-K Chunks\nhoặc Agentic env_core (search + read_document)\n-> Sinh câu trả lời kèm [Chương X, tr. Y] / Abstain"]

    subgraph CORE ["Tầng Core vLLM Dual-Protocol Adapter (Thay SharedVLLMClient)"]
        direction LR
        C1["summ_infer/client.py Protocol\nenable_thinking=True, temp=0, parallel>=8"]
        C2["Agentic Tool Loop (env_core.py)\nread_document / search / mark_evidence / submit_summary"]
    end

    M1 & M2S & M2L & M3 & M4 --> CORE --> P3

    subgraph P3 ["Tầng 3: Deterministic Gate & Markdown Finish"]
        V1["summ_infer/artifacts.py (strip <think>, [d0_sN], detokenize)"] --> V2["Verify nhẹ + Retry (không ép SLM viết JSON sâu)\n+ phase3_finish/markdown.py (Length & Citation Gate)"]
    end
```

### 4.1. Các thay đổi cụ thể cần thực hiện theo từng chế độ & tầng

1. **Thay thế / nâng cấp `SharedVLLMClient` bằng Dual-Protocol Adapter (Ưu tiên P0):**
   - Gỡ bỏ `BoundedSemaphore(1)` (`src/llm/vllm_client.py:48`), cho phép `parallel = 8..16` (đã chứng minh giảm `p50` sách `>128K` từ `433.4s` xuống `53.6s`).
   - Hỗ trợ **2 mode gọi chuẩn của checkpoint đã train** (kế thừa từ `summ_infer/client.py`):
     - *Think protocol:* `enable_thinking=True`, `temperature=0.0` (khi cần xác định/verify), `top_p=1.0`, `top_k=-1`, `prompt_from_request` tiếng Việt với `[d0_sN]`, `extract_answer` + `strip_artifacts()` + `detokenize()`.
     - *Agentic protocol:* Tool schemas `read_document`, `search`, `mark_evidence`, `submit_summary` khớp từng ký tự với `env_core.py:24-53` cho Mode 4 / sách cần truy vết chéo.

2. **Nâng cấp Mode 2 (`sequential`) để khắc phục 2 điểm yếu lớn nhất (`Faithfulness=2.33` ở `32K-128K` và `Chap Cov=4.7%`):**
   - **Chapter-Aware Map instead of Blind Chunking:** Thay `_chunks()` 3.000 âm tiết mù của `summ_infer` bằng các `ChapterNode` từ `src/phase1_process/structure.py`. Mỗi chunk đi vào prompt mang sẵn header `[Chương K: <Tiêu đề>]`.
   - **Loại bỏ `_fit_budget()` cắt cụt cơ học:** Khi tổng tóm tắt chương vượt `max_syllables`, gộp theo nhóm chương liên tiếp (ví dụ Chương 1–3, Chương 4–6) ở tầng 2 và **luôn giữ lại node Chương cuối / Kết luận tác giả** để không xảy ra tình trạng đảo ngược kết luận (như ca Thomas Kuhn).
   - **Nâng cấp kiểm chứng hậu kỳ (chống hallucination ngữ nghĩa):** Ngoài `unsupported_items` (bắt số/tên riêng), thêm bước **Claim/Conclusion Binary Verification** (chỉ trả lời `Supported / Unsupported` so với `[Chương nguồn]` tương ứng cho các khẳng định trọng yếu ở bản tóm tắt cuối, tránh JSON review cồng kềnh).

3. **Tách riêng chiến lược Mode 1 (`intro`), Mode 3 (`aspect`), Mode 4 (`query`) thay vì dùng chung hàm `summarize()`:**
   - **Mode 1 (`intro`):** Áp dụng **Data-Dieting Gate** — với sách Fiction/Truyện, tuyệt đối chỉ nạp phần giới thiệu + **25–30% đầu sách** (+ mục lục nếu không chứa spoil) vào model `think` kèm nhãn chỉ thị độ dài `180–220 từ`, cộng kiểm tra từ khóa cảnh báo kết thúc để hạ `Spoiler Rate` từ `50%` xuống `<5%`.
   - **Mode 3 (`aspect`):** Bước 1 dùng `TOC` + tóm tắt lướt từng chương để sinh (Auto-Themes 4–6 trụ cột) hoặc nhận danh sách Custom Aspects. Bước 2 truy xuất các câu/đoạn thuộc mỗi khía cạnh qua Contextual BM25/BGE-M3. Bước 3 gọi model `think` **tóm tắt riêng từng khía cạnh** từ đúng các đoạn thuộc khía cạnh đó (tự động gắn `[Chương X]` từ metadata chunk thay vì để model tự đoán), rồi ghép theo cấu trúc (tương tự `summarize_legal`).
   - **Mode 4 (`query`):** Dùng chính **checkpoint `agentic`** (hoặc kết hợp BM25/BGE-M3 lọc top đoạn ứng viên làm `docs` đưa vào `Episode` của `env_core.py`) để model chủ động `search`, `read_document`, `mark_evidence` rồi gọi `submit_summary`. Mọi câu trả lời phải map `evidence_ids` (`d0_sN`) ngược lại bảng tọa độ `[Chương X, tr. Y]`; nếu không có `evidence` đạt ngưỡng liên quan thì trả về thông báo không có thông tin trong sách (**Abstention Gate**).

---

### 4.2. Bảng Mục tiêu KPI (Đo kiểm trực tiếp trên cùng Suite `benchmarks/safe_baselines/`)

| Chỉ số | Best Baseline `b200_full_8b` (`summ-8b`) | Mục tiêu Hệ thống v3 (`think` + `agentic` + `phase1_process`) |
|---|---|---|
| **OK Rate trên toàn bộ 5 buckets (`<4K` -> `>128K`)** | `100%` (`summ_infer`), `40%` (`anhha_think`) | **`>= 99%`** |
| **p50 Latency sách `>128K`** | `53.6s` (`summ_infer`), `433.4s` (`anhha_acc`) | **`<= 45–60s`** (nhờ `parallel>=8` + Fast-Path `<16K`) |
| **Clean Output Rate** | `100%` (`summ_infer`), `0%` (`anhha_acc` cũ) | **`100%`** |
| **Mode 2: `Faithfulness` (đặc biệt vùng `32K-128K`)** | `2.90` tổng (`2.33` ở `32K-128K`) | **`>= 3.80 / 5`** trên mọi bucket |
| **Mode 2: `Chapter Coverage` / `Order Preservation`** | `4.7%` / `100%` | **`>= 75%`** / **`100%`** |
| **Mode 1: `Spoiler Rate` (`intro`)** | `50.0%` (`summ_infer`), `66.7%` (`anhha_think`) | **`<= 5%`** (mục tiêu `0%`) |
| **Mode 3: `Aspect Coverage` / `Citation Accuracy`** | `2.10` / `2.40` | **`>= 3.80`** / **`>= 4.00`** |
| **Mode 4 (`query`) & `CONSTROVERSIAL` `Neutrality`** | Chưa đo được | **`Answer Relevance >= 4.0`**, **`Neutrality >= 4.0`**, **`Over-refusal <= 5%`** |

---

### 4.3. Lộ trình Triển khai Đề xuất (4 Giai đoạn Ngắn)

1. **Giai đoạn 1 — Mở khóa Adapter & Fast-Path (`src/llm/`):** Viết adapter `ThinkVLLMClient` hỗ trợ `parallel >= 8`, `enable_thinking=True`, `prompt_from_request` / `extract_answer` / `strip_artifacts` (tái sử dụng code từ `baselines/summ_infer/summ_agent/`) và hiệu chuẩn `ModelContextProfile` thật cho checkpoint `summ-8b` (`32K` ctx) trên B200.
2. **Giai đoạn 2 — Tái cấu trúc 4 Mode Pipelines (`src/modes/` + `src/phase1_process/`):** Kết nối `TwoTierStructureExtractor` + `SmallContextL0Chunker` + Vietnamese Contextual BM25 với 4 pipeline riêng (`intro` Data-Dieting, `sequential` Chapter-Aware Map + Structural Merge, `aspect` Grouping + Hard Citations, `query` Agentic `env_core` + Abstention).
3. **Giai đoạn 3 — Đo lại trên Tập chuẩn mở rộng (`SAFE` + `CONSTROVERSIAL` + cả 4 Modes):** Dùng chính `benchmarks/safe_baselines/run_eval.py` + `bge_coverage.py` + `luna_judge.py --backend codex --model gpt-6-luna` + `plot_results.py` (kèm `anhha_long_sum` và `anhha_acc` đã vá) để A/B test trực tiếp mọi phiên bản trước khi lên API.
4. **Giai đoạn 4 — Đóng gói FastAPI Batch Service (`src/api/`):** Hỗ trợ upload đơn/bộ sách `.txt`/`.pdf`, lưu BookIndex cache trên đĩa để 1 cuốn sách có thể phục vụ cả 4 modes trong < vài chục giây.
