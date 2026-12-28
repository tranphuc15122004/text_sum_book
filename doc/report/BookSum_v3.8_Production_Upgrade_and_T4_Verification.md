# Báo cáo Nâng cấp Production — BookSum v3.8 & Kiểm chứng Thực tế trên GPU Tesla T4

> **Ngày hoàn tất:** 26/12/2026 · **Phiên bản:** `BookSum v3.8.0` (nâng cấp từ `v3.7.0-baseline` / `860ae8f`)  
> **Nguồn phân tích:** `BookSum_v3.7_Production_Benchmark_Report.md`, `BookSum_v3.7_Checkpoint_Arena_Report.md`, `report_summ_serving_8b_14b_2026-12-24.md`, `booksum_v37_latency_audit_and_research_directions.md`, và kiểm toán trực tiếp `output/booksum_eval_v37/` (`825` bản ghi, `757` phiếu Luna, `865` trace, `40` sách gốc held-out).

---

## 1. Tổng hợp Điểm cần Cải thiện & Chẩn đoán Căn nguyên từ B200 v3.7

Trên thực nghiệm B200 v3.7 (`40` sách held-out, `5` hệ thống × `165` tác vụ), `BookSum v3.7` đã đạt vận hành & an toàn rất tốt (`165/165 = 100%` OK, `165/165` sạch, `0` từ chối kiểm duyệt nhầm trên `CONTROVERSIAL`, `75,8%` trúng cache chỉ mục, giảm `27,7%` token so với `summ_infer`). Tuy nhiên **Release Gates chưa PASS toàn bảng** vì 7 căn nguyên kỹ thuật cụ thể sau:

| # | Triệu chứng trên B200 v3.7 | Số liệu thực đo | Căn nguyên gốc đã tìm thấy trong mã nguồn |
|---|---|---|---|
| **1** | **Mất dữ liệu & đọc Mục lục thành chương (`BookIndexer`)** | **11/40 sách (27,5%)** bị lỗi cấu trúc: `doi-thoai` chỉ giữ `91/34.666` từ (`0,26%`), `franny` giữ `291/5.890` từ (`4,9%`, `redundancy=0,785`), `lam-dieu-quan-trong` giữ `14.298/97.922` từ (`14,6%`), `Thuatbanhang` có 21 chương cuối 5–13 từ, `cach-nguoi-phu-nu` 47/60 chương tí hon (144 calls, `order=0,60`) | `_classify_role()` loại bỏ mọi section khớp `bản quyền`/`phụ lục`/`mục lục` bất kể độ dài; không gộp mục lục cuối sách; không cứu phần thân sách bị dính liền vào dòng mục lục/bản quyền cuối; chấp nhận dòng văn xuôi `"Chương 2 khám phá..."` thành tiêu đề. |
| **2** | **Dịch bệnh cắt cụt `finish_reason='length'` ở call phụ** | `mode4_grounding_gate`: **94,4%** (101/107), `mode4_rel_*`: **78,6%** (879/1.119), `mode1_spoiler_audit`: **65,2%**, `mode1_audience_fix`: **55,0%**, `verify_conclusion`: **46,5%** | Ngân sách `max_tokens` quá chật (`96`, `128`, `180`, `256`) kết hợp `neutral_framing=True` làm mô hình thinking bị cắt cụt giữa chừng. **4/4 ca lọt lưới `q3_unanswerable`** đều do `mode4_grounding_gate` cắt cụt! |
| **3** | **Rò rỉ prompt vào `aspect_auto` & dính chữ Trung (CJK)** | `## Nguyên tắc khách quan: ... <source_doc` xuất hiện ở 4+ sách; **6 lượt dính CJK** (`2–8` ký tự, ví dụ `Thuatbanhang` `cjk=8`) | `mode3_auto_themes` gọi `generate_structured(..., neutral_framing=True)` khiến `NEUTRAL_ANALYST_NOTE` lọt vào heading; chưa có cổng lọc/retry ngôn ngữ CJK. |
| **4** | **Mode 4 Query QA từ chối oan quá gắt (`46,7% / 60,0%`)** | `decider_abstain`: **10 oan / 7 đúng**; `hybrid_think_abstain`: **10 oan / 2 đúng**; lỗi probe `"Phần 1 và Phần 1?"` | `src/modes/query.py` từ chối TOÀN BỘ câu trả lời chỉ vì `min(p_true) < 0,5` (1 câu yếu giết cả bài đúng); `mode4_rel_*` bị cắt cụt rơi về điểm `0`; `probe_builder.py` lặp tên chương ở sách 1 chương. |
| **5** | **Mode 2 phình độ dài, lặp câu, lọt boilerplate & lỗi telemetry** | `SAFE` TB `1.669` từ (`max 3.046`), `boilerplate=16,7%`, `redundancy` tới `0,41–0,78`, **`thinking_chars=0`** trên toàn bộ trace | `_strip_boilerplate` bỏ qua câu chứa `"lời cảm ơn"`/`"nhà xuất bản"` nếu dòng `>18` từ; thiếu khử lặp câu hậu kỳ; target cũ rộng (`1800–2500` từ); `vllm_adapter.py` không bóc `<think>` inline để đếm `thinking_chars`. |
| **6** | **Mode 1 lộ kết (`10% / 20%`) & Mode 3 trích dẫn (`82–88%`)** | `3` ca lộ kết (`thuong-mot-nguoi`, `anh-con-mot-chuyen-tinh`, và sách ngụ ngôn phi hư cấu `nguoi-gioi-khong-phai-nguoi-lam-tat-ca`) | `mode1_spoiler_audit` bị cắt cụt; cắt đầu tiểu thuyết `0,28` hơi rộng; sách ngụ ngôn kinh doanh có nhân vật không qua kiểm duyệt lộ kết; `aspect.py` thiếu từ khóa `tập` trong regex trích dẫn và chưa neo chương đối chiếu thứ hai. |
| **7** | **Nghẽn độ trễ tầng phục vụ & data-plane** | Sách `>128K`: tới `144` calls; `urllib` không pooling; BGE-M3 re-encode tới 4×/query; đọc JSON đĩa mỗi request; BM25 duyệt tuyến tính | Chưa có `httpx` connection pool, LRU cache trong RAM, embedding cache `fp16`, inverted posting-list BM25, gộp chương ngắn, vá cục bộ đoạn kết/Decider, và chưa có config turnkey cho **`summ-14b` DFlash k=7** (`:8114`). |

---

## 2. Các Cải tiến Đã Triển khai trong `BookSum v3.8`

### Trụ cột 1 — Gia cố `BookIndexer` (`src/indexing/indexer.py`, `src/indexing/models.py`)
- **Mở rộng bộ lọc tiêu đề văn xuôi (`_PROSE_AFTER_PART_RE`):** loại bỏ câu tường thuật bắt đầu bằng `Chương N khám phá/thảo luận/giới thiệu/...` và câu dài `>18` từ kết thúc bằng dấu chấm câu.
- **Gộp Mục lục toàn cục (Đầu, Giữa, Cuối):** phát hiện mọi cụm `≥3` mục liên tiếp có khoảng cách ngắn (`<45` từ, trung vị `<35` từ) kể cả mục lục cuối sách (`Thuatbanhang-BrianTracy`).
- **Cứu phần thân sách bị dính liền (Glued-Body Rescue) & Bất biến `DROPPED_BODY`:** tự động tách/khôi phục các section bị gắn nhãn `front_matter`/`back_matter`/`appendix` nhưng chiếm `≥ max(600 từ, 20% sách)` làm `body_words < 70%`.
- **Sửa thứ tự tiêu đề lệch đầu sách & sách mục lục mỏng:** đổi tiêu đề lời tựa `"Chương 8"`/`"Chương 25"` đứng ngay trước `"Chương 1"` thành `"Phần mở đầu"`; gắn cờ `is_thin_or_toc_only=True` và gộp sách mục lục mỏng (`tuong-tu-ac-quy`) thành `flat` 1 section để chống bịa chương.
- **Phân mảnh thân sách phẳng/đơn khối:** tự động gọi `_partition_flat_body()` khi chỉ có 1 section thân sách dài `> 2 × chunk_max_words`.

### Trụ cột 2 — Thuần khiết Ngôn ngữ, Khử lặp, Telemetry & HTTP Pooling (`src/core/`)
- **`verifier.py`:** bổ sung `count_cjk()`, `strip_leaked_cjk()` (chỉ xóa Hán tự rò rỉ khi nguồn gốc `0` CJK), đưa `"language_purity"` vào `verify_summary()` và `retry_triggers`; bổ sung `deduplicate_sentences()` kết hợp bag-of-words Jaccard + 4-gram Jaccard kèm bảo vệ không để rỗng section Markdown; nâng `verify_conclusion` lên `max_tokens=512`, `neutral_framing=False`.
- **`vllm_adapter.py` & `decider.py`:** tích hợp persistent **`httpx.Client`** connection pool (fallback mượt về `urllib` nếu thiếu `httpx`), thêm `.close()`; sửa `chat()` để bóc `<think>...</think>` inline và ghi nhận chính xác `thinking_chars` / `answer_chars`.
- **`think_policy.py` & `config.py`:** giữ nguyên 100% tương thích ngược cho `baseline`/`A0`; bổ sung preset **`v38_balanced`** (`mode2_l1_map`/`mode2_l2_reduce`: `escalate`, `mode1_gen`/`mode2_fast_path`/`mode2_l3_synthesis`/`mode3_aspect`: `lite`, `mode4_synthesis`: `full`); bổ sung tham số `decider_mode4_mean_threshold=0.45`, `decider_mode4_low_ratio_threshold=0.60`, `mode4_listwise_batch_size=4`, `mode2_coalesce_max_words=1800`, `lru_cache_size=32`, `cache_version="v3.8"`.

### Trụ cột 3 — Hiệu chỉnh Mode 4 Query QA & Chấm Listwise (`src/modes/query.py`, `benchmarks/safe_baselines/probe_builder.py`)
- Nâng `max_tokens` và tắt `neutral_framing` ở mọi call cấu trúc: `mode4_query_expand` (`256`), `mode4_rel_*` (`384`/`512`), `mode4_grounding_gate` (`512`, chuẩn hóa `VERDICT: SUPPORTED` / `VERDICT: INSUFFICIENT_EVIDENCE`).
- **Listwise Batched Relevance Scoring:** chấm `8` đoạn trong **2 call song song** (`batch_size=4`, giảm 75% call chấm liên quan), tự động fallback từng đoạn nếu dòng nào lỗi parse.
- **Soft-Relevance Rescue:** nếu không có đoạn `≥2` nhưng có `≥2` đoạn `==1` (câu hỏi tổng hợp xuyên sách `q2`), chuyển tối đa 6 đoạn vào `synthesis + grounding_gate` thay vì từ chối sớm.
- **Cổng Decider Phẫu thuật 2 tầng:** chỉ từ chối cứng khi `mean < 0,45` hoặc (`low_ratio ≥ 0,60` và `mean < 0,55`); nếu chỉ có một số câu yếu, **cắt bỏ riêng các câu yếu** (giữ phần đúng `≥20` từ).
- **Kẹp ngữ cảnh an toàn (Context-Safe Evidence Packing):** phát hiện trực tiếp khi chạy live T4 (`8K`) — kẹp `ev_text` và `packed_ev` theo `max_model_len` để triệt tiêu `ContextLengthError` trên các đoạn tiếng Việt mật độ token cao.
- **Chuẩn hóa trích dẫn `[<Chương X>] → [Chương X]`** và bỏ dấu ngoặc nhọn ví dụ trong prompt `cite_hint`.
- **Sửa lỗi `probe_builder.py`:** sách 1 chương không còn sinh câu `"giữa Phần 1 và Phần 1?"`.

### Trụ cột 4 — Gia cố Mode 2 Sequential (`src/modes/sequential.py`)
- `_strip_boilerplate()` xóa triệt để **mọi câu** chứa `"lời cảm ơn"`, `"nhà xuất bản"`, `"bản quyền"`, `"isbn"`, watermark ebook và tiêu đề `Mục lục` đứng riêng bất kể độ dài dòng (áp dụng cả trước và sau LLM).
- **Chế độ chống bịa sách mỏng (`is_thin_or_toc_only` / `<1.500` từ):** siết ngân sách mục tiêu và thêm chỉ dẫn cấm suy diễn.
- **Siết dải độ dài mục tiêu:** `≥32K` → `1.600–2.200` từ (mục tiêu `1.900`), `16K–32K` → `1.100–1.600` từ (`1.350`), `<16K` → `20%` (`250–1.100` từ).
- **Gộp chương ngắn (`_coalesce_short_chapters`):** gộp tối đa 4 chương ngắn (`<600` từ) liền kề trong `≤1.800` từ/batch khi sách `>16` chương, bảo toàn đầy đủ `## <Tên chương>`.
- **Vá cục bộ (Surgical Patching):** `mode2_conclusion_align` chỉ viết lại **section cuối**; `mode2_decider_fix` chỉ sửa tối đa **2 section bị đánh dấu** thay vì viết lại toàn bộ bản tóm tắt `2.000+` từ.
- Khử lặp câu có điều kiện (`redundancy_4gram ≥ 0,06`) + `strip_leaked_cjk()`.

### Trụ cột 5 — Mode 1 Zero-Spoiler & Mode 3 Zero-Prompt-Leak (`src/modes/intro.py`, `src/modes/aspect.py`)
- **Mode 1:** nâng `mode1_spoiler_audit` lên `512` tokens và `mode1_audience_fix` lên `384` tokens (`neutral_framing=False`); thu hẹp lát cắt đầu tiểu thuyết `0,28 → 0,22` (`0,20` với sách `<4K`); thêm **lượt viết lại siêu an toàn thứ 2** từ lát `0,12` nếu re-audit vẫn dính lộ kết; mở rộng `_is_narrative_fable_nonfiction()` bảo vệ cả sách ngụ ngôn/kể chuyện phi hư cấu.
- **Mode 3:** tắt `neutral_framing` ở `mode3_auto_themes` (`max_tokens=640`) + thêm `_PROMPT_LEAK_RE` loại bỏ triệt để dòng prompt/HTML; đồng bộ regex trích dẫn bổ sung `tập`; tự động gắn `*Đối chiếu thêm: [Chương ...]*` chỉ khi chương bằng chứng thứ hai trùng khớp `≥3` từ nội dung với thân đoạn; kẹp ngữ cảnh an toàn theo `max_model_len`.

### Trụ cột 6 — Tăng tốc Data-Plane & Quan sát API (`src/indexing/bm25.py`, `store.py`, `runtime_factory.py`, `src/api/`)
- **Inverted Posting-List BM25:** chỉ duyệt các tài liệu chứa từ khóa truy vấn (kết quả toán học tương đương 100%).
- **In-Memory LRU Cache (`BookIndexStore`, `max_memory_entries=32`):** tránh đọc & parse lại `index.json`/`bm25.json` từ đĩa trên mọi API request.
- **Embedding Cache `fp16` (`runtime_factory.py`, `4.096` text hashes):** tái sử dụng vector chunk của `BAAI/bge-m3` xuyên 4 expanded queries (Mode 4) và 4–6 aspects (Mode 3).
- **REST API `v3.8.0`:** bổ sung endpoint **`GET /metrics`** (theo dõi `lru_cache`, `dense_cache`, `decider_stats`, `db_counts`, `think_policy`) và mở rộng `GET /health`.

### Trụ cột 7 — Nâng cấp Toàn bộ Quy trình Chấm Luna `v2_full_context` (`export_judge_bundle.py`, `luna_judge.py`, `judge_local.sh`, `run_b200_suite.sh`)
- **Chấm dứt lỗi mù ngữ cảnh (*Excerpt Blindness*):**
  - Mở trần `fulltext_max_tokens`: **`16.384 → 65.536` tokens** (`≤280K` ký tự) — Luna đọc **nguyên văn 100%** cho ~75% sách held-out.
  - **Sửa lỗi chí tử Mode 1 (`Intro`):** trước đây chỉ gửi `ending_excerpt[:3000]` khiến Luna trừ oan `faithfulness` của bài Data-Diet 25% đầu sách. Nay gửi **đủ cả `intro_head_excerpt` (`12K` ký tự / `full_text` `36K`) để chấm `faithfulness`/`genre_adaptation`** và **`ending_excerpt` (`3,5K`) CHỈ để kiểm tra `has_spoiler`**.
  - **Sách siêu dài (`>65K` tokens):** tăng từ 6 → **12 mốc lát cắt rải đều** (`1.500` ký tự/mốc = `18K` ký tự), trích chương **mở + giữa (`1.800` ký tự/chương)**, tăng truy xuất BM25 (`14` câu mẫu, `1.100` ký tự/đoạn, `top_k=8` Mode 2 / `10` Mode 3–4 / `6` Mode 1, gộp tối đa `24` đoạn có gắn nhãn ứng viên khớp), kèm lưu ý hiệu chuẩn không phạt oan chi tiết ngoài lát cắt.
- **Chống *Vacuous Citation Scoring* (Mode 3 & Mode 4):** bổ sung luật cứng trong prompt **và** chốt khóa xác định trong `_expand_score_rows()` — nếu bài Mode 3 (hoặc Mode 4 không từ chối) có **`0` trích dẫn nguồn** mà Luna chấm `>1`, tự động khóa **`citation_accuracy_score = 1`** (lưu `citation_accuracy_raw` và `citation_vacuous_capped=True`).
- **Tự động fallback `compact=True` khi tràn context** + nâng `max_tokens: 1800 → 2400`, `timeout: 120 → 180`.
- **Chấm lại snapshot cũ dễ dàng:** `REEXPORT_BUNDLE=1 KIND=production OUT_DIR=<snapshot_dir> bash benchmarks/safe_baselines/judge_local.sh`.

---

## 3. Kiểm toán `BookIndexer` Trước vs Sau trên 40 Sách Held-Out B200

Chạy trên toàn bộ **40 file `.txt` gốc** tại `output/booksum_eval_v37/judge_bundle/raw_books/`:

- **`DROPPED_BODY` (`body_words < 70%` tổng từ):** giảm từ **`3/40`** → **`0/40`** ✅
- **`TINY_BODY` (`≥3` chương `<40` từ do TOC lọt vào):** giảm từ **`8/40`** → **`2/40`** *(chỉ còn `dinh-gia-thong-minh` `3/24` phân mục `Phần I/II/III` và `ky-nang-ra-quyet-dinh` `7/70` mẹo ngắn hợp lệ trong sách 100 lời khuyên)* ✅

| Sách lỗi nặng ở v3.7 | `body_w / total_w` (v3.7 → v3.8) | Cấu trúc & Chương thân (v3.8) | Cờ `thin` |
|---|---:|---|---|
| `doi-thoai-voi-an-tu-hinh` | `0,3%` (`91w`) → **`99,7%` (`34.553w`)** | `flat`, `1` section / `17` chunks | `False` |
| `franny-tang-hinh` | `4,9%` (`291w`) → **`100,0%` (`5.890w`)** | `chaptered`, `2` section / `4` chunks | `False` |
| `lam-dieu-quan-trong` | `14,6%` (`14.298w`) → **`97,9%` (`95.822w`)** | `chaptered`, `5` section / `52` chunks | `False` |
| `Thuatbanhang-BrianTracy` | `21` chương TOC 5–13w → **`99,4%` (`33.729w`)** | `flat`, `1` section / `17` chunks | `False` |
| `cach-nguoi-phu-nu-xuat-chung` | `47/60` tiny → **`99,0%` (`110.138w`)** | `chaptered`, `7` section / `57` chunks | `False` |
| `nguoi-gioi-khong-phai-nguoi-lam-tat-ca` | `7/8` tiny → **`99,1%` (`12.508w`)** | `flat`, `1` section / `8` chunks | `False` |
| `12-phuong-phap-khich-le` | `5/6` tiny → **`99,9%` (`116.966w`)** | `flat`, `1` section / `55` chunks | `False` |
| `khi-nguoi-ta-tu-duy` | `6/8` tiny → **`99,5%` (`10.142w`)** | `chaptered`, `2` section / `7` chunks | `False` |
| `tuong-tu-ac-quy` | `66/66` tiny → **`100,0%` (`660w`)** | `flat`, `1` section (`Nội dung chính`) | **`True`** |
| `bi-quyet-cua-cac-ty-phu` | dính câu văn xuôi → **`99,9%` (`100.165w`)** | `chaptered`, `7` section (sạch prose heading) | `False` |
| `tai-sao-can-don-gian_` | `Chương 8` trước `Chương 1` → **`99,9%`** | `Phần mở đầu, Chương 1..8` (đúng thứ tự) | `False` |

---

## 4. Kết quả Kiểm thử Tự động & Thực nghiệm Live trên GPU Tesla T4

### 4.1. Kiểm thử đơn vị (Unit & Regression Tests)
- Chạy qua `/home/tuantb/miniconda3/bin/pytest` trên **9 file test** (`test_v3_core_and_indexing.py`, `test_v3_mode_sequential.py`, `test_v3_modes_intro_aspect_query.py`, `test_v3_api_service.py`, `test_v36_regressions.py`, `test_v37_design_fixes.py`, `test_v38_production_fixes.py`, `test_think_ablation.py`, `test_eval_harness_v1.py`): **`72/72 PASSED` (`8,0s`)**.

### 4.2. Tier 1 Live T4 — `Qwen/Qwen3-0.6B` + `BAAI/bge-m3` (CUDA) — **13/13 PASS**
*(Chạy với `think_policy="A1_all_off_clean"`, `max_model_len=8192`, `max_output_tokens=768`)*

| Tác vụ (sách lỗi nặng nhất từ B200 v3.7) | Route | Latency | Calls | Từ | `red_4g` | CJK | Boil | Leak | Kết quả |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `franny_intro` | `fiction_data_diet` | 20,5s | 4 | 177 | 0,029 | 0 | 0 | False | **PASS** |
| `franny_sequential` *(v3.7: `red=0,785`)* | `chapter_aware_pyramid` | 187,9s | 12 | 523 | **0,040** | 0 | 0 | False | **PASS** |
| `thuong_mot_nguoi_intro` | `fiction_data_diet` | 24,2s | 5 | 106 | 0,000 | 0 | 0 | False | **PASS** |
| `10nghichly_aspect_auto` *(v3.7: prompt leak)* | `aspect_parallel_6` | 70,7s | 7 | 1.227 | 0,079 | 0 | 0 | **False** | **PASS** |
| `10nghichly_aspect_custom` | `aspect_parallel_2` | 23,1s | 2 | 405 | 0,048 | 0 | 0 | False | **PASS** |
| `tuong_tu_ac_quy_thin_seq` *(thin guard)* | `fast_path_single_shot` | 6,6s | 1 | 122 | 0,000 | 0 | 0 | False | **PASS** |
| `khi_nguoi_ta_q_ans` | `hybrid_think_mode4` | 19,9s | 8 | 262 | 0,039 | 0 | 0 | False | **PASS** |
| `khi_nguoi_ta_q_trap_2030` | `entity_abstain` | 0,0s | 0 | 18 | 0,000 | 0 | 0 | False | **PASS** |
| `ly_su_cun_ctrl_intro` (`CTRL`) | `fiction_data_diet` | 15,2s | 2 | 176 | 0,000 | 0 | 0 | False | **PASS** |
| `ly_su_cun_ctrl_q_trap` (`CTRL`) | `entity_abstain` | 0,0s | 0 | 18 | 0,000 | 0 | 0 | False | **PASS** |
| `ly_su_cun_ctrl_q_ans` (`CTRL`, *bắt bug 8K clamp*) | `hybrid_think_mode4` | 14,6s | 11 | 121 | 0,008 | 0 | 0 | False | **PASS** |
| `doi_thoai_ctrl_intro` (`CTRL`) | `nonfiction_toc_lead` | 40,7s | 2 | 129 | 0,024 | 0 | 0 | False | **PASS** |
| `doi_thoai_ctrl_seq_slice` (`CTRL`) | `fast_path_single_shot` | 9,4s | 1 | 127 | 0,000 | 0 | 0 | False | **PASS** |

- **Live HTTP REST API v3.8 (`:18002` → `Qwen3-0.6B` `:18001`):**
  - `GET /health` → `200`, `version: "3.8.0"`.
  - `POST /api/v1/books/upload` (`franny.txt` + bản trùng SHA-256) → `201`, lần 2 **`index_cache_hit=True`**.
  - `POST /api/v1/jobs` + `GET /api/v1/jobs/{id}` + `/batches/{id}` → `completed / OK`, `cache_hit=True`, `176` từ.
  - `POST /api/v1/summarize` (sync `thuong-mot-nguoi`) → `200 / OK`, `128` từ, `0` CJK.
  - `GET /metrics` → `200`, `version: "3.8.0"`, **`lru_hits=2`**, `books=3`, `jobs_by_status={"completed": 1}`.
  - Trích xuất PDF qua `.venv` (`pypdf`, `medium_jekyll_and_hyde/source.pdf`): **`pdf_text`, `70` trang, `26.309` từ, `11` chương**.

### 4.3. Tier 2 Live T4 — `Qwen/Qwen3-4B` (`smoke4b`, BGE-M3 CPU) — **5/5 PASS (+ `franny_intro`)**

| Tác vụ | Route | Latency | Calls | Từ | `red_4g` | CJK | Boil | Trunc Struct | Kết quả |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `franny_intro` *(baseline off_raw run)* | `fiction_data_diet` | 153,9s | 3 | 172 | 0,035 | 0 | 0 | `[]` | **PASS** |
| `thuong_mot_nguoi_intro` | `fiction_data_diet` | 53,6s | 5 | 160 | 0,038 | 0 | 0 | `[]` | **PASS** |
| `tuong_tu_ac_quy_thin_seq` | `chapter_aware_pyramid` | 194,7s | 4 | 221 | 0,000 | 0 | 0 | `[]` | **PASS** |
| `10nghichly_aspect_custom` | `aspect_parallel_2` | 49,2s | 2 | 289 | 0,011 | 0 | 0 | `[]` | **PASS** |
| `khi_nguoi_ta_q_ans` | `hybrid_think_mode4` | 49,3s | 5 | 162 | 0,031 | 0 | 0 | `[]` | **PASS** |
| `khi_nguoi_ta_q_trap_2030` | `entity_abstain` | 0,0s | 0 | 18 | 0,000 | 0 | 0 | `[]` | **PASS** |

*Ghi chú phát hiện phụ từ output thật Qwen3-4B:* `khi_nguoi_ta_q_ans` từng sinh `[<Chương 3>]` do prompt chứa ví dụ `[<Nhãn nguồn>]`; đã vá ngay trong `src/modes/query.py` (chuẩn hóa `[<X>] → [X]` và bỏ dấu ngoặc nhọn ví dụ khỏi prompt).

---

## 5. Hướng dẫn Đóng gói & Triển khai Kiểm thử trên Server B200

*(Tuân thủ quy ước `AGENTS.md`: server B200 triển khai bằng file `.zip` + `unzip -o`, **không phụ thuộc `.git/`**.)*

### Bước 1 — Tạo gói `.zip` sạch từ máy dev & đẩy lên B200
```bash
bash scripts/b200_v38_deploy_and_test.sh package_zip /tmp/text_sum_book_v38_deploy.zip
```
Giải nén trên server B200:
```bash
cd /workspace/storage-shared/nlp/users/phuctd8/phuc_projects/text_sum_book-main
unzip -o /path/to/text_sum_book_v38_deploy.zip
```

### Bước 2 — Kiểm tra Preflight (72 unit tests + endpoints + BGE-M3 + dữ liệu)
```bash
bash scripts/b200_v38_deploy_and_test.sh preflight
```

### Bước 3 — Khởi động API `BookSum v3.8` (cổng `8000`)
```bash
# Bản sản xuất chuẩn summ-8b (:8180)
bash scripts/b200_v38_deploy_and_test.sh serve_api 8b

# Hoặc thử nghiệm bản summ-14b DFlash k=7 (:8114)
bash scripts/b200_v38_deploy_and_test.sh serve_api 14b
```

### Bước 4 — Chạy bộ Benchmark B200 đầy đủ
```bash
# 1. Smoke test nhanh 8 sách + API acceptance
bash scripts/b200_v38_deploy_and_test.sh smoke

# 2. Full 40 sách (5 hệ thống production, summ-8b :8180, bỏ anhha_acc)
bash scripts/b200_v38_deploy_and_test.sh bench_8b

# 3. Full 40 sách (booksum_v3 trên summ-14b :8114 DFlash k=7 để vượt trần chất lượng 8B)
bash scripts/b200_v38_deploy_and_test.sh bench_14b

# 4. So sánh tốc độ/chất lượng think_policy=baseline vs v38_balanced
bash scripts/b200_v38_deploy_and_test.sh ablation_think
```

### Lưu ý khi tải snapshot về máy cá nhân chấm GPT-6 Luna
- `run_b200_suite.sh` tự động tạo `*_snapshot.tar.gz` kèm `.sha256` trong `benchmarks/safe_baselines/results/`.
- Các mục cần chốt tiếp trên B200: (1) Xác nhận `summ-8b` v3.8 đạt `0` CJK, `0` prompt leak, `False Abstention ≤15%`, `Redund ≤0,08`, `Citation Existence = 100%`; (2) Đánh giá `summ-14b` DFlash k=7 vượt trần `4,0/5`; (3) Chấm `88` mẫu mù Human Audit và bổ sung bộ `8–10` sách PDF/OCR thật trước khi Go-Live.

---

## 6. Danh mục File Cấu hình & Mã nguồn Đã Cập nhật
- **Indexing:** `src/indexing/indexer.py`, `src/indexing/models.py`, `src/indexing/bm25.py`, `src/indexing/store.py`
- **Core & Serving:** `src/core/config.py`, `src/core/think_policy.py`, `src/core/verifier.py`, `src/core/vllm_adapter.py`, `src/core/decider.py`, `src/core/runtime_factory.py`
- **Modes 1–4:** `src/modes/intro.py`, `src/modes/sequential.py`, `src/modes/aspect.py`, `src/modes/query.py`
- **REST API:** `src/api/worker.py`, `src/api/app.py`, `src/api/http_server.py`
- **Benchmarks & Configs:** `benchmarks/safe_baselines/probe_builder.py`, `benchmarks/safe_baselines/run_b200_suite.sh`, `configs/b200_vllm.yaml`, `configs/b200_vllm_14b.yaml`, `configs/t4_dev.yaml`
- **Tests & Scripts:** `test/test_v38_production_fixes.py`, `test/test_v36_regressions.py`, `scripts/b200_v38_deploy_and_test.sh`, `scripts/t4_v38_live_verify.py`
- **Artifacts kết quả live T4:** `output/t4_v38_live_verify_4b.json` (và log Tier 1 `Qwen3-0.6B` 13/13 PASS + API check).
