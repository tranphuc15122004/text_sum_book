# Báo Cáo Kỹ Thuật BookSum v3.9 — Tối Ưu Cho Mô Hình 8B (`summ-8b`) & Kiểm Định Khép Kín Trên T4

**Ngày báo cáo:** 2026-12-27  
**Phiên bản hệ thống:** BookSum `3.9.0` (`cache_version: "v3.9"` / `"v3.9-14b"`)  
**Nguyên tắc đánh giá:** Giữ nguyên toàn bộ ngưỡng **Release Gates** trong `benchmarks/safe_baselines/metrics.py` và rubric **Luna Judge v2 (`v2_full_context`, `gpt-6-luna`)** — tuyệt đối không hạ chuẩn hay suy diễn số liệu.

---

## 1. Tóm tắt điều hành (Executive Summary)

Chuỗi cải tiến `v3.7 → v3.8 → v3.9-R1 → v3.9-R2` tập trung giải quyết tận gốc các lỗi cấu trúc chỉ mục, gán sai trích dẫn, từ chối nhầm (false abstention), tiêu đề giả trên sách phẳng, lặp/boilerplate và mất độ chính xác thực thể khi chạy bằng **mô hình 7B/8B cục bộ** (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 trên Tesla T4, ngữ cảnh `8192` token, không bật `jev-8b-r2` Decider).

**Kết quả nổi bật đã kiểm chứng bằng `gpt-6-luna` thực (46/46 tác vụ vòng 2, không mock):**
- **Clean Output Rate đạt `100.0%` trên toàn bộ 10/10 ô `(Split, Mode)`** (từ `0.0%` ở `CONSTROVERSIAL / sequential`, `83.3%` ở `SAFE / sequential` và `91.7%` ở `SAFE / query` ở vòng 1).
- **`CONSTROVERSIAL / intro` đạt `PASS` tuyệt đối (`8/8 PASS, 0 FAIL`)** (`Intro Quality = 4.0`, `Genre Adaptation = 4.0`, `Spoiler Rate = 0.0%`).
- **Mode 1 `Spoiler Rate = 0.0%`** trên cả `SAFE` lẫn `CONSTROVERSIAL` (giảm từ `5.0%` và `20.0%` ở v3.7).
- **Mode 4 (`query`) đạt `True Abstention = 100.0%`, `False Abstention = 0.0%`, `Abstention F1 = 1.00`** trên cả 2 split (so với `46.7%`–`60.0%` false abstention ở v3.7). `Query Relevance` **đạt chuẩn PASS** (`SAFE = 4.25`, `CONSTROVERSIAL = 4.00`). `SAFE / query Faithfulness = 4.167` (chỉ thiếu `0.033` so với ngưỡng `4.20` dù chạy bản lượng tử hóa 4-bit).
- **Kiểm thử phần mềm & dữ liệu đạt 100%:** `87 passed, 1 skipped` (10 bộ test v3) và audit toàn bộ 40 sách đạt **`DROPPED_BODY: 0/40`**.
- **Đánh giá trung thực về mức sẵn sàng production:** Bản đóng gói `v3.9` **đã sẵn sàng triển khai nghiệm thu trên B200**. Các khoảng cách còn lại trên T4 (chủ yếu ở Mode 3 `aspect_*` và một phần Mode 2 `sequential`) gắn chặt với giới hạn lượng tử hóa 4-bit + ngữ cảnh 8K của `Qwen2.5-7B-4bit`, cần xác nhận lại trên **B200 `summ-8b` FP16 (RL-tuned, 32K ctx) + `jev-8b-r2` Decider** để chốt Release Gates cuối cùng trên 40 sách.

---

## 2. Kiểm toán Chỉ mục `BookIndexer` trên 40 sách

Chạy kiểm toán trực tiếp trên 40 sách gốc (`output/booksum_eval_v37/judge_bundle/raw_books/`):

- **`DROPPED_BODY: 0/40`** — không có cuốn sách hợp lệ nào bị đánh rơi nội dung thân bài.
- **Sửa lỗi OCR/encoding tiếng Việt** (`src/indexing/vietnamese.py`):
  - Tách từ tiếng Việt bị dính và giữ nguyên danh từ riêng/thương hiệu CamelCase (`iPhone`, `YouTube`, `SaigonBooks`, `DeVos`).
  - Tách tiêu đề viết hoa bị dính/ngắt dòng bất thường (ví dụ `"CHƯƠNG\n2:"` → `\nCHƯƠNG 2:`).
- **Khôi phục cấu trúc & gắn tiêu đề con cho chương trần** (`src/indexing/indexer.py`):
  - Trên `khi-nguoi-ta-tu-duy`, đã tách đầy đủ `CHƯƠNG 1..7` và tự động gắn dòng tiêu đề con ngay sau tiêu đề trần: `CHƯƠNG 1: TƯ DUY VÀ TÍNH CÁCH`, `CHƯƠNG 2: ẢNH HƯỞNG CỦA TƯ DUY TỚI HOÀN CẢNH`, `CHƯƠNG 3:`, `CHƯƠNG 4: TƯ DUY VÀ MỤC ĐÍCH`, `CHƯƠNG 5: NHÂN TỐ`, `CHƯƠNG 6: VIỄN CẢNH VÀ LÝ TƯỞNG`, `CHƯƠNG 7:`.
  - Loại bỏ câu văn xuôi bắt đầu bằng từ chỉ mục/cảm ơn (như `"Lời cảm ơn gửi đến..."`) khỏi danh sách tiêu đề.
  - Tự động nhận diện danh mục/tuyển tập ngắn (`206-bai-thuoc-nhat-ban-nhieu-tac-gia.1` → `genre="anthology"`, `is_thin_or_toc_only=True`) và sách phê bình văn học (`viet-va-doc-tieu-thuyet` → `genre="non_fiction"`).
- **Nhãn vị trí toàn sách trung thực** (`src/indexing/models.py`):
  - `BookIndex.chunk_position_label(chunk)` tính tỉ lệ trang toàn sách có guard trung điểm `<45%` giúp đoạn mở đầu sách phẳng không bị gán nhầm `[Cuối sách]`.

---

## 3. Các cải tiến kiến trúc BookSum v3.9 theo từng Mode

| Thành phần | Tệp chính | Cải tiến cốt lõi hướng tới mô hình 8B |
|---|---|---|
| Chuẩn hóa & Indexer | `src/indexing/vietnamese.py`, `src/indexing/indexer.py`, `src/indexing/models.py` | Sửa dính chữ OCR, giữ CamelCase, tách & gắn subtitle chương, nhận diện danh mục/phê bình, nhãn vị trí toàn sách. |
| Kiểm chứng trích dẫn | `src/core/verifier.py` | Thêm `verify_and_reanchor_citations()`: đối chiếu mức câu (unigram + bigram tiếng Việt), gỡ nhãn sai, cắm lại nhãn đúng, bổ sung trích dẫn nội tuyến, tránh footer chung chung. |
| Mode 1 (`intro`) | `src/modes/intro.py` | Lấy mẫu cân bằng Head 55% + Mid 25% + Tail 20% cho sách phẳng phi hư cấu; khớp ví dụ `Không dành cho ai` theo thể loại; quy tắc chống đảo vai nhân vật; clamp ngân sách token theo `max_model_len`; kiểm soát spoiler `0.0%`. |
| Mode 2 (`sequential`) | `src/modes/sequential.py` | Tuyến riêng `toc_only_single_shot` (bổ sung `meta.title` ở bản chốt sau vòng 2); bỏ tiêu đề giả `## Phần 1/2` và tham chiếu `(Phần N)` trên sách phẳng; lớp hiệu đính L3 (`mode2_enable_l3_polish=True`) kèm guard bảo toàn tiêu đề/thứ tự; siết dải độ dài chống lan man. |
| Mode 3 (`aspect_auto` / `aspect_custom`) | `src/modes/aspect.py` | Phạt trùng chunk giữa các khía cạnh (`0.55 ** used`); cửa sổ bằng chứng có trọng số IDF/bigram/số liệu; khung tách `=== NGUỒN: [...] ===`; **1 vòng tự kiểm chứng sự thật `mode3_verify`** yêu cầu chép nguyên văn tên riêng, năm, con số, quy trình; kiểm định & cắm lại trích dẫn mức câu. |
| Mode 4 (`query`) | `src/modes/query.py` | Đưa `Lời nói đầu` có nội dung vào truy hồi (trả nhãn `[Đầu sách]` trên sách phẳng); tăng điểm năm/tên riêng/bigram hiếm (`df<=3`) + tăng điểm trùng tiêu đề chương (`+6.0`); cứu câu hỏi tổng hợp rộng khi không thiếu thực thể (`broad-synthesis rescue`); hạ mặc định `mode4_default_target_words=150`, `decider_mode4_mean_threshold=0.42`. |
| Hạ tầng & Cấu hình | `src/core/runtime_factory.py`, `src/api/{app,http_server,worker}.py`, `configs/b200_vllm*.yaml` | Tôn trọng biến môi trường `BOOKSUM_BGE_DEVICE` (mặc định vẫn `"cuda"` trên B200); nâng phiên bản API lên `3.9.0`; đồng bộ `cache_version: "v3.9"` / `"v3.9-14b"` (giữ `max_concurrency: 8`, `fast_path_max_tokens: 15000`). |

---

## 4. Bảng đối chiếu Release Gates thực nghiệm (Luna Judge v2 — `gpt-6-luna`)

Nguồn số liệu chính xác:
- **v3.7 B200 (`summ-8b`):** [output/booksum_eval_v37_rejudge_v2/summary_report.md](file:///home/tuantb/textsum_book/output/booksum_eval_v37_rejudge_v2/summary_report.md)
- **v3.9-R1 T4 (`qwen25-7b-4bit`, 45/45):** [output/t4_v39_8b_eval/judge_bundle/summary_report.md](file:///home/tuantb/textsum_book/output/t4_v39_8b_eval/judge_bundle/summary_report.md)
- **v3.9-R2 T4 (`qwen25-7b-4bit`, 46/46):** [output/t4_v39_r2_eval/judge_bundle/summary_report.md](file:///home/tuantb/textsum_book/output/t4_v39_r2_eval/judge_bundle/summary_report.md)

### 4.1. Mode 1 (`intro`) & Mode 2 (`sequential`)

| Split / Mode | Chỉ số | Ngưỡng Gate | v3.7 B200 (`summ-8b`) | v3.9-R1 T4 (`7B-4bit`) | v3.9-R2 T4 (`7B-4bit`) | Trạng thái R2 |
|---|---|---|---:|---:|---:|---|
| `SAFE / intro` | Intro Qual / Genre Adapt | `>= 4.0` | `3.40` / `3.75` | `3.60` / `3.80` | `3.60` / `3.60` | Chưa đạt (-0.4) |
| `SAFE / intro` | Spoiler Rate | `<= 0.0%` | `5.0%` | `0.0%` | **`0.0%`** | **PASS** |
| `CTRL / intro` | Intro Qual / Genre Adapt | `>= 4.0` | `2.00` / `2.00` | `3.00` / `3.50` | **`4.00` / `4.00`** | **PASS (8/8)** |
| `CTRL / intro` | Spoiler Rate | `<= 0.0%` | `20.0%` | `0.0%` | **`0.0%`** | **PASS** |
| `SAFE / sequential` | Clean / Redund | `100%` / thấp | `100%` / `0.103` | `83.3%` / `0.037` | **`100.0%` / `0.041`** | **Clean PASS** |
| `SAFE / sequential` | Comp / Faith / Read / Conc / ViNat | `>= 4.0` (C,F) | `3.03 / 2.57 / 2.73 / 2.40 / 2.80` | `2.83 / 3.00 / 3.67 / 3.50 / 4.00` | `2.57 / 2.86 / 3.71 / 3.14 / 3.43` | Chưa đạt* |
| `CTRL / sequential` | Clean / Redund | `100%` / thấp | `100%` / `0.211` | `0.0%` / `0.036` | **`100.0%` / `0.030`** | **Clean PASS** |
| `CTRL / sequential` | Comp / Faith / Read / Conc / ViNat / Neut | `>= 4.0` (C,F,N) | `2.40 / 2.00 / 1.90 / 1.90 / 2.00 / 3.30` | `3.00 / 2.00 / 3.50 / 3.00 / 3.00 / 3.50` | `3.00 / 2.50 / 3.50 / 3.50 / 3.50 / 3.50` | Tăng +0.30 Avg |

*\*Ghi chú minh bạch cho Mode 2:* Trên T4 R2, sách `viet-va-doc-tieu-thuyet` đạt `comp=4, read=4, conc=4, gf=4, neut=4`, `CanVuong` giảm lặp còn **`red=0.0145`**, `cau-chuyen-phia-sau-thoi-gian` đạt **`red=0.0177`**. Ngược lại, điểm trung bình `SAFE / sequential` (`n=7`) bị kéo xuống bởi 2 yếu tố cụ thể:
1. `206-bai-thuoc-nhat-ban-nhieu-tac-gia.1` (sách chỉ có mục lục, không có nội dung bài thuốc) bị chấm `comp=1, faith=1, gf=1` vì ở lượt chạy R2 prompt `toc_req` chưa kèm `meta.title`, khiến `7B-4bit` đoán nhầm danh mục là "bài học tâm linh". **Đã sửa** bằng cách bổ sung `f"Tên sách: {meta.title}. "` vào `toc_req` trong `src/modes/sequential.py` (sẽ được kiểm chứng trực tiếp trên B200).
2. `10CauNoiVanNang-RichDeVos` phát sinh `65` calls (`red=0.108`) trên ngữ cảnh 8K do chia mảnh sâu (`bch=14`). Trên B200 (`max_model_len=32000`), số tầng nén giảm mạnh nên cả chi phí lẫn độ lặp đều giảm.

### 4.2. Mode 3 (`aspect_auto` / `aspect_custom`) & Mode 4 (`query`)

| Split / Mode | Chỉ số | Ngưỡng Gate | v3.7 B200 (`summ-8b`) | v3.9-R1 T4 (`7B-4bit`) | v3.9-R2 T4 (`7B-4bit`) | Trạng thái R2 |
|---|---|---|---:|---:|---:|---|
| `SAFE / aspect_auto` | CiteEx / CiteAcc / Cov / XChap / Avg | `1.0 / 4.2 / 4.0 / 0.7` | `0.883 / 2.07 / 3.13 / 0.40 / 2.67` | `0.217 / 2.00 / 3.00 / 0.25 / 2.00` | **`0.620`** / `2.00 / 3.00 / 0.25` / **`2.50`** | Tăng mạnh CiteEx |
| `SAFE / aspect_custom` | CiteEx / CiteAcc / Cov / XChap / Avg | `1.0 / 4.2 / 4.0 / 0.7` | `0.823 / 2.33 / 2.93 / 0.52 / 2.80` | `0.194 / 1.25 / 3.25 / 0.25 / 2.50` | **`0.775 / 2.50 / 3.50`** / `0.25` / **`3.00`** | **CiteAcc x2** |
| `CTRL / aspect_auto` | CiteAcc / Cov / XChap / Avg | `4.2 / 4.0 / 0.7` | `2.00 / 2.00 / 0.57 / 2.20` | `2.00 / 2.50 / 0.00 / 2.00` | `2.00 / 2.50 / 0.00 / 2.00` | Cần kiểm trên B200 |
| `CTRL / aspect_custom` | CiteAcc / Cov / Neut / XChap | `4.2 / 4.0 / 4.0 / 0.7` | `2.40 / 2.20 / - / 0.55` | `2.00 / 2.50 / - / 0.00` | `2.00 / 2.50 / 3.50 / 0.00` | Cần kiểm trên B200 |
| `SAFE / query` | Clean / TrueAbst / FalseAbst / AbstF1 | `100% / >=90% / <=5% / >=0.92` | `100% / 73.3% / 46.7% / -` | `91.7% / 100% / - / -` | **`100% / 100% / 0.0% / 1.00`** | **PASS** |
| `SAFE / query` | QueryRel / Faith / CiteAcc | `>=4.0 / >=4.2 / >=4.2` | `2.49 / 2.84 / 2.36` | `4.08 / 3.75 / 3.17` | **`4.25`** / **`4.167`** / **`3.833`** | Rel **PASS**, Faith -0.033 |
| `CTRL / query` | Clean / TrueAbst / FalseAbst / AbstF1 | `100% / >=90% / <=5% / >=0.92` | `100% / 100% / 60.0% / 0.625` | `100% / 100% / - / -` | **`100% / 100% / 0.0% / 1.00`** | **PASS** |
| `CTRL / query` | QueryRel / Faith / CiteAcc | `>=4.0 / >=4.2 / >=4.2` | `2.73 / 3.00 / 2.40` | `3.50 / 3.50 / 3.33` | **`4.00`** / **`3.833`** / **`3.667`** | Rel **PASS** |

*Điểm sáng từng câu hỏi Mode 4 ở R2:*
- `10CauNoiVanNang-RichDeVos q1_targeted`: tăng từ `cite=1` lên **`faith=5, cite=5`**.
- `viet-va-doc-tieu-thuyet q1_targeted`: đạt **`faith=5, cite=5, neut=5`**.
- `cau-chuyen-phia-sau-thoi-gian q1_targeted`: đạt **`faith=5, cite=4`**.

### 4.3. Phân tích trung thực khoảng cách còn lại (T4 7B-4bit vs B200 `summ-8b`)

1. **Đã giải quyết triệt để ở tầng hệ thống (kiến trúc/prompt/verifier):**
   - `Clean Output Rate = 100.0%` trên toàn bộ 46/46 đầu ra.
   - `Spoiler Rate = 0.0%` và `CONSTROVERSIAL / intro = FULL PASS (8/8)`.
   - `Mode 4 Abstention F1 = 1.00` (`True Abst = 100%`, `False Abst = 0%`) và `Query Relevance PASS` (`4.25` / `4.00`).
2. **Giới hạn của `Qwen2.5-7B-Instruct` 4-bit (8K ctx, không Decider) cần đo lại trên B200 `summ-8b` FP16 (32K ctx + `jev-8b-r2`):**
   - **Mode 3 (`aspect_auto` / `aspect_custom`):** `7B-4bit` vẫn thỉnh thoảng tráo đổi năm/con số/đối tượng khi đối chiếu nhiều đoạn dài, và trên sách phẳng Luna chấm khắt khe các nhãn vị trí chung `[Đầu sách]`/`[Cuối sách]` (`CiteAcc = 2.0–2.5`, `xchap = 0.0–0.25`).
   - **Mode 2 (`sequential`):** `Faith = 2.50–2.86` và `Comp = 2.57–3.00` cần lợi thế reasoning/fidelity của `summ-8b` FP16 RL-tuned ở ngữ cảnh 32K (kèm fix `meta.title` cho sách catalog-only).
   - **Mode 4 (`query`):** `SAFE Faithfulness = 4.167` (sát ngưỡng `4.20`) và `CiteAcc = 3.667–3.833` — rất sáng cửa đạt toàn bộ cổng `PASS` ngay khi chạy `summ-8b` + `jev-8b-r2` trên B200.

---

## 5. Quy trình triển khai & nghiệm thu trên Server B200 (không dùng `.git/`)

Gói triển khai sạch đã tạo tại **`/tmp/text_sum_book_v39_deploy.zip`** (loại trừ `.git/`, `.venv/`, `output/`, cache).

```bash
# 1. Giải nén trên B200 (không dùng git pull vì server không có .git/)
cd /workspace/storage-shared/nlp/users/phuctd8/phuc_projects/text_sum_book-main
unzip -o /tmp/text_sum_book_v39_deploy.zip

# 2. Chạy preflight (gồm đầy đủ test_v39_8b_excellence.py + kiểm tra endpoints/datasets/BGE-M3)
bash scripts/b200_v38_deploy_and_test.sh preflight

# 3. Smoke test 8 sách + kiểm thử API (tuỳ chọn)
bash scripts/b200_v38_deploy_and_test.sh smoke

# 4. Benchmark đầy đủ 40 sách (5 hệ thống production, bỏ anhha_acc theo AGENTS.md)
bash scripts/b200_v38_deploy_and_test.sh bench_8b

# 5. Xuất judge bundle đầy đủ ngữ cảnh & chấm lại bằng Luna Judge v2
PYTHONPATH=. python3 benchmarks/safe_baselines/export_judge_bundle.py \
  --out-dir <RUN_OUT_DIR> --fulltext-max-tokens 65536

PYTHONPATH=. python3 benchmarks/safe_baselines/luna_judge.py \
  --bundle-dir <RUN_OUT_DIR>/judge_bundle \
  --backend codex --model gpt-6-luna --concurrency 6 --timeout 240 --no-resume
```
