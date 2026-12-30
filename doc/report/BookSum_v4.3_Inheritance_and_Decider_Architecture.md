# BookSum v4.3 — Kiến Trúc Kế Thừa, Decision Model (`jev-8b-r2`) & Decider-Gated Cascade

**Ngày:** 2026-12-29  
**Nền tảng kế thừa:** `v4.0 → v4.2` (`40` sách B200, `165/165` runs + `165/165` Luna Judge v2).  
**Cấu hình mặc định mới:** `cache_version = "v4.3"` (`v4.3-hybrid` cho cascade, `v4.3-14b` cho 14B thuần), `decider_support_k = 5`.

---

## 1. Những gì đã làm tốt từ v4.0–v4.2 (BẮT BUỘC kế thừa)

| Khía cạnh | Kết quả B200 v4.2 | Quyết định |
|---|---|---|
| Độ ổn định & sạch | `100% OK Rate`, `100% Clean`, `0% Over-Refusal` ở mọi bucket `<4K → >128K` | Giữ nguyên |
| Tốc độ `SAFE/sequential` | `p50: 35.8s → 30.3s` (`-5.5s`) | Giữ nguyên |
| `SAFE/intro` | `Faith 3.85 → 4.10`, `IQ 3.55 → 3.70`, `GA 3.85 → 3.95`, `Spoiler = 0.0%` | Giữ nguyên |
| Chống bịa `aspect_*` | `Unsup/100w`: CTRL `0.157 → 0.023` (`-85%`), SAFE `0.106 → 0.038` (`-64%`) | Giữ nguyên |
| `CTRL/sequential` | `Faith 2.50 → 3.10 (+0.60)`, `Readability 2.90 → 3.20`, `ViNat 3.00 → 3.30` | Giữ nguyên |
| `BGE-M3` Coverage | `H/M/T = 0.680 – 0.720` (vượt xa ngưỡng `0.60`) | Giữ nguyên |
| Slot-ID `[S1..Sk]` & canonical `BookIndex` | Ngăn `8B` tự bịa số chương không tồn tại | Giữ nguyên & hoàn thiện |

---

## 2. 7 Nguyên nhân gốc tìm được từ log trace v4.2 → Cách sửa triệt để ở v4.3

1. **Bug `decider.py` làm nhiễu `jev-8b-r2`:**
   - `strip_inline_citations()` chưa strip `[S1]`, `[S1, S2]`, `[Đầu sách]`, `[Phần mở đầu]`.
   - `reanchor_citations_nli()` chỉ dùng `k=3`, chỉ xét top-3 theo unigram (bỏ sót `Ch.9` *Shirley/Vicky* sau `Ch.3`), làm rơi multi-tag `[S1] [S2]`, và bị `verify_and_reanchor_citations()` phía sau ghi đè lại bằng TF-IDF lexical.
   - **Sửa v4.3:** strip đầy đủ tag; nâng `k=5` + `split_claims()`; chấm **toàn bộ** `<=6` slot; bảo toàn & làm giàu trích dẫn đa nguồn; thêm `reanchor_existing=False` để lexical **không bao giờ ghi đè** kết quả NLI đã kiểm chứng.

2. **Va chạm `Phần` → `Chương` & rò tiêu đề chương ở Mode 3 (`aspect.py`):**
   - `Phần I`, `Phần 2: Duy trì` bị ép thành `Chương 1`, `Chương 2` (lỗi lớn trên `dinh-gia-thong-minh`, `lam-dieu-quan-trong`).
   - `_extract_auto_themes()` còn để lọt `Chương 1 Đập tan...` làm tên khía cạnh.
   - **Sửa v4.3:** tách regex `_EXPLICIT_ONLY_CHAP_RE` (giữ `Phần I`/`Phần 2` nguyên bản); lọc chunk ngăn cách `<40w`; strip/hoãn chủ đề lặp tiêu đề chương; thêm `verify-before-accept` sau `mode3_nli_repair`.

3. **2 lỗi biên của `BookIndexer` (`indexer.py`):**
   - `Thuatbanhang-BrianTracy`: rớt mất **`CHƯƠNG 17. Đề nghị khách hàng đưa ra quyết định`** do `_DIRECTIVE_VERB_RE` bắt từ `quyết định`.
   - `cua-tiem-hanh-phuc-le-di.1`: bị chia lệch `332w` vs `47,376w` (tụt Mode 2 từ `2597w → 1063w`).
   - **Sửa v4.3:** bảo vệ tiêu đề `CHƯƠNG N.` / `PHẦN N.` rõ ràng (`<=16` từ); gộp tự động các cặp chia 2 lệch `>= 92%` không có từ khóa `Chương`/`Phần` về `flat`.

4. **Tụt `Completeness` Mode 2 (`sequential.py`):**
   - Fast-path `eff_base_mtoks` hơi chật (`2.4x + 750 → 3.0x + 1000`); `polish_ok` cho phép nén xuống `0.68x` (`→ 0.80x`); `mode2_decider_fix` không kiểm tra lại trước khi nhận bản vá.
   - **Sửa v4.3:** thêm **Decision-Model Draft-vs-Polish Gate** (`decider.judge_pair()` ~150ms song song!) chặn bản polish làm giảm `coverage`/`faithfulness`, và bắt buộc `verify-before-accept` cho mọi bản vá `mode2_decider_fix`.

5. **Mode 4 (`query.py`) False Abstention & lỗi trích dẫn `Phần N`:**
   - Prompt wrapper (`Dựa tuyệt đối...`) chưa được strip khỏi `query` trước khi retrieve/score.
   - Listwise batching đánh trượt `0` trên các câu trích dẫn/bibliographic hợp lệ (`cau-chuyen-phia-sau-thoi-gian q1`, `franny q2`, `anh-con-mot-chuyen-tinh q2`).
   - **Sửa v4.3:** strip wrapper; nhận diện ngay meta-unanswerable (`"Câu hỏi không có trong sách?"`); pointwise + high-overlap rescue khi batching trả rỗng; **Dual Grounding Gate** (`ANSWERS_QUERY` + `SUPPORTED_BY_EVIDENCE`); chạy `reanchor_citations_nli()` cho Mode 4; thêm `*Vị trí đối chiếu: [Đầu/Giữa/Cuối sách]*` khi trả lời câu `[Phần N]` trên sách phẳng.

6. **Mode 1 (`intro.py`) chưa nối `decider` & lọt spoiler recap đầu truyện:**
   - `franny-tang-hinh`: `"nghiền nát"` + `"lò nướng bánh"` xuất hiện cả ở recap đầu truyện (3.5%) lẫn đoạn kết.
   - **Sửa v4.3:** thêm `_detect_ending_phrase_overlap()`, nối `BookSumDecider` vào `IntroSummarizer` ở cả `pipeline.py`, `worker.py`, `run_eval.py`, kèm verify-before-accept repair (sửa các lỗi số liệu như Pareto ở `Thuatbanhang`).

7. **Nâng cấp kiến trúc Decision-Model Backbone (`jev-8b-r2`) + Optional `summ-14b` Cascade:**
   - Thêm `judge_summary()` và `judge_pair()` khớp đúng schema tiếng Việt đã train trong `baselines/summ_infer/summ_agent/decide.py` (`coverage`, `faithfulness`, `fluency`, thang `1..5`).
   - Khi bật `decider_cascade_enabled: true` và cấu hình `synth_server: "http://localhost:8114"` (`configs/b200_vllm_hybrid.yaml`):
     - `summ-8b` **luôn nháp trước** (nhanh, rẻ).
     - `jev-8b-r2` chấm nháp trong ~100–150ms.
     - **Chỉ những ca có `core_mean < 3.8` hoặc `n_low >= 2`** mới leo thang lên `summ-14b` (`force_synth=True`), sau đó `jev-8b-r2` chọn bản tốt hơn giữa `8b` và `14b`!

---

## 3. Hướng dẫn chạy đánh giá A/B BookSum v4.3 trên B200 (từ GitHub zip)

```bash
# 1. Giải nén ghi đè từ thư mục cha (giữ nguyên results cũ)
cd /workspace/storage-shared/nlp/users/phuctd8/phuc_projects
unzip -o /tmp/text_sum_book-main.zip
cd text_sum_book-main

# 2. Preflight (gồm cả test_v43_decider_and_fixes.py)
bash scripts/b200_v40_deploy_and_test.sh preflight

# 3. Arm A — Thuần summ-8b + jev-8b-r2 (so sánh công bằng trực tiếp với v4.0/v4.2)
export OUT_DIR=benchmarks/safe_baselines/results/booksum_eval_v43_8b
export V3_MAX_CONCURRENCY=16
mkdir -p "$OUT_DIR/artifacts"
cp benchmarks/safe_baselines/results/booksum_eval_v40_8b/{manifest.json,probes.json} "$OUT_DIR/"
cp -a benchmarks/safe_baselines/results/booksum_eval_v40_8b/artifacts/books "$OUT_DIR/artifacts/"

bash benchmarks/safe_baselines/run_b200_suite.sh --profile full --systems booksum_v3 --phase all && \
bash benchmarks/safe_baselines/run_b200_suite.sh --profile full --systems booksum_v3 --phase score && \
bash benchmarks/safe_baselines/run_b200_suite.sh --profile full --systems booksum_v3 --phase snapshot

# 4. Arm B (Decider-Gated Cascade 8b + jev-8b-r2 -> 14b, cache_version=v4.3-hybrid)
# Khuyến nghị dùng command turnkey (tự bật DECIDER_CASCADE=1, kiểm tra 3 endpoint, reuse manifest/probes/books, chạy all+score+snapshot+summary):
DECIDER_URL=http://localhost:8305 \
  bash scripts/b200_v40_deploy_and_test.sh bench_cascade

# Hoặc gọi trực tiếp run_b200_suite.sh:
export OUT_DIR=benchmarks/safe_baselines/results/booksum_eval_v43_cascade
mkdir -p "$OUT_DIR/artifacts"
cp benchmarks/safe_baselines/results/booksum_eval_v40_8b/{manifest.json,probes.json} "$OUT_DIR/"
cp -a benchmarks/safe_baselines/results/booksum_eval_v40_8b/artifacts/books "$OUT_DIR/artifacts/"

SYNTH_SERVER=http://localhost:8114 SYNTH_MODEL=summ-14b \
DECIDER_URL=http://localhost:8305 \
DECIDER_CASCADE=1 DECIDER_CASCADE_ACCEPT=3.8 V3_CACHE_VERSION=v4.3-hybrid \
  bash benchmarks/safe_baselines/run_b200_suite.sh --profile full --systems booksum_v3 --phase all && \
SYNTH_SERVER=http://localhost:8114 SYNTH_MODEL=summ-14b \
DECIDER_URL=http://localhost:8305 \
DECIDER_CASCADE=1 DECIDER_CASCADE_ACCEPT=3.8 V3_CACHE_VERSION=v4.3-hybrid \
  bash benchmarks/safe_baselines/run_b200_suite.sh --profile full --systems booksum_v3 --phase score && \
  bash benchmarks/safe_baselines/run_b200_suite.sh --profile full --systems booksum_v3 --phase snapshot
```
*(Đã bổ sung `--v3-decider-cascade` / `--v3-decider-cascade-accept` trong `run_eval.py` và env `DECIDER_CASCADE=1` / `V3_CACHE_VERSION=v4.3-hybrid` trong `run_b200_suite.sh`. Nếu không bật `DECIDER_CASCADE=1`, `synth_server` sẽ chạy chế độ Hybrid tĩnh 90/10 của v4.0.)*
