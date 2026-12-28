# Báo Cáo Kỹ Thuật BookSum v4.0 — Kiến Trúc Tối Đa Hóa SLLM (`summ-8b`) & Đối Đầu DeepSeek

**Ngày báo cáo:** 2026-12-27  
**Phiên bản hệ thống:** BookSum `4.0.0` (`cache_version: "v4.0"` / `"v4.0-14b"`)  
**Nguyên tắc đánh giá:** Giữ nguyên toàn bộ ngưỡng **Release Gates** ([metrics.py](file:///home/tuantb/textsum_book/benchmarks/safe_baselines/metrics.py)) và rubric **Luna Judge v2 (`v2_full_context`, `gpt-6-luna`)** — tuyệt đối không hạ chuẩn hay suy diễn số liệu.

---

## 1. Tóm tắt điều hành (Executive Summary)

Qua đợt kiểm toán mã nguồn sâu kết hợp phản biện đối kháng độc lập từ **Codex (`gpt-6.2-sol`)** và **Claude Opus 5.5 (`agy` CLI)**, **BookSum v4.0** giải quyết tận gốc **5 lỗi ẩn nghiêm trọng của v3.9** và nâng cấp kiến trúc theo nguyên lý **Shallow Anchored Pyramid + Extract-S + BGE-M3 Sentence-Window MaxSim + NLI Citation Re-Anchoring** (kèm tùy chọn định tuyến lai **Hybrid 90/10 `summ-8b` + `summ-14b`** trên B200).

**Kiểm chứng thực nghiệm khép kín (không mock):**
- **Kiểm thử phần mềm & dữ liệu:** **`99 passed, 1 skipped in 10.27s`** (11 bộ test v3+v4) và kiểm toán **40 sách thật** đạt **`DROPPED_BODY: 0/40`**, tăng số sách có cấu trúc chương thật từ **`13 → 17`** (ví dụ `10CauNoiVanNang-RichDeVos` khôi phục đúng **10/10 chương thật**, `ratio=0.91`; `khi-nguoi-ta-tu-duy` gộp sạch còn **8 chương duy nhất**, không trùng `Phần mở đầu`; `206-bai-thuoc` giữ nguyên `flat, thin=True`).
- **Kết quả nổi bật vòng R2 trên T4 (`Qwen2.5-7B-Instruct` 4-bit NF4, 8K ctx, `BAAI/bge-m3` CPU `rrf`, KHÔNG có `jev-8b-r2` Decider, 46/46 chấm bằng `gpt-6-luna` thực):**
  - **`Clean Output Rate = 100.0%` trên toàn bộ `10/10` ô `(Split, Mode)`** (`46/46` sạch, `0` lặp suy biến, `0` rò rỉ `<think>`/`CJK`/`boilerplate`).
  - **`CTRL / intro`: `FULL PASS (8/8)`**; **`Spoiler Rate = 0.0%`** trên cả `SAFE` lẫn `CTRL`.
  - **`SAFE / query` đạt đỉnh mới:** **`Query Relevance = 4.333 (PASS)`**, **`Abstention F1 = 1.00 (PASS)`**, **`Faithfulness = 4.167`** (chỉ thiếu `0.033` so với `4.20`), **`Citation Accuracy = 3.917`** (cao nhất mọi phiên bản: tăng từ `2.356` ở v3.7, `3.833` ở v3.9-R2, `3.333` ở v4.0-R1!). Riêng `10CauNoiVanNang q1_targeted` đạt **`5/5/5`** (`rel/faith/cite`), `q2_cross_book` đạt **`4/4/4`**, `q3_unanswerable` đạt **`5/5/5`**.
  - **`SAFE / sequential`:** giảm lặp `redundancy_4gram` xuống **`0.025`** (`-39%` so với v3.9-R2 `0.041`, **`-76%`** so với v3.7 `0.103`); sửa triệt để `206-bai-thuoc` (`faith: 1 → 4`, `comp: 1 → 3`, `conc: 5`, `read: 4`, `vinat: 4`); `vi-khach-phong-44` về đúng `fast_path_single_shot` (`39.0s`, `1` call, `red=0.0195`, `faith=4, read=4, conc=4, vinat=4`).
  - **`SAFE / aspect_*`:** **`Cross-Chapter Synthesis` tăng gấp đôi `0.25 → 0.50`**; `CTRL / aspect_custom` tăng `Cov: 2.50 → 3.00`.
- **Phân tích trung thực khoảng cách với Frontier (`gpt-6-luna` single-pass):** Đối đầu mù đảo vị trí (24 cặp) trên T4 `7B-4bit` (`no Decider, 8K ctx`) cho thấy **`0W/1T/23L`** (`query` hòa 1 cặp từ chối ngoài sách). Nguyên nhân chính là **lỗi sự thật chi tiết của mô hình 7B lượng tử hóa 4-bit** (đảo mũi thấp/cao, tuổi Trái đất 1,8 triệu năm, thứ tự 5 bước chẩn đoán, Duy Chúc vs Duy Mật) và giới hạn ngữ cảnh 8K. Vì vậy, bước quyết định tiếp theo là **chạy nghiệm thu chính thức bản `v4.0` trên B200** với **`summ-8b` FP16 (RL-tuned, 32K ctx, DFlash k=7) + `jev-8b-r2` Decider + so sánh đối đầu trực tiếp DeepSeek** (kèm tùy chọn A/B `Hybrid 90/10` với `summ-14b` trên `:8114`).

---

## 2. 5 Lỗi ẩn đã phát hiện trong v3.9 & Cách khắc phục triệt để trong v4.0

| # | Lỗi ẩn phát hiện trong `v3.9` | Giải pháp kiến trúc trong `BookSum v4.0` | Tệp chính |
|---|---|---|---|
| **1** | **BGE-M3 "mù" 80–85% chunk dài:** `_encode()` cắt cứng `t[:2000]` & `max_length=512` trên chunk `2.200` từ (~11K ký tự). | Chia cửa sổ câu/từ chồng lấn (`<=1500` ký tự, stride `1200`, tối đa `6` cửa sổ/doc), cache `16.384` embeddings, tính điểm **MaxSim** theo tài liệu + thêm `.embed()` phục vụ MMR Mode 3. | [runtime_factory.py](file:///home/tuantb/textsum_book/src/core/runtime_factory.py) |
| **2** | **Mode 2 tự bóp độ dài & đánh mất `Extract-S`:** `base_max_tokens=2048` (sau khi trừ `~700` token `<think>` chỉ còn ~900w); sách `<16K` bị ép trần `900w`; vứt bỏ toàn bộ mã câu nguồn `[d0_sN]` sau L1. | Nâng `max_output_tokens=4096` (giới hạn tỷ lệ cho L1/L2 để không lặp dài/timeout); sửa khung độ dài theo độ dài sách (`>=32K: 1700–2300w`, `10K–32K: 1100–1750w`, `<6K: fast-path 240–650w`); khôi phục **`Extract-S` verbatim anchors** từ `[d0_sN]` + **Shallow Anchored Pyramid** + **Plan-then-Parallel-Write** (kèm guard giữ đủ `>=80%` tiêu đề chương). | [think_protocol.py](file:///home/tuantb/textsum_book/src/core/think_protocol.py), [vllm_adapter.py](file:///home/tuantb/textsum_book/src/core/vllm_adapter.py), [verifier.py](file:///home/tuantb/textsum_book/src/core/verifier.py), [sequential.py](file:///home/tuantb/textsum_book/src/modes/sequential.py) |
| **3** | **Decider sách phẳng chấm nhầm toàn sách vào 12K ký tự cuối:** `default_source = full_body_text[-12000:]` khi không khớp tiêu đề; `decider_mode2_min_tokens=32000` bỏ sót mọi sách `<32K`. | Tìm kiếm toàn bộ `section_sources` theo token overlap top-2 đoạn; ưu tiên mệnh đề rủi ro cao (số, năm, tên riêng, kết luận), trần `48` câu; hạ `decider_mode2_min_tokens=6000`. | [decider.py](file:///home/tuantb/textsum_book/src/core/decider.py), [sequential.py](file:///home/tuantb/textsum_book/src/modes/sequential.py), [config.py](file:///home/tuantb/textsum_book/src/core/config.py) |
| **4** | **Mode 3 lấy mẫu 90 từ giữa chương & tự kiểm chứng thiên vị:** không lọc trùng chủ đề theo bằng chứng; dùng chính `summ-8b` tự audit thay vì `jev-8b-r2`. | Lấy mẫu cân bằng đầu+giữa `~180w`/chương; lọc trùng chủ đề bằng **Evidence-Overlap Jaccard + BGE-M3 MMR**; mở rộng `target_k=6` (trên `>=16K` ctx) + ghi chú cấm lặp ví dụ giữa các khía cạnh; thêm **`reanchor_citations_nli()`** (`jev-8b-r2`) thay thế self-audit khi Decider bật; nâng cấp `verify_and_reanchor_citations` có trọng số năm/số/thực thể/IDF. | [aspect.py](file:///home/tuantb/textsum_book/src/modes/aspect.py), [decider.py](file:///home/tuantb/textsum_book/src/core/decider.py), [verifier.py](file:///home/tuantb/textsum_book/src/core/verifier.py) |
| **5** | **Trượt offset trang PDF & sách phẳng mất cấu trúc dù có mục lục cuối sách:** `local_cursor += sub_len + 2` trôi biên trang; `10CauNoiVanNang` bị xếp phẳng. | Neo offset đơn điệu trực tiếp bằng `sec_text.find(...)` lưu vào `IndexedChunk.char_start/char_end`; thêm **`_recover_chapters_from_toc()`** đơn điệu nghiêm ngặt (`>=4` mục, `>=60%` khớp, trung vị `>=250w`/chương, không bao giờ cắt sách danh mục `206-bai-thuoc`); gộp trùng `Phần mở đầu`. | [models.py](file:///home/tuantb/textsum_book/src/indexing/models.py), [indexer.py](file:///home/tuantb/textsum_book/src/indexing/indexer.py) |

**Các lỗi vòng R1 đã sửa dứt điểm ở vòng R2:**
- Lệch `+1` số chương (`[Chương 11]` trên sách 10 chương `10CauNoiVanNang`) do chưa parse tiền tố `"1. ..."`..`"10. ..."` → đã sửa ở cả `aspect.py` và `query.py` (`q1_targeted`: `cite 1 → 5`, `q2_cross_book`: `cite 1 → 4`).
- Lỗi `detokenize` làm dính khoảng trắng sau ngoặc kép thẳng (`"phù Lê"giành`) → đã bỏ `_OPEN_QUOTE_WS`/`_CLOSE_QUOTE_WS`, giữ đúng `"phù Lê" giành lại`.
- Cờ `truncated=True` (`CanVuong [sequential]` `clean=False` → `clean=True, red=0.0135`) & `vi-khach-phong-44` rơi nhầm vào pyramid → đã đưa về `fast_path_single_shot` (`39.0s`, `1` call).
- Bổ sung tùy chọn định tuyến lai **`synth_server` / `synth_model`** (mặc định `null` = thuần 100% `summ-8b`; trên B200 có thể bật `:8114 / summ-14b` cho riêng `mode2_l3_*` và `mode3_aspect_*` để chạy A/B Hybrid 90/10).

---

## 3. Bảng đối chiếu Luna Judge v2 (`gpt-6-luna`, giữ nguyên mọi ngưỡng Gate)

Nguồn dữ liệu:
- **v3.7 B200 (`summ-8b`):** [output/booksum_eval_v37_rejudge_v2/summary_report.md](file:///home/tuantb/textsum_book/output/booksum_eval_v37_rejudge_v2/summary_report.md)
- **v3.9-R2 T4 (`qwen25-7b-4bit`, 46/46):** [output/t4_v39_r2_eval/judge_bundle/summary_report.md](file:///home/tuantb/textsum_book/output/t4_v39_r2_eval/judge_bundle/summary_report.md)
- **v4.0-R1 T4 (`qwen25-7b-4bit`, BGE-M3 CPU RRF, 46/46):** [output/t4_v40_r1_eval/judge_bundle/summary_report.md](file:///home/tuantb/textsum_book/output/t4_v40_r1_eval/judge_bundle/summary_report.md)
- **v4.0-R2 T4 (`qwen25-7b-4bit`, BGE-M3 CPU RRF, 46/46):** [output/t4_v40_r2_eval/judge_bundle/summary_report.md](file:///home/tuantb/textsum_book/output/t4_v40_r2_eval/judge_bundle/summary_report.md)

| Split / Mode | Chỉ số | v3.7 B200 (`summ-8b`) | v3.9-R2 T4 (`7B-4bit`) | v4.0-R1 T4 (`7B-4bit`) | v4.0-R2 T4 (`7B-4bit`) |
|---|---|---:|---:|---:|---:|
| `SAFE / intro` | IQ / GA / Faith / Spoiler% | `3.40 / 3.75 / 3.95 / 5.0%` | `3.60 / 3.60 / - / 0.0%` | **`3.80 / 3.80 / 4.00 / 0.0%`** | `3.60 / 3.80 / - /` **`0.0%`** |
| `CTRL / intro` | IQ / GA / Spoiler% (Status) | `2.00 / 2.00 / 20.0%` (FAIL) | **`4.00 / 4.00 / 0.0%` (PASS)** | **`4.00 / 4.00 / 0.0%` (PASS)** | **`4.00 / 4.00 / 0.0%` (PASS)** |
| `SAFE / sequential` | Clean / Redund | `100% / 0.103` | `100% / 0.041` | `100% /` **`0.025`** | **`100% / 0.025`** |
| `SAFE / sequential` | Comp / Faith / Read / Conc / ViNat / GF | `3.03 / 2.57 / 2.73 / 2.40 / 2.80 / 2.80` | `2.57 / 2.86 / 3.71 / 3.14 / 3.43 / 2.57` | **`2.86`** / `2.86 / 3.29 / 3.29 / 3.14 /` **`2.86`** | `2.57 / 2.86 / 3.43 / 3.29 / 3.43 / 2.71` |
| `CTRL / sequential` | Clean / Redund / Avg | `100% / 0.211 / 2.04` | `100% / 0.030 / 3.20` | `50% / 0.023 / 2.70` | **`100% / 0.019`** / `2.40` |
| `SAFE / aspect_auto` | CiteEx / CiteAcc / Cov / XChap | `0.883 / 2.07 / 3.13 / 0.40` | `0.620 / 2.00 / 3.00 / 0.25` | `0.652 / 1.75 / 2.75 /` **`0.50`** | **`0.788`** / `1.50 /` **`3.25`** / **`0.50`** |
| `SAFE / aspect_custom` | CiteEx / CiteAcc / Cov / XChap | `0.823 / 2.33 / 2.93 / 0.52` | `0.775 / 2.50 / 3.50 / 0.25` | **`0.833`** / `1.75 / 3.50 /` **`0.50`** | `0.767 / 1.75 / 3.00 /` **`0.50`** |
| `CTRL / aspect_custom` | Cov / CiteAcc / Avg | `2.20 / 2.40 / 2.40` | `2.50 / 2.00 / 2.00` | `2.00 / 2.00 / 2.00` | **`3.00`** / `2.00 /` **`2.50`** |
| `SAFE / query` | AbstF1 / Rel / Faith / CiteAcc | `- / 2.49 / 2.84 / 2.36` | `1.00 / 4.25 / 4.167 / 3.833` | `1.00 /` **`4.333`** / `4.083 / 3.333` | **`1.00 / 4.333 / 4.167 / 3.917`** |
| `CTRL / query` | AbstF1 / Rel / Faith / CiteAcc | `0.625 / 2.73 / 3.00 / 2.40` | `1.00 / 4.00 / 3.833 / 3.667` | `1.00 / 3.667 / 3.833 / 3.667` | **`1.00`** / `3.667 / 3.833 / 3.667` |

### 3.1. Kết quả đối đầu mù đảo vị trí Pairwise Frontier (v4.0-R1 T4 `7B-4bit` vs `gpt-6-luna` single-pass)

Nguồn: [output/t4_v40_r1_eval/pairwise_frontier/pairwise_report.md](file:///home/tuantb/textsum_book/output/t4_v40_r1_eval/pairwise_frontier/pairwise_report.md) (`n=24` cặp, mù danh tính, đảo thứ tự A/B + B/A, CI bootstrap 95% theo cụm sách):

| Mode | n | WIN | TIE | LOSS | W−L (pp) | 95% CI (pp) | Avg Words (BS / Ref) |
|---|---:|---:|---:|---:|---:|---|---|
| `intro` | 6 | 0 | 0 | 6 | `-100.0` | `[-100.0, -100.0]` | `220.2 / 276.7` |
| `sequential` | 6 | 0 | 0 | 6 | `-100.0` | `[-100.0, -100.0]` | `1027.7 / 1277.3` |
| `aspect_custom` | 6 | 0 | 0 | 6 | `-100.0` | `[-100.0, -100.0]` | `779.5 / 1212.2` |
| `query` | 6 | 0 | 1 | 5 | `-83.3` | `[-100.0, -66.7]` | `77.0 / 131.3` |

*(Lưu ý: Bản `v4.0-R1` chưa có Decider `jev-8b-r2`, dùng `Qwen2.5-7B-4bit` 8K ctx thay vì `summ-8b` FP16 32K ctx, và trước khi sửa độ dài chặt hơn trong `scripts/pairwise_frontier_eval.py`. Đã siết ràng buộc `±15%` độ dài cho lần chạy đối đầu DeepSeek chính thức trên B200.)*

---

## 4. Ranh giới trung thực & Quy trình nghiệm thu trên Server B200 (không dùng `.git/`)

1. **Những gì tầng kiến trúc v4.0 đã chứng minh chắc chắn trên T4 4-bit:** `Clean 100%` (`10/10` ô), `Spoiler 0%`, `Abstention F1 = 1.00`, `Query Rel = 4.333`, `SAFE Query CiteAcc = 3.917` (với `10CauNoiVanNang q1=5/5/5, q2=4/4/4`), `RED = 0.019–0.025`, `DROPPED_BODY = 0/40`, khôi phục chính xác `10/10` chương sách phẳng có mục lục, sửa sạch `206-bai-thuoc`.
2. **Những gì cần xác nhận bằng năng lực mô hình thật trên B200:**
   - **Bước 1 — Thuần `summ-8b` FP16 (`32K ctx`, DFlash k=7) + BGE-M3 GPU (`rrf`, MaxSim) + `jev-8b-r2` Decider (`NLI Citation Re-Anchoring`):** đây là cấu hình đầu tiên kích hoạt đồng thời cả 3 trụ cột mới (GRPO `[d0_sN]` `Extract-S`, `decider_mode2_min_tokens=6000` toàn sách, và `reanchor_citations_nli` thay self-audit ở Mode 3).
   - **Bước 2 — A/B Hybrid 90/10 (`summ-8b` + `summ-14b` trên `:8114`):** bật `synth_server: "http://localhost:8114"` và `synth_model: "summ-14b"` trong `configs/b200_vllm.yaml` nếu `summ-8b` thuần vẫn thua DeepSeek ở bước tổng hợp cuối Mode 2/3.
   - **Bước 3 — Nâng cấp `summ_agent_rl` (nếu muốn thuần 100% 8B):** huấn luyện thêm nhóm `reduce_over_anchored_spans` (`1.500–2.800w`), cặp chống đảo chủ thể/năm và thưởng `jev-8b-r2` support.

### Lệnh triển khai & nghiệm thu nguyên khối trên B200

```bash
# 1. Giải nén bản triển khai sạch (B200 không có .git/; kèm sẵn 2 PDF fixture bắt buộc)
cd /workspace/storage-shared/nlp/users/phuctd8/phuc_projects/text_sum_book-main
unzip -o /tmp/text_sum_book_v40_deploy.zip

# 2. Preflight (11 bộ pytest v3–v4.0 + kiểm tra endpoints/BGE-M3/datasets/2 PDF fixtures)
bash scripts/b200_v40_deploy_and_test.sh preflight

# 3. Smoke nhanh 8 sách + kiểm thử API acceptance
bash scripts/b200_v40_deploy_and_test.sh smoke

# 4. Benchmark đầy đủ 40 sách (5 hệ thống production, bỏ anhha_acc theo AGENTS.md;
#    đã tự động gắn --v3-max-tokens 4096 --v3-dense-mode rrf --v3-fast-path-max-tokens 22000)
bash scripts/b200_v40_deploy_and_test.sh bench_8b

# (Tùy chọn A/B) Hybrid 90/10: summ-8b :8180 + summ-14b :8114 CHỈ cho bước tổng hợp cuối L3 / Mode 3
bash scripts/b200_v40_deploy_and_test.sh bench_hybrid

# 5. Xuất judge bundle đầy đủ ngữ cảnh & chấm Luna Judge v2 (gpt-6-luna)
OUT_DIR=benchmarks/safe_baselines/results/booksum_eval_v40_8b
PYTHONPATH=. python3 benchmarks/safe_baselines/export_judge_bundle.py \
  --out-dir "$OUT_DIR" --fulltext-max-tokens 65536

PYTHONPATH=. python3 benchmarks/safe_baselines/luna_judge.py \
  --bundle-dir "$OUT_DIR/judge_bundle" \
  --backend codex --model gpt-6-luna --concurrency 6 --timeout 240 --no-resume

# 6. Đối đầu mù đảo vị trí khóa độ dài với DeepSeek (sản phẩm cũ; tự hydrate trace B200)
PYTHONPATH=. python3 scripts/pairwise_frontier_eval.py \
  --results "$OUT_DIR/results.jsonl" \
  --system booksum_v3 \
  --raw-books-dir "$OUT_DIR/judge_bundle/raw_books" \
  --out-dir "$OUT_DIR/pairwise_deepseek" \
  --modes intro,sequential,aspect_custom,query --max-per-mode 10 \
  --ref-backend openai --ref-url <DEEPSEEK_API_URL> --ref-api-key <KEY> --ref-model <DEEPSEEK_MODEL> \
  --ref-max-tokens 4096 --judge-model gpt-6-luna --concurrency 4 --timeout 240
```
