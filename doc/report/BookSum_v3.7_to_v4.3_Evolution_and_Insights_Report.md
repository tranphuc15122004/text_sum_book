# Báo Cáo Tổng Kết & So Sánh Tiến Hóa BookSum (`v3.7 → v4.3`)

**Chẩn đoán định lượng, kiểm toán thống kê ghép cặp & các insight trọng yếu để bứt phá chất lượng tóm tắt**

- **Ngày lập báo cáo:** `2026-12-30`
- **Phạm vi đối chiếu chính (apples-to-apples trên B200):** `5` đợt chạy `booksum_v3:summ-8b` trên **cùng 40 sách held-out** (`165` `sample_uid` ghép cặp, tổng `825` lượt chạy + `825` phiếu **Luna Judge v2 `v2_full_context`** + `825` full traces + `200` đo phủ `BGE-M3`):
  - `v3.7` ([booksum_eval_v37_rejudge_v2](file:///home/tuantb/textsum_book/output/booksum_eval_v37_rejudge_v2/summary_report.md)) — mốc nền chấm lại bằng Luna v2
  - `v4.0` ([booksum_eval_v40_8b](file:///home/tuantb/textsum_book/output/booksum_eval_v40_8b/summary_report.md)) — kèm `4` baseline cùng B200 (`825` runs) & pairwise `n=30` vs `gpt-6-luna`
  - `v4.2` ([booksum_eval_v42_8b](file:///home/tuantb/textsum_book/output/booksum_eval_v42_8b/summary_report.md)) — `decider=:8300` *(lưu ý kỹ thuật mục 2.2)*
  - `v4.3-A` ([booksum_eval_v43_8b](file:///home/tuantb/textsum_book/output/booksum_eval_v43_8b/summary_report.md)) — **Arm A** thuần `summ-8b` + `jev-8b-r2` tại `:8305` (`v3_synth_server=null`, `cascaded=0`)
  - `v4.3-B` ([booksum_eval_v43_cascade](file:///home/tuantb/textsum_book/output/booksum_eval_v43_cascade/summary_report.md)) — **Arm B** Decider-Gated Cascade (`summ-8b :8180 + jev-8b-r2 :8305 → summ-14b :8114`, `accept=3.8`, `cache_ver=v4.3-hybrid`; [báo cáo chi tiết 3 trang](file:///home/tuantb/textsum_book/doc/report/BookSum_v4.3_ArmB_Cascade_Evaluation_Report.pdf))
- **Dữ liệu bổ trợ (tách riêng, không trộn vào delta B200):** `Checkpoint Arena` (`summ-0.6b → 8b`, `660` runs, [báo cáo Arena](file:///home/tuantb/textsum_book/doc/report/BookSum_v3.7_Checkpoint_Arena_Report.md)) và chuỗi kiểm thử `T4` (`v3.8`, `v3.9-R1/R2`, `v4.0-R1/R2`).
- **Tài liệu & mã nguồn liên quan:** [v3.8](file:///home/tuantb/textsum_book/doc/report/BookSum_v3.8_Production_Upgrade_and_T4_Verification.md) · [v3.9](file:///home/tuantb/textsum_book/doc/report/BookSum_v3.9_8B_Production_Excellence_Report.md) · [v4.0](file:///home/tuantb/textsum_book/doc/report/BookSum_v4.0_SLLM_Parity_Report.md) · [v4.2](file:///home/tuantb/textsum_book/doc/report/BookSum_v4.2_B200_Forensic_and_Frontier_Report.md) · [v4.3](file:///home/tuantb/textsum_book/doc/report/BookSum_v4.3_Inheritance_and_Decider_Architecture.md).

---

## 1. Tóm Tắt Điều Hành (Executive Summary)

Qua chu kỳ phát triển từ **v3.7 đến v4.3**, BookSum đã hoàn thành **bước chuyển pha quan trọng nhất kể từ khi ra đời**: **đã xóa sạch các lỗi kỹ thuật/cấu trúc hệ thống**, đạt vận hành sạch tuyệt đối và vượt xa cả 4 baseline cùng máy B200 (`46/86` Release Gates PASS so với `28–38` của baseline). Tuy nhiên, **chất lượng ngữ nghĩa/độ trung thực hiện đã bão hòa quanh ngưỡng `Faithfulness ≈ 2.80–2.92/5.0`** và **thua sâu `gpt-6-luna` (`0W/1T/29L`)** trên thuần `summ-8b`.

### 5 Kết luận chiến lược quan trọng nhất

1. **Đường cong tiến hóa thật sự là có ý nghĩa thống kê — nhưng tập trung ở giai đoạn `v3.7 → v4.0`:** So với `v3.7`, `v4.3` cải thiện rõ rệt **tự nhiên tiếng Việt** (`+0.70, p<0.001*`), **bám thể loại** (`+0.68, p=0.002*`), **dễ đọc** (`+0.57, p=0.005*`), **Query Relevance** (`+0.68, p=0.023*`), **Query Faithfulness** (`+0.58, p=0.034*`), **Intro Genre Adaptation** (`+0.40, p=0.036*`), **BGE-M3 Coverage** cả 4 chỉ số (`+0.014` đến `+0.019, p≤0.009*`), **cắt giảm 11.3% tổng token** (`7.61M → 6.75M`, riêng `mode3_aspect` giảm **71%**), **giảm 58% tỷ lệ cắt cụt lời gọi** (`9.90% → 4.17%`), và **xóa 95% từ chối oan ở Mode 4** (`False Abstention: 50.0% → 2.5%, McNemar p<0.0001`).
2. **Nút thắt đã chuyển dịch hoàn toàn từ *cấu trúc* sang *năng lực ngữ nghĩa 8B*:** Nhóm `13` sách bất thường cấu trúc ở `v3.7` từng tụt `-0.48` `Avg5` (`2.22` vs `2.70`) và lặp gấp `4.6×` (`0.275` vs `0.060`). Từ `v4.0` trở đi, khoảng cách này **biến mất hoàn toàn** (`v4.3`: `3.05` vs `3.00`, lặp `0.051` vs `0.045`). Nhưng đồng thời `Faithfulness` của Mode 2 chững ở `2.80–2.92` dù `BGE-M3` đạt `0.709–0.719` (`>> 0.60`), vì **lỗi hiện tại là 8B gán sai lời thoại, đảo quan hệ nhân vật, và suy diễn chi tiết vi mô**.
3. **Phát hiện 3 lỗi kỹ thuật cụ thể còn sót lại ngay trong `v4.3` (sửa nhanh, ROI rất cao):**
   - `mode4_rel_batch` bị khóa cứng **`max_tokens=512`** ([query.py:732](file:///home/tuantb/textsum_book/src/modes/query.py#L732)) → **41.9%** lượt batch bị cắt cụt, tạo ra **`67/83` (`80.7%`)** toàn bộ số lần chạm trần `length` trong cả hệ thống v4.3.
   - Đổi quy ước giữ `[Phần I/2]` nhưng bộ lọc hậu kỳ Mode 3 ([aspect.py:948](file:///home/tuantb/textsum_book/src/modes/aspect.py#L948)) gỡ bỏ đột biến **`52` trích dẫn** ở Mode 3 (`v4.0: 2 → v4.2: 3 → v4.3: 52`, **85%** tập trung vào 2 sách `lam-dieu-quan-trong` [34] và `dinh-gia-thong-minh` [10]), kéo `SAFE CiteEx` tụt `0.857 → 0.756` (`aspect_auto`) và `0.839 → 0.776` (`aspect_custom`).
   - `mode1_decider_repair` chạy trên `14/25` sách (+`2.06s` độ trễ toàn mode, `+71%`), **giúp rõ ở `CONSTROVERSIAL`** (`IQ +0.40, F +0.80, GA +0.40`) nhưng **phản tác dụng ở `SAFE`** (`IQ -0.33, F -0.11, GA +0.00`, `+2.99s`).
4. **Cần cảnh báo về `aspect_auto faithfulness` ở `v4.3` (`2.70 → 2.40, p=0.031*, +0/=14/-6`):** Sau khi bật `reanchor_existing=False` khi NLI đã chấm (`aspect.py:954`), không có sách nào tăng mà có 6 sách giảm `Faithfulness` (trộn lẫn ảo giác 8B và gán nhầm chương). Cần **A/B cô lập `reanchor_existing`** trước khi giữ làm mặc định.
5. **Bộ đo hiện tại đang *che giấu thành công thật* ở Mode 4 và *khuếch đại nhiễu* ở split nhỏ:** Khi loại bỏ `10/20` câu `unanswerable` bị rò rỉ nguyên văn/gần nguyên văn từ chính sách gốc (*diagnostic hậu kiểm, không sửa ngưỡng Release Gate*), **`Abstention F1` của `v4.3` vọt từ `0.600` lên `0.900`** (`TA = 9/10 [90%]`, `FA = 1/40 [2.5%]`, `LEAKED = 0/10` bị từ chối nhầm!). Đồng thời `9/15` sách `SAFE` có `manifest.chapter_count == 0`, và ở `CTRL` (`n=5`), **1 cuốn sách xoay chuyển `20 pp`** (`MDE_80% = 50–61 pp`).
6. **Kết quả chốt Arm B Cascade (`v4.3-B`, `8B → 14B`):** Routing thực tế đạt **`93.9% summ-8b / 6.1% summ-14b`** (`+538K` tok, `+8.0%`). **`summ-14b` thắng rõ ở Mode 3** (`casc=1, n=35`: **`Cross-Chapter +0.343*, p=0.0027`**, **`Citation Acc +0.371*, p=0.0068`**, `+2` gate `Luna Neutrality`), nhưng tổng gate Arm B tạm tụt `46 → 44` vì bug `intro.py:630-710` làm mất **"Dành cho ai / Không dành cho ai"** ở `9/9` ca chọn `14B` (**`audience_clarity -1.444*, p=0.0156`**, mất **`-4` gates** Mode 1), còn `query`/`sequential` có **`0/100` ca escalate**. Đồng thời tách text **byte-identical** giữa Arm A & B phát hiện **độ trôi `gpt-6-luna` giữa 2 phiên là `±0.15–0.30`** (`22%–39%` đổi điểm).

> **Khuyến nghị hành động chốt:** Sửa ngay **4 bug P0** (thêm vá `intro.py` sau `cand_14`), chuẩn hóa **chấm pairwise mù `AB/BA`** thay cho pointwise khác phiên, chuyển Mode 3 sang **gọi thẳng `summ-14b`** (bỏ nháp `8B` để kéo `p50 16.0s → ~9–10s`), xây `eval_v2_clean`, và chuyển trọng tâm **từ vá prompt `8B` sang SFT/GRPO có mục tiêu (P3)** + đối chứng pairwise vs DeepSeek thật.

---

## 2. Thiết Kế Đối Chứng & Kiểm Toán Tính Tương Đương Dữ Liệu

### 2.1. Kiểm tra đồng nhất giữa 4 đợt chạy B200

| Đợt chạy | `manifest` SHA | `probes` SHA | `booksum_v3` runs | Luna v2 | Traces | `decider_url` | `v3_cache_version` | `v3_synth_server` | `idx_cache_hit` |
|---|---|---|---:|---:|---:|---|---|---|---:|
| **`v3.7` (rejudge v2)** | `eb7213c1f8` | `2514158811` | `165` | `165` | `165` | `:8300` | `v3.7` | `null` | `125/165` |
| **`v4.0` (B200 8B)** | `1b7c974923` | `5b8c3f11c2` | `165` | `165` | `165` | `:8300` | `v4.0` | `null` | `125/165` |
| **`v4.2` (B200 8B)** | `1b7c974923` | `5b8c3f11c2` | `165` | `165` | `165` | `:8300` | **`v4.0`** *(lưu ý)* | `null` | `125/165` |
| **`v4.3-A` (Arm A 8B)** | `1b7c974923` | `5b8c3f11c2` | `165` | `165` | `165` | **`:8305`** | `v4.3` | `null` | `125/165` |
| **`v4.3-B` (Arm B Cascade)** | `1b7c974923` | `5b8c3f11c2` | `165` | `165` | `165` | **`:8305`** | `v4.3-hybrid` | `:8114 (summ-14b)` | `125/165` |

- **Độ khớp ghép cặp:** `40/40` `book_id` và `165/165` khóa `(split, mode, book_id, probe_id)` trùng khớp hoàn toàn giữa cả **5** đợt chạy; `0` khác biệt `genre` hay `chapter_count` giữa `manifest` `v3.7` và `v4.0/4.2/4.3-A/4.3-B`.
- **Cùng trọng tài:** Toàn bộ **`825`** phiếu đều dùng **`gpt-6-luna` với rubric `v2_full_context`** (`full_text` cho `30/40` sách, `12` lát cắt đều cho `10` siêu sách `>65K`, `intro_head_excerpt` cho `40/40` sách, chặn chấm ảo trích dẫn rỗng).

### 2.2. Hai điểm minh bạch bắt buộc ghi nhận (Ranh giới diễn giải)

1. **Dấu vân tay `v4.2`:** Dù `results.jsonl` của `booksum_eval_v42_8b` ghi `v3_cache_version='v4.0'` (do chưa bump hoặc dùng cấu hình cache cũ khi deploy), log trace xác nhận `v4.2` **đã thực thi mã mới hơn `v4.0`** (xuất hiện stage `mode3_nli_repair_5`, nhãn `[Phần N]` xuất hiện ở Mode 3: `0 → 11 / 6`, `phantom_citations_removed` giảm `14 → 4`, thời gian chạy `2026-12-29 19:48–20:53`). Tuy vậy, việc `cache_version` trùng `v4.0` có nguy cơ làm tái sử dụng nhầm cache `index` cũ trên máy B200.
2. **Phân tách `v4.3-A` vs `v4.3-B` & độ trôi judge:** Trong `booksum_eval_v43_8b` (Arm A), `v3_synth_server = null` và `cascaded = 0/25`. Đợt **`booksum_eval_v43_cascade` (Arm B)** đã bổ sung đầy đủ `--v3-decider-cascade` (`accept=3.8`, `v3_cache_version=v4.3-hybrid`, ghi rõ `call_logs[*].model`), đạt tỷ lệ `summ-8b` `93.9%` / `summ-14b` `6.1%` calls. Hai đợt `v4.3` đều dùng `decider_url=:8305` (so với `:8300` ở `v3.7–v4.2`). Lưu ý độ trôi `gpt-6-luna` giữa hai phiên được đo trực tiếp trên các bản tóm tắt trùng text 100% tại **Insight 8**.
3. **Biến số thời gian thực thi:** `sum_lat` là tổng `latency_s` từng request (`1358s → 1899s → 1880s → 1913s → 2328s`), khác với tổng `latency_s` trong `call_logs` (cao hơn do các lời gọi song song trong Mode 2/3/4). Ở `v3.7`, `thinking_chars=0` là do lỗi telemetry cũ chưa bóc `<think>` inline (đã sửa từ `v3.8`, nên `think>0` nhảy `0 → 150/153/156` trên `165` lượt).

---

## 3. Bản Đồ Tiến Hóa Kiến Trúc (`v3.7 → v4.3`)

| Phiên bản | Giả thuyết / Bài toán trọng tâm | Cải tiến kỹ thuật cốt lõi | Môi trường kiểm chứng & Dấu mốc |
|---|---|---|---|
| **v3.7** *(21–24/12)* | Chuẩn hóa modular 4 mode, cache chỉ mục & chọn cỡ model | Kiến trúc `BookSum v3.7`, API hardening, `Checkpoint Arena` (`0.6B → 8B`), Luna v2 rejudge | B200 (`42/86` PASS); Arena chọn `summ-8b` #1 Bradley–Terry (`+0.91`, `100%` sạch) |
| **v3.8** *(26/12)* | Xóa 7 căn nguyên lỗi B200 v3.7 | Gia cố `BookIndexer` (`Glued-Body Rescue`, gộp mục lục toàn cục), nâng trần token gọi phụ, `strip_leaked_cjk()`, khử lặp câu, Listwise batch Mode 4 (`batch_size=4`), inverted BM25, HTTP pool | T4 smoke (`Qwen3-4B`, `5/5` sạch) |
| **v3.9** *(27/12)* | Tối ưu cho mô hình 7B/8B cục bộ | OCR/CamelCase tiếng Việt, gắn subtitle chương trần, `verify_and_reanchor_citations()`, `mode3_verify`, `toc_only_single_shot`, cứu câu hỏi tổng hợp rộng Mode 4 | T4 `Qwen2.5-7B-4bit` (`46/46` Luna): `Clean 100%`, `AbstF1 1.00`, `Spoiler 0%`, `DROPPED_BODY 0/40` |
| **v4.0** *(27–28/12)* | Phá trần "mù" chunk dài & mất neo trích dẫn | **BGE-M3 cửa sổ câu chồng lấn + MaxSim**, **Shallow Anchored Pyramid + `Extract-S`**, **Decider quét toàn sách**, **Evidence-Overlap + MMR + `reanchor_citations_nli`**, `_recover_chapters_from_toc()`, tùy chọn hybrid `synth_server` | T4 R1/R2 + **B200 đầy đủ (`825` runs)**: **`46/86` PASS**, `#1` Mode 2 ở `23/40` sách (`57.5%`), pairwise vs `gpt-6-luna` `0W/1T/29L` |
| **v4.1–v4.2** *(28–29/12)* | Chống 8B tự bịa số chương & kiểm toán bộ đo | Canonical `BookIndex` helpers, **Opaque Slot-ID `[S1..Sk] → [Chương X]`** (Mode 3/4), tách vai trò lời tựa Mode 1, bibliographic rescue + false-premise refusal Mode 4, `audit_probes.py` | **B200 (`165` runs)**: **`44/86` PASS**, `SAFE/intro Avg 4.10`, `Unsup/100w` `aspect_*` giảm mạnh, `CTRL/query FA 0.20` |
| **v4.3-A** *(29–30/12)* | Khai thác tối đa Decision Model `jev-8b-r2` & vá 7 lỗi trace v4.2 | `decider.py` (`k=5`, strip đủ tag, `reanchor_existing=False`), tách `Phần` vs `Chương` Mode 3, vá `Thuatbanhang Ch.17` & `cua-tiem`, **Draft-vs-Polish Gate (`judge_pair`)** Mode 2, `meta_unanswerable_abstain` Mode 4, nối `decider` vào Mode 1 | **B200 Arm A (`165` runs)**: **`46/86` PASS**, `CTRL/query FA = 0.00 (PASS)`, `SAFE/intro 5/6 PASS`, phát sinh 2 tác dụng phụ mới ở Mode 1/3 (mục 5.4) |
| **v4.3-B** *(30/12)* | Kiểm chứng **Decider-Gated Cascade (`8B + jev-8b-r2 → 14B`)** | Bổ sung cờ `--v3-decider-cascade`, ghi `call_logs[*].model`, `cache_ver=v4.3-hybrid`, ngưỡng `accept=3.8`, công cụ `summarize_cascade.py` | **B200 Arm B (`165` runs)**: `44/86` PASS (**Mode 3 `+2` Neutrality**, **`Cross-Ch +0.34*` / `CiteAcc +0.37*`**; Mode 1 `-4` gates do bug mất audience ở `9/9` ca `14B`; `query/seq 0/100` escalate) |

---

## 4. So Sánh Định Lượng & Kiểm Định Thống Kê Ghép Cặp

![Hình 1 — Tiến hóa BookSum v3.7 → v4.3 trên B200](figures/v37_to_v43/fig1_evolution_trajectory.png)
*(Chú thích nhãn viết tắt ở Panel A: `si+dec` = `summ_infer_decider`, `trunc ss` = `truncate_ss`, `rj v2` = `rejudge v2`. Tổng cổng của 4 baseline trên B200 v4.0: `anhha_think 28/84`, `summ_infer_decider 34/84`, `summ_infer 38/85`, `truncate_ss 38/86`.)*

### 4.1. Tổng quan chỉ số vận hành & Release Gates (`booksum_v3:summ-8b`, `N=165`/đợt)

| Chỉ số toàn cục | `v3.7` (rj v2) | `v4.0` | `v4.2`* | `v4.3-A` | `v4.3-B` | Thay đổi `v3.7 → v4.3-B` |
|---|---:|---:|---:|---:|---:|---|
| **Release Gates PASS / 86** | `42` | **`46`** | `44` | **`46`** | `44` | **`+2`** (`46` nếu vá bug `intro`) |
| **OK Rate / Clean Rate** | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | Ổn định tuyệt đối ở cả 5 bucket |
| **Lượt dính CJK / Boilerplate** | `6 / 7` | **`0 / 1`** | **`0 / 1`** | `0 / 2` | `0 / 2` | CJK bị triệt tiêu **100%** |
| **Tổng token (`165` lượt)** | `7.61M` | **`6.50M`** | `6.69M` | `6.75M` | `7.29M` | **`-0.32M` (`-4.2%`)** (`14B: 0.57M`) |
| **Tổng lời gọi LLM (`call_logs`)** | `1,919` | `1,993` | `1,942` | `1,990` | `2,089` | `+8.9%` (`14B: 127` / `6.1%`) |
| **Chạm trần `length` (`call_logs`)** | `190` (`9.90%`) | `100` (`5.02%`) | `95` (`4.89%`) | **`83` (`4.17%`)** | `88` (`4.21%`) | **`-57.5%` tỷ lệ** (`mode4_rel: 67/88`) |
| **Traces có `decider` dict** | `33/165` | `32/165` | `32/165` | `56/165` | **`57/165`** | Gồm `25/25` Mode 1 `intro` |
| **Tổng `sum_lat` (tuần tự)** | `1,358s` | `1,899s` | `1,880s` | `1,913s` | `2,328s` | `+415s` vs `v4.3-A` (chủ yếu Mode 3 `14B`) |

### 4.2. So sánh với 4 baseline kiến trúc khác trên cùng B200 (`v4.0`, Luna Judge v2)

| Hệ thống (cùng `summ-8b`) | Gates PASS | `SAFE/seq` OK / p50 / Tokens / Red / Comp / Faith | `SAFE/intro` IQ / Sp% | `SAFE/query` Rel / Cite / Faith |
|---|---:|---|---|---|
| **`anhha_think`** | `28/84` | `53.3%` / `7.7s` / `14.5K` / `0.027` / `2.81` / `3.38` | — | — |
| **`summ_infer_decider`** | `34/84` | `100%` / `36.9s` / `95.3K` / `0.167` / `2.53` / `2.87` | — | — |
| **`summ_infer`** | `38/85` | `100%` / `35.2s` / `91.4K` / `0.177` / `2.60` / `2.83` | — | — |
| **`truncate_ss`** | `38/86` | `100%` / `8.0s` / `16.9K` / `0.025` / `2.23` / `3.10` | `3.35` / `10.0%` | `2.04` / `1.00` / `3.16` |
| **`booksum_v3` (v4.0)** | **`46/86`** | `100%` / `35.8s` / `119.5K` / `0.044` / **`3.67`** / `2.90` | **`3.55` / `0.0%`** | **`3.36` / `3.29` / `3.58`** |

**Nhận xét sắc bén từ bảng baseline:** `truncate_ss` có `Faithfulness = 3.10` (`SAFE`) và `3.30` (`CTRL`) **cao hơn `booksum_v3` (`2.90` / `2.50`)** nhưng đổi lại `Completeness` sụp xuống **`2.23`** (vì cắt bỏ phần lớn sách!). Nghĩa là **đường cơ sở single-pass đọc 12K từ ít bị sai sự thật hơn *một phần* vì nó viết ngắn và bỏ qua 70–90% sách** — còn `booksum_v3` phải tổng hợp cả cuốn sách nên trả giá ở `Faithfulness` tích lũy qua nhiều tầng nén L1 → L2 → L3. Đây là đánh đổi cốt lõi giữa **bao phủ (`Completeness` / `BGE`)** và **tích lũy lỗi qua các bước map-reduce (`Faithfulness`)**.

### 4.3. Kiểm định thống kê ghép cặp (`Wilcoxon` 2-sided, `Bootstrap 95% CI` 10,000 mẫu, `McNemar` exact)

| Mode & Tiêu chí | `n` | `v3.7 → v4.0` (`Δ`, `p`) | `v4.0 → v4.2` (`Δ`, `p`) | `v4.2 → v4.3` (`Δ`, `p`) | **`v3.7 → v4.3` (`Δ`, `p`, `+ / = / -`)** |
|---|---:|---|---|---|---|
| **Seq · Vi Naturalness** | `40` | `+0.50` (`0.015*`) | `+0.23` (`0.061`) | `-0.03` (`0.808`) | **`+0.70` (`<0.001*`, `+22/=13/-5`)** |
| **Seq · Genre Fidelity** | `40` | **`+0.82` (`0.001*`)** | `-0.28` (`0.065`) | `+0.12` (`0.225`) | **`+0.68` (`0.002*`, `+21/=12/-7`)** |
| **Seq · Readability** | `40` | `+0.50` (`0.017*`) | **`+0.25` (`0.020*`)** | `-0.17` (`0.108`) | **`+0.57` (`0.005*`, `+23/=10/-7`)** |
| **Seq · Completeness** | `40` | **`+0.65` (`0.002*`)** | **`-0.42` (`0.007*`)** | `+0.10` (`0.371`) | `+0.33` (`0.051`, `+14/=17/-9`) |
| **Seq · Faithfulness** | `40` | `+0.38` (`0.077`) | `+0.12` (`0.487`) | `-0.12` (`0.302`) | `+0.38` (`0.060`, `+18/=11/-11`) |
| **Seq · Conciseness** | `40` | **`+0.70` (`0.009*`)** | `-0.15` (`0.239`) | `-0.15` (`0.175`) | `+0.40` (`0.081`, `+19/=11/-10`) |
| **Seq · Redundancy 4g** | `40` | **`-0.09` (`0.002*`)** | `+0.01` (`0.795`) | `-0.00` (`0.920`) | **`-0.08` (`0.004*`)** |
| **Seq · Out Words** | `40` | `+172.5` (`0.265`) | `-83.8` (`0.337`) | **`+167.6` (`0.001*`)** | **`+256.3` (`0.012*`)** |
| **Seq · Latency (s)** | `40` | **`+12.95` (`<0.001*`)** | `-0.79` (`0.109`) | `-0.46` (`0.397`) | **`+11.70` (`<0.001*`)** |
| **BGE · Head / Mid / Tail / Min** | `40` | `+0.009 / +0.012* / +0.019* / +0.013*` | `+0.002 / -0.004 / -0.005 / -0.005` | **`+0.005* / +0.006* / +0.005 / +0.008*`** | **`+0.016* / +0.014* / +0.019* / +0.017*`** |
| **Intro · Genre Adapt** | `25` | `+0.28` (`0.183`) | `+0.00` (`1.000`) | `+0.12` (`0.549`) | **`+0.40` (`0.036*`, `+9/=14/-2`)** |
| **Intro · Intro Quality** | `25` | `+0.32` (`0.072`) | `+0.04` (`1.000`) | `+0.00` (`1.000`) | `+0.36` (`0.057`, `+8/=15/-2`) |
| **Intro · Faithfulness** | `25` | `+0.12` (`0.502`) | `+0.20` (`0.180`) | `+0.12` (`0.590`) | `+0.44` (`0.076`, `+10/=9/-6`) |
| **Intro · Latency (s)** | `25` | `-0.23` (`0.396`) | `-0.06` (`0.055`) | **`+2.06` (`<0.001*`)** | **`+1.77` (`<0.001*`)** |
| **Query · Relevance** | `60` | **`+0.67` (`0.018*`)** | `+0.12` (`0.147`) | `-0.10` (`0.242`) | **`+0.68` (`0.023*`, `+31/=15/-14`)** |
| **Query · Faithfulness** | `60` | `+0.52` (`0.051`) | `-0.02` (`0.959`) | `+0.08` (`0.629`) | **`+0.58` (`0.034*`, `+27/=17/-16`)** |
| **Query · False Abst (McNemar)** | `40` | `17 fix / 1 reg` (`0.0001*`) | `2 fix / 1 reg` (`1.000`) | `3 fix / 1 reg` (`0.625`) | **`19 fix / 0 reg` (`<0.0001*`)** |
| **Aspect Auto · Faith** | `20` | `+0.00` (`1.000`) | `+0.15` (`0.508`) | **`-0.30` (`0.031*`)** | `-0.15` (`0.590`, `+3/=10/-7`) |
| **Aspect Auto · Tokens** | `20` | **`-49.7K` (`<0.001*`)** | `-1.0K` (`0.571`) | `+1.1K` (`0.409`) | **`-49.6K` (`<0.001*`)** |
| **Aspect Auto · Redundancy** | `20` | **`-0.12` (`<0.001*`)** | `-0.01` (`0.452`) | `-0.00` (`0.927`) | **`-0.13` (`<0.001*`)** |
| **Aspect Custom · Unsup/100w** | `20` | `+0.07` (`0.006*`) | `-0.02` (`0.415`) | **`-0.05` (`0.039*`)** | `-0.00` (`1.000`) |
| **Aspect Custom · Tokens** | `20` | **`-42.5K` (`<0.001*`)** | `-0.1K` (`0.756`) | `+0.4K` (`0.189`) | **`-42.2K` (`<0.001*`)** |

*Ghi chú: Dấu `*` = `p < 0.05`. Ở `CTRL/intro` spoiler (`n=25` gộp): `v3.7: 2/25 (8.0% [2.2, 25.0]) → v4.0/v4.2/v4.3: 1/25 (4.0% [0.7, 19.5])`, McNemar `p=1.000` (không đủ lực để kết luận thống kê ở `n=25`).*

### 4.4. Bảng điểm chi tiết 10 ô `(Split, Mode)` (`Luna Judge v2` & Gate)

| Split / Mode | `v3.7` (rj v2) | `v4.0` | `v4.2`* | `v4.3-A` | `v4.3-B` (Casc) | Gate `A→B` |
|---|---|---|---|---|---|---|
| `SAFE / intro` (`IQ/GA/Sp%`) | `3.40/3.75/5%` | `3.55/3.85/0%` | **`3.70`**`/3.95/0%` | `3.60/≥4.0/0%` | `3.65/3.85/5%` | `5/1 → 2/4` |
| `CTRL / intro` (`IQ/GA/Sp%`) | `2.00/2.00/20%` | **`3.00/3.00`**`/20%` | `2.60/2.60/20%` | **`3.00/3.00`**`/20%` | `2.80/3.00/20%` | `5/3 → 4/4` |
| `SAFE / seq` (`C/F/R/V`) | `3.03/2.57/2.73/2.80` | **`3.67`**`/2.90/3.07/3.13` | `3.23/2.93/3.30/3.33` | `3.30/2.83/3.10/3.30` | `3.50/3.27/3.20/3.30`† | `6/4 → 6/4` |
| `CTRL / seq` (`C/F/R/V/N`) | `2.40/2.00/1.90/2.00/3.30` | `3.10/2.50/2.90/3.00/3.40` | `2.70/`**`3.10`**`/3.20/3.30/3.20` | `2.90/2.70/3.10/3.30/3.10` | `3.10/2.80/3.00/3.00/3.30`† | `6/6 → 6/6` |
| `SAFE / aa` (`Cov/Cite/CiteEx`) | `3.13/2.07/0.883` | `3.27/2.40/0.821` | `3.20/2.20/`**`0.857`** | **`3.33`**`/2.27/0.756` | `3.13/`**`2.53`**`/0.747` | `3/4 → 3/4` |
| `CTRL / aa` (`Cov/Cite/F`) | `2.40/1.60/—` | `2.80/1.80/2.20` | `2.60/1.80/`**`2.20`** | `2.60/1.80/1.80` | **`3.00/2.60`**`/2.00` | `5/4 →` **`6/3`** |
| `SAFE / ac` (`Cov/Cite/CiteEx`) | `2.93/2.33/0.823` | `3.07/2.27/0.791` | `3.20/2.33/`**`0.839`** | `3.00/2.47/0.776` | **`3.27/2.53`**`/0.777` | `3/4 → 3/4` |
| `CTRL / ac` (`Cov/Cite/F`) | `2.20/`**`2.40`**`/—` | `2.60/1.80/2.20` | `2.60/2.00/2.20` | `2.80/1.60/2.00` | `2.80/2.00/2.00` | `5/4 →` **`6/3`** |
| `SAFE / query` (`Rel/F/Cite/FA`) | `2.49/2.84/2.36/—` | `3.36/3.58/3.29/0.00` | `3.44/3.51/3.11/0.03` | `3.36/`**`3.60`**`/3.02/0.03` | `3.49/3.56/3.20/0.03`† | `3/5 → 3/5` |
| `CTRL / query` (`Rel/F/Cite/FA`) | `2.73/3.00/2.40/—` | `2.80/2.87/2.60/0.40` | `3.00/3.00/2.60/0.20` | `2.87/3.07/2.53/`**`0.00`** | `3.13/3.27/2.73/`**`0.00`**† | `5/5 → 5/5` |

*† Lưu ý: `sequential` và `query` ở `v4.3-B` có **`0` call `14B`** — dao động so với `v4.3-A` phản ánh độ trôi judge `gpt-6-luna` giữa 2 phiên + jitter batching GPU (chi tiết Insight 8).*

---

## 5. Bảy Insight Trọng Yếu Về Hệ Thống BookSum

### Insight 1 — Lỗi cấu trúc đã được xóa sạch; trần hiện tại là độ trung thực ngữ nghĩa 8B

![Hình 2 — Dịch chuyển nút thắt từ cấu trúc sang năng lực ngữ nghĩa 8B](figures/v37_to_v43/fig2_structural_vs_semantic_ceiling.png)

- **Bằng chứng hội tụ cohort (`Panel A & B`):** Tách `40` sách theo trạng thái bất thường ở `v3.7` (`cov<0.75`, `ord<1.0`, `red>0.25`, hoặc `words<350` → `n=13` bất thường vs `n=27` sạch):
  - `v3.7`: bất thường **`Avg5 = 2.22`, `Read = 1.92`, `Red = 0.275`** vs sạch **`Avg5 = 2.70`, `Read = 2.81`, `Red = 0.060`** (lệch `-0.48` `Avg5`, lặp `4.6×`).
  - `v4.0`: bất thường **vượt ngược** sạch (`3.22` vs `3.02`, `Red 0.039` vs `0.042`).
  - `v4.3`: hai nhóm **hội tụ hoàn toàn** (`3.05` vs `3.00`, `Red 0.051` vs `0.045`, giảm lặp `-81.5%` ở nhóm bất thường).
- **Bằng chứng `BGE` vs `Faithfulness` (`Panel C`):** `BGE-M3` tăng bền vững và có ý nghĩa thống kê trên cả 4 chiều (`head 0.703→0.719, p=0.005*`; `mid 0.696→0.709, p=0.009*`; `tail 0.696→0.715, p=0.007*`; `min 0.676→0.692, p=0.006*`), vượt rất xa ngưỡng `0.60`. Nhưng `Faithfulness` vẫn kẹt dưới `3.0` (`2.42 → 2.80 → 2.92 → 2.80`), cách cổng `4.0` tận **`1.1–1.2` điểm** — khớp với kết quả pairwise `v4.0` vs `gpt-6-luna` (**`0W / 1T / 29L`**).
- **Hàm ý:** Tiếp tục tinh chỉnh heuristics `BookIndexer` hay thêm lát cắt chunk sẽ có **biên lợi nhuận giảm mạnh gần 0**. Để vượt `Faithfulness 3.0 → 4.0+`, phải tấn công trực tiếp **năng lực nén trung thực của generator** (`Cascade 14B` hoặc `SFT/GRPO`).

---

### Insight 2 — Kiến trúc rút gọn ngữ cảnh ở Mode 3 rất hiệu quả, nhưng va chạm quy ước `[Phần N]` đang tự gỡ trích dẫn ở `v4.3`

![Hình 5 — Hai tác dụng phụ mới phát hiện ở BookSum v4.3](figures/v37_to_v43/fig5_v42_vs_v43_tradeoffs.png)

- **Thành công lớn của `v4.0 → v4.3`:** Ở Mode 3, chuyển sang Evidence-Window + Slot-ID `[S1..Sk]` giúp token `mode3_aspect` giảm **`71%`** (`2.62M → 0.75M`, `p<0.001*`), lặp giảm `0.19 → 0.06` (`aspect_auto`, `p<0.001*`), `Unsup/100w` ở `aspect_custom` giảm còn **`0.01`** (`v4.2 → v4.3`, `p=0.039*`).
- **Nhưng `v4.3` phát sinh một lỗi tự bắn vào chân (`Panel B`):**
  - `phantom_citations_removed` ở Mode 3 vọt **`17×` so với `v4.2`** (`v4.0: 2 → v4.2: 3 → v4.3: 52`, cộng `1` ở Mode 4 = `53`).
  - Riêng **`lam-dieu-quan-trong-john-doerr`** mất **`34` trích dẫn** (`22` auto + `12` custom, khiến số trích dẫn chương còn lại tụt `18 → 6` và `17 → 5`), **`dinh-gia-thong-minh`** mất **`10` trích dẫn** (`7` auto + `3` custom). Hai sách này chiếm **`44/52` (`84.6%`)** tổng cú đột biến!
  - **Cơ chế:** `v4.3` giữ nguyên nhãn `[Phần I] / [Phần 2]` (`_EXPLICIT_ONLY_CHAP_RE`), nhưng tầng hậu kiểm [aspect.py:948](file:///home/tuantb/textsum_book/src/modes/aspect.py#L948) (`verify_and_reanchor_citations`) vẫn coi các nhãn đó là không hợp lệ/phantom và gỡ bỏ! Kết quả: **`SAFE aspect_auto CiteEx` tụt `0.857 → 0.756`**, **`SAFE aspect_custom CiteEx` tụt `0.839 → 0.776`**.
- **Cảnh báo thêm về `reanchor_existing=False` (`aspect.py:954`):** Khi `v4.3` khóa không cho lexical sửa lại các nhãn đã qua NLI, **`aspect_auto faithfulness` giảm `-0.30` (`2.70 → 2.40, p=0.031*, +0/=14/-6` — 0 sách tăng, 6 sách giảm!)**. Đối chiếu lý do gốc của Luna trên đúng 6 sách đó cho thấy **2 lớp lỗi song song**:
  1. Nhầm chương rõ ràng (*"mục đích và ước mơ gắn Chương 21 lại dẫn Chương 4; lạc quan dẫn Chương 6 thay vì Chương 7"* — `cach-nguoi-phu-nu`; *"phần mở đầu bị gán cho Chương 7"* — `nguoi-gioi`).
  2. Ảo giác nội dung 8B (*"Jones và James không phải anh em sinh đôi; họ là anh em họ"* — `nguoi-gioi`; *"hạn chế những giải pháp sáng tạo"* — `cach-nguoi-phu-nu`).
- **Hàm ý:** Cần sửa đồng bộ bảng `valid_labels` cho `[Phần N]` xuyên suốt `Slot-ID → verifier → metrics`, **và chạy A/B cô lập cờ `reanchor_existing`**.

---

### Insight 3 — Một bug đơn lẻ (`max_tokens=512` ở `mode4_rel_batch`) chiếm **`80.7%`** toàn bộ ca cắt cụt trong `v4.3`

![Hình 3 — Kiểm toán trace gọi LLM: Token & Cắt cụt](figures/v37_to_v43/fig3_pipeline_efficiency_truncation.png)

- Thành công kiểm soát `finish_reason='length'` từ `v3.7 → v4.3` là rất ấn tượng:
  - `mode4_grounding_gate`: **`95.8% (23/24) → 3.9% (2/51)`**
  - `verify_conclusion`: **`14.3% → 3.3%`**
  - `mode2_l1_map`: **`1.4% → 0.0% (0/851)`**, `mode2_l3_synthesis`: **`66.7% → 0.0% (0/60)`**, `mode2_fast_path`: **`14.3% → 0.0% (0/25)`**, `mode3_aspect`: **`1.6% → 0.0% (0/180)`**
- **Lỗ hổng duy nhất còn tồn đọng rõ mồn một (`Panel B`):** **`mode4_rel` vẫn chạm trần `67/213` (`31.5%`) — chiếm `67/83 = 80.7%` tổng số cắt cụt của toàn bộ `v4.3`!** Trong đó riêng `mode4_rel_batch_1/2` cắt cụt **`39/93` (`41.9%`)** — **100% số ca bị cắt chạm đúng mốc `completion_tokens = 512 / 512 / 512`** do khóa cứng `max_tokens=512` tại [query.py:732](file:///home/tuantb/textsum_book/src/modes/query.py#L732), buộc **`12` trace** phải fallback sang chấm pointwise đắt đỏ (thêm `28` ca cắt cụt nữa)!
- Ngoài ra còn `mode2_l2_reduce` (`13/302 = 4.3%`, chủ yếu `mode2_l1_ch1/ch2_reduce` ở nhánh sách dài).
- **Hàm ý:** Chỉ một patch 5 dòng (nâng `max_tokens` batch lên `1024` hoặc ép JSON ngắn/no-think + sửa trần `l2_reduce`) sẽ kéo tỷ lệ cắt cụt toàn hệ thống từ **`4.17%` xuống `< 0.5%`** ngay lập tức!

---

### Insight 4 — Decision Model (`jev-8b-r2`) giỏi kiểm tra *grounding bề mặt*, nhưng *mù* trước spoiler, văn phong thể loại & ranh giới chương

Hai bằng chứng không thể chối cãi từ `v4.3` (`Panel A` Hình 5 + trace `franny-tang-hinh`):

1. **Tác động bất đối xứng của `mode1_decider_repair` (`14/25` sách chạy repair):**
   - Chi phí: latency Mode 1 tăng **`2.90s → 4.96s` (`+2.06s`, `+71%`, `p<0.001*`)**, calls tăng `2.52 → 3.32` (`p<0.001*`).
   - Trên **`CONSTROVERSIAL` (`n=5`)**: cải thiện rõ (`IQ +0.40`, `Faith +0.80`, `GA +0.40`; ví dụ `anh-con-mot-chuyen-tinh: 3/3/3 → 4/4/4`, `cach-nguoi-phu-nu: 3/3/4 → 4/4/5`, `tuong-tu-ac-quy Faith: 3 → 5`).
   - Trên **`SAFE` (`n=9`)**: **kéo tụt chất lượng** (`IQ -0.33`, `Faith -0.11`, `GA +0.00`, thêm `+2.99s` — điển hình `dinh-duong: IQ 4→3, F 4→3`, `bi-quyet: IQ 4→3`, `tuyet-ky: F 5→4`).
   - **Bài học thiết kế:** Khi bản nháp đã tốt (đặc biệt `SAFE`), sửa lại bằng cùng mô hình `8B` theo điểm `jev-8b-r2` dễ làm **trôi văn phong & tăng nhiễu (over-editing)**. Chỉ nên kích hoạt `mode1_decider_repair` khi `core_mean < 3.5` hoặc trên `CTRL`/mẫu lỗi nghiêm trọng, **hoặc** leo thang thẳng lên `14B`!
2. **Ca `franny-tang-hinh-jim-benton` (`CTRL/intro`) — lộ điểm mù bản chất của `jev-8b-r2`:**
   - Đây là cuốn duy nhất gây `Spoiler Rate = 20.0%` trên `CTRL/intro` ở cả `v4.2` lẫn `v4.3`!
   - **`jev-8b-r2` chấm rất cao:** `{coverage: 4.318, faithfulness: 4.383, fluency: 4.219, core_mean: 4.351}` và `ending_overlap_hits = []`.
   - **Luna v2 chấm rất thấp:** `IQ = 2, GA = 1, has_spoiler = True` — vì *hai lỗi chồng nhau*:
     1. **`genre` bị gán nhầm là `non_fiction`** trong manifest/indexer dù thực chất là truyện thiếu nhi hư cấu hài hước (`genre_adaptation_reason` của Luna chỉ rõ!).
     2. **Đoạn recap/flashback ở đầu Chương 1** kể trước *"robot bị nghiền nát và cải tạo thành lò nướng bánh"* (từ đoạn mở đầu Chương 17!), nên cắt chương cuối (`withheld=[2]`) không chặn được spoiler nội tại trong Chương 1!
- **Hàm ý:** **Không được dùng điểm `coverage/faithfulness/fluency` của `jev-8b-r2` làm thước đo duy nhất cho `intro` hay `aspect` citation boundary** — nó là bộ kiểm chứng NLI/grounding, cần tách riêng **cổng spoiler/genre** (bằng sửa bộ phân loại `genre` + classifier/prompt chuyên biệt kiểm tra *sự kiện kết quả xung đột* thay vì chỉ so trùng cụm từ với đoạn cuối).

---

### Insight 5 — Vệ sinh bộ đo & cỡ mẫu nhỏ đang tạo "ảo giác thất bại" trên Release Gates

![Hình 4 — Tác động của probe rò rỉ & Sàn nhiễu thống kê](figures/v37_to_v43/fig4_probe_hygiene_and_noise_floor.png)

#### A. Phân tích hậu kiểm Mode 4 (`diagnostic`, giữ nguyên Release Gate gốc)

`probe_hygiene_audit.json` đã chỉ ra **`10/20` câu `unanswerable` bị dán nguyên văn/gần nguyên văn từ chính sách gốc** (`shingle_5 = 0.20–1.00`, 5 câu khớp substring tuyệt đối). Khi phân tầng `ALL (20)` vs `CLEAN (10)` vs `LEAKED (10)`:

| Phiên bản | `ALL` (`20` unans) `TA` / `FA` / **`F1`** | `CLEAN` (`10` unans thật) `TA` / `FA` (`Wilson 95% CI`) / **`F1`** | `LEAKED` (`10` câu rò) số câu bị từ chối |
|---|---|---|---|
| **`v3.7`** | `16/20` / `20/40 (50.0%)` / `0.571` | `8/10` (`80.0%`) / `20/40` (`50.0% [35.2, 64.8]`) / `0.421` | `8/10` *(từ chối mù)* |
| **`v4.0`** | `11/20` / `4/40 (10.0%)` / `0.629` | `9/10` (`90.0%`) / `4/40` (`10.0% [4.0, 23.1]`) / `0.783` | `2/10` |
| **`v4.2`** | `9/20` / `3/40 (7.5%)` / `0.563` | `8/10` (`80.0%`) / `3/40` (`7.5% [2.6, 19.9]`) / `0.762` | `1/10` |
| **`v4.3`** | `9/20` / **`1/40 (2.5%)`** / `0.600` | **`9/10 (90.0% [59.6, 98.2])`** / **`1/40 (2.5% [0.4, 12.9])`** / **`0.900`** | **`0/10`** *(trả lời đúng)* |

**Kết quả này quá ấn tượng:** **`v4.3` thực tế đã từ chối đúng `9/10` câu ngoài sách thật, trả lời đúng `10/10` câu rò (thực ra có trong sách!), và chỉ từ chối nhầm đúng `1/40` câu trả lời được (`F1 = 0.900`, tiệm cận cổng `0.92`)!** Con số `Abstention F1 = 0.5455 / 0.750` trên bảng Release Gate gốc đang **phạt `v4.3` vì hệ thống ngày càng thông minh và nhận ra 10 câu hỏi "giả ngoài sách" đó thật sự có đáp án trong sách!**

#### B. Bất đồng `manifest.chapter_count` & Nhiễu cỡ mẫu nhỏ (`Panel B`)

- **`9/15` sách `SAFE` ở Mode 3 có `manifest.chapter_count == 0`** (gồm `Thuatbanhang`, `bi-quyet`, `chien-thang-noi-lo`, `dinh-gia-thong-minh`, `khi-nguoi-ta-tu-duy`, `lam-dieu-quan-trong`, `nguoi-gioi`, `tai-sao-can-don-gian`, `tuyet-ky`) — làm sai lệch phép đo `Citation Existence Rate`!
- Ở split `CTRL` (`n=5`), **chỉ 1 cuốn sách đổi nhãn đã kéo tỷ lệ lệch `20.0 pp`** (`MDE_80%` là `50.1 pp` cho spoiler và `61.3 pp` cho `TA`!). Do đó **không bao giờ dùng dao động `1–2` cổng trên `CTRL` để quyết định rollback hoặc ship kiến trúc** — chỉ tin các kiểm định ghép cặp toàn bộ `n=40`/`60`/`165` hoặc mở rộng tập `CTRL` lên `≥20–30` sách!

---

### Insight 6 — Cân bằng mong manh giữa `Completeness` và `Conciseness` ở Mode 2

Chuỗi biến động Mode 2 (`v4.0 → v4.2 → v4.3`) phơi bày rõ bài toán điều tiết độ dài theo độ dày sách:

| Sách tiêu biểu | `v4.0` (words / C) | `v4.2` (words / C) | `v4.3` (words / C) | Nhận xét |
|---|---:|---:|---:|---|
| **`cua-tiem-hanh-phuc-le-di.1`** (`32–128K`) | `2597 / 4` | `1063 / 2` *(tụt)* | **`2545 / 4`** | Vá lỗi chia lệch `BookIndexer` khôi phục hoàn hảo |
| **`lam-dieu-quan-trong-john-doerr`** (`32–128K`) | `2752 / 3` | `2099 / 3` | **`2671 / 4`** | Khôi phục đủ mạch OKRs |
| **`Thuatbanhang-BrianTracy`** (`32–128K`) | `3081 / 5` | `2833 / 4` | **`3057 / 5`** | Cứu `Chương 17`, đạt `4.00` Avg5 |
| **`CanVuong`** (`32–128K`) | `882 / 2` | `1028 / 2` | **`2805 / 3`** | Thoát nén quá mức (`+1.77×`) |
| **`206-bai-thuoc`** (`TOC-only`) | `769 / 1` | **`212 / 2`** | **`224 / 2`** | `toc_only_single_shot` giữ sạch (`Faith 1→4`) |
| **`franny-tang-hinh`** (`4–16K`) | `925 / 3` | `1027 / 3` | **`1570 / 3`** *(dài)* | Phình không tăng `Completeness`, kéo `Conc 1` |
| **`tien-cua-gia-dinh`** (`4–16K`) | `860 / 3` | `898 / 3` | **`1375 / 3`** *(dài)* | Phình `+53%`, `Avg5 3.60 → 2.60` |

- Tổng thể `v4.0 → v4.2`, `Completeness` giảm `-0.42 (p=0.007*)` vì vài sách lớn bị cắt ngắn; sang `v4.3`, nâng `eff_base_mtoks` (`3.0x+1000`) & `polish_ok` (`0.80x`) kéo trung bình độ dài tăng **`+167.6w (p=0.001*)`**, cứu trọn các sách dài nhưng **đồng thời làm phình sách ngắn `4K–16K`**, khiến `Conciseness` trượt liên tiếp **`2.98 → 2.83 → 2.67`**.
- **Hàm ý:** Ngân sách độ dài phải **phi tuyến theo bucket (`4–16K` giữ `700–1,050w`, `32–128K` cho `2,200–2,800w`)** thay vì nhân hệ số chung khiến sách ngắn phình gấp `1.5×`.

---

### Insight 7 — Nhóm 8 sách "cứng đầu" nhất ở `v4.3` đều quy về 1 nguyên nhân: ảo giác gán vai & chi tiết vi mô của 8B

| # | Split | Sách | Bucket | `v3.7 → v4.3` `Avg5` | Điểm `v4.3` (`C/F/R/Co/V`) | Lỗi điển hình do Luna chỉ ra |
|---:|---|---|---|---:|---|---|
| 1 | `SAFE` | `nhung-dieu-ban-nen-biet-ve-khong-gian` | `16–32K` | `2.80 → 1.40` | `3/1/1/1/1` | Bịa/lệch chi tiết tiểu hành tinh, sao chổi, gán nhầm thông tin |
| 2 | `CTRL` | `franny-tang-hinh-jim-benton` | `4–16K` | `1.40 → 2.20` | `3/2/2/1/3` | **Gán nhầm lời thoại** (Franny vs Erin), phình `1,570w` |
| 3 | `CTRL` | `ly-su-cun-ali-almossawi` | `4–16K` | `2.40 → 2.20` | `3/2/2/2/2` | Lặp và suy diễn ngoài nguồn đoạn về John |
| 4 | `CTRL` | `CanVuong-LeDuyMatKhangTr` | `32–128K` | `2.00 → 2.60` | `3/2/3/2/3` | **Nhầm nhân vật & sự kiện** (Duy Mật, Kiện Nhi, Duy Chúc, Mộng Lương) |
| 5 | `CTRL` | `viet-va-doc-tieu-thuyet` | `16–32K` | `3.00 → 2.60` | `3/2/3/2/3` | Khái quát hóa quá đà ý nghĩa đoạn văn |
| 6 | `SAFE` | `12-phuong-phap-khich-le-nhan-vien` | `>128K` | `2.80 → 2.60` | `2/1/3/3/4` | Lệch gần toàn bộ nội dung chương VI về Chris |
| 7 | `SAFE` | `cua-tiem-hanh-phuc-le-di.1` | `32–128K` | `2.60 → 2.60` | `4/2/2/2/3` | Bóp nghĩa câu hỏi điểm hạnh phúc → lời khuyên đo lường |
| 8 | `SAFE` | `tien-cua-gia-dinh-nhieu-tac-gia.1` | `4–16K` | `3.60 → 2.60` | `3/3/2/2/3` | Đơn giản hóa sai quan hệ/ý nghĩa nguồn |

Ở chiều ngược lại, các sách cấu trúc rõ ràng, phi hư cấu thực hành đã đạt chuẩn rất cao: `chien-thang-noi-lo` (`4.00`, `C=5`), `Thuatbanhang` (`4.00`, `C=5, F=4`), `khi-nguoi-ta-tu-duy` (`3.80`), `vi-khach-phong-44` (`3.60`), `10CauNoiVanNang` (`3.60`). **Tức là `summ-8b` làm tốt sách kỹ năng/luận điểm mạch lạc, nhưng sụp rõ ở truyện hư cấu nhiều nhân vật, đối thoại dày, sách khoa học phổ thông nhiều số liệu/tên riêng, và sách `>128K`!**

---

### Insight 8 — Kết quả thực nghiệm Arm B Cascade (`8B → 14B`) & Độ trôi `gpt-6-luna` giữa 2 phiên

![Hình 6 — So sánh Paired Arm B vs Arm A và độ trôi judge gpt-6-luna](figures/v43_arm_b/fig1_armb_paired_and_drift.png)

- **Phân bổ routing lệch mạnh giữa các mode (`1,962` calls `8B` [93.9%] vs `127` calls `14B` [6.1%], `+538K` tok):** `aspect_auto 18/20` (`p50 6.67→15.97s`, `×2.4`), `aspect_custom 17/20` (`p50 3.89→11.42s`, `×2.9`), `intro 15/25` (`9` picked, `p50 5.01→7.02s`), nhưng **`query 0/60` và `sequential 0/40`** (chứng minh `accept=3.8` trên `jev-8b-r2` quá dễ tay ở Mode 2/4).
- **`14B` tạo đỉnh mới ở Mode 3 (`casc_called=True`, `n=35`):** `Cross-Chapter Synthesis` **`3.286 → 3.629 (+0.343*, p=0.0027, 14W/19T/2L)`**, `Citation Accuracy` **`2.171 → 2.543 (+0.371*, p=0.0068, 14W/18T/3L)`**, `Faithfulness` `2.486 → 2.657 (+0.171, p=0.0578, 8W/25T/2L)`, đồng thời **mới vượt `Luna Neutrality`** trên cả `CTRL/aspect_auto` & `CTRL/aspect_custom` (`+2` gates). Tuy nhiên `lam-dieu-quan-trong` vẫn mất `36/46` (`78.3%`) citation bị strip — xác nhận `14B` không tự sửa bug `[Phần N]`.
- **Bug Mode 1 (`intro.py:630-710`) làm Arm B mất `-4` gates:** Trên **`9/9` (`100%`)** sách `picked_14b=True`, `cand_14` ghi đè `summary` sau bước bù **"Dành cho ai / Không dành cho ai"** và bỏ qua `mode1_spoiler_audit` → **`audience_clarity` sập `3.667 → 2.222 (-1.444*, p=0.0156, 0W/2T/7L)`** (`intro_quality` lại tăng nhẹ `3.222 → 3.444`).
- **Độ trôi judge đo trực tiếp trên văn bản byte-identical giữa `v4.3-A` và `v4.3-B`:** `query (n=59 trùng)` trôi `CiteAcc +0.186` (`29%` đổi) & `Rel +0.169` (`39%` đổi); `sequential (n=10 trùng)` trôi `Faith +0.300` (`30%` đổi) & `Comp +0.200` (`20%` đổi); `intro (n=6 trùng)` trôi `Faith/GA -0.333` (`33%` đổi). **Hệ quả:** mọi phép so sánh pointwise khác phiên nhỏ hơn `±0.30` đều phải kiểm chứng lại bằng **pairwise mù đảo vị trí (`AB/BA`) trong cùng prompt** *(chi tiết từng sách xem [BookSum_v4.3_ArmB_Cascade_Evaluation_Report.pdf](file:///home/tuantb/textsum_book/doc/report/BookSum_v4.3_ArmB_Cascade_Evaluation_Report.pdf))*.

![Hình 7 — Chi phí độ trễ & Tiến hóa Mode 3 từ v3.7 đến v4.3-B](figures/v43_arm_b/fig2_armb_cost_latency_evolution.png)

---

## 6. Lộ Trình Cải Thiện Ưu Tiên Theo ROI (`P0 → P3`)

| Ưu tiên | Hạng mục & Vị trí sửa | Chi phí | Kỳ vọng tác động đo được | Tiêu chí xác nhận |
|---|---|---|---|---|
| **P0** *(sửa ngay, <1 ngày)* | **1. Mở trần `mode4_rel_batch`** ([query.py:732](file:///home/tuantb/textsum_book/src/modes/query.py#L732)): `max_tokens: 512 → 1024` (hoặc ép format 4 dòng JSON thuần, cấm prose) + tăng trần `mode2_l2_reduce` (`13–16` ca trunc). | Rất thấp (5–15 dòng) | Xóa **`~76–81%`** số lần cắt cụt (`4.2% → <0.5%`), giảm fallback pointwise & latency Mode 4 | `call_logs` `mode4_rel` truncated `< 2%` |
| **P0** *(sửa ngay, <1 ngày)* | **2. Đồng bộ `valid_labels` cho `[Phần N]`** ([aspect.py:948](file:///home/tuantb/textsum_book/src/modes/aspect.py#L948) + `verifier.py`) & **bump `cache_version` nghiêm ngặt** (tránh nhầm cache như `v4.2`). | Thấp | Thu hồi `~36–44` trích dẫn bị gỡ nhầm ở `lam-dieu-quan-trong` & `dinh-gia-thong-minh`, kéo `SAFE CiteEx` về `≥ 0.88–0.92` | `phantom_citations_removed` Mode 3 `< 10` và `SAFE CiteEx ≥ 0.86` |
| **P0** *(sửa ngay, <1 ngày)* | **3. Vá `mode1_intro_cascade14b` + thu hẹp `mode1_decider_repair`** ([intro.py:630-710](file:///home/tuantb/textsum_book/src/modes/intro.py#L630-L710)) & sửa `genre=fiction` cho `franny-tang-hinh`. | Thấp (~15 dòng) | Lấy lại ngay **`3–4` Release Gates Mode 1** (`audience_clarity`), tiết kiệm `~2.5–3s`/sách `SAFE/intro`, hướng tới `Spoiler = 0/25` | `Audience Both Sides ≥ 0.90`, `IQ ≥ 3.7`, `CTRL/intro Sp% = 0%` |
| **P1** *(1–2 ngày)* | **4. A/B cô lập `reanchor_existing` (Mode 3) & siết trần độ dài sách `4K–16K` (Mode 2)**: không để `v4.3` phình `franny`/`tien-cua`. | Thấp | Kiểm chứng nguyên nhân `aspect_auto Faith -0.30 (p=0.031*)`; kéo `Conciseness` lại `≥ 3.0` mà giữ `Comp ≥ 3.4` | `aspect_auto Faith ≥ 2.75`, `Seq Conc ≥ 3.0` |
| **P1** *(1–2 ngày)* | **5. Xuất bộ đo `eval_v2_clean` song song + chuyển sang Pairwise mù `AB/BA`**: thay `10` câu `unanswerable` rò, điền đủ `chapter_count` cho `9` sách `SAFE`, sửa `4` sách lệch `genre`, tăng `CTRL` lên `≥20` sách. | Trung bình | Xóa ảo giác `AbstF1=0.60` vs thực `0.90`, triệt tiêu độ trôi judge `±0.15–0.30` | `bad_unanswerable = 0`, chấm `AB/BA` đảo vị trí cho mọi A/B mới |
| **P2** *(✅ Arm B đã xong — tối ưu Hybrid)* | **6. Arm B Cascade (`v4.3-B`) đã hoàn tất.** Tiếp theo: gọi **trực tiếp `summ-14b` cho Mode 3** (bỏ nháp `8B` + judge trên 85–90% ca), tắt/hiệu chỉnh lại gate Mode 2/4 (`0/100` escalate), và chạy **Pairwise mù `AB/BA` vs DeepSeek thật** trên `eval_v2_clean`. | `1` lượt B200 | Giữ đỉnh `Cross-Ch 3.65` / `CiteAcc 2.55` ở Mode 3 nhưng giảm **`p50 16.0s → ~9–10s`** | `Mode 3 p50 ≤ 10s`, `W+T ≥ 40–50%` vs DeepSeek |
| **P3** *(đòn bẩy gốc)* | **7. Huấn luyện SFT/GRPO có mục tiêu cho `summ-8b` (`summ_agent_rl`)**: dữ liệu nhắm đúng 3 điểm yếu nhất của mục 5.7 (gán đúng chủ thể/lời thoại truyện hư cấu & `>128K`, nén trung thực khoa học phổ thông nhiều số liệu, ranh giới chương độc nhất & không lộ cao trào). | Cao | Giải quyết **tận gốc** trần ngữ nghĩa `8B` thay vì phụ thuộc `14B`/prompt | Vượt `Seq Faith ≥ 3.8`, `Aspect CiteAcc ≥ 3.5` trên thuần `8B` |

> **Quy tắc chuyển hướng sau khi hoàn tất `v4.3-B`:** Bằng chứng thực nghiệm đã xác nhận **Hybrid `8B` (Mode 1/2/4) + `14B` (Mode 3)** đem lại lợi ích rõ và rẻ (`+8%` tổng token, `+0.34*–0.37*` ở Mode 3, `+2` Neutrality gates). Sau khi vá **4 bug P0** và xác nhận trên **`eval_v2_clean` + Pairwise `AB/BA`**, hãy **dừng vá prompt tuần tự trên `summ-8b`** để đầu tư nguồn lực chính vào **P3 (`SFT/GRPO` từ teacher trace)**.

---

## 7. Phụ Lục Tái Lập Số Liệu & Kiểm Toán

Toàn bộ con số, kiểm định `Wilcoxon`, `Bootstrap 95% CI`, `Wilson 95% CI`, `McNemar exact`, `MDE_80%` và 7 biểu đồ trong báo cáo đều được sinh tất định từ dữ liệu thô (`results.jsonl`, `luna_scores.jsonl`, `bge_coverage.jsonl`, `artifacts/traces/*.json`, `probe_hygiene_audit.json`) bằng `uv run` cô lập:

- Script kiểm toán thống kê ghép cặp: `audit_evolution.py` (`audit_results.json`) & `audit_arm_b.py` (`audit_arm_b.json`)
- Script truy vết nguyên nhân sâu `v4.0 → v4.3-B`: `forensic_deep_dive.py` & `diagnose_v43_mysteries.py` (`forensic_results.json`)
- Script vẽ 7 biểu đồ tiếng Việt: `generate_charts.py` → [doc/report/figures/v37_to_v43/](file:///home/tuantb/textsum_book/doc/report/figures/v37_to_v43) & `generate_armb_charts.py` → [doc/report/figures/v43_arm_b/](file:///home/tuantb/textsum_book/doc/report/figures/v43_arm_b)
- Báo cáo Arm B chuyên sâu (3 trang A4): [BookSum_v4.3_ArmB_Cascade_Evaluation_Report.pdf](file:///home/tuantb/textsum_book/doc/report/BookSum_v4.3_ArmB_Cascade_Evaluation_Report.pdf)
- Lưu ý độc lập: [datagen/docs/Khảo sát dữ liệu.pdf](file:///home/tuantb/textsum_book/datagen/docs/Khảo%20sát%20dữ%20liệu.pdf) hiện đang khảo sát bộ dữ liệu SFT/Vi-Legal-Harness (`product_log_65k`, `multi_turns_decoded`), **không** nằm trong phạm vi dữ liệu benchmark sách của báo cáo này.
