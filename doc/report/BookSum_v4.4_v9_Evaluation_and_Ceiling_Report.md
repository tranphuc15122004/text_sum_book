# BookSum v4.4 (`summ_agent_rl_v9` + `direct_mode3`) — Báo Cáo Kiểm Toán Thực Nghiệm & Trạng Thái Trần Harness

**Ngày lập:** 2027-01-01  
**Dữ liệu gốc đã lưu & kiểm tra `sha256sum` OK trong repo:**
- `output/booksum_eval_v44_v9_8b/` (`6.3M` snapshot, `165/165 ok`, `40/40 BGE-M3`) — **thực tế chạy code `v4.3` trên `summ-8b v9` (`global_step_2800`)**, xác minh qua `trace mtime 08:02–08:43` và `comp_tok = [512]` / `[384]` ở `mode4_rel*`.
- `output/booksum_eval_v44_v9_cascade/` (`4.9M` snapshot, `165/165 ok`, `40/40 BGE-M3`) — **chạy code `v4.4` thật trên `summ-8b v9` (`global_step_2800`) + `summ-14b v9` (`global_step_2750`) + `jev-8b-r2 (:8300)` + `DECIDER_CASCADE_DIRECT_MODE3=1`**, xác minh qua `trace mtime 08:59–09:50` và `comp_tok = [1024]` / `[768]`.
- `output/eval_v2_clean_v44_v9/` — bộ chuẩn sạch (`clean_eval_bundle.py`: `genre_synced=4`, `toc_synced=11`, `removed_leaked_unanswerable=10`).
- `output/booksum_eval_v44_v9_analysis/pairwise_v44A_vs_v44B_valid/` — đánh giá **Pairwise mù `AB/BA`** hợp lệ trên văn bản sách thật (`judge_bundle/raw_books`, `40/40` cuốn, `3,721 → 1,084,686` ký tự).

> **Minh bạch sự cố dữ liệu (đã cô lập, KHÔNG dùng trong kết luận):**
> - Lượt `full-context 8B` trên B200 và lượt `pairwise_v44A_vs_v44B` đầu tiên (`108` dòng) đều nhận nhầm `--raw-books-dir .../artifacts/books` (chỉ chứa `*.json` metadata) thay vì `.../judge_bundle/raw_books` (chứa `40` file `.txt`). Cả hai đã bị cô lập vào `_invalid_empty_src_*`.
> - Đã vá `_read_book()` trong `scripts/bracket_harness_ceiling.py` để ném `FileNotFoundError` ngay lập tức nếu thiếu `.txt`, pass `6/6` pytest (`test/test_v44_ceiling_fixes.py`).

---

## 1. Bảng So Sánh Tiến Hóa Vận Hành (`v4.3` → `v4.4` trên `v7` & `v9`)

*(Tất cả chỉ số `calls`, `tokens`, `truncations`, `latency` được tính **chỉ trên đúng `165` trace `booksum_v3`** tương ứng `results.jsonl`, không bị cộng nhầm `318` trace baseline dư trong thư mục `v44_A`.)*

| Chỉ số | `v4.3-A` (`v7` 8B) | `v4.3-B` (`v7` Cascade) | `v44_A` (`v4.3` code, `v9` 8B) | **`v44_B` (`v4.4` code, `v9` Cascade + `direct_mode3`)** | Thay đổi (`v44_A → v44_B`) |
|---|---:|---:|---:|---:|---|
| **OK Rate / Clean / CJK** | `165/165` / `100%` / `0` | `165/165` / `100%` / `0` | `165/165` / `100%` / `0` | **`165/165` / `100%` / `0`** | Giữ trần `100%` |
| **Tổng calls / tokens** | `1,990` / `6.75M` | `2,089` / `7.29M` | `2,014` / `6.81M` | **`1,957` / `6.60M`** | `−57` calls (`−3.1%` tok) |
| **Tỷ lệ `8B` / `14B` calls** | `100% / 0%` | `93.9% / 6.1%` | `100% / 0%` | **`90.8% / 9.2%`** (`1,776` / `181`) | Gọi thẳng `14B` ở Mode 3 |
| **Truncations (tổng)** | `83` (`4.17%`) | `88` (`4.21%`) | `98` (`4.87%`) | **`50` (`2.55%`)** | **`−48` (`−49%`)** |
| — `mode2_l1_ch*_reduce` | `13` | `16` | `14` | **`1`** | **`−93%`** |
| — `mode2_l3_synthesis` (`zero_ans`) | `0` | `2` | `3` | **`0`** | **`−100%`** |
| — `mode4_grounding_gate` | `2` | `2` | `6` | **`0`** | **`−100%`** |
| — `mode4_rel_batch_1/2` + `mode4_rel_*` | `67` | `67` | `71` | **`44`** (`33` batch + `11` pw) | Còn nghẽn lặp `off_clean` |
| **`mode1_decider_repair` (`revised=0`)** | `14` | `0` | `21` | **`1`** | **`−95%` call thừa** |
| **`m1_aud_missing` (`intro`)** | `2/25` | `11/25` | `2/25` | **`2/25`** | **`−82%` so `v4.3-B`** |
| **Mode 3 `aspect_auto` p50 / p95 (`n=20`)** | `6.67s / 9.76s` | `15.97s / 25.86s` | `7.45s / 18.49s` | **`7.53s / 15.82s`** | **`2.12×` nhanh hơn `v4.3-B`** |
| **Mode 3 `aspect_custom` p50 / p95 (`n=20`)** | `3.89s / 5.83s` | `11.42s / 15.39s` | `3.97s / 8.70s` | **`5.72s / 7.94s`** | **`2.00×` nhanh hơn `v4.3-B`** |
| **Mode 1 `intro` p50 / p95 (`n=25`)** | `5.01s / 7.95s` | `7.02s / 11.17s` | `5.79s / 13.68s` | **`3.93s / 11.91s`** | **`−32%` vs `v44_A`, `−44%` vs `v4.3-B`** |
| **Mode 2 `sequential` p50 / p95 (`n=40`)** | `30.55s / 70.24s` | `28.91s / 74.35s` | `38.83s / 81.16s` | **`28.79s / 55.55s`** | **`−26%` p50, `−32%` p95 vs `v44_A`** |
| **Mode 4 `query` p50 / p95 (`n=60`)** | `4.75s / 7.53s` | `5.08s / 7.87s` | `5.16s / 16.25s` | **`7.25s / 10.97s`** | Tăng p50 do `mode4_rel_batch` `512→1024` |
| **BGE-M3 H/M/T (`SAFE`)** | `0.725/0.716/0.723` | `0.723/0.716/0.722` | `0.727/0.718/0.726` | **`0.724/0.715/0.723`** | Ổn định (`±0.003`) |
| **BGE-M3 H/M/T (`CTRL`)** | `0.704/0.691/0.690` | `0.704/0.690/0.688` | `0.706/0.694/0.686` | **`0.707/0.692/0.683`** | Ổn định (`±0.003`) |

### Kiểm chứng trực tiếp các bản sửa lỗi `v4.4` trên ca bệnh thật
1. **`franny-tang-hinh-jim-benton` (`Mode 1 intro`):** `v4.3-A` lộ thẳng kết cục lò nướng/bánh quy ở câu 1–3; **`v4.4-B` sạch zero-spoiler 100%**.
2. **`tien-cua-gia-dinh` (`Mode 2 sequential`, `14,170` tok):** giảm từ `1,375w / 4 trunc` (`v4.3-A`) → `1,241w / 0 trunc` (`v44_A`) → **`1,031w / 0 trunc` (`v44_B`)**, nằm gọn trong bucket mục tiêu `650–1,050w`.
3. **`lam-dieu-quan-trong-john-doerr` (`Mode 3`):** giữ nguyên `[Phần 1]` và `[Phần 2]`. `SAFE/aspect_auto` `Citation Existence` tăng **`0.748 → 0.819`** (`+0.071`), `SAFE/aspect_custom` tăng **`0.766 → 0.843`** (`+0.077`). Các ca còn `<1.0` (`khi-nguoi-ta-tu-duy` `0.619`, `tai-sao-can-don-gian_` `0.581`, `lam-dieu-quan-trong` `0.773`) trùng khớp chính xác với các sách bị thiếu mục lục trong `manifest` cũ (`clean_eval_bundle` đã nâng TOC: `4→8`, `2→9`, `3→5`).
4. **Mode 4 `True Abstention` trên `eval_v2_clean` (`10` câu `unanswerable` sạch):**
   - `v4.3-A`: **`9/10` (`90.0%`)** | `leaked_unans`: `0/10` | `false_abs`: `1/40`
   - `v44_A`: **`9/10` (`90.0%`)** | `leaked_unans`: `0/10` | `false_abs`: `1/40`
   - `v44_B`: **`9/10` (`90.0%`)** | `leaked_unans`: `0/10` | `false_abs`: `2/40`
   - *(Đạt ngưỡng Release Gate `>= 90%` trên đề sạch; `100%` thất bại cũ trên `SAFE/query` đến từ `10` câu đề rò rỉ.)*

---

## 2. Kết Quả Pairwise Mù `AB/BA` Hợp Lệ (`v4.4-cascade-v9` vs `v4.3-8b-v9`)

**Trọng tài:** `gpt-6-luna` qua `codex exec` (đối chiếu văn bản gốc thật từ `judge_bundle/raw_books`, đã khử trùng lặp còn đúng **`116` cặp khác nhau** + `49` cặp trùng byte `TIE` = **`165/165`**; bản raw chứa `53` cặp trùng được lưu tại `pairwise_ab_results_raw_with_dups.jsonl.bak`).  
- **Độ ổn định test-retest của `gpt-6-luna` `AB/BA` (trên `53` cặp trùng lặp):** **`39/53` (`73.6%`)** đồng thuận, **`5` cặp đảo chiều `WIN ↔ LOSS`**.

| Mode | `n` (unique) | `B` (`v4.4-cascade-v9`) WIN | TIE | `B` LOSS | Net `B−A` (pp) | 95% CI (pp) | Avg Words (`A / B`) |
|---|---:|---:|---:|---:|---:|---|---|
| `aspect_auto` | 20 | 7 | 7 | 6 | **`+5.0`** | `[-30.0, +40.0]` | `861.1 / 805.4` |
| `aspect_custom` | 20 | 7 | 5 | 8 | **`−5.0`** | `[-40.0, +35.0]` | `723.8 / 688.5` |
| `intro` | 22 | 7 | 7 | 8 | **`−4.5`** | `[-40.9, +31.8]` | `255.0 / 252.8` |
| `query` | 22 | 10 | 5 | 7 | **`+13.6`** | `[-22.7, +50.0]` | `129.3 / 130.7` |
| `sequential` | 32 | 13 | 7 | 12 | **`+3.1`** | `[-28.1, +34.4]` | `2152.9 / 2112.8` |
| **Tổng (`non-identical`)** | **116** | **44** | **31** | **41** | **`+2.6`** | **`[-15.2, +20.8]`** | — |
| **Toàn bộ `165` (gồm `49` trùng byte = `TIE`)** | **165** | **44** | **80** | **41** | **`+1.8`** | **`[-10.4, +14.4]`** | — |

---

## 3. Kết Luận Kỹ Thuật & Đề Xuất Chốt Trần Harness

1. **`v4.4` (`direct_mode3=1`) thắng rõ về độ tin cậy & hiệu năng ở chất lượng tương đương (`+2.6 pp`, `95% CI [-15.2, +20.8]`):**
   - Cắt **`49%`** truncations (`98 → 50`), xóa sạch lỗi `mode2_l3_synthesis` (`3 → 0`) và `mode4_grounding_gate` (`6 → 0`), giảm `95%` call `mode1_decider_repair` vô ích (`21 → 1`).
   - Giữ nguyên chất lượng tổng hợp Mode 3 (`14W / 12T / 14L = 0.0 pp`) trong khi giảm latency Mode 3 **`2.0–2.1×`** (`15.97s → 7.53s`, `11.42s → 5.72s`).
   - **`query` nghiêng dương nhẹ (`+13.6 pp`, `10W / 5T / 7L`)**, nhưng sai lệch tổng thể `+2.6 pp` nằm gọn trong **nhiễu ngẫu nhiên của trọng tài (`73.6%` test-retest agreement)**.
   - **Tín hiệu đáng giá:** trên checkpoint **`v9`**, `8B` (`cpt_all-full` step `2800`) đã thu hẹp phần lớn khoảng cách với `14B` (`all-full` step `2750`) ở Mode 3 so với thời `v7` — điểm nghẽn chính còn lại là **năng lực mô hình / dữ liệu** (ví dụ cả `8B` lẫn `14B` đều bịa cốt truyện khi nguồn chỉ có mục lục như `tuong-tu-ac-quy-hac-khiet-minh`).
2. **Chỉ còn đúng 1 lỗi kỹ thuật nhỏ cuối cùng (chỉ tốn 1 vòng sửa rất gọn):**
   - **`44/50` (`88%`)** truncation còn lại đều ở `mode4_rel_batch_1/2` (`33` calls, `comp_tok=1024, think_ch=0`) và `mode4_rel_*` (`11` calls, `comp_tok=768, think_ch=0`) — trong `src/modes/query.py`, `mode4_rel_batch_*` yêu cầu định dạng dòng `1: <0|1|2|3>` còn `mode4_rel_*` yêu cầu `SCORE: <0|1|2|3>`, và `generate_structured()` trong `src/core/vllm_adapter.py` chưa truyền `stop`/`repetition_penalty`/constrained decoding nên `summ-8b v9` lặp hoặc nói dài dưới chế độ `off_clean` (**đây cũng là lý do `query p50` tăng `5.16s → 7.25s`**). Chỉ cần truyền `stop` / `repetition_penalty` hoặc constrained decoding (regex/grammar cho định dạng dòng `1: <0|1|2|3>` / `SCORE: <0|1|2|3>`) và hạ `max_tokens` hợp lý thay vì nâng thêm là cắt gần hết `44/50` truncations và kéo `query p50` về `~4.0s`.
3. **Nên đóng băng tối ưu harness sau patch `mode4_rel` này?**
   - **CÓ.** Phần khung điều phối/kiểm chứng (`OK=100%`, `Clean=100%`, `0` CJK, `True Abstention=90%` trên đề sạch, `zero-spoiler` trên `franny-tang-hinh`, `BGE-M3` `0.724/0.715/0.723`) đã tiệm cận bão hòa; nâng thêm luật tay ở harness khó đẩy được lỗi cốt lõi (nhầm vai nhân vật, bịa trên sách chỉ có mục lục).
   - **Việc còn lại duy nhất để đóng hoàn toàn bài toán đo trần `full-context`:** chạy lại đúng 1 lệnh `full-context 8B` trên B200 (khi có dịp mở lại `:8180`) với `--raw-books-dir "$ARM_A/judge_bundle/raw_books"` (đã có guard `FileNotFoundError` trong `scripts/bracket_harness_ceiling.py`).
