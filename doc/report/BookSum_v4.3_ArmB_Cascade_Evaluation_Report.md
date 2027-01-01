# Báo Cáo Đánh Giá BookSum v4.3 — Nhánh Arm B (Decider-Gated Cascade `8B + jev-8b-r2 → 14B`) vs Arm A (`8B` thuần)

**Ngày hoàn tất:** 2026-12-30  
**Dữ liệu đối chứng (byte-identical 100%):** `40` sách (`30 SAFE + 10 CONSTROVERSIAL`), `165` runs, `165/165` điểm **Luna Judge v2 (`gpt-6-luna`, `fulltext_max_tokens=65536`)** cho cả hai nhánh:
- **Arm A (`8B` thuần):** [output/booksum_eval_v43_8b](file:///home/tuantb/textsum_book/output/booksum_eval_v43_8b/summary_report.md) (`decider=:8305`, `synth=null`, `cache_ver=v4.3`)
- **Arm B (Decider-Gated Cascade):** [output/booksum_eval_v43_cascade](file:///home/tuantb/textsum_book/output/booksum_eval_v43_cascade/summary_report.md) (`summ-8b :8180`, `summ-14b :8114`, `decider=:8305`, `accept=3.8`, `cache_ver=v4.3-hybrid`)
- **Kiểm định thống kê:** Wilcoxon signed-rank 2 phía, 10,000 paired bootstrap 95% CI, McNemar exact (`audit_arm_b.py` / `audit_arm_b.json`).

---

## 1. Kết luận điều hành (Executive Verdict)

> **Tín hiệu kỹ thuật rất rõ ràng: `summ-14b` tạo bước nhảy thực sự ở Mode 3 (`aspect_auto` & `aspect_custom`), nhưng Arm B hiện chưa vượt Release Gates tổng (`44/86` vs `46/86`) do 1 bug code xác định ở Mode 1 (`intro`) làm mất `-4` gate — đủ triệt tiêu toàn bộ `+2` gate mới thắng ở Mode 3.**

| Chỉ số cốt lõi | Arm A (`8B` thuần) | Arm B (`Cascade 8B→14B`) | Chênh lệch | Nhận định |
|---|---:|---:|---:|---|
| **OK Rate / Clean** | `165/165` (`100%`) | `165/165` (`100%`) | `0` | Ổn định tuyệt đối |
| **Release Gates PASS/86** | **`46/86`** | `44/86` | **`-2`** | Mode 3 **`+2`** (`Luna Neutrality`), Mode 1 **`-4`** (bug `audience`) |
| **Tổng calls / `summ-14b` share** | `1,990` / `0%` | `2,089` / **`127 (6.1%)`** | `+99` | Đúng mục tiêu routing ~94/6 |
| **Tổng tokens / `summ-14b` share** | `6,752,830` / `0%` | `7,291,178` / **`569,159 (7.8%)`** | `+538,348 (+8.0%)` | Chi phí compute tăng rất nhẹ |
| **Truncated (`length`)** | `83 (4.17%)` | `88 (4.21%)` | `+5` | `mode4_rel` vẫn giữ **`67`** (`76%` tổng trunc) |
| **Mode 3 (`casc=1`, `n=35`) `Cross-Chapter`** | `3.286` | **`3.629`** | **`+0.343* (p=0.0027)`** | Đỉnh cao nhất mọi phiên bản |
| **Mode 3 (`casc=1`, `n=35`) `Citation Acc`** | `2.171` | **`2.543`** | **`+0.371* (p=0.0068)`** | Đỉnh cao nhất mọi phiên bản |
| **Mode 1 (`pick 14B`, `n=9`) `Audience Clarity`** | `3.667` | **`2.222`** | **`-1.444* (p=0.0156)`** | Bug mất `Dành cho ai / Không dành cho ai` ở `9/9` ca |

---

## 2. Phân bổ leo thang `summ-8b` vs `summ-14b` & Chi phí độ trễ

| Mode | `8B` calls / tokens | `14B` calls / tokens | Số run escalate | `p50` Arm A → Arm B | `p95` Arm A → Arm B |
|---|---|---|---:|---:|---:|
| **`aspect_auto`** | `127` / `455,711` | **`61` / `265,303` (`36.8%` tok)** | **`18/20 (90%)`** | `6.67s → 15.97s` (**`×2.4`**) | `9.76s → 25.86s` |
| **`aspect_custom`** | `90` / `323,526` | **`51` / `202,078` (`38.4%` tok)** | **`17/20 (85%)`** | `3.89s → 11.42s` (**`×2.9`**) | `5.83s → 15.39s` |
| **`intro`** | `70` / `239,492` | `15` / `101,778` (`29.8%` tok) | `15/25 (60%)` (`9` picked) | `5.01s → 7.02s` (`×1.4`) | `7.95s → 11.17s` |
| **`query`** | `373` / `545,320` | **`0` / `0` (`0%`)** | **`0/60 (0%)`** | `4.75s → 5.09s` | `7.53s → 7.87s` |
| **`sequential`** | `1,302` / `5,157,970` | **`0` / `0` (`0%`)** | **`0/40 (0%)`** | `30.55s → 28.91s` | `70.24s → 74.35s` |
| **Tổng** | **`1,962 (93.9%)` / `6.72M`** | **`127 (6.1%)` / `0.57M`** | `50/165` runs | — | — |

**Nhận xét kiến trúc:** `112/127` (**`88.2%`**) tổng call `14B` dồn hết vào Mode 3 (`aspect_*`), trong khi **Mode 2 (`29/40` sách chạy `mode2_l3_synthesis`) và Mode 4 (`51/60` chạy `mode4_synthesis`) có `0` ca leo thang**. Điều này chứng minh ngưỡng `decider_cascade_accept=3.8` trên `jev-8b-r2` quá dễ tay ở Mode 2 và Mode 4.

---

## 3. Phân tích chất lượng Paired (`Arm A → Arm B`) & Bóc tách `14B` thực tế

![Paired Arm B vs Arm A và độ trôi judge](figures/v43_arm_b/fig1_armb_paired_and_drift.png)

### 3.1. Mode 3 (`aspect_auto` + `aspect_custom`) — Điểm sáng rõ nhất của `14B`
- **Toàn bộ `aspect_auto` (`n=20`):** `Citation Acc` `2.15 → 2.55 (+0.40*, p=0.0209)`, `Cross-Chapter` `3.30 → 3.65 (+0.35*, p=0.0348)`, `Faithfulness` `2.40 → 2.55 (+0.15, p=0.1797)`, `Aspect Cov` `3.15 → 3.10 (-0.05)`, `Theme Distinct` `2.60 → 2.60`.
- **Toàn bộ `aspect_custom` (`n=20`):** `Cross-Chapter` `3.25 → 3.60 (+0.35*, p=0.0081)`, `Aspect Cov` `2.95 → 3.15 (+0.20*, p=0.0455)`, `Faithfulness` `2.60 → 2.75 (+0.15, p=0.2568)`, `Citation Acc` `2.25 → 2.40 (+0.15, p=0.4054)`.
- **Khi gộp riêng `35` ca thực sự gọi `14B` (`casc_called=True`, `n=35`):**
  - `Citation Accuracy`: `2.171 → 2.543` (**`+0.371`**, 95% CI `[+0.143, +0.600]`, **`p=0.0068*`**, `14W / 18T / 3L`)
  - `Cross-Chapter Synthesis`: `3.286 → 3.629` (**`+0.343`**, 95% CI `[+0.143, +0.543]`, **`p=0.0027*`**, `14W / 19T / 2L`)
  - `Faithfulness`: `2.486 → 2.657` (`+0.171`, 95% CI `[+0.000, +0.343]`, `p=0.0578`, `8W / 25T / 2L`)
  - `Aspect Coverage`: `3.057 → 3.200` (`+0.143`, `p=0.1317`, `8W / 24T / 3L`)
- **Mới đạt Release Gate:** `CONSTROVERSIAL/aspect_auto` và `CONSTROVERSIAL/aspect_custom` **đều vượt `Luna Neutrality >= 4.0`** (`+2` gates).
- **Giới hạn `14B` không tự sửa được:** `phantom_citations_removed` vẫn cao (`aspect_auto: 34 → 25`, `aspect_custom: 18 → 21`; riêng `lam-dieu-quan-trong` chiếm **`36/46 = 78.3%`**), giữ `SAFE Citation Existence` ở `0.747 / 0.777` (Arm A: `0.756 / 0.776`) — xác nhận lỗi `[Phần N]` stripping là lỗi code xác định.

### 3.2. Mode 1 (`intro`, `n=25`) — Bug code làm sập `Audience Clarity`
- **`picked_14b=True` (`n=9`):**
  - **`audience_clarity`: `3.667 → 2.222 (-1.444*, p=0.0156, 0W / 2T / 7L)`**. Toàn bộ **`9/9` (`100%`)** sách chọn `14B` bị mất cả 2 dòng **"Dành cho ai:"** và **"Không dành cho ai:"** do `mode1_intro_cascade14b` trong [intro.py](file:///home/tuantb/textsum_book/src/modes/intro.py#L630-L710) ghi đè `summary = cand_14` **sau** bước tự bù audience và bỏ qua `mode1_spoiler_audit`.
  - Điểm sáng nhỏ: `intro_quality` tăng nhẹ `3.222 → 3.444 (+0.222, p=0.50, 2W / 7T / 0L)` (`Thuatbanhang: 3→4`, `bi-quyet: 3→4`), `faithfulness` & `genre_adaptation` đứng im `0.000`, `has_spoiler` giữ `1/9 → 1/9` (`franny-tang-hinh`).
- **`picked_14b=False` (`n=16`):** `has_spoiler` phát sinh `0/16 → 1/16` (`khi-nguoi-ta-tu-duy`, do drift/batching `8B`), `faithfulness` `4.062 → 3.688 (-0.375, p=0.0836)` (cùng chiều độ trôi judge `-0.333` ở 6 sách trùng text).

### 3.3. Mode 2 (`sequential`, `n=40`) & Mode 4 (`query`, `n=60`) — **KHÔNG được quy cho `14B`**
- Cả hai mode đều có **`0` call `14B`**.
- `BGE-M3` gần như bất biến (`head: 0.7194 → 0.7186`, `mid: 0.7095 → 0.7093`, `tail: 0.7145 → 0.7140`, `min: 0.6924 → 0.6919`).
- `query` Abstention (`ALL`): **giống hệt** Arm A (`TA=9/20`, `FA=1/40`, `F1=0.6000`).

---

## 4. Phát hiện phương pháp luận cực quan trọng: Độ trôi Judge `gpt-6-luna` giữa 2 phiên

Khi tách riêng các đầu ra **`clean_summary` giống hệt nhau 100% (byte-identical)** giữa Arm A và Arm B, ta đo trực tiếp **độ trôi thuần túy của thước đo `gpt-6-luna` pointwise**:

| Mode | Số mẫu trùng text | Metric đo trên mẫu trùng | Mean Δ (B − A) | Tỷ lệ đổi điểm |
|---|---:|---|---:|---:|
| **`query`** | **`59 / 60`** | `citation_accuracy_score` | **`+0.186`** | `17/59 (29%)` |
| **`query`** | **`59 / 60`** | `answer_relevance` | **`+0.169`** | `23/59 (39%)` |
| **`query`** | **`59 / 60`** | `faithfulness` | `+0.034` | `22/59 (37%)` |
| **`query`** | **`59 / 60`** | `noise_filtering` | `-0.068` | `13/59 (22%)` |
| **`sequential`** | `10 / 40` | `faithfulness` | **`+0.300`** | `3/10 (30%)` |
| **`sequential`** | `10 / 40` | `completeness` | **`+0.200`** | `2/10 (20%)` |
| **`intro`** | `6 / 25` | `faithfulness` / `genre_adaptation` | **`-0.333`** | `2/6 (33%)` |

> **Cảnh báo:** Nếu chỉ nhìn p-value ngây thơ, `sequential.faithfulness (+0.350, p=0.0068*)` và `query.citation_accuracy_score (+0.183, p=0.0218*)` sẽ bị đọc nhầm là cải tiến lớn — thực tế cả hai đều có `0` call `14B` và trùng sát với độ trôi judge (`+0.300` và `+0.186`)!  
> Ngược lại, **Mode 3 `14B` (`CiteAcc +0.371`, `Cross-Chapter +0.343`) lớn gấp ~`2×` độ trôi citation**, đạt **đỉnh mới trên toàn chuỗi 5 đợt chạy `v3.7 → v4.3-B`**, và có win/loss áp đảo (`14W/3L`, `14W/2L`) — dù vậy vẫn nên xác nhận lần cuối bằng **chấm pairwise mù `AB/BA`** trên `35` cặp `aspect_*`.

---

## 5. Tiến hóa `v3.7 → v4.0 → v4.2 → v4.3-A → v4.3-B` & Chi phí

![Chi phí độ trễ và tiến hóa Mode 3](figures/v43_arm_b/fig2_armb_cost_latency_evolution.png)

| Phiên bản | Gates/86 | Tokens | Trunc | Seq `C / F / Conc` | Intro `IQ / F / AC` | AA `F / Ci / XCh` | AC `F / Ci / XCh` | Q `Rel / F` |
|---|---:|---:|---:|---|---|---|---|---|
| `v3.7` | `42` | `7.61M` | `190` | `2.88 / 2.42 / 2.27` | `3.12 / 3.60 / 3.04` | `2.55 / 2.05 / 3.15` | `2.70 / 2.35 / 3.10` | `2.55 / 2.88` |
| `v4.0` | `46` | `6.50M` | `100` | `3.52 / 2.80 / 2.98` | `3.44 / 3.72 / 3.36` | `2.55 / 2.25 / 3.15` | `2.65 / 2.15 / 3.15` | `3.22 / 3.40` |
| `v4.2` | `44` | `6.69M` | `95` | `3.10 / 2.92 / 2.83` | `3.48 / 3.92 / 3.76` | `2.70 / 2.10 / 3.15` | `2.65 / 2.25 / 3.25` | `3.33 / 3.38` |
| `v4.3-A` | `46` | `6.75M` | `83` | `3.20 / 2.80 / 2.67` | `3.48 / 4.04 / 3.84` | `2.40 / 2.15 / 3.30` | `2.60 / 2.25 / 3.25` | `3.23 / 3.47` |
| **`v4.3-B`** | `44` | `7.29M` | `88` | `3.40 / 3.15 / 2.85` | `3.48 / 3.80 / 3.28` | **`2.55 / 2.55 / 3.65`** | **`2.75 / 2.40 / 3.60`** | `3.40 / 3.48` |

---

## 6. Khuyến nghị hành động (Thứ tự ưu tiên để chốt `v4.4`)

1. **P0 — Vá 3 bug code xác định (< 1 ngày, hiệu quả chắc chắn nhất):**
    - [intro.py](file:///home/tuantb/textsum_book/src/modes/intro.py#L630-L710): sau khi nhận `cand_14`, bắt buộc **re-check/bù "Dành cho ai:" + "Không dành cho ai:"** và chạy lại `mode1_spoiler_audit` (dự kiến lấy lại ngay `3–4` Release Gates đang thua).
    - [aspect.py](file:///home/tuantb/textsum_book/src/modes/aspect.py#L948) & `src/core/verifier.py`: đồng bộ `valid_labels` cho `[Phần N]` để cứu `lam-dieu-quan-trong` (`36/46` phantom removed), kéo `SAFE Citation Existence` từ `0.75 → ~1.00`.
    - `src/modes/query.py:732`: tăng `max_tokens` của `mode4_rel_batch` từ `512 → 1024` (xoá **`67/88`** tổng truncation!).
2. **P1 — Tối ưu chiến lược Hybrid `8B + 14B`:**
    - **Bật `14B` ưu tiên cho Mode 3 (`aspect_*`)** — bằng chứng mạnh nhất (`+0.34*` đến `+0.37*`, `+2` gate Neutrality). Có thể chuyển sang gọi **trực tiếp `14B` cho Mode 3** (bỏ lượt nháp `8B` + `jev-8b-r2` trên `85–90%` ca) để **giảm độ trễ `aspect_auto p50` từ `16.0s` xuống ~`9–10s`** mà vẫn giữ nguyên chất lượng!
    - **Hiệu chỉnh hoặc tắt cascade ở Mode 2/4** (hiện `0/100` escalate ở `accept=3.8`). Nếu muốn thử `14B` ở Mode 2, phải hạ/đổi tiêu chí gate (hoặc gắn cascade trực tiếp lên các Act trong nhánh Plan-then-Parallel-Write và các sách `>32K`).
3. **P1 — Chốt chuẩn đánh giá A/B không nhiễu:**
    - Mọi so sánh `8B` vs `14B` / `v4.3` vs `v4.4` nên dùng **pairwise mù đảo vị trí (`AB/BA`) trong cùng prompt** (loại bỏ hoàn toàn độ trôi `±0.15–0.30` của pointwise `gpt-6-luna` giữa hai phiên).
