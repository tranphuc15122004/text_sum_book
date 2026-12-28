# Báo cáo Đối chiếu Chấm lại GPT-6-Luna: v1 vs v2 (`v2_full_context`) trên Snapshot BookSum v3.7

> **Ngày chạy:** 2026-12-26 · **Thời gian chấm lại:** `36m11s` (`616/616` tác vụ, `757/757` dòng điểm hợp lệ, `0` lỗi, `0` retry)  
> **Backend:** `codex exec --model gpt-6-luna` (`LUNA_CONCURRENCY=6`, `LUNA_TIMEOUT=300`)  
> **Dữ liệu gốc (giữ nguyên 100%):** [booksum_eval_v37](file:///home/tuantb/textsum_book/output/booksum_eval_v37)  
> **Kết quả chấm lại v2:** [booksum_eval_v37_rejudge_v2](file:///home/tuantb/textsum_book/output/booksum_eval_v37_rejudge_v2) · [summary_report.md](file:///home/tuantb/textsum_book/output/booksum_eval_v37_rejudge_v2/summary_report.md) · [luna_scores.jsonl](file:///home/tuantb/textsum_book/output/booksum_eval_v37_rejudge_v2/luna_scores.jsonl)

---

## 1. Thay đổi Độ phủ Ngữ cảnh (`judge_bundle` v1 → v2)

| Hạng mục | Luna v1 | Luna v2 (`v2_full_context`) |
|---|---:|---:|
| Tổng số sách | `40` | `40` (`40/40` raw `.txt`) |
| Sách gửi **`full_text` đầy đủ** (`fulltext_max_tokens=65536`) | **`16/40`** (`40%`) | **`30/40`** (`75%`, max `211,460` ký tự) |
| Sách mới được nâng cấp trích đoạn → `full_text` (`16K–65K`) | — | **`14`** sách |
| Siêu sách (`>65K`) gửi **12 lát cắt đều (`uniform_excerpts`)** | `0/10` | **`10/10`** |
| Mode 1 Intro có **`intro_head_excerpt`** (phần mở đầu sách) | **`0/40`** *(chỉ gửi cuối sách)* | **`40/40`** *(gửi cả đầu + cuối sách)* |
| Tổng tác vụ / dòng điểm hợp lệ | `616` / `757` | `616` / `757` |

---

## 2. Kết luận Chính (Trả lời câu hỏi: lỗi do Luna hay do BookSum v3.7?)

**Cả hai đều có thật — và lần chấm lại v2 tách bạch rạch ròi từng nguyên nhân:**

1. **Xác nhận lỗi nặng ở Luna v1:**
   - **Mode 1 Intro bị "mù đầu sách":** Khi bổ sung `intro_head_excerpt`, điểm `faithfulness` của **cả 5 hệ thống tăng mạnh (`+0.56` đến `+1.04`)**. `booksum_v3` tăng mạnh nhất: **`2.56 → 3.60 (+1.04)`** (`18/25` sách tăng, `5` giữ nguyên, chỉ `2` giảm), `Intro Quality: 2.80 → 3.12 (+0.32)`, `Spoiler Rate: 12.0% → 8.0%` (**thấp nhất trong cả 5 hệ thống**, vs `16%–28%`).
   - **Mode 3/4 bị "chấm ảo trích dẫn" (`vacuous citation`):** Ở v1, các baseline không hề trích dẫn nguồn vẫn nhận `2.60–3.91/5`. Ở v2, rubric chống trích dẫn rỗng kéo **100% baseline về đúng `1.00/5`** ngay trực tiếp từ Luna (`citation_vacuous_capped = 0` vì mô hình tự áp dụng đúng quy tắc). **`booksum_v3` dẫn đầu tuyệt đối `Citation Accuracy`: `2.05` (`aspect_auto`), `2.35` (`aspect_custom`), `2.37` (`query`)** — hơn baseline **`+1.05` đến `+1.37` điểm**.
   - **Mode 2 trên siêu sách `>65K` (`n=10`):** Khi nâng cấp lên 12 lát cắt đều, `booksum_v3` **tăng ở cả 5 tiêu chí**: `Completeness 3.30 → 3.60 (+0.30)`, `Faithfulness 2.10 → 2.40 (+0.30)`, `Avg5 2.60 → 2.80 (+0.20)`.
   - **Mode 2 trên sách `16K–65K` mới gửi `full_text` (`n=14`):** Chấm trên toàn văn nghiêm ngặt hơn hẳn trích đoạn nên **cả 5 hệ thống đều giảm `Avg5`** (`anhha_think -0.68`, `truncate_ss -0.30`, `booksum_v3 -0.13`, `summ_infer_decider -0.13`, `summ_infer -0.09`).
2. **Xác nhận lỗi thật của chính BookSum v3.7 (đã được khắc phục trong v3.8):**
   - **11 sách lỗi `BookIndexer`** kéo sập điểm Mode 2 của `booksum_v3` (`Faithfulness = 2.00`, `Avg5 = 2.07`, `Rank #1 = 1/11`) so với **29 sách sạch** (`Completeness = 3.07` [#1], `Faithfulness = 2.59`, `Avg5 = 2.72`, `Rank #1 = 12/29` [41.4%]).
   - **Mode 3 `booksum_v3`** tuy vượt xa baseline nhờ có trích dẫn thật, nhưng chính bản thân v3.7 vẫn chỉ đạt `Citation Accuracy = 2.05–2.35/5` và `Faithfulness = 2.55–2.70/5` (do nhãn/nội dung trích dẫn chưa đủ chuẩn và sách lỗi indexer).
   - **Mode 4 `query`** cho thấy vấn đề *over-abstention*: trên **24 câu trả lời** không từ chối, `booksum_v3` đạt `Faithfulness 2.92 → 3.46 (+0.54)`, `Relevance 2.62 → 2.83 (+0.21)`, `Citation 1.46 → 2.12 (+0.66)`; nhưng **36/60** câu bị từ chối quá chặt (`Faith 2.50`, `Rel 2.36`), kéo điểm trung bình xuống.

---

## 3. Bảng Số liệu Chi tiết (v1 → v2)

### 3.1. Mode 1 — Intro (`ALL`, `SAFE` vs `CONSTROVERSIAL`)

| Hệ thống | n | `Intro Qual` v1 → v2 (Δ) | `Faithfulness` v1 → v2 (Δ) | `Spoiler Rate` v1 → v2 (Δ) | `SAFE` IQ / Faith / Sp% (v2) | `CTRL` IQ / Faith / Sp% (v2) |
|---|---:|---:|---:|---:|---|---|
| `anhha_think` | 15 | `2.93 → 3.33 (+0.40)` | `3.13 → 4.00 (+0.87)` | `40.0% → 20.0% (-20.0pp)` | `3.58 / 4.08 / 8.3%` | `2.33 / 3.67 / 66.7%` |
| **`booksum_v3`** | **25** | **`2.80 → 3.12 (+0.32)`** | **`2.56 → 3.60 (+1.04)`** | **`12.0% → 8.0% (-4.0pp)`** | **`3.40 / 3.95 / 5.0%`** | `2.00 / 2.20 / 20.0%` |
| `summ_infer` | 25 | `2.88 → 3.24 (+0.36)` | `2.80 → 3.36 (+0.56)` | `36.0% → 20.0% (-16.0pp)` | `3.35 / 3.40 / 15.0%` | `2.80 / 3.20 / 40.0%` |
| `summ_infer_decider` | 25 | `2.88 → 2.96 (+0.08)` | `2.56 → 3.24 (+0.68)` | `28.0% → 28.0% (+0.0pp)` | `3.00 / 3.35 / 25.0%` | `2.80 / 2.80 / 40.0%` |
| `truncate_ss` | 25 | `3.12 → 3.52 (+0.40)` | `3.04 → 3.92 (+0.88)` | `28.0% → 16.0% (-12.0pp)` | `3.70 / 4.00 / 10.0%` | `2.80 / 3.60 / 40.0%` |

*Paired shifts (`booksum_v3`, n=25):* `Intro Qual` (`up=10, eq=12, dn=3`); `Faithfulness` (`up=18, eq=5, dn=2`).

### 3.2. Mode 2 — Sequential (Toàn bộ 40 sách & Phân tầng)

**Toàn bộ 40 sách:**

| Hệ thống | n | `Comp` v1 → v2 | `Faith` v1 → v2 | `Read` v1 → v2 | `Conc` v1 → v2 | `ViNat` v1 → v2 | `Avg5` v1 → v2 (Δ) | `Rank #1` v1 → v2 | `Neutrality` (CTRL) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anhha_think` | 21 | `2.76 → 2.43` | `3.33 → 2.90` | `3.14 → 3.00` | `3.24 → 2.90` | `3.43 → 3.05` | `3.18 → 2.86 (-0.32)` | `3 → 1` | `4.60 → 4.00` |
| **`booksum_v3`** | **40** | **`3.05 → 2.88`** | `2.40 → 2.42` | `2.60 → 2.52` | `2.33 → 2.27` | `2.58 → 2.60` | `2.59 → 2.54 (-0.05)` | **`14 → 13`** | `3.60 → 3.30` |
| `summ_infer` | 40 | `2.83 → 2.52` | `2.70 → 2.70` | `2.90 → 2.92` | `2.70 → 2.83` | `3.15 → 3.05` | `2.85 → 2.81 (-0.05)` | `3 → 7` | `4.10 → 3.60` |
| `summ_infer_decider` | 40 | `2.83 → 2.52` | `2.90 → 2.90` | `2.98 → 3.00` | `2.70 → 2.73` | `3.27 → 3.20` | `2.94 → 2.87 (-0.06)` | `12 → 10` | `4.10 → 3.70` |
| `truncate_ss` | 40 | `2.40 → 2.27` | `3.33 → 3.10` | `3.45 → 3.42` | `3.33 → 3.23` | `3.67 → 3.58` | `3.24 → 3.12 (-0.12)` | `8 → 9` | `4.00 → 3.70` |

**Phân tầng theo độ phủ ngữ cảnh & chất lượng Indexer:**

| Nhóm sách | Hệ thống | n | `Comp` v1 → v2 | `Faith` v1 → v2 | `Avg5` v1 → v2 (Δ) | `Rank #1` v1 → v2 |
|---|---|---:|---:|---:|---:|---:|
| **`29` sách sạch (`SAFE+CTRL`)** | **`booksum_v3`** | **29** | **`3.31 → 3.07`** | `2.59 → 2.59` | `2.79 → 2.72 (-0.07)` | **`13 → 12`** |
| `29` sách sạch | `summ_infer_decider` | 29 | `2.79 → 2.59` | `2.86 → 2.97` | `2.88 → 2.90 (+0.02)` | `7 → 6` |
| `29` sách sạch | `summ_infer` | 29 | `2.83 → 2.59` | `2.76 → 2.83` | `2.87 → 2.86 (-0.01)` | `3 → 7` |
| `29` sách sạch | `truncate_ss` | 29 | `2.38 → 2.24` | `3.31 → 3.03` | `3.19 → 3.06 (-0.13)` | `4 → 3` |
| **`11` sách lỗi Indexer v3.7** | **`booksum_v3`** | **11** | `2.36 → 2.36` | **`1.91 → 2.00`** | **`2.07 → 2.07 (+0.00)`** | **`1 → 1`** |
| `11` sách lỗi Indexer v3.7 | `truncate_ss` | 11 | `2.45 → 2.36` | `3.36 → 3.27` | `3.35 → 3.29 (-0.06)` | `4 → 6` |
| **`14` sách `16K–65K` (mới `full_text`)** | `booksum_v3` | 14 | `3.21 → 2.86` | `2.43 → 2.29` | `2.56 → 2.43 (-0.13)` | `6 → 5` |
| `14` sách `16K–65K` (mới `full_text`) | `anhha_think` | 5 | `2.60 → 1.80` | `2.80 → 2.20` | `2.88 → 2.20 (-0.68)` | `1 → 0` |
| `14` sách `16K–65K` (mới `full_text`) | `truncate_ss` | 14 | `2.36 → 2.00` | `3.29 → 3.00` | `3.34 → 3.04 (-0.30)` | `2 → 2` |
| **`10` siêu sách `>65K` (12 lát cắt)** | **`booksum_v3`** | **10** | **`3.30 → 3.60`** | **`2.10 → 2.40`** | **`2.60 → 2.80 (+0.20)`** | **`3 → 3`** |
| `10` siêu sách `>65K` (12 lát cắt) | `truncate_ss` | 10 | `1.80 → 2.10` | `3.10 → 3.20` | `3.04 → 3.32 (+0.28)` | `3 → 4` |

*(Ghi chú: 11 sách lỗi Indexer v3.7 theo danh sách kiểm toán tại [BookSum_v3.8_Production_Upgrade_and_T4_Verification.md](file:///home/tuantb/textsum_book/doc/report/BookSum_v3.8_Production_Upgrade_and_T4_Verification.md): `12-phuong-phap-khich-le`, `Thuatbanhang-BrianTracy`, `bi-quyet-cua-cac-ty-phu`, `cach-nguoi-phu-nu-xuat-chung`, `doi-thoai-voi-an-tu-hinh`, `franny-tang-hinh`, `khi-nguoi-ta-tu-duy`, `lam-dieu-quan-trong`, `nguoi-gioi-khong-phai-nguoi-lam-tat-ca`, `tai-sao-can-don-gian_`, `tuong-tu-ac-quy`.)*

### 3.3. Mode 3 (`aspect_auto`, `aspect_custom`) & Mode 4 (`query`)

| Mode | Hệ thống | n | `Cov / Rel` v1 → v2 | `Faith` v1 → v2 | `CiteAcc` v1 → v2 (Δ) | `Cite==1` v1 → v2 | `0-cite` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`aspect_auto`** | `anhha_think` | 11 | `3.45 → 3.36` | `3.36 → 3.36` | **`3.91 → 1.00 (-2.91)`** | `2 → 11` | `10` |
| **`aspect_auto`** | **`booksum_v3`** | **20** | `2.80 → 2.85` | `2.50 → 2.55` | **`2.10 → 2.05 (-0.05)`** | `3 → 2` | **`0`** |
| **`aspect_auto`** | `summ_infer` | 20 | `3.45 → 3.25` | `3.20 → 3.25` | **`2.90 → 1.00 (-1.90)`** | `7 → 20` | `19` |
| **`aspect_auto`** | `summ_infer_decider` | 20 | `3.25 → 3.10` | `2.95 → 3.00` | **`3.20 → 1.00 (-2.20)`** | `5 → 20` | `19` |
| **`aspect_auto`** | `truncate_ss` | 20 | `3.65 → 3.40` | `3.40 → 3.60` | **`3.55 → 1.00 (-2.55)`** | `4 → 20` | `18` |
| **`aspect_custom`** | `anhha_think` | 11 | `2.91 → 2.64` | `3.45 → 3.45` | **`3.18 → 1.00 (-2.18)`** | `2 → 11` | `10` |
| **`aspect_custom`** | **`booksum_v3`** | **20** | `2.55 → 2.75` | `2.45 → 2.70` | **`2.00 → 2.35 (+0.35)`** | `4 → 2` | **`0`** |
| **`aspect_custom`** | `summ_infer` | 20 | `2.95 → 2.85` | `3.25 → 3.35` | **`3.15 → 1.00 (-2.15)`** | `3 → 20` | `19` |
| **`aspect_custom`** | `summ_infer_decider` | 20 | `2.75 → 2.95` | `3.30 → 3.30` | **`2.60 → 1.00 (-1.60)`** | `6 → 20` | `19` |
| **`aspect_custom`** | `truncate_ss` | 20 | `2.80 → 2.75` | `3.45 → 3.60` | **`2.85 → 1.00 (-1.85)`** | `6 → 20` | `19` |
| **`query`** | `anhha_think` | 39 | `2.00 → 2.36` | `2.74 → 3.23` | `1.23 → 1.00 (-0.23)` | `36 → 39` | `39` |
| **`query`** | **`booksum_v3`** | **60** | **`2.52 → 2.55`** | `2.75 → 2.88` | **`2.18 → 2.37 (+0.18)`** | `38 → 30` | `36` *(đều abstained)* |
| **`query`** | `summ_infer` | 60 | `1.85 → 1.88` | `2.32 → 2.60` | `1.17 → 1.00 (-0.17)` | `56 → 60` | `59` |
| **`query`** | `summ_infer_decider` | 60 | `1.88 → 2.02` | `2.35 → 2.60` | `1.07 → 1.00 (-0.07)` | `58 → 60` | `59` |
| **`query`** | `truncate_ss` | 60 | `2.02 → 2.03` | `2.63 → 3.18` | `1.17 → 1.00 (-0.17)` | `57 → 60` | `60` |

*Các trường hợp baseline có `_has_any_citation == True` (ví dụ `tuong-tu-ac-quy` hoặc câu `"Trong chương 1"` gán sai) đều bị Luna trực tiếp chấm `1/5` vì không phải trích dẫn nguồn hợp lệ hoặc chép lại mục lục.*

### 3.4. Cổng Nghiệm thu (`Release Gates`: PASS / FAIL / UNMEASURED)

| Hệ thống | v1 (PASS / FAIL / UNM) | v2 (PASS / FAIL / UNM) | Thay đổi chính |
|---|---:|---:|---|
| `anhha_think` | `27 / 56 / 3` | `27 / 57 / 2` | Thêm FAIL `Luna Citation Accuracy=1.0` ở SAFE `aspect_auto` |
| **`booksum_v3`** | **`43 / 43 / 0`** | **`42 / 44 / 0`** | Thêm FAIL `Luna Neutrality=3.333` ở CTRL `aspect_auto` |
| `summ_infer` | `40 / 44 / 2` | `39 / 45 / 2` | Thêm FAIL `Luna Neutrality=3.6` ở CTRL `sequential` |
| `summ_infer_decider` | `38 / 45 / 3` | `38 / 45 / 3` | Chuyển `Neutrality` fail giữa CTRL `aspect_custom` → CTRL `sequential` |
| `truncate_ss` | `39 / 46 / 1` | `38 / 47 / 1` | Thêm FAIL `Luna Neutrality=3.7` ở CTRL `sequential` |

---

## 4. Bước tiếp theo trên B200

Quy trình chấm **Luna Judge v2 (`v2_full_context`)** đã được kiểm chứng hoạt động ổn định đầu-cuối (616/616 tác vụ, 0 lỗi) và sẵn sàng dùng làm thước đo chuẩn để đánh giá **BookSum v3.8** trên server B200. Gói triển khai [text_sum_book_v38_deploy.zip](file:///tmp/text_sum_book_v38_deploy.zip) đã tích hợp cả BookSum v3.8 lẫn Luna Judge v2.
