# BookSum v4.2 — Báo Cáo Kiểm Toán B200 v4.0, Đối Đầu Frontier & Lộ Trình Cạnh Tranh LLM Lớn

**Ngày:** 2026-12-28  
**Trạng thái code local:** BookSum `v4.1 + v4.2` (`CURRENT_SCHEMA_VERSION = 3`, `cache_version = "v4.1"`, **`117/117` tests pass**, deploy zip `/tmp/text_sum_book_v42_deploy.zip` = `441 files, 30.60 MB`).  
**Ranh giới trung thực:** Toàn bộ điểm Luna/Pairwise bên dưới đo trên **B200 v4.0 (`summ-8b` FP16 + `jev-8b-r2` + `BGE-M3` `rrf`)** trước khi chạy live v4.2. Chưa khẳng định pass 100% Release Gates hay ngang DeepSeek cho tới khi có kết quả B200 v4.2 + đối đầu trọng tài trung lập.

---

## 1. Kết quả B200 v4.0 (40 sách, 825 runs, 756/756 Luna Judge v2)

Nguồn: [output/booksum_eval_v40_8b/summary_report.md](file:///home/tuantb/textsum_book/output/booksum_eval_v40_8b/summary_report.md) vs [output/booksum_eval_v37_rejudge_v2/summary_report.md](file:///home/tuantb/textsum_book/output/booksum_eval_v37_rejudge_v2/summary_report.md).

- **Release Gates (`booksum_v3:summ-8b`):** `42 → 46 PASS` (**+4**), `44 → 40 FAIL` (**-4**).
- **Độ ổn định:** **100% OK Rate** ở mọi bucket `<4K → >128K` (p50 `>128K = 6.68s`; `anhha_think` fail `0%` từ `32K+`).
- **Blind Multi-Candidate Mode 2 Ranking:** **`booksum_v3` đứng #1 ở 23/40 sách (57.5%)**.
- **Giảm lặp từ (Redundancy):** giảm **56%–84%** (`CTRL/sequential: 0.211 → 0.034`, `SAFE/sequential: 0.103 → 0.044`, `CTRL/aspect_auto: 0.262 → 0.063`).
- **Luna Judge v2 nổi bật (v3.7 → v4.0):**
  - `SAFE/sequential`: `Avg 2.71 → 3.17` (`Completeness 3.03 → 3.67`, #1 toàn bảng).
  - `CTRL/sequential`: `Avg 2.04 → 2.84` (`Readability/ViNat +1.00`, `Completeness 2.40 → 3.10`, #1 toàn bảng).
  - `SAFE/intro`: `Spoiler Rate 5.0% → 0.0%`, `Intro Qual 3.40 → 3.55`, `Genre Adapt 3.75 → 3.85`.
  - `CTRL/intro`: `Intro Qual 2.00 → 3.00`, `Genre Adapt 2.00 → 3.00`, `Avg 2.20 → 3.20`.
  - `SAFE/query`: `Rel 2.49 → 3.36`, `Cite Acc 2.36 → 3.29`, `Faith 2.84 → 3.58` (#1 toàn bảng).

---

## 2. Pairwise Frontier Evaluation trên B200 v4.0 (`summ-8b` vs `gpt-6-luna`)

Nguồn: [output/booksum_eval_v40_8b/pairwise_frontier/pairwise_report.md](file:///home/tuantb/textsum_book/output/booksum_eval_v40_8b/pairwise_frontier/pairwise_report.md) (`n=30` cặp, mù danh tính, đảo thứ tự A/B + B/A, bootstrap 95% CI theo sách).

| Mode | n | WIN | TIE | LOSS | W−L (pp) | Avg Words (BS / Ref) |
|---|---:|---:|---:|---:|---:|---:|
| `aspect_auto` | 6 | 0 | 0 | 6 | `-100.0` | `742.8 / 972.2` |
| `aspect_custom` | 6 | 0 | 0 | 6 | `-100.0` | `713.2 / 958.3` |
| `intro` | 6 | 0 | 1 | 5 | `-83.3` | `241.8 / 286.5` |
| `query` | 6 | 0 | 0 | 6 | `-100.0` | `135.2 / 164.5` |
| `sequential` | 6 | 0 | 0 | 6 | `-100.0` | `556.3 / 535.8` |

*(Lưu ý phương pháp: `gpt-6-luna` vừa sinh bản tham chiếu vừa chấm → có khả năng thiên vị cùng họ model; tuy nhiên ngay ở `sequential` có độ dài tương đương `556w vs 536w`, các nhận xét đều chỉ ra khoảng cách thực chất về chất lượng tổng hợp, không chỉ độ dài.)*

**4 khoảng cách thực chất giữa `summ-8b` và model lớn từ log Pairwise:**
1. **`intro`:** 8B còn kể lại tình tiết mở đầu thay vì khái quát chủ đề/giọng điệu toàn sách (lệch đại từ `cô/em`, thiên về tiểu sử hoặc 1 đoạn nổi bật).
2. **`aspect_*`:** 8B dễ chắp nối trích đoạn, lặp ý và gán sai chương; thiếu nhận diện dạng sách (tập tản văn vs tiểu thuyết) và thiếu rào đón nhận định chủ quan.
3. **`sequential`:** còn rơi chi tiết chuyển mạch và lỗi chính tả/đánh máy nguồn (`"mấy đi"`, `"nresu"`).
4. **`query`:** đôi khi lan man thêm ý ngoài câu hỏi + dẫn sai `[Đầu sách]` + lỗi chính tả nhỏ (`"Léo"`).

---

## 3. Kiểm toán vệ sinh bộ đo (`audit_probes.py`)

Nguồn: [output/booksum_eval_v40_8b/probe_hygiene_audit.json](file:///home/tuantb/textsum_book/output/booksum_eval_v40_8b/probe_hygiene_audit.json) (không chỉnh sửa ngưỡng `metrics.py` hay dữ liệu cũ).

- **10 / 20 câu `unanswerable` bị dán nguyên văn/gần nguyên văn từ chính sách gốc** (`sh5 = 0.20–1.00`, 5 câu khớp substring tuyệt đối: `10NghichLyCuocSong`, `ly-su-cun`, `nguoi-trong-dau-kho`, `tien-cua-gia-dinh`, `tuoi-tre`). Điều này kéo giảm giả `True Abstention` và `Abstention F1`.
- **12 sách lệch số chương giữa `manifest.json` và `BookIndexer`** (điển hình: `10CauNoiVanNang: 0 vs 10`, `tai-sao-can-don-gian: 2 vs 9`, `khi-nguoi-ta-tu-duy: 4 vs 8`, `nguoi-gioi: 5 vs 8`) → kéo giảm giả `Citation Existence Rate`.
- **4 sách lệch `genre`** (`franny`, `viet-va-doc-tieu-thuyet`, `nguoi-trong-dau-kho`, `nhung-dieu-ban-nen-biet`).

---

## 4. Các nâng cấp đã hoàn thiện trong BookSum v4.1 + v4.2

- **V4.1 (Index + Citation Consistency + Quality Guards):**
  - Canonical `BookIndex` helpers (`body_numbered_ordinal_map`, `canonical_chunk_tag`, `extract_printed_chapter_number`, `is_intro_or_outro_title`) — hết va chạm `Phần mở đầu → Chương 1`, giữ số chương in thật (`8. Tôi tín nhiệm bạn → Chương 8`), giữ `[Phần N]` khi query hỏi đích danh, giữ nguyên `Phần I/II`.
  - Sửa bug `norm_text.find("\n", m.start())` trong `indexer.py`, chặn mốc giờ (`Hồi 2 giờ 15 phút`), tên viết tắt (`I. V. Xta-lin.`), chỉ thị đánh số, tham chiếu chéo (`Chương 8).`). Audit 40 sách: `body_ratio >= 0.92` (`40/40`), sạch trùng `Chương N` (`39/40`).
  - `is_toc_only=True` luôn đi `toc_only_single_shot` kể cả khi caller truyền `target_words` / `custom_request`; Mode 1 ẩn 30% dòng cuối TOC-only fiction.
  - `reanchor_citations_nli` giữ `orig_tag` với `reanchor_margin=0.12`.
  - `detect_foreign_clause_leak()` (`language_purity`), khử lặp (`0.04/0.72`), `_check_headings_preserved(0.95)`, vá NLI song song Mode 2 **`4 sections / 12 câu`**, nhắc quy chiếu trung lập L2/L3.
  - Bump `CURRENT_SCHEMA_VERSION = 3` và `cache_version = "v4.1"` để tự rebuild cache trên B200.
- **V4.2 (Slot-ID Grounding + Intro/Query Targeted Upgrades):**
  - **Opaque Slot-ID Citations (`[S1..Sk] → [Chương X]`):** thêm `render_slot_citations()` vào [verifier.py](file:///home/tuantb/textsum_book/src/core/verifier.py) và áp dụng cho cả Mode 3 ([aspect.py](file:///home/tuantb/textsum_book/src/modes/aspect.py)) lẫn Mode 4 ([query.py](file:///home/tuantb/textsum_book/src/modes/query.py)). Chặn 8B tự đảo số chương; `reanchor_citations_nli` chạy cô lập 1-1 trên từng slot chunk!
  - **Mode 1 Role Separation + Hook Anti-Listicle** ([intro.py](file:///home/tuantb/textsum_book/src/modes/intro.py)): tách `[Tên sách]` khỏi người viết lời nói đầu/lời tựa, cấm kiểu liệt kê chương.
  - **Mode 4 Bibliographic Rescue + False-Premise Refusal** ([query.py](file:///home/tuantb/textsum_book/src/modes/query.py)): luôn giữ chunk bản quyền/mở đầu khi hỏi tên sách/tác giả/NXB/thể loại, và bắt trả lời `Không`/`INSUFFICIENT_EVIDENCE` cho giả định sai.
  - **Kiểm thử local:** **`117/117 passed`** (`0` failed, `0` skipped); `bash -n` OK.

---

## 5. Ranh giới tài nguyên & Lộ trình thực tế để cạnh tranh trực tiếp LLM lớn

**Rào cản local hiện tại:** GPU Tesla T4 đang chạy 100% (`7037/15360 MiB`) bởi tiến trình nghiên cứu khác (`PID 3755759`, `GSAI-ML/LLaDA-8B-Instruct`); không có API key LLM lớn (`DEEPSEEK`/`OPENAI`/`GEMINI`/`ANTHROPIC`) và không có kết nối trực tiếp tới B200 từ shell này.

**Kế hoạch thí nghiệm B200 tối ưu (ít tốn lượt chạy nhất, quyết định hướng đi ngay):**

1. **Bước 1 — Đo A/B `v4.2 pure summ-8b` vs `v4.2 Hybrid 90/10 (summ-8b + summ-14b)` trên B200** *(giữ nguyên `manifest.json` + `probes.json` của v4.0 để so công bằng, sau đó chấm thêm trên subset `probes_v2` đã lọc bỏ 10 câu `unanswerable` lỗi)*:
   ```bash
   # Trên B200 (không có .git/)
   cd /workspace/storage-shared/nlp/users/phuctd8/phuc_projects/text_sum_book-main
   unzip -o /tmp/text_sum_book_v42_deploy.zip
   bash scripts/b200_v40_deploy_and_test.sh preflight

   # Khởi động lại BookSum API 8b (tự rebuild index cache schema v3 + cache v4.1)
   # Rồi chạy booksum_v3 pure summ-8b:
   export OUT_DIR=benchmarks/safe_baselines/results/booksum_eval_v42_8b
   mkdir -p "$OUT_DIR"
   cp benchmarks/safe_baselines/results/booksum_eval_v40_8b/{manifest.json,probes.json} "$OUT_DIR/"
   bash benchmarks/safe_baselines/run_b200_suite.sh --profile full --systems booksum_v3 --phase all && \
   bash benchmarks/safe_baselines/run_b200_suite.sh --profile full --systems booksum_v3 --phase score && \
   bash benchmarks/safe_baselines/run_b200_suite.sh --profile full --systems booksum_v3 --phase snapshot
   ```
   Nếu có endpoint `summ-14b` trên `:8114`, chạy thêm `OUT_DIR=.../booksum_eval_v42_hybrid` với `configs/b200_vllm_hybrid.yaml` (`synth_server: :8114`, chỉ ~10% call ở bước tổng hợp cuối!).

2. **Bước 2 — Chấm Pairwise đối đầu DeepSeek thật bằng trọng tài thứ 3 (loại thiên vị tự chấm)**:
   - Sinh bản tham chiếu DeepSeek với `pairwise_frontier_eval.py --ref-backend openai --ref-model <deepseek> --ref-url <url>`.
   - Chấm mù đảo vị trí bằng `gpt-6-luna` (không cùng họ với `summ-8b` lẫn `DeepSeek`!).

3. **Bước 3 — Nếu pure `summ-8b` vẫn thua rõ (`W−L < -20 pp`), chuyển sang đòn bẩy model/data (dừng vá prompt)**:
   - **Lựa chọn A (nhanh, ROI cao nhất):** triển khai **Hybrid 90/10 (`summ-8b` đọc/lọc + `summ-14b` viết tổng hợp L3 / Mode 3 / Mode 1)**.
   - **Lựa chọn B (giữ thuần 8B):** dùng teacher traces từ DeepSeek để **SFT + GRPO** `summ-8b` đúng 4 điểm yếu pairwise vừa đo được (`intro` khái quát không kể cảnh; `aspect` tổng hợp `[S1..Sk]` kèm rào đón nhận định; `sequential` chuyển mạch sạch chính tả; `query` trả lời ngắn gọn đúng trọng tâm).

**Tiêu chí dừng/đạt của đề tài:**
- **Đạt mục tiêu:** trên tập probe sạch + đối đầu mù trọng tài trung lập, `booksum_v3` đạt `W + T >= 50%` ở `intro`/`query`/`sequential` và `>= 40%` ở `aspect_*` so với DeepSeek, đồng thời `Clean = 100%`, `Spoiler = 0%`, `OK Rate = 100%` ở mọi bucket độ dài (nơi chi phí/latency chỉ bằng một phần nhỏ model 671B).
