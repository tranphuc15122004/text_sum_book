# Kịch bản So sánh Toàn diện 2 Checkpoint (`ckpt_compare`)

Bộ kịch bản này so sánh **bất kỳ 2 checkpoint vLLM nào** (kể cả khác chế độ `enable_thinking`, khác cổng, khác biến thể trộn trọng số như `tron50` vs `tron70`, hoặc `summ-8b-request` vs `summ-8b` đang chạy production) **mà không sửa/ảnh hưởng `benchmarks/ckpt_arena/`**.

## Kiến trúc 4 Track

| Track | Phase | Nội dung | Thời gian ước tính (B200) |
|---|---|---|---|
| **Track 0** | `--phase prepare` | Khóa `manifest_base.json` (tái dùng `BASE_RUN_DIR` hoặc build mới `30 SAFE + 10 CONTROVERSIAL`), tạo `perf_subset.json`, `smoke_subset.json`, `warmup_book.json` | ~15–30s |
| **Track A** | `--phase probe` | Chạy `scripts/probe_model_ceilings.py` (D1 rò rỉ tri thức nền, D2 từ chối/over-refusal, D3 format/spoiler/JSON, D4 đa văn bản mâu thuẫn, D5 NIAH 4k→30k, D6 CJK/`<think>`/loop/trunc, D7 `c=1,8`) | ~3–8 phút |
| **Track B + C** | `--phase run_a` / `run_b` / `run_both` | Chạy **full pipeline `BookSum`** (`sequential, intro, aspect_auto, aspect_custom, query`) với **L1 cache tách biệt** & `enable_thinking` riêng từng model + khối Perf có warm-up (`c=1, 8`, xen kẽ `1→8 / 8→1`, log VRAM qua `nvidia-smi`) | `smoke` ~15–25p / `full` ~60–90p mỗi model |
| **Track D** | `--phase score` | Merge dữ liệu, chạy `bge_coverage.py` + `recompute_metrics.py` + `export_judge_bundle.py`, tính **Wilson 95% CI, Exact McNemar, Book-Clustered Bootstrap 95% CI + Holm**, xuất `compare_report.md`, `compare_stats.json` và **`blind_booksum_ab.jsonl`** | ~3–5 phút |

> **Lưu ý công bằng:** Mặc định `DECIDER_MODE=off` để cô lập **thuần năng lực 2 model** (giống chuẩn Checkpoint Arena). Sau khi chọn được model thắng, có thể chạy lại 1 lượt với `DECIDER_MODE=selective DECIDER_URL=http://localhost:8300` để đo production parity.

## Lệnh chạy mẫu trên B200 (`summ-8b` vs `summ-8b-request` / `tron50`)

### 1) Thử nhanh toàn luồng (`--profile smoke` — 8 sách)

```bash
cd /workspace/storage-shared/nlp/users/phuctd8/phuc_projects/text_sum_book-main

MODEL_A_LABEL=summ8b MODEL_A_URL=http://localhost:8180 MODEL_A_ID=summ-8b MODEL_A_THINK=1 \
MODEL_B_LABEL=tron50 MODEL_B_URL=http://localhost:8191 MODEL_B_ID=summ-8b-request MODEL_B_THINK=0 \
OUT_DIR=benchmarks/safe_baselines/results/cmp_summ8b_vs_tron50_smoke \
bash benchmarks/ckpt_compare/run_compare_2ckpt.sh --phase all --profile smoke
```

### 2) Chạy chính thức (`--profile full` — 40 sách held-out × 5 mode)

```bash
# Nếu muốn tái dùng đúng manifest 40 sách cũ (khuyến nghị để so xuyên suốt lịch sử):
export BASE_RUN_DIR=benchmarks/safe_baselines/results/booksum_eval_v37

MODEL_A_LABEL=summ8b MODEL_A_URL=http://localhost:8180 MODEL_A_ID=summ-8b MODEL_A_THINK=1 \
MODEL_B_LABEL=tron50 MODEL_B_URL=http://localhost:8191 MODEL_B_ID=summ-8b-request MODEL_B_THINK=0 \
OUT_DIR=benchmarks/safe_baselines/results/cmp_summ8b_vs_tron50_full \
bash benchmarks/ckpt_compare/run_compare_2ckpt.sh --phase prepare --profile full

# Nếu cả 2 cổng :8180 và :8191 cùng bật → chạy thẳng --phase all (hoặc tách run_a / run_b nếu phải đổi model trên 1 GPU):
MODEL_A_LABEL=summ8b MODEL_A_URL=http://localhost:8180 MODEL_A_ID=summ-8b MODEL_A_THINK=1 \
MODEL_B_LABEL=tron50 MODEL_B_URL=http://localhost:8191 MODEL_B_ID=summ-8b-request MODEL_B_THINK=0 \
OUT_DIR=benchmarks/safe_baselines/results/cmp_summ8b_vs_tron50_full \
bash benchmarks/ckpt_compare/run_compare_2ckpt.sh --phase all --profile full

# Đóng gói tải về máy cá nhân để chạy Judge ngữ nghĩa (Luna / human audit)
OUT_DIR=benchmarks/safe_baselines/results/cmp_summ8b_vs_tron50_full \
bash benchmarks/ckpt_compare/run_compare_2ckpt.sh --phase snapshot
```

## Chấm ngữ nghĩa mù (sau khi tải snapshot về máy local)

```bash
sha256sum -c cmp_summ8b_vs_tron50_full_snapshot.tar.gz.sha256
tar -xzf cmp_summ8b_vs_tron50_full_snapshot.tar.gz

# Cách 1: Luna pointwise + phiếu human audit (pipeline sẵn có)
OUT_DIR=/path/to/cmp_summ8b_vs_tron50_full KIND=arena bash benchmarks/safe_baselines/judge_local.sh

# Cách 2: Pairwise mù AB/BA trên blind_booksum_ab.jsonl (cặp hoán đổi vị trí đã tạo sẵn)
```

## Sản phẩm đầu ra

- `compare_report.md` — báo cáo tổng hợp đủ Track A + B + C + D + ma trận **GO / CONDITIONAL / NO-GO**
- `compare_stats.json` — toàn bộ số liệu thống kê (Wilson CI, exact McNemar, book-clustered bootstrap CI, Holm)
- `probe/ceiling_report.md`, `probe/summary.json`, `probe/blind_ab.jsonl` — kết quả Track A
- `blind_booksum_ab.jsonl` — cặp mù `AB/BA` ghép đúng `(book_id, mode, probe_id)` từ BookSum
- `judge_bundle/` — gói chấm Luna pointwise + `books_evidence.jsonl`
- `results.jsonl` + `arena_meta.json` — tương thích ngược với `benchmarks/ckpt_arena/analyze_ckpt_arena.py`
