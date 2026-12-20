# Bộ Đánh giá Baseline & Sản phẩm (`summ_infer` & `textsum_anhHa`)

Kiến trúc **"Run Once on B200 $\rightarrow$ Export Bundle $\rightarrow$ Score Everywhere (GPT Luna & Offline)"**:
mọi suy luận trên B200 được lưu thành raw trace bất biến trong `artifacts/traces/`, giúp tính lại mọi metric phát sinh mà không bao giờ phải chạy lại B200.

## Các file trong thư mục
- [eval_safe_b200.ipynb](eval_safe_b200.ipynb): Notebook chính chạy 1 lượt trên B200 (hoặc smoke-test trên T4).
- [build_manifest.py](build_manifest.py): Đóng băng tập dữ liệu phân tầng đa vai trò (`manifest.json` + `artifacts/books/`).
- [run_eval.py](run_eval.py): Chạy inference 4 luồng (`summ_infer`, `anhha_think`, `anhha_acc`, `anhha_long_sum`), hỗ trợ `--resume`, đếm `usage`/`n_llm_calls`, lưu `artifacts/traces/<sample_uid>.json`.
- [bge_coverage.py](bge_coverage.py): Chấm *Positional Coverage* (Head/Middle/Tail) bằng `BAAI/bge-m3` 1 lượt trên B200.
- [recompute_metrics.py](recompute_metrics.py): Tính lại mọi metric deterministic offline từ `artifacts/traces/` hoặc ghép `bge_coverage.jsonl` + `luna_scores.jsonl`.
- [export_judge_bundle.py](export_judge_bundle.py): Đóng gói `judge_bundle.tar.gz` gọn nhẹ (lọc bỏ ca lỗi/rỗng/từ chối, cắt lát bằng chứng nguồn, gom candidate theo cuốn).
- [luna_judge.py](luna_judge.py): Chấm LLM-as-a-Judge (ẩn danh đa ứng viên, `reason` trước `score`, `--resume`, `--concurrency`) bằng GPT Luna.
- [metrics.py](metrics.py): Thư viện công thức metric Tầng 1–4.
- [t4_local_server.py](t4_local_server.py): Server HTTP OpenAI-compatible gọn nhẹ dùng cho smoke-test trên T4 với `Qwen/Qwen3-4B`.

## 0. Cấu trúc code & dữ liệu
- Code baseline đã giải nén sẵn (commit được lên git): [`baselines/summ_infer/`](../../baselines/summ_infer) (`summ_agent/`, `models.json`, `serve_models.sh`) và [`baselines/textsum_anhHa/`](../../baselines/textsum_anhHa) (`src/textsum/...`). Chỉ giữ code chạy; đã bỏ log, notebook, pdf, `build/`, `.idea/`. Có thể đổi bằng `--summ-infer-dir` / `--anhha-dir`.
- Trên server luôn chạy bằng **thư mục dữ liệu thật** (`--safe-dir`, `--controversial-dir`; mặc định trỏ tới `/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/{SAFE,CONSTROVERSIAL}`). `--safe-zip` chỉ là fallback để debug máy cá nhân; thiếu SAFE sẽ báo lỗi thay vì chạy im lặng.
- Cần lấy mẫu nhỏ về máy cá nhân: chạy trên server `python3 -B benchmarks/safe_baselines/extract_debug_sample.py --src <SAFE dir> --n 12 --out debug_sample_safe.zip` (lấy phân tầng theo bucket độ dài, kèm `_sample_index.json`).

### Dữ liệu SAFE thật (theo `doc/Phân tích dữ liệu NLP.docx`)
`analyze_safe_corpus.py` trên `/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/`: **334 file .txt, 74.98 MB**, bucket token `<4K` 26 / `4K-16K` 54 / `16K-32K` 61 / `32K-128K` 173 / `>128K` 20 (token ước lượng 1.35/từ; ngưỡng 4096/16384/32768/131072). Kho có nhiễu: `.ipynb_checkpoints/`, bản sao `*.1.txt` (19 nhóm trùng), 4 file rỗng/<100 từ, 4 file lỗi mã hóa. `build_manifest.py` tự loại các loại này (thư mục/file ẩn, <100 từ, có U+FFFD, trùng nội dung chuẩn hóa — giữ tên file sạch nhất) và in thống kê `clean-up` mỗi lần chạy.

## 1. Luồng chạy trên Server B200 (1 đợt duy nhất)
```bash
# Bước A: Chạy inference SAFE + CONSTROVERSIAL (có --resume an toàn)
python3 -B benchmarks/safe_baselines/run_eval.py \
  --safe-dir /workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/ \
  --controversial-dir /workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONSTROVERSIAL/ \
  --limit 20 --controversial-limit 10 \
  --modes generic_seq \
  --systems summ_infer,anhha_think,anhha_acc,anhha_long_sum \
  --summ-infer-server http://localhost:8180 --summ-infer-model summ-8b \
  --anhha-server http://localhost:8001 --anhha-model Qwen3-8B-VT \
  --bge-m3-path /workspace/storage-shared/nlp/dungdx4/BERT/bge-m3 \
  --enable-thinking --max-tokens 3072 --resume \
  --out-dir benchmarks/safe_baselines/results/b200_full

# Bước B: Chấm BGE-M3 Positional Coverage 1 lượt trên GPU
python3 -B benchmarks/safe_baselines/bge_coverage.py \
  --out-dir benchmarks/safe_baselines/results/b200_full \
  --model-path /workspace/storage-shared/nlp/dungdx4/BERT/bge-m3

# Bước C: Đóng gói bundle (mặc định kèm full-text <16K, BM25 claim evidence và raw_books/) + snapshot để tải về máy local
python3 -B benchmarks/safe_baselines/export_judge_bundle.py \
  --out-dir benchmarks/safe_baselines/results/booksum_eval_v2 --tar
```

### Eval v2 trên B200 với các API đang phục vụ

Runner sử dụng `THINK_SERVER`, `DECIDER_URL` và `BOOKSUM_API_URL` có sẵn. Chỉ định PDF text-layer và PDF scan thật để kiểm thử API và OCR. Đặt `OUT_DIR` riêng cho từng lần chạy. Mặc định có sáu hệ thống và tập 30 SAFE + 10 CONTROVERSIAL.

BookSum API cần được cấu hình với OCR adapter, chẳng hạn đặt `ocr_executable: marker_single` trong YAML trước khi người vận hành khởi động API. Runner kiểm thử API hiện có và không quản lý vòng đời dịch vụ.

```bash
export OUT_DIR=benchmarks/safe_baselines/results/booksum_eval_v2
export THINK_SERVER=http://localhost:8180
export DECIDER_URL=http://localhost:8300
export BOOKSUM_API_URL=http://localhost:8000
export EXPECTED_MODEL=summ-8b
export BGE_M3_PATH=/path/to/bge-m3
export TEXT_PDF=/path/to/text-layer.pdf
export SCAN_PDF=/path/to/scan.pdf
bash benchmarks/safe_baselines/run_b200_suite.sh --phase full
```

Sau khi chạy xong, tải `${OUT_DIR}_snapshot.tar.gz` và `${OUT_DIR}_snapshot.tar.gz.sha256` về máy cá nhân. Kiểm tra checksum tại thư mục tải, giải nén và chạy Luna qua `judge_local.sh`. Có thể dùng `LUNA_BACKEND=openai` và `OPENAI_API_KEY`, hoặc `LUNA_MOCK=1` để kiểm tra luồng offline.

```bash
sha256sum -c booksum_eval_v2_snapshot.tar.gz.sha256
tar -xzf booksum_eval_v2_snapshot.tar.gz
OUT_DIR=/path/to/booksum_eval_v2 KIND=production bash benchmarks/safe_baselines/judge_local.sh
```

Để smoke-test, dùng `--profile smoke` và `OUT_DIR` riêng. Chạy lại cùng lệnh để tiếp tục các mẫu lỗi hoặc thiếu. Các kết quả chỉ được đóng gói sau khi kiểm tra inference, BGE, judge bundle và 7 ca API.

## 2. Chấm bằng GPT Luna & Tính lại Metric Offline (không cần GPU)
Sau khi tải và giải nén `judge_bundle.tar.gz` về máy:
```bash
export OPENAI_API_KEY="sk-..."
python3 -B benchmarks/safe_baselines/luna_judge.py \
  --bundle-dir ./judge_bundle \
  --base-url https://api.openai.com/v1 \
  --model gpt-6-luna \
  --concurrency 6
```
Nếu sau này phát sinh metric deterministic mới trong `metrics.py`, chạy trên thư mục kết quả mà **không cần chạy lại B200**:
```bash
python3 -B benchmarks/safe_baselines/recompute_metrics.py \
  --out-dir benchmarks/safe_baselines/results/b200_full
```

## 3. Smoke-test trên máy T4 cục bộ
Terminal 1 (`myenv`):
```bash
/home/tuantb/miniconda3/envs/myenv/bin/python -B benchmarks/safe_baselines/t4_local_server.py --port 18001
```
Terminal 2:
```bash
python3 -B benchmarks/safe_baselines/run_eval.py \
  --limit 2 --systems summ_infer,anhha_think,anhha_acc \
  --summ-infer-server http://127.0.0.1:18001 --summ-infer-model Qwen/Qwen3-4B \
  --anhha-server http://127.0.0.1:18001 --anhha-model Qwen/Qwen3-4B \
  --max-tokens 1024 --out-dir benchmarks/safe_baselines/results/t4_smoke
```
