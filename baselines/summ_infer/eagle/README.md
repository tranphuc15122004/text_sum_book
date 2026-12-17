# Train draft cho speculative decoding: DFlash (khuyến nghị), EAGLE-3, DFlash2

Dùng [speculators](https://github.com/vllm-project/speculators) (vllm-project, >= 0.5.0 cho DFlash / DFlash2), chế độ
ONLINE: hidden state lấy trực tiếp từ vLLM lúc train, không lưu ra đĩa. Một script cho cả ba: `eagle/run_eagle.sh`
(`ALGO=dflash | eagle3 | dflash2`). Kết quả đo: xem README chính, mục Speculative decoding.

| | DFlash | EAGLE-3 | DFlash2 |
|---|---|---|---|
| Cách đoán | cả khối 7 token trong 1 lượt (khuếch tán theo khối) | K token tuần tự | như DFlash + tích chập cục bộ + bộ chọn ứng viên |
| 8B, accept (book ngắn / dài) | 6,5 / 3,45 | ~2,3 / ~2,0 (2k mẫu) | 6,2 / 3,5 |
| Tăng tốc 8B | 2,6-5,3x | 0,6-1,0x | ngang hoặc chậm hơn DFlash |
| Vocab draft | 32k (rút gọn) | 32k | đầy đủ 151k (tốn bộ nhớ) |

## 0. Chuẩn bị (một lần)
1. Ở máy có mạng: tải mã nguồn speculators mới (zip / git clone), chép sang server.
2. Venv cho speculators trên ổ dùng chung (không mất khi đổi docker); dùng lại torch của image:
   ```bash
   VS=/workspace/storage-shared/nlp/users/<bạn>/venvs/speculators
   python3 -m venv --system-site-packages $VS && $VS/bin/pip install -e <speculators>
   $VS/bin/speculators train --help | grep -E "block-size|speculator-type|selector-top-k"   # phải có
   ```
   vLLM để trích hidden state: dùng luôn vLLM 0.34 của image (`VENV_VLLM=/usr`). Lệnh `setup` của script tạo cả 2 venv
   nếu cần (`VENV_SPEC`, `VENV_VLLM`).

## 1. Train DFlash cho một model
```bash
VS=...; M=<.../global_step_X/hf>
nohup env ALGO=dflash TARGET=$M NAME=8b PROMPTS=<summ_agent_rl>/data_mix/<tháng>/sft_train.parquet N=20000 EPOCHS=3 \
  SPEC_REPO=<speculators> VENV_SPEC=$VS VENV_VLLM=/usr GPU_GEN=0 GPU_VLLM=0 GPU_TRAIN=0 MEM_VLLM=0.35 \
  bash eagle/run_eagle.sh all > eagle_work/8b/train_dflash.log 2>&1 &
```
- `gen`: serve model đích, sinh N câu trả lời think **của chính model** (on-policy, lấy đều các nhóm nhiệm vụ) ->
  `eagle_work/<NAME>/target_responses.jsonl`; chạy lại / tăng N thì sinh tiếp phần thiếu. 8B và 14B: ~1 giờ cho 20k.
- `train`: vLLM trích hidden state ở các lớp `2, L/2, L-3` (8B: 2 18 33; 14B: 2 20 37), `prepare-data` (dùng lại nếu
  dữ liệu không đổi), train draft 5 lớp, khối 8. 8B: ~4-5 giờ cho 20k x 3 epoch; 14B: ~8-10 giờ (một GPU).
- Một GPU: `GPU_GEN=GPU_VLLM=GPU_TRAIN=0`, `MEM_VLLM` 0.35 (8B) / 0.4 (14B). Hai GPU: `GPU_TRAIN=1`.
- Theo dõi: `grep -oE "val/eal_epoch=[0-9.]+|position_7_acc_epoch=[0-9.]+" <log>`. Tham chiếu 8B, 20k mẫu:
  eal 5,48 / 5,95 / 6,10, vị trí 7: 0,61 (2k mẫu chỉ được eal 4,0).
- Log vLLM đầy dòng `POST /v1/completions 200 OK` là bình thường (lấy hidden state); tiến độ xem ở log của script.
- Kết quả: `eagle_work/<NAME>/ckpt_dflash/checkpoint_best` (chọn theo val loss). Thư mục `0, 1, 2` = từng epoch;
  `epochN_end` = trạng thái train để chạy tiếp, không dùng để serve. Chép sang chỗ cố định cạnh model:
  `cp -rL eagle_work/8b/ckpt_dflash/checkpoint_best/. <.../global_step_X/dflash/>`.
- Biến: `BLOCK=8`, `DF_LAYERS=5`, `LR=3e-4`, `ANCHORS=3072`, `TARGET_LAYERS`, `SEQ=8192`, `GEN_ARGS` (vd
  `--max_tokens 6144`), `TRAIN_ARGS`.

## 2. Đo và dùng
```bash
VLLM_USE_V2_MODEL_RUNNER=1 BIG=$M DFLASHES=eagle_work/8b/ckpt_dflash/checkpoint_best NGRAM=1 K=4 \
MEM=0.92 EXTRA_ARGS="--max-num-batched-tokens 16384" DOCS=<thư mục .txt> N=30 CONC=1,8,32 OUT=bench_out/8b bash bench_spec.sh
MODEL_8B=$M SPEC_8B=<thư mục draft> MEM_8B=0.9 bash serve_models.sh
```
Trước khi dùng cố định: đánh giá ROUGE với nhãn vàng (Vietnews / Book) giữa base và DFlash (`--temperature 0`).

## 3. EAGLE-3 (không khuyến nghị)
`ALGO=eagle3` (mặc định của script), kết quả ở `ckpt/`; đo bằng `EAGLES=<ckpt>`. Với 2k mẫu chậm hơn base (accept ~2,
vòng đoán ~11 ms).

## 4. DFlash2 (thử nghiệm, không khuyến nghị)
`ALGO=dflash2` dùng lại dữ liệu và `prep/` của cùng `NAME`; vocab đầy đủ nên OOM với `ANCHORS=3072` trên GPU 110 GB ->
`ANCHORS=1536 MEM_VLLM=0.25`. `checkpoint_best` chọn theo loss (có thể không phải epoch có eal cao nhất) -> so eal từng
epoch, dùng thư mục epoch tương ứng (`ckpt_dflash2/2`). Kết quả 8B: eal val 6,31 so với 6,10, accept đo thật +0,1-0,25,
nhưng mỗi vòng đắt hơn -> tốc độ ngang hoặc chậm hơn DFlash.

## Lỗi đã gặp
- `No CUDA GPUs are available` lúc train: container chỉ có 1 GPU -> `GPU_TRAIN=0`.
- `/usr/bin/python: No such file`: dùng bản script mới (tự dùng `python3`).
- Bước gen xong mà train không chạy: bản cũ thoát âm thầm ở `kill` khi vLLM đã tự dừng -> dùng bản mới, hoặc chạy lại
  bước `train`.
- Cập nhật script khi job đang chạy: KHÔNG `cp` đè `run_eagle.sh` (bash đọc dần file) -> dùng `rsync -a` hoặc chờ xong.
