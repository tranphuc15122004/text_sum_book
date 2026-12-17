#!/usr/bin/env bash
# Train đầu EAGLE-3 (ALGO=eagle3, mặc định) hoặc draft DFlash (ALGO=dflash) cho một model tóm tắt (Qwen3 8B / 14B của
# summ_agent_rl) bằng thư viện speculators (vllm-project), chế độ ONLINE (hidden state lấy trực tiếp từ vLLM khi train -> không cần hàng TB đĩa như chế độ offline).
#
#   TARGET=/path/14b/hf NAME=14b PROMPTS="/path/data_mix/2026-11-v2_vn/sft_train.parquet" \
#   SPEC_REPO=/path/speculators bash eagle/run_eagle.sh all
#
# Bước (đối số đầu): setup | gen | train | all (= gen + train; setup chạy riêng một lần)
#   setup  tạo 2 môi trường riêng (KHÔNG đụng môi trường train/serve hiện tại):
#            $VENV_SPEC: speculators (cài từ mã nguồn $SPEC_REPO)
#            $VENV_VLLM: vllm >= 0.27.1 (speculators cần để lấy hidden state)
#   gen    serve TARGET bằng vLLM sẵn có (0.24) trên GPU_GEN, sinh câu trả lời on-policy -> $WORK/target_responses.jsonl
#   train  bật vLLM (venv mới, có worker trích hidden state) trên GPU_VLLM, prepare-data, train trên GPU_TRAIN
# Biến (mặc định):
#   NAME=model  WORK=eagle_work/$NAME  N=10000 (số mẫu)  SEQ=8192  EPOCHS=5  DRAFT_VOCAB=32000
#   GPU_GEN=0  GPU_VLLM=0  GPU_TRAIN=1  MEM_GEN=0.85  MEM_VLLM=0.6   (tỉ lệ trên TỔNG bộ nhớ GPU mà nvidia-smi thấy)
#   Một GPU duy nhất (vd phần 100 GB của một B200): GPU_TRAIN=0, MEM_GEN/MEM_VLLM nhỏ lại, SEQ=4096 nếu thiếu bộ nhớ
#   VENV_SPEC=$HOME/venvs/speculators  VENV_VLLM=$HOME/venvs/vllm_new
# DFlash (ALGO=dflash): draft khuếch tán theo khối, đoán BLOCK-1 token trong MỘT lượt chạy. Kết quả ở $WORK/ckpt_dflash.
#   BLOCK=8  DF_LAYERS=5 (số lớp draft)  LR=3e-4  ANCHORS=3072
#   TARGET_LAYERS="2 18 33" (lớp model đích lấy hidden state; mặc định tự tính 2, L/2, L-3 từ config: 8B -> 2 18 33, 14B -> 2 20 37)
# ALGO=dflash2 (thử nghiệm): thêm tích chập cục bộ + bộ chọn ứng viên; chỉ vocab đầy đủ. vLLM 0.34 serve qua method
#   "dflash" (tự nhận kiến trúc DFlash2DraftModel từ speculators_config); bench_spec.sh / serve_models.sh tự xử lý.
#   Dùng chung target_responses.jsonl và prep/ với EAGLE trong cùng WORK; tăng N rồi chạy lại thì gen sinh tiếp phần thiếu.
set -euo pipefail
STEP=${1:-all}
HERE=$(cd "$(dirname "$0")" && pwd)
[ "$STEP" = setup ] || : "${TARGET:?đặt TARGET = model đích (HF)}"
NAME=${NAME:-model}; WORK=${WORK:-eagle_work/$NAME}; mkdir -p "$WORK"
N=${N:-10000}; SEQ=${SEQ:-8192}; EPOCHS=${EPOCHS:-5}; DRAFT_VOCAB=${DRAFT_VOCAB:-32000}; BLOCK=${BLOCK:-8}
GPU_GEN=${GPU_GEN:-0}; GPU_VLLM=${GPU_VLLM:-0}; GPU_TRAIN=${GPU_TRAIN:-1}; MEM_VLLM=${MEM_VLLM:-0.6}
VENV_SPEC=${VENV_SPEC:-$HOME/venvs/speculators}; VENV_VLLM=${VENV_VLLM:-$HOME/venvs/vllm_new}
ALGO=${ALGO:-eagle3}
VLLM_PY=$VENV_VLLM/bin/python; [ -x "$VLLM_PY" ] || VLLM_PY=$VENV_VLLM/bin/python3  # VENV_VLLM=/usr (vLLM hệ thống) chỉ có python3
case $ALGO in eagle3) CKPT=$WORK/ckpt ;; dflash|dflash2|dspark) CKPT=$WORK/ckpt_$ALGO ;; *) echo "ALGO phải là eagle3 | dflash"; exit 1 ;; esac

wait_up() {  # wait_up <cổng> <pid> <log>
  local t=0
  until curl -s "localhost:$1/v1/models" > /dev/null; do
    sleep 5; t=$((t + 5))
    kill -0 "$2" 2>/dev/null || { echo "LỖI: vLLM dừng khi khởi động, xem $3"; tail -15 "$3"; exit 1; }
    [ $t -lt 1200 ] || { echo "quá 20 phút chưa sẵn sàng: $3"; exit 1; }
  done
}

if [ "$STEP" = setup ]; then
  : "${SPEC_REPO:?đặt SPEC_REPO = thư mục mã nguồn speculators (git clone / tải zip ở máy có mạng rồi chép sang)}"
  python3 -m venv "$VENV_SPEC" && "$VENV_SPEC/bin/pip" install -U pip && "$VENV_SPEC/bin/pip" install -e "$SPEC_REPO"
  python3 -m venv "$VENV_VLLM" && "$VENV_VLLM/bin/pip" install -U pip && "$VENV_VLLM/bin/pip" install "vllm>=0.27.1"
  "$VENV_SPEC/bin/speculators" --help | head -20
  "$VENV_VLLM/bin/python" -c "import vllm; print('vllm', vllm.__version__)"
  exit 0
fi

if [ "$STEP" = gen ] || [ "$STEP" = all ]; then
  : "${PROMPTS:?đặt PROMPTS = parquet prompt (vd data_mix/<tháng>/sft_train.parquet)}"
  echo "=== gen: serve $TARGET (vLLM sẵn có) trên GPU $GPU_GEN"
  CUDA_VISIBLE_DEVICES=$GPU_GEN vllm serve "$TARGET" --served-model-name target --port 8001 --dtype bfloat16 \
    --gpu-memory-utilization "${MEM_GEN:-0.85}" --max-model-len "$((SEQ + 1024))" > "$WORK/vllm_gen.log" 2>&1 &
  pid=$!; wait_up 8001 $pid "$WORK/vllm_gen.log"
  python3 "$HERE/gen_eagle_data.py" --prompts $PROMPTS --server http://localhost:8001 --model target \
    --n "$N" --out "$WORK/target_responses.jsonl" ${GEN_ARGS:-}
  kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true; sleep 10  # vLLM đã tự dừng thì kill lỗi -> không để set -e thoát im lặng
fi

if [ "$STEP" = train ] || [ "$STEP" = all ]; then
  : "${SPEC_REPO:?đặt SPEC_REPO (cần scripts/launch_vllm.py của speculators)}"
  SPEC="$VENV_SPEC/bin/speculators"
  HS_ARGS=(); ALGO_ARGS=(--draft-vocab-size "$DRAFT_VOCAB")
  [ "$ALGO" = dflash2 ] && ALGO_ARGS=()  # DFlash2: chỉ hỗ trợ vocab đầy đủ của model đích
  if [ "$ALGO" != eagle3 ]; then
    "$SPEC" train --help 2>&1 | grep -q -- "--block-size" || {
      echo "LỖI: bản speculators này chưa có DFlash (cần >= 0.5.0): cập nhật mã nguồn ở máy có mạng, chép đè $SPEC_REPO,"
      echo "     rồi: $VENV_SPEC/bin/pip install -e $SPEC_REPO"; exit 1; }
    if [ -z "${TARGET_LAYERS:-}" ]; then
      L=$(python3 -c "import json,sys; c=json.load(open(sys.argv[1]+'/config.json')); print(c.get('num_hidden_layers') or c['text_config']['num_hidden_layers'])" "$TARGET")
      TARGET_LAYERS="2 $((L / 2)) $((L - 3))"
    fi
    echo "=== $ALGO: lớp đích $TARGET_LAYERS, block $BLOCK -> đoán $((BLOCK - 1)) token/lượt"
    HS_ARGS=(--target-layer-ids $TARGET_LAYERS)
    ALGO_ARGS+=(--speculator-type "$ALGO" --block-size "$BLOCK" --max-anchors "${ANCHORS:-3072}" --num-layers "${DF_LAYERS:-5}"
                --target-layer-ids $TARGET_LAYERS --lr "${LR:-3e-4}")
  fi
  "$SPEC" train --help 2>&1 | grep -q -- "--on-generate" && ALGO_ARGS+=(--on-generate delete)  # không giữ hidden state trên đĩa

  echo "=== train ($ALGO): vLLM trích hidden state ($VENV_VLLM) trên GPU $GPU_VLLM"
  CUDA_VISIBLE_DEVICES=$GPU_VLLM "$VLLM_PY" "$SPEC_REPO/scripts/launch_vllm.py" "$TARGET" ${HS_ARGS[@]+"${HS_ARGS[@]}"} \
    -- --port 8000 --gpu-memory-utilization "$MEM_VLLM" --max-model-len "$((SEQ + 512))" > "$WORK/vllm_hs_$ALGO.log" 2>&1 &
  pid=$!; wait_up 8000 $pid "$WORK/vllm_hs_$ALGO.log"
  trap 'kill $pid 2>/dev/null || true' EXIT
  # prep dùng chung giữa các ALGO; làm lại nếu target_responses.jsonl mới hơn (vd vừa tăng N)
  if [ ! -f "$WORK/prep/dataset_info.json" ] || [ "$WORK/target_responses.jsonl" -nt "$WORK/prep/dataset_info.json" ]; then
    rm -rf "$WORK/prep"
    "$SPEC" prepare-data --model "$TARGET" --data "$WORK/target_responses.jsonl" --output "$WORK/prep" --seq-length "$SEQ" \
      --render-endpoint http://localhost:8000 --no-skip-token-freq
  fi
  echo "  $(wc -l < "$WORK/target_responses.jsonl") mẫu train"
  CUDA_VISIBLE_DEVICES=$GPU_TRAIN "$SPEC" train \
    --verifier-name-or-path "$TARGET" --data-path "$WORK/prep" --save-path "$CKPT" \
    --epochs "$EPOCHS" --total-seq-len "$SEQ" "${ALGO_ARGS[@]}" \
    --vllm-endpoint http://localhost:8000/v1 --on-missing generate ${TRAIN_ARGS:-}
  echo "xong: $CKPT/checkpoint_best"
  if [ "$ALGO" = eagle3 ]; then
    echo "đo: BIG=$TARGET EAGLES=$CKPT/checkpoint_best NGRAM=0 K=\"3 5\" DOCS=... bash bench_spec.sh"
  else
    echo "đo: BIG=$TARGET DFLASHES=$CKPT/checkpoint_best NGRAM=0 DOCS=... bash bench_spec.sh  (số token đoán + method đọc từ checkpoint)"
  fi
fi
