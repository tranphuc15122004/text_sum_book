#!/usr/bin/env bash
# Khởi động các server vLLM cho từng cỡ model trên CÙNG một GPU (lần lượt, chờ sẵn sàng rồi mới bật cái tiếp).
#   MODEL_0_6B=/path/0.6b_hf MODEL_1_7B=/path/1.7b_hf MODEL_4B=/path/4b_hf MODEL_8B=/path/8b_hf MODEL_14B=/path/14b_hf
#   [MODEL_20B=/path/gpt-oss-20b_hf] [MODEL_8B_AGENT=/path/agent_hf] [MODEL_GENERAL=/path/qwen3_8b_goc] bash serve_models.sh
#   bash serve_models.sh stop
# Bỏ trống biến nào thì không bật model đó. Tỉ lệ bộ nhớ mặc định cho GPU ~180 GB; GPU chia phần (~110 GB) nên tăng
# MEM_8B lên ~0.5. Tổng các tỉ lệ phải < 0.95. Cổng/tên khớp với models.json.
#
# Speculative decoding (tăng tốc, KHÔNG đổi chất lượng) — mỗi model một biến SPEC_<CỠ>:
#   SPEC_8B=ngram                      đoán trước bằng n-gram lấy từ chính văn bản đầu vào (không tốn VRAM)
#   SPEC_8B=/path/0.6b_hf              dùng model nhỏ cùng họ (đã train cùng framework) làm draft
#   SPEC_8B=suffix                     suffix decoding (cần arctic-inference)
#   SPEC_8B=/path/ckpt_dflash/checkpoint_best   draft DFlash / đầu EAGLE-3 (eagle/run_eagle.sh): tự nhận loại và số token
#                                      đoán từ speculators_config trong config.json (DFlash 8B: k=7, nhanh nhất hiện có)
#   Có SPEC thì tự thêm --max-num-batched-tokens 16384 (BATCHED_TOKENS=...); văn bản rất dài + tải cao nên MEM_8B cao (~0.9 nếu
#   GPU chỉ chạy 8B) để KV đủ chỗ: thiếu KV -> yêu cầu phải chờ, DFlash mất gần hết lợi thế.
#   SPEC_K=4 (số token đoán mỗi bước, chung), SPEC_K_8B=... ghi đè riêng từng model
#   Ví dụ: MODEL_8B=... SPEC_8B=$MODEL_0_6B MODEL_14B=... SPEC_14B=$MODEL_1_7B bash serve_models.sh
# Đo hiệu quả trước khi bật cố định: bash bench_spec.sh (xem README, mục Speculative decoding).
#
# gpt-oss-20b (MODEL_20B, cổng 8120, tên summ-20b): cần `export TIKTOKEN_ENCODINGS_BASE=<thư mục o200k_base.tiktoken>`
#   (vocab harmony, máy offline); MoE bf16 dùng --moe-backend triton (MOE_BACKEND_20B=triton mặc định, =auto để để vLLM tự
#   chọn: FlashInfer CUTLASS từng cho đầu ra rác). Client tự đặt reasoning_effort theo models.json (mặc định "low" như lúc train).
#
# System One (mô hình quyết định của jev_decide, cổng 8300, khoá "decider" trong models.json): đặt DECIDER_MODEL
#   DECIDER_MODEL=export/jev-8b-r2 (đường dẫn tương đối tính từ JEV_DIR, hoặc tuyệt đối)
#   JEV_DIR=/workspace/storage-shared/nlp/users/dungdx4/JEV/jev_decide (mặc định), DECIDER_GPU (mặc định = GPU),
#   DECIDER_PORT=8300. Không phải vLLM: PyTorch dùng ~18-22 GB cho model 8B (trọng số bf16 + activation).
#   DECIDER_MEM=0.15 (mặc định): trần bộ nhớ của System One = tỉ lệ GPU (0.15 x 180 GB = 27 GB); khác vLLM, không
#   giữ chỗ trước, chỉ chặn không cho vượt (batch cần nhiều hơn -> lỗi riêng yêu cầu đó, không lấn sang vLLM).
#   Chung GPU: tổng DECIDER_MEM + các MEM_* < 0.95. DECIDER_MAX_BATCH=16 (số yêu cầu gộp một lượt; văn bản rất dài
#   mà báo hết bộ nhớ thì hạ xuống 8 hoặc 4). Bật TRƯỚC các model vLLM. Log in bộ nhớ thật sau khởi động.
#   Log: $LOGDIR/decider.log. Không đặt DECIDER_MODEL -> không bật (summ_infer chạy bằng luật như cũ).
#
# Ngữ cảnh dài: model đã train YaRN (run_long_sft.sh) tự mang cấu hình trong config.json, chỉ cần nâng độ dài:
#   MAXLEN_8B=65536 (riêng từng model; mặc định MAX_MODEL_LEN=32000). Có thể truyền cờ thêm cho vLLM qua VLLM_EXTRA_ARGS
#   (vd VLLM_EXTRA_ARGS="--attention-backend FLASH_ATTN" hoặc "--kv-cache-dtype fp8").
set -euo pipefail
LOGDIR=${LOGDIR:-./serve_logs}; mkdir -p "$LOGDIR"
GPU=${GPU:-0}
DECIDER_PORT=${DECIDER_PORT:-8300}
if [ "${1:-}" = stop ]; then
  pkill -f "vllm serve" || true
  pkill -f "scripts/serve.py .*--port $DECIDER_PORT" || true
  echo "đã dừng các server vLLM và System One"; exit 0
fi

spec_json() {  # spec_json <ngram | đường dẫn draft> <k> -> JSON cho --speculative-config
  local v=${1%/} k=$2
  if [ "$v" = ngram ]; then
    echo "{\"method\":\"ngram\",\"num_speculative_tokens\":$k,\"prompt_lookup_min\":${NGRAM_MIN:-2},\"prompt_lookup_max\":${NGRAM_MAX:-5}}"
  elif [ "$v" = suffix ]; then
    echo "{\"method\":\"suffix\",\"num_speculative_tokens\":$k}"
  else
    [ -f "$v/config.json" ] || { echo "SPEC: không thấy $v/config.json" >&2; exit 1; }
    local sc; sc=$(python3 - "$v/config.json" <<'EOF2'
import json, sys
c = json.load(open(sys.argv[1])).get("speculators_config") or {}
pm = (c.get("proposal_methods") or [{}])[0]
print(c.get("algorithm", ""), pm.get("speculative_tokens", ""))
EOF2
)
    local algo=${sc% *} st=${sc#* }
    case $algo in
      dflash*|dspark) echo "{\"model\":\"$v\",\"num_speculative_tokens\":${st:-$k},\"method\":\"dflash\"}" ;;  # k gắn với block lúc train
      eagle3) echo "{\"model\":\"$v\",\"num_speculative_tokens\":$k,\"method\":\"eagle3\"}" ;;
      *) echo "{\"model\":\"$v\",\"num_speculative_tokens\":$k,\"draft_tensor_parallel_size\":1}" ;;
    esac
  fi
}

start() {  # start <tên> <đường dẫn> <cổng> <tỉ lệ bộ nhớ> <spec: rỗng|ngram|draft> <k> [cờ thêm...]
  local name=$1 path=${2%/} port=$3 mem=$4 spec=$5 k=$6; shift 6
  local key; key=$(echo "${name#summ-}" | tr 'a-z.-' 'A-Z__')   # summ-8b -> 8B, summ-1.7b -> 1_7B
  local mlen_var="MAXLEN_$key"; local mlen=${!mlen_var:-${MAX_MODEL_LEN:-32000}}
  [ -n "$path" ] || return 0
  local sp=()
  if [ -n "$spec" ]; then
    sp=(--speculative-config "$(spec_json "$spec" "$k")")
    # speculative: mỗi yêu cầu chiếm K+1 token/bước trong ngân sách token -> nâng ngân sách để prefill văn bản dài không
    # chặn decode (vbpl 8k âm tiết, c=32: DFlash 1.5x -> 3.6x). Ghi đè: BATCHED_TOKENS=..., BATCHED_TOKENS=0 để tắt.
    [ "${BATCHED_TOKENS:-16384}" = 0 ] || [[ " $* " == *" --max-num-batched-tokens "* ]] || sp+=(--max-num-batched-tokens "${BATCHED_TOKENS:-16384}")
  fi
  local extra=()
  if [ -n "${VLLM_EXTRA_ARGS:-}" ]; then read -r -a extra <<< "$VLLM_EXTRA_ARGS"; fi
  echo "-> $name: $path (cổng $port, gpu-memory-utilization $mem${spec:+, speculative: $spec k=$k}${VLLM_EXTRA_ARGS:+, extra: $VLLM_EXTRA_ARGS})"
  CUDA_VISIBLE_DEVICES=$GPU nohup vllm serve "$path" --served-model-name "$name" --port "$port" --dtype bfloat16 \
    --gpu-memory-utilization "$mem" --max-model-len "$mlen" "${sp[@]}" ${extra[@]+"${extra[@]}"} "$@" > "$LOGDIR/$name.log" 2>&1 &
  local t=0
  until curl -s "localhost:$port/v1/models" > /dev/null; do
    sleep 5; t=$((t + 5))
    if ! pgrep -f "port $port" > /dev/null; then echo "   LỖI: $name dừng khi khởi động, xem $LOGDIR/$name.log"; tail -5 "$LOGDIR/$name.log"; exit 1; fi
    if [ $t -ge 900 ]; then echo "   quá 15 phút chưa sẵn sàng: $LOGDIR/$name.log"; exit 1; fi
  done
  echo "   sẵn sàng sau ${t}s"
}
start_decider() {  # System One của jev_decide (PyTorch, không phải vLLM)
  [ -n "${DECIDER_MODEL:-}" ] || return 0
  local jev=${JEV_DIR:-/workspace/storage-shared/nlp/users/dungdx4/JEV/jev_decide}
  local m=$DECIDER_MODEL; [[ $m = /* ]] || m=$jev/$m
  [ -f "$jev/scripts/serve.py" ] || { echo "   LỖI: không thấy $jev/scripts/serve.py (đặt JEV_DIR)"; exit 1; }
  [ -f "$m/quyet_config.json" ] || { echo "   LỖI: $m không phải bản export của jev_decide (thiếu quyet_config.json)"; exit 1; }
  if curl -s "localhost:$DECIDER_PORT/health" > /dev/null; then echo "-> System One đã chạy sẵn ở cổng $DECIDER_PORT"; return 0; fi
  echo "-> System One: $m (cổng $DECIDER_PORT, GPU ${DECIDER_GPU:-$GPU}, trần bộ nhớ ${DECIDER_MEM:-0.15})"
  local log; log=$(cd "$LOGDIR" && pwd)/decider.log
  ( cd "$jev" && CUDA_VISIBLE_DEVICES=${DECIDER_GPU:-$GPU} nohup python3 scripts/serve.py --model "$m" --device cuda:0 \
      --port "$DECIDER_PORT" --gpu_memory_fraction "${DECIDER_MEM:-0.15}" --max_batch "${DECIDER_MAX_BATCH:-16}" \
      > "$log" 2>&1 & )
  local t=0
  until curl -s "localhost:$DECIDER_PORT/health" > /dev/null; do
    sleep 5; t=$((t + 5))
    if ! pgrep -f "scripts/serve.py .*--port $DECIDER_PORT" > /dev/null; then
      echo "   LỖI: System One dừng khi khởi động, xem $log"; tail -5 "$log"; exit 1; fi
    if [ $t -ge 900 ]; then echo "   quá 15 phút chưa sẵn sàng: $log"; exit 1; fi
  done
  echo "   sẵn sàng sau ${t}s ($(grep -o 'GPU [0-9]*: .*' "$log" | tail -1))"
}
K=${SPEC_K:-4}
start_decider   # trước vLLM: vLLM giữ bộ nhớ theo tỉ lệ, System One cần chỗ riêng
# bật model lớn trước (cần nhiều bộ nhớ liên tục nhất)
start summ-14b      "${MODEL_14B:-}"      8114 "${MEM_14B:-0.45}"      "${SPEC_14B:-}" "${SPEC_K_14B:-$K}"
MOE20=()
if [ -n "${MODEL_20B:-}" ]; then
  [ -n "${TIKTOKEN_ENCODINGS_BASE:-}" ] || echo "   CẢNH BÁO: chưa export TIKTOKEN_ENCODINGS_BASE -> vLLM sẽ cố tải vocab harmony và lỗi khi offline"
  mb=${MOE_BACKEND_20B:-triton}
  if [ "$mb" != auto ]; then
    if vllm serve --help=all 2>/dev/null | grep -q -- "--moe-backend"; then MOE20=(--moe-backend "$mb")
    else echo "   vLLM này không có --moe-backend: để vLLM tự chọn backend MoE, kiểm tra kỹ đầu ra của summ-20b"; fi
  fi
fi
start summ-20b      "${MODEL_20B:-}"      8120 "${MEM_20B:-0.45}"      "${SPEC_20B:-}" "${SPEC_K_20B:-$K}" ${MOE20[@]+"${MOE20[@]}"}
start summ-8b       "${MODEL_8B:-}"       8180 "${MEM_8B:-0.35}"       "${SPEC_8B:-}"  "${SPEC_K_8B:-$K}"
start summ-8b-agent "${MODEL_8B_AGENT:-}" 8181 "${MEM_8B_AGENT:-0.25}" ""              "$K" \
  --enable-auto-tool-choice --tool-call-parser hermes
start summ-general  "${MODEL_GENERAL:-}"  8190 "${MEM_GENERAL:-0.3}"   "${SPEC_GENERAL:-}" "$K"  # model chat tổng quát
start summ-4b       "${MODEL_4B:-}"       8104 "${MEM_4B:-0.2}"        "${SPEC_4B:-}"  "${SPEC_K_4B:-$K}"
start summ-1.7b     "${MODEL_1_7B:-}"     8117 "${MEM_1_7B:-0.12}"     "${SPEC_1_7B:-}" "$K"
start summ-0.6b     "${MODEL_0_6B:-}"     8106 "${MEM_0_6B:-0.08}"     ""              "$K"
[ -z "${DECIDER_MODEL:-}" ] || echo "System One: curl -s localhost:$DECIDER_PORT/health"
echo "xong. Kiểm tra: python -c \"from summ_agent.service import SummService; print(SummService('models.json').status())\""
