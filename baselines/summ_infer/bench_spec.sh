#!/usr/bin/env bash
# So sánh tốc độ một model lớn KHÔNG dùng / CÓ dùng speculative decoding, trên cùng GPU, cùng bộ văn bản.
# Lần lượt serve từng cấu hình (một mình trên GPU), đo bằng bench_speed.py, tắt, rồi in bảng so sánh.
#
#   BIG=/path/8b_hf DRAFTS="/path/0.6b_hf /path/1.7b_hf" DOCS=/path/thu_muc_txt \
#   N=30 CONC=1,8,32 GPU=0 bash bench_spec.sh
#
# Văn bản chia theo độ dài (số âm tiết), mỗi nhóm N văn bản, đo riêng từng nhóm:
#   BUCKETS="ngan:0-800,vua:800-2500,dai:2500-6000" (mặc định); BUCKETS="" -> không chia nhóm.
#   Văn bản dài hơn nhóm cuối bị bỏ qua (gọi thẳng model, không qua chia đoạn long_doc của SummService).
#
# Cấu hình chạy: base (không speculative), ngram (nếu NGRAM=1, mặc định bật), suffix (SUFFIX=1, cần arctic-inference),
# mỗi draft trong DRAFTS với K token, mỗi đầu EAGLE-3 trong EAGLES (thư mục checkpoint_best của eagle/run_eagle.sh),
# mỗi draft DFlash trong DFLASHES (ALGO=dflash bash eagle/run_eagle.sh) với DFLASH_K token (mặc định 7 = block 8 - 1). Cấu hình đã có kết quả trong OUT được bỏ qua (FORCE=1 để đo lại).
#   K="3 5" -> thử nhiều số token đoán cho mỗi draft (mặc định 4).  REQUEST="tóm tắt khoảng 150 từ" -> cố định độ dài.
#   MEM=0.85 (tỉ lệ bộ nhớ), MAX_MODEL_LEN=32000, OUT=bench_out/<tên model>, EXTRA_ARGS="--max-num-seqs 64" (cờ vLLM thêm)
set -euo pipefail
: "${BIG:?đặt BIG = model chính (HF)}" "${DOCS:?đặt DOCS = thư mục .txt hoặc file .jsonl}"
HERE=$(cd "$(dirname "$0")" && pwd)
PORT=${PORT:-8199}; GPU=${GPU:-0}; MEM=${MEM:-0.85}; N=${N:-30}; BUCKETS=${BUCKETS-ngan:0-800,vua:800-2500,dai:2500-6000}; CONC=${CONC:-1,8,32}
PY=${PY:-python3}
nice_name() {  # tên ngắn cho một checkpoint: bỏ đuôi hf / actor / huggingface / global_step_N, rút gọn về cỡ model nếu có
  $PY - "$1" <<'EOF2'
import re, sys
from pathlib import Path
p = Path(sys.argv[1].rstrip("/"))
while p.name in ("hf", "actor", "huggingface") or re.fullmatch(r"global_step_\d+", p.name):
    p = p.parent
m = re.search(r"(\d+(?:\.\d+)?b)(?![a-z])", p.name.lower())
print(m.group(1) if m else re.sub(r"[^A-Za-z0-9_.-]", "_", p.name)[:40])
EOF2
}
OUT=${OUT:-bench_out/$(nice_name "$BIG")}; mkdir -p "$OUT"

serve_and_bench() {  # serve_and_bench <tag> [--speculative-config JSON]
  local tag=$1; shift
  if [ -f "$OUT/$tag.json" ] && [ "${FORCE:-0}" != 1 ]; then echo "=== $tag: đã có kết quả, bỏ qua (FORCE=1 để đo lại)"; return 0; fi
  echo "=== $tag: serve $BIG $*"
  CUDA_VISIBLE_DEVICES=$GPU vllm serve "${BIG%/}" --served-model-name bench --port "$PORT" --dtype bfloat16 \
    --gpu-memory-utilization "$MEM" --max-model-len "${MAX_MODEL_LEN:-32000}" ${EXTRA_ARGS:-} "$@" \
    > "$OUT/vllm_$tag.log" 2>&1 &
  local pid=$! t=0
  until curl -s "localhost:$PORT/v1/models" > /dev/null; do
    sleep 5; t=$((t + 5))
    if ! kill -0 $pid 2>/dev/null; then
      echo "   LỖI: vLLM dừng khi khởi động ($tag), xem $OUT/vllm_$tag.log:"; tail -8 "$OUT/vllm_$tag.log"; return 0
    fi
    if [ $t -ge 900 ]; then echo "   quá 15 phút chưa sẵn sàng ($tag)"; kill $pid; return 0; fi
  done
  $PY "$HERE/bench_speed.py" --server "http://localhost:$PORT" --model bench --docs "$DOCS" --n "$N" --buckets "$BUCKETS" \
    --concurrency "$CONC" --tag "$tag" --out "$OUT" ${REQUEST:+--request "$REQUEST"} || echo "   đo $tag lỗi"
  kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true
  while curl -s "localhost:$PORT/v1/models" > /dev/null; do sleep 2; done; sleep 5   # chờ giải phóng GPU
}

serve_and_bench base
for k in ${K:-4}; do
  if [ "${NGRAM:-1}" = 1 ]; then
    serve_and_bench "ngram_k$k" --speculative-config \
      "{\"method\":\"ngram\",\"num_speculative_tokens\":$k,\"prompt_lookup_min\":2,\"prompt_lookup_max\":5}"
  fi
  if [ "${SUFFIX:-0}" = 1 ]; then  # suffix decoding (cần gói arctic-inference); K lớn hơn ngram vẫn rẻ vì không chạy model
    # SUFFIX_OPTS: thêm trường JSON, vd '"suffix_decoding_max_cached_requests":0' (tắt bộ nhớ đệm giữa các yêu cầu);
    # SUFFIX_TAG: hậu tố tên cấu hình để không đè kết quả cũ (vd _nocache)
    serve_and_bench "suffix_k$k${SUFFIX_TAG:-}" --speculative-config \
      "{\"method\":\"suffix\",\"num_speculative_tokens\":$k${SUFFIX_OPTS:+,$SUFFIX_OPTS}}"
  fi
  for e in ${EAGLES:-}; do  # đầu EAGLE-3 đã train (eagle/run_eagle.sh)
    serve_and_bench "eagle3_$(nice_name "$(dirname "$(dirname "${e%/}")")")_k$k" --speculative-config \
      "{\"model\":\"${e%/}\",\"num_speculative_tokens\":$k,\"method\":\"eagle3\"}"
  done
  used=" "
  for d in ${DRAFTS:-}; do
    nm=$(nice_name "$d"); i=2; base_nm=$nm
    while [[ "$used" == *" $nm "* ]]; do nm="${base_nm}_$i"; i=$((i + 1)); done; used+="$nm "
    serve_and_bench "draft_${nm}_k$k" --speculative-config \
      "{\"model\":\"${d%/}\",\"num_speculative_tokens\":$k,\"draft_tensor_parallel_size\":1}"
  done
done
for d in ${DFLASHES:-}; do  # DFlash / DFlash2: method + số token đoán đọc từ speculators_config của checkpoint
  read -r alg st < <($PY - "${d%/}/config.json" <<'EOF2'
import json, sys
c = json.load(open(sys.argv[1])).get("speculators_config") or {}
print(c.get("algorithm") or "dflash", ((c.get("proposal_methods") or [{}])[0]).get("speculative_tokens") or 7)
EOF2
)
  [ "$alg" = dflash2 ] || alg=dflash   # tên cấu hình; vLLM chạy cả hai qua method "dflash" (kiến trúc đọc từ checkpoint)
  for k in ${DFLASH_K:-$st}; do
    serve_and_bench "${alg}_$(nice_name "$(dirname "$(dirname "${d%/}")")")_k$k" --speculative-config \
      "{\"model\":\"${d%/}\",\"num_speculative_tokens\":$k,\"method\":\"dflash\"}"
  done
done
echo; $PY "$HERE/bench_speed.py" --compare "$OUT" --baseline base | tee "$OUT/compare.txt"
echo "bảng so sánh: $OUT/compare.txt"
