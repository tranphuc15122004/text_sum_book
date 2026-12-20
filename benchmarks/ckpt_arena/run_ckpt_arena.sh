#!/usr/bin/env bash
# Checkpoint Arena uses externally managed model endpoints. It never manages servers.
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
HARNESS=benchmarks/safe_baselines
ARENA=benchmarks/ckpt_arena
OUT_DIR="${OUT_DIR:-$HARNESS/results/ckpt_arena_v1}"
BASE_8B_DIR="${BASE_8B_DIR:-}"
MODEL_SERVER="${MODEL_SERVER:-}"
MODEL_ID="${MODEL_ID:-}"
GPU="${GPU:-0}"
BGE_M3_PATH="${BGE_M3_PATH:-}"
BGE_PYTHON="${BGE_PYTHON:-python3}"
PHASE=run
PROFILE=full
while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    -h|--help)
      echo 'Usage: BASE_8B_DIR=... OUT_DIR=... MODEL_SERVER=... MODEL_ID=summ-8b bash benchmarks/ckpt_arena/run_ckpt_arena.sh [--phase prepare|run|score|snapshot] [--profile full|smoke]'
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ "$PROFILE" == full || "$PROFILE" == smoke ]] || { echo 'Invalid profile' >&2; exit 2; }
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
if [[ -n "$BASE_8B_DIR" ]]; then BASE_8B_DIR="$(cd "$BASE_8B_DIR" && pwd)"; fi
need_base() {
  [[ -n "$BASE_8B_DIR" && -f "$BASE_8B_DIR/manifest.json" && -f "$BASE_8B_DIR/run_meta.json" ]] || { echo 'BASE_8B_DIR must contain manifest.json and run_meta.json' >&2; exit 1; }
  [[ "$BASE_8B_DIR" != "$OUT_DIR" ]] || { echo 'BASE_8B_DIR and OUT_DIR must differ' >&2; exit 1; }
}
prepare() {
  need_base
  python3 -B "$HARNESS/validate_run.py" sources --out-dir "$OUT_DIR" --manifest "$BASE_8B_DIR/manifest.json"
  python3 - "$BASE_8B_DIR" "$OUT_DIR" "$PROFILE" <<'PY'
import hashlib, json, pathlib, shutil, sys
base, out = map(pathlib.Path, sys.argv[1:3]); profile = sys.argv[3]
manifest = base / 'manifest.json'; meta = base / 'run_meta.json'
fingerprint = {'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
               'run_meta_sha256': hashlib.sha256(meta.read_bytes()).hexdigest(), 'profile': profile}
path = out / 'arena_config.json'
if path.exists() and json.loads(path.read_text()) != fingerprint:
    raise SystemExit('Arena base or profile changed; use a new OUT_DIR')
path.write_text(json.dumps(fingerprint, indent=2) + '\n')
shutil.copy2(manifest, out / 'manifest_base.json')
shutil.copy2(meta, out / 'base_run_meta.json')
shutil.copytree(base / 'artifacts' / 'books', out / 'artifacts' / 'books', dirs_exist_ok=True)
PY
  python3 -B "$ARENA/build_perf_subset.py" --manifest "$OUT_DIR/manifest_base.json" --out "$OUT_DIR/perf_subset/perf_subset.json"
  python3 -B "$ARENA/build_perf_subset.py" --manifest "$OUT_DIR/manifest_base.json" --out "$OUT_DIR/smoke_subset/smoke_subset.json" --per-bucket 1 --n-controversial 2
  [[ -f "$OUT_DIR/perf_subset/warmup_book.json" ]] || { echo 'Missing separate warmup book' >&2; exit 1; }
}
check_endpoint() {
  [[ -n "$MODEL_SERVER" && -n "$MODEL_ID" ]] || { echo 'Set MODEL_SERVER and MODEL_ID' >&2; exit 1; }
  case "$MODEL_ID" in summ-8b|summ-4b|summ-1.7b|summ-0.6b) ;; *) echo "Unsupported model ID: $MODEL_ID" >&2; exit 1;; esac
  python3 - "$MODEL_SERVER" "$MODEL_ID" <<'PY'
import json, sys, urllib.request
server, model = sys.argv[1:]
with urllib.request.urlopen(server.rstrip('/') + '/v1/models', timeout=20) as response:
    ids = [row.get('id') for row in json.load(response).get('data', [])]
if model not in ids:
    raise SystemExit(f'Expected model {model!r}, endpoint returned {ids!r}')
body = json.dumps({'model': model, 'messages': [{'role': 'user', 'content': 'Say hello.'}], 'max_tokens': 16}).encode()
request = urllib.request.Request(server.rstrip('/') + '/v1/chat/completions', data=body, headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(request, timeout=120) as response:
    if not json.load(response).get('choices'):
        raise SystemExit('Model endpoint returned no choices')
PY
}
load_args() {
  mapfile -t META_ARGS < <(python3 - "$OUT_DIR/base_run_meta.json" <<'PY'
import json,sys
args=json.load(open(sys.argv[1]))['args']
for flag,key in [('--max-tokens','max_tokens'),('--temperature','temperature'),('--timeout','timeout'),('--chunk-words','chunk_words'),('--request','request')]:
    value=args.get(key)
    if value is not None and value != '': print(flag); print(value)
if args.get('enable_thinking'): print('--enable-thinking')
if args.get('v3_no_verify_conclusion'): print('--v3-no-verify-conclusion')
PY
)
}
run_eval_once() {
  local manifest="$1" modes="$2" concurrency="$3" dest="$4"
  local extra=()
  [[ -z "$BGE_M3_PATH" ]] || extra+=(--bge-m3-path "$BGE_M3_PATH")
  python3 -B "$HARNESS/run_eval.py" --manifest "$manifest" "${META_ARGS[@]}" --modes "$modes" --systems booksum_v3 \
    --summ-infer-server "$MODEL_SERVER" --summ-infer-model "$MODEL_ID" --v3-max-concurrency "$concurrency" \
    "${extra[@]}" --resume --out-dir "$dest" || return 1
  python3 -B "$HARNESS/validate_run.py" results --out-dir "$dest" --manifest "$manifest" --systems "booksum_v3:$MODEL_ID" --modes "$modes" --exact
}
run_eval() {
  local attempt
  for attempt in 1 2 3; do
    if run_eval_once "$@"; then return 0; fi
    echo "Evaluation incomplete, attempt $attempt/3" >&2
  done
  return 1
}
run_checkpoint() {
  prepare
  check_endpoint
  nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader >/dev/null || { echo "GPU $GPU unavailable for telemetry" >&2; exit 1; }
  load_args
  local full_modes='sequential,intro,aspect_auto,aspect_custom,query'
  local manifest="$OUT_DIR/manifest_base.json"
  if [[ "$PROFILE" == smoke ]]; then manifest="$OUT_DIR/smoke_subset/smoke_subset.json"; fi
  local model_dir="$OUT_DIR/checkpoints/$MODEL_ID"
  mkdir -p "$model_dir"
  curl -fsS "${MODEL_SERVER%/}/v1/models" > "$model_dir/endpoint_models.json"
  nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$model_dir/gpu_info.csv"
  run_eval "$OUT_DIR/smoke_subset/smoke_subset.json" 'sequential,query' 8 "$model_dir/smoke"
  run_eval "$manifest" "$full_modes" 8 "$model_dir/quality"
  local rounds=2
  [[ "$PROFILE" == smoke ]] && rounds=1
  for ((r=1; r<=rounds; r++)); do
    local concs=(1 8)
    (( r % 2 == 0 )) && concs=(8 1)
    for c in "${concs[@]}"; do
      local dest="$OUT_DIR/perf/$MODEL_ID/c${c}_r${r}"
      if [[ -f "$dest/.done" ]]; then
        python3 -B "$HARNESS/validate_run.py" results --out-dir "$dest" --manifest "$OUT_DIR/perf_subset/perf_subset.json" --systems "booksum_v3:$MODEL_ID" --modes 'intro,sequential,aspect_auto,query' --exact
        continue
      fi
      local attempt success=0
      for attempt in 1 2 3; do
        if [[ -d "$dest" ]]; then mv "$dest" "${dest}.interrupted.$(date +%s%N)"; fi
        mkdir -p "$dest"
        local monitor_pid=''
        nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv -l 5 > "$dest/gpu_monitor.csv" 2>&1 & monitor_pid=$!
        trap '[[ -z "${monitor_pid:-}" ]] || kill "$monitor_pid" 2>/dev/null || true' EXIT
        if run_eval_once "$OUT_DIR/perf_subset/warmup_book.json" 'intro,sequential' "$c" "$dest/warmup" && \
           run_eval_once "$OUT_DIR/perf_subset/perf_subset.json" 'intro,sequential,aspect_auto,query' "$c" "$dest"; then
          success=1
        fi
        kill "$monitor_pid" 2>/dev/null || true
        wait "$monitor_pid" 2>/dev/null || true
        trap - EXIT
        if [[ "$success" == 1 && $(wc -l < "$dest/gpu_monitor.csv") -ge 2 ]]; then
          touch "$dest/.done"
          break
        fi
        success=0
        echo "Performance block incomplete, attempt $attempt/3" >&2
      done
      [[ "$success" == 1 ]] || { echo "Performance block failed: $dest" >&2; return 1; }
    done
  done
  printf '%s\n' "$MODEL_SERVER" > "$model_dir/endpoint.txt"
  touch "$model_dir/.done"
  echo "Model $MODEL_ID complete. You may switch the served model."
}
score() {
  need_base
  [[ -n "$BGE_M3_PATH" && -d "$BGE_M3_PATH" ]] || { echo 'Set BGE_M3_PATH to local BGE model' >&2; exit 1; }
  python3 -B "$ARENA/merge_checkpoints.py" --out-dir "$OUT_DIR"
  "$BGE_PYTHON" -B "$HARNESS/bge_coverage.py" --out-dir "$OUT_DIR" --model-path "$BGE_M3_PATH"
  python3 -B "$HARNESS/validate_run.py" bge --out-dir "$OUT_DIR"
  python3 -B "$HARNESS/recompute_metrics.py" --out-dir "$OUT_DIR"
  python3 -B "$HARNESS/export_judge_bundle.py" --out-dir "$OUT_DIR" --tar
  python3 -B "$HARNESS/validate_run.py" bundle --out-dir "$OUT_DIR"
}
snapshot() {
  [[ -f "$OUT_DIR/judge_bundle/judge_tasks.jsonl" && -f "$OUT_DIR/bge_coverage.jsonl" ]] || { echo 'Run score first' >&2; exit 1; }
  local parent name archive
  parent="$(dirname "$OUT_DIR")"; name="$(basename "$OUT_DIR")"; archive="${OUT_DIR}_snapshot.tar.gz"
  tar -czf "$archive" -C "$parent" "$name"
  (cd "$parent" && sha256sum "$(basename "$archive")" > "$(basename "$archive").sha256")
  echo "Snapshot ready: $archive"
}
case "$PHASE" in
  prepare) prepare ;;
  run|all) run_checkpoint ;;
  score) score ;;
  snapshot) snapshot ;;
  *) echo "Invalid phase: $PHASE" >&2; exit 2 ;;
esac
