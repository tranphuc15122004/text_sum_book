#!/usr/bin/env bash
# B200 Think Ablation Runner (Pillar 1: E1-E4, Feedback Ladder R2 -> R5 -> R6 -> Score -> Snapshot).
# Uses an externally managed vLLM endpoint; never starts or stops servers itself.
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

HARNESS="benchmarks/safe_baselines"
ABL="benchmarks/think_ablation"
BASE_DIR="${BASE_DIR:-benchmarks/safe_baselines/results/booksum_eval_v2}"
OUT_DIR="${OUT_DIR:-benchmarks/safe_baselines/results/think_ablation_v1}"
THINK_SERVER="${THINK_SERVER:-http://localhost:8180}"
MODEL_ID="${MODEL_ID:-summ-8b}"
DECIDER_URL="${DECIDER_URL:-}"
BGE_M3_PATH="${BGE_M3_PATH:-}"
BGE_PYTHON="${BGE_PYTHON:-python3}"
GPU="${GPU:-0}"
MODES="${MODES:-intro,sequential,aspect_auto,aspect_custom,query}"
CONCURRENCY="${CONCURRENCY:-8}"
MAX_TOKENS="${MAX_TOKENS:-3072}"
WITH_PERF="${WITH_PERF:-0}"
ARMS="${ARMS:-}"
PHASE="r5_pilot"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --arms) ARMS="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: BASE_DIR=... THINK_SERVER=... bash benchmarks/think_ablation/run_think_ablation.sh --phase <prepare|r2_probe|r5_pilot|r6_full|score|snapshot> [--arms csv]
Environment variables:
  BASE_DIR       Locked Eval v2 directory containing manifest.json (and optional probes.json)
  OUT_DIR        Output directory for ablation arms (default: benchmarks/safe_baselines/results/think_ablation_v1)
  THINK_SERVER   vLLM OpenAI-compatible URL (default: http://localhost:8180)
  MODEL_ID       Served model ID (default: summ-8b)
  DECIDER_URL    Optional System One Decider URL (e.g. http://localhost:8300)
  BGE_M3_PATH    Optional local BGE-M3 directory for dense rescue & coverage scoring
  WITH_PERF=1    Also run c=1,8 perf blocks with gpu_monitor.csv during r6_full
EOF
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

prepare() {
  [[ -f "$BASE_DIR/manifest.json" ]] || { echo "ERROR: Missing $BASE_DIR/manifest.json" >&2; exit 1; }
  python3 -B "$ABL/build_pilot_subset.py" \
    --manifest "$BASE_DIR/manifest.json" \
    --out-pilot "$OUT_DIR/subsets/pilot_12.json" \
    --out-probe "$OUT_DIR/subsets/probe_3.json"
}

check_endpoint() {
  curl -sf "${THINK_SERVER%/}/v1/models" | python3 -c "import json,sys; ids=[r.get('id') for r in json.load(sys.stdin).get('data',[])]; assert '$MODEL_ID' in ids, f'Expected $MODEL_ID, got {ids}'"
}

run_one_arm() {
  local arm="$1" manifest="$2" conc="${3:-$CONCURRENCY}" dest="${4:-$OUT_DIR/arms/$arm}"
  local extra=()
  [[ -z "$DECIDER_URL" ]] || extra+=(--decider-url "$DECIDER_URL")
  [[ -z "$BGE_M3_PATH" ]] || extra+=(--bge-m3-path "$BGE_M3_PATH")
  echo "=== Running arm=$arm | conc=$conc | dest=$dest ==="
  python3 -B "$HARNESS/run_eval.py" \
    --manifest "$manifest" \
    --modes "$MODES" \
    --systems booksum_v3 \
    --summ-infer-server "$THINK_SERVER" \
    --summ-infer-model "$MODEL_ID" \
    --v3-max-concurrency "$conc" \
    --max-tokens "$MAX_TOKENS" \
    --temperature 0.0 \
    --enable-thinking \
    --v3-think-policy "$arm" \
    --v3-cache-version "v3.7-${arm}" \
    --v3-no-l1-cache \
    "${extra[@]}" \
    --resume \
    --out-dir "$dest"
}

validate_r2_probe() {
  python3 - "$OUT_DIR/arms/A1_all_off_clean/results.jsonl" <<'PY'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1])
if not p.exists():
    raise SystemExit("ERROR: Missing A1_all_off_clean results.jsonl")
rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
bad_think = [r["sample_uid"] for r in rows if (r.get("thinking_chars") or 0) > 0]
bad_clean = [r["sample_uid"] for r in rows if r.get("clean_output") is False]
if bad_think:
    raise SystemExit(f"R2 FAIL: A1_all_off_clean had non-zero thinking_chars on {bad_think[:5]}")
print(f"R2 OK: {len(rows)} rows verified | thinking_chars==0 on all | clean_fail={len(bad_clean)}")
PY
}

case "$PHASE" in
  prepare)
    prepare
    ;;
  r2_probe)
    prepare
    check_endpoint
    local_arms="${ARMS:-A0,A1_all_off_raw,A1_all_off_clean,A2_all_lite}"
    IFS=',' read -ra ARM_LIST <<< "$local_arms"
    for arm in "${ARM_LIST[@]}"; do
      run_one_arm "$arm" "$OUT_DIR/subsets/probe_3.json" "$CONCURRENCY" "$OUT_DIR/arms/$arm"
    done
    if [[ ",$local_arms," == *",A1_all_off_clean,"* ]]; then
      validate_r2_probe
    fi
    python3 -B "$ABL/analyze_think_ablation.py" --out-dir "$OUT_DIR" --baseline A0
    ;;
  r5_pilot)
    prepare
    check_endpoint
    local_arms="${ARMS:-A0,A1_all_off_clean,A2_all_lite,M2_S1_l1_off,M2_S2_l1_l2_off,M2_S4_escalate,G1_m1_audit_lite,G2_m4_gate_lite,G3_m3_themes_lite}"
    IFS=',' read -ra ARM_LIST <<< "$local_arms"
    for arm in "${ARM_LIST[@]}"; do
      run_one_arm "$arm" "$OUT_DIR/subsets/pilot_12.json" "$CONCURRENCY" "$OUT_DIR/arms/$arm"
    done
    python3 -B "$ABL/analyze_think_ablation.py" --out-dir "$OUT_DIR" --baseline A0
    ;;
  r6_full)
    prepare
    check_endpoint
    local_arms="${ARMS:-A0,M2_S1_l1_off,M2_S2_l1_l2_off,P_opt_prior}"
    IFS=',' read -ra ARM_LIST <<< "$local_arms"
    for arm in "${ARM_LIST[@]}"; do
      run_one_arm "$arm" "$BASE_DIR/manifest.json" "$CONCURRENCY" "$OUT_DIR/arms/$arm"
      if [[ "$WITH_PERF" == "1" ]]; then
        for c in 1 8; do
          pdest="$OUT_DIR/perf/${arm}/c${c}"
          mkdir -p "$pdest"
          nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv -l 5 > "$pdest/gpu_monitor.csv" 2>&1 &
          mpid=$!
          trap 'kill "${mpid:-}" 2>/dev/null || true' EXIT
          run_one_arm "$arm" "$OUT_DIR/subsets/probe_3.json" "$c" "$pdest"
          kill "$mpid" 2>/dev/null || true
          wait "$mpid" 2>/dev/null || true
          trap - EXIT
        done
      fi
    done
    python3 -B "$ABL/analyze_think_ablation.py" --out-dir "$OUT_DIR" --baseline A0
    ;;
  score)
    for arm_dir in "$OUT_DIR"/arms/*; do
      [[ -f "$arm_dir/results.jsonl" ]] || continue
      echo "=== Scoring $(basename "$arm_dir") ==="
      if [[ -n "$BGE_M3_PATH" && -d "$BGE_M3_PATH" ]]; then
        "$BGE_PYTHON" -B "$HARNESS/bge_coverage.py" --out-dir "$arm_dir" --model-path "$BGE_M3_PATH"
      fi
      python3 -B "$HARNESS/export_judge_bundle.py" --out-dir "$arm_dir" --tar
    done
    python3 -B "$ABL/analyze_think_ablation.py" --out-dir "$OUT_DIR" --baseline A0
    ;;
  snapshot)
    parent="$(dirname "$OUT_DIR")"; name="$(basename "$OUT_DIR")"; archive="${OUT_DIR}_snapshot.tar.gz"
    tar -czf "$archive" -C "$parent" "$name"
    (cd "$parent" && sha256sum "$(basename "$archive")" > "$(basename "$archive").sha256")
    echo "Snapshot ready: $archive"
    ;;
  *)
    echo "Invalid phase: $PHASE" >&2; exit 2
    ;;
esac
