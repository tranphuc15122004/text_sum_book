#!/usr/bin/env bash
# Turnkey B200 deployment, rolling/full evaluation, and API acceptance runner for BookSum v3.5.
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PHASE="full"
WITH_BASELINES=1
WITH_DECIDER=0
WITH_JUDGE=0
SYSTEMS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase)
      PHASE="$2"; shift 2 ;;
    --no-baselines)
      WITH_BASELINES=0; shift ;;
    --with-decider)
      WITH_DECIDER=1; shift ;;
    --with-judge)
      WITH_JUDGE=1; shift ;;
    --systems)
      SYSTEMS="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: benchmarks/safe_baselines/run_b200_suite.sh [options]
  --phase <preflight|data|mode2|mode1|mode3_4|all|score|judge|snapshot|api|full>
  --no-baselines     Run only booksum_v3 (skip summ_infer / anhha_* / truncate_ss)
  --with-decider     Also include summ_infer_decider baseline (requires System One at DECIDER_URL)
  --with-judge       Also run GPT-6 Luna judge + human_audit export in 'full' phase
  --systems <csv>    Explicit systems list passed to run_eval.py
EOF
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

SAFE_DIR="${SAFE_DIR:-/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/}"
if [[ -z "${CONTROVERSIAL_DIR:-}" ]]; then
  if [[ -d "/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL" ]]; then
    CONTROVERSIAL_DIR="/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL/"
  else
    CONTROVERSIAL_DIR="/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONSTROVERSIAL/"
  fi
fi
PDF_DIR="${PDF_DIR:-}"
BGE_M3_PATH="${BGE_M3_PATH:-/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3}"
THINK_SERVER="${THINK_SERVER:-http://localhost:8180}"
DECIDER_URL="${DECIDER_URL:-http://localhost:8300}"
AGENT_SERVER="${AGENT_SERVER:-}"
OUT_DIR="${OUT_DIR:-benchmarks/safe_baselines/results/booksum_eval_v1}"
PROBES_PATH="${PROBES_PATH:-benchmarks/safe_baselines/probes_v1.json}"
BGE_PYTHON="${BGE_PYTHON:-python3}"
API_PORT="${API_PORT:-8000}"
LUNA_BACKEND="${LUNA_BACKEND:-codex}"
LUNA_MODEL="${LUNA_MODEL:-gpt-6-luna}"

if [[ -z "$SYSTEMS" ]]; then
  if [[ "$WITH_BASELINES" -eq 1 ]]; then
    if [[ "$WITH_DECIDER" -eq 1 ]]; then
      SYSTEMS="booksum_v3,summ_infer,summ_infer_decider,anhha_think,anhha_acc,truncate_ss"
    else
      SYSTEMS="booksum_v3,summ_infer,anhha_think,anhha_acc,truncate_ss"
    fi
  else
    SYSTEMS="booksum_v3"
  fi
fi

resolve_bge_python() {
  local cand
  for cand in "$BGE_PYTHON" "/usr/bin/python3" "python3"; do
    [[ -n "$cand" ]] || continue
    if timeout 20 "$cand" -c "import torch, transformers" >/dev/null 2>&1; then
      BGE_PYTHON="$cand"
      return 0
    fi
  done
  return 1
}

run_preflight() {
  echo "=== [1/6] Preflight: pytest, data, BGE-M3 & server endpoints ==="
  if [[ -d data/sample ]]; then
    PYTHONPATH=. pytest -q
  else
    echo "INFO: data/sample not present (gitignored); running v3.5 + Eval offline tests."
    PYTHONPATH=. pytest -q \
      test/test_v3_core_and_indexing.py \
      test/test_v3_mode_sequential.py \
      test/test_v3_modes_intro_aspect_query.py \
      test/test_v3_api_service.py \
      test/test_eval_harness_v1.py
  fi
  [[ -d "$SAFE_DIR" ]] || { echo "ERROR: SAFE_DIR not found: ${SAFE_DIR}" >&2; exit 1; }
  echo "OK: SAFE_DIR (${SAFE_DIR}) exists."
  if [[ -n "$CONTROVERSIAL_DIR" && -d "$CONTROVERSIAL_DIR" ]]; then
    echo "OK: CONTROVERSIAL_DIR (${CONTROVERSIAL_DIR}) exists."
  else
    echo "WARN: CONTROVERSIAL_DIR (${CONTROVERSIAL_DIR}) missing!"
  fi
  [[ -f benchmarks/safe_baselines/dev_excluded_ids.txt ]] && echo "OK: dev_excluded_ids.txt present ($(grep -cve '^#' -e '^$' benchmarks/safe_baselines/dev_excluded_ids.txt) IDs)."
  curl -sf "${THINK_SERVER%/}/v1/models" >/dev/null || {
    echo "ERROR: THINK_SERVER not reachable at ${THINK_SERVER}" >&2; exit 1;
  }
  echo "OK: THINK_SERVER (${THINK_SERVER}) is up."
  if [[ ",${SYSTEMS}," == *",summ_infer_decider,"* ]]; then
    curl -sf "${DECIDER_URL%/}/health" >/dev/null || {
      echo "ERROR: System One (DECIDER_URL=${DECIDER_URL}) not reachable for summ_infer_decider." >&2; exit 1;
    }
    echo "OK: System One Decider (${DECIDER_URL}) is up."
  fi
  if [[ -d "$BGE_M3_PATH" ]]; then
    echo "OK: BGE_M3_PATH (${BGE_M3_PATH}) exists."
  else
    echo "WARN: BGE_M3_PATH (${BGE_M3_PATH}) not found on disk (needed for --phase score)."
  fi
  if resolve_bge_python; then
    echo "OK: BGE_PYTHON=${BGE_PYTHON} imports torch & transformers cleanly."
  else
    echo "WARN: Neither ${BGE_PYTHON} nor /usr/bin/python3 could import torch+transformers within 20s."
  fi
  if [[ -n "$AGENT_SERVER" ]]; then
    if curl -sf "${AGENT_SERVER%/}/v1/models" >/dev/null; then
      echo "OK: AGENT_SERVER (${AGENT_SERVER}) is up."
    else
      echo "WARN: AGENT_SERVER (${AGENT_SERVER}) not reachable; Mode 4 will use HybridThinkMode4 on THINK_SERVER."
    fi
  else
    echo "INFO: Unified summ-8b mode enabled (Mode 4 uses HybridThinkMode4 on ${THINK_SERVER})."
  fi
}

run_data() {
  echo "=== [2/6] Building frozen manifest & drafting strict-valid probes ==="
  local pdf_args=()
  if [[ -n "$PDF_DIR" && -d "$PDF_DIR" ]]; then
    pdf_args=(--pdf-dir "$PDF_DIR" --pdf-limit 8)
  fi
  python3 -B benchmarks/safe_baselines/build_manifest.py \
    --safe-dir "$SAFE_DIR" \
    --controversial-dir "$CONTROVERSIAL_DIR" \
    --safe-limit 30 --controversial-limit 10 \
    "${pdf_args[@]}" \
    --out-dir "$OUT_DIR"

  if [[ ! -f "$PROBES_PATH" ]]; then
    python3 -B benchmarks/safe_baselines/probe_builder.py auto-draft \
      --manifest "${OUT_DIR}/manifest.json" \
      --out "$PROBES_PATH" \
      --server "$THINK_SERVER" --model auto
  fi
  python3 -B benchmarks/safe_baselines/probe_builder.py validate \
    --probes "$PROBES_PATH" \
    --manifest "${OUT_DIR}/manifest.json" \
    --strict
  python3 -B benchmarks/safe_baselines/build_manifest.py \
    --safe-dir "$SAFE_DIR" \
    --controversial-dir "$CONTROVERSIAL_DIR" \
    --safe-limit 30 --controversial-limit 10 \
    "${pdf_args[@]}" \
    --probes-json "$PROBES_PATH" \
    --out-dir "$OUT_DIR"
}

run_eval_modes() {
  local modes_csv="$1"
  echo "=== [3/6] Running run_eval.py (modes=${modes_csv}, systems=${SYSTEMS}) ==="
  curl -sf "${THINK_SERVER%/}/v1/models" >/dev/null || {
    echo "ERROR: THINK_SERVER not reachable at ${THINK_SERVER}. Start/restart vLLM first." >&2; exit 1;
  }
  local pdf_args=()
  if [[ -n "$PDF_DIR" && -d "$PDF_DIR" ]]; then
    pdf_args=(--pdf-dir "$PDF_DIR" --pdf-limit 8)
  fi
  local agent_args=()
  if [[ -n "$AGENT_SERVER" ]]; then
    agent_args=(--summ-agent-server "$AGENT_SERVER" --summ-agent-model auto)
  fi
  local decider_args=()
  if [[ ",${SYSTEMS}," == *",summ_infer_decider,"* ]]; then
    curl -sf "${DECIDER_URL%/}/health" >/dev/null || {
      echo "ERROR: System One (DECIDER_URL=${DECIDER_URL}) not reachable for summ_infer_decider." >&2; exit 1;
    }
    decider_args=(--decider-url "$DECIDER_URL")
  fi
  local manifest_args=()
  if [[ -f "${OUT_DIR}/manifest.json" ]]; then
    manifest_args=(--manifest "${OUT_DIR}/manifest.json")
  fi
  python3 -B benchmarks/safe_baselines/run_eval.py \
    "${manifest_args[@]}" \
    --safe-dir "$SAFE_DIR" \
    --controversial-dir "$CONTROVERSIAL_DIR" \
    "${pdf_args[@]}" \
    --probes-json "$PROBES_PATH" \
    --limit 30 --controversial-limit 10 \
    --modes "$modes_csv" \
    --systems "$SYSTEMS" \
    --summ-infer-server "$THINK_SERVER" --summ-infer-model auto \
    --anhha-server "$THINK_SERVER" --anhha-model auto \
    "${agent_args[@]}" \
    "${decider_args[@]}" \
    --bge-m3-path "$BGE_M3_PATH" \
    --enable-thinking --max-tokens 3072 --timeout 300 --v3-max-concurrency 8 --resume \
    --out-dir "$OUT_DIR"
}

run_score() {
  echo "=== [4/6] BGE-M3 Coverage, Release Gates & Judge Bundle (with raw books) ==="
  resolve_bge_python || {
    echo "ERROR: Could not find a Python executable that imports torch & transformers cleanly." >&2; exit 1;
  }
  echo "Using BGE_PYTHON=${BGE_PYTHON}"
  "$BGE_PYTHON" -B benchmarks/safe_baselines/bge_coverage.py \
    --out-dir "$OUT_DIR" \
    --model-path "$BGE_M3_PATH"
  python3 -B benchmarks/safe_baselines/recompute_metrics.py --out-dir "$OUT_DIR"
  python3 -B benchmarks/safe_baselines/export_judge_bundle.py --out-dir "$OUT_DIR" --tar
}

run_judge() {
  echo "=== [5/6] GPT-6 Luna Judge & Human Audit Export ==="
  python3 -B benchmarks/safe_baselines/luna_judge.py \
    --bundle-dir "$OUT_DIR" \
    --backend "$LUNA_BACKEND" --model "$LUNA_MODEL" --concurrency 6
  python3 -B benchmarks/safe_baselines/recompute_metrics.py \
    --out-dir "$OUT_DIR" \
    --luna-scores "${OUT_DIR}/luna_scores.jsonl"
  python3 -B benchmarks/safe_baselines/human_audit.py export \
    --bundle-dir "${OUT_DIR}/judge_bundle" \
    --out "${OUT_DIR}/human_audit_sheet.csv" \
    --key-out "${OUT_DIR}/blind_key.json"
}

run_snapshot() {
  echo "=== Creating self-contained evaluation snapshot archive (includes judge_bundle + raw_books) ==="
  local out_clean="${OUT_DIR%/}"
  local snap_tar="${out_clean}_snapshot.tar.gz"
  local parent_dir
  local base_name
  parent_dir="$(dirname "$out_clean")"
  base_name="$(basename "$out_clean")"

  local items=()
  for f in results.jsonl manifest.json run_meta.json bge_coverage.jsonl luna_scores.jsonl \
           summary_report.md summary_report.json human_audit_sheet.csv blind_key.json \
           judge_bundle artifacts/traces artifacts/books; do
    if [[ -e "${out_clean}/${f}" ]]; then
      items+=("${base_name}/${f}")
    fi
  done
  if [[ ${#items[@]} -eq 0 ]]; then
    echo "ERROR: No evaluation artifacts found in ${out_clean}" >&2; exit 1;
  fi
  tar -czf "$snap_tar" -C "$parent_dir" "${items[@]}"
  echo "Snapshot archive ready: ${snap_tar} ($(du -h "$snap_tar" | cut -f1))"
}

run_api_acceptance() {
  echo "=== [6/6] REST API Server & 7-Check Acceptance Suite ==="
  python3 -m src.api.server --config configs/b200_vllm.yaml --host 127.0.0.1 --port "$API_PORT" &
  local api_pid=$!
  trap 'kill "$api_pid" 2>/dev/null || true; wait "$api_pid" 2>/dev/null || true' EXIT

  for _ in $(seq 1 30); do
    if curl -sf "http://127.0.0.1:${API_PORT}/health" >/dev/null; then
      break
    fi
    sleep 1
  done
  python3 -B benchmarks/safe_baselines/api_acceptance_test.py --base-url "http://127.0.0.1:${API_PORT}"
  kill "$api_pid" 2>/dev/null || true
  wait "$api_pid" 2>/dev/null || true
  trap - EXIT
}

case "$PHASE" in
  preflight) run_preflight ;;
  data)      run_data ;;
  mode2)     run_eval_modes "sequential,generic_seq" ;;
  mode1)     run_eval_modes "intro" ;;
  mode3_4)   run_eval_modes "aspect_auto,aspect_custom,query" ;;
  all)       run_eval_modes "sequential,intro,aspect_auto,aspect_custom,query" ;;
  score)     run_score ;;
  judge)     run_judge ;;
  snapshot)  run_snapshot ;;
  api)       run_api_acceptance ;;
  full)
    run_preflight
    run_data
    run_eval_modes "sequential,intro,aspect_auto,aspect_custom,query"
    run_score
    if [[ "$WITH_JUDGE" -eq 1 ]]; then
      run_judge
    fi
    run_snapshot
    run_api_acceptance
    ;;
  *)
    echo "Invalid --phase: $PHASE" >&2; exit 2 ;;
esac

echo "DONE (phase=${PHASE}). Outputs in ${OUT_DIR}"
