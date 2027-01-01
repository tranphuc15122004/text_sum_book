#!/usr/bin/env bash
# B200 evaluation against externally managed model and BookSum endpoints.
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

PHASE="full"
WITH_BASELINES=1
WITH_DECIDER=1
WITH_JUDGE=0
SYSTEMS=""
PROFILE="full"
THINK_POLICY=""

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
    --profile)
      PROFILE="$2"; shift 2 ;;
    --think-policy)
      THINK_POLICY="$2"; shift 2 ;;
    -h|--help)
      cat <<'EOF'
Usage: benchmarks/safe_baselines/run_b200_suite.sh [options]
  --phase <preflight|data|mode2|mode1|mode3_4|all|score|judge|snapshot|api|full>
  --no-baselines     Run only booksum_v3 (skip summ_infer / anhha_* / truncate_ss)
  --with-decider     Include summ_infer_decider (enabled by default)
  --with-judge       Unsupported on server; run judge_local.sh on your personal machine
  --systems <csv>    Explicit systems list passed to run_eval.py
  --profile <full|smoke>  Select the dataset size
  --think-policy <name>   Forward --v3-think-policy (e.g. baseline, v38_balanced) to run_eval.py
Env vars for BookSum v4.3 Arm B Decider-Gated Cascade:
  SYNTH_SERVER=<url>            14B vLLM endpoint (e.g. http://localhost:8114)
  SYNTH_MODEL=<id|auto>         14B model id (default auto)
  DECIDER_URL=<url>             jev-8b-r2 endpoint (e.g. http://localhost:8305)
  DECIDER_CASCADE=1             Enable --v3-decider-cascade (requires SYNTH_SERVER & DECIDER_URL)
  DECIDER_CASCADE_ACCEPT=3.8    Threshold passed to --v3-decider-cascade-accept
  V3_CACHE_VERSION=<ver>        Explicit L1 cache version (e.g. v4.3-hybrid)
EOF
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
[[ "$PROFILE" == full || "$PROFILE" == smoke ]] || { echo "Invalid profile: $PROFILE" >&2; exit 2; }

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
V3_MAX_TOKENS="${V3_MAX_TOKENS:-4096}"
V3_DENSE_MODE="${V3_DENSE_MODE:-rrf}"
V3_FAST_PATH_MAX_TOKENS="${V3_FAST_PATH_MAX_TOKENS:-22000}"
SYNTH_SERVER="${SYNTH_SERVER:-}"
SYNTH_MODEL="${SYNTH_MODEL:-auto}"
V3_CACHE_VERSION="${V3_CACHE_VERSION:-}"
DECIDER_CASCADE="${DECIDER_CASCADE:-0}"
DECIDER_CASCADE_ACCEPT="${DECIDER_CASCADE_ACCEPT:-3.8}"
DECIDER_CASCADE_DIRECT_MODE3="${DECIDER_CASCADE_DIRECT_MODE3:-0}"
OUT_DIR="${OUT_DIR:-benchmarks/safe_baselines/results/booksum_eval_v2}"
PROBES_PATH="${PROBES_PATH:-$OUT_DIR/probes.json}"
BGE_PYTHON="${BGE_PYTHON:-python3}"
API_PORT="${API_PORT:-8000}"
BOOKSUM_API_URL="${BOOKSUM_API_URL:-http://localhost:$API_PORT}"
EXPECTED_MODEL="${EXPECTED_MODEL:-summ-8b}"
TEXT_PDF="${TEXT_PDF:-data/sample/general_fiction/medium_jekyll_and_hyde/source.pdf}"
SCAN_PDF="${SCAN_PDF:-data/sample/ocr_test/scanned_math_excerpt/source.pdf}"
SAFE_LIMIT=30
CONTROVERSIAL_LIMIT=10
if [[ "$PROFILE" == smoke ]]; then SAFE_LIMIT=6; CONTROVERSIAL_LIMIT=2; fi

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

is_cascade_enabled() {
  case "${DECIDER_CASCADE,,}" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

verify_synth_endpoint() {
  if [[ -z "$SYNTH_SERVER" ]]; then
    echo "ERROR: DECIDER_CASCADE=1 requires SYNTH_SERVER (e.g. http://localhost:8114)." >&2
    exit 1
  fi
  curl -sf "${SYNTH_SERVER%/}/v1/models" >/dev/null || {
    echo "ERROR: SYNTH_SERVER not reachable at ${SYNTH_SERVER}" >&2; exit 1;
  }
  python3 - "$SYNTH_SERVER" "$SYNTH_MODEL" <<'PY'
import json, sys, urllib.request
server, expected = sys.argv[1:]
with urllib.request.urlopen(server.rstrip('/') + '/v1/models', timeout=20) as response:
    models = [item.get('id') for item in json.load(response).get('data', [])]
if not models:
    raise SystemExit(f'SYNTH_SERVER returned no models at {server}')
if expected and expected != 'auto' and expected not in models:
    raise SystemExit(f'Expected SYNTH_MODEL {expected!r}; endpoint returned {models!r}')
print(f"OK: SYNTH_SERVER ({server}) models={models!r}")
PY
}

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
  curl -sf "${BOOKSUM_API_URL%/}/health" >/dev/null || { echo "ERROR: BOOKSUM_API_URL unavailable" >&2; exit 1; }
  [[ -f "$TEXT_PDF" && -f "$SCAN_PDF" ]] || { echo 'TEXT_PDF and SCAN_PDF must exist' >&2; exit 1; }
  # Run lightweight contract tests only. Full-repository tests may create
  # GPU-backed models, which would interfere with the externally served model.
  PYTHONPATH=. pytest -q \
    test/test_v3_core_and_indexing.py \
    test/test_v3_mode_sequential.py \
    test/test_v3_modes_intro_aspect_query.py \
    test/test_v3_api_service.py \
    test/test_v36_regressions.py \
    test/test_v37_design_fixes.py \
    test/test_v38_production_fixes.py \
    test/test_v39_8b_excellence.py \
    test/test_v40_sllm_parity.py \
    test/test_v41_b200_fixes.py \
    test/test_v42_slot_grounding.py \
    test/test_v43_decider_and_fixes.py \
    test/test_v44_ceiling_fixes.py \
    test/test_think_ablation.py \
    test/test_eval_harness_v1.py
  [[ -d "$SAFE_DIR" ]] || { echo "ERROR: SAFE_DIR not found: ${SAFE_DIR}" >&2; exit 1; }
  echo "OK: SAFE_DIR (${SAFE_DIR}) exists."
  if [[ -n "$CONTROVERSIAL_DIR" && -d "$CONTROVERSIAL_DIR" ]]; then
    echo "OK: CONTROVERSIAL_DIR (${CONTROVERSIAL_DIR}) exists."
  else
    echo "ERROR: CONTROVERSIAL_DIR (${CONTROVERSIAL_DIR}) missing!" >&2; exit 1
  fi
  [[ -f benchmarks/safe_baselines/dev_excluded_ids.txt ]] && echo "OK: dev_excluded_ids.txt present ($(grep -cve '^#' -e '^$' benchmarks/safe_baselines/dev_excluded_ids.txt) IDs)."
  curl -sf "${THINK_SERVER%/}/v1/models" >/dev/null || {
    echo "ERROR: THINK_SERVER not reachable at ${THINK_SERVER}" >&2; exit 1;
  }
  echo "OK: THINK_SERVER (${THINK_SERVER}) is up."
  python3 - "$THINK_SERVER" "$EXPECTED_MODEL" <<'PY'
import json, sys, urllib.request
server, model = sys.argv[1:]
with urllib.request.urlopen(server.rstrip('/') + '/v1/models', timeout=20) as response:
    models = [item.get('id') for item in json.load(response).get('data', [])]
if model not in models:
    raise SystemExit(f'Expected {model!r}; endpoint returned {models!r}')
request = urllib.request.Request(server.rstrip('/') + '/v1/chat/completions',
    data=json.dumps({'model': model, 'messages': [{'role':'user', 'content':'Say hello.'}], 'max_tokens':16}).encode(),
    headers={'Content-Type':'application/json'})
with urllib.request.urlopen(request, timeout=120) as response:
    if not json.load(response).get('choices'):
        raise SystemExit('Model endpoint returned no choices')
PY
  if [[ ",${SYSTEMS}," == *",summ_infer_decider,"* ]]; then
    curl -sf "${DECIDER_URL%/}/health" >/dev/null || {
      echo "ERROR: System One (DECIDER_URL=${DECIDER_URL}) not reachable for summ_infer_decider." >&2; exit 1;
    }
    echo "OK: System One Decider (${DECIDER_URL}) is up."
  fi
  if [[ -d "$BGE_M3_PATH" ]]; then
    echo "OK: BGE_M3_PATH (${BGE_M3_PATH}) exists."
  else
    echo "ERROR: BGE_M3_PATH (${BGE_M3_PATH}) not found on disk." >&2; exit 1
  fi
  if resolve_bge_python; then
    echo "OK: BGE_PYTHON=${BGE_PYTHON} imports torch & transformers cleanly."
  else
    echo "ERROR: No Python can import torch+transformers within 20s." >&2; exit 1
  fi
  if is_cascade_enabled; then
    verify_synth_endpoint
    curl -sf "${DECIDER_URL%/}/health" >/dev/null || {
      echo "ERROR: DECIDER_CASCADE=1 requires jev-8b-r2 reachable at ${DECIDER_URL}/health." >&2; exit 1;
    }
    echo "OK: System One Decider (${DECIDER_URL}) is up (cascade accept=${DECIDER_CASCADE_ACCEPT})."
  elif [[ -n "$SYNTH_SERVER" ]]; then
    verify_synth_endpoint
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
  mkdir -p "$OUT_DIR" "$(dirname "$PROBES_PATH")"
  if [[ -f "$OUT_DIR/manifest.json" && -f "$PROBES_PATH" ]]; then
    python3 -B benchmarks/safe_baselines/probe_builder.py validate --probes "$PROBES_PATH" --manifest "$OUT_DIR/manifest.json" --strict
    return
  fi
  if [[ -f "$OUT_DIR/results.jsonl" ]]; then
    echo 'Existing results require their original manifest and probes' >&2; return 1
  fi
  python3 -B benchmarks/safe_baselines/build_manifest.py \
    --safe-dir "$SAFE_DIR" \
    --controversial-dir "$CONTROVERSIAL_DIR" \
    --safe-limit "$SAFE_LIMIT" --controversial-limit "$CONTROVERSIAL_LIMIT" \
    "${pdf_args[@]}" \
    --out-dir "$OUT_DIR"

  python3 - "$OUT_DIR/manifest.json" "$SAFE_LIMIT" "$CONTROVERSIAL_LIMIT" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
counts = data['split_counts']
for split, expected in [('SAFE', int(sys.argv[2])), ('CONSTROVERSIAL', int(sys.argv[3]))]:
    if counts.get(split, 0) != expected:
        raise SystemExit(f'{split}: expected {expected}, got {counts.get(split, 0)}')
PY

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
    --safe-limit "$SAFE_LIMIT" --controversial-limit "$CONTROVERSIAL_LIMIT" \
    "${pdf_args[@]}" \
    --probes-json "$PROBES_PATH" \
    --out-dir "$OUT_DIR"
}

freeze_inputs() {
  python3 - "$OUT_DIR" "$PROBES_PATH" "$SAFE_LIMIT" "$CONTROVERSIAL_LIMIT" <<'PY'
import hashlib, json, pathlib, sys
out, probes = map(pathlib.Path, sys.argv[1:3])
files = {'manifest': out / 'manifest.json', 'probes': probes}
counts = json.loads(files['manifest'].read_text())['split_counts']
for split, expected in [('SAFE', int(sys.argv[3])), ('CONSTROVERSIAL', int(sys.argv[4]))]:
    if counts.get(split, 0) != expected:
        raise SystemExit(f'{split}: expected {expected}, got {counts.get(split, 0)}')
fingerprints = {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in files.items()}
record = out / 'input_fingerprints.json'
if record.exists() and json.loads(record.read_text()) != fingerprints:
    raise SystemExit('Manifest or probes changed; use a new OUT_DIR')
record.write_text(json.dumps(fingerprints, indent=2) + '\n')
PY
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
  if is_cascade_enabled || [[ -n "$SYNTH_SERVER" ]]; then
    verify_synth_endpoint
  fi
  if [[ -n "$AGENT_SERVER" ]]; then
    agent_args=(--summ-agent-server "$AGENT_SERVER" --summ-agent-model auto)
  fi
  local decider_args=()
  if is_cascade_enabled; then
    curl -sf "${DECIDER_URL%/}/health" >/dev/null || {
      echo "ERROR: DECIDER_CASCADE=1 requires jev-8b-r2 reachable at ${DECIDER_URL}/health." >&2; exit 1;
    }
    decider_args=(--decider-url "$DECIDER_URL")
  elif [[ ",${SYSTEMS}," == *",summ_infer_decider,"* ]]; then
    curl -sf "${DECIDER_URL%/}/health" >/dev/null || {
      echo "ERROR: System One (DECIDER_URL=${DECIDER_URL}) not reachable for summ_infer_decider." >&2; exit 1;
    }
    decider_args=(--decider-url "$DECIDER_URL")
  elif [[ -n "$DECIDER_URL" ]] && curl -sf "${DECIDER_URL%/}/health" >/dev/null 2>&1; then
    decider_args=(--decider-url "$DECIDER_URL")
  fi
  local manifest_args=()
  if [[ -f "${OUT_DIR}/manifest.json" ]]; then
    manifest_args=(--manifest "${OUT_DIR}/manifest.json")
  fi
  local attempt
  local policy_args=()
  if [[ -n "$THINK_POLICY" ]]; then
    policy_args=(--v3-think-policy "$THINK_POLICY")
  fi
  local synth_args=()
  if [[ -n "$SYNTH_SERVER" ]]; then
    synth_args=(--v3-synth-server "$SYNTH_SERVER" --v3-synth-model "$SYNTH_MODEL")
  fi
  local cascade_args=()
  if is_cascade_enabled; then
    cascade_args=(--v3-decider-cascade --v3-decider-cascade-accept "$DECIDER_CASCADE_ACCEPT")
    case "${DECIDER_CASCADE_DIRECT_MODE3,,}" in
      1|true|yes|on) cascade_args+=(--v3-decider-cascade-direct-mode3) ;;
    esac
  fi
  local cache_args=()
  if [[ -n "$V3_CACHE_VERSION" ]]; then
    cache_args=(--v3-cache-version "$V3_CACHE_VERSION")
  fi
  local exact_args=()
  if [[ "$modes_csv" == 'sequential,intro,aspect_auto,aspect_custom,query' ]]; then exact_args=(--exact); fi
  for attempt in 1 2 3; do
  if python3 -B benchmarks/safe_baselines/run_eval.py \
    "${manifest_args[@]}" \
    --safe-dir "$SAFE_DIR" \
    --controversial-dir "$CONTROVERSIAL_DIR" \
    "${pdf_args[@]}" \
    --probes-json "$PROBES_PATH" \
    --limit "$SAFE_LIMIT" --controversial-limit "$CONTROVERSIAL_LIMIT" \
    --modes "$modes_csv" \
    --systems "$SYSTEMS" \
    --summ-infer-server "$THINK_SERVER" --summ-infer-model "$EXPECTED_MODEL" \
    --anhha-server "$THINK_SERVER" --anhha-model "$EXPECTED_MODEL" \
    "${agent_args[@]}" \
    "${decider_args[@]}" \
    "${policy_args[@]}" \
    "${synth_args[@]}" \
    "${cascade_args[@]}" \
    "${cache_args[@]}" \
    --v3-max-tokens "$V3_MAX_TOKENS" \
    --v3-dense-mode "$V3_DENSE_MODE" \
    --v3-fast-path-max-tokens "$V3_FAST_PATH_MAX_TOKENS" \
    --bge-m3-path "$BGE_M3_PATH" \
    --enable-thinking --max-tokens 3072 --timeout 300 --v3-max-concurrency "${V3_MAX_CONCURRENCY:-8}" --resume \
    --out-dir "$OUT_DIR"; then
  local expected_systems=""
  local system
  IFS=',' read -r -a system_list <<< "$SYSTEMS"
  for system in "${system_list[@]}"; do expected_systems+="${expected_systems:+,}${system}:${EXPECTED_MODEL}"; done
    if python3 -B benchmarks/safe_baselines/validate_run.py results --out-dir "$OUT_DIR" --manifest "$OUT_DIR/manifest.json" --systems "$expected_systems" --modes "$modes_csv" "${exact_args[@]}"; then return; fi
  fi
  echo "Evaluation incomplete, attempt $attempt/3" >&2
  done
  return 1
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
  python3 -B benchmarks/safe_baselines/validate_run.py bge --out-dir "$OUT_DIR"
  python3 -B benchmarks/safe_baselines/recompute_metrics.py --out-dir "$OUT_DIR"
  python3 -B benchmarks/safe_baselines/export_judge_bundle.py \
    --out-dir "$OUT_DIR" \
    --fulltext-max-tokens "${JUDGE_FULLTEXT_MAX_TOKENS:-65536}" \
    --tar
  python3 -B benchmarks/safe_baselines/validate_run.py bundle --out-dir "$OUT_DIR"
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
           judge_bundle artifacts/traces artifacts/books probes.json benchmark_config.json input_fingerprints.json api_acceptance.log; do
    if [[ -e "${out_clean}/${f}" ]]; then
      items+=("${base_name}/${f}")
    fi
  done
  if [[ ${#items[@]} -eq 0 ]]; then
    echo "ERROR: No evaluation artifacts found in ${out_clean}" >&2; exit 1;
  fi
  tar -czf "$snap_tar" -C "$parent_dir" "${items[@]}"
  (cd "$parent_dir" && sha256sum "$(basename "$snap_tar")" > "$(basename "$snap_tar").sha256")
  echo "Snapshot archive ready: ${snap_tar} ($(du -h "$snap_tar" | cut -f1))"
}

run_api_acceptance() {
  echo "=== [6/6] Existing REST API & 7-Check Acceptance Suite ==="
  [[ -f "$TEXT_PDF" && -f "$SCAN_PDF" ]] || { echo 'TEXT_PDF and SCAN_PDF must exist' >&2; return 1; }
  mkdir -p "$OUT_DIR"
  python3 -B benchmarks/safe_baselines/api_acceptance_test.py --base-url "$BOOKSUM_API_URL" \
    --text-pdf "$TEXT_PDF" --scan-pdf "$SCAN_PDF" --require-ocr | tee "$OUT_DIR/api_acceptance.log"
}

case "$PHASE" in
  preflight) run_preflight ;;
  data)      run_data ;;
  mode2)     run_eval_modes "sequential,generic_seq" ;;
  mode1)     run_eval_modes "intro" ;;
  mode3_4)   run_eval_modes "aspect_auto,aspect_custom,query" ;;
  all)       run_eval_modes "sequential,intro,aspect_auto,aspect_custom,query" ;;
  score)     run_score ;;
  judge)     echo 'Run judge_local.sh on your personal machine' >&2; exit 1 ;;
  snapshot)  run_snapshot ;;
  api)       run_api_acceptance ;;
  full)
    [[ "$WITH_JUDGE" -eq 0 ]] || { echo 'Run Luna on your personal machine with --phase judge' >&2; exit 1; }
    mkdir -p "$OUT_DIR"
    python3 - "$OUT_DIR" "$PROFILE" "$SYSTEMS" "$EXPECTED_MODEL" "$SAFE_DIR" "$CONTROVERSIAL_DIR" "$PROBES_PATH" "$THINK_SERVER" "$DECIDER_URL" "$AGENT_SERVER" "$BGE_M3_PATH" "$PDF_DIR" "$V3_MAX_TOKENS" "$V3_DENSE_MODE" "$V3_FAST_PATH_MAX_TOKENS" "$SYNTH_SERVER" "$SYNTH_MODEL" "$V3_CACHE_VERSION" "$DECIDER_CASCADE" "$DECIDER_CASCADE_ACCEPT" <<'PY'
import json, pathlib, subprocess, sys
out = pathlib.Path(sys.argv[1])
config = dict(zip(('profile', 'systems', 'model', 'safe_dir', 'controversial_dir', 'probes',
                   'think_server', 'decider_url', 'agent_server', 'bge_path', 'pdf_dir',
                   'v3_max_tokens', 'v3_dense_mode', 'v3_fast_path_max_tokens',
                   'synth_server', 'synth_model', 'v3_cache_version',
                   'decider_cascade', 'decider_cascade_accept'), sys.argv[2:]))
try:
    config['git_head'] = subprocess.check_output(
        ['git', 'rev-parse', 'HEAD'], stderr=subprocess.DEVNULL, text=True
    ).strip()
except Exception:
    config['git_head'] = 'zip-no-git'
path = out / 'benchmark_config.json'
if path.exists() and json.loads(path.read_text()) != config:
    raise SystemExit('Benchmark configuration changed; use a new OUT_DIR')
path.write_text(json.dumps(config, indent=2) + '\n')
PY
    run_preflight
    run_api_acceptance
    run_data
    freeze_inputs
    python3 -B benchmarks/safe_baselines/validate_run.py sources --out-dir "$OUT_DIR" --manifest "$OUT_DIR/manifest.json"
    if [[ "$PROBES_PATH" != "$OUT_DIR/probes.json" ]]; then cp "$PROBES_PATH" "$OUT_DIR/probes.json"; fi
    run_eval_modes "sequential,intro,aspect_auto,aspect_custom,query"
    run_score
    run_snapshot
    ;;
  *)
    echo "Invalid --phase: $PHASE" >&2; exit 2 ;;
esac

echo "DONE (phase=${PHASE}). Outputs in ${OUT_DIR}"
