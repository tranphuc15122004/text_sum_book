#!/usr/bin/env bash
# Turnkey B200 deployment & evaluation script for BookSum v4.0 (zip-deploy safe: zero .git dependency).
# Defaults follow AGENTS.md and configs/b200_vllm*.yaml.
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# B200 environment defaults
BGE_M3_PATH="${BGE_M3_PATH:-/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3}"
SAFE_DIR="${SAFE_DIR:-/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/}"
if [[ -z "${CONTROVERSIAL_DIR:-}" ]]; then
  if [[ -d "/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL" ]]; then
    CONTROVERSIAL_DIR="/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL/"
  else
    CONTROVERSIAL_DIR="/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONSTROVERSIAL/"
  fi
fi
THINK_SERVER_8B="${THINK_SERVER_8B:-http://localhost:8180}"
THINK_SERVER_14B="${THINK_SERVER_14B:-http://localhost:8114}"
DECIDER_URL="${DECIDER_URL:-http://localhost:8300}"
BOOKSUM_API_URL="${BOOKSUM_API_URL:-http://localhost:8000}"
API_PORT="${API_PORT:-8000}"
TEXT_PDF="${TEXT_PDF:-data/sample/general_fiction/medium_jekyll_and_hyde/source.pdf}"
SCAN_PDF="${SCAN_PDF:-data/sample/ocr_test/scanned_math_excerpt/source.pdf}"
V3_MAX_TOKENS="${V3_MAX_TOKENS:-4096}"
V3_DENSE_MODE="${V3_DENSE_MODE:-rrf}"
V3_FAST_PATH_MAX_TOKENS="${V3_FAST_PATH_MAX_TOKENS:-22000}"
SYSTEMS_PROD="booksum_v3,summ_infer,summ_infer_decider,anhha_think,truncate_ss"

CMD="${1:-help}"
shift || true

check_url() {
  local name="$1" url="$2"
  if curl -sf --max-time 8 "$url" >/dev/null 2>&1; then
    echo "  [OK]   $name -> $url"
    return 0
  else
    echo "  [MISS] $name -> $url"
    return 1
  fi
}

cmd_preflight() {
  echo "=== BookSum v4.0 B200 Preflight ==="
  echo "Repo root: $REPO_ROOT"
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

  echo "=== Endpoints ==="
  check_url "summ-8b (:8180)" "${THINK_SERVER_8B%/}/v1/models" || true
  check_url "summ-14b (:8114)" "${THINK_SERVER_14B%/}/v1/models" || true
  check_url "jev-8b-r2 Decider (${DECIDER_URL})" "${DECIDER_URL%/}/health" || true
  check_url "BookSum API (:8000)" "${BOOKSUM_API_URL%/}/health" || true

  echo "=== Assets ==="
  [[ -d "$BGE_M3_PATH" ]] && echo "  [OK]   BGE-M3 -> $BGE_M3_PATH" || echo "  [MISS] BGE-M3 -> $BGE_M3_PATH"
  [[ -d "$SAFE_DIR" ]] && echo "  [OK]   SAFE_DIR -> $SAFE_DIR" || echo "  [MISS] SAFE_DIR -> $SAFE_DIR"
  [[ -d "$CONTROVERSIAL_DIR" ]] && echo "  [OK]   CONTROVERSIAL_DIR -> $CONTROVERSIAL_DIR" || echo "  [MISS] CONTROVERSIAL_DIR -> $CONTROVERSIAL_DIR"
  [[ -f "$TEXT_PDF" ]] && echo "  [OK]   TEXT_PDF -> $TEXT_PDF" || echo "  [MISS] TEXT_PDF -> $TEXT_PDF"
  [[ -f "$SCAN_PDF" ]] && echo "  [OK]   SCAN_PDF -> $SCAN_PDF" || echo "  [MISS] SCAN_PDF -> $SCAN_PDF"
}

cmd_serve_api() {
  local tier="${1:-8b}"
  local cfg="configs/b200_vllm.yaml"
  case "$tier" in
    8b)     cfg="configs/b200_vllm.yaml" ;;
    hybrid) cfg="configs/b200_vllm_hybrid.yaml" ;;
    14b)    cfg="configs/b200_vllm_14b.yaml" ;;
    *)
      echo "Invalid tier: $tier (expected 8b, hybrid, or 14b)" >&2
      exit 2
      ;;
  esac
  echo "=== Starting BookSum v4.0 API Server ($tier -> $cfg) on 0.0.0.0:${API_PORT} ==="
  exec python3 -B -m src.api.server --config "$cfg" --host 0.0.0.0 --port "$API_PORT"
}

cmd_smoke() {
  echo "=== BookSum v4.0 B200 Smoke (8 books + API acceptance) ==="
  SAFE_DIR="$SAFE_DIR" \
  CONTROVERSIAL_DIR="$CONTROVERSIAL_DIR" \
  BGE_M3_PATH="$BGE_M3_PATH" \
  THINK_SERVER="$THINK_SERVER_8B" \
  DECIDER_URL="$DECIDER_URL" \
  BOOKSUM_API_URL="$BOOKSUM_API_URL" \
  EXPECTED_MODEL="summ-8b" \
  V3_MAX_TOKENS="$V3_MAX_TOKENS" \
  V3_DENSE_MODE="$V3_DENSE_MODE" \
  V3_FAST_PATH_MAX_TOKENS="$V3_FAST_PATH_MAX_TOKENS" \
  OUT_DIR="${OUT_DIR:-benchmarks/safe_baselines/results/booksum_eval_v40_smoke}" \
  V3_MAX_CONCURRENCY="${V3_MAX_CONCURRENCY:-16}" \
  bash benchmarks/safe_baselines/run_b200_suite.sh \
    --phase full \
    --profile smoke \
    --systems "$SYSTEMS_PROD" \
    --think-policy "${THINK_POLICY:-baseline}"
}

cmd_bench_8b() {
  echo "=== BookSum v4.0 Full B200 Benchmark (summ-8b, 40 books, 5 systems) ==="
  local out_dir="${OUT_DIR:-benchmarks/safe_baselines/results/booksum_eval_v40_8b}"
  local probes_arg="${PROBES_PATH:-$out_dir/probes.json}"
  SAFE_DIR="$SAFE_DIR" \
  CONTROVERSIAL_DIR="$CONTROVERSIAL_DIR" \
  BGE_M3_PATH="$BGE_M3_PATH" \
  THINK_SERVER="$THINK_SERVER_8B" \
  DECIDER_URL="$DECIDER_URL" \
  BOOKSUM_API_URL="$BOOKSUM_API_URL" \
  EXPECTED_MODEL="summ-8b" \
  V3_MAX_TOKENS="$V3_MAX_TOKENS" \
  V3_DENSE_MODE="$V3_DENSE_MODE" \
  V3_FAST_PATH_MAX_TOKENS="$V3_FAST_PATH_MAX_TOKENS" \
  OUT_DIR="$out_dir" \
  PROBES_PATH="$probes_arg" \
  V3_MAX_CONCURRENCY="${V3_MAX_CONCURRENCY:-16}" \
  bash benchmarks/safe_baselines/run_b200_suite.sh \
    --phase full \
    --profile full \
    --systems "$SYSTEMS_PROD" \
    --think-policy "${THINK_POLICY:-baseline}"
}

cmd_bench_cascade() {
  echo "=== BookSum v4.3 Arm B: Decider-Gated Cascade (summ-8b + jev-8b-r2 -> summ-14b) ==="
  local synth_url="${SYNTH_SERVER:-$THINK_SERVER_14B}"
  local synth_mod="${SYNTH_MODEL:-summ-14b}"
  local accept_thr="${DECIDER_CASCADE_ACCEPT:-3.8}"
  local direct_m3="${DECIDER_CASCADE_DIRECT_MODE3:-1}"
  local cache_ver="${V3_CACHE_VERSION:-v4.4-hybrid}"
  local ref_dir="${REF_DIR:-benchmarks/safe_baselines/results/booksum_eval_v40_8b}"
  local out_dir="${OUT_DIR:-benchmarks/safe_baselines/results/booksum_eval_v44_cascade}"
  local arm_a_dir="${ARM_A_DIR:-benchmarks/safe_baselines/results/booksum_eval_v43_8b}"

  echo "  THINK_SERVER_8B=$THINK_SERVER_8B"
  echo "  SYNTH_SERVER=$synth_url (model=$synth_mod)"
  echo "  DECIDER_URL=$DECIDER_URL (accept=$accept_thr)"
  echo "  V3_CACHE_VERSION=$cache_ver"
  echo "  REF_DIR=$ref_dir"
  echo "  OUT_DIR=$out_dir"

  check_url "summ-8b" "${THINK_SERVER_8B%/}/v1/models"
  check_url "summ-14b" "${synth_url%/}/v1/models"
  check_url "jev-8b-r2 Decider" "${DECIDER_URL%/}/health"

  mkdir -p "$out_dir/artifacts"
  if [[ ! -f "$out_dir/manifest.json" || ! -f "$out_dir/probes.json" ]]; then
    if [[ ! -f "$ref_dir/manifest.json" || ! -f "$ref_dir/probes.json" ]]; then
      echo "ERROR: Frozen manifest/probes missing in REF_DIR=${ref_dir}. Set REF_DIR to booksum_eval_v40_8b or booksum_eval_v43_8b." >&2
      exit 1
    fi
    cp "$ref_dir/manifest.json" "$ref_dir/probes.json" "$out_dir/"
  fi
  if [[ ! -d "$out_dir/artifacts/books" && -d "$ref_dir/artifacts/books" ]]; then
    cp -a "$ref_dir/artifacts/books" "$out_dir/artifacts/"
  fi

  local run_env=(
    SAFE_DIR="$SAFE_DIR"
    CONTROVERSIAL_DIR="$CONTROVERSIAL_DIR"
    BGE_M3_PATH="$BGE_M3_PATH"
    THINK_SERVER="$THINK_SERVER_8B"
    SYNTH_SERVER="$synth_url"
    SYNTH_MODEL="$synth_mod"
    DECIDER_URL="$DECIDER_URL"
    DECIDER_CASCADE=1
    DECIDER_CASCADE_ACCEPT="$accept_thr"
    DECIDER_CASCADE_DIRECT_MODE3="$direct_m3"
    V3_CACHE_VERSION="$cache_ver"
    BOOKSUM_API_URL="$BOOKSUM_API_URL"
    EXPECTED_MODEL="summ-8b"
    V3_MAX_TOKENS="$V3_MAX_TOKENS"
    V3_DENSE_MODE="$V3_DENSE_MODE"
    V3_FAST_PATH_MAX_TOKENS="$V3_FAST_PATH_MAX_TOKENS"
    OUT_DIR="$out_dir"
    PROBES_PATH="$out_dir/probes.json"
    V3_MAX_CONCURRENCY="${V3_MAX_CONCURRENCY:-16}"
  )

  env "${run_env[@]}" bash benchmarks/safe_baselines/run_b200_suite.sh \
    --profile "${PROFILE:-full}" --systems "booksum_v3" --think-policy "${THINK_POLICY:-baseline}" --phase all
  env "${run_env[@]}" bash benchmarks/safe_baselines/run_b200_suite.sh \
    --profile "${PROFILE:-full}" --systems "booksum_v3" --think-policy "${THINK_POLICY:-baseline}" --phase score
  env "${run_env[@]}" bash benchmarks/safe_baselines/run_b200_suite.sh \
    --profile "${PROFILE:-full}" --systems "booksum_v3" --think-policy "${THINK_POLICY:-baseline}" --phase snapshot

  if [[ -d "$arm_a_dir" ]]; then
    python3 -B benchmarks/safe_baselines/summarize_cascade.py --arm-b "$out_dir" --arm-a "$arm_a_dir"
  else
    python3 -B benchmarks/safe_baselines/summarize_cascade.py --arm-b "$out_dir"
  fi
}

cmd_bench_hybrid() {
  echo "=== BookSum v4.0 Static Hybrid 90/10 Benchmark (summ-8b :8180 + summ-14b :8114 synthesis, DECIDER_CASCADE=0) ==="
  check_url "summ-14b (:8114)" "${THINK_SERVER_14B%/}/v1/models"
  local out_dir="${OUT_DIR:-benchmarks/safe_baselines/results/booksum_eval_v40_hybrid}"
  local probes_arg="${PROBES_PATH:-}"
  if [[ -z "$probes_arg" && -f "benchmarks/safe_baselines/results/booksum_eval_v40_8b/probes.json" ]]; then
    probes_arg="benchmarks/safe_baselines/results/booksum_eval_v40_8b/probes.json"
  elif [[ -z "$probes_arg" ]]; then
    probes_arg="$out_dir/probes.json"
  fi
  SAFE_DIR="$SAFE_DIR" \
  CONTROVERSIAL_DIR="$CONTROVERSIAL_DIR" \
  BGE_M3_PATH="$BGE_M3_PATH" \
  THINK_SERVER="$THINK_SERVER_8B" \
  SYNTH_SERVER="${SYNTH_SERVER:-$THINK_SERVER_14B}" \
  SYNTH_MODEL="${SYNTH_MODEL:-summ-14b}" \
  DECIDER_URL="$DECIDER_URL" \
  BOOKSUM_API_URL="$BOOKSUM_API_URL" \
  EXPECTED_MODEL="summ-8b" \
  V3_MAX_TOKENS="$V3_MAX_TOKENS" \
  V3_DENSE_MODE="$V3_DENSE_MODE" \
  V3_FAST_PATH_MAX_TOKENS="$V3_FAST_PATH_MAX_TOKENS" \
  OUT_DIR="$out_dir" \
  PROBES_PATH="$probes_arg" \
  V3_MAX_CONCURRENCY="${V3_MAX_CONCURRENCY:-16}" \
  bash benchmarks/safe_baselines/run_b200_suite.sh \
    --phase full \
    --profile full \
    --systems "booksum_v3" \
    --think-policy "${THINK_POLICY:-baseline}"
}

cmd_bench_14b() {
  echo "=== BookSum v4.0 Full B200 Benchmark (summ-14b DFlash k=7, 40 books) ==="
  check_url "summ-14b (:8114)" "${THINK_SERVER_14B%/}/v1/models"
  local out_dir="${OUT_DIR:-benchmarks/safe_baselines/results/booksum_eval_v40_14b}"
  local probes_arg="${PROBES_PATH:-}"
  if [[ -z "$probes_arg" && -f "benchmarks/safe_baselines/results/booksum_eval_v40_8b/probes.json" ]]; then
    probes_arg="benchmarks/safe_baselines/results/booksum_eval_v40_8b/probes.json"
  elif [[ -z "$probes_arg" ]]; then
    probes_arg="$out_dir/probes.json"
  fi
  SAFE_DIR="$SAFE_DIR" \
  CONTROVERSIAL_DIR="$CONTROVERSIAL_DIR" \
  BGE_M3_PATH="$BGE_M3_PATH" \
  THINK_SERVER="$THINK_SERVER_14B" \
  DECIDER_URL="$DECIDER_URL" \
  BOOKSUM_API_URL="$BOOKSUM_API_URL" \
  EXPECTED_MODEL="summ-14b" \
  V3_MAX_TOKENS="$V3_MAX_TOKENS" \
  V3_DENSE_MODE="$V3_DENSE_MODE" \
  V3_FAST_PATH_MAX_TOKENS="$V3_FAST_PATH_MAX_TOKENS" \
  OUT_DIR="$out_dir" \
  PROBES_PATH="$probes_arg" \
  V3_MAX_CONCURRENCY="${V3_MAX_CONCURRENCY:-12}" \
  bash benchmarks/safe_baselines/run_b200_suite.sh \
    --phase full \
    --profile full \
    --systems "booksum_v3" \
    --think-policy "${THINK_POLICY:-baseline}"
}

cmd_ablation_think() {
  echo "=== BookSum v4.0 Think Policy Ablation (baseline vs v38_balanced) ==="
  local base_out="${OUT_DIR:-benchmarks/safe_baselines/results/booksum_eval_v40_think_ablation}"
  local shared_probes="${PROBES_PATH:-}"
  if [[ -z "$shared_probes" && -f "benchmarks/safe_baselines/results/booksum_eval_v40_8b/probes.json" ]]; then
    shared_probes="benchmarks/safe_baselines/results/booksum_eval_v40_8b/probes.json"
  fi
  for pol in baseline v38_balanced; do
    echo "--- Running arm: ${pol} ---"
    local arm_out="${base_out}/${pol}"
    mkdir -p "$arm_out"
    if [[ -n "$shared_probes" && -f "$shared_probes" && ! -f "$arm_out/probes.json" ]]; then
      cp "$shared_probes" "$arm_out/probes.json"
    fi
    SAFE_DIR="$SAFE_DIR" \
    CONTROVERSIAL_DIR="$CONTROVERSIAL_DIR" \
    BGE_M3_PATH="$BGE_M3_PATH" \
    THINK_SERVER="$THINK_SERVER_8B" \
    DECIDER_URL="$DECIDER_URL" \
    BOOKSUM_API_URL="$BOOKSUM_API_URL" \
    EXPECTED_MODEL="summ-8b" \
    V3_MAX_TOKENS="$V3_MAX_TOKENS" \
    V3_DENSE_MODE="$V3_DENSE_MODE" \
    V3_FAST_PATH_MAX_TOKENS="$V3_FAST_PATH_MAX_TOKENS" \
    OUT_DIR="$arm_out" \
    V3_MAX_CONCURRENCY="${V3_MAX_CONCURRENCY:-16}" \
    bash benchmarks/safe_baselines/run_b200_suite.sh \
      --phase full \
      --profile "${PROFILE:-full}" \
      --systems "booksum_v3" \
      --think-policy "$pol"
  done
}

cmd_package_zip() {
  local zip_out="${1:-/tmp/text_sum_book_v40_deploy.zip}"
  echo "=== Packaging clean BookSum v4.0 zip (excluding .git, .venv, output, caches, bulky sample/artifacts) ==="
  rm -f "$zip_out"
  python3 - "$REPO_ROOT" "$zip_out" <<'PY'
import sys, zipfile
from pathlib import Path

root = Path(sys.argv[1]).resolve()
out_zip = Path(sys.argv[2]).resolve()
exclude_parts = {".git", ".venv", "__pycache__", ".pytest_cache", ".serena", "output", "node_modules", "server_artifacts", "datagen"}
keep_sample_files = {
    "data/sample/general_fiction/medium_jekyll_and_hyde/source.pdf",
    "data/sample/ocr_test/scanned_math_excerpt/source.pdf",
}
count = 0
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root)
        rel_str = rel.as_posix()
        parts = set(rel.parts)
        if parts & exclude_parts:
            continue
        if rel_str.startswith(("data/book_index/", "benchmarks/safe_baselines/results/")):
            continue
        if rel_str.startswith("data/sample/") and rel_str not in keep_sample_files:
            continue
        if rel_str.endswith((".pyc", ".pyo", ".zip", ".tar.gz", ".docx")):
            continue
        zf.write(p, arcname=rel_str)
        count += 1
print(f"Packaged {count} files -> {out_zip} ({out_zip.stat().st_size / (1024*1024):.2f} MB)")
PY
}

case "$CMD" in
  preflight)      cmd_preflight "$@" ;;
  serve_api)      cmd_serve_api "$@" ;;
  smoke)          cmd_smoke "$@" ;;
  bench_8b)       cmd_bench_8b "$@" ;;
  bench_cascade)  cmd_bench_cascade "$@" ;;
  bench_hybrid)   cmd_bench_hybrid "$@" ;;
  bench_14b)      cmd_bench_14b "$@" ;;
  ablation_think) cmd_ablation_think "$@" ;;
  package_zip)    cmd_package_zip "$@" ;;
  *)
    cat <<'EOF'
Usage: scripts/b200_v40_deploy_and_test.sh <command> [args]
Commands:
  preflight                Run v3-v4.0 unit tests and verify B200 endpoints/datasets/BGE-M3/PDF fixtures
  serve_api [8b|hybrid|14b] Launch BookSum v4.0 REST API server on port 8000
  smoke                    Run 8-book smoke + API acceptance test on summ-8b
  bench_8b                 Full 40-book B200 benchmark (5 systems, summ-8b :8180)
  bench_cascade            Arm B v4.3 Decider-Gated Cascade (summ-8b + jev-8b-r2 -> summ-14b, cache=v4.3-hybrid)
  bench_hybrid             Legacy v4.0 static Hybrid 90/10 benchmark (DECIDER_CASCADE=0; L3/Mode3 direct to 14B)
  bench_14b                Full 40-book B200 benchmark (booksum_v3 on summ-14b :8114 DFlash k=7)
  ablation_think           Compare think_policy=baseline vs v38_balanced on summ-8b
  package_zip [path]       Create clean zip archive for B200 `unzip -o` deploy (default /tmp/text_sum_book_v40_deploy.zip)
EOF
    ;;
esac
