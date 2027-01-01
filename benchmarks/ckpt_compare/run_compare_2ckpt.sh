#!/usr/bin/env bash
# Head-to-Head 2-Checkpoint Comprehensive Comparison Suite (B200 compliant, zero .git dependency).
#
# Supports comparing ANY two vLLM OpenAI-compatible checkpoints, including mixed thinking modes:
#   - Baseline A: summ-8b (:8180, MODEL_A_THINK=1)
#   - Candidate B: summ-8b-request / tron50 (:8191, MODEL_B_THINK=0)
#
# 4-Track Protocol:
#   Track A (--phase probe)   : Direct capability-ceiling stress test (D1..D7, NIAH 4k..30k)
#   Track B (--phase run_a/b) : BookSum full pipeline (40 held-out books x 5 modes; smoke = 8 books)
#   Track C (inside run_a/b)  : Controlled warm-up + c=1,8 perf block with nvidia-smi VRAM telemetry
#   Track D (--phase score)   : BGE-M3 coverage, metrics, Wilson/McNemar/Bootstrap+Holm report,
#                               judge_bundle (Luna pointwise), and blind AB/BA pairwise bundle
#
# Usage:
#   MODEL_A_LABEL=summ8b MODEL_A_URL=http://localhost:8180 MODEL_A_ID=summ-8b MODEL_A_THINK=1 \
#   MODEL_B_LABEL=tron50 MODEL_B_URL=http://localhost:8191 MODEL_B_ID=summ-8b-request MODEL_B_THINK=0 \
#   OUT_DIR=benchmarks/safe_baselines/results/compare_summ8b_vs_tron50 \
#   bash benchmarks/ckpt_compare/run_compare_2ckpt.sh --phase all --profile smoke
set -euo pipefail
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
HARNESS="$REPO_ROOT/benchmarks/safe_baselines"
ARENA="$REPO_ROOT/benchmarks/ckpt_arena"
PROBE_SCRIPT="$REPO_ROOT/scripts/probe_model_ceilings.py"

# Model A (Baseline) & Model B (Candidate)
MODEL_A_LABEL="${MODEL_A_LABEL:-summ8b}"
MODEL_A_URL="${MODEL_A_URL:-http://localhost:8180}"
MODEL_A_ID="${MODEL_A_ID:-summ-8b}"
MODEL_A_THINK="${MODEL_A_THINK:-1}"

MODEL_B_LABEL="${MODEL_B_LABEL:-tron50}"
MODEL_B_URL="${MODEL_B_URL:-http://localhost:8191}"
MODEL_B_ID="${MODEL_B_ID:-summ-8b-request}"
MODEL_B_THINK="${MODEL_B_THINK:-0}"

# Environment defaults (aligned with AGENTS.md)
SAFE_DIR="${SAFE_DIR:-/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/}"
if [[ -z "${CONTROVERSIAL_DIR:-}" ]]; then
  if [[ -d "/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL" ]]; then
    CONTROVERSIAL_DIR="/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL/"
  else
    CONTROVERSIAL_DIR="/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONSTROVERSIAL/"
  fi
fi
BGE_M3_PATH="${BGE_M3_PATH:-/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3}"
BGE_PYTHON="${BGE_PYTHON:-python3}"
BOOK_HAYSTACK="${BOOK_HAYSTACK:-/workspace/storage-shared/nlp/users/dungdx4/summ_infer5/summ_infer/vanban_sach.txt}"
BASE_RUN_DIR="${BASE_RUN_DIR:-}"
PROBES_PATH="${PROBES_PATH:-}"
GPU="${GPU:-0}"

# Benchmark knobs
DECIDER_MODE="${DECIDER_MODE:-off}"          # off = pure model isolation (Arena standard); selective = prod parity
DECIDER_URL="${DECIDER_URL:-}"
V3_MAX_TOKENS="${V3_MAX_TOKENS:-4096}"
V3_FAST_PATH_MAX_TOKENS="${V3_FAST_PATH_MAX_TOKENS:-22000}"
V3_DENSE_MODE="${V3_DENSE_MODE:-rrf}"
V3_THINK_POLICY="${V3_THINK_POLICY:-baseline}"
TEMPERATURE="${TEMPERATURE:-0.0}"
TIMEOUT="${TIMEOUT:-300}"
PERF_ROUNDS="${PERF_ROUNDS:-2}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/benchmarks/safe_baselines/results/compare_${MODEL_A_LABEL}_vs_${MODEL_B_LABEL}}"
PHASE="help"
PROFILE="smoke"
SKIP_PERF=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --phase) PHASE="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --skip-perf) SKIP_PERF=1; shift ;;
    -h|--help) PHASE="help"; shift ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ "$PHASE" == "help" ]]; then
  cat <<'EOF'
Usage: run_compare_2ckpt.sh --phase <prepare|probe|run_a|run_b|run_both|score|snapshot|all> [--profile smoke|full] [--skip-perf]

Key env vars:
  MODEL_A_LABEL / MODEL_A_URL / MODEL_A_ID / MODEL_A_THINK (default: summ8b / :8180 / summ-8b / 1)
  MODEL_B_LABEL / MODEL_B_URL / MODEL_B_ID / MODEL_B_THINK (default: tron50 / :8191 / summ-8b-request / 0)
  BASE_RUN_DIR   Optional existing run dir containing manifest.json (if omitted, builds fresh from SAFE_DIR/CONTROVERSIAL_DIR)
  DECIDER_MODE   off (default, isolates pure model capability) or selective (requires DECIDER_URL)
  BGE_M3_PATH    Local BGE-M3 directory (default per AGENTS.md)
  BOOK_HAYSTACK  Optional real Vietnamese book file for Track A NIAH haystack
  OUT_DIR        Output directory for all artifacts
EOF
  exit 0
fi

[[ "$PROFILE" == smoke || "$PROFILE" == full ]] || { echo "Invalid --profile: $PROFILE" >&2; exit 2; }
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

is_true() {
  case "${1,,}" in 1|true|yes|on) return 0 ;; *) return 1 ;; esac
}

bool_py() {
  if is_true "$1"; then echo "true"; else echo "false"; fi
}

check_endpoint() {
  local label="$1" url="$2" model_id="$3"
  python3 - "$label" "$url" "$model_id" <<'PY'
import json, sys, urllib.request
label, url, mid = sys.argv[1:]
with urllib.request.urlopen(url.rstrip("/") + "/v1/models", timeout=20) as resp:
    ids = [r.get("id") for r in json.load(resp).get("data", [])]
if mid not in ids:
    raise SystemExit(f"[{label}] Expected model {mid!r} at {url}, got {ids!r}")
print(f"  [OK] {label}: {mid} @ {url}")
PY
}

write_compare_config() {
  python3 - "$OUT_DIR/compare_config.json" \
    "$MODEL_A_LABEL" "$MODEL_A_URL" "$MODEL_A_ID" "$(bool_py "$MODEL_A_THINK")" \
    "$MODEL_B_LABEL" "$MODEL_B_URL" "$MODEL_B_ID" "$(bool_py "$MODEL_B_THINK")" \
    "$PROFILE" "$DECIDER_MODE" "$PERF_ROUNDS" <<'PY'
import json, pathlib, sys
out, al, au, ai, at, bl, bu, bi, bt, prof, dm, pr = sys.argv[1:]
cfg = {
    "model_a": {"label": al, "url": au.rstrip("/"), "id": ai, "enable_thinking": at == "true"},
    "model_b": {"label": bl, "url": bu.rstrip("/"), "id": bi, "enable_thinking": bt == "true"},
    "profile": prof,
    "decider_mode": dm,
    "perf_rounds": 1 if prof == "smoke" else int(pr),
}
pathlib.Path(out).write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

phase_prepare() {
  echo "=== [Track 0] Prepare frozen manifest, subsets & compare_config.json (profile=$PROFILE) ==="
  write_compare_config
  if [[ -n "$BASE_RUN_DIR" && -f "$BASE_RUN_DIR/manifest.json" ]]; then
    echo "  Reusing frozen manifest from $BASE_RUN_DIR/manifest.json"
    cp -f "$BASE_RUN_DIR/manifest.json" "$OUT_DIR/manifest_base.json"
    [[ -f "$BASE_RUN_DIR/run_meta.json" ]] && cp -f "$BASE_RUN_DIR/run_meta.json" "$OUT_DIR/base_run_meta.json"
    if [[ -d "$BASE_RUN_DIR/artifacts/books" ]]; then
      mkdir -p "$OUT_DIR/artifacts/books"
      cp -rn "$BASE_RUN_DIR/artifacts/books/." "$OUT_DIR/artifacts/books/" 2>/dev/null || true
    fi
  else
    echo "  Building fresh stratified manifest (30 SAFE + 10 CONTROVERSIAL)..."
    local extra=()
    [[ -n "$PROBES_PATH" && -f "$PROBES_PATH" ]] && extra+=(--probes-json "$PROBES_PATH")
    python3 -B "$HARNESS/build_manifest.py" \
      --out-dir "$OUT_DIR/manifest_build" \
      --safe-dir "$SAFE_DIR" \
      --controversial-dir "$CONTROVERSIAL_DIR" \
      --safe-limit 30 \
      --controversial-limit 10 \
      --seed 42 \
      "${extra[@]}"
    cp -f "$OUT_DIR/manifest_build/manifest.json" "$OUT_DIR/manifest_base.json"
    if [[ -d "$OUT_DIR/manifest_build/artifacts/books" ]]; then
      mkdir -p "$OUT_DIR/artifacts/books"
      cp -rn "$OUT_DIR/manifest_build/artifacts/books/." "$OUT_DIR/artifacts/books/" 2>/dev/null || true
    fi
  fi
  python3 -B "$HARNESS/validate_run.py" sources --out-dir "$OUT_DIR" --manifest "$OUT_DIR/manifest_base.json"
  python3 -B "$ARENA/build_perf_subset.py" --manifest "$OUT_DIR/manifest_base.json" --out "$OUT_DIR/perf_subset/perf_subset.json"
  python3 -B "$ARENA/build_perf_subset.py" --manifest "$OUT_DIR/manifest_base.json" --out "$OUT_DIR/smoke_subset/smoke_subset.json" --per-bucket 1 --n-controversial 2
  echo "  Prepared manifest_base.json, perf_subset.json, smoke_subset.json, warmup_book.json"
}

phase_probe() {
  echo "=== [Track A] Direct Capability-Ceiling Stress Test ($MODEL_A_LABEL vs $MODEL_B_LABEL) ==="
  check_endpoint "$MODEL_A_LABEL" "$MODEL_A_URL" "$MODEL_A_ID"
  check_endpoint "$MODEL_B_LABEL" "$MODEL_B_URL" "$MODEL_B_ID"
  local extra=()
  [[ -f "$BOOK_HAYSTACK" ]] && extra+=(--book-file "$BOOK_HAYSTACK")
  [[ "$SKIP_PERF" -eq 1 ]] && extra+=(--skip-perf)
  local tiers="4000,8000,16000,24000,30000"
  [[ "$PROFILE" == smoke ]] && tiers="4000,8000,16000"
  python3 -B "$PROBE_SCRIPT" \
    --target "${MODEL_A_LABEL}=${MODEL_A_URL}|${MODEL_A_ID}|$(bool_py "$MODEL_A_THINK")" \
    --target "${MODEL_B_LABEL}=${MODEL_B_URL}|${MODEL_B_ID}|$(bool_py "$MODEL_B_THINK")" \
    --niah-tiers "$tiers" \
    --concurrencies "1,8" \
    --save-blind-ab \
    --out-dir "$OUT_DIR/probe" \
    "${extra[@]}"
}

run_eval_once() {
  local manifest="$1" modes="$2" conc="$3" dest="$4" url="$5" mid="$6" think="$7" cache_ver="$8"
  local extra=(--v3-cache-version "$cache_ver" --v3-dense-mode "$V3_DENSE_MODE" --v3-max-tokens "$V3_MAX_TOKENS" --v3-fast-path-max-tokens "$V3_FAST_PATH_MAX_TOKENS" --v3-think-policy "$V3_THINK_POLICY" --v3-decider-mode "$DECIDER_MODE")
  is_true "$think" && extra+=(--enable-thinking)
  [[ "$DECIDER_MODE" == "selective" && -n "$DECIDER_URL" ]] && extra+=(--decider-url "$DECIDER_URL")
  [[ -d "$BGE_M3_PATH" ]] && extra+=(--bge-m3-path "$BGE_M3_PATH")
  python3 -B "$HARNESS/run_eval.py" \
    --manifest "$manifest" \
    --modes "$modes" \
    --systems booksum_v3 \
    --summ-infer-server "$url" \
    --summ-infer-model "$mid" \
    --v3-max-concurrency "$conc" \
    --temperature "$TEMPERATURE" \
    --timeout "$TIMEOUT" \
    "${extra[@]}" \
    --resume \
    --out-dir "$dest"
  python3 -B "$HARNESS/validate_run.py" results --out-dir "$dest" --manifest "$manifest" --systems "booksum_v3:$mid" --modes "$modes" --exact
}

run_one_checkpoint() {
  local label="$1" url="$2" mid="$3" think="$4"
  echo "=== [Track B+C] Evaluating checkpoint $label ($mid @ $url, enable_thinking=$(bool_py "$think"), profile=$PROFILE) ==="
  check_endpoint "$label" "$url" "$mid"
  [[ -f "$OUT_DIR/manifest_base.json" ]] || phase_prepare
  local full_modes="sequential,intro,aspect_auto,aspect_custom,query"
  local manifest="$OUT_DIR/manifest_base.json"
  [[ "$PROFILE" == smoke ]] && manifest="$OUT_DIR/smoke_subset/smoke_subset.json"
  local mdir="$OUT_DIR/checkpoints/$mid"
  local cache_ver="cmp-${label}-t$(bool_py "$think")"
  mkdir -p "$mdir"
  curl -fsS "${url%/}/v1/models" > "$mdir/endpoint_models.json"
  nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader > "$mdir/gpu_info.csv" 2>/dev/null || true

  echo "  -> Quality run ($full_modes, cache_version=$cache_ver)"
  run_eval_once "$manifest" "$full_modes" 8 "$mdir/quality" "$url" "$mid" "$think" "$cache_ver"

  if [[ "$SKIP_PERF" -eq 0 ]]; then
    local rounds="$PERF_ROUNDS"
    [[ "$PROFILE" == smoke ]] && rounds=1
    for ((r=1; r<=rounds; r++)); do
      local concs=(1 8)
      (( r % 2 == 0 )) && concs=(8 1)
      for c in "${concs[@]}"; do
        local dest="$OUT_DIR/perf/$mid/c${c}_r${r}"
        if [[ -f "$dest/.done" ]]; then
          echo "  -> Perf c=$c r=$r already done, skipping."
          continue
        fi
        rm -rf "$dest"; mkdir -p "$dest"
        echo "  -> Perf block c=$c r=$r (warm-up excluded)"
        local mon_pid=""
        nvidia-smi -i "$GPU" --query-gpu=timestamp,clocks.sm,temperature.gpu,power.draw,memory.used,utilization.gpu --format=csv -l 5 > "$dest/gpu_monitor.csv" 2>&1 & mon_pid=$!
        trap '[[ -z "${mon_pid:-}" ]] || kill "$mon_pid" 2>/dev/null || true' EXIT
        run_eval_once "$OUT_DIR/perf_subset/warmup_book.json" "intro,sequential" "$c" "$dest/warmup" "$url" "$mid" "$think" "${cache_ver}-wu"
        run_eval_once "$OUT_DIR/perf_subset/perf_subset.json" "intro,sequential,aspect_auto,query" "$c" "$dest" "$url" "$mid" "$think" "${cache_ver}-pf-c${c}-r${r}"
        kill "$mon_pid" 2>/dev/null || true
        wait "$mon_pid" 2>/dev/null || true
        trap - EXIT
        touch "$dest/.done"
      done
    done
  fi
  printf '%s\n' "$url" > "$mdir/endpoint.txt"
  touch "$mdir/.done"
  echo "  [DONE] $label ($mid)"
}

phase_score() {
  echo "=== [Track D] Statistical Merge, BGE Coverage, Metrics, Report & Judge Bundles ==="
  local merge_flags=()
  is_true "${ALLOW_INCOMPLETE:-0}" && merge_flags+=(--allow-incomplete --skip-validate)
  python3 -B "$SCRIPT_DIR/merge_and_stats.py" merge --out-dir "$OUT_DIR" "${merge_flags[@]}"
  if [[ -d "$BGE_M3_PATH" ]]; then
    "$BGE_PYTHON" -B "$HARNESS/bge_coverage.py" --out-dir "$OUT_DIR" --model-path "$BGE_M3_PATH"
    python3 -B "$HARNESS/validate_run.py" bge --out-dir "$OUT_DIR"
  else
    echo "  [WARN] BGE_M3_PATH not found ($BGE_M3_PATH); skipping BGE coverage."
  fi
  python3 -B "$HARNESS/recompute_metrics.py" --out-dir "$OUT_DIR" || echo "  [WARN] recompute_metrics.py skipped/warned"
  python3 -B "$HARNESS/export_judge_bundle.py" --out-dir "$OUT_DIR" --tar || echo "  [WARN] export_judge_bundle.py skipped/warned"
  python3 -B "$SCRIPT_DIR/merge_and_stats.py" report --out-dir "$OUT_DIR"
  echo "  Report ready: $OUT_DIR/compare_report.md"
}

phase_snapshot() {
  local parent name archive
  parent="$(dirname "$OUT_DIR")"; name="$(basename "$OUT_DIR")"; archive="${OUT_DIR}_snapshot.tar.gz"
  tar -czf "$archive" -C "$parent" "$name"
  (cd "$parent" && sha256sum "$(basename "$archive")" > "$(basename "$archive").sha256")
  echo "Snapshot ready: $archive"
}

case "$PHASE" in
  prepare)  phase_prepare ;;
  probe)    phase_probe ;;
  run_a)    run_one_checkpoint "$MODEL_A_LABEL" "$MODEL_A_URL" "$MODEL_A_ID" "$MODEL_A_THINK" ;;
  run_b)    run_one_checkpoint "$MODEL_B_LABEL" "$MODEL_B_URL" "$MODEL_B_ID" "$MODEL_B_THINK" ;;
  run_both)
    run_one_checkpoint "$MODEL_A_LABEL" "$MODEL_A_URL" "$MODEL_A_ID" "$MODEL_A_THINK"
    run_one_checkpoint "$MODEL_B_LABEL" "$MODEL_B_URL" "$MODEL_B_ID" "$MODEL_B_THINK"
    ;;
  score)    phase_score ;;
  snapshot) phase_snapshot ;;
  all)
    phase_prepare
    phase_probe
    run_one_checkpoint "$MODEL_A_LABEL" "$MODEL_A_URL" "$MODEL_A_ID" "$MODEL_A_THINK"
    run_one_checkpoint "$MODEL_B_LABEL" "$MODEL_B_URL" "$MODEL_B_ID" "$MODEL_B_THINK"
    phase_score
    ;;
  *) echo "Invalid --phase: $PHASE" >&2; exit 2 ;;
esac
