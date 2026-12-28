#!/usr/bin/env bash
# Complete Luna scoring and reports on a personal machine after unpacking the snapshot.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
OUT_DIR="${OUT_DIR:-}"
KIND="${KIND:-}"
LUNA_BACKEND="${LUNA_BACKEND:-codex}"
LUNA_MODEL="${LUNA_MODEL:-gpt-6-luna}"
LUNA_CONCURRENCY="${LUNA_CONCURRENCY:-6}"
LUNA_TIMEOUT="${LUNA_TIMEOUT:-180}"
LUNA_MOCK="${LUNA_MOCK:-0}"
REEXPORT_BUNDLE="${REEXPORT_BUNDLE:-0}"
JUDGE_FULLTEXT_MAX_TOKENS="${JUDGE_FULLTEXT_MAX_TOKENS:-65536}"
[[ -n "$OUT_DIR" && -d "$OUT_DIR" ]] || { echo 'Set OUT_DIR to an extracted snapshot' >&2; exit 1; }
[[ "$KIND" == production || "$KIND" == arena ]] || { echo 'Set KIND to production or arena' >&2; exit 1; }
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
if [[ "$REEXPORT_BUNDLE" == 1 ]]; then
  echo "=== Re-exporting v2 full-context judge_bundle (fulltext_max_tokens=${JUDGE_FULLTEXT_MAX_TOKENS}) ==="
  python3 -B benchmarks/safe_baselines/export_judge_bundle.py \
    --out-dir "$OUT_DIR" \
    --fulltext-max-tokens "$JUDGE_FULLTEXT_MAX_TOKENS"
fi
[[ -f "$OUT_DIR/judge_bundle/judge_tasks.jsonl" && -f "$OUT_DIR/results.jsonl" && -f "$OUT_DIR/bge_coverage.jsonl" ]] || { echo 'Snapshot missing judge tasks, results or BGE coverage' >&2; exit 1; }
python3 - "$OUT_DIR" "$KIND" "$LUNA_BACKEND" "$LUNA_MODEL" "$LUNA_MOCK" "$REEXPORT_BUNDLE" "$JUDGE_FULLTEXT_MAX_TOKENS" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1]) / 'judge_local_config.json'
config = dict(zip(('kind', 'backend', 'model', 'mock', 'reexport_bundle', 'fulltext_max_tokens'), sys.argv[2:]))
config['judge_version'] = 'v2_full_context'
if path.exists() and json.loads(path.read_text()) != config:
    raise SystemExit('Judge configuration changed; use a fresh extracted snapshot')
if not path.exists() and (path.parent / 'luna_scores.jsonl').exists():
    raise SystemExit('Existing scores have no local judge configuration; use a fresh extracted snapshot')
path.write_text(json.dumps(config, indent=2) + '\n')
PY
args=(--backend "$LUNA_BACKEND" --model "$LUNA_MODEL" --concurrency "$LUNA_CONCURRENCY" --timeout "$LUNA_TIMEOUT")
[[ "$LUNA_MOCK" == 1 ]] && args+=(--mock)
python3 -B benchmarks/safe_baselines/luna_judge.py --bundle-dir "$OUT_DIR" "${args[@]}"
python3 -B benchmarks/safe_baselines/validate_run.py judge --out-dir "$OUT_DIR"
if [[ "$KIND" == arena ]]; then
  python3 -B benchmarks/ckpt_arena/make_repeat_bundle.py --bundle-dir "$OUT_DIR/judge_bundle" --out "$OUT_DIR/judge_rep" --fraction 0.25
  python3 -B benchmarks/safe_baselines/luna_judge.py --bundle-dir "$OUT_DIR/judge_rep" "${args[@]}"
  python3 -B benchmarks/safe_baselines/validate_run.py judge --out-dir "$OUT_DIR/judge_rep"
  cp "$OUT_DIR/judge_rep/luna_scores.jsonl" "$OUT_DIR/luna_scores_rep.jsonl"
fi
python3 -B benchmarks/safe_baselines/recompute_metrics.py --out-dir "$OUT_DIR" --luna-scores "$OUT_DIR/luna_scores.jsonl"
python3 -B benchmarks/safe_baselines/human_audit.py export --bundle-dir "$OUT_DIR/judge_bundle" --out "$OUT_DIR/human_audit_sheet.csv" --key-out "$OUT_DIR/blind_key.json"
if [[ "$KIND" == arena ]]; then
  python3 -B benchmarks/ckpt_arena/analyze_ckpt_arena.py --out-dir "$OUT_DIR"
else
  python3 -B benchmarks/safe_baselines/plot_results.py --dir "$OUT_DIR" --plots-dir "$OUT_DIR/plots"
fi
echo "Local judging and reports complete: $OUT_DIR"
