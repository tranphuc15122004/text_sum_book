# Repo Notes & Server Deployment Conventions (`textsum_book`)

## Server Deployment Workflow
- Code on the B200 server is updated by downloading a repository `.zip` archive and running `unzip -o` (there is **no `.git/` directory** on the server).
- All scripts, runners, and evaluation harnesses **must** tolerate running outside a Git repository (wrap `git rev-parse` with `stderr=subprocess.DEVNULL` and fallback cleanly instead of failing).
- Do not assume `git pull` works on the server; after committing/pushing locally, instruct the user to download the zip and `unzip -o` on the server.

## B200 Server Environment Defaults
- **Repo path on server:** `/workspace/storage-shared/nlp/users/phuctd8/phuc_projects/text_sum_book-main`
- **BGE-M3 path:** `/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3`
- **Served endpoints (externally managed):**
  - `THINK_SERVER=http://localhost:8180` (`summ-8b`)
  - `SYNTH_SERVER=http://localhost:8114` (`summ-14b`)
  - `DECIDER_URL=http://localhost:8300` (`jev-8b-r2`)
  - `BOOKSUM_API_URL=http://localhost:8000` (`booksum-v3`)
- **Dataset paths:**
  - `/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/`
  - `/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONTROVERSIAL/` (fallback `CONSTROVERSIAL/` handled automatically by `run_b200_suite.sh`)
- **Production benchmark systems:** skip `anhha_acc` by passing:
  `--systems "booksum_v3,summ_infer,summ_infer_decider,anhha_think,truncate_ss"`

## B200 Model Serving Command (`summ_agent_rl_v9` + `jev-8b-r2`)
Run directly from the repo root using `baselines/summ_infer/serve_models.sh` (no DFlash `SPEC_*` for `v9` checkpoints). **Important on air-gapped B200 (`vllm 0.34.0`):** pass `VLLM_EXTRA_ARGS="--attention-backend FLASH_ATTN"` (verified live on `textsum-product4-0-1`, `phucvenv` `torch 2.14.0+cu130`, `cuda 13.0`). Without it, FlashInfer `trtllm-gen` fails trying to resolve `edge.urm.nvidia.com` for `checksums.txt`; env vars `VLLM_ATTENTION_BACKEND` / `VLLM_USE_TRTLLM_ATTENTION=0` are removed/ignored in `vllm 0.34.0`. Observed VRAM on B200 (`183,359 MiB`): `jev-8b-r2` reserves `15.4 GiB` (`0.087` of `178 GiB`, cap `0.15 = 26.8 GiB`), `summ-14b` (`0.35`) ≈ `64.2 GiB`, `summ-8b` (`0.45`) ≈ `82.5 GiB`. For a tighter VRAM budget, lower to `MEM_14B=0.30 MEM_8B=0.25`.

```bash
cd /workspace/storage-shared/nlp/users/phuctd8/phuc_projects/text_sum_book-main
export VLLM_USE_V2_MODEL_RUNNER=1

D9=/workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v9/summ_agent_rl/checkpoints/summ-think-monthly
M14=$D9/month-2026-11-v2-think_14b_all-full/global_step_2750/hf
M8=$D9/month-2026-11-v2-think_8b_cpt_all-full/global_step_2800/hf

LOGDIR=/tmp/booksum_serve_logs \
GPU=0 \
MAX_MODEL_LEN=32000 \
VLLM_EXTRA_ARGS="--attention-backend FLASH_ATTN" \
DECIDER_MODEL=export/jev-8b-r2 DECIDER_PORT=8300 DECIDER_MEM=0.15 DECIDER_MAX_BATCH=8 \
MODEL_14B=$M14 MEM_14B=0.35 \
MODEL_8B=$M8   MEM_8B=0.45 \
bash baselines/summ_infer/serve_models.sh
```

- Fallback if `FLASH_ATTN` ever fails on another node: try `VLLM_EXTRA_ARGS="--attention-backend TRITON_ATTN"`.
- If running an older copy of `serve_models.sh` on B200 before unzipping the updated repo, invoke `vllm serve` directly with `--attention-backend FLASH_ATTN` (same `--served-model-name`, `--port`, `--dtype bfloat16`, `--gpu-memory-utilization`, `--max-model-len 32000` flags).
- `serve_models.sh` auto-skips `jev-8b-r2` if `localhost:$DECIDER_PORT/health` is already up; if port `8300` belongs to another job, set `DECIDER_PORT=8305` and pass `DECIDER_URL=http://localhost:8305`.
- Avoid `bash baselines/summ_infer/serve_models.sh stop` on shared containers (it runs `pkill -f "vllm serve"` globally); kill only your own PIDs if needed.
- Checkpoint note: `summ_agent_rl_v9` (`8b` step `2800`, `14b` step `2750`) differs from `v7` step `2250` used in `v3.7–v4.3`; use separate `OUT_DIR` names when benchmarking.
