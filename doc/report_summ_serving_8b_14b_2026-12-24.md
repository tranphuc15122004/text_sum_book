# Báo cáo: serve model tóm tắt 8B / 14B (DFlash) trên server textsum-vdt21-2-0-0

Thời điểm lập: 2026-12-24 ~10:07 UTC. Đây là snapshot tại thời điểm đó — trạng thái GPU/process
thay đổi theo job khác trên máy, luôn kiểm tra lại bằng các lệnh ở mục 7.

Thư mục làm việc: `/workspace/storage-shared/nlp/users/dungdx4/summ_infer3/summ_infer`
(script `serve_models.sh`, `models.json`, `README.md`, log `serve_logs/`).

## 1. Tóm tắt nhanh

| Mục | Giá trị |
|---|---|
| Model 8B | `summ-8b` — Qwen3 8B SFT/GRPO, checkpoint `summ_agent_rl_v7` `global_step_2250` |
| Model 14B | `summ-14b` — Qwen3 14B, cùng bộ checkpoint |
| Speculative decoding | DFlash k=7 (draft `.../global_step_2250/dflash`) cho cả hai |
| Runtime | vLLM **0.34.0** (venv `dungdx4/venvs/vllm_new`), bật `VLLM_USE_V2_MODEL_RUNNER=1` |
| Port | 8B: 8180, 14B: 8114 |
| Đang chạy (10:06 UTC) | **chỉ `summ-8b`** trên **GPU 0**, `MEM_8B=0.45`, KV 58.53 GiB (~426k token) |
| GPU | 2× NVIDIA B200, 183 359 MiB/card. GPU 0: compute mode `Default`; GPU 1: `Prohibited` |

## 2. Đường dẫn model

```text
D   = /workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v7/summ_agent_rl/checkpoints/summ-think-monthly
M8  = $D/month-2026-11-think_8b_all-full/global_step_2250
M14 = $D/month-2026-11-think_14b_all-full/global_step_2250

MODEL_8B  = $M8/hf        SPEC_8B  = $M8/dflash
MODEL_14B = $M14/hf       SPEC_14B = $M14/dflash
```

- `global_step_2250` là bước mới nhất của cả hai (`latest_checkpointed_iteration.txt` = 2250).
- `hf/`: Qwen3ForCausalLM bf16, vocab 151936, `max_position_embeddings` 40960, tokenizer Qwen2
  (`model_max_length` 131072). 8B: 36 layer / hidden 4096 / 16.4 GB; 14B: 40 layer / hidden 5120 / 29.5 GB.
- `dflash/`: `DFlashDraftModel` — `block_size` 8, `speculative_tokens` **7** (đọc từ
  `speculators_config.proposal_methods[0]`), `draft_vocab_size` 32000, `mask_token_id` 151669,
  5 layer, `aux_hidden_state_layer_ids` [2,18,33] (8B) / [2,20,37] (14B); weights 2.29 GB / 3.79 GB.
  `verifier.name_or_path` trỏ đúng `.../global_step_2250/hf` của từng cỡ → phải serve cặp `hf` + `dflash` cùng `global_step`.
- `val_metrics.json`: 8B `full_acc_epoch` 0.779 / `eal_epoch` 6.10; 14B 0.790 / 6.19.
- Đối chiếu: `dflash` ở `global_step_2250` trùng bản đã bench (`eagle_work/8b/ckpt_dflash/2`, sha256
  `7f2955ae…871c82` khớp; 14B cùng config/training_state/val_metrics).

## 3. Môi trường & script

- **vLLM**: mặc định trong PATH là `/usr/local/bin/vllm` **0.24.0**; bản dùng để đo/serve DFlash là
  venv `/workspace/storage-shared/nlp/users/dungdx4/venvs/vllm_new` (**0.34.0**). Trong 0.34,
  `VLLM_USE_V2_MODEL_RUNNER=1` chỉ còn warning "redundant and can be unset"
  (`venv/.../vllm/platforms/interface.py:1481-1489`); vẫn nên `source` venv trước khi chạy.
- **serve_models.sh**:
  - `serve_models.sh:25` — `GPU=${GPU:-0}` → `CUDA_VISIBLE_DEVICES=$GPU` cho mọi server con.
  - `serve_models.sh:26` — `stop` = `pkill -f "vllm serve"` → **kill mọi vllm serve trong container**
    (không riêng server của mình); không đụng `bs_server.py`/job verl.
  - `serve_models.sh:28-50` — `spec_json()`: đọc `speculators_config` từ checkpoint draft; với
    `algorithm=dflash` sinh `{"model":"<dflash>","num_speculative_tokens":7,"method":"dflash"}`;
    biến `SPEC_K`/`SPEC_K_*` chỉ là fallback (echo "k=4" trên log là số fallback, giá trị thật 7 từ config).
  - `serve_models.sh:62` — có SPEC tự thêm `--max-num-batched-tokens 16384` (đổi bằng `BATCHED_TOKENS=`, `0` để tắt).
  - `serve_models.sh:55` — `MAX_MODEL_LEN` mặc định 32000 (ghi đè `MAXLEN_8B`/`MAXLEN_14B`).
  - `serve_models.sh:71` — chờ tối đa 900 s/model; timeout thì script thoát nhưng tiến trình vLLM vẫn có thể tiếp tục.
  - `serve_models.sh:77-84` — thứ tự bật: 14B (8114) → 8B (8180) → 8B-agent (8181) → general (8190)
    → 4B (8104) → 1.7B (8117) → 0.6B (8106); chỉ model có biến `MODEL_*` mới bật.
- **models.json** (đã khớp, không cần sửa): `8b` → `http://localhost:8180`, model `summ-8b`,
  `structured: true`; `14b` → `http://localhost:8114`, `summ-14b`.
- VRAM và ngưỡng: `gpu-memory-utilization` là tỉ lệ **trên tổng VRAM** (183 359 MiB),
  `requested = util × total`; vLLM 0.34 raise `ValueError` nếu `requested > free` lúc init
  (`venv/.../vllm/v1/worker/utils.py:734-790`). KV/token bf16: 8B ≈ 144 KiB (2×36×8×128×2 B),
  14B ≈ 160 KiB (2×40×8×128×2 B). Weights: 8B ~15.3 GiB + draft 2.1 GiB; 14B ~27.5 GiB + draft 3.5 GiB.

## 4. Trạng thái đã chạy (2026-12-24 10:06 UTC)

- `summ-8b` trên **GPU 0** (`CUDA_VISIBLE_DEVICES=0`), `MEM_8B=0.45` (~82.5 GiB), sẵn sàng sau
  320 s, `Available KV cache memory: 58.53 GiB` (~426k token), DFlash `num_speculative_tokens: 7`,
  `--max-num-batched-tokens 16384`. GPU 0 sau khi bật: 155 239 / 183 359 MiB đã dùng
  (gồm `bs_server.py` 3.1 GiB + worker job verl GRPO `summ_agent_rl_v9` ~69.5 GiB).
- GPU 1: ~72.6 GiB đang dùng bởi job verl nói trên; **compute mode `Prohibited`** (không tạo được CUDA context mới).

## 5. Lệnh serve đã dùng cho 8B (GPU 0)

```bash
cd /workspace/storage-shared/nlp/users/dungdx4/summ_infer3/summ_infer
source /workspace/storage-shared/nlp/users/dungdx4/venvs/vllm_new/bin/activate   # vLLM 0.34.0
export VLLM_USE_V2_MODEL_RUNNER=1
D=/workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v7/summ_agent_rl/checkpoints/summ-think-monthly
M8=$D/month-2026-11-think_8b_all-full/global_step_2250

bash serve_models.sh stop
GPU=0 MODEL_8B=$M8/hf SPEC_8B=$M8/dflash MEM_8B=0.45 bash serve_models.sh
```

## 6. Lệnh cho các tình huống khác

Chọn `MEM_*` sao cho tổng ≤ `VRAM trống / 183.4 GiB` (chạy `nvidia-smi` trước); mỗi 0.1 ≈ 18.3 GiB.

```bash
# Khi GPU trống hẳn: cả 2 trên 1 GPU (tổng 0.9 — như README)
MODEL_14B=$M14/hf SPEC_14B=$M14/dflash MEM_14B=0.5 \
MODEL_8B=$M8/hf   SPEC_8B=$M8/dflash   MEM_8B=0.4 \
bash serve_models.sh

# 14B một mình khi GPU trống
MODEL_14B=$M14/hf SPEC_14B=$M14/dflash MEM_14B=0.9 bash serve_models.sh

# 8B một mình khi GPU trống (cấu hình README)
MODEL_8B=$M8/hf SPEC_8B=$M8/dflash MEM_8B=0.9 bash serve_models.sh

# Stop (kill mọi "vllm serve" trong container)
bash serve_models.sh stop

# Muốn thêm --kv-cache-dtype fp8 (KV/token gấp đôi) thì serve_models.sh không có chỗ truyền cờ:
# phải sửa vllm serve (serve_models.sh:65-66) hoặc gọi vllm serve trực tiếp với cùng tham số.
# Muốn dùng GPU 1: thêm GPU=1, nhưng nếu GPU 1 đang Prohibited phải đổi compute mode:
#   nvidia-smi -c Default -i 1     (thay đổi toàn cục — ảnh hưởng job khác, cân nhắc trước)
```

## 7. Kiểm tra trạng thái

```bash
curl -s localhost:8180/v1/models | head -c 200      # 8B
curl -s localhost:8114/v1/models | head -c 200      # 14B
python -c "from summ_agent.service import SummService; print(SummService('models.json').status())"
# log: serve_logs/summ-8b.log, serve_logs/summ-14b.log
#   grep -E "Available KV cache memory|Application startup" serve_logs/summ-8b.log
# tiến trình:
ps -eo pid,args | grep "[v]llm serve"
nvidia-smi --query-gpu=index,compute_mode,memory.used --format=csv,noheader
```

## 8. Sự cố đã gặp & cách xử lý

| Triệu chứng | Nguyên nhân | Cách xử lý |
|---|---|---|
| `bash: link: No such file or directory` + lệnh không chạy | Để nguyên placeholder `<link hf>` → bash coi `<link` là redirect input | Thay bằng `$M8/hf` / `$M14/hf` |
| Serve bằng nhầm vLLM 0.24 | `vllm` trong PATH là `/usr/local/bin/vllm` 0.24.0 | `source .../venvs/vllm_new/bin/activate`; `vllm --version` → 0.34.0 |
| Server thứ 2 không lên khi 2×`MEM=0.9` cùng 1 GPU | 0.9+0.9 > 1 trên 183 GiB; `requested > free` lúc init | Tổng MEM ≤ ~0.9–0.95 (0.5/0.4 như README) |
| `CUDA error: CUDA-capable device(s) is/are busy or unavailable`; driver `CUDA_ERROR_DEVICE_UNAVAILABLE (46) from cuDevicePrimaryCtxRetain` | GPU 1 compute mode `Prohibited` | Chuyển sang GPU 0 (`Default`), hoặc `nvidia-smi -c Default -i 1` |
| Nạp chậm 5–10 phút, log chỉ có cảnh báo torch | Shared FS chậm khi job verl GRPO (summ_agent_rl_v9) đọc/ghi nặng | Chờ; timeout 900 s của script không kill tiến trình vLLM |
| Log echo `k=4` nhưng cần k=7 | echo in fallback `$K`; giá trị thật đọc từ `speculators_config` | Không cần làm gì (đã xác nhận `--speculative-config` k=7) |

## 9. Hiệu năng tham chiếu (README, đo trên vLLM 0.34)

| Cấu hình | Tăng tốc p50 |
|---|---|
| DFlash k=7 (8B) | 2.6–3.75× |
| DFlash k=7 (14B) | 3.4–5.3× (book ngắn 3.85–4.2×, book vừa/dài 2.4–3.0×, văn bản pháp luật 3.5–5.4×) |
| ngram k=4 | 1.5–1.9× |
| suffix k=4 | 1.7–2.2× |
| draft Qwen3 0.6B k=4 | 1.1–1.6× |
| EAGLE-3 | 0.6–1.0× (chậm hơn base) |

## 10. Tài liệu tham chiếu

- `README.md` mục "Speculative decoding" (dòng 64–74: kết luận đo; 77–90: lệnh serve, KS, KV).
- `serve_models.sh` (mô tả biến ở đầu file, dòng 1–22).
- Log bench: `bench_out/8b_book_v2/vllm_dflash_8b_k7.log`, `bench_out/14b_vbpl_v2/vllm_dflash_14b_k7.log`
  (vLLM 0.34.0, `speculative_config` method dflash k=7, `max_num_batched_tokens` 16384).
- Checkpoint: `$M8/dflash/train_command.txt`, `$M14/dflash/train_command.txt` (speculators 0.10.0a102).
