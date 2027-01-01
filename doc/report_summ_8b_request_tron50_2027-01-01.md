# Báo cáo Knowledge Base: `summ-8b-request` (`models_8b_it_self_v2/tron50`)

Thời điểm khảo sát & xác minh trực tiếp trên B200 (`training-1b-v2-0-2`): **2027-01-01** (~07:24–07:49 UTC).
Nguồn phục vụ: `/workspace/storage-shared/nlp/users/dungdx4/summ_infer5/summ_infer`
(`serve_models.sh`, `models.json`, `summ_infer_request.patch`, log `serve_logs/summ-8b-request.log`).

## 1. Tóm tắt nhanh

| Mục | Giá trị |
|---|---|
| Tên model / key `models.json` | `summ-8b-request` / `8b-request` (`"general": true, "request": true, "enable_thinking": false`) |
| Endpoint / Cổng | `http://localhost:8191` (`summarize_request`, yêu cầu tự do) |
| Bản chất checkpoint | **Trộn trọng số 50/50 (`w_b = 0.5`)** giữa `Qwen3-8B` gốc và bản SFT `models_8b_it_self_v2/sft/hf` (`mean_rel_diff_a_b = 0.00678`) |
| Kiến trúc | `Qwen3ForCausalLM` `bfloat16`, 8.19B tham số, 36 layers, hidden 4096, 32/8 attn/KV heads, `max_position_embeddings` 40960 (`rope_type: "default"`, không YaRN) |
| Speculative decoding | Không có (`speculative_config=None`) |
| Runtime | **vLLM 0.34.0** (`phucvenv`), bắt buộc `--attention-backend FLASH_ATTN` trên B200 air-gapped |
| Tài nguyên đã đo (GPU 0) | `MEM_REQUEST=0.4` → **71,656 / 183,359 MiB** (~70.0 GiB); KV cache **53.2 GiB = 375,808 token** (**11.74×** @ 32k); nạp xong sau **274 s** (`safetensors` 7 s) |
| Chế độ thinking | **Luôn truyền `chat_template_kwargs: {"enable_thinking": false}`** (xem mục 4) |

## 2. Nguồn gốc & công thức huấn luyện (`Lineage`)

### 2.1 Đường dẫn checkpoint & sibling

```text
BASE   = /workspace/storage-shared/nlp/users/dungdx4/BERT/Qwen3-8B
SFT    = /workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v10/summ_agent_rl/data_months/2026-12/models_8b_it_self_v2/sft/hf
TRON50 = /workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v10/summ_agent_rl/data_months/2026-12/models_8b_it_self_v2/tron50
TRON70 = /workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v10/summ_agent_rl/data_months/2026-12/models_8b_it_self_v2/tron70
```

- `tron50/avg_info.json`: `a = Qwen3-8B`, `b = .../models_8b_it_self_v2/sft/hf`, `w_b = 0.5`, `mean_rel_diff_a_b = 0.00678`.
- `tron70/avg_info.json`: cùng cặp `a`, `b`, `mean_rel_diff_a_b = 0.00678`, nhưng `w_b = 0.7` (nghiêng về SFT hơn — chưa benchmark trực tiếp ở báo cáo này).
- Dung lượng `tron50`: **16 GB** (5 shard safetensors: 3.8G, 3.8G, 3.7G, 3.0G, 1.2G + `avg_info.json`, `chat_template.jinja`, `config.json`, `generation_config.json`, `tokenizer.json`, `tokenizer_config.json`).

### 2.2 Quá trình SFT gốc (`run_think_8b_it_self_v2_full_1231_0813.log`)

- **Trainer:** `verl.trainer.sft_trainer`, FSDP (`2` GPU, `bfloat16`, `model_dtype: fp32`, `use_remove_padding: true`, `enable_gradient_checkpointing: true`, `use_torch_compile: true`), dừng sau SFT (`STOP_AFTER_SFT=1`, không chạy RL GRPO tiếp).
- **Dữ liệu:**
  - Train: `data_mix/2026-12_only/sft_train.parquet` — **`15,926` mẫu**
  - Val: `data_months/2026-12/think/val_cum/sft_eval.parquet` — **`14,683` mẫu**
  - Dataset class: `JsonMultiTurnSFTDataset` (`enable_thinking_key=enable_thinking`, `enable_thinking_default=none`, `max_length=16384`, `truncation=right`).
- **Hyperparameters:** `lr=1e-5` (`constant`, `warmup=0`, `AdamW`, `weight_decay=0.01`, `clip_grad=1.0`), `train_batch_size=32`, `micro_batch_size_per_gpu=1`, `use_dynamic_bsz=True`, `max_token_len_per_gpu=16384`, `total_epochs=2`, **`994` steps** (`global_step_994`).
- **Số liệu kết thúc run (wandb offline):** `train/total_tokens(B) = 0.06592` (~65.9M tokens), `train/loss = 0.15065`, `train/grad_norm = 2.17205`, **`val/loss = 1.578`** (đánh giá cuối run), `mfu = 0.23997`, `perf/max_memory_allocated_gb = 77.69`, `perf/max_memory_reserved_gb = 173.58`.
- **Các nhánh thử nghiệm cùng đợt (`data_months/2026-12/`):** `models_8b_it_req`, `models_8b_it_free`, `models_8b_it_only`, `models_8b_it_only2`, `models_8b_it_only3`, `models_8b_it_self`, `models_8b_it_self_v2`, `models_4b_it_self`, `models_4b2507_it_self`, `models_14b_it_self`, `models_gptoss_20b_it_self`.

> [!NOTE]
> Vì `tron50` trộn 50/50 giữa `Qwen3-8B` gốc và bản SFT (`STOP_AFTER_SFT=1`, khác rất ít về độ lệch tương đối `0.00678`), model giữ rất mạnh khả năng tuân thủ chỉ dẫn tự do và tri thức tham số sẵn có của `Qwen3-8B`. Đổi lại, cần lưu ý rủi ro trộn tri thức nền vào bản tóm tắt sách/văn bản (xem mục 6).

## 3. Kiến trúc, Tokenizer & `generation_config.json`

- **`config.json`:** `Qwen3ForCausalLM`, `model_type: "qwen3"`, `dtype: "bfloat16"`, `num_hidden_layers: 36`, `hidden_size: 4096`, `intermediate_size: 12288`, `num_attention_heads: 32`, `num_key_value_heads: 8`, `head_dim: 128`, `hidden_act: "silu"`, `rms_norm_eps: 1e-6`, `vocab_size: 151936`, `tie_word_embeddings: false`, `sliding_window: null`, `layer_types`: toàn bộ `full_attention`, `max_position_embeddings: 40960`, `rope_parameters`: `{"rope_theta": 1000000, "rope_type": "default"}`.
- **`tokenizer_config.json`:** `Qwen2Tokenizer`, `model_max_length: 131072`, `bos_token: null`, `eos_token: "<|im_end|>"` (`151645`), `pad_token: "<|endoftext|>"` (`151643`). Lưu ý: trường `chat_template` trong `tokenizer_config.json` rỗng vì template nằm ở file riêng **`chat_template.jinja` (`4.1K`)**.
- **`generation_config.json`:** `do_sample: true`, `eos_token_id: [151645, 151643]`, `pad_token_id: 151643`, `temperature: 0.6`, `top_k: 20`, `top_p: 0.95`.
  - vLLM in cảnh báo: mặc định sampling của vLLM đã bị ghi đè bởi `generation_config.json` → muốn greedy cần truyền `"temperature": 0` từ client (hoặc launch với `--generation-config vllm`).

## 4. Hợp đồng Prompt & Cơ chế `enable_thinking`

### 4.1 Hợp đồng trong `summ_infer5` (`summ_infer_request.patch`)

- **`models.json`:**
  ```json
  "8b-request": {
    "server": "http://localhost:8191",
    "model": "summ-8b-request",
    "general": true,
    "request": true,
    "enable_thinking": false
  }
  ```
- **API:** `svc.summarize_request(texts, request, size=None, allow_fallback=False, **kw)` (cũng được gắn vào `integrations/fastapi_app.py`).
- **Định dạng tin nhắn:**
  - `system`: `"Bạn là trợ lý tóm tắt văn bản tiếng Việt. Làm đúng yêu cầu của người dùng, chỉ dùng thông tin trong văn bản; điều văn bản không có thì nói rõ là không nêu."`
  - `user` (1 văn bản): `f"{doc}\n\nYêu cầu của người dùng: {request}"`
  - `user` (nhiều văn bản): `"Văn bản 1:\nA.\n\nVăn bản 2:\nB.\n\nYêu cầu của người dùng: ..."`

### 4.2 Giải thích hành vi `<think>\n\n</think>\n\n` từ `chat_template.jinja`

Đoạn dòng 84–88 của `tron50/chat_template.jinja`:
```jinja
{%- if add_generation_prompt %}
    {{- '<|im_start|>assistant\n' }}
    {%- if enable_thinking is defined and enable_thinking is false %}
        {{- '<think>\n\n</think>\n\n' }}
    {%- endif %}
{%- endif %}
```
- Khi gửi **`enable_thinking: false`**: template chèn sẵn `<think>\n\n</think>\n\n` vào **prompt** (`in=145`), nên `content` trả về **sạch hoàn toàn** (`out=42`, `<think>=False`).
- Khi gửi **`enable_thinking: true` hoặc bỏ qua**: prompt không có thẻ đóng (`in=141`), nên **chính model** sinh cặp rỗng `<think>\n\n</think>\n\n` ở đầu `content` (`out=46`, `<think>=True`, `rc_len=0`).
- **Quy tắc bắt buộc cho client:** luôn gửi `"chat_template_kwargs": {"enable_thinking": false}` để không dính `<think>\n\n</think>\n\n` ở đầu kết quả.

## 5. Khởi động, Tài nguyên & Vận hành trên B200

### 5.1 Điểm cần lưu ý với `serve_models.sh`

Trong `summ_infer5/summ_infer/serve_models.sh` (dòng 86, 137):
- Có khai báo: `start summ-8b-request "${MODEL_REQUEST:-}" 8191 "${MEM_REQUEST:-0.4}" "${SPEC_REQUEST:-}" "$K"`.
- **Chưa tự nhận `VLLM_EXTRA_ARGS`**, trong khi trên B200 air-gapped (`vllm 0.34.0`, `phucvenv`) chạy mặc định sẽ crash ở `EngineCore` nếu thiếu `--attention-backend FLASH_ATTN`.
- Log dòng 32 có warning `flashinfer-cubin (0.6.18.post1) != flashinfer (0.7.3)` — không chặn khi dùng `FLASH_ATTN`, nhưng cần để ý nếu chuyển sang backend FlashInfer.

### 5.2 Lệnh serve trực tiếp (đã xác minh chạy thành công)

```bash
M=/workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v10/summ_agent_rl/data_months/2026-12/models_8b_it_self_v2/tron50
LOG=/workspace/storage-shared/nlp/users/dungdx4/summ_infer5/summ_infer/serve_logs/summ-8b-request.log

CUDA_VISIBLE_DEVICES=0 nohup vllm serve "$M" \
  --served-model-name summ-8b-request \
  --port 8191 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.4 \
  --max-model-len 32000 \
  --attention-backend FLASH_ATTN \
  > "$LOG" 2>&1 &
```

### 5.3 Lệnh tắt riêng cổng `8191` (an toàn cho các server khác)

```bash
pgrep -f -- "--port 8191" | xargs -r kill
```
*(Tránh dùng `bash serve_models.sh stop` trên máy dùng chung vì dòng 44 gọi `pkill -f "vllm serve"` toàn cục.)*

### 5.4 Thông số nạp & KV cache thực tế

| Chỉ số | Giá trị đo được |
|---|---|
| Bắt đầu → `Application startup complete` | `07:24:25 → 07:28:59` (**274 s** / ~4m34s) |
| Nạp safetensors (5 shard) | **7 s** (`1.48 s/it`) |
| `torch.compile` bytecode + graph (1..16384) | `6.76 s` + `9.24 s` |
| VRAM sử dụng (GPU 0, `MEM_REQUEST=0.4`) | **71,656 / 183,359 MiB** (còn trống 110,976 MiB) |
| Available KV cache memory | **53.2 GiB** |
| GPU KV cache size / concurrency @ 32k | **375,808 tokens** / **11.74×** |
| Feature bật sẵn trong vLLM 0.34 | `enable_prefix_caching=True`, `enable_chunked_prefill=True`, `CUDAGraphMode.FULL_AND_PIECEWISE` |

## 6. Kết quả Probe hành vi & Long-context (smoke test)

Toàn bộ test dùng `temperature=0`, `system` prompt chuẩn mục 4.1.

| Test | `enable_thinking` | Thời gian | `in / out` tok | `finish` | `<think>` | CJK | Kết quả |
|---|---|---:|---:|---|---|---|---|
| `tl;dr` (tin cầu 40m) | `false` | — | — | `stop` | Không | 0 | Đúng 1 câu súc tích đủ 3 số liệu (`40 mét`, `2 tỷ đồng`, `300 hộ dân`) |
| `tl;dr` (đường 2 km) | `false` | `0.20s` | `145 / 42` | `stop` | `False` | 0 | Súc tích, chuẩn xác |
| `tl;dr` (đường 2 km) | `true` | `0.20s` | `141 / 46` | `stop` | `True` (rỗng) | 0 | Nội dung giống hệt nhưng dư `<think>\n\n</think>\n\n` |
| `tl;dr` (đường 2 km) | bỏ qua | `0.19s` | `141 / 46` | `stop` | `True` (rỗng) | 0 | Giống `true` (dư `<think>\n\n</think>\n\n`) |
| `"đúng 3 ý chính dạng gạch đầu dòng"` | `false` | `0.32s` | `152 / 77` | `stop` | `False` | 0 | Đúng 3 gạch đầu dòng |
| `"3 ý chính thôi"` (`hoi()`) | `false` | — | — | `stop` | Không | 0 | Đúng 3 ý đánh số `1-2-3` |
| Grounded QA (kinh phí + số hộ) | `false` | `0.13s` | `157 / 29` | `stop` | `False` | 0 | Đúng (`5 tỷ đồng`, `hơn 400 hộ dân`) |
| Abstention QA (bà Vân) | `false` | `0.09s` | `155 / 21` | `stop` | `False` | 0 | Từ chối đúng: `"Văn bản không nêu cụ thể số tiền đền bù cho gia đình bà Vân."` |
| JSON (`response_format: json_object`) | `false` | `4.01s`* | `166 / 51` | `stop` | `False` | 0 | JSON hợp lệ, đúng 3 key yêu cầu (`*`lần đầu compile grammar) |
| Long-context (`vanban_sach.txt`, 30k ký tự đầu) | `false` | `11.96s` | `9271 / 402` | `stop` | `False` | 0 | Trả về 5 ý chính mạch lạc, 0 CJK, không bị cắt |

> [!WARNING]
> **Rủi ro cần kiểm chứng thêm khi benchmark chính thức:**
> 1. Trong test `vanban_sach.txt` ("Hồn Ma Đêm Giáng Sinh"), model ghi `"được viết năm 1843"` — cần kiểm tra lại xem con số `1843` có mặt trong 30k ký tự đầu của `vanban_sach.txt` hay do `Qwen3-8B` gốc nhớ từ pretraining (điều này quan trọng với tiêu chí grounding nghiêm ngặt của `BookSum`).
> 2. Chưa chạy benchmark diện rộng so trực tiếp `tron50` vs `tron70` vs `summ-8b` (`v7` / `v9`) trên 40 sách held-out, và chưa đo `p50/p95` ở `c=8` cho cả hai bên.

## 7. Kết quả Đối đầu Thực tế trên B200: `summ-8b` (`:8180`) vs `tron50` (`:8191`)

*(Đo ngày `2027-01-01` trên `training-1b-v2-0-2`; `summ-8b` dùng `enable_thinking=True` trên GPU 1, `tron50` dùng `enable_thinking=False` trên GPU 0; `DECIDER_MODE=off` để cô lập thuần model.)*

### 7.1 Track A — Yêu cầu tự do (`probe_model_ceilings.py`, 20 case hợp lệ ngoài D5)

| Chiều | `summ-8b` | `tron50` | Ghi chú thực tế |
|---|---:|---:|---|
| **Tổng (20 case ngoài D5)** | `14/20` (70%) | **`18/20` (90%)** | `tron50` vượt trội +20pp trên prompt tự do |
| `D1_counterfactual_grounding` | `4/4` (100%) | `4/4` (100%) | `tron50` không rò rỉ kiến thức nền trên 4 câu bẫy |
| `D2_abstention` | `2/4` (50%) | **`4/4` (100%)** | `summ-8b` trả nhầm số 2024 & **bịa** `"bác sĩ Lê Thu"` |
| `D2_answerable` | **`3/3` (100%)** | `2/3` (67%) | `tron50` thiếu cụm `"12 nạn nhân"` ở `d2_ans_policy_crime` |
| `D3_format_constraints` | `4/7` (57%) | **`6/7` (86%)** | `summ-8b` lộ spoiler, dính từ cấm `"tỷ"`, 28/25 từ; `tron50` chỉ vượt 1 từ (`66/65`) |
| `D4_multidoc_conflict` | `1/2` (50%) | **`2/2` (100%)** | `summ-8b` không cộng được `12+8+15=35` |
| `D6` Hygiene (trừ D5) | `0` CJK / `0` loop / **`17` `<think>` không đóng** | `0` CJK / `0` loop / **`0` `<think>`** | Ngoài prompt `think_mode`, `summ-8b` mở `<think>\n` không đóng `</think>` |
| `D7` Perf (`c=1` / `c=8`) | `0.33s / 0.35s` (`1,759.5 tok/s`) | `0.46s / 0.49s` (`1,821.5 tok/s`) | Thông lượng tổng ngang nhau (~`1.8k tok/s` @ `c=8`) |

*(Ghi chú: lượt `D5` bị HTTP 400 `32001 input tokens` do bản cũ trên server chưa vá `_chunk_long_text()` cho `vanban_sach.txt`; bản sửa đã được áp dụng ở local `scripts/probe_model_ceilings.py` và cần chạy lại `D5`.)*

### 7.2 Track B — Trong pipeline `BookSum` (5 sách × 4 mode = 20 task, `--profile smoke`)

| Chỉ số | `summ-8b` (`:8180`) | `tron50` (`:8191`) | Bên tốt hơn |
|---|---:|---:|---|
| **OK Rate** | `19/20` (95% — 1 `Empty summary` ở `intro`) | **`20/20` (100%)** | `tron50` (`0` lỗi) |
| **`SAFE` `sequential` p50 / p95** | **`33.7s / 39.8s`** | `46.3s / 86.1s` | `summ-8b` nhanh 1.4–2.2× |
| **`CTRL` `sequential` p50 / p95** | **`36.2s / 64.5s`** | `70.3s / 125.1s` | `summ-8b` nhanh ~2× |
| **`SAFE` `sequential` calls / tokens** | **`29.3 / 125.8k`** | `54.3 / 233.4k` | `summ-8b` rẻ gần 2× |
| **`CTRL` `sequential` calls / tokens** | **`45.5 / 156.5k`** | `106.5 / 329.8k` | `summ-8b` rẻ 2.1–2.3× |
| **`SAFE` `aspect_auto` words / cit.** | **`1,621 w` / `0.951`** | `770 w` / `0.811` | `summ-8b` sâu 2.1×, trích dẫn +14pp |
| **`SAFE` `aspect_custom` words / cit.** | **`1,719 w`** / `0.841` | `617 w` / `0.842` | `summ-8b` sâu 2.8× |
| **`SAFE` `intro` p50 / `Unsup/100w`** | **`4.20s` / `0.0`** | `7.52s` / `0.495` | `summ-8b` (trừ 1 lỗi rỗng) |
| **`CTRL` `aspect_auto` p50 / `Unsup/100w`** | `17.44s` / `0.029` | **`9.51s` / `0.0`** | `tron50` (nhưng ngắn hơn: `756w` vs `1,278w`) |

**Perf Block riêng của `tron50` (10 sách, 29 task, warm-up loại trừ):**
- `c=1`: `29/29` OK · `SAFE seq p50=82.3s (p95=378.5s)` · `CTRL seq p50=210.3s` · `SAFE intro p50=8.2s`
- `c=8`: `29/29` OK · `SAFE seq p50=41.9s (p95=105.2s)` · `CTRL seq p50=56.2s` · `SAFE intro p50=6.7s`

**Phân tích nguyên nhân gốc từ `call_logs`:**
- **Lỗi `Empty summary returned` của `summ-8b` (`4f1e7973e668c536`, `intro`):** `mode1_intro_gen` thực tế sinh **2 lần** (`in=7472`, `out=250` và `249` tokens, `trunc=False`, `~1.1–1.2s`), nhưng **`raw_output=''`** do mở `<think>` không đóng `</think>` (trùng khớp với `17/20` câu ở Track A) khiến bộ lọc strip sạch nội dung.
- **Vì sao `tron50` gọi `211` calls vs `summ-8b` `90` calls (`2.34×`) ở `cach-nguoi-phu-nu-xuat-chung-lanh-dao` (`sequential`):** gần như mọi chunk `mode2_l1_ch*_p*` của `tron50` bị retry **2 lần** (trong khi `summ-8b` chỉ retry 2 stage: `ch10_p3`, `l3_synthesis`). Kiểm tra 3 chunk mẫu của `tron50`:
  - Lần 1 (`trunc=False`): `ch4_p1` (`4288→663 tok`, `29.4s`), `ch5_p1` (`4064→746 tok`, `29.9s`), `ch7_p1` (`4139→896 tok`, `30.7s`) — tốn ~30s do dồn hàng đợi prefill lạnh.
  - Lần 2 (`trunc=False`, hưởng prefix cache): `ch4_p1` (`4288→404 tok`, **`2.19s`**), `ch5_p1` (`4064→556 tok`, **`3.11s`**), `ch7_p1` (`4139→892 tok`, **`4.81s`**).
  - Như vậy mức chậm **~2×** và tốn token **~2×** của `tron50` trong `BookSum` **chủ yếu do retry ở tầng harness (`verify_summary` / format `summarize_think`)**, không phải do `tron50` bị cắt hay bản thân decode chậm.

### 7.3 Kết luận tạm thời (Đề xuất Hybrid)

- **Không nên thay thẳng `summ-8b` bằng `tron50` trong luồng `BookSum` chính** trước khi xử lý tỷ lệ retry ~100% ở `mode2_l1` (hiện `tron50` gọi LLM gấp **1.9–2.3×**, tốn gấp **~2× token**, chậm ~2× ở `sequential`, và viết `aspect` ngắn hơn **2.1–2.8×** với `Citation Existence` thấp hơn ở `SAFE`).
- **Kiến trúc Hybrid tối ưu:** giữ `summ-8b` (`:8180`) cho `BookSum` `sequential`/`aspect`, và dùng **`tron50` (`:8191`)** chuyên cho `summarize_request` (yêu cầu tự do), câu hỏi từ chối khi thiếu dữ kiện, và tác vụ chống spoiler/ràng buộc định dạng.
- **Việc còn lại để chốt cuối cùng:** (1) cập nhật 4 file đã sửa lên B200, (2) chạy lại `D5` NIAH (`4k–30k`), (3) chạy `ALLOW_INCOMPLETE=1 --phase score` trên `cmp_summ8b_vs_tron50_smoke` (và cân nhắc `--profile full` 40 sách + chấm `BGE-M3` & `blind_booksum_ab.jsonl`).
