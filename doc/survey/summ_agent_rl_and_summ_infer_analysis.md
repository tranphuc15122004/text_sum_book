# Analysis of Reference Repositories: `summ_agent_rl` & `summ_infer`

**Date:** 2026-12-10  
**Sources:** `server_artifacts/summ_agent_rl.zip` (115 files) and `server_artifacts/summ_infer.zip` (60 files)

---

## 1. Overall

### 1.1 Two-Repo Ecosystem Overview

`summ_agent_rl` and `summ_infer` form a decoupled **training + inference ecosystem** for Vietnamese text summarization, built around a shared `summ_agent/` core package:

| Repository | Role | Core Stack | Key Responsibility |
|---|---|---|---|
| **`summ_agent_rl`** | Data, SFT, RL & Continual Training | `XiaomiMiMo/verl` (`mimo-oss`), PyTorch, FSDP, vLLM | Dataset construction, teacher distillation, SFT, GRPO/OPD training, unified reward scoring |
| **`summ_infer`** | Serving, Verification, Acceleration & Tools | Python >= 3.10 **stdlib only**, vLLM (`0.34`), `speculators`, `mcp` | Multi-model routing, rule-based verification + retry, long-doc chunking, speculative decoding, MCP server |

```mermaid
flowchart LR
    subgraph Train["summ_agent_rl (Training)"]
        DATA["Data Prep & Mix<br/>(build_mix.py)"] --> SFT["SFT Warm-Up<br/>(run_sft.sh)"]
        SFT --> GRPO["GRPO RL + LARFT<br/>(run_grpo_think.sh)"]
    end

    subgraph Sync["Shared Core (summ_agent/)"]
        CORE["think_mode.py, styles.py,<br/>length_control.py, harmony.py,<br/>legal.py, persona.py, structured.py"]
    end

    subgraph Infer["summ_infer (Production Inference)"]
        VLLM["vLLM 0.34 + DFlash<br/>(serve_models.sh)"] --> SVC["SummService + Verify + Decoding<br/>(service.py, verify.py, decoding.py)"]
        SVC --> MCP["MCP Server<br/>(summ_mcp.py)"]
    end

    GRPO -->|HF Checkpoint| VLLM
    CORE -.->|prompts & parsers must match| Train
    CORE -.->|copied + extended| Infer
```

> [!WARNING]
> **Sync Drift Caveat:** `summ_infer/summ_agent/` is a copied subset of `summ_agent_rl/summ_agent/` with inference-only additions (`artifacts.py`, `decoding.py`). Several shared files (`client.py`, `service.py`, `verify.py`, `think_mode.py`, `legal.py`, `persona.py`) have already diverged between the two zips. Any prompt or parser change in `summ_agent_rl` must be selectively synced to `summ_infer` without overwriting inference-only features.

### 1.2 Overall Analysis & Cross-Repo Takeaways for `textsum_book`

- **Clean Separation of Concerns:** Training (`verl`, FSDP, PyTorch, judges) is completely isolated from serving (`summ_infer` requires only Python >= 3.10 stdlib on the client side).
- **End-to-End Length Control Philosophy:** Length is treated as a first-class constraint at *every* stage:
  1. Data generation (`gen_book_data.py` fits target length from dev pairs).
  2. SFT filtering (`gen_sft_think.py` drops mismatched-length references).
  3. RL reward (`think_mode.py` peak Gaussian reward + `larft.py` hindsight counting loss).
  4. Inference (`decoding.py` closed-loop `length_target` + `trim_to()`).
- **Immediate Wins vs. Longer-Term Investments for `textsum_book`:**
  - *Immediate (zero training):* Adopt `summ_infer`'s closed-loop `length_target` + `trim_to()`, deterministic `unsupported_items()` / `artifacts.py` checks, `1.5x max_tokens` truncation recovery, and `ngram`/`suffix` speculative decoding on vLLM `0.34`.
  - *Medium-term (when `Qwen3-4B` checkpoint stabilizes):* Train a `DFlash` draft for Phase 2 throughput, and consider `gen_book_data.py`'s power-law length estimator for unprompted book summaries.
  - *Long-term (if fine-tuning/RL our own SLM):* Use peak-shaped length rewards + LARFT and verify `lm_head.weight` on any NeMo-converted checkpoints.

---

## 2. `summ_agent_rl`

### 2.1 Component & Checkpoint Training Graph

A checkpoint progresses through **Data Prep $\rightarrow$ SFT Warm-Up $\rightarrow$ FSDP-to-HF Merge $\rightarrow$ GRPO RL (+ optional LARFT)**:

```mermaid
flowchart TD
    subgraph Data["1. Data Prep & Synthetic Generation"]
        RAW["sds.jsonl / mds.jsonl<br/>(5 core styles)"] --> BTD["scripts/build_think_data.py"]
        BOOKS["Raw Books / Dev Pairs"] --> GBD["scripts/gen_book_data.py<br/>(power-law N, teacher)"]
        VBPL["VBPL Parquet"] --> SLD["scripts/select_legal_docs.py"] --> GLD["scripts/gen_legal_data.py"]
        RAW --> GPD["scripts/gen_persona_data.py"] --> BPT["scripts/build_persona_think_data.py"]
        RAW --> GSD["scripts/gen_structured_data.py"]
        RAW --> BED["scripts/build_extract_data.py"]
        BTD & GBD & GLD & BPT & GSD & BED --> MIX["scripts/build_mix.py<br/>(8-group ratio mixer)"]
        BTD --> GST["scripts/gen_sft_think.py<br/>(drops length_rel != fits)"]
    end

    subgraph SFT["2. Stage 1 — SFT Warm-Up (run_sft.sh)"]
        BASE["Base HF Model<br/>(Qwen3 / gpt-oss-20b-bf16)"] --> SFTT["verl.trainer.sft_trainer<br/>(FSDP, lr=1e-5, 3 epochs)"]
        MIX -->|sft_train.parquet| SFTT
        GST -->|sft_train.parquet| SFTT
        SFTT --> MERGE["verl.model_merger merge<br/>(FSDP -> HF checkpoint)"]
    end

    subgraph RL["3. Stage 2 — GRPO RL (run_grpo_think.sh)"]
        MERGE -->|MODEL_PATH| PPO["verl.trainer.main_ppo<br/>(adv_estimator=grpo, n=8 rollouts)"]
        MIX -->|grpo_train.parquet| PPO
        PPO -->|vLLM rollout| RESP["8 Candidate Responses<br/>(&lt;think&gt;...&lt;/think&gt; + summary)"]
        RESP --> RW["summ_agent/think_mode.py<br/>compute_score()"]
        JUDGE["Optional LLM Judge<br/>(SUMM_JUDGE_URL)"] --> RW
        CLF["Optional Style Classifier<br/>(SUMM_STYLE_CLF)"] --> RW
        RW -->|scalar reward + metrics| PPO
        LARFT["summ_agent/larft.py<br/>(via sitecustomize.py, optional)"] -.->|aux NLL loss λ_t * L_aware| PPO
        PPO --> CKPT["Final RL HF Checkpoint"]
    end
```

### 2.2 Training Modes & Multi-Task Mix

#### Training Paradigms (`README.md`, `summ_agent/`)
1. **Mode A — Think Single-Turn (Primary / Recommended):**
   - Model outputs structured planning inside `<think>...</think>` (`Người đọc` [optional] $\rightarrow$ `Văn phong` $\rightarrow$ `Độ dài` $\rightarrow$ `Câu trích: d0_s1, ...`) followed by the abstractive summary.
   - Supports `given` mode (style provided in prompt) and `infer` mode (model predicts the best style).
2. **Mode B — Tool-Using Agent (`env_core.py`, `verl_tools.py`):**
   - Multi-turn RL over a stateful `Episode` with a sentence-read budget and 4 tools: `read_document`, `search` (BM25), `mark_evidence`, and `submit_summary`.
3. **Mode C — MiMo Harness (`summ_agent/mimo/`):**
   - Wraps the same `Episode` in `mimoagent`'s `DefaultAgent` with token-in/token-out rollouts via `recipes/general`.
   - Exports a token-level `tool_call_error_mask` (format + semantic tool errors) for `algorithm.tool_call_error_penalty` credit assignment (`monitor`, `adv_reduction`, `adv_signed`, `mask`).
4. **On-Policy Distillation (`scripts/run_opd_think.sh`):**
   - Distills an SFT-trained `Qwen3-32B` teacher into smaller students (`OPD_MODE=hybrid|pure`); requires identical tokenizers.

#### 8-Group Multi-Task Mix (`styles.py`, `scripts/build_mix.py`)
| Group | Description | Default SFT Ratio | Default GRPO Ratio |
|---|---|---|---|
| `think` | 5 general styles (`daily`, `journalism`, `scientific`, `administrative`, `political`) | 0.30 | 0.33 |
| `sapo` | Vietnews news lead (1–2 sentences, `given` only) | 0.22 | 0.22 |
| `huong_dan` | WikiLingua step-by-step imperatives (`given` only) | 0.08 | 0.08 |
| `sach` | Book summaries (3rd-person narrative/argument, `given` only) | 0.06 | 0.08 |
| `persona` | 10 reader personas (`persona.py`) | 0.06 | 0.06 |
| `structured` | Government/administrative Markdown (`**N. TIÊU ĐỀ**`, `---`) | 0.12 | 0.08 |
| `legal` | Legal norm documents with `Điều/khoản/điểm` citations | 0.06 | 0.05 |
| `extract` | Extractive key-sentence selection (`[id] sentence`) | 0.10 | 0.10 |

### 2.3 Structure of a Training Sample (Think Mode)

#### A. RL Sample (`train.parquet` from `build_think_data.py`)
Used by `verl.trainer.main_ppo`. Notice `free_ratio=0.3` keeps samples whose requested `length_spec` does **not** match `ground_truth` (`length_rel` = `longer` or `shorter`) so RL teaches genuine length control:

```json
{
  "data_source": "vi_summ_think_given",
  "agent_name": "single_turn_agent",
  "ability": "summarization",
  "prompt": [
    {
      "role": "system",
      "content": "Bạn là trợ lý tóm tắt văn bản tiếng Việt. Mỗi câu trong văn bản có mã dạng [d0_s3]...\n0. Người đọc (nếu có)\n1. Văn phong: <mã>\n2. Độ dài: <yêu cầu>\n3. Câu trích: <mã câu>"
    },
    {
      "role": "user",
      "content": "Hãy tóm tắt văn bản dưới đây.\nVăn phong yêu cầu: journalism — ...\nĐộ dài yêu cầu: từ 3 đến 5 câu.\n\n[d0_s0] Câu 1...\n[d0_s1] Câu 2..."
    }
  ],
  "reward_model": {
    "style": "rule",
    "ground_truth": "<human reference summary>"
  },
  "extra_info": {
    "uid": "doc_123",
    "style": "journalism",
    "style_mode": "given",
    "length_rel": "fits",
    "env": "{\"docs\": [...], \"gold_evidence_ids\": [\"d0_s0\", \"d0_s2\"], \"style\": \"journalism\", \"style_mode\": \"given\", \"length_spec\": {\"unit\": \"sentence\", \"min\": 3, \"max\": 5, \"kind\": \"range\"}}"
  }
}
```

#### B. SFT Sample (`sft_train.parquet` from `gen_sft_think.py`)
Used by `verl.trainer.sft_trainer` (`JsonMultiTurnSFTDataset`). Samples with `length_rel != "fits"` are **dropped** so SFT never trains the model to violate length instructions:

```json
{
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "Hãy tóm tắt văn bản dưới đây...\nĐộ dài yêu cầu: từ 3 đến 5 câu.\n\n[d0_s0] ..."},
    {
      "role": "assistant",
      "content": "<think>\nVăn phong: journalism\nĐây là văn phong được yêu cầu (báo chí). Cần thể hiện: ...\nĐộ dài: 3-5 câu\nÝ chính: (optional teacher rationale)\nCâu trích: d0_s0, d0_s2\n</think>\n\n<reference summary (ground_truth)>"
    }
  ],
  "enable_thinking": true,
  "uid": "doc_123",
  "style": "journalism",
  "style_mode": "given"
}
```

### 2.4 Reward Function & Auxiliary Loss (`think_mode.py`, `larft.py`)

```mermaid
flowchart TD
    IN["Model Output + env JSON + ground_truth"] --> PARSE["harmony_to_think() + parse_output()"]
    PARSE --> DISP{"env.task_type?"}
    DISP -->|extract| EXT["extractive.extract_score()<br/>(rule F1 + verbatim + count)"]
    DISP -->|legal| LEG["legal.legal_score()<br/>(citations + status + judge)"]
    DISP -->|structured| STR["structured.structured_score()<br/>(Markdown + numbers/dates + judge)"]
    DISP -->|standard think / persona / dataset| GATE{"format_ok?<br/>(&lt;think&gt; order, style, length, valid_ids, len >= 5)"}

    GATE -->|No| NEG["score = -1.0 + 0.2*has_think + 0.2*has_style + 0.2*has_ids"]
    GATE -->|Yes| COMP["Compute Components [0..1]"]

    subgraph Components["Weighted Reward Components"]
        C1["style_acc (0.05 given / 0.15 infer)"]
        C2["evidence (0.15): soft F1 vs gold_evidence_ids"]
        C3["consistency (0.15): lexical grounding to cited sents"]
        C4["quality (0.25): length-aware ROUGE-L + LLM judge"]
        C5["out_style (0.20 given / 0.10 infer): judge + style_clf"]
        C6["length (0.15 -> 0.30 if spec / 0.35 if sach): peak Gaussian"]
        C7["length_plan (0.05): same_spec(plan, spec)"]
        C8["dataset rouge2 (0.40 for sapo/huong_dan)<br/>or persona (checklist/guess/readability/change)"]
    end

    COMP --> Components --> SUM["Weighted Average"]
    SUM --> PEN["Subtract Penalties:<br/>- 0.05 * invalid_ids (max 0.20)<br/>- long think_len &gt; 400 (max 0.20)<br/>- persona content_lock_bad (max 0.40)"]
    PEN --> FINAL["Clip to [-1.0, 1.0]"]
```

- **Peak-Shaped Length Reward (`length_reward`):**
  - Explicit word spec: `0.5 * base + 0.5 * exp(-(rel / 0.08)^2)`
  - Dataset style (`sach`) without explicit spec: `0.2 * base + 0.8 * exp(-(rel / 0.15)^2)`
- **LARFT Hindsight Length Awareness (`larft.py` + `sitecustomize.py`):**
  - Each GRPO step, policy rollouts (prose `think` outputs only) are re-labeled with exact syllable + sentence counts (`<so_tu>N</so_tu><so_cau>M</so_cau>`) and backpropagated with auxiliary NLL loss `λ_t * L_aware` (warmup + cosine decay from `λ_max=0.01`).

### 2.5 Specialized Data Pipelines & Hardware Fixes
- **Book Data (`gen_book_data.py`):** Generates teacher summaries across `chapter`, `chapter_part`, `multi`, `excerpt`, `book` (hierarchical), and `book_full` (YaRN long-context). Fits target length from dev pairs via $N = c \cdot L^b \cdot (1 + \text{dialogue\_ratio})^d$ and performs a 1-turn `FIX_TMPL` rewrite if out of tolerance.
- **Legal Data (`select_legal_docs.py`, `gen_legal_data.py`):** Cleans VBPL markdown, reconstructs flattened `Chương/Mục/Điều/khoản` headers, and filters teacher outputs for citation accuracy.
- **Monthly Continual Pipeline (`run_month.sh`):** Content-hash `data_registry/` locks `val/sft/rl` splits permanently, supporting `MODE=light` (replay GRPO) and `MODE=full` (SFT + GRPO).
- **`gpt-oss-20b` & NeMo Fixes:** `harmony.py` normalizes `analysis`/`final` channels; `patch_vllm_gptoss.py` maps LoRA `routed_experts`; `--moe-backend triton` avoids FlashInfer CUTLASS garbage outputs; `init_special_tokens.py` fixes all-zero `lm_head.weight` on NeMo-converted 4B checkpoints.

### 2.6 Analysis & Insights from `summ_agent_rl` for `textsum_book`
1. **Book Length Estimation (`gen_book_data.py`):** Incorporating dialogue ratio into a power-law target rule reduced relative length error on dev books from ~48% (length-only) to ~43%—a lightweight heuristic we can test on `textsum_book` dev pairs for unprompted summaries.
2. **Peak-Shaped Length Reward + LARFT:** If we later fine-tune/RL our own book SLM, flat interval rewards (`[0.85N, 1.15N]`) leave long summaries uncalibrated; `LEN_REWARD="peak"` + LARFT's hindsight counting loss directly address this.
3. **NeMo 4B Checkpoint Pitfall:** Always run an `lm_head.weight` norm check (`init_special_tokens.py` pattern) before SFT on any NeMo-converted `Qwen3-4B` model.

---

## 3. `summ_infer`

### 3.1 Serving, Verification & Acceleration Graph

```mermaid
flowchart LR
    subgraph Callers["Callers"]
        PY["Python Caller / run_folder.py"]
        MCP["Agent Harness<br/>(Claude Code / Codex / DeepSeek)"] -->|"Streamable HTTP :8300 / stdio"| MCPS["mcp_server/summ_mcp.py<br/>(LRU cache 256, DOC_ROOT sandbox)"]
    end

    PY & MCPS --> SVC["SummService (service.py + models.json)"]

    subgraph Logic["Routing, Chunking & Decoding"]
        SVC -->|"summarize_auto()"| ROUTE{"is_free_form(req)?"}
        ROUTE -->|Yes / structured without trained| GEN["general model (:8190)<br/>prompts/nghi_truong.txt"]
        ROUTE -->|No| TRAINED["Trained model (:8106..:8120)<br/>with health check + fallback"]
        TRAINED --> LONG{"syllables &gt; max_syllables<br/>or ContextLengthError?"}
        LONG -->|Yes| CHUNK["Parallel chunk (3000 syl)<br/>+ recursive merge (depth <= 3)"]
        LONG -->|No| DEC["decoding.py<br/>optional length_target / trim / MBR"]
        CHUNK --> DEC
    end

    subgraph vLLM["vLLM 0.34 Servers (serve_models.sh)"]
        GEN & DEC --> VLLM["vLLM Engine<br/>(VLLM_USE_V2_MODEL_RUNNER=1)"]
        DFLASH["DFlash Draft (k=7)<br/>trained via eagle/run_eagle.sh"] -.->|"2.6–5.3x speedup"| VLLM
    end

    VLLM --> ART["artifacts.py<br/>strip_artifacts() + detokenize()"]
    ART --> VER{"verify.py<br/>format, length, clean, unsupported=0, legal"}
    VER -->|Fail & attempts &lt; 3| RETRY["Retry at temp=0.7<br/>(max_tokens *= 1.5 if truncated)"] --> VLLM
    VER -->|Pass / best attempt| OUT["Return summary + verification + evidence"]
```

### 3.2 Service Routing & Long-Document Handling (`service.py`, `client.py`, `models.json`)
- **`SummClient`:** Pure-stdlib HTTP client for OpenAI-compatible vLLM endpoints.
- **`SummService`:** Manages `0.6b`, `1.7b`, `4b`, `8b`, `14b`, `20b`, `8b-agent`, and `general` endpoints with `health_ttl=30s` caching and automatic fallback ordering.
- **Auto-Routing (`summarize_auto`):** `is_free_form()` strips Vietnamese filler words and numbers; if $\ge 2$ content tokens remain (e.g., *"nêu rõ trách nhiệm các bộ"*), it routes to the `general` chat model with `prompts/nghi_truong.txt`.
- **Hierarchical Long-Doc (`long_doc`):** When input exceeds `max_syllables` (`4000` default; `6000` recommended for `sach`) or vLLM returns a 400 context-length error, splits at sentence boundaries into `chunk_syllables=3000`, summarizes chunks in parallel (`parallel=8`), and recursively merges (up to `max_depth=3`). Note: 400 errors with `long_doc=False` raise `ContextLengthError` directly without model fallback.

### 3.3 Inference-Time Quality Gates & Decoding (`verify.py`, `artifacts.py`, `decoding.py`)
1. **Artifact Stripping & Detokenization (`artifacts.py`):**
   - `strip_artifacts()` removes leaked `<think>` tags, leading plan lines (`văn phong:`, `độ dài:`, `câu trích:`), and inline `[d0_s0]` tags.
   - `detokenize()` repairs Vietnews-style tokenized text (`"Hiếu , người"` $\rightarrow$ `"Hiếu, người"`, `"191 / 2009 / TT-BTC"` $\rightarrow$ `"191/2009/TT-BTC"`, `"Hà_Nội"` $\rightarrow$ `"Hà Nội"`).
2. **Verification + Retry Loop (`verify.py`):**
   - Validates format, length compliance, truncation, `clean` (no artifacts), unsupported numbers/entities (`max_unsupported=0`), legal `Điều/khoản/điểm` citations, and ungrounded validity status claims.
   - Failed attempts retry up to `max_attempts=3` at `retry_temperature=0.7`, scaling `max_tokens` by `1.5x` if truncated.
3. **Closed-Loop Length Targeting & MBR (`decoding.py`):**
   - `length_target`: If output word count deviates beyond `max(tol_abs, tol_rel * target)` (`15` words or `3%`), re-prompts with a proportionally adjusted target (`target * asked / got`) for up to `max_rounds=3`, optionally trimming trailing sentences (`trim_to()`) if that reduces error.
   - `mbr`: Samples `n=8` candidates (1 greedy + 7 at `temperature=0.7`) and selects the medoid with highest average pairwise ROUGE-2.

### 3.4 Speculative Decoding (`serve_models.sh`, `bench_spec.sh`, `eagle/`)
- `eagle/run_eagle.sh` trains on-policy draft models via `speculators` (`ALGO=dflash | eagle3 | dflash2`) by extracting online hidden states from vLLM `0.34` (`VLLM_USE_V2_MODEL_RUNNER=1`), avoiding disk storage.
- **Measured Speedups (p50 latency, vLLM 0.34, reported in `summ_infer/README.md`):**
  - **DFlash (`k=7`):** **2.6–3.75x** (8B) and **3.4–5.3x** (14B) — default choice. Requires `--max-num-batched-tokens 16384` so long-doc prefills don't stall verification; must be retrained when the base checkpoint changes.
  - **Suffix decoding (`arctic-inference`):** 1.7–2.2x (no training).
  - **N-gram (`k=4`):** 1.5–1.9x (no training, zero VRAM overhead).
  - **Qwen3-0.6B draft (`k=4`):** 1.1–1.6x (can degrade below base on long docs at high concurrency).
  - **EAGLE-3 (2k samples):** 0.6–1.0x (slower than base due to ~11 ms draft loop & low accept rate).

### 3.5 MCP Server (`mcp_server/summ_mcp.py`)
- Wraps `SummService` as a Streamable HTTP (port `8300`) or `stdio` MCP server (`summ-vi`) with 6 tools: `summarize`, `summarize_legal`, `summarize_structured`, `extract_key_sentences`, `summarize_auto`, and `service_status`.
- Exports `openai_tools.json` for non-MCP function-calling harnesses.
- Includes LRU caching (`--cache_size 256`), concurrency throttling (`CONC=16`), `--max_chars 400000`, and `DOC_ROOT` path-traversal sandboxing.

### 3.6 Analysis & Insights from `summ_infer` for `textsum_book`
1. **Closed-Loop Length Targeting + Sentence Trim (`decoding.py`):** Integrating proportional re-requesting (`target * asked / got`) + safe trailing-sentence `trim_to()` into Phase 3 `FinishOrchestrator` (or Phase 2's final reduce) gives tight length control without retraining.
2. **Zero-Cost Deterministic Gates (`verify.py`, `artifacts.py`):** Adding `unsupported_items()` (checking numbers/proper nouns/abbreviations against source) and `detokenize()` to `textsum_book`'s Phase 2 Checker / Phase 3 Finish gates catches hallucinations and spacing artifacts before spending LLM Refiner calls.
3. **Truncation Recovery:** Automatically retrying truncated outputs with `max_tokens *= 1.5` (and `temperature=0.7` fallback on constraint failures) is a simple resilience pattern for our vLLM client.
4. **Throughput on vLLM `0.34`:** Enabling zero-training **`suffix`** (1.7–2.2x) or **`ngram k=4`** (1.5–1.9x) speculative decoding with `VLLM_USE_V2_MODEL_RUNNER=1` and `--max-num-batched-tokens 16384` speeds up Phase 2's many map-reduce calls immediately, with `DFlash` available once `Qwen3-4B` weights are finalized.
5. **MCP Packaging Blueprint:** `summ_mcp.py`'s `DOC_ROOT` sandboxing (orchestrator passes file paths instead of stuffing whole books into context) + LRU caching is directly reusable if we expose `summarize_book` as an agent tool.
