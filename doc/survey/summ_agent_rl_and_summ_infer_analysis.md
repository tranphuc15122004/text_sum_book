# Analysis of Reference Repositories: `summ_agent_rl` & `summ_infer`

**Date:** 2026-12-10  
**Sources:** `server_artifacts/summ_agent_rl.zip` (115 files) and `server_artifacts/summ_infer.zip` (60 files)

---

## 1. High-Level Architecture & Relationship

The two repositories form a decoupled **training + inference ecosystem** for Vietnamese text summarization, sharing a common core package (`summ_agent/`):

| Repository | Role | Core Stack | Key Responsibility |
|---|---|---|---|
| **`summ_agent_rl`** | Data, SFT, RL & Continual Training | `XiaomiMiMo/verl` (`mimo-oss`), PyTorch, FSDP, vLLM | Dataset construction, teacher distillation, SFT, GRPO/OPD training, unified reward scoring |
| **`summ_infer`** | Serving, Verification, Acceleration & Tools | Python >= 3.10 **stdlib only**, vLLM (`0.34`), `speculators`, `mcp` | Multi-model routing, rule-based verification + retry, long-doc chunking, speculative decoding, MCP server |

```
  summ_agent_rl (Training)                     summ_infer (Production Inference)
  ────────────────────────                     ─────────────────────────────────
  scripts/build_mix.py                         serve_models.sh (vLLM 0.34 + DFlash)
  scripts/run_sft.sh / run_grpo_think.sh  ──►  SummService (models.json, fallback, routing)
  summ_agent/think_mode.py (reward)            summ_agent/{verify,artifacts,decoding}.py
  summ_agent/larft.py (aux loss)               mcp_server/summ_mcp.py (6 MCP tools)
```

> [!WARNING]
> **Sync Drift Caveat:** `summ_infer/summ_agent/` is a copied subset of `summ_agent_rl/summ_agent/` with inference-only additions (`artifacts.py`, `decoding.py`). Several shared files (`client.py`, `service.py`, `verify.py`, `think_mode.py`, `legal.py`, `persona.py`) have already diverged between the two zips. Any prompt or parser change in `summ_agent_rl` must be selectively synced to `summ_infer` without overwriting inference-only features.

---

## 2. `summ_agent_rl` Implementation Breakdown

### 2.1 Training Paradigms (`README.md`, `summ_agent/`)
1. **Mode A — Think Single-Turn (Primary / Recommended):**
   - Model produces structured planning inside `<think>...</think>` before the final abstractive summary:
     - `Người đọc: <persona>` (optional, must appear first when present)
     - `Văn phong: <style_code>`
     - `Độ dài: <canonical_length_or_không yêu cầu>`
     - `Câu trích: d0_s1, d0_s4, ...`
   - Supports `given` mode (style provided in prompt) and `infer` mode (model predicts the best style).
2. **Mode B — Tool-Using Agent (`env_core.py`, `verl_tools.py`):**
   - Multi-turn RL over a stateful `Episode` with a sentence-read budget and 4 tools: `read_document`, `search` (BM25), `mark_evidence`, and `submit_summary`.
3. **Mode C — MiMo Harness (`summ_agent/mimo/`):**
   - Wraps the same `Episode` in `mimoagent`'s `DefaultAgent` with token-in/token-out rollouts via `recipes/general`.
   - Exports a token-level `tool_call_error_mask` (covering both format errors and semantic tool errors) for fine-grained `algorithm.tool_call_error_penalty` credit assignment (`monitor`, `adv_reduction`, `adv_signed`, `mask`).
4. **On-Policy Distillation (`scripts/run_opd_think.sh`):**
   - Distills an SFT-trained `Qwen3-32B` teacher into smaller student models (`OPD_MODE=hybrid|pure`); requires identical tokenizers between teacher and student.

### 2.2 Multi-Task & Style Taxonomy (`styles.py`, `scripts/build_mix.py`)
`build_mix.py` mixes 8 task groups into unified SFT and GRPO datasets:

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

### 2.3 Reward Engineering (`think_mode.py`, `reward.py`, `length_control.py`)
`think_mode.compute_score` acts as a unified router, dispatching to `extract_score`, `legal_score`, `structured_score`, or standard `think` scoring:
- **Format & Planning Gate:** Requires `<think>` tag order (`Người đọc` $\rightarrow$ `Văn phong` $\rightarrow$ `Độ dài` $\rightarrow$ `Câu trích`), valid sentence IDs, and $\ge 5$ answer tokens; otherwise assigns shaped negative reward (`-1.0` + partial format bonuses).
- **Content & Grounding:**
  - `evidence`: Soft F1 against oracle/gold sentence IDs.
  - `consistency`: Lexical grounding of the summary to the cited sentences.
  - `quality`: Length-relation-aware ROUGE-L (precision if ref is longer than spec, recall if shorter, F1 if matching) blended with an optional LLM judge (`coverage`, `faithfulness`, `fluency`).
  - `out_style`: Blended judge style score + optional trained classifier (`SUMM_STYLE_CLF`).
  - `rouge2`: Prioritized (`WEIGHTS_DATASET["rouge2"]=0.40`, capped at `R2_CAP=0.45`) for `sapo` and `huong_dan`.
- **Peak-Shaped Length Reward (`length_reward`):**
  - Instead of a flat `1.0` inside $\pm 15\%$ tolerance, `LEN_REWARD="peak"` blends a Gaussian peak centered on the exact target:
    - With explicit word spec: `0.5 * base + 0.5 * exp(-(rel / 0.08)^2)`
    - Without spec on dataset styles (`sach`): `0.2 * base + 0.8 * exp(-(rel / 0.15)^2)`
  - `sach` raises length weight via `DATASET_LENGTH_WEIGHT["sach"] = 0.35`.
- **Persona Rewards (`persona.py`):** Evaluates readability against persona reading level, `max_sim_neutral` (anti-copying from neutral summary), blind persona-guess judge (`GUESS_TMPL`), checklist judge (`CHECK_TMPL`), and `unsupported_items()` content-lock penalty for hallucinated numbers, proper nouns, or abbreviations.

### 2.4 LARFT — Hindsight Length Awareness (`larft.py`, `sitecustomize.py`)
- Implements Zhang et al. (2026) adapted for Vietnamese **syllable + sentence** counting.
- `sitecustomize.py` monkey-patches `verl` training workers (`TrainingWorker.train_mini_batch` / `FSDPEngine.optimizer_step` or `DataParallelPPOActor`).
- Each GRPO step, policy rollouts (prose `think` outputs only) are re-labeled with their true counts (`<so_tu>N</so_tu><so_cau>M</so_cau>`) and backpropagated with `λ_t * L_aware` (linear warmup + cosine decay from `λ_max=0.01`), using fixed per-GPU sample counts to prevent FSDP deadlocks.

### 2.5 Specialized Data Generators & Model Fixes (`scripts/`)
- **Book Data (`gen_book_data.py`):** Generates teacher summaries across `chapter`, `chapter_part`, `multi`, `excerpt`, `book` (hierarchical), and `book_full` (YaRN long-context). Fits target summary length from dev pairs using a power-law formula incorporating dialogue ratio:
  $$N = c \cdot L^b \cdot (1 + \text{dialogue\_ratio})^d$$
  and performs a 1-turn `FIX_TMPL` rewrite if the teacher misses the length tolerance.
- **Legal Data (`select_legal_docs.py`, `gen_legal_data.py`):** Cleans VBPL markdown, reconstructs flattened `Chương/Mục/Điều/khoản` headers, and filters teacher outputs for citation accuracy.
- **Continual Monthly Pipeline (`run_month.sh`):** Uses a content-hash `data_registry/` to lock `val/sft/rl` splits permanently, supporting `MODE=light` (replay GRPO) and `MODE=full` (SFT + GRPO).
- **Hardware / Checkpoint Workarounds:**
  - `gpt-oss-20b`: `harmony.py` normalizes `analysis`/`final` channels; `patch_vllm_gptoss.py` maps LoRA `routed_experts`; `--moe-backend triton` avoids FlashInfer CUTLASS garbage outputs.
  - NeMo-converted 4B checkpoints: `init_special_tokens.py` removes all-zero `lm_head.weight` while preserving `tie_word_embeddings=true` and re-initializes special chat/think token rows.

---

## 3. `summ_infer` Implementation Breakdown

### 3.1 Multi-Model Service & Routing (`service.py`, `client.py`, `models.json`)
- **`SummClient`**: Pure-stdlib HTTP client for OpenAI-compatible vLLM endpoints.
- **`SummService`**: Manages `0.6b`, `1.7b`, `4b`, `8b`, `14b`, `20b`, `8b-agent`, and `general` endpoints with `health_ttl=30s` caching and automatic fallback chains.
- **Auto-Routing (`summarize_auto`):** `is_free_form()` strips Vietnamese filler words and numbers; if $\ge 2$ content tokens remain (e.g., *"nêu rõ trách nhiệm các bộ"*), it routes to the `general` chat model using `prompts/nghi_truong.txt`. Otherwise it routes to the trained summarization model.
- **Hierarchical Long-Doc (`long_doc`):** When input exceeds `max_syllables` (`4000` default; `6000` recommended for `sach`) or vLLM returns a 400 context-length error, `SummService` splits at sentence boundaries into `chunk_syllables=3000`, summarizes chunks in parallel (`parallel=8`), and recursively merges (up to `max_depth=3`). Note: 400 errors with `long_doc=False` raise `ContextLengthError` directly without triggering model fallback.

### 3.2 Inference-Time Quality Gates & Decoding (`verify.py`, `artifacts.py`, `decoding.py`)
1. **Artifact Stripping & Detokenization (`artifacts.py`):**
   - `strip_artifacts()` removes leaked `<think>` tags, leading plan lines (`văn phong:`, `độ dài:`, `câu trích:`), and inline `[d0_s0]` tags.
   - `detokenize()` repairs Vietnews-style tokenized text (`"Hiếu , người"` $\rightarrow$ `"Hiếu, người"`, `"191 / 2009 / TT-BTC"` $\rightarrow$ `"191/2009/TT-BTC"`, `"Hà_Nội"` $\rightarrow$ `"Hà Nội"`).
2. **Verification + Retry Loop (`verify.py`):**
   - Validates format, length compliance, truncation, `clean` (no artifacts), unsupported numbers/entities (`max_unsupported=0`), legal `Điều/khoản/điểm` citations, and ungrounded validity status claims.
   - Failed attempts retry up to `max_attempts=3` at `retry_temperature=0.7`, scaling `max_tokens` by `1.5x` if truncated.
3. **Closed-Loop Length Targeting & MBR (`decoding.py`):**
   - `length_target`: If output word count deviates beyond `max(tol_abs, tol_rel * target)` (`15` words or `3%`), re-prompts with a proportionally adjusted target (`target * asked / got`) for up to `max_rounds=3`, optionally trimming trailing sentences (`trim_to`) if that reduces error.
   - `mbr`: Samples `n=8` candidates (1 greedy + 7 at `temperature=0.7`) and selects the medoid with highest average pairwise ROUGE-2.

### 3.3 Speculative Decoding (`serve_models.sh`, `bench_spec.sh`, `eagle/`)
- `eagle/run_eagle.sh` trains on-policy draft models via `speculators` (`ALGO=dflash | eagle3 | dflash2`) by extracting online hidden states from vLLM `0.34` (`VLLM_USE_V2_MODEL_RUNNER=1`), avoiding disk storage of hidden states.
- **Measured Speedups (p50 latency, vLLM 0.34, reported in `summ_infer/README.md`):**
  - **DFlash (`k=7`):** **2.6–3.75x** (8B) and **3.4–5.3x** (14B) — selected as default. Requires `--max-num-batched-tokens 16384` so long-doc prefills don't stall verification, and must be retrained whenever the base checkpoint changes.
  - **Suffix decoding (`arctic-inference`):** 1.7–2.2x (no training).
  - **N-gram (`k=4`):** 1.5–1.9x (no training, zero VRAM overhead).
  - **Qwen3-0.6B draft (`k=4`):** 1.1–1.6x (can degrade below base on long docs at high concurrency).
  - **EAGLE-3 (2k samples):** 0.6–1.0x (slower than base due to ~11 ms draft loop & low accept rate).

### 3.4 MCP Server (`mcp_server/summ_mcp.py`)
- Wraps `SummService` as a Streamable HTTP (port `8300`) or `stdio` MCP server (`summ-vi`) with 6 tools: `summarize`, `summarize_legal`, `summarize_structured`, `extract_key_sentences`, `summarize_auto`, and `service_status`.
- Also exports `openai_tools.json` for non-MCP function-calling harnesses.
- Includes LRU caching (`--cache_size 256`), concurrency throttling (`CONC=16`), `--max_chars 400000`, and `DOC_ROOT` path-traversal sandboxing.

---

## 4. Analysis & Actionable Insights for `textsum_book`

Several patterns in `summ_agent_rl` and `summ_infer` directly address open challenges in `textsum_book` (Phase 2 `SummaryOrchestrator` map-reduce, Phase 3 `FinishOrchestrator` quality gates, and `Qwen3-4B` calibration/serving):

### 4.1 High-Value Ideas to Adopt Immediately (Inference-Only, Zero Training)
1. **Closed-Loop Length Targeting + Sentence Trim (`decoding.py`):**
   - *Relevance:* `textsum_book` must control final summary length across arbitrary book chapters without drifting too short or too long.
   - *Takeaway:* Instead of relying on a single prompt pass, `decoding.py`'s proportional re-requesting (`target * asked / got`) + safe trailing-sentence `trim_to()` can be integrated into Phase 3 `FinishOrchestrator` (or `SummaryOrchestrator`'s final reduce step) whenever a summary misses its target length budget.
2. **Deterministic Content-Lock & Artifact Guard (`verify.py`, `artifacts.py`):**
   - *Relevance:* `textsum_book` Phase 2 already has a Checker/Refiner loop, and Phase 3 has quality gates.
   - *Takeaway:* `artifacts.py`'s regex-based Vietnamese detokenizer and `persona.unsupported_items()` (checking that numbers, proper nouns, and abbreviations in the summary appear in the source text) are fast, zero-LLM-cost deterministic checks we can add to our Checker/Finish gates to catch hallucinated entities/figures before spending LLM tokens on a Refiner pass.
3. **Truncation Recovery (`verify.py`):**
   - *Takeaway:* Automatically retrying truncated outputs with `max_tokens *= 1.5` (and falling back to `temperature=0.7` on format/constraint failures) is a simple resilience pattern we can adopt in our vLLM client wrapper.
4. **Power-Law Book Length Estimation (`gen_book_data.py`):**
   - *Relevance:* When users do not specify a target length for a book, estimating a natural summary length is non-trivial.
   - *Takeaway:* `summ_agent_rl` found that fitting $N = c \cdot L^b \cdot (1 + \text{dialogue\_ratio})^d$ on dev book pairs reduced relative length error from ~48% (length-only) to ~43% (with dialogue ratio). We can test a similar lightweight heuristic on `textsum_book`'s dev set to set adaptive default target lengths per book/chapter.

### 4.2 Serving & Throughput Optimizations (For `Qwen3-4B` Live vLLM Acceptance)
5. **vLLM `0.34` + Speculative Decoding (`DFlash` or `ngram`/`suffix`):**
   - *Relevance:* `textsum_book`'s Phase 2 adaptive pyramid issues many sequential/parallel summarization calls per book, making latency and throughput critical.
   - *Takeaway:* Even without training a `DFlash` draft for `Qwen3-4B`, enabling zero-training **`suffix`** (1.7–2.2x) or **`ngram k=4`** (1.5–1.9x) speculative decoding with `VLLM_USE_V2_MODEL_RUNNER=1` and `--max-num-batched-tokens 16384` in vLLM `0.34` is a low-risk speedup for long-context book workloads. Once `Qwen3-4B` weights are finalized, training a `DFlash` draft via `speculators` can push speedups further.
6. **MCP Packaging Pattern (`mcp_server/`):**
   - *Takeaway:* If `textsum_book` needs to be exposed to agent harnesses later, `summ_mcp.py` provides a clean blueprint: `DOC_ROOT`-sandboxed file reading (so orchestrators pass paths rather than stuffing whole books into context), LRU caching, and `CONC` semaphore throttling.

### 4.3 Insights If We Fine-Tune / RL Our Own Book Model Later
7. **Peak-Shaped Length Reward + LARFT (`think_mode.py`, `larft.py`):**
   - Standard interval rewards (`[0.85N, 1.15N] -> 1.0`) leave models uncalibrated on long summaries. Combining a Gaussian peak reward around exact target length with LARFT's auxiliary hindsight-counting loss directly trains the model's internal length awareness.
8. **Avoiding Known Pitfalls:**
   - If using any NeMo-converted `Qwen3-4B` checkpoint, run a `lm_head.weight` sanity check (`init_special_tokens.py` pattern) before SFT to avoid zeroed-head `"!!!!"` degeneration.
   - Keep `max_syllables` aligned with training context length during hierarchical chunking (`long_doc` recommends `6000` syllables for `sach` when trained up to ~8k tokens).

---

## 5. Visual Component Graphs, Training Procedure, Sample Structure & Reward

### 5.1 `summ_agent_rl`: Component & Checkpoint Training Pipeline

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

### 5.2 Structure of a Training Sample (Think Mode)

#### A. RL Sample (`train.parquet` from `build_think_data.py`)
Used by `verl.trainer.main_ppo`. Notice that `free_ratio=0.3` keeps samples whose requested `length_spec` does **not** match the reference `ground_truth` (`length_rel` = `longer` or `shorter`) so RL teaches genuine length control:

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
Used by `verl.trainer.sft_trainer` (`JsonMultiTurnSFTDataset`). Samples with `length_rel != "fits"` are **dropped** so SFT never trains the model to output a reference summary that violates the prompt's length constraint:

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

### 5.3 GRPO Reward Computation (`think_mode.compute_score`)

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

### 5.4 `summ_infer`: Serving, Verification & Acceleration Architecture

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

