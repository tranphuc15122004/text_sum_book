# Khảo sát Vùng Tối ưu Thời gian Phục vụ & Hướng Nghiên cứu Tăng tốc — BookSum v3.7

> **Mốc đóng băng (Feature Freeze):** Git tag `v3.7.0-baseline` tại commit `860ae8f` (nhánh `main`, đã đẩy lên `origin`).
> **Mục tiêu:** Chuyển từ tối ưu chất lượng/độ đúng sang **nghiên cứu & cải thiện thời gian phục vụ (latency, tail p95, throughput, GPU-seconds, TTFT)** dựa trên bằng chứng thực đo và kiểm toán mã nguồn hiện hành.

---

## 1. Mốc Đóng Băng & Bối Cảnh Hiệu Năng Thực Tế

Số liệu nền dưới đây trích trực tiếp từ `output/booksum_eval_v35/results.jsonl` (tệp cục bộ, không theo dõi trong git; 165 lượt TXT của `booksum_v3:summ-8b`, GPU B200, chạy đơn job, `max_concurrency=8`). Đây là cận tham chiếu gần nhất trước khi có số đo `booksum_eval_v2` và `ckpt_arena_v1` cho v3.7.

### 1.1 Tổng hợp độ trễ, số lệnh gọi LLM & lượng token theo mode

| Mode | n | p50 (s) | p90 (s) | p95 (s) | max (s) | Avg calls | Max calls | Nhắc chú chính |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `intro` (M1) | 25 | 3.3 | 4.7 | 4.7 | 5.0 | 2.5 | 3 | `ctok/out_words = 2.46–7.68×` |
| `sequential` (M2) | 40 | 8.7 | 28.6 | 32.5 | 36.1 | 29.3 | 140 | Đuôi nặng do `chapter_aware_pyramid` |
| `aspect_auto` (M3) | 20 | 4.9 | 7.3 | 7.5 | 8.7 | 6.1 | 7 | `ptok = 21.6K–115.5K`, `ctok/ow = 2.44–2.93×` |
| `aspect_custom` (M3) | 20 | 4.1 | 5.5 | 5.6 | 5.6 | 4.0 | 4 | `ptok = 21.3K–86.7K`, `ctok/ow = 2.38–2.98×` |
| `query` (M4) | 60 | 4.1 | 5.4 | 5.6 | 6.1 | 11.3 | 19 | `hybrid_think_mode4` (n=42): `med=4.5s`, `avg_calls=13.8` |

### 1.2 Phân rã Mode 2 (`sequential`) theo bucket & các ca chậm nhất

| Bucket | n | p50 (s) | max (s) | Avg calls | Avg `ptok` | Avg `ctok` | `ctok / out_words` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `<4K` | 8 | 3.7 | 18.8 | 1.2 | 6,586 | 1,642 | 2.24× |
| `4K-16K` | 8 | 5.9 | 8.2 | 2.4 | 14,026 | 1,814 | 2.07× |
| `16K-32K` | 8 | 7.1 | 31.6 | 20.1 | 47,864 | 8,844 | 6.72× |
| `32K-128K` | 8 | 12.1 | 32.6 | 42.0 | 115,153 | 15,996 | **12.50×** |
| `>128K` | 8 | 20.4 | 36.1 | **80.6** | **241,316** | **29,091** | **17.19×** |

Một số ca cực đoan đáng chú ý trong `output/booksum_eval_v35/results.jsonl`:
- `bo-tong-tham-muu-xo-viet-trong-chie` (`>128K`): **36.09s**, **118 calls**, **482,896 `ptok`**, **48,500 `ctok`**, đầu ra chỉ 2,947 từ.
- `khai-quat-ve-lich-su-nuoc-my-alonzo` (`>128K`): **28.62s**, **140 calls**, **309,393 `ptok`**, **44,424 `ctok`**, đầu ra 2,479 từ.
- `yeu-con-la-ban-nang,-day-con-la-ngh` (`32K-128K`): **32.58s**, **130 calls**, **223,470 `ptok`**, **40,367 `ctok`**, đầu ra chỉ **851 từ** (~47 token sinh cho mỗi từ đầu ra!).
- `query` (`>128K`, n=9): `med=5.0s`, `max=5.7s`, trung bình **17.2 calls** (`hybrid_think_abstain` n=9 vẫn tốn **9.8 calls** / `1.0s` trung vị).

### 1.3 Đối chiếu mục tiêu Benchmark v2.0 & 3 bài toán thực tế của Production

So với mục tiêu kỹ thuật đơn job tại `output/BookSum_Benchmark_v2.0.md` (trang 12) (`p50 M1 ≤15s`, `M3 ≤45s`, `M4 ≤20s`, `M2 <16K ≤15s`, `32K–128K ≤35s`, `≥128K ≤60s`), **p50 đơn job đã đạt ngưỡng** nhưng tồn tại **3 bài toán phục vụ thực tế nghiêm trọng** khi vận hành v3.7 ở quy mô production:

1. **Tail Latency p95 & các overhead mới của v3.7:** v3.7 bổ sung Decider (tối đa `120` câu ở M2), BGE-M3 `rescue`, re-audit sau spoiler rewrite ở M1, và PDF OCR — tất cả đều có thể cộng dồn vào p95/p99 khi chưa có số đo thực nghiệm trên B200.
2. **Chi phí GPU-giây & thông lượng đa người dùng (Throughput):** Một sách dài M2 đơn lẻ đốt **48–140 LLM calls**, **240K–483K `ptok`**, và **29K–48.5K decode tokens** (`ctok`). Khi có nhiều người dùng đồng thời, nút thắt không còn là p50 đơn job mà là **bão hòa KV/compute & tranh chấp hàng đợi**.
3. **TTFT & độ trễ cảm nhận:** Toàn bộ REST API hiện tại là batch/blocking (chỉ trả kết quả khi hoàn tất 100%), khiến `TTFT = E2E latency`.

---

## 2. Đường Găng (Critical Path) & Bản Đồ 6 Vùng Nút Thắt

```mermaid
flowchart LR
    A["Upload / PDF OCR"] --> B["Load Index & BM25 (Disk JSON)"]
    B --> C{"Mode Dispatch"}
    C -->|"M1 Intro"| M1["Gen (<think>) -> Spoiler Audit -> Rewrite -> Re-audit"]
    C -->|"M2 Sequential"| M2["L1 Map (1..140 calls, <think>) -> Barrier -> L2 Reduce -> L3 Synth -> Conclusion/Decider Rewrite"]
    C -->|"M3 Aspect"| M3["Auto Themes -> Fan-out 4-6 Aspect (<think>, repeat chunks)"]
    C -->|"M4 Query"| M4["Expand -> BM25/BGE-M3 (no cache) -> 8x Rel Score -> Synth (<think>) -> Decider -> Grounding Gate"]
    M1 & M2 & M3 & M4 --> Q["Shared Semaphore(8) + urllib (no keep-alive) + summ-8b"]
```

### Vùng 1 — Bùng nổ Decode & Thinking Tokens (`enable_thinking=True` đồng loạt)
- **Vị trí mã nguồn:** [vllm_adapter.py](../src/core/vllm_adapter.py#L360-L416) (`summarize_think` luôn bật `self.config.enable_thinking`), [think_protocol.py](../src/core/think_protocol.py#L59-L70) (`SYSTEM_PROMPT_THINK`).
- **Cơ chế lãng phí:** Mọi bước trung gian trong Map L1, L2 reduce, L3 compression/cap, conclusion rewrite, decider fix, và aspect synthesis đều bắt buộc model sinh chuỗi `<think>` 4 phần (`Người đọc`, `Văn phong`, `Độ dài`, `Câu trích`), trong khi đầu ra `<think>` (`evidence_ids`, `style`) **bị vứt bỏ hoàn toàn** sau mỗi bước trung gian.
- **Tác động:** **Rất cao (Critical)** — `ctok / out_words` vọt lên **12.5×–17.2×** ở sách dài (`>32K`) và **4.4×–6.4×** ở M4. Decode là công đoạn memory-bandwidth-bound đắt nhất trên GPU.

### Vùng 2 — Bùng nổ Số LLM Call & Rào Cản Đồng Bộ (Algorithmic & Pipeline Barriers)
- **Mode 2 ([sequential.py](../src/modes/sequential.py#L210-L660)):**
  - Ngưỡng `fast_path_max_tokens=15000` ([sequential.py:266](../src/modes/sequential.py#L266)) quá bảo thủ trên cửa sổ phục vụ `32,000` token — đẩy sớm sách `16K–26K` vào nhánh pyramid tốn 20–75 calls.
  - Phân mảnh chương nhỏ/nhiều đoạn tạo 80–140 calls/sách; hàm `_chapter_target_words` ([sequential.py:323](../src/modes/sequential.py#L323)) chưa gom các chương quá ngắn liền kề.
  - Rào cản đồng bộ cứng (barrier): toàn bộ L1 phải hoàn tất (bị kéo bởi 1–2 chương dài straggler) rồi mới vào L2→L3.
  - `mode2_conclusion_align` ([sequential.py:583](../src/modes/sequential.py#L583)) và `mode2_decider_fix` ([sequential.py:643](../src/modes/sequential.py#L643)) **viết lại toàn bộ bản tóm tắt 2,000+ từ** thay vì vá cục bộ 1–6 câu bị đánh dấu.
- **Mode 4 ([query.py](../src/modes/query.py#L306-L680)):**
  - Chuỗi 4–5 chặng nối tiếp: `_expand_query` (1 call) → `_score_relevance` (**tối đa 8 calls LLM riêng lẻ**, [query.py:389](../src/modes/query.py#L389)) → `synthesis` (1 call `<think>`) → `decider` (1 batch HTTP) → `mode4_grounding_gate` (1 call LLM, [query.py:674](../src/modes/query.py#L674)).
  - Khi cả `decider` và `grounding_gate` cùng bật, hai bước kiểm chứng chồng chéo công năng.
- **Mode 1 ([intro.py](../src/modes/intro.py#L232-L355)):**
  - Đường xấu nhất chạy tuần tự 5–6 calls: `gen` (có thể retry) → `mode1_spoiler_audit` → `mode1_intro_spoiler_rewrite` → `rewrite_len` → `re-audit`.
- **Mode 3 ([aspect.py](../src/modes/aspect.py#L169-L410)):**
  - `mode3_auto_themes` chặn trước khi fan-out; các lệnh gọi `mode3_aspect_*` ([aspect.py:387](../src/modes/aspect.py#L387)) lặp lại các chunk giống nhau (`72K–115K ptok`) mà không sắp xếp theo tiền tố chung để tận dụng KV prefix cache.
- **Tác động:** **Rất cao (Critical)**.

### Vùng 3 — Retrieval, Dense Encoding & Disk/OCR I/O
- **BGE-M3 không cache embedding:** [runtime_factory.py](../src/core/runtime_factory.py#L54-L120) dùng chung 1 `infer_lock` toàn cục ([runtime_factory.py:85](../src/core/runtime_factory.py#L85)) và **encode lại tối đa 256 chunks mỗi lần gọi** (`dense_mode="rescue"` hoặc `"rrf"`, [bm25.py:196](../src/indexing/bm25.py#L196)). Ở Mode 4, `_retrieve_candidates` ([query.py:331](../src/modes/query.py#L331)) lặp qua 4 expanded queries nên có thể re-encode cả sách tới **4 lần trong 1 truy vấn**.
- **Đọc & parse JSON từ đĩa mỗi request:** [worker.py:210](../src/api/worker.py#L210) (`_load_book_index_and_bm25`) và [store.py:55](../src/indexing/store.py#L55) luôn đọc lại `index.json` + `bm25.json` từ đĩa và deserialize JSON; thiếu in-memory LRU cache.
- **BM25 linear scan:** [bm25.py:63](../src/indexing/bm25.py#L63) duyệt toàn bộ document list thay vì dùng inverted index theo posting list.
- **OCR CLI theo tệp:** [indexer.py:81-125](../src/indexing/indexer.py#L81-L125) gọi `ocr_adapter.extract_markdown(path)` (`marker_single` subprocess cold-start) trên **toàn bộ tệp PDF** ngay cả khi PDF chỉ có một tỷ lệ trang scan (mixed PDF), thay vì OCR chọn lọc từng trang hoặc dùng persistent daemon.
- **Tác động:** **Cao** (đặc biệt khi bật BGE-M3 live, PDF scan hoặc tải đồng thời cao).

### Vùng 4 — Transport, Concurrency & Scheduling ở Tầng API
- **HTTP không pooling / không keep-alive:** [vllm_adapter.py:301](../src/core/vllm_adapter.py#L301) và [decider.py:201](../src/core/decider.py#L201) dùng `urllib.request.urlopen` — tạo kết nối TCP/TLS mới cho mỗi request (hàng chục đến >140 lần mỗi sách).
- **Tranh chấp thread & Head-of-Line (HOL) Blocking:** [worker.py:80](../src/api/worker.py#L80) tạo `ThreadPoolExecutor(max_workers=max(2, max_concurrency))`, bên trong mỗi job lại gọi `map_parallel` ([vllm_adapter.py:235](../src/core/vllm_adapter.py#L235)) tranh chấp cùng `self._sem = BoundedSemaphore(max_concurrency)` ([vllm_adapter.py:227](../src/core/vllm_adapter.py#L227)). Một sách M2 dài 140 calls dễ chiếm trọn semaphore và làm nghẽn toàn bộ request M1/M4 nhẹ đang chờ.
- **Thiếu Streaming:** [app.py](../src/api/app.py) chưa có SSE/WebSocket streaming; người dùng phải chờ đến khi toàn bộ pipeline kết thúc mới nhận byte đầu tiên.
- **Tác động:** **Trung bình → Cao** ở chế độ multi-tenant production.

### Vùng 5 — Serving Stack & Kiến Trúc Model Trên B200
- **Cấu hình bảo thủ:** [b200_vllm.yaml:11](../configs/b200_vllm.yaml#L11) đặt cứng `max_concurrency: 8` — nhiều khả năng dưới xa mức bão hòa batching thực tế của B200.
- **Đơn nhất 1 cỡ model:** Mọi công đoạn dễ/nhỏ (expand query, relevance filter, L1 chương ngắn, audit) đều chạy trên `summ-8b`, dù repo đã có sẵn hệ sinh thái checkpoint `summ-8b / 4b / 1.7b / 0.6b` (phục vụ Checkpoint Arena).
- **Chưa khai thác tính năng tăng tốc native của vLLM trên B200:** chưa khảo sát có hệ thống Speculative Decoding (`summ-0.6b` draft + N-gram/Prompt Lookup Decoding), lượng tử hóa FP8 (weights & KV-cache), và Automatic Prefix Caching (APC) / Chunked Prefill.
- **Tác động:** **Rất cao** (tác động nhân trực tiếp lên toàn hệ thống, ít/không làm thay đổi logic sản phẩm).

### Vùng 6 — Tái Sử Dụng Tính Toán Xuyên-Request & Xuyên-Mode
- **L1 cache cứng:** `l1_cache` hiện gắn chặt với một `model_key` và độ dài mục tiêu đơn lẻ của M2; chưa cache **chunk embeddings BGE-M3**, **auto themes của M3**, hay chạy **pre-warm nền** sau khi upload sách để giảm độ trễ request đầu tiên.
- **Tác động:** **Trung bình** (tác động lớn trên tải thực tế có lặp sách / đa mode trên cùng 1 sách).

---

## 3. Sáu Hướng Nghiên Cứu & Cải Tiến Thời Gian Phục Vụ

### Track R1 — Lossless GPU Acceleration (Ưu tiên #1 · Chi phí thấp)
- **Câu hỏi nghiên cứu:** Tốc độ decode và thông lượng B200 tăng được bao nhiêu lần khi giữ **chính xác phân phối đầu ra (hoặc sai số không đáng kể)** của `summ-8b`?
- **Cơ chế kỹ thuật:**
  1. **Speculative Decoding chuyên biệt cho tóm tắt:** kết hợp `summ-0.6b` làm draft model cho `summ-8b`, và so sánh với **Prompt Lookup / N-gram Decoding** (hiệu quả cao với tóm tắt sách vì nhiều cụm từ/tên riêng lặp trực tiếp từ prompt).
  2. **FP8 Weights & FP8 KV-Cache** trên B200 (tăng băng thông bộ nhớ và mở rộng dung lượng KV đồng thời).
  3. **Concurrency & Chunked-Prefill Sweep:** quét `max_concurrency ∈ {8, 16, 32, 64}` kèm theo dõi `gpu_monitor.csv` (SM clock, VRAM, power, utilization).
- **Mức tăng tốc kỳ vọng:** **1.5×–3.0×** throughput / giảm latency mà gần như không ảnh hưởng logic ứng dụng.
- **Rủi ro & Guardrail:** Kiểm tra FP8 không làm tăng tỷ lệ hallucination / mất dấu tiếng Việt; giữ `temperature=0` để xác minh độ ổn định chấp nhận token của speculative decoding.

### Track R2 — Adaptive Thinking / Reasoning Budget (Ưu tiên #1 · ROI thuật toán cao nhất)
- **Câu hỏi nghiên cứu:** Trong tổng số `ctok` (tới **12–17×** số từ đầu ra ở M2 dài), phần nào của `<think>` thực sự đóng góp cho `Luna Faithfulness` / `Completeness`?
- **Cơ chế kỹ thuật:**
  1. **Tắt hoặc cắt ngắn `<think>` ở các bước trung gian:** Map L1, L2 reduce, L3 compression, conclusion/decider rewrite, và `mode3_aspect_*` thử nghiệm 3 mức: `full_think` (v3.7) vs `no_think` (`enable_thinking=False`) vs `capped_think` (ngân sách reasoning ngắn `≤128–256` token).
  2. Giữ `full_think` (hoặc adaptive theo độ dài/độ phức tạp chương) ở các bước cần suy luận sâu: `fast_path_single_shot`, `mode2_l3_synthesis`, `mode4_synthesis`, và ca khó `CONTROVERSIAL`.
- **Mức tăng tốc kỳ vọng:** Giảm **40%–70% decode tokens** ở M2 `>32K` và **25%–50%** ở M3/M4.
- **Rủi ro & Guardrail:** Nguy cơ tụt nhẹ độ trung thực hoặc lặp ý ở chương rất dài — bắt buộc chạy A/B theo cặp trên tập Eval v2 (`Luna Faithfulness`, `Completeness`, `BGE H/M/T`, `Spoiler=0`).

### Track R3 — Heterogeneous / Cascaded Multi-Model Routing (Ưu tiên #2)
- **Câu hỏi nghiên cứu:** Dựa trên đường cong chất lượng–tốc độ từ **Checkpoint Arena (`8B/4B/1.7B/0.6B`)**, công đoạn nào có thể chuyển xuống model nhỏ hơn mà không làm giảm cổng nghiệm thu?
- **Cơ chế kỹ thuật:**
  1. **Asymmetric Map-Reduce:** Dùng `summ-4b` hoặc `summ-1.7b` cho tầng Map L1 (chiếm tới 80–90% số calls ở sách dài), query expansion, và lọc relevance; giữ `summ-8b` cho Reduce/Synthesis cuối và Mode 4 trả lời.
  2. **Verifier-Triggered Escalation (Cascade):** Bước nào model nhỏ không qua `verify_summary` hoặc điểm Decider thấp thì tự động leo thang (escalate) lại bằng `summ-8b`.
- **Mức tăng tốc kỳ vọng:** Giảm **1.8×–3.5× GPU-giây** ở các sách `>32K` (kết hợp tốt với Track R2).
- **Rủi ro & Guardrail:** Phải dựa trên số liệu thật của Checkpoint Arena để chọn ngưỡng model; đảm bảo chi phí chạy song song 2 server model (VRAM) vẫn tối ưu trên B200.

### Track R4 — Algorithmic Call Reduction & Pipelining (Ưu tiên #2)
- **Câu hỏi nghiên cứu:** Làm sao cắt bỏ mạnh số LLM calls dư thừa và rào cản đồng bộ trong từng mode?
- **Cơ chế kỹ thuật:**
  - **Mode 2:**
    - *Chapter Coalescing:* gom các chương ngắn liền kề thành block ~1,500–2,200 từ (vẫn giữ mốc tiêu đề `## <Tên chương>`) → giảm mạnh 130–140 calls xuống ~20–40 calls.
    - *Dynamic Fast-Path:* nâng/động hóa ngưỡng `fast_path_max_tokens` từ `15K` lên `~22K–24K` (dựa trên `max_model_len=32K` trừ biên an toàn output).
    - *Localized Surgical Patching:* `mode2_conclusion_align` và `mode2_decider_fix` chỉ sửa đúng đoạn kết / các câu bị đánh dấu (thay vì viết lại cả bài 2,000+ từ).
    - *Pipelined L1→L2 Reduce:* cụm chương L1 hoàn thành sớm bắt đầu reduce ngay thay vì chờ straggler cuối cùng.
  - **Mode 4:**
    - Thay **8 calls LLM** `_score_relevance` bằng **1-pass Listwise/Logprob Scoring** hoặc **Cross-Encoder nhẹ** (`BGE-Reranker-v2-m3` / System One) → giảm từ `11–17` calls xuống còn **2–4 calls/query**.
    - Hợp nhất hoặc short-circuit `decider` và `mode4_grounding_gate` khi confidence cao.
- **Mức tăng tốc kỳ vọng:** Giảm **50%–75% số calls** ở M2 sách dài và M4.
- **Rủi ro & Guardrail:** Theo dõi kỹ `Chapter Coverage` / `Order Preservation` ở M2 và `Abstention F1` (cả True/False Abstention) ở M4.

### Track R5 — Data-Plane, KV Prefix & OCR Acceleration (Ưu tiên #3 · Lossless)
- **Câu hỏi nghiên cứu:** Có thể triệt tiêu hoàn toàn chi phí lặp lại ở tầng retrieval, cache, đĩa và OCR hay không?
- **Cơ chế kỹ thuật:**
  1. **Persistent `fp16` BGE-M3 Embedding Cache:** tính embedding chunk 1 lần khi index (hoặc lần rescue đầu) và lưu kèm `BookIndexStore` theo `sha256`; ở Mode 4 chỉ encode duy nhất `query` (~1ms).
  2. **In-Memory LRU Cache** cho `BookIndex` & `VietnameseBM25Index` trong `worker.py` (tránh parse JSON đĩa mỗi request).
  3. **Inverted Index** thay cho linear scan trong `VietnameseBM25Index.search`.
  4. **Prefix-Cache-Friendly Prompt Layout (APC):** sắp xếp phần văn bản sách/shared evidence cố định lên đầu prompt để vLLM APC tái sử dụng KV-cache giữa các lệnh gọi trong Mode 3 (`aspect_*`), Mode 4 (`rel_*` / `synth` / `grounding_gate`), và Mode 1 (`audit` / `rewrite`).
  5. **Selective Page-Only OCR Daemon:** với PDF lai, chỉ cắt và OCR đúng các trang `<30` ký tự thay vì chạy `marker_single` CLI cold-start cho cả tệp.
- **Mức tăng tốc kỳ vọng:** Loại bỏ hầu hết overhead retrieval lặp & JSON I/O; giảm **3×–10×** thời gian OCR cho PDF lai; giảm mạnh `TTFT` / prefill nhờ APC ở M3/M4.
- **Rủi ro & Guardrail:** Kiểm tra giới hạn bộ nhớ RAM/VRAM của LRU cache và đảm bảo đồng bộ hóa invalidation theo `schema_version` + `content_sha256`.

### Track R6 — Multi-Tenant Serving & Perceived Latency (Ưu tiên #3)
- **Câu hỏi nghiên cứu:** Làm sao giữ `p95` ổn định cho request ngắn (M1/M4) dưới tải hỗn hợp nhiều người dùng và cải thiện tốc độ phản hồi cảm nhận?
- **Cơ chế kỹ thuật:**
  1. **HTTP Connection Pooling / Async I/O:** thay `urllib.request.urlopen` bằng persistent `httpx` client (hoặc `http.client` pooling) cho cả `vllm_adapter.py` và `decider.py`.
  2. **Fair / Priority Scheduler (chống HOL Blocking):** tách lane hoặc áp dụng Weighted Fair Queue giữa request ngắn tương tác (`M1`, `M4`) và batch dài (`M2 >32K`).
  3. **Progressive Streaming (SSE):** stream dần từng chương/khía cạnh ngay khi hoàn tất (ví dụ M2/M3 trả phần đầu trong vài giây đầu tiên thay vì đợi hết cả sách).
- **Mức tăng tốc kỳ vọng:** Giảm mạnh **p95 tail latency** dưới tải hỗn hợp và giảm **TTFT cảm nhận** từ 10–35s xuống ~1–3s.
- **Rủi ro & Guardrail:** Kiểm thử tải đồng thời (theo yêu cầu E1 trang 13 của Benchmark v2.0) đảm bảo 0% lẫn nội dung giữa các sách/job.

---

## 4. Ma Trận Ưu Tiên & Lộ Trình Thực Nghiệm (4 Giai Đoạn)

| Track | Trọng tâm | Tác động Latency | Tác động Throughput | Độ phức tạp | Rủi ro chất lượng |
|---|---|---:|---:|---:|---:|
| **R1** | Speculative Decoding + FP8 + Concurrency Sweep | Cao | **Rất cao** | Thấp | Rất thấp |
| **R2** | Adaptive `<think>` / Reasoning Budget | **Rất cao** | **Rất cao** | Thấp–TB | Trung bình |
| **R4** | Call Reduction (Coalescing, Reranker M4, Surgical Fix) | **Rất cao** | Cao | TB | Trung bình |
| **R3** | Heterogeneous Routing (`1.7B/4B` Map + `8B` Reduce) | Cao | **Rất cao** | TB | TB–Cao |
| **R5** | Embedding Cache, LRU, Inverted BM25, APC, Page OCR | TB–Cao | Cao | Thấp–TB | Không (Lossless) |
| **R6** | HTTP Pooling, Fair Scheduler, SSE Streaming | Cao (Multi-tenant) | TB | TB | Thấp |

### Lộ trình triển khai đề xuất

1. **Giai đoạn 0 — Chốt Baseline v3.7 trên B200 (Bắt buộc trước mọi thay đổi):**
   - Pull tag `v3.7.0-baseline` (`860ae8f`).
   - Chạy `run_b200_suite.sh --phase full` (có telemetry `thinking_chars` vs `answer_chars` mới của v3.7) và `run_ckpt_arena.sh` (`summ-8b / 4b / 1.7b / 0.6b` ở `c=1, 8`).
   - Xác thực chính xác tỷ lệ `thinking_chars / answer_chars` theo từng `stage` thực tế trên B200.
2. **Giai đoạn 1 — Lossless Serving & Data-Plane Quick Wins (Track R1 + R5):**
   - Concurrency sweep (`8/16/32/64`), FP8, Speculative Decoding (`summ-0.6b` + N-gram), Prefix-friendly prompt layout (APC), persistent BGE-M3 embedding cache, in-memory LRU index cache.
3. **Giai đoạn 2 — Token & Call Reduction (Track R2 + R4):**
   - Chạy ablation `<think>` budget (`full` vs `capped` vs `off` ở bước trung gian).
   - Triển khai Chapter Coalescing, Dynamic Fast-Path, Localized Surgical Patching ở M2; thay 8× `_score_relevance` ở M4 bằng Cross-Encoder/Listwise scorer.
4. **Giai đoạn 3 — Heterogeneous Routing & Multi-Tenant Load/Streaming (Track R3 + R6):**
   - Thiết kế Asymmetric Map-Reduce (`1.7B/4B` → `8B`) dựa trên điểm Checkpoint Arena.
   - Chuyển sang connection-pooled HTTP/async, thêm Fair Priority Queue và SSE streaming; đo benchmark tải hỗn hợp (`multi-user load test`).

### Guardrails chất lượng bắt buộc khi đánh giá mọi thí nghiệm tăng tốc
Mỗi biến thể tăng tốc chỉ được chấp nhận nếu **không phá vỡ** các cổng chất lượng cốt lõi so với `v3.7.0-baseline` (đo theo cặp bootstrap trên cùng đề):
- **M1 Fiction Spoiler Rate:** giữ nguyên `0%` (0 ca lộ kết).
- **M4 Abstention F1 & Grounding:** không tụt `True Abstention` / không tăng `False Abstention` vượt ngưỡng nghiệm thu; 0 khẳng định bịa được xác nhận.
- **M2/M3/M4 Faithfulness & Citation Precision:** không suy giảm có ý nghĩa thống kê so với mốc v3.7 (`p50/p95` phải đi kèm bảng chất lượng đối chứng).
- **Clean Output Rate:** giữ `100%` (không lọt `<think>`, không suy biến lặp, không cắt cụt câu).
