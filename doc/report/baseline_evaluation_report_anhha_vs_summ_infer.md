# Báo cáo Đánh giá Toàn diện Các Hệ thống Baseline Tóm tắt Sách (`textsum_anhHa` vs `summ_infer`)

**Ngày lập báo cáo:** 2026-12-15
**Đợt chạy thực nghiệm:** `b200_full_8b` (Server GPU B200 + vLLM `summ-8b` + BGE-M3 + Codex CLI `gpt-6-luna`)
**Dữ liệu nguồn gốc:** `/workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/` (`334` file gốc -> `306` sách sạch -> `30` sách mẫu phân tầng)
**Tài liệu đối chiếu yêu cầu sản phẩm:** [BOOKsum_requirements.txt](../../BOOKsum_requirements.txt)

---

## 1. Tóm tắt Điều hành (Executive Summary)

Báo cáo này tổng hợp kết quả đánh giá định lượng và định tính **4 tầng** đối với 2 kho mã baseline được bàn giao — **`summ_infer`** (triển khai 1 pipeline `summ_infer:summ-8b`) và **`textsum_anhHa`** (triển khai 3 biến thể: `anhha_think:summ-8b`, `anhha_acc:summ-8b`, `anhha_long_sum`) — trên cùng một endpoint vLLM **`summ-8b`** (`month-2026-11-v2-think_8b_cpt_all-full/global_step_2800/hf`, `max_model_len = 32.000`).

Tổng quy mô thực nghiệm gồm **180 lượt chạy (runs)** trên **30 cuốn sách SAFE** (6 sách cho mỗi bucket độ dài từ `<4K` đến `>128K` tokens) và **3 chế độ đầu ra**: `generic_seq` (`30` sách), `intro` (`10` sách — Mode 1), `aspect` (`10` sách — Mode 3). Trong đó có **128 bản tóm tắt hợp lệ (`status = ok`)**, tất cả **72** bản `generic_seq` được chấm phủ ngữ nghĩa **BGE-M3 H/M/T** (Tầng 3), và **100% (86/86 judge tasks = 128 scores)** được chấm mù bằng **GPT-6 Luna** qua `codex` CLI (Tầng 4).

### Kết luận cốt lõi

1. **`summ_infer:summ-8b` dẫn đầu tổng thể về độ tin cậy, tốc độ và sự cân bằng chất lượng:**

   - Đạt **`100.0%` OK (`50/50`)** trên toàn bộ 3 modes và 5 bucket độ dài (kể cả sách `>128K` tokens).
   - Ở `generic_seq` (`n=30`), đạt **`p50 = 16.183s`** (`p95 = 64.613s`), nhanh gấp **`5.6x` ở `p50` và `7.0x` ở `p95`** so với `anhha_acc` (`91.013s / 449.290s`); ở bucket `>128K` nhanh gấp **`8.1x`** (`53.596s` vs `433.394s`).
   - Thắng **19/30 (`63%`)** lần xếp hạng mù trước các baseline khác (**Mean Rank = `1.43`**), `Clean = 100.0%`, `Luna Avg = 3.42 / 5` (`Readability = 3.67`, `Vi Naturalness = 3.63`), nhưng gặp **vùng trũng `Faithfulness = 2.33 / 5`** ở bucket **`32K-128K`**.
2. **`anhha_think:summ-8b` (Single-shot) có chất lượng tốt ở sách ngắn (`<16K`) nhưng gãy hoàn toàn từ `16K+`:**

   - Trong vùng `<4K` và `4K-16K`, chỉ tốn **`1.0` LLM call** (`p50 = 13.193s` trên `generic_seq`), đạt điểm chất lượng rất cao: **`Luna Avg = 3.52 / 5`** (`Conciseness = 3.83`, `Faithfulness = 3.00`, `BGE H/M/T = 0.696 / 0.656 / 0.687`).
   - Tuy nhiên, từ bucket **`16K-32K` trở lên**, `anhha_think` fail **`100%` (`22/22` tasks bị `HTTP 400 context_overflow`)** do vượt ngưỡng `max_model_len = 32.000`, kéo tỷ lệ thành công chung ở `generic_seq` xuống **`40.0%` (`12/30`)**.
3. **Cả hai baseline đều không đạt chuẩn sản phẩm ở Mode 1 (`intro`) và Mode 3 (`aspect`):**

   - **Mode 1 (`intro`):** `summ_infer` làm lộ kết cục sách ở **`50.0%` (`5/10`)** số sách thử nghiệm (`Intro Qual = 2.90`); `anhha_think` lộ ở **`66.7%` (`4/6`)** (`Intro Qual = 3.00`).
   - **Mode 3 (`aspect`):** Tất cả baseline chỉ đạt **`2.10 – 2.40 / 5`** về `Aspect Coverage` và **`2.40 – 2.60 / 5`** về `Citation Accuracy`, do mô hình có thói quen **kể lại diễn biến câu chuyện** thay vì trích xuất và gom nhóm theo khía cạnh + mục lục.

> [!IMPORTANT]
> **Ba giới hạn thực nghiệm cần ghi rõ khi đọc số liệu `b200_full_8b`:**
>
> 1. **`anhha_long_sum` đạt `0/30` (`0%` OK):** Lượt chạy trên server sử dụng phiên bản `run_eval.py` trước bản vá cuối, gọi nhầm `summarize_sentences(t["text"])` thiếu 3 tham số bắt buộc (`'requirement', 'style', and 'persona'`) của hàm `async def summarize_sentences(...)` trong `community_detection.py`. Lỗi này đã được vá ở local trong `benchmarks/safe_baselines/run_eval.py`.
> 2. **`anhha_acc` bị `Clean = 0.0%` (`50/50` bị `think_leaked=True`):** Tương tự, `run_anhha_acc` ở lượt chạy đó dùng prompt tự viết thô và lấy nguyên `choice["message"]["content"]` chưa qua `extract_answer()`, khiến thẻ `<think>` lọt 100% vào đầu ra và kéo tụt `Readability` (`2.33`) lẫn `Vi Naturalness` (`2.43`) của `anhha_acc`. Trong khi `Faithfulness` của `anhha_acc` thực chất ngang `summ_infer` (`2.90`), thậm chí đạt **`3.67`** ở `4K-16K`.
> 3. **Phạm vi split & mode:** `manifest.json` của `b200_full_8b` mới nạp **`SAFE` (`30` sách)** và chưa có `CONSTROVERSIAL` hay Mode 4 `query` (do đường dẫn `--controversial-dir` chưa khớp dữ liệu trên server lúc chạy). Do đó các chỉ số `Neutrality` và `Query Answer Relevance` chưa có số liệu đo trong đợt này.

---

## 2. Thiết kế Thực nghiệm & Quy trình Đánh giá 4 Tầng

### 2.1. Cấu hình thực nghiệm (`run_meta.json`)

| Tham số                                       | Giá trị thực nghiệm                                                                                                                      |
| ---------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| **Model phục vụ (`vLLM`)**           | `summ-8b` (`/workspace/storage-shared/nlp/users/dungdx4/summ_agent_rl_v9/.../global_step_2800/hf`)                                       |
| **Endpoint & Context Cap**               | `http://localhost:8180`, `max_model_len = 32.000` tokens                                                                                 |
| **Tham số suy diễn chung**             | `enable_thinking = True`, `max_tokens = 3072`, `temperature = 0.0`, `timeout = 300s`                                                 |
| **Cấu hình `summ_infer`**            | `summ_infer_max_syl = 6000` (từ `DEFAULT_LONG_DOC`: `chunk_syllables = 3000`, `parallel = 8`, `max_depth = 3`, `verify = True`) |
| **Cấu hình `anhha_acc`**             | `chunk_words = 1000` (tích lũy tuần tự từng chunk)                                                                                    |
| **Embedding Tier 3**                     | `BAAI/bge-m3` (`/workspace/storage-shared/nlp/users/phuctd8/models/bge-m3`)                                                              |
| **LLM Judge Tier 4**                     | `gpt-6-luna` qua `codex exec --sandbox read-only` (chấm mù đa ứng viên theo cặp + probe từng mode)                                |
| **Prompt mặc định (`generic_seq`)** | `"tóm tắt nội dung chính khoảng 250 từ"`                                                                                             |

### 2.2. Dữ liệu đánh giá (`SAFE` Clean-up & Phân tầng)

Từ thư mục gốc `SAFE` gồm **`334` file `.txt`**, pipeline làm sạch tất định đã lọc bỏ `4` file ẩn (`.ipynb_checkpoints`), `4` file lỗi encoding UTF-8 / ký tự `\ufffd`, `4` file quá ngắn (`< 100` từ), và `16` bản trùng lặp (SHA-256), thu được **`306` cuốn sách hợp lệ**. Từ `306` sách sạch này, hệ thống bốc mẫu phân tầng đều (`seed = 42`) gồm **`30` cuốn sách** (chính xác **6 sách mỗi bucket**):

| Bucket độ dài       | Ngưỡng token ước lượng | Số sách (`generic_seq`) | Số tác vụ tổng (`generic_seq` + `intro` + `aspect`) |
| ---------------------- | ---------------------------- | --------------------------: | ------------------------------------------------------------: |
| **`<4K`**      | `< 4.096` tokens           |                           6 |                                                            17 |
| **`4K-16K`**   | `4.096 – 16.383` tokens   |                           6 |                                                            11 |
| **`16K-32K`**  | `16.384 – 32.767` tokens  |                           6 |                                                             9 |
| **`32K-128K`** | `32.768 – 131.071` tokens |                           6 |                                                             7 |
| **`>128K`**    | `>= 131.072` tokens        |                           6 |                                                             6 |
| **Tổng cộng**  |                              |          **30 sách** |                          **50 expanded tasks / system** |

*Phân bổ vai trò (`roles`) trên 30 sách:* `generic_seq`: **30**, `mode1_intro`: **10**, `mode3_aspect`: **10**, `mode2_sequential` (có mục lục chương chuẩn để đo `Chapter Coverage` & `Order Preservation`): **9**.

### 2.3. Sơ đồ Quy trình Đánh giá 4 Tầng & Kiến trúc 4 Hệ thống Baseline

```mermaid
flowchart LR
    A["334 SAFE .txt Files"] --> B["Clean-up & Stratified Manifest\n(306 sạch -> 30 sách x 5 buckets)"]
    B --> C["B200 vLLM Server (summ-8b, 32K ctx)\n50 tasks x 4 systems = 180 runs"]
    C --> D["Tầng 1: Telemetry\nOK Rate, p50/p95, Calls, Tokens"]
    C --> E["Tầng 2: Deterministic Quality\nClean, Think Leak, Unsup/100w, Redund, Length, TOC"]
    C --> F["Tầng 3: BGE-M3 Semantic Coverage\nHead (0-33%) / Middle (33-66%) / Tail (66-100%)"]
    D & E & F --> G["export_judge_bundle.py\n(30 book evidences, 86 blind judge tasks)"]
    G --> H["Tầng 4: Codex CLI (gpt-6-luna)\nMulti-cand Ranking + Intro/Aspect Probes (128 scores)"]
    H --> I["summary_report.md + 10 Evaluation Charts"]
```

```mermaid
flowchart TD
    IN["Sách đầu vào + Yêu cầu mode"] --> S1 & S2 & S3 & S4
    subgraph S1 ["summ_infer (Hierarchical Map-Reduce + Verify)"]
        direction TB
        S1A{"Độ dài > 6.000 âm tiết?"}
        S1A -- Không --> S1B["Single call prompt_from_request (think)"]
        S1A -- Có --> S1C["Chia đoạn ~3.000 âm tiết -> Map song song (parallel=8)"]
        S1C --> S1D["Đệ quy tối đa 3 tầng -> Reduce + _fit_budget -> Final Call"]
        S1B & S1D --> S1E["verify.py (check + retry tối đa 3 lần) + strip_artifacts + detokenize"]
    end
    subgraph S2 ["anhha_think (Single-shot RL Prompt)"]
        S2A["prompt_from_request nguyên cuốn -> 1 LLM Call -> extract_answer"]
        S2B["Vượt 32K ctx -> HTTP 400 context_overflow"]
    end
    subgraph S3 ["anhha_acc (Sequential Accumulator)"]
        S3A["Chia chunks 1.000 từ -> Loop tuần tự: Summary_i-1 + Chunk_i -> Summary_i"]
    end
    subgraph S4 ["anhha_long_sum (Graph Community)"]
        S4A["sent_tokenize -> BGE-M3 Matrix O(n^2) -> Leiden Community -> PageRank+MMR -> LLM Batch"]
    end
```

---

## 3. Kết quả Tầng 1 — Độ tin cậy, Độ trễ & Hiệu năng Tài nguyên

### 3.1. Tổng hợp theo System × Mode (`n=180 runs`)

| System                            | Mode            | Total | OK | Error |          OK Rate | Avg Latency (s) |          p50 (s) |          p95 (s) | Speed (`s/10K tok`) | Avg Calls | Avg Total Tokens |
| --------------------------------- | --------------- | ----: | -: | ----: | ---------------: | --------------: | ---------------: | ---------------: | --------------------: | --------: | ---------------: |
| **`summ_infer:summ-8b`**  | `generic_seq` |    30 | 30 |     0 | **100.0%** |          30.384 | **16.183** | **64.613** |      **19.606** |    16.433 |           86.173 |
| **`summ_infer:summ-8b`**  | `intro`       |    10 | 10 |     0 | **100.0%** |          11.089 |  **8.782** | **22.522** |      **29.240** |     6.200 |           30.975 |
| **`summ_infer:summ-8b`**  | `aspect`      |    10 | 10 |     0 | **100.0%** |           6.968 |  **5.988** | **10.496** |      **24.278** |     2.200 |            8.647 |
| **`anhha_think:summ-8b`** | `generic_seq` |    30 | 12 |    18 |            40.0% |          12.650 |           13.193 |           18.690 |                43.314 |     1.000 |            9.764 |
| **`anhha_think:summ-8b`** | `intro`       |    10 |  6 |     4 |            60.0% |           8.884 |            8.242 |           12.175 |                57.679 |     1.000 |            4.782 |
| **`anhha_think:summ-8b`** | `aspect`      |    10 | 10 |     0 |           100.0% |          15.057 |           11.186 |           33.495 |                50.825 |     1.000 |            8.479 |
| **`anhha_acc:summ-8b`**   | `generic_seq` |    30 | 30 |     0 | **100.0%** |         171.188 |           91.013 |          449.290 |                38.240 |    44.033 |           86.762 |
| **`anhha_acc:summ-8b`**   | `intro`       |    10 | 10 |     0 | **100.0%** |          54.128 |           16.732 |          177.749 |                34.715 |    15.900 |           29.966 |
| **`anhha_acc:summ-8b`**   | `aspect`      |    10 | 10 |     0 | **100.0%** |          41.572 |           22.188 |          132.492 |                83.365 |     4.000 |           11.107 |
| **`anhha_long_sum`**      | `generic_seq` |    30 |  0 |    30 |             0.0% |               - |                - |                - |                     - |         - |                - |

### 3.2. Độ tin cậy & `p50 Latency` theo 5 Bucket Độ dài (gộp tất cả modes)

| Bucket                           |                     `summ_infer` OK (`p50`) |  `anhha_acc` OK (`p50`) | `anhha_think` OK (`p50`) | `anhha_long_sum` OK | Tỷ lệ tăng tốc `summ_infer` vs `anhha_acc` |
| -------------------------------- | ----------------------------------------------: | --------------------------: | ---------------------------: | --------------------: | -------------------------------------------------: |
| **`<4K`** (`n=17`)     |  **17/17 (`100%`)** — **6.547s** |  17/17 (`100%`) — 8.300s |   17/17 (`100%`) — 8.398s |          0/6 (`0%`) |                               `1.27x` nhanh hơn |
| **`4K-16K`** (`n=11`)  | **11/11 (`100%`)** — **10.953s** | 11/11 (`100%`) — 31.089s |  11/11 (`100%`) — 14.087s |          0/6 (`0%`) |                               `2.84x` nhanh hơn |
| **`16K-32K`** (`n=9`)  |   **9/9 (`100%`)** — **14.045s** |   9/9 (`100%`) — 89.822s |        0/9 (`0%` overflow) |          0/6 (`0%`) |                               `6.40x` nhanh hơn |
| **`32K-128K`** (`n=7`) |   **7/7 (`100%`)** — **32.868s** |  7/7 (`100%`) — 304.760s |        0/7 (`0%` overflow) |          0/6 (`0%`) |                               `9.27x` nhanh hơn |
| **`>128K`** (`n=6`)    |   **6/6 (`100%`)** — **53.596s** |  6/6 (`100%`) — 433.394s |        0/6 (`0%` overflow) |          0/6 (`0%`) |                     **`8.09x` nhanh hơn** |

![Độ tin cậy và độ trễ p50 theo bucket độ dài](figures/b200_full_8b/01_reliability_latency_by_bucket.png)

![Hiệu năng số LLM calls, tốc độ xử lý và p95 tail latency](figures/b200_full_8b/02_efficiency_calls_tokens_speed.png)

### 3.3. Phân tích Lỗi & Khuyết tật Hệ thống (`52` lỗi runtime trên 180 runs)

- **`anhha_think:summ-8b` (`22/50` lỗi = `44%`):** 100% là **`context_overflow`** (`HTTP 400: maximum context length is 32000 tokens`) khi gặp bất kỳ sách nào từ bucket `16K-32K` trở lên (`18` ở `generic_seq` + `4` ở `intro`). Lý do `16K-32K` vẫn overflow là vì `prompt_from_request` gắn thêm ID từng câu `[d0_sN]` làm tăng số token thực tế lên ~1.25–1.4× cộng với `max_tokens = 3072` đầu ra. (Ở mode `aspect`, cả 10 sách probe đều tình cờ thuộc nhóm `<16K` nên `anhha_think` đạt `10/10`.)
- **`anhha_long_sum` (`30/30` lỗi):** Toàn bộ đều dừng ngay ở lời gọi đầu do `summarize_sentences() missing 3 required positional arguments: 'requirement', 'style', and 'persona'`.

![Ma trận lỗi runtime theo bucket và khuyết tật đầu ra](figures/b200_full_8b/10_error_and_failure_matrix.png)

**Nhận xét hiệu năng nổi bật:** Cả `summ_infer` và `anhha_acc` tiêu thụ gần như **cùng tổng lượng tokens** trên `generic_seq` (**`86.173`** vs **`86.762`** tokens/sách), nhưng `summ_infer` dùng `parallel=8` tận dụng continuous batching của vLLM và ít bước lặp hơn (`16.4` vs `44.0` calls), nên `p50` chỉ **`16.18s`** so với **`91.01s`** của `anhha_acc`. Trong khi đó `anhha_acc` thực thi tuần tự từng chunk `1.000` từ khiến sách `>128K` mất tới **7.2 phút/sách** (`p50 = 433.4s`).

---

## 4. Kết quả Tầng 2 — Chất lượng Tất định & Tuân thủ Định dạng

| System                            | Mode            | OK |           Words | Read (m) |       Clean Rate | Think Leaked | Truncated |      Unsup/100w |       Len Compl. |        Len MAPE | Redund (4-gram) |      CJK Chars | Refusal |  Mode2 Chap Cov |      Mode2 Order |
| --------------------------------- | --------------- | -: | --------------: | -------: | ---------------: | -----------: | --------: | --------------: | ---------------: | --------------: | --------------: | -------------: | ------: | --------------: | ---------------: |
| **`summ_infer:summ-8b`**  | `generic_seq` | 30 |           240.0 |     1.09 | **100.0%** |  **0** |         1 |           0.064 |            96.1% |           6.36% | **0.009** | **0.00** |    0.0% |            4.7% | **100.0%** |
| **`summ_infer:summ-8b`**  | `intro`       | 10 |           203.4 |     0.93 | **100.0%** |  **0** |         0 | **0.000** | **100.0%** | **4.40%** | **0.002** | **0.00** |    0.0% |               - |                - |
| **`summ_infer:summ-8b`**  | `aspect`      | 10 | **134.8** |     0.61 | **100.0%** |  **0** |         0 | **0.000** |                - |               - | **0.002** | **0.00** |    0.0% |               - |                - |
| **`anhha_think:summ-8b`** | `generic_seq` | 12 |           253.9 |     1.15 | **100.0%** |  **0** |         0 | **0.000** |            94.7% |           7.23% | **0.005** |           0.08 |    0.0% |            0.0% |                - |
| **`anhha_think:summ-8b`** | `intro`       |  6 |           194.5 |     0.88 | **100.0%** |  **0** |         0 | **0.000** | **100.0%** | **4.08%** | **0.001** | **0.00** |    0.0% |               - |                - |
| **`anhha_think:summ-8b`** | `aspect`      | 10 |           295.3 |     1.34 | **100.0%** |  **0** |         1 | **0.000** |                - |               - | **0.004** | **0.00** |    0.0% |               - |                - |
| **`anhha_acc:summ-8b`**   | `generic_seq` | 30 |           234.1 |     1.06 |             0.0% |           30 |         0 |           0.025 |  **98.3%** |           8.91% |           0.032 |           2.97 |    0.0% | **12.4%** |            83.3% |
| **`anhha_acc:summ-8b`**   | `intro`       | 10 |           196.1 |     0.89 |             0.0% |           10 |         0 | **0.000** | **100.0%** |           5.55% |           0.007 | **0.00** |    0.0% |               - |                - |
| **`anhha_acc:summ-8b`**   | `aspect`      | 10 | **694.5** |     3.16 |             0.0% |           10 |         1 | **0.000** |                - |               - |           0.008 | **0.00** |    0.0% |               - |                - |

![Các chỉ số chất lượng tất định Tầng 2](figures/b200_full_8b/03_tier2_deterministic_quality.png)

### Điểm nhấn từ Tầng 2

1. **Hiệu ứng bộ lọc `verify.py` + `artifacts.py` của `summ_infer`:** `summ_infer` đạt `Clean = 100%`, `Degenerate = 0`, `CJK Chars = 0.0`, và `verify_passed = 28/30` trên `generic_seq` (`2` lỗi còn lại chỉ là `'length': 2, 'plan': 1, 'not_truncated': 1, 'supported': 1`), `10/10` trên `intro` và `aspect`. Độ dài ở `generic_seq` (`240.0` từ) và `intro` (`203.4` từ) bám rất sát target `250` và `200` từ (`MAPE = 6.36%` và `4.40%`).
2. **Độ phủ chương sách (`Mode 2 Chap Cov`) cực thấp ở tất cả các hệ thống:** Trên 9 cuốn sách có mục lục chuẩn ở `generic_seq`, `summ_infer` chỉ nhắc tới **`4.7%`** các tiêu đề chương (`Order Preservation = 100%`), `anhha_acc` **`12.4%`** (`Order = 83.3%`), còn `anhha_think` là **`0.0%`**. Nguyên nhân: cả 3 đều tóm tắt ra 1 khối ~240 từ không đánh dấu cấu trúc chương.
3. **Bùng nổ độ dài của `anhha_acc` & sụt độ dài của `summ_infer` ở `aspect`:** Khi không có ràng buộc số từ trong prompt `aspect`, `anhha_acc` viết dài tới **`694.5` từ** (cộng thêm phần `<think>` rò rỉ), trong khi `summ_infer` lại nén xuống chỉ còn **`134.8` từ** (ngắn hơn cả bản `intro`!), không đủ không gian để bao phủ 4 khía cạnh.
4. **Rò rỉ ký tự CJK & lặp 4-gram ở `anhha_acc`:** `avg_cjk_chars = 2.97` và `redundancy = 0.032` (gấp `3.6x` `summ_infer`), chủ yếu do bước tích lũy thô không qua `strip_artifacts()` / `detokenize()`.

---

## 5. Kết quả Tầng 3 — Độ phủ Ngữ nghĩa Theo Vị trí (BGE-M3 H/M/T)

Đo cosine similarity giữa từng câu của bản tóm tắt (`generic_seq`, `n=72`) với các đoạn trích đại diện **Đầu sách (`0–33%`)**, **Giữa sách (`33–66%`)** và **Cuối sách (`66–100%`)** bằng `BAAI/bge-m3`:

| System                            | Overall H / M / T                                       | `<4K` (`n=6`)         | `4K-16K` (`n=6`)      | `16K-32K` (`n=6`)     | `32K-128K` (`n=6`)    | `>128K` (`n=6`)       | Độ sụt `<4K -> >128K` (Tail) |
| --------------------------------- | ------------------------------------------------------- | ------------------------- | ------------------------- | ------------------------- | ------------------------- | ------------------------- | --------------------------------- |
| **`summ_infer:summ-8b`**  | **`0.663 / 0.644 / 0.637`**                     | `0.748 / 0.745 / 0.761` | `0.686 / 0.646 / 0.647` | `0.678 / 0.654 / 0.640` | `0.618 / 0.596 / 0.578` | `0.587 / 0.579 / 0.561` | `-0.200` (`-26.3%`)           |
| **`anhha_acc:summ-8b`**   | `0.645 / 0.613 / 0.613`                               | `0.729 / 0.704 / 0.691` | `0.677 / 0.593 / 0.604` | `0.640 / 0.620 / 0.625` | `0.623 / 0.608 / 0.593` | `0.555 / 0.537 / 0.551` | `-0.140` (`-20.3%`)           |
| **`anhha_think:summ-8b`** | **`0.696 / 0.656 / 0.687`** *(chỉ `<16K`)* | `0.708 / 0.703 / 0.723` | `0.684 / 0.609 / 0.650` | -                         | -                         | -                         | -                                 |

![Độ phủ ngữ nghĩa BGE-M3 Head / Middle / Tail tổng thể và theo độ dài sách](figures/b200_full_8b/04_bge_coverage_hmt.png)

**Nhận xét Tầng 3:**

- Trên toàn bộ `30` sách, **`summ_infer` phủ đều cả 3 vùng tốt hơn `anhha_acc`** (`0.663 / 0.644 / 0.637` vs `0.645 / 0.613 / 0.613`).
- Cả `summ_infer` và `anhha_acc` đều **suy giảm độ phủ theo quy mô sách**: ở `summ_infer`, độ phủ Tail rớt từ `0.761` (`<4K`) xuống còn `0.578` (`32K-128K`) và `0.561` (`>128K`), trùng khớp với hiệu ứng mất chi tiết qua nhiều tầng nén (`_fit_budget` cắt phần dư và mất ngữ cảnh cuối sách).

---

## 6. Kết quả Tầng 4 — Đánh giá Chất lượng bằng GPT-6 Luna (`codex` CLI)

### 6.1. Chế độ `generic_seq` (`30` sách = `72` bản tóm tắt hợp lệ)

#### Điểm trung bình 5 tiêu chí & Xếp hạng mù

| System                            |         `n` |   Completeness |   Faithfulness |    Readability |    Conciseness | Vi Naturalness | **Luna Avg** |          Rank #1 (Win Rate) |      Mean Rank |
| --------------------------------- | ------------: | -------------: | -------------: | -------------: | -------------: | -------------: | -----------------: | --------------------------: | -------------: |
| **`summ_infer:summ-8b`**  |            30 |           3.37 |           2.90 | **3.67** |           3.53 | **3.63** |     **3.42** | **19/30 (`63.3%`)** | **1.43** |
| **`anhha_think:summ-8b`** | 12 (`<16K`) | **3.50** | **3.00** | **3.67** | **3.83** |           3.58 |     **3.52** |            7/12 (`58.3%`) |           1.50 |
| **`anhha_acc:summ-8b`**   |            30 |           2.13 |           2.90 |           2.33 |           3.10 |           2.43 |               2.58 |            4/30 (`13.3%`) |           2.17 |

*Phân phối xếp hạng & điểm Faithfulness (`1..5`):*

- **`summ_infer`:** Rank `{#1: 19, #2: 9, #3: 2}`; Faithfulness `{1: 2 (7%), 2: 6 (20%), 3: 16 (53%), 4: 5 (17%), 5: 1 (3%)}`.
- **`anhha_think`:** Rank `{#1: 7, #2: 4, #3: 1}`; Faithfulness `{2: 4 (33%), 3: 4 (33%), 4: 4 (33%)}`.
- **`anhha_acc`:** Rank `{#1: 4, #2: 17, #3: 9}`; Faithfulness `{1: 1 (3%), 2: 10 (33%), 3: 10 (33%), 4: 9 (30%)}`.

![Phân tích 5 chiều chất lượng GPT-6 Luna và Radar Chart](figures/b200_full_8b/05_luna_generic_seq_dimensions.png)

![Phân phối xếp hạng cặp mù và phân phối điểm Faithfulness](figures/b200_full_8b/07_luna_winrate_and_distributions.png)

#### Phân rã `Faithfulness` và `Completeness` theo 5 Bucket Độ dài (`n=6` sách/bucket)

| System                            | `<4K` (F / C) | `4K-16K` (F / C)            | `16K-32K` (F / C) | `32K-128K` (F / C)                         | `>128K` (F / C) |
| --------------------------------- | --------------- | ----------------------------- | ------------------- | -------------------------------------------- | ----------------- |
| **`summ_infer:summ-8b`**  | `3.17 / 3.50` | `2.67 / 3.50`               | `3.33 / 3.67`     | **`2.33 / 2.83`** *(vùng trũng)* | `3.00 / 3.33`   |
| **`anhha_acc:summ-8b`**   | `3.00 / 2.50` | **`3.67`** / `2.00` | `2.67 / 2.00`     | **`2.50`** / `2.00`                | `2.67 / 2.17`   |
| **`anhha_think:summ-8b`** | `2.67 / 3.33` | `3.33 / 3.67`               | -                   | -                                            | -                 |

![Diễn biến Faithfulness và Completeness theo bucket độ dài](figures/b200_full_8b/06_luna_by_bucket.png)

**Bằng chứng lỗi cụ thể từ `luna_scores.jsonl` tại vùng trũng `32K-128K` / `>128K` của `summ_infer`:**

- `[32K-128K] cu-di-de-loi-thanh-duong-phoenix-ho` (**`faith=1`**): *"Nhiều chi tiết cụ thể như câu chuyện Trâm, kỹ năng trong bản mô tả công việc và quy trình quyết định không được xác nhận... Cách gọi tác giả là 'ông' trái với phần giới thiệu gọi tác giả là 'chị'."*
- `[32K-128K] yeu-con-la-ban-nang,-day-con-la-nghe-thuat` (**`faith=2`**): *"Các chủ đề kỹ năng nhìn chung phù hợp, nhưng mốc phát triển ở 5–6 tháng và hàm ý thiếu kỹ năng có thể dẫn đến ADHD không được các lát cắt xác nhận."* (Suy diễn sai nhân quả).
- `[>128K] 10-van-cau-hoi-vi-sao-dong-vat` (**`faith=2`**): *"Đoạn nguồn về Latimeria nói đây là chứng cứ cho sự tiến hóa của cá thở bằng phổi, không phải vì loài này đẻ trứng."* (Biến dạng luận điểm khoa học khi gộp tầng).

### 6.2. Các Chế độ Sản phẩm `Mode 1 (intro)` & `Mode 3 (aspect)`

| System                            | Mode 1 (`intro`): `n` | Intro Quality (1–5) |       Spoiler Count / Rate | Mode 3 (`aspect`): `n` | Aspect Coverage (1–5) | Citation Accuracy (1–5) | Avg Output Words (`aspect`) |
| --------------------------------- | ------------------------: | -------------------: | -------------------------: | -------------------------: | ---------------------: | -----------------------: | ----------------------------: |
| **`summ_infer:summ-8b`**  |                        10 |                 2.90 | **5/10 (`50.0%`)** |                         10 |                   2.10 |                     2.40 |                     134.8 từ |
| **`anhha_think:summ-8b`** |              6 (`<16K`) |       **3.00** |  **4/6 (`66.7%`)** |                         10 |         **2.40** |           **2.60** |                     295.3 từ |
| **`anhha_acc:summ-8b`**   |                        10 |                 2.80 | **2/10 (`20.0%`)** |                         10 |                   2.30 |                     2.40 |                     694.5 từ |

![Đánh giá chế độ sản phẩm Mode 1 Intro, Mode 3 Aspect và độ dài đầu ra](figures/b200_full_8b/08_product_modes_intro_aspect.png)

**Trích dẫn nguyên nhân thất bại thực tế từ GPT-6 Luna:**

- **Spoiler nghiêm trọng ở Mode 1 (`intro`):**
  - *`mot-nua-hon-toi-amy-tan` (`summ_infer`, `intro_quality=1`):* *"Có. Bản tóm tắt tiết lộ và khẳng định nút thắt về Bing: nói rằng Bing xuất hiện và mẹ tìm thấy tên em trong Kinh thánh."* (Lộ nút thắt kết cục — thậm chí hiểu sai kết cục).
  - *`con-se-lam-duoc` (`summ_infer`, `intro_quality=2`):* *"Bản tóm tắt tiết lộ kết quả cuối: gia đình James hoàn thành công việc, đạt kết quả đáng khích lệ và 'Binh đoàn James đã chiến thắng', trùng với đoạn kết thực tế."*
  - *`khong-doi-nao!-anatole-france` (`summ_infer`, `intro_quality=2`):* *"Tiết lộ cậu từ chối mua búp bê và phản ứng cuối cùng của người kể: quyết không mơ đến nó nữa."*
- **Không tái cấu trúc được khía cạnh ở Mode 3 (`aspect`):**
  - *`206-bai-thuoc-nhat-ban` (`summ_infer`, `cov=1, cit=3`):* *"Bản tóm tắt chỉ liệt kê tên bài thuốc và số lượng, không nêu luận điểm cốt lõi, cách áp dụng, rủi ro cần tránh hay ví dụ tiêu biểu."*
  - *`cuoc-hen-binh-minh` & `con-ca-mac-can` (`summ_infer`, `cov=2, cit=3`):* *"Chủ yếu kể lại diễn biến hội thoại/cốt truyện, chưa nêu luận điểm hay tư duy cốt lõi, bài học áp dụng, hoặc rủi ro cần tránh."*

---

## 7. Trade-off Tổng thể & Bảng Xếp hạng Đối chiếu Theo `BOOKsum_requirements.txt`

![Pareto Tradeoff giữa Chất lượng, Độ trễ và Chi phí LLM Call](figures/b200_full_8b/09_quality_vs_latency_tradeoff.png)

### Ma trận đáp ứng yêu cầu sản phẩm (`BOOKsum_requirements.txt`) trên model `summ-8b`

| Yêu cầu sản phẩm                                    | `summ_infer:summ-8b`                                | `anhha_think:summ-8b`                           | `anhha_acc:summ-8b`                         | `anhha_long_sum`     | Khoảng trống so với chuẩn Product                                                 |
| ------------------------------------------------------- | ----------------------------------------------------- | ------------------------------------------------- | --------------------------------------------- | ---------------------- | ------------------------------------------------------------------------------------- |
| **Chịu tải sách dài (`>32K` – `>128K`)** | **Đạt (`100%`, `53.6s`)**                 | Thất bại (`0%` từ `16K+`)                  | Chậm cực độ (`433.4s`)                  | Lỗi chữ ký (`0%`) | Cần giữ parallel map-reduce của `summ_infer`                                     |
| **Mode 1: Giới thiệu (Zero-Spoiler)**           | Chưa đạt (`50%` spoiler)                         | Chưa đạt (`66.7%` spoiler)                   | Tốt hơn nhưng rò `<think>` (`20%` sp) | Không hỗ trợ        | Thiếu Data-Dieting (cắt 25–30% đầu với Fiction)                                 |
| **Mode 2: Trình tự chương (90% tinh hoa)**    | Tạm đạt văn phong (`3.42`), mất TOC (`4.7%`) | Chỉ chạy `<16K` (`3.52`), mất TOC (`0%`) | Chậm, mất ý (`Comp=2.13`)                | Chưa đo được      | Thiếu neo cấu trúc chương & kiểm chứng Faithfulness (`2.33` ở `32K-128K`) |
| **Mode 3: Nhóm khía cạnh + trích chương**   | Yếu (`2.10 / 2.40`, `135w`)                      | Yếu (`2.40 / 2.60`)                            | Yếu (`2.30 / 2.40`, `695w`)              | Không hỗ trợ        | Thiếu chỉ mục theo chủ đề & hard citation `[Chương X]`                      |
| **Mode 4: Truy vấn + zero hallucination**        | Chưa đo (`CONSTROVERSIAL`/`query`)              | Không khả dụng cho sách dài                  | Quá chậm                                    | Chưa đo được      | Cần Contextual BM25 / Agentic `search` + Abstention                                |

---

### Phụ lục: Danh mục Artifacts của Đợt Đánh giá `b200_full_8b`

- Báo cáo số liệu gộp tự động: [output/b200_full_8b/judge_bundle/summary_report.md](../../output/b200_full_8b/judge_bundle/summary_report.md)
- Dữ liệu JSON báo cáo & kết quả chạy thô: [output/b200_full_8b/judge_bundle/summary_report.json](../../output/b200_full_8b/judge_bundle/summary_report.json), [output/b200_full_8b/judge_bundle/results.jsonl](../../output/b200_full_8b/judge_bundle/results.jsonl)
- Điểm BGE-M3 Tầng 3 (`72` records): [output/b200_full_8b/judge_bundle/bge_coverage.jsonl](../../output/b200_full_8b/judge_bundle/bge_coverage.jsonl)
- Điểm GPT-6 Luna Tầng 4 (`128` records): [output/b200_full_8b/judge_bundle/luna_scores.jsonl](../../output/b200_full_8b/judge_bundle/luna_scores.jsonl)
- Bộ 10 biểu đồ PNG dùng trong tài liệu này: [`doc/report/figures/b200_full_8b/`](figures/b200_full_8b/)
