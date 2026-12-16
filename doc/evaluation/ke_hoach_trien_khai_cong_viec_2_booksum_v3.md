# Kế hoạch Triển khai Công việc 2: Khung Thuật toán Core & Tối ưu Cuốn chiếu 4 Modes (`BookSum v3.5`)

- **Ngày lập:** 15/12/2026
- **Trạng thái:** Approved (Triển khai cuốn chiếu — Ưu tiên Giai đoạn **2.0** + **2.1** trước, sau đó lần lượt 2.2 $\rightarrow$ 2.5)
- **Tài liệu đối chiếu:** [BOOKsum_requirements.txt](../../BOOKsum_requirements.txt), [ke_hoach_danh_gia_toan_dien_booksum.md](ke_hoach_danh_gia_toan_dien_booksum.md), [insights_and_codebase_analysis_for_think_vllm.md](../report/insights_and_codebase_analysis_for_think_vllm.md)

---

## 1. Kiến trúc Hợp nhất (`BookSum v3.5`)

Kết hợp thế mạnh của 3 kho mã nguồn (`src/phase1_process/`, `baselines/summ_infer/`, `baselines/textsum_anhHa/`) và khắc phục trực tiếp các nút thắt đã đo được trong đợt đánh giá `b200_full_8b`:

1. **Giai đoạn 2.0 — Shared Core & Vietnamese Book Indexing (`src/core/` + `src/indexing/`):**
   - `DualProtocolVLLMClient` (`src/core/vllm_adapter.py`): hỗ trợ song song chuẩn vLLM (`max_concurrency=8`, gỡ `BoundedSemaphore(1)`), giao thức `think` (`[d0_sN]`, `enable_thinking=True`, `temperature=0.0`, `strip_artifacts`, `detokenize`), giao thức `agentic` 4 tools (`env_core.py`), và **Neutral Analyst Framing** chống over-refusal trên `CONSTROVERSIAL`.
   - `Lightweight Verifier` (`src/core/verifier.py`): hậu kiểm tất định (clean, length, boilerplate, unsupported items, citation existence) + Binary Conclusion Verification nhẹ (`SUPPORTED`/`UNSUPPORTED`).
   - `Vietnamese Book Indexing` (`src/indexing/`): làm sạch text tiếng Việt (HTML, glued headings, hard-wrap, regex ký tự tường minh), bóc tách Chương/Mục lục có TOC Guard & Numbered-List Guard, phân loại `section_role` & `genre`, cắt chunk giữ ranh giới chương kèm trang ảo/thực, Contextual Vietnamese BM25 + optional BGE-M3 hook, và `BookIndexStore` cache theo `book_sha256` (kèm `l1_cache.json`).
2. **Giai đoạn 2.1 — Mode 2 (`sequential`, `src/modes/sequential.py`) *(Ưu tiên #1)*:**
   - Lọc bỏ `front_matter` / `back_matter` (giảm boilerplate $\le 5\%$).
   - **Fast-Path Single-Shot** cho sách `<= 15.000` tokens thực sau gắn `[d0_sN]`.
   - **Chapter-Aware Parallel Pyramid** cho sách dài: Map song song từng chương (`parallel=8`, cache L1), **Proportional Chapter-Group Reduce + Tail Anchor** (bỏ cắt cụt `_fit_budget()`), phân hóa Fiction vs Non-fiction và giữ nguyên vẹn thứ tự chương.
3. **Giai đoạn 2.2 — Mode 1 (`intro`, `src/modes/intro.py`):** Genre-aware Data-Dieting (cắt vật lý 25–30% đầu sách với Fiction) + 2-Stage Spoiler & Audience Auditor.
4. **Giai đoạn 2.3 — Mode 3 (`aspect`, `src/modes/aspect.py`):** Auto-Themes (4–6 trụ cột) & Custom Aspects + Cross-Chapter Evidence Router + tổng hợp song song từng khía cạnh kèm `[Chương X]` cứng.
5. **Giai đoạn 2.4 — Mode 4 (`query`, `src/modes/query.py`):** Contextual BM25/Dense lọc 80–90% nhiễu + **`HybridThinkMode4` trên `summ-8b`** (lọc điểm liên quan `0..3` + tổng hợp `enable_thinking=True`; giữ tùy chọn gắn `agent_server` khi cần) + Hard Abstention Gate (`INSUFFICIENT_EVIDENCE`) + kiểm tra `[Chương X, tr. Y]`.
6. **Giai đoạn 2.5 — REST API & Multi-Book Batch (`src/api/`):** FastAPI + SQLite WAL + Background Worker phục vụ đơn/bộ sách `.txt`/`.pdf` text/OCR và tái sử dụng `BookIndex`.

---

## 2. Cấu hình Môi trường Mặc định

- **B200 Production (`configs/b200_vllm.yaml`):** **Thống nhất dùng `summ-8b`** (`http://localhost:8180`, `max_concurrency=8`, `max_model_len=32000`, `enable_thinking=true`) cho **cả 4 chế độ** (tạm bỏ `summ-8b-agent` do thiếu ổn định, đặt `agent_server: null`); `BAAI/bge-m3` cho dense rerank tùy chọn.
- **T4 Dev (`configs/t4_dev.yaml`):** `Qwen/Qwen3-4B` (`http://127.0.0.1:18001`, `max_concurrency=1`, `max_model_len=8192`, `enable_thinking=false`).

---

## 3. Lệnh Kiểm chứng Mode 2 trên Server B200 (Sau Giai đoạn 2.1)

```bash
python3 -B benchmarks/safe_baselines/run_eval.py \
  --safe-dir /workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/SAFE/ \
  --controversial-dir /workspace/storage-shared/nlp/text-sum-hub/Vietnamese/BOOKS/CONSTROVERSIAL/ \
  --probes-json benchmarks/safe_baselines/probes_v1.json \
  --limit 30 --controversial-limit 10 \
  --modes sequential \
  --systems summ_infer,booksum_v3 \
  --summ-infer-server http://localhost:8180 --summ-infer-model auto \
  --enable-thinking --max-tokens 3072 --resume \
  --out-dir benchmarks/safe_baselines/results/booksum_v3_mode2
```
