# Đặc tả Thiết kế Triển khai (Low-Level Implementation Spec) — Phase 1: `Process` & `StaticMemoryCore`

- **Ngày tạo:** 20/11/2026
- **Phiên bản:** v1.1, cập nhật 21/11/2026 theo cấu hình phát triển Qwen3-4B.
- **Kế hoạch thực hiện** [Phase 1 `Process` và `StaticMemoryCore`](./phase1_process_plan_21_11_26.md)
- V2 đã triển khai theo cấu hình opt-in. Đặc tả này mô tả phần Process dùng chung và đánh dấu các quy tắc lập tuyến dành cho v1. [Hợp đồng và ngân sách của v2](../System_desigh/adaptive_pyramid_design.md)
- **Tài liệu Kiến trúc Tham chiếu:**
  - [Master Workflow (`doc/System_desigh/multi_agent_workflow_19_11_26.md`)](../System_desigh/multi_agent_workflow_19_11_26.md)
  - [Phase 1 System Design (`doc/System_desigh/phase1_process_design_19_11_26.md`)](../System_desigh/phase1_process_design_19_11_26.md)
  - [Static Memory Design (`doc/System_desigh/static_memory_design_19_11_26.md`)](../System_desigh/static_memory_design_19_11_26.md)

---

## 1. Cấu trúc Thư mục Source Code (`src/`) cho Phase 1

Toàn bộ Phase 1 và lớp nền tảng Bộ nhớ Tĩnh được tổ chức theo kiến trúc module tách biệt, dễ test độc lập từng phần:

```text
textsum_book/
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py            # Cấu hình ngưỡng từ, chunk size, vLLM URL, OCR backend
│   ├── models/
│   │   ├── __init__.py
│   │   └── schemas.py             # Pydantic models: StatusCode, ProcessInput, ChapterNode, L0Chunk, TaskConstitution...
│   ├── memory/
│   │   ├── __init__.py
│   │   └── static_memory.py       # StaticMemoryManager: Atomic read/write YAML Frontmatter + Markdown (00..03 & pyramid/)
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── token_budget.py        # Tokenizer, mẫu prompt L1 và ngân sách của cấu hình model
│   │   └── vllm_client.py         # SharedVLLMClient (OpenAI-compatible API)
│   └── phase1_process/
│       ├── __init__.py
│       ├── ingestion.py           # Bước 1.1: InputGuard, IngestionRouter & PluggableOCRAdapter
│       ├── cleaner.py             # Bước 1.2: DeterministicCleaner (Header/Footer, Duplicate Heading, Formula-safe Unwrap)
│       ├── profiler.py            # Bước 1.3a: HybridCategoryProfiler & Initial Glossary Seeder
│       ├── structure.py           # Bước 1.3b: TwoTierStructureExtractor (tách chương rõ ràng và suy ra phần)
│       ├── chunker.py             # Bước 1.4: SmallContextL0Chunker (Atomic block grouping, Tail-merge, Pyramid Index)
│       ├── constraint_compiler.py # Ràng buộc và kế hoạch tuyến v1
│       ├── pyramid_planner.py     # Kế hoạch theo ngân sách token cho v2
│       └── orchestrator.py        # process_document và bàn giao Static Memory
└── test/
    └── test_phase1_process.py     # Luồng Process và kiểm thử các mã dừng sớm
```

---

## 2. Đặc tả Schema Dữ liệu Cốt lõi (`src/models/schemas.py`)

### 2.1. Enum Mã Trạng thái & Phân loại

```python
from enum import IntEnum, StrEnum
from pydantic import BaseModel, Field

class StatusCode(IntEnum):
    UNSUMMARIZABLE = 0        # Không tóm tắt được (rỗng, toàn rác, < MIN_INPUT_WORDS)
    LENGTH_ERROR = 1          # Lỗi độ dài (vượt MAX_INPUT_WORDS hoặc output sai độ dài)
    SUCCESS = 2               # Thành công hoàn toàn
    SUCCESS_WITH_WARNING = 3  # Thành công kèm cảnh báo
    FILE_OR_OCR_ERROR = 4     # Lỗi đọc file / sai định dạng / lỗi OCR
    SYSTEM_OR_MODEL_ERROR = 5 # Lỗi hệ thống / vLLM timeout

class BookCategory(StrEnum):
    POLITICAL = "political"
    GENERAL_FICTION = "general_fiction"
    MATH_TECHNICAL = "math_technical"
    AUTO = "auto"

class SummaryMode(IntEnum):
    QUICK_OVERVIEW = 1        # Chế độ 1: Giới thiệu nhanh
    BOOK_STRUCTURE = 2        # Chế độ 2: Theo cấu trúc sách
    SYNTHESIZED_STRUCTURE = 3 # Chế độ 3: Theo cấu trúc tổng hợp hợp lý
```

### 2.2. Đầu vào & Đầu ra của Phase 1

Điểm vào công khai là `process_document(request: ProcessInput, *, settings: Settings) -> Phase1Result`. Hàm cũng nhận adapter OCR, tokenizer và client model để kiểm thử hoặc tích hợp. `early_status_code` là `None` khi tạo hoặc đọc lại handoff thành công. `job_dir` là đường dẫn job khi có thư mục khả dụng. [Điểm vào Process](../../src/phase1_process/orchestrator.py)

```python
class ProcessInput(BaseModel):
    job_id: str
    file_path: str
    mode: SummaryMode
    user_prompt: str | None = None
    category_hint: BookCategory = BookCategory.AUTO
    min_input_words: int = Field(default=150, ge=0)
    max_input_words: int = Field(default=120_000, gt=0)

class ChapterNode(BaseModel):
    chapter_id: int
    title: str
    level: int = 2            # 2 cho Part/Chapter chính, 3 cho Sub-chapter
    raw_text: str
    word_count: int
    has_math: bool = False
    has_table: bool = False
    part_title: str | None = None
    inferred: bool = False

class L0ChunkMeta(BaseModel):
    node_id: str              # VD: "L0_chunk_0001"
    chapter_id: int
    chapter_title: str
    chunk_index_in_chapter: int
    total_chunks_in_chapter: int
    active_subheading: str | None = None
    file_rel_path: str        # VD: "pyramid/L0_chunks/L0_chunk_0001.md"
    word_count: int
    body_token_count: int
    l1_prompt_token_count: int
    content_char_count: int | None = Field(default=None, ge=0)
    protected_source_refs: list[str] = Field(default_factory=list)
    deferred_source_refs: list[str] = Field(default_factory=list)
    has_math: bool
    has_table: bool
    warnings: list[str] = Field(default_factory=list)

class AdaptivePyramidPlan(BaseModel):
    use_l2_chapters: bool     # False cho Mode 1 (gộp thẳng L1 -> L3 -> L4)
    use_l3_clusters: bool     # False khi số chương <= 8 hoặc tổng L0 chunks <= 10
    cluster_size: int = 5     # Số chương gộp vào 1 cụm L3
    route_description: str    # VD: "L1 -> L2 -> L3 -> L4"

class TaskConstitution(BaseModel):
    immutable: bool = True
    mode: SummaryMode
    detected_category: BookCategory
    tone_profile: str         # "formal_objective" | "narrative_engaging" | "technical_precise"
    target_word_min: int
    target_word_max: int
    target_token_min: int | None = None
    target_token_max: int | None = None
    length_unit_priority: str = "words"
    per_section_word_min: int
    per_section_word_max: int
    section_budgets: list[SectionBudget] = Field(default_factory=list)
    l1_chunk_target_words: int = 220
    l2_chapter_target_words: int = 320
    l3_cluster_target_words: int = 480
    must_preserve_formulas: bool
    must_preserve_tables: bool
    user_requirements: list[dict[str, str]] = Field(default_factory=list) # [{"id": "REQ_01", "desc": "..."}]
    required_chapters: list[dict[str, str | int]] = Field(default_factory=list)
    pyramid_plan: AdaptivePyramidPlan
    max_strikes_per_issue: int = 3
    warnings: list[str] = Field(default_factory=list)

class Phase1Result(BaseModel):
    job_id: str
    success: bool
    early_status_code: StatusCode | None = None # Có giá trị (0, 1, 4, 5) nếu dừng sớm tại Phase 1
    error_message: str | None = None
    job_dir: Path | None = None
    total_clean_words: int = 0
    total_chapters: int = 0
    total_l0_chunks: int = 0
    constitution: TaskConstitution | None = None
```

---

## 3. Thiết kế Chi tiết Lớp Quản lý Bộ nhớ Tĩnh (`src/memory/static_memory.py`)

`StaticMemoryManager` chịu trách nhiệm khởi tạo và thao tác an toàn trên thư mục `jobs/{job_id}/`:

1. **Chuẩn Ghi File Atomic (`atomic_write_markdown`):**
   - Artifact Markdown do Process ghi gồm hai phần. V2 ghi thêm chapter manifest và kế hoạch dưới dạng JSON.
     ```markdown
     ---
     <YAML Frontmatter được dump từ dict/Pydantic>
     ---

     <Nội dung Markdown có cấu trúc Heading cố định>
     ```
   - Ghi ra file tạm `.tmp` trong cùng thư mục rồi dùng `os.replace()` để đảm bảo không bao giờ có file ghi dở dang khi crash.
2. **Bộ đọc L0 dùng chung.** `StaticMemoryManager.read_l0_chunk()` đọc front matter và kiểm tra phần ngữ cảnh, phần thân và ranh giới footer. Process dùng bộ đọc khi chạy lại job, Summary dùng khi kiểm tra và nạp handoff. Artifact cũ thiếu `content_char_count` dùng footer cuối cùng để xác định điểm kết thúc.
3. **4 File Gốc được Khởi tạo ngay trong Phase 1:**
   - `00_ACTIVE_LEDGER.md`: Ghi 5 mục J-Space (`Goal`, `Core`, `Verified` với `✓01`, `Open`, `Next`) + bảng `Bidirectional Pyramid Index` ánh xạ từng `chapter_id` $\leftrightarrow$ `L2_chap_xx.md` $\leftrightarrow$ danh sách `L0_chunk_xxx.md`.
   - `01_TASK_CONSTITUTION.md`: Ghi toàn bộ `TaskConstitution` và khóa cờ `immutable: true`.
   - `02_DOMAIN_GLOSSARY_AND_ARC.md`: Ghi danh sách `Initial Glossary Seed` (ký hiệu toán, thuật ngữ chính trị, tên nhân vật chính) thu được từ bước Profiling.
   - `03_PROGRESS_AND_STRIKES.md`: Ghi log hoàn tất Phase 1, thời gian xử lý từng bước và danh sách cảnh báo sớm (nếu có).

---

## 4. Thiết kế Triển khai 5 Bước của Phase 1 (`src/phase1_process/`)

### 4.1. Bước 1.1 — `IngestionRouter` & `PluggableOCRAdapter` (`ingestion.py`)

```mermaid
flowchart TD
    F["Input file_path"] --> EXT{"Kiểm tra phần mở rộng\n& kích thước file"}
    EXT -- "Không tồn tại / PDF hỏng / Sai định dạng" --> E4["Raise IngestionError(StatusCode.FILE_OR_OCR_ERROR = 4)"]
    EXT -- ".txt hoặc .md" --> TXT["Đọc UTF-8 có BOM, fallback CP1252\n-> Trả về RawDocument"]
    EXT -- ".pdf" --> PDF["Đọc từng trang bằng PyMuPDF hoặc pypdf"]
    PDF --> ROUTE{"Đánh giá Text Layer\n& Tỷ lệ Vỡ Công thức"}
    ROUTE -- "has_text_layer = True\n& broken_glyph_ratio <= 0.08" --> FAST["FastPDFExtractor (0 VRAM)\nTrích xuất từng trang giữ ngắt dòng & cấu trúc"]
    ROUTE -- "Trang thiếu lớp chữ đạt yêu cầu" --> OCR["OCRAdapter\n(Marker CLI hoặc adapter được truyền vào)"]
```

- PyMuPDF đọc theo thứ tự trang, dùng thông tin font để suy ra heading và lấy bookmarks. Nếu PyMuPDF chưa được cài, Process dùng pypdf. Bước làm sạch xử lý header và footer lặp. Mục lục in được nhận diện riêng, kể cả các dòng chạy `CONTENTS` và số trang La Mã.
- `OCRAdapter` khai báo `extract_markdown(pdf_path: Path) -> list[str]`. Adapter nhận PDF và trả một chuỗi Markdown cho mỗi trang theo thứ tự. Process ghép OCR vào các trang không đạt ngưỡng lớp chữ và giữ nội dung gốc của các trang còn lại. Trang cần OCR nhưng thiếu backend hoặc có kết quả OCR rỗng trả mã `4`.
- `Settings.ocr_backend` nhận `marker` hoặc `local_cli` để khởi tạo Marker. Có thể truyền adapter riêng qua `process_document(..., ocr_adapter=...)`. Process ghi nguồn từng trang là `text_layer`, `ocr` hoặc `test_fixture`. TXT hoặc Markdown rỗng trả mã `0` sau bước làm sạch.
  - Bộ test có thể tiêm adapter đọc bản sạch đi kèm, ghi `test_fixture` vào nguồn dữ liệu. Ca nghiệm thu OCR sử dụng engine thật. Luồng sản phẩm chỉ lấy nội dung từ PDF đã cung cấp và backend được cấu hình.

---

### 4.2. Bước 1.2 — `DeterministicCleaner` (`cleaner.py`)

Thực hiện tuần tự 4 phép biến đổi không tốn LLM:

1. **Khử Running Header/Footer theo Trang (`strip_running_headers_footers`):**
   - Nếu đầu vào có danh sách nhiều trang (`len(pages) >= 5`):
     - Với mỗi trang, lấy tối đa 2 dòng không rỗng đầu tiên và 2 dòng không rỗng cuối cùng.
     - Chuẩn hóa dòng bằng cách thay mọi cụm số `\d+` thành `<NUM>` và xóa khoảng trắng thừa.
     - Nếu một mẫu chuẩn hóa có độ dài `< 90` ký tự và xuất hiện ở **$\ge 40\%$ tổng số trang** $\rightarrow$ xóa khỏi đầu/cuối tất cả các trang.
   - Xóa các dòng đứng độc lập chỉ chứa số trang: `^\s*(?:Page\s+)?\d+\s*$` hoặc `^\s*[-–—]\s*\d+\s*[-–—]\s*$`.
2. **Khử Lặp Đề mục (`deduplicate_adjacent_headings`):**
   - Nếu hai dòng tiêu đề giống hệt nhau (không phân biệt hoa/thường) xuất hiện cách nhau chỉ bởi dòng trống (do tiêu đề trang in lặp lại tiêu đề chương) $\rightarrow$ xóa dòng lặp thứ hai.
3. **Nối Dòng Gãy có Bảo vệ Công thức & Bảng (`unwrap_paragraphs_safely`):**
   - Duyệt từng dòng với máy trạng thái (State Machine):
     - **Vùng bảo vệ (`PROTECTED`):** Bên trong khối `$$...$$`, khối `\[...\]`, code block `` ```...``` ``, bảng Markdown `^\s*\|.*\|\s*$`, dòng tiêu đề `^\s*#+\s+`, hoặc dòng danh sách `^\s*(?:[-*+]|\d+[\.\)])\s+`. Các dòng thuộc vùng bảo vệ được **giữ nguyên cấu trúc xuống dòng 100%**.
     - **Vùng văn xuôi thường (`PROSE`):** Các dòng văn bản liên tiếp không cách nhau bởi dòng trống và không phải tiêu đề chương in hoa được nối lại bằng khoảng trắng `" "`.
4. **Chuẩn hóa Ký hiệu Toán & Kiểm tra Ngưỡng Từ:**
   - Quy đổi `\(...\)` $\rightarrow$ `$...$` và `\[...\]` $\rightarrow$ block `$$...$$`.
   - Đếm `clean_word_count`:
     - Nếu `< min_input_words` (150 từ) hoặc tỷ lệ từ hợp lệ (chứa chữ cái) `< 30%` $\rightarrow$ trả ngay **`StatusCode.UNSUMMARIZABLE (0)`**.
     - Nếu `> max_input_words` (120.000 từ) $\rightarrow$ trả ngay **`StatusCode.LENGTH_ERROR (1)`**.

---

### 4.3. Bước 1.3 — `HybridCategoryProfiler` & `TwoTierStructureExtractor` (`profiler.py`, `structure.py`)

#### A. Nhận diện Thể loại & Khởi tạo Từ điển (`profiler.py`)

1. **Tính điểm đặc trưng thống kê (`compute_domain_signals`):**
   - `math_density`: Số lượng cặp `$...$`, `$$...$$`, lệnh LaTeX (`\frac`, `\sum`, `\int`, `\partial`, `\mathbf`, `\begin{`) và từ khóa (`Theorem`, `Lemma`, `Proposition`, `Proof`, `Derivative`, `Matrix`) trên mỗi 1.000 từ.
   - `political_density`: Tần suất từ khóa chính trị – xã hội (`government`, `constitution`, `democracy`, `parliament`, `bourgeois`, `proletariat`, `sovereignty`, `legislation`, `citizen`, `policy`) trên mỗi 1.000 từ.
   - `fiction_density`: Tần suất hội thoại (cặp ngoặc kép `"..."` / `“...”`), đại từ nhân xưng tự sự và động từ kể chuyện trên mỗi 1.000 từ.
2. **Kết hợp LLM Profiler (khi vLLM bật) + Deterministic Fallback:**
   - Trích 3 đoạn mẫu (đầu thân sách, giữa sách, cuối sách — mỗi đoạn ~400 từ) gửi qua `SharedVLLMClient` để xác nhận `category`, `tone_profile` và rút trích **5–12 thuật ngữ/ký hiệu/nhân vật cốt lõi đầu tiên** (`Initial Glossary Seed`) ghi vào `02_DOMAIN_GLOSSARY_AND_ARC.md`.
   - Nếu chạy ở chế độ Offline/Fallback (chưa bật vLLM): Dùng trực tiếp bộ điểm thống kê + Regex bắt định nghĩa (`$X$ denotes...`, tên riêng viết hoa lặp lại tần suất cao, thuật ngữ in nghiêng) để sinh `Initial Glossary Seed`.

#### B. Tách Cấu trúc Chương 2 Tầng (`structure.py`)

1. **Tầng 1 — Explicit Outline, Printed TOC & Regex Extractor (Học hỏi từ `VectifyAI/PageIndex` & `pymupdf4llm`):**
   - **Nguồn 1 (PDF Bookmarks & Font-Size Headings):** Nếu PDF có `doc.get_toc()` hợp lệ hoặc `FastPDFExtractor` đã suy luận heading từ cỡ chữ → ánh xạ trực tiếp vị trí chương.
   - **Nguồn 2 (Printed TOC Scanner trong 20 trang đầu):** Quét 20 trang đầu tìm mục `Contents` / `Table of Contents` để trích danh sách tiêu đề chương chuẩn (kể cả khi tên chương trong thân sách không có chữ `"Chapter"`), sau đó đối chiếu tìm chính xác dòng tiêu đề đó trong thân sách và loại bỏ phần mục lục thô khỏi nội dung tóm tắt.
   - **Nguồn 3 (Markdown & Regex Patterns):**
     - **Mức 1 (ATX Markdown Headings):** `^##\s+(.+)$` và `^###\s+(.+)$` (nếu một `## Part` chỉ chứa tiêu đề phần ngắn `< 30` từ trước khi đến `### Chapter`, gộp nhãn `Part X — Chapter Y` để không tạo ra chương rỗng!).
     - **Mức 2 (Explicit Chapter/Part Patterns):** `^(?:CHAPTER|CHAP\.|PART|SECTION|BOOK)\s+(?:[IVXLC]+|\d+|[A-Z]+)(?:[:\.\-\—\s]+.*)?$` (không phân biệt hoa/thường).
     - **Mức 3 (Numbered / Roman Standalone Headings):** Dòng ngắn `< 80` ký tự dạng `^(?:[IVXLC]+|\d+)\.\s+[A-Z].+$` đứng giữa hai dòng trống.
2. **Tầng 2 — Implicit Boundary Detector (Khi Tầng 1 chỉ tìm thấy $\le 1$ chương trên văn bản dài $> 4.000$ từ):**
   - Chia văn bản thành các phân đoạn tự nhiên cách nhau khoảng `3.000 – 4.500` từ tại các điểm chuyển cảnh lớn (dấu `***`, `---` hoặc ngắt đoạn).
   - Đánh số các phần suy ra bằng `Section 1`, `Section 2`, giữ thứ tự nguồn và ghi cảnh báo `inferred_sections`. Chế độ 2 hiển thị đây là các phần suy ra khi tài liệu thiếu chương rõ ràng. Phát hiện và đặt nhãn theo quy tắc để số lần gọi model của `Process` không tăng theo độ dài tài liệu.

---

### 4.4. Bước 1.4 — `SmallContextL0Chunker` & Cơ chế `4-Layer Chunk Context Envelope` (`chunker.py`)

Thuật toán chia từng `ChapterNode` thành các file `pyramid/L0_chunks/L0_chunk_{id}.md`:

1. **Tách khối theo chương.** Giữ nguyên khối công thức `$$...$$` và bảng khi còn vừa mục tiêu. Tách văn xuôi dài tại ranh giới câu, hoặc tại khoảng trắng nếu một câu đơn lẻ vượt trần. Với bảng lớn, tách giữa hai hàng dữ liệu và lặp lại hai dòng tiêu đề ở mỗi phần.
2. **Áp dụng hai ngưỡng token.** Khởi đầu với mục tiêu `1536` token cho phần nội dung, thử thêm cấu hình `768` khi đo chất lượng. Trần kỹ thuật cho hồ sơ phát triển là `l1_prompt_token_count + 512 <= 8192`. `l1_prompt_token_count` đếm prompt L1 đã render bằng tokenizer và chat template của endpoint, gồm chỉ dẫn, metadata cần thiết, ràng buộc, ngữ cảnh bốn lớp và thân chunk. Kiểm tra lại sau khi gán vị trí chunk và sau khi thay prompt. Số từ vẫn dùng để tính độ dài tài liệu và đầu ra.
   - **Chunk đuôi.** Đuôi dưới 25% mục tiêu được gộp vào chunk trước của cùng chương nếu còn vừa mục tiêu và trần kỹ thuật. Nếu gộp vượt ngưỡng, thử chuyển khối nguyên vẹn từ cuối chunk trước sang đầu đuôi. Giữ đuôi ngắn nếu cách cân lại không vừa hoặc không còn hai chunk có nội dung.
   - **Khối vượt mục tiêu.** Một khối nguyên tử có thể đứng riêng nếu prompt vẫn vừa trần kỹ thuật. Công thức, hoặc một hàng bảng kèm tiêu đề, vượt cả trần được lưu nguyên văn dưới `pyramid/L0_sources/`. Ghi tham chiếu tương đối vào chunk tại vị trí tương ứng và thêm `deferred_source_refs` cùng cảnh báo `protected_block_exceeds_context`. Checker phải nhận diện nguồn chưa xác minh và chỉ duyệt yêu cầu bắt buộc sau khi xác minh được nội dung. Nếu riêng các thành phần bắt buộc của prompt đã vượt trần, dừng với mã `5` và ghi lỗi cấu hình.
   - **Tham chiếu nguồn.** Mỗi bảng hoặc công thức được bảo vệ có mã ổn định theo thứ tự nguồn và bản nguyên văn dưới `pyramid/L0_sources/`. `protected_source_refs` trỏ đến các bản đó, bao gồm nguồn bị hoãn. L1 có thể trả mã nguồn cần giữ để Python chép nguyên văn vào `Preserved Vault`, kể cả khi khối dài hơn ngân sách đầu ra của L1.
3. **Xây dựng `4-Layer Chunk Context Envelope` (~150–200 từ ở đầu mỗi file `L0_chunk_{NNN}.md`):**
   Mỗi file `L0_chunk_{NNN}.md` đính sẵn phần ngữ cảnh trích xuất theo quy tắc từ toàn chương. Các tác vụ L1 có thể chạy độc lập trong giới hạn đồng thời của endpoint. Khi prompt cần thu gọn, ưu tiên lược bớt mốc nội chương và câu nối, giữ vị trí, tiêu đề và yêu cầu bắt buộc.
   - **Tầng 1 — `Structural Breadcrumb & Active Sub-heading Inheritance` (Định vị phân cấp & Di truyền tiêu đề mục con):**
     - Ghi rõ đường dẫn: `Book Title > Part > Chapter Title > Active Sub-heading (###)` và vị trí `Chunk k / M của Chương`.
     - Nếu một mục con `### 2.3 ...` mở ở `chunk 1` và kéo dài sang `chunk 2`, tiêu đề `### 2.3 ...` được tự động di truyền vào `active_subheading` của `chunk 2`.
   - **Tầng 2 — `Chapter Thesis & Outline Anchor` (Mỏ neo Mục tiêu của Chương — ~40–60 từ):**
     - Trích xuất câu chủ đề mở đầu của chương (`Chapter Lead`: đoạn đầu chương nêu bài toán/bối cảnh chính) + danh sách các tiểu mục (`###`) trong chương đó. Nhờ vậy dù đang ở `chunk 4/4` (cuối chương), Subagent vẫn biết đầu chương đặt ra vấn đề gì để nhận diện đúng kết luận quan trọng.
   - **Tầng 3 — `Intra-Chapter Prior Anchors & Local Bridge` (Mỏ neo Nội chương & Cầu nối Liền trước — ~60–80 từ):**
     - Với `chunk k > 1` trong cùng chương: Kết hợp **(a) Các câu định nghĩa/giả thiết/sự kiện mốc** từ các chunk trước trong cùng chương (`chunk 1..k-1`, ví dụ câu chứa định nghĩa ký hiệu `$X$ denotes...`, định lý hoặc bước ngoặt nhân vật) + **(b) 2 câu cuối cùng sát ranh giới của `chunk k-1`** để giải quyết đại từ chỉ định (*"He"*, *"This equation"*).
   - **Tầng 4 — `Importance Extraction Lens` (Thấu kính Chọn lọc Độ quan trọng — ~30 từ):**
     - Chỉ dẫn trích xuất riêng cho chunk dựa trên thể loại sách, mật độ công thức/bảng phát hiện trong chunk (`has_math`, `has_table`) và các yêu cầu `REQ_01..K` từ `user_prompt`.
4. **Cấu trúc tệp L0.** Chỉ số chunk được ghi ít nhất bốn chữ số. Ví dụ rút gọn dưới đây dùng đúng các dòng phân cách của bộ đọc.
   ```markdown
   ---
   node_id: "L0_chunk_0004"
   chapter_id: 2
   chapter_title: "Chapter 2: Binomial Asset Pricing Model"
   chunk_index_in_chapter: 2
   total_chunks_in_chapter: 3
   active_subheading: "2.2 Multi-Period Replicating Portfolio"
   file_rel_path: "pyramid/L0_chunks/L0_chunk_0004.md"
   word_count: 3
   body_token_count: 4
   l1_prompt_token_count: 190
   content_char_count: 20
   protected_source_refs: ["pyramid/L0_sources/chapter_002_formula_004.md"]
   deferred_source_refs: []
   has_math: true
   has_table: false
   ---

   ## Chunk Context Envelope

   - **Position:** Chapter 2 (`Chunk 2/3`) | Active Section: `2.2 Multi-Period Replicating Portfolio`
   - **Chapter Thesis Anchor:** Chapter 2 constructs the discrete-time binomial option pricing model via replicating portfolios and no-arbitrage. Sections: [2.1 One-Period Model, 2.2 Multi-Period Replicating Portfolio, 2.3 Risk-Neutral Valuation].
   - **Prior Intra-Chapter Anchors (from Chunk 1/3):** Defined stock outcomes $S_1 \in \{uS_0, dS_0\}$, no-arbitrage condition $0 < d < 1+r < u$, and risk-neutral probability $\tilde{p} = \frac{(1+r)-d}{u-d}$.
   - **Immediate Boundary Bridge (End of Chunk 1/3):** "...Having established replication for a single step, we now extend the tree to $N$ discrete time steps where the portfolio is rebalanced dynamically at each node."
   - **Importance Extraction Lens:** Category=`math_technical` | Contains 4 display formulas (`$$...$$`). Must extract multi-period backward recursion formula into `Preserved Vault` and check alignment with `REQ_01` (No-Arbitrage).

   ## Main Chunk Content

   Example source text.

   ## Preserved Source References

   - `pyramid/L0_sources/chapter_002_formula_004.md`
   ```

---

### 4.5. Bước 1.5 — `ConstraintAndCheckerCompiler` (`constraint_compiler.py`)

Biên dịch toàn bộ tín hiệu thành `TaskConstitution` và khóa vào `01_TASK_CONSTITUTION.md`:

1. **Giải quyết Xung đột & Tính Ngân sách Độ dài (`compute_length_budget`):**
   - **Baseline theo Mode:**
     - `Mode 1 (QUICK_OVERVIEW)`: `[200, 450]` từ (4 mục, mỗi mục `[45, 120]` từ).
     - `Mode 2 (BOOK_STRUCTURE)`: Với $C$ chương, tổng ngân sách từ là `[clamp(C * 85, 1200, 3500), clamp(C * 180, 2000, 5000)]` từ; ngân sách mỗi chương là `[max(70, total_min // C), min(250, total_max // C)]` từ.
     - `Mode 3 (SYNTHESIZED_STRUCTURE)`: `[800, 2500]` từ (cho sách $> 30.000$ từ: `[1200, 2500]` từ; cho sách vừa $\le 30.000$ từ: `[800, 1600]` từ).
   - **Kiểm tra Override từ `user_prompt`:**
     - Quét `user_prompt` xem người dùng có chỉ định độ dài cụ thể không (ví dụ: `"around 600 words"`, `"khoảng 1000 từ"`, `"under 500 words"`).
     - Nếu có con số $W_{\text{user}}$ nằm trong giới hạn an toàn `[100, 6000]` từ: Cập nhật `[target_word_min, target_word_max] = [int(0.85 * W_user), int(1.15 * W_user)]` và ghi cảnh báo `user_prompt_length_override` vào `01_TASK_CONSTITUTION.md`.
2. **Trích xuất Yêu cầu Bắt buộc (`extract_user_requirements`):**
   - Nếu `user_prompt` khác rỗng: Tách các mệnh đề yêu cầu (qua LLM hoặc bộ tách câu chỉ thị) thành danh sách có mã định danh `[{"id": "REQ_01", "desc": "..."}, ...]`.
3. **Quyết định Lộ trình Kim tự tháp Co giãn (`plan_adaptive_pyramid`):**
   - Nếu `mode == SummaryMode.QUICK_OVERVIEW`:
     - `use_l2_chapters = False`, `use_l3_clusters = (total_l0_chunks > 6)`, `route = "L1 -> L3 -> L4"` (hoặc `"L1 -> L4"` nếu $\le 6$ chunks).
   - Nếu `mode in {BOOK_STRUCTURE, SYNTHESIZED_STRUCTURE}`:
     - `use_l2_chapters = True`.
     - `use_l3_clusters = (total_chapters > 8 and total_l0_chunks > 10)`.
     - `route = "L1 -> L2 -> L3 -> L4"` nếu `use_l3_clusters` ngược lại `"L1 -> L2 -> L4"`.

---

## 5. Prompt Templates cho Các Điểm Gọi LLM trong Phase 1

Hồ sơ phát triển dùng `Qwen/Qwen3-4B` qua một endpoint vLLM và đặt `enable_thinking=False`. Phase 1 có một request profiling logic để phân loại, rút glossary và trích yêu cầu. Giới hạn thử nghiệm là 2.048 token cho prompt và 512 token đầu ra. Khi cần rút gọn, chia đều ngân sách còn lại cho ba đoạn mẫu và giữ nguyên prompt người dùng. Nếu riêng chỉ dẫn và prompt người dùng vượt ngân sách profiling, dùng trình biên dịch theo quy tắc và ghi `profiling_prompt_over_budget`. Cho phép thử lại một lần khi timeout hoặc lỗi tạm thời, sau đó trả mã `5`. Chế độ offline chỉ chạy theo quy tắc. [Model card Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)

### 5.1. Prompt 1: `Category, Glossary Seed & User Requirement Analyzer`

```markdown
You are the Phase-1 Profiling & Constraint Agent for a book summarization system.
Analyze the following 3 short book excerpts and the optional user prompt.

[EXCERPTS]
{excerpts_text}

[USER PROMPT]
{user_prompt_or_none}

Output strictly in the following Markdown format:

## Category
{political | general_fiction | math_technical}

## Tone Profile
{formal_objective | narrative_engaging | technical_precise}

## Initial Glossary Seed
- **Term or Symbol 1**: One-line canonical definition or role in the book.
- **Term or Symbol 2**: One-line canonical definition or role in the book.

## Extracted User Requirements
- REQ_01: Explicit requirement extracted from user prompt (or NONE if no user prompt).
```

## 6. Tiêu chí nghiệm thu Phase 1 (`test/test_phase1_process.py`)

Các ca sau kiểm tra dữ liệu bàn giao của `Process`. Đánh giá chất lượng tóm tắt toàn tuyến được mô tả trong kế hoạch thực hiện.

| Test Case                                  | Đầu vào                                                                                            | Kỳ vọng Kết quả Nghiệm thu                                                                                                                                                                                                                                  |
| :----------------------------------------- | :---------------------------------------------------------------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **TC_01 (Political Medium & Book)** | `medium_communist_manifesto` và `book_representative_government` (`.md`, `.txt`, `.pdf`) | `early_status_code = None`, đúng thể loại và thứ tự. Manifesto có 5 mục, Mill có Preface và 18 chương. Tạo đủ `00..03` và `pyramid/L0_chunks/`, mọi prompt L1 nằm trong trần. |
| **TC_02 (Fiction Medium & Book)**    | `medium_jekyll_and_hyde` & `book_treasure_island`                                                 | - Nhận diện `category = general_fiction`, tách đúng `10` chương (Jekyll) và `34` chương (Treasure Island)- Không có chương rỗng ở các dòng `Part One..Six`.                                                                            |
| **TC_03 (Math Medium & Book)** | `medium_matrix_calculus` và `book_financial_derivatives` | Nhận diện `math_technical` và bật `must_preserve_formulas`. Công thức giữ nguyên khối. Bảng phải chia giữ đủ hàng theo thứ tự và lặp tiêu đề. Tham chiếu tới khối quá trần trỏ đúng nguồn. |
| **TC_04 (Constraint Precedence)**    | `mode = 1` + `user_prompt = "Summarize in around 900 words focusing on no-arbitrage condition"`   | - `01_TASK_CONSTITUTION.md` ghi nhận override độ dài `[765, 1035]` từ và sinh `REQ_01` về `no-arbitrage condition`.                                                                                                                               |
| **TC_05 (Edge Cases & Error Codes)** | File rỗng/rác (`< 150` từ), file vượt ngưỡng (`> 120.000` từ), file hỏng/sai đuôi      | - Trả chính xác `StatusCode(0)`, `StatusCode(1)`, và `StatusCode(4)`.                                                                                                                                                                                  |
| **TC_06 (OCR Route)** | `scanned_math_excerpt/source.pdf` với adapter fixture hoặc OCR thật | Hai ca ghi rõ nguồn. Engine thật so với bản sạch về thứ tự đọc, đề mục và công thức. Backend lỗi trả `4`. |
| **TC_07 (Token Budget)** | Văn xuôi có đuôi ngắn, tài liệu nhiều LaTeX, bảng quá khổ và khối công thức quá trần | Đếm prompt đã render, chừa token đầu ra, giữ thứ tự nguồn qua lần gộp lại và ghi đúng tham chiếu khi cần. |
