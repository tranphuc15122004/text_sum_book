# Thiết kế Cơ chế Bộ nhớ Tĩnh (Static Markdown Memory) cho Hệ thống Multi-Agent

- **Ngày tạo:** 19/11/2026
- **Phiên bản:** v1.1 (Tích hợp tinh hoa từ các Public Agent Skills: `j-space`, `planning-with-files`, `memory-bank`)
- **Tài liệu liên quan:**
  - [PRD v1.0 (`doc/product_ana/19_11_26.md`)](../product_ana/19_11_26.md)
  - [Workflow 3 Phase (`doc/System_desigh/multi_agent_workflow_19_11_26.md`)](./multi_agent_workflow_19_11_26.md)
- **Mục tiêu:** Thiết kế cơ chế **Bộ nhớ Tĩnh dựa trên File Markdown (`Static Markdown Memory`)** lưu trữ toàn bộ quá trình tóm tắt theo Kim tự tháp (`L0 → L1 → L2 → L3 → L4`), kết hợp các quy chuẩn đã được kiểm chứng từ các bộ public agent skills nổi tiếng để tối ưu cho model nhỏ (**Qwen3-4B / 8B**) trên GPU **Tesla T4 (16GB VRAM)**.

---

## 1. Học hỏi từ các Public Agent Skills & Áp dụng vào Hệ thống

Qua phân tích các public agent skills phổ biến về quản lý bộ nhớ và điều phối tác vụ dài hạn bằng file Markdown, chúng ta chắt lọc và tích hợp **3 mô hình cốt lõi** vào kiến trúc:

| Public Skill / Paradigm | Cơ chế cốt lõi của Skill | Cách chúng ta học hỏi & tích hợp vào Hệ thống Tóm tắt Sách |
| :--- | :--- | :--- |
| **1. `j-space`**<br>*(Workspace Capacity, Broadcast Hub & Seam Ledger — có sẵn trong `.gemini/config/skills/j-space`)* | - **5-Section Compact Ledger (`Goal`, `Core`, `Verified`, `Open`, `Next`)** đọc lại tại mỗi điểm chuyển bước (*Seam*).<br>- **Broadcast Hub (`Write Once, Read Many`):** Viết định nghĩa cốt lõi 1 lần vào Hub để mọi bước sau đọc chung, không tự suy diễn bản sao riêng.<br>- **Fold a Sub-Task:** Gộp kết quả một nhánh con thành **1 dòng Ledger duy nhất** (`✓NN ... closes: ?MM`).<br>- **3 Registers (`Inner`, `Ledger`, `Outer`) + `ship` Audit:** Tách biệt ký hiệu nội bộ với văn bản xuất ra ngoài; kiểm tra rò rỉ trước khi xuất. | - Thiết kế `00_ACTIVE_LEDGER.md` theo đúng khung 5 mục siêu gọn (`Goal`, `Core`, `Verified ✓NN`, `Open ?NN`, `Next`) để Orchestrator đọc ở mọi *Seam* mà tốn `< 250` tokens.<br>- Khi Checker mở một lỗi (`?01`), Refiner sửa xong phải đóng lỗi đó bằng một dòng `✓15 (by: checker_iter_2, closes: ?01)`.<br>- Dùng `02_DOMAIN_GLOSSARY_AND_ARC.md` làm **Broadcast Hub** chung cho 40+ subagents.<br>- Tích hợp bước **`ship` Register Audit** ở cuối Phase `Finish` để quét sạch thẻ nội bộ trước khi trả về. |
| **2. `planning-with-files`**<br>*(Manus-style 3-File Pattern: `task_plan.md`, `findings.md`, `progress.md`)* | - **Read-Before-Decide (Attention Recitation):** Luôn nạp lại mục tiêu/ràng buộc vào **cuối prompt** (vùng recency attention) trước mỗi quyết định lớn để chống trôi mục tiêu (*goal drift*).<br>- **2-Action Flush Rule:** Không tích tụ dữ liệu thô trong lịch sử hội thoại; sau mỗi bước xử lý phải ghi ngay ra file trên đĩa.<br>- **3-Strike Error Protocol:** Ghi lại lịch sử lỗi vào `progress.md`; nếu 1 cách sửa thất bại 3 lần liên tiếp thì cấm lặp lại cách cũ, buộc phải đổi chiến lược hoặc dừng có kiểm soát. | - **Recency Hook cho Qwen3-4B/8B:** Tự động chèn lát cắt ràng buộc từ file bộ nhớ vào *cuối* mỗi prompt của Subagent.<br>- **Immediate Pyramid Flush:** Mỗi Subagent xử lý xong 1 chunk/chương phải ghi ngay ra `pyramid/L1..L4` và giải phóng context.<br>- **3-Strike Provenance Escalation:** Nếu Refiner sửa 1 mục thất bại: *Strike 1* đọc `L2 Summary` → *Strike 2* leo xuống đọc `L2/L1 Preserved Vault` → *Strike 3* xuống `L0` hoặc dừng và gắn cờ cảnh báo `Status 3`. |
| **3. `memory-bank`**<br>*(Cline / Roo Code Memory Bank Architecture)* | - Phân tách rõ **Tài liệu Nền tảng Bất biến (Stable Foundation Files)** và **Tài liệu Trạng thái Động (Live State Files)** trong thư mục bộ nhớ chuẩn hóa (SSOT - Single Source of Truth). | - Chia thư mục `jobs/{job_id}/` thành **Tầng Hiến pháp Tĩnh** (`01_TASK_CONSTITUTION.md` — bất biến sau Phase `Process`), **Tầng Tri thức Miền** (`02_DOMAIN_GLOSSARY_AND_ARC.md`), **Tầng Điều phối Động** (`00_ACTIVE_LEDGER.md`, `03_PROGRESS_AND_STRIKES.md`) và **Kho Kim tự tháp (`pyramid/L0..L4`)**. |

---

## 2. Kiến trúc Tổ chức Bộ nhớ Tĩnh (`jobs/{job_id}/`)

Process ghi nguồn chương sạch vào `pyramid/L2_chapters/` ở cả v1 và v2. Handoff v2 bổ sung manifest và kế hoạch Process. Summary ghi kế hoạch thực thi khi tạo bản nháp. Sơ đồ dưới đây mô tả bố cục dự kiến cho cả ba phase, gồm cả các artifact của Checker và Finish. [Hợp đồng handoff v2](./adaptive_pyramid_design.md#4-hợp-đồng-bàn-giao)

Kết hợp 3 mô hình trên, mỗi tiến trình tóm tắt (`job_id`) được quản lý bởi một không gian bộ nhớ tĩnh gồm **4 File Điều phối Gốc (Memory Bank Core)** và **Kho Kim tự tháp 5 Tầng (`pyramid/L0..L4`)**:

```text
jobs/{job_id}/
├── 00_ACTIVE_LEDGER.md            # [Live - J-Space Ledger] Goal, Core, Verified (✓NN), Open (?NN), Next + Bảng chỉ mục L0..L4
├── 01_TASK_CONSTITUTION.md        # [Static - Memory Bank] Ràng buộc đã lượng hóa & Rubric của Checker (Khóa cứng sau Phase Process)
├── 02_DOMAIN_GLOSSARY_AND_ARC.md  # [Broadcast Hub - J-Space] Bảng ký hiệu toán, thuật ngữ, nhân vật & mạch câu chuyện xuyên suốt
├── 03_PROGRESS_AND_STRIKES.md     # [Audit Log - Planning-with-Files] Nhật ký thực thi, lỗi Checker & bộ đếm 3-Strike
└── pyramid/                       # [2-Action Disk Flush] Toàn bộ các phiên bản tóm tắt thu nhỏ dần kèm Preserved Vault
    ├── L0_chunks/                 # Process: chunk sạch theo ngân sách token, có content_char_count
    │   ├── L0_chunk_0001.md
    │   └── ...
    ├── L0_sources/                # Process: công thức và bảng nguồn
    ├── L2_chapters/               # Process: văn bản nguồn theo chương
    ├── chapter_manifest.json      # Process v2
    ├── pyramid_plan.json          # Process v2
    ├── execution_plan.json        # Summary v2
    ├── reductions/                # Summary v2: các lượt gộp trung gian
    ├── L1_chunk_summaries/        # Tầng 1: Tóm tắt cấp chunk (~200-250 từ) + Preserved Vault (Công thức/Bảng/Trích dẫn)
    │   ├── L1_chunk_001.md
    │   └── ...
    ├── L2_chapter_summaries/      # Tầng 2: Tóm tắt cấp Chương (~250-400 từ) + Preserved Vault cấp chương
    │   ├── L2_chap_01.md
    │   └── ...
    ├── L3_cluster_summaries/      # Tầng 3: Tóm tắt Cụm chương (~400-600 từ, nối mạch 4-6 chương liên tiếp)
    │   ├── L3_cluster_01.md
    │   └── ...
    ├── L4_drafts/                 # Tầng 4: Các phiên bản nháp tổng hợp theo Mode 1/2/3 qua từng vòng Checker
    │   ├── L4_draft_v1.md
    │   ├── L4_draft_v2.md
    │   └── ...
    └── FINAL_SUMMARY.md           # Bản xuất xưởng cuối cùng sau khi qua bước `ship` Register Audit ở Phase Finish
```

---

## 3. Đặc tả Chi tiết 4 File Memory Bank & Chuẩn Nút Kim tự tháp

### 3.1. `00_ACTIVE_LEDGER.md` (Theo chuẩn J-Space 5-Section Seam Ledger)
Được giữ cực kỳ cô đọng để đọc lại tại mọi **Seam** (điểm chuyển giao giữa các bước hoặc giữa các Orchestrator). Mọi nhiệm vụ con sau khi hoàn thành đều được **Fold (gộp gọn)** thành 1 dòng `✓NN`, và mọi lỗi Checker phát hiện đều được mở thành `?NN`:

```markdown
---
job_id: "job_20261119_001"
current_phase: "SUMMARY"
current_seam: "SEAM_CHECKER_ITER_1"
active_draft: "pyramid/L4_drafts/L4_draft_v1.md"
stall_counter: 0
status_code: null
---

# ACTIVE WORKSPACE LEDGER (J-SPACE PROTOCOL)

## 1. Goal (Một câu định nghĩa trạng thái Hoàn thành)
Tóm tắt sách `math_technical` (226 trang, 23 chương) theo `Mode 2 (Book Structure)`, độ dài `[2200, 4000]` từ, bảo toàn toàn bộ công thức định giá quyền chọn và điều kiện No-Arbitrage theo `user_prompt`.

## 2. Core (Broadcast Hub — Tối đa 2 trọng tâm sống trên sân khấu ở mỗi pha)
- `CORE_1 [Mode & Fidelity]`: Bám sát đủ 23 chương từ `L2_chap_01..23`, tuyệt đối không làm rơi công thức trong `Preserved Vault`.
- `CORE_2 [User Prompt Focus]`: Làm nổi bật điều kiện không kinh doanh chênh lệch giá (No-Arbitrage) và độ đo trung hòa rủi ro $\widetilde{\mathbb{P}}$.

## 3. Verified (Append-only — Đánh số `✓NN`, ghi rõ cơ chế kiểm chứng & câu hỏi đã đóng)
- `✓01`: Khởi tạo 48 file `L0_chunks` và khóa `01_TASK_CONSTITUTION.md` (by: `process_cleaner_v1`)
- `✓02`: Hoàn tất 48/48 file `L1_chunk_summaries` và trích xuất 64 công thức vào Vault (by: `l1_swarm_validator`)
- `✓03`: Hợp nhất 23/23 file `L2_chapter_summaries` & cập nhật `02_DOMAIN_GLOSSARY_AND_ARC.md` (by: `l2_swarm_validator`)
- `✓04`: Sinh bản nháp đỉnh tháp `L4_draft_v1.md` dài 2,640 từ (by: `l4_synthesizer`)

## 4. Open (Các vấn đề/lỗi chưa đóng — Đánh số `?NN`, ghi rõ điều kiện để đóng)
- `?01 [sec_chap_02]`: Thiếu công thức điều kiện No-Arbitrage $0 < d < 1+r < u$ và công thức $\tilde{p}$ (settled-by: truy xuất `L2_chap_02.md#Preserved-Vault` -> chèn công thức -> Checker pass `REQ_01`).
- `?02 [sec_chap_07]`: Phần giải thích Bổ đề Itô hơi ngắn (75/110 từ tối thiểu mỗi chương) (settled-by: truy xuất `L2_chap_07.md#Summary` -> mở rộng lên >= 110 từ).

## 5. Next (Hành động đơn lẻ tiếp theo — Không bao giờ để trống)
Chạy `TargetedRefinerAgent` trên `sec_chap_02` (kèm `L2_chap_02.md`) và `sec_chap_07` (kèm `L2_chap_07.md`) để xuất `L4_draft_v2.md`.

## 6. Bidirectional Pyramid Index (Bảng Ánh xạ Truy vết 2 Chiều)
| L4 Section ID | Tầng Cụm (`L3`) | Tầng Chương (`L2`) | Tầng Chunk (`L1`) | Nguồn Đáy (`L0`) | Trạng thái |
| :--- | :--- | :--- | :--- | :--- | :---: |
| `sec_chap_01` | `L3_cluster_01` | `L2_chap_01.md` | `L1_chunk_001..002` | `L0_chunk_001..002` | `✓ PASS` |
| `sec_chap_02` | `L3_cluster_01` | `L2_chap_02.md` | `L1_chunk_003..005` | `L0_chunk_003..005` | `?01 OPEN` |
| `sec_chap_07` | `L3_cluster_02` | `L2_chap_07.md` | `L1_chunk_015..017` | `L0_chunk_015..017` | `?02 OPEN` |
```

---

### 3.2. `01_TASK_CONSTITUTION.md` (Tầng Hiến pháp Tĩnh — Theo chuẩn Memory Bank)
Được biên dịch bởi Phase `Process` từ tín hiệu người dùng và **khóa bất biến (`read-only`)**. Nhờ cơ chế **Read-Before-Decide (Attention Recitation)** của `planning-with-files`, lát cắt ràng buộc của file này luôn được đính vào **cuối prompt** của Subagent/Checker để model nhỏ không bao giờ quên luật:

```markdown
---
immutable: true
mode: 2
category: "math_technical"
tone_profile: "technical_precise"
target_word_min: 2200
target_word_max: 4000
per_section_word_min: 90
per_section_word_max: 175
must_preserve_formulas: true
max_strikes_per_issue: 3
---

# TASK CONSTITUTION & CHECKER RUBRIC

## 1. Quantified Length & Structure Constraints
- **Tổng độ dài bắt buộc:** `2,200 – 4,000` từ.
- **Độ dài mỗi mục chương:** `90 – 175` từ.
- **Đề mục bắt buộc:** Đủ 23 chương (`sec_chap_01` .. `sec_chap_23`) + `sec_intro` + `sec_conclusion`.

## 2. User Prompt Must-Cover Checklist
- `REQ_01`: Nêu rõ điều kiện No-Arbitrage trong cả mô hình rời rạc lẫn liên tục.
- `REQ_02`: Trích dẫn chính xác công thức định giá quyền chọn nhị thức và phương trình Black-Scholes PDE.

## 3. Typography & Formatting Rules (Cho Phase Finish)
- `*In nghiêng*`: Chỉ dùng cho **1–2 luận điểm/định lý/đại ý cốt lõi nhất** mỗi mục (`5–8%` tổng số từ).
- `**In đậm**`: Dùng cho nhãn cấu trúc đầu dòng bullet và tên định lý/khái niệm chính.
- LaTeX: Inline dùng `$...$`, block dùng `$$...$$`, bảng biểu giữ pipe-table Markdown nếu `<= 6` cột và mang số liệu đối chiếu cốt lõi.
```

---

### 3.3. `02_DOMAIN_GLOSSARY_AND_ARC.md` (Broadcast Hub — Theo chuẩn `J-Space Broadcast` & Chống Race Condition)
Áp dụng nguyên lý **"Write Once, Read Many"** từ `j-space/modules/broadcast.md`: thay vì để 48 subagent tự dịch hoặc tự quy ước tên nhân vật, thuật ngữ chính trị hay ký hiệu toán học (dẫn tới sự thiếu nhất quán giữa chương 1 và chương 20), hệ thống duy trì **1 Hub duy nhất**:
- Mỗi mục trong Hub tuân thủ quy tắc **3-Step Load** của `j-space`: *(1) Tên ký hiệu/khái niệm, (2) Định nghĩa/vai trò cốt lõi trong 1 dòng, (3) Quy ước sử dụng thống nhất*.
- **Cơ chế chống xung đột ghi khi chạy song song (`Read-Only Swarm + Seam Aggregator`):**
  - Khi đàn subagent ở tầng `L1` chạy song song, chúng chỉ được phép **ĐỌC (`read-only`)** `02_DOMAIN_GLOSSARY_AND_ARC.md` và ghi thuật ngữ/nhân vật mới phát hiện vào mục `## 4. New Glossary Candidates` của từng file `L1_chunk_{i}.md`.
  - Tại điểm chuyển bước (*Seam* `L1 → L2`), chỉ **1 tiến trình hợp nhất duy nhất (Seam Aggregator)** gom các thuật ngữ mới và cập nhật tập trung vào `02_DOMAIN_GLOSSARY_AND_ARC.md`.

---

### 3.4. `03_PROGRESS_AND_STRIKES.md` (Nhật ký Thực thi & Giao thức `3-Strike` từ `planning-with-files`)
Để ngăn chặn việc model nhỏ lặp đi lặp lại cùng một cách sửa lỗi thất bại, mọi lần `SummaryCheckerAgent` bắt lỗi và `TargetedRefinerAgent` sửa lỗi đều được ghi nhận kèm **Bộ đếm Strike (`Strike 1 -> Strike 2 -> Strike 3`)**:

```markdown
# EXECUTION PROGRESS & 3-STRIKE ERROR LOG

## Issue `?01` (`sec_chap_02` — Thiếu công thức No-Arbitrage & $\tilde{p}$)
- **Strike 1 (Seam 14):**
  - *Action:* Yêu cầu `RefinerAgent` viết lại `sec_chap_02` chỉ dựa trên `L2_chap_02.md#Condensed-Summary`.
  - *Result:* `FAIL` — Bản tóm tắt văn xuôi ở `L2` không chứa biểu thức tường minh của $\tilde{p}$, model tự bịa công thức sai dấu.
  - *Next Escalation Rule:* Cấm dùng lại prompt chỉ có `Condensed Summary`. Phải nạp mục `## 2. Preserved Vault` của `L2_chap_02.md`.
- **Strike 2 (Seam 15):**
  - *Action:* Nạp `L2_chap_02.md#Preserved-Vault` (chứa `[FORMULA_02_A]` và `[FORMULA_02_B]`) vào `RefinerAgent`.
  - *Result:* `PASS` — Đã chèn chính xác cả 2 công thức và đạt 135 từ. Đóng `?01` bằng checkpoint `✓05 (closes: ?01)`.
```

---

### 3.5. Chuẩn File Nút Kim tự tháp (`pyramid/L1_..` & `pyramid/L2_..`)
Mỗi file tóm tắt thành phần trong `pyramid/` được thiết kế theo mô hình **Folded Summary + Preserved Vault**:
1. **YAML Frontmatter:** Lưu `node_id`, `level`, `parent_id`, `child_ids`, `source_l0_ids`, `word_count`, `status`.
2. **`## 1. Condensed Narrative Summary`:** Bản tóm tắt đã thu nhỏ để đẩy lên tầng cao hơn của kim tự tháp.
3. **`## 2. Preserved Vault (Formulas / Tables / Key Quotes / Facts)`:** Kho lưu trữ tĩnh các dữ kiện chi tiết chưa bị nén mất — phục vụ truy xuất ngược ở **Strike 1 / Strike 2** mà không cần đọc lại văn bản gốc `L0`.
4. **`## 3. Importance Candidates`:** Lưu sẵn 1–2 mệnh đề đắt giá nhất (*Core Takeaway* cho `*in nghiêng*`) và các thuật ngữ chính (**Key Terms** cho `**in đậm**`) để Phase `Finish` thừa kế trực tiếp.

---

## 4. 5 Giao thức Vận hành Bộ nhớ Tĩnh (Operational Protocols)

Sự kết hợp giữa `j-space`, `planning-with-files` và `memory-bank` tạo thành **5 quy tắc vận hành tự động** được cài đặt cứng trong Orchestrator (Python Controller, tương tự `jspace.py`):

```mermaid
flowchart TD
    START["Bắt đầu 1 Seam mới\n(Chuyển bước hoặc chuyển Phase)"] --> P1["Protocol 1: Seam Refresh & Attention Recitation\n(Đọc 00_ACTIVE_LEDGER.md + Chèn lát cắt 01_TASK_CONSTITUTION.md vào cuối Prompt)"]
    P1 --> P2["Protocol 2: Subagent Execution & 2-Action Disk Flush\n(Subagent xử lý xong ghi ngay ra pyramid/L1..L4, không giữ trong RAM)"]
    P2 --> P3["Protocol 3: Sub-Task Folding\n(Thu gọn toàn bộ quá trình của Subagent thành 1 dòng ✓NN trong 00_ACTIVE_LEDGER.md)"]
    P3 --> CHK{"Đang ở bước\nChecker & Refiner?"}
    CHK -- "Phát hiện lỗi (?NN)" --> P4["Protocol 4: 3-Strike Provenance Escalation\n(Strike 1: L2 Summary + Vault -> Strike 2: L1 Vault -> Strike 3: L0 Excerpt / Stop với Status 3)"]
    P4 --> P1
    CHK -- "Đạt tất cả (?NN = rỗng)" --> P5["Protocol 5: J-Space 'ship' Register Audit (Phase Finish)\n(Quét sạch thẻ nội bộ, kiểm tra Bold/Italic/LaTeX/WordCount -> Xuất FINAL_SUMMARY.md)"]
```

### Chi tiết 5 Protocol trong Code Điều phối:
1. **Protocol 1 — `Seam Refresh & Attention Recitation` (Chống quên ràng buộc trên Model nhỏ):**
   - Trước mỗi lần gọi Subagent, Controller đọc `00_ACTIVE_LEDGER.md` và đính kèm khối `[ACTIVE CONSTRAINTS RECITATION]` (chỉ ~100 từ lấy từ `01_TASK_CONSTITUTION.md`) vào **ngay dòng cuối cùng của prompt**. Theo nghiên cứu của `planning-with-files`, đặt ràng buộc ở vùng recency (cuối prompt) giúp model 4B/8B tuân thủ định dạng và ngân sách từ cao gấp nhiều lần so với chỉ đặt ở system prompt đầu tiên.
2. **Protocol 2 — `2-Action Disk Flush` (Giải phóng Context tức thì):**
   - Ngay khi một Subagent trả kết quả tóm tắt chunk/chương, Controller ghi thẳng xuống `pyramid/L1..L3` bằng thao tác atomic file write và xóa hoàn toàn nội dung thô khỏi bộ nhớ hội thoại.
3. **Protocol 3 — `Sub-Task Folding` (Giữ Ledger luôn dưới 25 dòng):**
   - Dù hệ thống chạy qua 48 chunks ở `L1` và 23 chương ở `L2`, `00_ACTIVE_LEDGER.md` không bao giờ bị phình to vì mỗi cụm hoàn thành được **Fold (gập lại)** thành 1 dòng checkpoint `✓NN` duy nhất kèm con trỏ tới thư mục `pyramid/`.
4. **Protocol 4 — `3-Strike Provenance Escalation & Stall Detector` (Leo thang truy xuất ngược có điểm dừng):**
   - Khi sửa một lỗi `?NN` trên bản nháp `L4`:
     - **Strike 1:** Truy xuất `L2_chap_xx.md` (`Condensed Summary` + `Preserved Vault`, ~350 từ).
     - **Strike 2 (Nếu Strike 1 vẫn thiếu chi tiết):** Leo xuống 1 tầng theo `child_ids`, đọc `L1_chunk_yyy.md` (`Preserved Vault`, ~250 từ) và đổi chiến lược prompt.
     - **Strike 3 (Nếu Strike 2 vẫn lỗi):** Đọc đoạn văn gốc trong `L0_chunk_yyy.md` hoặc kích hoạt bộ ngắt **Stall Detector (`STALL_RUN = 3` từ `jspace.py`)**: giữ phiên bản có điểm cao nhất (`best_draft_so_far`), ghi nhận cảnh báo và chuyển sang Phase `Finish` với mã trạng thái **`3` (Thành công kèm cảnh báo)** thay vì treo vòng lặp vô hạn.
5. **Protocol 5 — `ship` Register Audit (Kiểm tra rò rỉ trước khi bàn giao ở Phase `Finish`):**
   - Học trực tiếp từ lệnh `jspace.py ship FILE`: Trước khi đóng gói `FINAL_SUMMARY.md` trả về API, một hàm kiểm tra định sẵn (Deterministic Gatekeeper) quét toàn văn bản:
     - Đảm bảo **0% ký hiệu nội bộ** của Ledger/Pyramid (`✓01`, `?02`, `<!-- source: L2_... -->`, `[FORMULA_02_A]`, ký hiệu tốc ký `⇒`, `∴`) còn sót lại trong văn bản người dùng đọc (`Outer Register`).
     - Kiểm tra mật độ `*in nghiêng*` / `**in đậm**`, sự cân bằng cặp dấu `$` / `$$` và ngưỡng độ dài cuối cùng.
