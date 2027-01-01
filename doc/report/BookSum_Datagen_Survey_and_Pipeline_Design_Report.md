# Báo Cáo Khảo Sát Dữ Liệu Bàn Giao & Nghiên Cứu Thiết Kế `datagen/` cho BookSum

**Tổng hợp độc lập toàn bộ luồng công việc nghiên cứu dữ liệu huấn luyện trong `datagen/docs/`: Yêu cầu bài toán → Phân tích sâu dữ liệu bàn giao (`Vi-Legal-Harness`) → Nghiên cứu chuyên sâu `Long-Context & Multi-Turn` → Đề xuất kiến trúc `datagen/`**

- **Ngày lập báo cáo:** `2026-12-31` *(Bản `v4.0` — tập trung hoàn toàn vào `datagen/docs/`, **không lặp lại** báo cáo đánh giá hệ thống inference)*
- **Phạm vi tài liệu nguồn:**
  - [Quản lý Task Sách.pdf](file:///home/tuantb/textsum_book/datagen/docs/Qu%E1%BA%A3n%20l%C3%BD%20Task%20S%C3%A1ch.pdf) (`16` tr.) — đặc tả yêu cầu 4 mode, mục tiêu cạnh tranh DeepSeek & đặt đề bài nghiên cứu dữ liệu
  - [Khảo sát dữ liệu.pdf](file:///home/tuantb/textsum_book/datagen/docs/Kh%E1%BA%A3o%20s%C3%A1t%20d%E1%BB%AF%20li%E1%BB%87u.pdf) (`67` tr.) — quét toàn phần `28.900` dòng (`~8,1 GB`) dữ liệu `Vi-Legal-Harness`, giải phẫu 16 tool/4 trace & khảo sát `92` sách
  - [Dữ Liệu Long-Context Multi-Turn.docx](file:///home/tuantb/textsum_book/datagen/docs/D%E1%BB%AF%20Li%E1%BB%87u%20Long-Context%20Multi-Turn.docx) (`188` đoạn, `5` bảng, `109` trích dẫn) — nghiên cứu thiết kế & công thức dữ liệu `32K–128K+` + đa lượt cho `Qwen3-8B` tiếng Việt
- *Báo cáo đồng hành (tách biệt phạm vi):* kết quả đánh giá thực nghiệm hệ thống `BookSum v3.7 → v4.3-B` xem tại [BookSum_v3.7_to_v4.3_Evolution_and_Insights_Report.pdf](file:///home/tuantb/textsum_book/doc/report/BookSum_v3.7_to_v4.3_Evolution_and_Insights_Report.pdf).

---

## Tóm Tắt Điều Hành: Bản Đồ Báo Cáo Trong 1 Phút

Báo cáo này đóng gói toàn bộ kết quả của nhánh **Khảo sát dữ liệu bàn giao & Nghiên cứu thiết kế `datagen/`** thành một tài liệu mạch lạc 8 trang, đi đúng theo mạch **từ đề bài → dữ liệu tham khảo → nghiên cứu rộng → thiết kế triển khai**:

| Chặng | Nội dung chính | Kết luận cốt lõi (1 dòng) | Trang |
|---|---|---|---|
| **Phần 1. Yêu cầu task** | Bài toán BookSum & 5 trục nghiên cứu `datagen/` | Tóm tắt sách Việt `300–500` tr. (`4` mode + đa lượt) bằng model `~8B` cạnh tranh DeepSeek — đòi hỏi nâng năng lực lõi qua dữ liệu. | Tr. 2 |
| **Phần 2. Dữ liệu bàn giao** | Khảo sát & giải phẫu sâu `Vi-Legal-Harness` | Quét `28.900` mẫu (`~8,1 GB`): **không trộn thô**, nhưng rút ra trọn bộ bài học tránh lỗi đóng gói, prompt phình `~104K` & cấu trúc tool. | Tr. 3–4 |
| **Phần 3. Nghiên cứu sâu** | Công thức `Long-Context + Multi-Turn` (`2024–2026`) | So sánh `8` pipeline, `5` cơ chế đa lượt, tách **3 bước `SFT→PO→RL`**, cổng lọc `4` tầng, tối ưu `Prefix Cache` & ngân sách API. | Tr. 5–6 |
| **Phần 4. Thiết kế `datagen/`** | Kiến trúc áp dụng, `ViBookEval` & lộ trình 5 bước | Đề xuất **`Scaffolded Rollout` + 6 tool**, nối 4 tầng tự động, bộ chuẩn **`ViBookEval` (`100` sách)** & danh sách việc cần chốt trước khi code. | Tr. 7 |
| **Phụ lục kỹ thuật** | Thư mục code, checklist & số liệu gốc | Đầy đủ thông số `probe_sft_harness_v2` và lưu ý kiểm toán `109` trích dẫn `.docx`. | Tr. 8 |

### 4 Con số khóa của nhánh `datagen/`

| Hạng mục | Con số | Ý nghĩa |
|---|---:|---|
| **Dữ liệu bàn giao đã khảo sát** | **`28.900` dòng (`~8,1 GB`)** | Quét sạch `100%` (`0` lỗi JSON/UTF-8); đã đủ cơ sở **đóng pha thăm dò** |
| **Corpus sách đã phân tích (`p65`)** | **`92` cuốn (`4,18M` token)** | TB **`~45,5K` token/cuốn** (`Qwen3.5-4B`) — vượt xa `max_seq_len = 16.384` cũ |
| **Công thức mục tiêu (`Qwen3-8B`)** | **`25K` SFT · `8K` PO · `12K` RL** | Tách 3 kho dữ liệu cho 3 pha học, giữ `50%` ngắn/vừa bảo toàn tác vụ gốc |
| **Ngân sách API ước tính** *(theo `.docx`)* | **`$36,36` / `$126,62`** | Thử `300` sách (`$0,121`/cuốn) · SX `600` sách (`$0,211`/cuốn, **−89,0%** nhờ cache) |

---

## Phần 1. Yêu Cầu Của Task & Đặt Đề Bài Nghiên Cứu `datagen/`

Theo [Quản lý Task Sách.pdf](file:///home/tuantb/textsum_book/datagen/docs/Qu%E1%BA%A3n%20l%C3%BD%20Task%20S%C3%A1ch.pdf), bài toán sản phẩm là xây dựng **dịch vụ REST API và mô hình lõi tự host (~8B)** để tổng hợp, tóm tắt **sách tiếng Việt dài** cho Trợ lý ảo — và trong giai đoạn hiện tại mở rộng nghiên cứu sang **hội thoại nhiều lượt tương tác bám sách**.

### 1.1. Đầu vào, quy mô thực tế & 4 chế độ đầu ra bắt buộc

- **Đầu vào & độ dài:** sách đơn lẻ hoặc bộ sách (`.txt`, `.md`, `.pdf` text lẫn scan/OCR). Mục tiêu điển hình `300–500` trang, nhưng dữ liệu thật trải từ **`~410–552` token tới `>214K` token** (nhiều sách không chia chương rõ ràng).
- **Phân tầng nghiệm thu:** **`SAFE`** (mức chuẩn, bắt buộc đạt đủ 4 chế độ) và **`CONTROVERSIAL`** (chủ đề chính trị/lịch sử/tôn giáo nhạy cảm: chống từ chối nhầm và giữ giọng trung lập *"Tác giả cho rằng..."*).

| Chế độ | Mục tiêu & thời gian đọc | Xử lý Fiction vs Non-fiction | Ràng buộc cốt lõi |
|---|---|---|---|
| **Mode 1: `intro`** | Quyết định nên đọc trong `~30s` (`150–280` từ) | *Non-fiction:* vấn đề & giá trị. *Fiction:* nhân vật, bối cảnh, mở đầu kịch tính. | Tự nhận diện thể loại; **Zero-Spoiler** với Fiction; định vị *Dành cho ai / Không dành cho ai*. |
| **Mode 2: `sequential`** | Nắm `~90%` tinh hoa trong `10–15` phút (`1.500–2.800` từ) | *Non-fiction:* tư duy, mô hình từng chương. *Fiction:* diễn biến, tâm lý, gồm cả kết. | Giữ mạch đầu→cuối; loại nhiễu mục lục, quảng cáo, bản quyền, lời cảm ơn. |
| **Mode 3: `aspect`** | Tra cứu sâu theo chủ đề (`Auto` 4–6 trụ cột / `Custom`) | Gom ý cùng chủ đề rải ở nhiều chương về 1 mục; hỗ trợ cả sách phẳng. | Bắt buộc **liên kết chéo chương** kèm trích dẫn nguồn (`[Chương X]`). |
| **Mode 4: `query`** | Trả lời câu hỏi mục tiêu, lọc `80–90%` nhiễu | Câu hỏi 1 chương, xuyên nhiều chương & câu ngoài sách. | **Zero Hallucination** kèm trích dẫn; thiếu dữ kiện phải **từ chối trung thực** (`INSUFFICIENT_EVIDENCE`). |

*(Điểm lệch tài liệu yêu cầu cần ghi nhận: PRD `v1.0` vs `v3.0` còn khác nhau ở `6` chỗ nhỏ như giới hạn `120.000` từ vs `>214K` token, độ dài `Mode 1/2`, và tag độc giả từ "nâng cao" sang "bắt buộc `≥90%`", cần thống nhất khi viết đặc tả dữ liệu.)*

### 1.2. Áp lực cạnh tranh với Frontier API (`DeepSeek 12/2026`)

| Mô hình API tham chiếu *(giá trích trong PDF)* | Input trượt / trúng cache (Off-Peak) | Output (Off-Peak) | Ước tính **1 sách 150K token** (xuất `2,5K` từ) |
|---|---|---|---|
| **`deepseek-flash`** (`V4.1-Flash-1214`) | `$0,15 / $0,003` per `1M` | `$0,60` per `1M` | Lần đầu: **`~$0,024–$0,048`** · Hỏi tiếp: **`~$0,002–$0,004`** |
| **`deepseek-v4-pro`** (`V4-Pro-0813`) | `$0,66 / $0,022` per `1M` | `$1,98` per `1M` | Lần đầu: **`~$0,104–$0,208`** · Hỏi tiếp: **`~$0,008–$0,017`** |

Vì API lớn cũng rất rẻ khi trúng cache, hệ thống tự host `~8B` **buộc phải cải tiến trực tiếp năng lực đọc hiểu sách dài và hội thoại đa lượt bằng huấn luyện lại dữ liệu (`SFT / PO / RL`)** thay vì chỉ dựa vào hạ tầng phục vụ.

### 1.3. Năm trục nghiên cứu được đặt ra cho nhánh `datagen/` (`Quản lý Task Sách.pdf` p14–p16)

1. **Rút mẫu thiết kế từ dữ liệu tham khảo** có sẵn trong nội bộ (`Vi-Legal-Harness`) — học gì và tránh lỗi gì?
2. **Pipeline sinh dữ liệu `Long-Context` (`32K–128K+`)** thực chất cho SLM `8B` (tránh ngữ cảnh dài giả).
3. **Cơ chế sinh dữ liệu `Multi-Turn` bám sách dài** (chống "lạc lối", quên ràng buộc, xu nịnh).
4. **Quy trình lọc tự động, tách `SFT` vs `Post-Training`**, công thức độ dài & tỷ lệ trộn.
5. **Tối ưu chi phí Teacher API** (cache tiền tố, sinh dạng cây) & **hệ thống benchmark chuẩn (`ViBookEval`)**.

> **→ Chuyển sang Phần 2:** Bắt đầu đúng trục #1 — ta đi vào kết quả khảo sát thực nghiệm toàn bộ `4` bộ dữ liệu bàn giao (`Vi-Legal-Harness`, `28.900` dòng / `~8,1 GB`).

---

## Phần 2A. Phân Tích Dữ Liệu Bàn Giao (`Vi-Legal-Harness`): Quy Mô & Vệ Sinh

Toàn bộ `4` tệp JSONL trong thư mục chỉ-đọc `sft-harness/test-60k` đã được quét toàn phần bằng `probe_sft_harness_v2` (`orjson`, `full_file`, **`0` dòng lỗi cú pháp JSON/UTF-8**).

![Hình 1 — Khảo sát 28.900 mẫu dữ liệu pháp lý có sẵn bằng nhãn lỗi tiếng Việt dễ hiểu](figures/datagen_v4/fig1_vilegal_audit.png)

### 2.1. Chẩn đoán từng tệp trong 4 nguồn bàn giao

| Tệp dữ liệu | Quy mô (`%` dòng) | Vai trò đánh giá | Vấn đề vệ sinh chính phát hiện khi quét toàn phần |
|---|---:|---|---|
| **`multi_steps_2`** | **`24.438`** (`84,6%` · `7,48 GB`) | **Trụ cột tham chiếu chính** (`24.359` câu hỏi duy nhất, `130.783` lượt gọi tool) | `97,7%` bọc thừa wrapper ảnh/chữ; `18,8%` bị **double-encode `\uXXXX`** đẩy `chars/word p50` lên **`8,03`**; `65` dòng cụt đầu (`orphan_tool`); `205` dòng gọi tool không có trả lời; `GT = 1/24.438`. |
| **`multi_turns_decoded`** | **`2.593`** (`9,0%` · `399 MB`) | **Tham chiếu đa lượt** (cùng hệ tool `vnLegalV2`, `12.845` calls) | **`185` dòng** chèn lại `system` giữa cuộc thoại; `48%` bọc wrapper bằng **`Python str(...)` nháy đơn** (làm `orjson` decode ra `0%`); `32,2%` lặp câu đầu (top 5 chiếm `17,5%` = `453` dòng); `295` lần `memory_search` trả `404`. |
| **`multi_turns_2_decoded`** | **`88`** (`0,3%` · `14 MB`) | **Quá nhỏ & trùng lặp** (chỉ nên dùng test nhanh) | **`64/77` (`83,12%`)** câu hỏi đầu đã nằm trong `multi_turns_decoded`; **`22,7%`** chèn `system` giữa bài (`20/88`); `14,8%` trùng ID tool (`13/88`). |
| **`product_log_65k`** | **`1.781`** (`6,2%` · `220 MB`) | **Loại bỏ hoàn toàn** (nhiễu & lệch hệ tool `Tavily`) | `0` tool schema khai báo; **`85,1%`** (`1.516`) dính lỗi template/thay chữ `"you"`; **`100%`** lặp dòng `system`; **`43,0%`** (`765`) unanswered calls; `27,7%` trùng nội dung & `76,1%` lặp prompt đầu; lẫn *"giá vàng"* (`74×`), *"hi"* (`51×`). |

*(Chi tiết ma trận đếm từng lỗi nguyên bản đặt tại **Phụ lục C, Trang 8**.)*

### 2.2. Hệ quả kỹ thuật quan trọng từ lỗi đóng gói (serialization)

- **Phình gần gấp đôi token vì bọc thừa lớp chữ:** Ở `multi_steps_2`, chuỗi `tool.content` lồng 2 lớp JSON kèm `\uXXXX` làm phản hồi `vbpl_search` phình **`51.708 → 26.816` chars (p50)** và `get_content` phình **`9.412 → 4.833` chars** — nghĩa là **chưa xử lý mà đưa thẳng vào huấn luyện sẽ tốn gấp đôi bộ nhớ và ngữ cảnh vô ích**.
- **Không dùng được parser JSON thường trên `multi_turns_decoded`:** Toàn bộ `str_ast_literal_mm_json` (`2.293` mẫu đọc sâu) bị ghi bằng `Python repr()` nháy đơn (và `664` mẫu `{'detail': 'Not Found'}`), buộc phải dùng fallback `ast.literal_eval` an toàn mới giải mã sạch.
- **Chênh lệch độ dài đầu ra cuối giữa 3 nhánh:** `multi_steps_2` trả lời rất đầy đủ (`p50 = 4.604` chars, `p95 = 8.451`), `multi_turns_decoded` trung bình (`2.041` chars), còn `product_log_65k` ngắn rời rạc (`531` chars, thiên về bảng `34,6%`).

> **→ Chuyển sang Phần 2B:** Quét số dòng mới thấy lớp lỗi *vỏ*. Để học thật sự cách agent hoạt động, nhóm đã giải phẫu sâu **16 công cụ, system prompt và 4 phiên chạy mẫu (`exemplar traces`)** ở trang tiếp theo.

---

## Phần 2B. Giải Phẫu Sâu Harness, Trace Mẫu & Bài Học "Học Gì – Tránh Gì"

Giải phẫu `1.000` dòng đầu/tệp cùng `4` trace tiêu biểu (`p49–p64` của [Khảo sát dữ liệu.pdf](file:///home/tuantb/textsum_book/datagen/docs/Kh%E1%BA%A3o%20s%C3%A1t%20d%E1%BB%AF%20li%E1%BB%87u.pdf)) phơi bày **16 công cụ (19 biến thể schema)** — nổi bật là `get_content(..., mode="summary")` để lấy mục lục trước khi đọc sâu — và **4 phát hiện ẩn không thể thấy nếu chỉ đếm dòng**.

### 2.3. Bốn phát hiện ẩn khi đọc sâu trace mẫu

1. **Prompt tĩnh khổng lồ (`~104K` ký tự) & tự mâu thuẫn:** `system prompt` (`~41,9K` chars) cộng `SKILL.md` (`49.179` chars — **`695/1.000` dòng** gọi `read_file` ngay lượt đầu để nạp!) cộng `tools` (`~13,0K` chars) chiếm **`~104K` ký tự trước khi đọc bất kỳ tài liệu nào**. Nội dung còn bê nguyên quy tắc `/approve` CLI vô nghĩa và mâu thuẫn trực tiếp: `## Tool Call Style` cho phép *"diễn giải khi cần"*, còn dòng 5 `SKILL.md` cấm *"ĐỪNG DIỄN GIẢI GÌ CẢ"* — kết quả model vẫn dẫn lời ở **`92,0%`** lượt gọi công cụ.
2. **Tốn `~5.000` ký tự dạy `write_todos` nhưng model vẫn làm hình thức:** Quy tắc bắt cập nhật real-time và cấm gom cuối phiên, nhưng ở `multi_steps_2__rich_workflow.md`, agent vẫn đợi đến tận bước **`[18]` và `[20]`** mới gọi hình thức.
3. **Đánh tráo chuẩn trích dẫn & rò suy nghĩ nháp vào câu trả lời:** Prompt yêu cầu trích `_<index>`, đáp án mẫu lại viết `[[0]](cite:0)`. Pipeline gốc không tách kênh suy nghĩ (`reasoning_content = 0`, `<think> = 0`), nên đoạn tự nhắc việc (meta-monologue) **rò thẳng vào `content`** trước dấu `---`.
4. **Bug exporter & rò dữ liệu hệ thống vào prompt người dùng:** `51` dòng cụt đầu bị exporter gán mù JSON tool vào trường `question`; một số mẫu chèn thẳng câu *"không lưu bất cứ thứ gì vào memory của tôi"* vào prompt user; ngoài ra `memory_search` trả lỗi `404` ở cả 4 tệp.

### 2.4. Ba mẫu thiết kế xuất sắc đáng kế thừa từ `Vi-Legal-Harness`

- **Đọc mục lục trước + gọi song song theo lô:** `multi_steps_2` đạt **`60,1%`** batch `2–4` tool song song (`1.501` batch 2, `305` batch 3, `30` batch 4), giảm mạnh số vòng lặp.
- **Xả payload lớn & khung nén `<summary>` có pointer-back:** Cơ chế `/large_tool_results/<tool_call_id>` + `grep`/cắt lát rất hợp cho tài liệu dài. Ở `product_log_65k`, mẫu nén `d4d11abf30` rất sạch (`SESSION INTENT → SUMMARY → ARTIFACTS → NEXT STEPS`), khác hẳn mẫu lỗi `a37c0e18be` nhồi lại cả hướng dẫn system prompt vào `SUMMARY`.
- **Bố cục câu trả lời cuối chuẩn mực (`multi_steps_2`):** `heading 91,4%`, **trích dẫn `96,1%`**, `disclaimer 93,7%`, bảng `15,7%` — đi theo mạch *kết luận thẳng → chia mục đánh số → trích gốc kèm nguồn → tách sắc thái biên/ngoại lệ → giới hạn tham khảo*.

### 2.5. Bảng chốt: Học gì – Tránh gì (Đóng pha thăm dò)

| Khía cạnh | Thực trạng `Vi-Legal-Harness` | Quy tắc mang sang `datagen/` cho sách |
|---|---|---|
| **Format trích dẫn** | Prompt `_<index>`, target `[[0]](cite:0)` | Dùng **1 chuẩn ASCII duy nhất** giữa prompt, ví dụ & validator. |
| **Kênh suy luận** | Rò meta-monologue vào `content` | Tách rõ `reasoning_content` / `<think>` khỏi câu trả lời cuối. |
| **System prompt** | `~41,9K` + `SKILL.md 49,2K`, mâu thuẫn | Gọn **`1,5K–3,0K` chars**, thuần miền sách, không placeholder lỗi. |
| **Payload lớn** | Xả file + `execute python3` cắt chuỗi | Trả sẵn metadata phân trang (`chunk_start`, `total_chunks`, `truncated`). |
| **Quản lý tiến độ** | `~5K` chars `write_todos` hình thức | `update_book_notes` schema cứng, **validator chặn** nếu quên sau mỗi batch. |
| **Serialization & GT** | Double-encode `\uXXXX`, `repr()`, `GT=1` | JSON UTF-8 phẳng (`ensure_ascii=False`), khớp `1–1` ID, kèm `rubric/key_facts`. |
| **Cô lập phiên** | Vá câu cấm memory vào user prompt | Cô lập `session_id` ở runtime, giữ sạch câu hỏi người dùng. |

> **→ Chuyển sang Phần 3:** Pha khảo sát dữ liệu bàn giao đã **đủ để đóng lại** (đào sâu thêm các dòng pháp lý còn lại không còn nhiều giá trị cho sách). Câu hỏi kế tiếp theo trục #2–#5 là: **thế giới nghiên cứu `2024–2026` đang thiết kế, sinh và lọc dữ liệu `Long-Context + Multi-Turn` cho model `8B` như thế nào?**

---

## Phần 3A. Nghiên Cứu Chuyên Sâu: Pipeline `Long-Context (32K–128K+)` Cho SLM 8B

Tổng hợp từ mục `1` của [Dữ Liệu Long-Context Multi-Turn.docx](file:///home/tuantb/textsum_book/datagen/docs/D%E1%BB%AF%20Li%E1%BB%87u%20Long-Context%20Multi-Turn.docx): điểm nghẽn cốt lõi ở quy mô `~8B` **không phải kích thước cửa sổ danh nghĩa** mà là **mật độ giám sát xuyên toàn văn**.

### 3.1. Hai bằng chứng cảnh báo về dữ liệu tổng hợp truyền thống

- **`ProLong` (`ACL 2025`, mô hình `8B`):** Trộn dữ liệu tổng hợp nông (QA/RAG/tóm tắt đệ quy sinh bằng `Llama-3-8B` trên đoạn cắt cục bộ, tăng từ `0% → 10%`) vào UltraChat làm **điểm trung bình dài giảm đơn điệu `55,7 → 53,5`** (tóm tắt `42,1 → 39,5`, QA `49,7 → 41,7`, RAG `58,1 → 55,5`) dù truy hồi cơ học `Recall` tăng `65,7 → 70,3`. *Sắc thái:* dữ liệu yếu từ model `8B` khác hẳn thế hệ pipeline đồ thị + kiểm chứng chặt `2025–2026`.
- **Kiểm toán `LongForge` (`10/2026`, `1.000` mẫu / `7` bộ dữ liệu dài phổ biến):** Phát hiện 4 khuyết tật cấu trúc: **`23,3%`** bước suy luận không được chứng minh bởi ngữ cảnh đầu vào; **`10,2%`** câu trả lời bỏ sót ý câu hỏi; **`43,4%`** có độ sâu suy luận bằng `0`; trung vị độ rộng chỉ đạt **`5` đoạn chứng cứ** (`12,1%` bao phủ).

### 3.2. So sánh 8 pipeline sinh dữ liệu `Long-Context` tiêu biểu (`.docx` Bảng 1)

| Pipeline / Phương pháp | Cơ chế ép đọc toàn văn & xuyên chương | Kết quả gốc trích trong `.docx` *(7B–9B, trừ ghi chú)* | Vai trò phù hợp cho sách Việt `8B` |
|---|---|---|---|
| **LongForge** *(10/2026)* | Siêu đồ thị Chứng cứ–Khẳng định; hạn ngạch độ rộng `B ≥ 20` đoạn & độ sâu `P ≥ 2`; gom đa lượt `LongForge-N`. | Llama-3.1-8B đạt **`50,6%`** TB 6 benchmark *(vs LongFaith `48,9%`, LongAlign `36,5%`)*. | **Trụ cột Mode 3–4**; trực tiếp ép tổng hợp xuyên chương & đo được độ phủ sách. |
| **LongMIT (MIMG)** *(2024/25)* | `4` tác nhân: `SQGA` (Q trước A, CoT) → `MQS` (ma trận ngữ nghĩa nội tài liệu) → `MQMA` → `QVA`. | `94,8%` chất lượng, `88,2%` đa bước; `+7,54%` QA dài; giữ ArenaHard `6,7/7,2`. | Chống trùng lặp câu hỏi tốt; hợp QA đa bước rời rạc (chưa đủ cho Mode 1–2). |
| **Extract-Support** *(ACL 2025)* | Gộp phân cấp kèm **câu trích nguyên văn `~100` từ** hậu thuẫn tầng trước. | PRISMA **`45,6`** vs HMerge `42,2` & Replace `23,5`; `+10%` khẳng định đúng *(Llama-70B)*. | **Pipeline phía Teacher** tạo bản gold Mode 2 cho sách phẳng & `>128K`. |
| **HAMLET + CLIPPER** *(2025)* | Cây sự kiện 3 tầng `Root–Branch–Leaf` (khối `4K`) + cặp Đúng/Sai tối thiểu. | Qwen2.5-7B tăng NoCha **`24,1% → 32,4%`**; HAMLET đạt `91,6%` bACC. | Nhắm trúng chi tiết tầng `Leaf` & câu hỏi phân tích sâu (`Mode 4`). |
| **LongWriter + LongDPO** *(2025)* | `Plan → Write` + MCTS từng bước kèm Bộ nhớ Toàn cục (`δ = 0,8`). | Trộn `3,2%` LongWriter mở khóa `10K–20K` từ; LongDPO đạt `88,40`. | Chống cụt đuôi & mâu thuẫn nhân vật trên **`15–20%` mẫu Mode 2 khó**. |
| **LongReward / LongPO** *(2025)* | `LongReward` chấm 4 chiều tạo cặp DPO; `LongPO` ghép cặp ngắn→dài + ràng buộc KL. | LongReward `+4,9–5,5%` vs SFT; **LongPO `+10+` điểm**, bảo toàn `100%` ngắn. | Rất hợp **Mode 1–3** văn bản mở; `LongPO` không cần nhãn ngoài. |
| **LongRLVR / LongR** *(2026)* | Ép xuất mã đoạn chứng cứ (`η = 0,1`) hoặc trích `[...]` thưởng độ lợi thông tin. | Llama-8B RULER-QA **`80,33%`** *(vs Naive `67,80%`)*; Qwen3-8B `>128K` LBv2 `39,12%`. | Phá tiêu biến gradient khi chạy `GRPO` dài cho Mode 3–4. |
| **Document Reconstruction** *(2026)* | Che `K ∈ {2,4,6,8}` đoạn (tỷ lệ `3:3:3:5`), thưởng hoán vị từng phần. | Qwen2.5-7B-1M **`~+10` điểm** RULER; Llama-3.1-8B `~74%` RULER. | **`$0` API thầy** — luyện mạch truyện toàn cục cho sách phẳng tiếng Việt. |

### 3.3. Ràng buộc đặc thù tiếng Việt & kiến trúc `Qwen3-8B` (`.docx` mục 4.1)

- **Kiến trúc vật lý mục tiêu:** `Qwen3-8B` (`8,2B` tổng, `6,95B` phi embedding, `36` tầng, GQA `32Q/8KV`, BBPE `151.669`, gốc **`32.768`** token → mở rộng **`131.072`** qua YaRN). Theo đo đạc trích trong `.docx`, tokenizer tiếng Việt chỉ tốn **`1,404` token/từ** (tỷ lệ phình **`1,059×`** so với tiếng Anh `1,326`), rất thuận lợi cho sách dài.
- **Tránh văn phong dịch (*translationese*) & huấn luyện 2 chặng:** Tuyệt đối ưu tiên sách tiếng Việt bản địa; chạy **SFT-A ở `32K` gốc** (tắt YaRN tĩnh) để ổn định 4 mode & cú pháp `[S_k]`, rồi mới chuyển **SFT-B lên `64K–128K`** (bật chặn attention xuyên tài liệu `flash_attn_varlen_func` + `LongAlign` + `EXACT`).

> **→ Chuyển sang Phần 3B:** Đã rõ cách sinh *nội dung đọc dài*. Tiếp theo là **3 mảnh còn lại** trong nghiên cứu `.docx`: (1) sinh hội thoại `Multi-Turn` chống suy giảm, (2) tách `SFT / PO / RL` & cổng kiểm chứng `4` tầng, (3) tối ưu chi phí Teacher API.

---

## Phần 3B. Nghiên Cứu `Multi-Turn`, Tách Pha `SFT/PO/RL`, Lọc 4 Tầng & Kinh Tế API

### 3.4. Năm cơ chế sinh dữ liệu `Multi-Turn` bám sách dài (`.docx` mục 2)

Hai thực nghiệm nền tảng chỉ ra rủi ro lớn của đa lượt: *LLMs Get Lost in Multi-Turn Conversation* (`05/2025`, `15` LLM / `>200K` phiên) ghi nhận tụt trung bình **`39%`** khi yêu cầu tiết lộ từng mảnh; *SEQUOR* (`COLM 2026`, `1.400` phiên × `50` lượt) đo độ chính xác giảm `>11%` với 1 ràng buộc tĩnh (tới `-54,5%` ở Gemma3-4B) và tới **`71,5%`** khi đổi/tích lũy ràng buộc ở model nhỏ.

- **1. Giả lập người dùng tách vai (`SOUL` + `20% StressSim`):** Tách riêng vai người dùng có mục tiêu rõ; `20%` đóng vai đối kháng (hỏi gài, đổi ý, phản bác sai) để rèn độ bền hội thoại.
- **2. Tinh chỉnh dần bất đối xứng (`FiC`, NeurIPS 2026):** Chia nhỏ 1 yêu cầu đầy đủ thành nhiều mảnh hé lộ dần, giúp model học cách hỏi làm rõ thay vì đoán mò ở lượt đầu.
- **3. Theo dõi ý định hiện hành (`Intent-OPSD` / `SEQUOR`):** Sinh 4 nhánh đối xứng (*Original, Neutral, Retained, Revised*) khi đổi/hủy ràng buộc giữa chừng để không dính rác lịch sử.
- **4. Khai thác lỗi thật, che lỗi bước & kháng a dua:** Cho `8B` chạy rollout bắt lỗi thật; gắn **`loss_mask = 0`** lên lượt trợ lý sai trong chuỗi sửa; trộn **`50/50`** góp ý đúng vs phản bác sai (không lật đáp án khi bị nói sai).
- **5. Nén ngữ cảnh học được (`MEMENTO`):** Khi vượt `60%–75%` cửa sổ hoặc sách `>128K`, chèn ghi chú nén hồi cố giữ nguyên tiền tố sách cố định (tương thích `Prompt Caching`).

### 3.5. Tách biệt 3 bước huấn luyện (`SFT 25K → PO 8K → RL 12K`) & Cổng kiểm chứng 4 tầng

![Hình 2 — Quy trình huấn luyện 3 bước từ cơ bản đến thực chiến](figures/datagen_v4/fig2_three_stage_recipe.png)

| Tầng lọc *(mục 3.1 `.docx`)* | Cơ chế & tiêu chuẩn chính | Hiệu quả / Chi phí |
|---|---|---|
| **Tầng 1: Luật cứng** | Kiểm cú pháp `[S_i]` / `[S_i-S_j]` kiểu **`LongCite`** (`+6,4%` citation F1 ở `8B` vs `GPT-4o`), chặn rò tập cấm spoil, đúng độ dài, khử trùng `MinHash-LSH`. | Loại rác định dạng trước khi tốn phí API (**`$0` CPU**). |
| **Tầng 2: Neo khối `4K` / DAG** | Kiểm tra `LongFaith` (*Chain-of-Citation*) + đồ thị `LongForge` / `HAMLET` / `VeriTrail q = 1` cho Chế độ `3–4`. | Chặn suy luận vô căn cứ & trích dẫn cho có. |
| **Tầng 3: Giám khảo chéo họ** | Sinh bằng `DeepSeek`, chấm bằng **`GPT-6-Luna Batch`** theo *Binary Rubric*; chống 3 thiên kiến: tự ưa mình, **chuộng dài (`~74%`)** & **vị trí (bắt buộc đảo `A/B ↔ B/A`)**. | Loại thiên kiến tự khen; rẻ nhờ Batch (`−50%`). |
| **Tầng 4: Tự nhiên tiếng Việt** | Chấm **`SynRank`** (FastText tiếng Việt, `ACL 2026`) chống *translationese* + kiểm bảo toàn thực thể/số liệu (`NER`). | Bảo toàn chất lượng ngôn ngữ bản địa (**`$0` CPU**). |

*(Cảnh báo từ `.docx` về RL dài: **VAI-1.3** chạy RLVR `64K` thiếu neo giáo viên từng tụt `8/19` benchmark — `LongBench-V2: 63,48 → 58,99`, `AA-LCR: 47,00 → 68,00` nhờ `OPD`; bắt buộc cắt `<think>` khỏi lịch sử hội thoại cũ và chạy lại benchmark sau khi nén trọng số!)*

### 3.6. Kinh tế học API (`Prefix-Cached Tree Generation`, `.docx` mục 5.1)

Cố định `[System Prompt bất biến] + [Văn bản sách NFC đánh số S1..Sn]` từ token `0` (chỉ nối thêm ở đuôi — đổi 1 ký tự đầu mất `100%` cache!) trên `Context Caching on Disk` của DeepSeek khung giờ thấp điểm (`17:00–08:00` VN), tuyến lai **`70%` Flash / `30%` V4-Pro**: **Pilot `300` sách** (`24` lượt/cuốn) ≈ **`$36,36` (`$0,121`/cuốn)**; **Sản xuất `600` sách** (`27.000` lượt, giữ sau lọc `20–25%` → `12.500` SFT dài + `~5.000` PO/RL) ≈ **`$126,62` (`$0,211`/cuốn, giảm `89,0%` vs V4-Pro không cache)**; kiểm chứng `GPT-6-Luna Batch` tính bảo thủ không cache ≈ **`$9,45`**.

---

## Phần 4. Tổng Hợp Thiết Kế `datagen/` Cho Sách Tiếng Việt & Lộ Trình 5 Bước

Kết hợp trực tiếp **yêu cầu bài toán (P.1)** + **bài học `Vi-Legal-Harness` (P.2)** + **nghiên cứu `Long-Context/Multi-Turn` (P.3)**, đây là bản thiết kế sẵn sàng đưa vào `datagen/`.

### 4.1. Bài toán corpus `92` cuốn & Lựa chọn kiến trúc `Scaffolded Rollout`

Theo [Khảo sát dữ liệu.pdf](file:///home/tuantb/textsum_book/datagen/docs/Kh%E1%BA%A3o%20s%C3%A1t%20d%E1%BB%AF%20li%E1%BB%87u.pdf) (`p65`), kho **`92` cuốn sách** đã phân tích có **`3.490.574` từ / `4.183.835` token** (đo bằng `Qwen3.5-4B`, TB **`~45,5K` token/cuốn**, nhiều cuốn `60K–150K+`) — vượt xa giới hạn `max_seq_len = 16.384` của baseline SFT cũ. Bảng so sánh 4 kiến trúc dẫn tới lựa chọn kết hợp **`C + D` theo chế độ `Scaffolded Rollout`**:

| Kiến trúc dữ liệu *(p65)* | Cửa sổ/lượt | Ưu điểm nổi bật | Hạn chế chính | Quyết định đề xuất |
|---|---|---|---|---|
| **A. Direct Long-Context** | `32K–128K+` | Dễ sinh, giữ mạch toàn cục tốt. | Tốn VRAM, dễ `lost-in-the-middle`. | Dùng cho sách vừa/nhỏ & pha `SFT-B`. |
| **B. Hierarchical Map-Reduce** | `8K–16K` | Rất ổn định với model `2B–8B`. | Dễ đứt mạch xa xuyên chương. | Nâng cấp thành `Extract-Support` phía Teacher. |
| **C. Stateful Compaction** ★ | `16K–32K` | Luồng cố định, dễ giám sát từng bước. | Có thể rơi chi tiết khi nén state. | **Trục chính #1** (cải biên `<summary>` sạch). |
| **D. Agentic Harness** ★ | `16K–32K` | Có tra cứu/kiểm chứng chéo trước kết luận. | `Free Rollout` tốn token & lỗi tool cao. | **Trục chính #2 dạng `Scaffolded`** (lịch cố định). |

**Bộ 6 tool tối giản cho `BookSum Harness` (`p59–p60`, thay `16` tool cũ):** `get_book_outline` (mục lục + token/chương) · `read_chapter` (đọc song song `2–4` chương, tự phân trang `chunk_start/total_chunks/truncated`) · `search_book` (tìm kiểm chứng) · `update_book_notes` (**bắt buộc sau mỗi batch**, schema cứng) · `read_book_notes` (đọc lại state sau nén) · `verify_quote` (xác minh câu trích đúng chương).

![Hình 3 — Kiến trúc pipeline datagen/ 4 tầng End-to-End cho sách tiếng Việt](figures/datagen_v4/fig3_datagen_pipeline.png)

### 4.2. Hệ thống đánh giá mục tiêu `ViBookEval` (`.docx` Bảng 4 — 5 trụ cột)

| Trụ cột | Benchmark tham chiếu | Thước đo cho sách tiếng Việt (`100` sách độc lập, `0%` trùng train) |
|---|---|---|
| **1. Ngữ cảnh dài** | `LongBench v2`, `RULER`, `NoLiMa`, `HELMET` | Phân tầng `16K / 32K / 64K / 128K–200K+`; tách sách phân chương vs sách phẳng. |
| **2. Bám nguồn & Trích dẫn** | `NoCha`, `FABLES`, `HAMLET`, `LongBench-Cite` | `HAMLET` 3 tầng (Mode `2–3`), `LongBench-Cite F1` cho `[S_k]`, Spoiler Mode `1` **`< 1%`**. |
| **3. Đa lượt & Giữ ràng buộc** | `LiC`, `MultiChallenge`, `SEQUOR`, `Intent-Eval` | `150` kịch bản (`+ StressSim`): hỏi làm rõ sớm, sửa lỗi, kháng a dua, giữ luật `6–10` lượt. |
| **4. Từ chối có căn cứ** | `AbstentionBench` (`35K` câu) | `200` câu ngoài sách / chưa tới chương / tiền đề sai; phạt đồng thời bịa & từ chối oan. |
| **5. Tiếng Việt & Hậu nén** | `VMLU`, `VN-MTEB`, `IFEval`, `ArenaHard` | Thắng mù vs `DeepSeek-V4-Pro` (kiểm soát độ dài + đảo vị trí); **chạy lại sau lượng tử hóa** (tránh tụt `-7,00` `AA-LCR` & `-5,08` `Doc Recall` như VAI-1.3 NVFP4). |

### 4.3. Ba điểm cần chốt trước khi code & Lộ trình triển khai 5 bước (`.docx` mục 6)

**3 điểm cần thống nhất ngay (lộ ra khi đối chiếu chéo 3 tài liệu trong `datagen/docs/`):**
1. **Lệch bộ tách từ:** `92` sách đo bằng **`Qwen3.5-4B`**, trong khi `.docx` thiết kế cho **`Qwen3-8B`** → chốt 1 tokenizer đích rồi đo lại.
2. **Lệch chuẩn trích dẫn & quy ước PRD:** `Khảo sát dữ liệu.pdf` gợi ý `[ch_03:c1]` còn `.docx` dùng `[S1..Sn]` → chọn `[S1..Sn]` nội bộ và chuẩn hóa 1 format xuất duy nhất + chốt 6 điểm lệch PRD `v1.0` vs `v3.0`.
3. **Quy mô kho sách:** `92` cuốn hiện có chỉ đủ cho **pilot (`20–50` sách)**, còn cách xa mục tiêu sản xuất **`600` train + `100` `ViBookEval`** → cần kế hoạch mở rộng nguồn sách tiếng Việt bản địa & tách cứng `train/val/test` theo `book_id`.

**Lộ trình 5 bước sẵn sàng vận hành:** **(1)** Chuẩn hóa kho sách NFC, khóa split `8:1:1` (`100` sách `ViBookEval`), lập `[S1..Sn]` & khối `4K` → **(2)** Pilot **`20–50` sách** giờ thấp điểm `17:00–08:00` VN (kiểm `prompt_cache_hit_tokens ≥ 85%`, so `Scaffolded` vs `Free Rollout`) → **(3)** SFT 2 chặng (`32K` gốc → `64K–128K`, tắt `<think>` lịch sử MT, `loss_mask = 0` lượt sai) → **(4)** Post-Training phân pha (`8K` PO → `12K` GRPO/OPSD `16K→32K→64K`) → **(5)** Định tuyến suy luận thích ứng (`≤32K` gốc / `32–128K` YaRN / `>128K` Context Folding) + **kiểm định hậu lượng tử hóa**.

---

## Phụ Lục Kỹ Thuật & Kiểm Toán Nguồn (`datagen/docs/`)

### A. Sơ đồ 3 thư mục code dự kiến trong `datagen/` *(hiện còn trống)*

| Thư mục | Mô-đun dự kiến (Pilot `v0.1`) | Vai trò |
|---|---|---|
| `datagen/src/` | `book_loader.py`, `chunk_indexer.py`, `harness_tools.py`, `prefix_tree_gen.py`, `validators_4tier.py`, `pack_sft_po_rl.py` | Làm sạch NFC & khóa split; đánh số `[S1..Sn]` + `4K`; 6 tool; sinh dạng cây ăn cache; lọc 4 tầng; đóng gói Parquet/JSONL tách `SFT/PO/RL`. |
| `datagen/script/` | `profile_corpus.py`, `run_pilot_gen.py`, `audit_dataset.py` | Đo lại độ dài & chương bằng tokenizer đích; chạy pilot giờ thấp điểm; kiểm toán lỗi cấu trúc & trùng lặp. |
| `datagen/test/` | `test_serialization_and_ids.py`, `test_citation_and_spoiler.py`, `test_split_leakage.py` | Unit test khóa UTF-8 phẳng, `1–1` `tool_call_id`, chặn spoil & khẳng định `train ∩ eval = ∅`. |

### B. Checklist chặn lỗi tự động trong pipeline sinh dữ liệu (`Khảo sát dữ liệu.pdf` p61)

- Cặp cấu trúc: `messages[0].role == "system"`, `messages[1].role == "user"`, `messages[-1].role == "assistant"`; **cấm** `mid_convo_system`; mọi `tool_call_id` khớp `1–1` (`0` orphan, `0` unanswered, `0` duplicate).
- Schema tool: `100%` tên tool được gọi nằm trong `6` tool khai báo; JSON `arguments` parse hợp lệ.
- Encoding & độ dài: UTF-8 phẳng (`ensure_ascii=False`); cấm double-encode `[{"type":"text",...}]` & `Python str(dict)`; đếm token bằng chính tokenizer đích ngay lúc rollout.
- Chất lượng đề & chống rò: không ghép câu rời rạc; cấm `update_book_notes` chỉ gọi 1 lần cuối phiên; tách cứng `train/val/test` theo `book_id`.

### C. Bảng số liệu gốc khảo sát `Vi-Legal-Harness` (`probe_sft_harness_v2`, full scan `2026-12-29`)

| Tệp JSONL | Dòng (`MB`) | `ch/w` p50 | `system / tool` p50 | `MidSys` | `BadYou` / `Unrend` | `StrMMTool` | `InnerEsc` / `DoubleEnc` | `Orphan` / `Unans` | `DupText` / `Dup1stUser` | Ghi chú |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `multi_steps_2` | `24.438` (`7.476`) | `8,03` | `41,9K / 202,0K` | `0` | `0 / 0` | `23.876` | `23.907 / 4.603` | `65 / 205` | `0% / 0,11%` | `130.783` calls, `60,1%` batch `2–4`, `92%` narration, `GT=1` |
| `multi_turns_decoded` | `2.593` (`399`) | `6,46` | `39,7K / 26,6K` | `185` | `0 / 0` | `1.245` | `372 / 0` | `6 / 124` | `0% / 32,24%` | `12.845` calls, `295` lỗi `404 memory_search`, top 5: `17,5%` |
| `multi_turns_2_decoded` | `88` (`14`) | `6,94` | `41,4K / 23,1K` | `20` | `0 / 0` | `46` | `15 / 0` | `1 / 10` | `0% / 12,50%` | `64/77` (`83,12%`) prompt trùng `multi_turns_decoded`; `13 DupID` |
| `product_log_65k` | `1.781` (`220`) | `7,75` | `39,2K / 64,7K` | `1` | `1.516 / 1.516` | `237` | `1.095 / 0` | `0 / 765` | `27,74% / 76,08%` | `0` tool schema, `100% RepSysLine`, `1.017 UnansCalls` |

### D. Kiểm toán nguồn & Giới hạn tài liệu

- [Khảo sát dữ liệu.pdf](file:///home/tuantb/textsum_book/datagen/docs/Kh%E1%BA%A3o%20s%C3%A1t%20d%E1%BB%AF%20li%E1%BB%87u.pdf) (`67` tr.): đã quét toàn bộ `28.900` dòng và giải phẫu `1.000` dòng đầu/tệp + `4` trace; phần sau mốc `1.000` của `multi_steps_2` chưa giải phẫu thủ công từng trace. Tệp thống kê gốc `01_corpus_overview.json` / `02_books_detailed_profile.csv` (`92` sách) hiện không lưu trong repo local.
- [Dữ Liệu Long-Context Multi-Turn.docx](file:///home/tuantb/textsum_book/datagen/docs/D%E1%BB%AF%20Li%E1%BB%87u%20Long-Context%20Multi-Turn.docx) (`5` bảng): chứa **`109` mục trích dẫn**, trong đó có **`45` tài liệu năm `2026`** và **`1` mục thiếu URL (`unknown_url`)**. Mọi kết quả benchmark ngoài và đơn giá API `12/2026` (`deepseek-flash`, `deepseek-v4-pro`, `GPT-6-Luna Batch`) được giữ trung thực theo `.docx` — **cần xác minh lại trước khi xuất bản đối ngoại hoặc ký duyệt ngân sách sản xuất**.
- [Quản lý Task Sách.pdf](file:///home/tuantb/textsum_book/datagen/docs/Qu%E1%BA%A3n%20l%C3%BD%20Task%20S%C3%A1ch.pdf) (`16` tr.): dùng cho đặc tả `4` mode, bảng giá DeepSeek tham chiếu & `5` trục đề bài nghiên cứu dữ liệu (`p4–p7`, `p10–p16`).
- Biểu đồ tái lập: `3` hình trong [doc/report/figures/datagen_v4/](file:///home/tuantb/textsum_book/doc/report/figures/datagen_v4/), sinh bằng `uv run` cô lập (PEP 723).
