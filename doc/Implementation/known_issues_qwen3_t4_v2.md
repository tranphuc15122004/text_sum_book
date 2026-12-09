# Báo cáo Phân tích Sâu Các Vấn đề Hiện tại (Benchmark Qwen3-4B T4 — v2)

- **Ngày ghi nhận:** 08/12/2026
- **Phiên bản mã nguồn đối chiếu:** `9706630` (nhánh `main`)
- **Môi trường chạy thực nghiệm:** Qwen3-4B FP16 (revision `1cfa9a7208912126459214e8b04321603b3df60c`), Tesla T4 15.360 MiB, PyTorch `2.6.0+cu124`, Transformers `4.57.6`, cửa sổ `8.192` token, `enable_thinking=False`, `seed=42`.
- **Nguồn dữ liệu bằng chứng:** `/tmp/textsum-t4-v2/combined` (9 ca `pyramid` + 4 ca `guard` + 1 ca `auto` chạy đầy đủ trong ~2h30p, kết hợp với 4 baseline đối chứng từ `benchmarks/qwen3_t4/results/REPORT.md`).

---

## Tóm tắt hiện trạng

Ở phiên bản hiện tại, pipeline `Process → Summary` **không còn crash** (`9/9` ca `pyramid` + `4/4` ca `guard` + `1/1` ca `auto` đều chạy hết luồng) và bản nháp của `pyramid` đạt **84,4% độ phủ dữ kiện** (cao nhất trong 5 phương pháp, vượt `map768` 77,8% và `direct` 75,6%, `0` mâu thuẫn). Tuy nhiên, **tỷ lệ giao bản cuối (`FINISH_COMPLETE`) hiện là `0/9`** (tất cả đều dừng ở `SUMMARY_REVIEW`) và tổng chi phí lên tới **389 request / 124.545 output token** (trung vị **5.596s/ca**).

Dưới đây là phân tích sâu từng vấn đề theo mức độ ưu tiên.

---

## Nhóm P0 — Các lỗi chặn xuất bản (`FINISH_COMPLETE = 0/9`)

### 1. Checker tạo nút thắt cổ chai toàn hệ thống (0/9 ca qua cổng, chiếm ~90% tổng request)
- **Hiện tượng thực tế:**
  - `9/9` ca `pyramid`, `auto` và `bare-length` đều bị giữ ở `SUMMARY_REVIEW`.
  - Riêng `checker` và `refiner` chiếm tới **~80–90% tổng số request** (VD: `fiction-cedar` 84 req thì `63 checker + 9 refiner`; `bare-length` 69 req thì `50 checker + 10 refiner`; `technical-counter` 71 req).
- **4 nguyên nhân gốc rễ quan sát được trong log (`calls.jsonl` & `summary_check.json`):**
  1. **Lỗi cú pháp JSON từ model 4B (`checker_invalid_response` — 7/9 ca):**
     - Qwen3-4B hay làm rơi dấu ngoặc đóng `}` ở các object lồng nhau sâu (ví dụ `fiction-door-pyramid chk#0` tại ký tự 2215: `"...the appearance of a friend."]}]` thiếu `}` đóng phần tử `evidence`), hoặc viết sai kiểu phần tử trong `claims` (`bare-length`: `claims.1: Input should be a valid dict`).
     - Hiện tại [quality.py](file:///home/tuantb/textsum_book/src/phase2_summary/quality.py) không có cơ chế tự sửa JSON lỗi nhẹ hoặc retry 1 lần riêng cho lỗi parse JSON (chỉ retry khi `finish_reason == "length"`).
  2. **Checker bỏ sót claim cho các câu đã đánh dấu factual (`checker_claim_coverage_missing` — 6/9 ca):**
     - Đặc biệt nặng ở `technical-falcon` (18 lỗi `checker_claim_coverage_missing`), `politics-mill` (6 lỗi), `fiction-beacon` (3 lỗi).
     - Khi một batch có 4 câu factual, Qwen3-4B thường chỉ liệt kê `1–3` phần tử trong `claims` thay vì đủ cho mọi `unit_id` có `contains_factual_claims=true` (VD: `technical-falcon chk#0..#3` đều trả `ru=4, cl=1`).
  3. **Khớp trích dẫn nguyên văn quá cứng cho model 4B (`checker_quote_not_in_supplied_evidence` & `checker_claim_unsupported` — 4/9 ca):**
     - Chỉ cần model thay đổi 1 dấu câu, gộp 2 mệnh đề, hoặc rút gọn trích dẫn khi copy từ `evidence` là bị đánh `blocking` dù nội dung hoàn toàn đúng nguồn.
  4. **Prompt mẫu gây ảo giác `REQ_01` (`checker_unknown_requirement`):**
     - Trong system prompt của Checker ([quality.py](file:///home/tuantb/textsum_book/src/phase2_summary/quality.py)), ví dụ JSON mẫu ghi cứng `"requirement_id":"REQ_01"`. Trên các ca không có `user_requirements` (`fiction-cedar`, `technical-falcon`), Qwen3-4B vẫn tự bịa `REQ_01` vào `requirements` và `verified_sources`, gây lỗi chặn `checker_unknown_requirement` (6 lần ở `technical-falcon`, 2 lần ở `fiction-cedar`).

### 2. Vượt giới hạn độ dài bản nháp (`final_length_out_of_range` — 6/9 ca `pyramid` + `bare-length`)
- **Hiện tượng thực tế:**
  - `6/9` ca `pyramid` vượt trần từ: `fiction-cedar` (395 vs 300), `fiction-door` (172 vs 160), `politics-brook` (324 vs 260), `politics-mill` (374 vs 300), `technical-counter` (355 vs 320), `technical-falcon` (464 vs 310), cộng `bare-length` (424 vs 287).
- **Nguyên nhân gốc rễ:**
  - Trong `QUICK_OVERVIEW` (4 mục) và `SYNTHESIZED_STRUCTURE` (4–7 mục), mỗi node L4 được sinh độc lập theo khoảng ngân sách chia đều (~65–80 từ/mục). Model 4B thường viết sát hoặc vượt nhẹ biên trên ở từng mục (85–110 từ), nên khi ghép 4–7 mục lại tổng số từ vọt quá `target_word_max`.
  - Refiner khi được gọi để sửa độ dài cũng hay giữ nguyên nội dung các mục khác và chỉ chỉnh sửa 1 mục (`_length_revision_target` chỉ chọn 1 `section_id`), không đủ để kéo tổng độ dài xuống dưới trần.
  - Chưa có bước nén/cắt gọn nhẹ có kiểm soát (hoặc ép ngân sách chặt hơn khi gọi `compose` ở các mục sau khi biết số từ các mục trước đã sinh).

---

## Nhóm P1 — Các vấn đề về chất lượng tóm tắt, cấu trúc & chi phí

### 3. Mode 3 (`SYNTHESIZED_STRUCTURE`) sai cấu trúc heading & lẫn tiếng Việt (`heading_pass = 0/3`)
- **Hiện tượng thực tế:**
  - Cả `3/3` ca Mode 3 (`fiction-cedar`, `politics-mill`, `technical-falcon`) đều rớt `heading_pass`: sinh **5–7 mục** thay vì 4 mục, và trên `fiction-cedar`, `politics-mill`, toàn bộ tiêu đề mục bị viết bằng **tiếng Việt** (`'Bối cảnh và nhân vật chính'`, `'Phân tích hai quan điểm về hình thức chính phủ'`, ...) dù tài liệu và prompt đầu vào đều là tiếng Anh!
- **Nguyên nhân gốc rễ:**
  - Trong `PyramidPromptBuilder.build_outline` ([pyramid_prompts.py](file:///home/tuantb/textsum_book/src/llm/pyramid_prompts.py#L161-L170)):
    1. `max_sections = max(4, min(7, length_max))` luôn cho phép 4–7 mục, xung đột với bộ chấm Mode 3 vốn kiểm tra 4 mục cho tài liệu ngắn/trung bình (`len(headings) == 4`) và khiến ngân sách từ bị chia nhỏ quá mức.
    2. Prompt `outline_v2` ép tiêu đề cuối phải là tiếng Việt (`'Đại ý / Thông điệp & Bài học Cốt lõi'`), kéo theo Qwen3-4B dịch luôn các tiêu đề còn lại sang tiếng Việt khi sinh JSON outline.

### 4. Tỷ lệ tràn token ở bước trích xuất L1 (`extract_L1`) làm tăng gấp đôi số lần gọi & mất ý ở `fiction-beacon`
- **Hiện tượng thực tế:**
  - Tổng cộng có **31 lượt bị cắt (`finish_reason="length"`)** ở L1 trong đợt chạy 9 ca (`fiction-beacon` bị cắt 8/16 lượt L1; `technical-falcon` bị cắt 8/17 lượt L1).
  - Trên `fiction-beacon` (`QUICK_OVERVIEW`, 8 chương ngắn), `fact_recall` chỉ đạt **0,40** và `critical_recall = 0,00` (kém xa các ca khác đạt 0,80–1,00).
- **Nguyên nhân gốc rễ:**
  - Ngân sách `reserved_output_tokens` cho mỗi node L1 đang tính theo `max(32, ceil(body_token_count * 0.30))` ([pyramid_planner.py](file:///home/tuantb/textsum_book/src/phase1_process/pyramid_planner.py#L78)). Với các chunk ~300–500 token, `0.30 * body_token_count` chỉ ra ~90–150 token — quá chật cho văn phong diễn giải của Qwen3-4B, nên gần như chắc chắn bị cắt ở lần gọi đầu và phải gọi lại lần 2 ở mức trần `480` token.

### 5. Chi phí request & thời gian chạy cao (~93 phút/ca trên T4)
- **Hiện tượng thực tế:**
  - Trung vị **5.596s/ca** khi chạy song song 8 luồng trên Transformers FP16 (gấp ~14,5× thời gian của `map768` là 386s).
- **Nguyên nhân gốc rễ:**
  - `Checker` bị lỗi ở một số batch nhưng vẫn chạy vòng `Refiner` tối đa 3 lần × nhiều mục, mỗi lần Refiner sửa 1 mục lại kích hoạt `_assess()` **kiểm tra lại toàn bộ tất cả các mục từ đầu** (kể cả những mục không hề thay đổi!), làm số lượt gọi Checker tăng theo cấp số nhân (`50–63` calls/ca).
  - Trong `summary_check.json` / `quality.py`, các mục không đổi nội dung sau vòng Refiner hoàn toàn có thể dùng lại kết quả Checker đã xác minh của chính `section_text` đó thay vì gọi lại model.

---

## Nhóm P2 — Hạ tầng & Nghiệm thu (Chưa hoàn thành theo kế hoạch)

1. **Chưa có `vLLM` chạy khớp driver CUDA của máy và chưa cài `Marker` (`marker_single`):**
   - Server hiện tại phải chạy qua backend Transformers HTTP tạm ([backend.py](file:///home/tuantb/textsum_book/benchmarks/qwen3_t4/backend.py)), chậm hơn vLLM ở chế độ phục vụ production.
   - PDF scan chưa chạy được OCR thật (2 test tích hợp vẫn `skipped`).
2. **Hồ sơ context vẫn là `provisional`:**
   - Đã chạy thăm dò Needle `48/48` (`100%` tới 4.096 token với `replicas=1`), nhưng chưa chạy `--confirm` (`>= 20` replica/ô) và chưa nghiệm thu tập held-out **≥ 20 mẫu/thể loại** cho 3 thể loại.
3. **Phase 3 `polisher` chưa được kiểm chứng trên đầu ra thật qua cổng Summary:**
   - Do `0/9` ca qua được `SUMMARY_TO_FINISH`, bước biên tập giọng văn và xuất bản cuối của Phase 3 trên đầu ra sinh thật từ Qwen3-4B mới chỉ kiểm thử trên fixture/compact mock chứ chưa có ca end-to-end thật đạt `FINISH_COMPLETE`.

---

## Thứ tự xử lý đề xuất cho vòng lặp tiếp theo

1. **Sửa 4 điểm ở Checker (`quality.py`):** bỏ ví dụ `REQ_01` khi `requirements=[]`; cho phép cache kết quả Checker theo `(section_id, hash(section_text))` trong vòng Refiner (giảm ngay ~50–70% số lượt gọi); hạ batch tối đa xuống `2–3` câu hoặc thêm 1 lần retry khi JSON parse lỗi; nới nhẹ chuẩn hóa đối chiếu quote (khoảng trắng/dấu ngoặc kép/dấu gạch nối).
2. **Sửa kiểm soát độ dài (`compose` / `constraint_compiler`):** truyền ngân sách còn lại động cho các mục sau trong `QUICK_OVERVIEW`/`SYNTHESIZED_STRUCTURE` và bổ sung hướng dẫn giới hạn từ chặt hơn khi vượt `max_words`.
3. **Sửa prompt `outline_v2` & sàn `reserved_output_tokens` L1:** bỏ ép tiếng Việt cho tài liệu tiếng Anh và nâng sàn tối thiểu L1 từ `32` lên ~`160–192` token để tránh cắt hàng loạt ở lần gọi đầu.
4. **Chạy lại `benchmarks/qwen3_t4` (`pyramid`)** để kiểm chứng mục tiêu đầu tiên: kéo tỷ lệ `FINISH_COMPLETE` từ `0/9` lên dương và giảm thời gian chạy xuống mức hợp lý trước khi sang bước `--confirm` và held-out.
