# Kế hoạch triển khai pyramid thích nghi

[Đặc tả Process–Summary](../System_desigh/adaptive_pyramid_design.md) · [Quy trình đánh giá Qwen3-4B](./adaptive_pyramid_evaluation.md)

Mục tiêu là bàn giao kế hoạch có ngân sách từng node từ Process, thực thi được trong Summary và so sánh chất lượng với hai baseline hiện có. Giai đoạn đầu dùng Python, Pydantic, tokenizer Qwen, vLLM và các fixture trong repo.

## Tình trạng hiện tại

- Process v2, handoff có manifest/plan, lập tuyến theo token và Summary v2 đã triển khai. Độ sâu gộp thích nghi theo prompt đích và phải giảm số node sau mỗi lượt. Chọn bằng `Settings(pyramid_plan_version=2, pyramid_context_profile_path=...)`; mặc định vẫn là v1.
- Runner Needle-in-a-Haystack, fixture xác định, báo cáo theo nhóm và xuất hồ sơ provisional đã triển khai. Chưa chạy đo trên endpoint Qwen3-4B thật, chưa khóa checklist sách và chưa chạy tập giữ lại.
- Vì vậy chưa có ngưỡng nào được nghiệm thu là `calibrated`, chưa đổi mặc định, và chưa kết luận adaptive pyramid đạt chất lượng hơn baseline.
- Xác minh offline sau khi đồng nhất bộ đọc L0. Bộ test đạt **112 passed, 2 skipped** và `compileall` thành công. Hai bài tích hợp cần Marker thật và endpoint Qwen3-4B/vLLM.

## 1. Chốt ràng buộc độ dài và schema

**Mã:** `src/models/schemas.py`, `src/phase1_process/constraint_compiler.py`, `src/config/settings.py`. **Kiểm thử:** `test/test_process_regressions.py`, `test/test_pyramid_plan.py`.

- [x] Bổ sung schema `ModelContextProfile`, `PyramidNodePlan`, `PyramidPlan` và `PyramidExecutionPlan`. Tách giới hạn context, ngân sách đầu ra từng request và ngân sách chiều dài bản cuối.
- [x] Thêm cấu hình chọn v1/v2 và hồ sơ model. Kiểm tra model/tokenizer revision, chat template và phiên bản prompt; ghi `provisional` vào plan/ledger. Giữ v1 mặc định.
- [x] Phân bổ ngân sách từ/token theo trọng số với phép làm tròn ổn định, gồm mode 3 sau khi outline hợp lệ.
- [x] Kiểm thử 10, 19 và 80 chương, 4 mục mode 1, override khoảng 900 từ, cận tổng và lỗi `1`; kiểm thử mode 3 với outline 4 và 7 mục.

**Điều kiện qua mốc:** Schema từ chối budget âm, phiên bản không hỗ trợ và hồ sơ khai calibrated nhưng thiếu tác vụ. Phân bổ cho mỗi mục có cận khả thi và tổng khớp constitution theo đơn vị ưu tiên.

## 2. Tách chapter manifest và ổn định handoff

**Mã:** `src/memory/static_memory.py`, `src/phase1_process/orchestrator.py`. **Kiểm thử:** `test/test_phase1_process.py`, `test/test_process_regressions.py`.

- [x] Thêm writer/reader cho `pyramid/chapter_manifest.json`, truy vết L0 và cập nhật ledger v2.
- [x] Đưa phiên bản và fingerprint hồ sơ vào nhận dạng job v2. Ghi artifact vào staging trước khi công bố thư mục job. Process hỗ trợ đọc lại job v1.
- [x] Kiểm tra tham chiếu chunk, thứ tự, resume, xung đột profile và handoff mode 1/2/3.
- [x] Dùng chung bộ đọc L0 để Process khi chạy lại job và Summary khi nhận bàn giao cùng phát hiện độ dài phần thân sai. Ca hồi quy kiểm tra cả artifact thiếu trường đếm ký tự.

**Điều kiện qua mốc.** Process có thể đọc lại job v1. Summary yêu cầu job v2 và dùng manifest để xác định thứ tự chương và nguồn.

## 3. Dựng phép đo context

**Mã mới:** `scripts/evaluate_pyramid_context.py`, `test/test_pyramid_evaluation.py`. Lưu manifest/chấm mẫu trong `data/eval/pyramid/`. Báo cáo và hồ sơ theo từng lần chạy trong thư mục đầu ra do người chạy chỉ định.

- [x] Tái sử dụng tokenizer để đếm prompt; cố định seed/ID; hỗ trợ fixture Needle và endpoint vLLM qua CLI.
- [x] Kiểm tra vị trí dữ kiện, exact match, giới hạn endpoint, mẫu số theo nhóm và khả năng lặp lại với đáp án giả lập.
- [ ] Khóa checklist medium/book-scale, chạy Qwen3-4B thật và tập giữ lại; chỉ sau đó mới xét hiệu chuẩn hồ sơ.

**Điều kiện qua mốc:** Có báo cáo lặp lại được. Nếu chưa có endpoint thì chỉ ghi kết quả runner/fixture và xuất cấu hình tạm cho mục 4.

## 4. Lập kế hoạch trong Process

**Mã:** `src/phase1_process/pyramid_planner.py` (mới), `src/phase1_process/chunker.py`, `src/phase1_process/orchestrator.py`, `src/llm/token_budget.py`. **Kiểm thử:** `test/test_pyramid_plan.py`, `test/test_token_budget.py`.

- [x] Dùng chung prompt builder và phép đếm token; đếm chính xác prompt L0 đã có, ước lượng node chưa sinh, điều chỉnh target chunk theo kích thước chương và mật độ bảng/công thức.
- [x] Dựng tuyến giữ thứ tự nguồn, thêm lượt gộp theo nhu cầu của từng nhánh và kiểm tra điều kiện giảm số node; hỗ trợ chuyển tiếp node và mode 3 outline handoff.
- [x] Suy ra độ sâu merge từ node khi plan thiếu trường tổng hợp; từ chối Process plan và execution plan khai độ sâu nhỏ hơn node sâu nhất.
- [x] Kiểm tra đồ thị, phạm vi nguồn và ngân sách khi lập plan. Đối chiếu manifest, plan và artifact đã lưu khi chạy lại job hoặc bàn giao sang Summary.
- [x] Kiểm thử prompt vượt trần, nguồn deferred, tái lập kế hoạch nhánh, recovery và Process v2 cho cả ba mode bằng fixture offline.
- [x] Kiểm thử topology 24 chương ngắn, một chương dài lệch nhánh, và sách dài ở mode 1/3 cần hơn hai lượt gộp; ghép với kiểm tra giảm chunk target theo mật độ bảng/công thức và bảo toàn bảng vượt trần.

**Điều kiện qua mốc:** Cùng đầu vào và hồ sơ tạo cùng kế hoạch. Các request L1 dựng sẵn vừa giới hạn, đủ toàn bộ nguồn và thứ tự chương. Qua cả ba fixture với tuyến kỳ vọng.

## 5. Thực thi trong Summary và nghiệm thu

**Mã mới:** `src/phase2_summary/orchestrator.py`, `src/phase2_summary/pyramid_executor.py`, `test/test_adaptive_pyramid_summary.py`.

- [x] Summary thực thi theo phụ thuộc, dựng outline/map trước khi soạn mode 3, đếm lại prompt với đầu ra con thật, replan nhánh vượt trần và lắp nhiều request L4.
- [x] Kiểm thử đầu ra con phình, cache fingerprint, tái lập kế hoạch vượt hai lượt gộp, mode 2, outline 4–7 mục và trạng thái nguồn deferred.
- [x] Sửa parser handoff L0 để dùng độ dài nội dung đã ghi metadata, giữ được heading lồng nhau và xác thực ranh giới footer; metadata cũ tiếp tục đọc bằng cách tách tại marker tham chiếu nguồn.
- [x] Chặn context window, output budget và input budget theo `Settings` runtime trước khi lập kế hoạch Process.
- [x] Cho planner và Summary tăng số lượt gộp theo kích thước prompt thực tế, dừng nếu một lượt không làm giảm số node; ghi đúng độ sâu đã lập kế hoạch/thực thi.
- [x] Sửa nhận diện mục lục in có số trang La Mã và header `CONTENTS` lặp lại; fixture Financial Derivatives kiểm tra entry ở nhiều trang TOC.
- [x] Chạy `python -m pytest -q -rs` sau khi đồng nhất bộ đọc L0, đạt 112 passed, 2 skipped. `python -m compileall -q src test scripts` thành công.
- [x] Chạy lại ma trận Process v2 offline với tokenizer Qwen cục bộ và cận đầu vào 2.048 token của profile provisional. **54/54 ca** tạo job, chạy lại và nạp L0 từ Summary thành công trên sáu sách × ba mode × TXT/Markdown/PDF. Độ sâu gộp lớn nhất là bốn lượt.
- [x] Chạy Needle-in-a-Haystack dry-run gồm 120 prompt, với bốn mức input và hai mức output; tokenizer đếm được prompt nhưng có 0 ca gọi model/được chấm, nên không có accuracy hay ngưỡng calibrated.
- [ ] Chạy Summary với Qwen3-4B/vLLM thật, nghiệm thu Marker thật và so sánh ba tuyến trên tập giữ lại. Cổng này là điều kiện chuyển profile sang calibrated và cân nhắc đổi mặc định.

**Điều kiện qua mốc:** Có kết quả so sánh trên cùng bộ dữ liệu. Có thể giải thích việc thêm/bỏ tầng qua budget và log. Hệ thống kiểm chứng mọi request bằng prompt thực tế. Phạm vi PDF scan chỉ được nghiệm thu sau ca Marker thật.
