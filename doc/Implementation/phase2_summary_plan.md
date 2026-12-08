# Kế hoạch triển khai Phase 2 Summary

**Mục tiêu** là tạo bản tóm tắt đúng phạm vi, đúng độ dài và truy được về nguồn. Mỗi nhánh tự chọn số node con và số lượt gộp trong giới hạn của model. Phase 2 bàn giao bản nháp cùng kết quả kiểm tra cho Finish. [Đặc tả thuật toán](../System_desigh/phase2_summary_algorithm.md) · [Ví dụ minh họa](../System_desigh/adaptive_pyramid_walkthrough.md)

**Trạng thái hiện tại (27/11/2026).** Mốc 1–4 đã được triển khai và kiểm tra offline, gồm handoff Process v2, pyramid thích nghi, bằng chứng, Checker/Refiner và phục hồi package. Checker tách một số mệnh đề phối hợp tiếng Anh và tiếng Việt thành đơn vị riêng, đồng thời bỏ các thông báo lược bớt do hệ thống chèn ra khỏi phần văn bản được phép dùng làm quote. Ngân sách đầu ra tuân theo cấu hình task; ước lượng JSON dự trù cả `verified_sources`, và phản hồi bị cắt được chia lại mà vẫn giữ đủ ngân sách cho từng lô. Quote giờ phải xuất hiện liên tục trong cả đoạn gửi Checker và artifact nguồn gốc, vì vậy các excerpt rời rạc ghép lại không đủ làm bằng chứng. Báo cáo xác thực verdict khớp severity của findings, và ledger lưu SHA-256 của report để phát hiện thay đổi sau khi công bố. Checker dùng `quality_v5` để các gói report `quality_v4` được kiểm tra lại theo quy tắc mới. Bảng/công thức vẫn được đối chiếu nguyên văn với tệp nguồn; khi không thể gửi mọi bảng vào prompt thì ghi cảnh báo thay vì báo lỗi chặn giả. Nguồn dài được rút thành các câu/đoạn liên quan nhưng vẫn giữ trích dẫn nguyên văn. Runtime clamp làm thay đổi cấu hình profile đã đo sẽ hạ trạng thái profile về `provisional`. Runtime Phase 2 kiểm tra danh tính model/tokenizer/template và đưa danh tính này vào cache fingerprint. Plan Process v2 cũ giữ nguyên fingerprint khi các trường profile mới còn ở giá trị mặc định. Toàn repository đạt **160 passed, 2 skipped**; hai ca skip cần Marker hoặc endpoint Qwen3-4B/vLLM đang chạy. Mốc 5 chưa nghiệm thu trên model thật hoặc tập sách held-out; profile vẫn là `provisional`.

**Nền tảng** gồm Process v2, planner theo token, executor Summary, Checker/Refiner và runner Needle-in-a-Haystack. Hợp đồng `SummaryOrchestrator.run(job_dir)` nhận trực tiếp thư mục job v2; kế hoạch Process là đầu vào bất biến, tuyến thực tế được ghi vào `pyramid/execution_plan.json`. [Trạng thái Process v2](./adaptive_pyramid_plan.md#tình-trạng-hiện-tại)

Khảo sát đề xuất dùng tuyến v2 theo token làm đường cơ sở, theo dõi nơi mỗi dữ kiện bị mất và kiểm tra trích dẫn ở mức đoạn hoặc khối nguồn. Các phép đo này là căn cứ để chọn cỡ nhóm theo tải dữ kiện. [Khảo sát sản phẩm và nghiên cứu](../System_desigh/phase2_summary_survey.md)

## Điều kiện bắt đầu triển khai

- Dùng Python 3.11+ và các dependency trong `pyproject.toml`. Chạy các mốc 1–4 với tokenizer và client giả lập. Công việc hiệu chuẩn ở mốc 5 cần Qwen3-4B/vLLM thật và checklist của tập sách giữ lại.
- Giữ `SummaryOrchestrator.run(job_dir)` và bộ điều phối Python hiện có. Theo hợp đồng, Summary nhận job Process v2. LangGraph là lựa chọn ở lớp điều phối ngoài khi có nhu cầu vận hành cụ thể. [Quyết định điều phối](../System_desigh/phase2_summary_algorithm.md#7-điều-phối-và-vận-hành)
- Dùng các ca hiện có làm đường cơ sở. `test_process_v2_publishes_valid_plan_and_manifest` đi qua Process và Summary theo thư mục job. `test_executor_replans_until_a_long_branch_fits_without_a_fixed_depth_limit` kiểm tra nhánh 128 node ở cấp executor. Ca 100 node của mốc 1 bổ sung một chương ngắn trong cùng tài liệu để kiểm tra tuyến của hai nhánh độc lập.

```bash
python -m pytest -q test/test_pyramid_plan.py test/test_adaptive_pyramid_summary.py test/test_vllm_integration.py -rs
```

## 1. Khóa hành vi gộp theo token

**Mã và kiểm thử.** `src/phase1_process/pyramid_planner.py`, `src/phase2_summary/pyramid_executor.py`, `test/test_pyramid_plan.py` và `test/test_adaptive_pyramid_summary.py`.

- [x] Thêm fixture Mode 2 có một chương ngắn và một chương gồm **100 node L1**. Dùng tokenizer và client giả lập có đầu ra xác định. Chọn ngân sách để chương ngắn soạn trực tiếp và chương dài thực sự cần nhiều hơn hai lượt gộp.
- [x] Dựng danh sách L0 với `chapter_id`, ID và thứ tự nguồn xác định, rồi kiểm tra manifest, cấu hình L1 và đầu ra của planner trước khi thực thi. Khi kiểm tra replan, dùng client trả bản L1 lớn hơn mức ước lượng cho nhánh dài. Dùng nhật ký request và `execution_plan.json` để đối chiếu tuyến đã chạy.
- [x] Kiểm tra mỗi lần gọi có prompt nằm trong cận, mỗi lượt gộp giảm số node, mọi chunk L0 của chương dài vẫn xuất hiện trong phạm vi nguồn của mục tương ứng và chương ngắn giữ tuyến trực tiếp.
- [x] Kiểm tra nhóm có số node con khác nhau, node lẻ được chuyển tiếp và nhánh báo lỗi khi chỉ còn nhóm một node mà prompt bước đích vẫn vượt cận. Kiểm tra điều này với kích thước bản con thật khi thực thi, cùng với tuyến ước lượng từ Process.

**Qua mốc khi** `python -m pytest -q test/test_pyramid_plan.py test/test_adaptive_pyramid_summary.py` đạt. Ca 100 node truy được từ mục cuối về đủ 100 chunk cùng đúng thứ tự nguồn.

## 2. Giữ và kiểm chứng bằng chứng của mỗi node

**Mã và kiểm thử.** `src/models/schemas.py`, `src/memory/static_memory.py`, `src/llm/pyramid_prompts.py`, `src/llm/vllm_client.py`, `src/phase2_summary/pyramid_executor.py`, `test/test_adaptive_pyramid_summary.py` và `test/test_vllm_integration.py`.

- [x] Đọc bảng và công thức qua tham chiếu đã có trong job. Giữ đường dẫn bằng chứng, yêu cầu liên quan, vị trí nguồn và trạng thái cần xác minh để Checker mở lại nội dung. Tham chiếu nguồn được deduplicate khi gộp.
- [x] Truyền bằng chứng bắt buộc vào prompt theo ngân sách và giữ metadata nguồn cho Checker. Bản nháp được kiểm tra với L0 và tệp nguồn bảo vệ, không chấp nhận summary trung gian làm citation đã xác minh.
- [x] Bổ sung `finish_reason` cho sinh Summary và giữ API chuỗi `chat()`. Thử lại một lần khi phản hồi bị cắt; nếu merge vẫn bị cắt thì chia nhóm lại, nếu không còn tuyến hợp lệ thì báo lỗi. So khớp model, revision, tokenizer, revision tokenizer và chat-template hash với hồ sơ Process; đưa các trường này vào cache fingerprint.
- [x] Kiểm tra bảo toàn nguyên văn bảng/công thức, citation và cache có fingerprint; kiểm tra cả finish reason không hoàn tất.

**Qua mốc khi** bản gộp vẫn truy được về nguồn sau nhiều lượt, và bản bị cắt được phát hiện trước khi dùng làm đầu vào cho node cha.

## 3. Chọn nhóm theo tải dữ kiện

**Mã và kiểm thử.** `src/models/schemas.py`, `src/phase1_process/pyramid_planner.py`, `src/phase2_summary/pyramid_executor.py`, `src/evaluation/pyramid_context.py` và `test/test_adaptive_pyramid_summary.py`.

- [x] Mở rộng profile theo tác vụ để lưu mức output, cận input và tải đơn vị đã đo; giữ tương thích profile cũ theo token và ràng buộc model/tokenizer/prompt.
- [x] Khi lập/replan merge, đếm prompt và tải vận hành (node con trực tiếp, nguồn bảo vệ duy nhất, yêu cầu duy nhất), chọn mức nhỏ nhất có ô đo phù hợp và còn trong context. Không có ô calibrated thì tách nhánh hoặc báo lỗi; profile provisional dùng token fallback có cảnh báo.
- [x] Kiểm thử profile giả lập với prompt gần bằng nhau nhưng tải đơn vị khác nhau, cùng kiểm tra profile runtime bị cắt theo giới hạn endpoint.
- [x] Lưu token, tải đơn vị, mức output, lý do từ chối và lý do replan trong execution plan.

**Qua mốc khi** cùng đầu vào và hồ sơ cho cùng cách nhóm, và mỗi quyết định tăng kích thước nhóm hoặc thêm lượt gộp đều truy được về giới hạn cụ thể. [Thiết kế chọn nhóm](../System_desigh/phase2_summary_algorithm.md#3-thiết-kế-chọn-nhóm-theo-khả-năng-giữ-ý)

## 4. Checker, Refiner và bàn giao Finish

**Mã và kiểm thử.** `src/phase2_summary/orchestrator.py`, `src/models/schemas.py`, `src/memory/static_memory.py` và các ca Summary theo job trong `test/test_adaptive_pyramid_summary.py`.

- [x] Chạy Checker và xuất report có cấu trúc, độ dài, từng đơn vị bản nháp, yêu cầu, claim, nguồn, findings và hash/fingerprint. Mọi câu/mảnh phải được phân loại và echo nguyên văn; mỗi claim gắn với một đơn vị. Claim được gắn đường dẫn nguồn cùng trích dẫn nguyên văn; trích dẫn không nằm trong phần bằng chứng đã gửi hoặc claim không được hỗ trợ sẽ chặn bàn giao.
- [x] Refiner sửa từng mục có blocker tối đa ba lượt, kiểm tra lại toàn bản và giữ ứng viên tốt nhất theo blocker, yêu cầu chưa xác minh, sai lệch độ dài.
- [x] Lưu execution plan, draft, report và progress trước ledger. Pass/warning đi tới `FINISH`; blocker giữ `SUMMARY_REVIEW/needs_review`.
- [x] Kiểm tra phát hiện đơn vị bản nháp thiếu/lặp/sai nội dung, claim thiếu hoặc không gắn đơn vị, citation sai/thiếu, quote không nguyên văn, block nguồn bị sửa và job legacy thiếu report. Section dài được chia thành các lô vừa ngân sách; bảng nguồn dài được rút gọn cho Checker nhưng vẫn so khối đầu ra nguyên văn. Kiểm tra hash lệch, package replay không gọi model và phục hồi khi report đã được ghi nhưng ledger chưa công bố.
- [x] Bao phủ nhánh trực tiếp L1→mục, nhiều lượt gộp, bảo toàn bảng/công thức nguyên văn và nội dung của các lô Checker không bị rơi.

**Qua mốc khi** trạng thái ledger, fingerprint bản nháp và báo cáo Checker khớp nhau. Luồng thành công bàn giao đúng phiên bản, luồng còn lỗi bắt buộc giữ đủ dữ liệu để xem xét. [Thiết kế Checker và đầu ra](../System_desigh/phase2_summary_algorithm.md#4-thiết-kế-kiểm-tra-và-sửa-bản-nháp)

## 5. Hiệu chuẩn và nghiệm thu trên model thật

**Runner và báo cáo.** `scripts/evaluate_pyramid_context.py`, `src/evaluation/pyramid_context.py`, `test/test_pyramid_evaluation.py` và báo cáo theo lần chạy. [Lệnh chạy và ngưỡng nghiệm thu](./adaptive_pyramid_evaluation.md)

- [ ] Chạy Needle-in-a-Haystack và bài thử giữ ý trên endpoint Qwen3-4B thật với checklist đã khóa; bao gồm grid fan-in, số nguồn bảo vệ và số yêu cầu.
- [ ] So sánh tuyến token, tuyến có cổng giữ ý và baseline trên dữ liệu/prompt giống nhau; lưu chất lượng, nguồn, mất ý đầu tiên, token, số request, độ sâu và thời gian. Đánh giá riêng ca 100 node, perturbation một dữ kiện và tập sách held-out.
- [ ] Nghiệm thu các cổng đã khóa trước; chỉ dùng `calibrated` sau khi lưu log model thật và kết quả held-out đạt ngưỡng trên đủ ba nhóm `general_fiction`, `political`, `math_technical` (mỗi nhóm tối thiểu 20 mẫu).

**Qua mốc khi** toàn bộ kiểm thử phục vụ Phase 2 và các cổng trên dữ liệu giữ lại đều đạt. Khi endpoint chưa có, kết quả chỉ xác nhận luồng offline và hồ sơ giữ trạng thái `provisional`. OCR PDF scan có quy trình nghiệm thu riêng ở Phase 1.

## Điều kiện bàn giao cho đội triển khai hoặc vận hành

| Thời điểm | Bằng chứng cần có |
| --- | --- |
| Bắt đầu triển khai | Đặc tả, mẫu chạy Process → Summary, ca kiểm thử đường cơ sở và kế hoạch năm mốc. |
| Bàn giao luồng thử nghiệm | Các mốc 1–4 qua kiểm thử. Có job mẫu với bản nháp, báo cáo Checker, tuyến thực thi và ví dụ phục hồi sau gián đoạn. |
| Nghiệm thu chất lượng | Mốc 5 qua cổng. Lưu hồ sơ model `calibrated`, log trên model thật và báo cáo tập sách giữ lại. |
