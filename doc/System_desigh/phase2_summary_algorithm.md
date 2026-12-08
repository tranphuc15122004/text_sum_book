# Đặc tả thuật toán tóm tắt Phase 2

Phase 2 nhận văn bản đã chia chunk và kế hoạch từ Process v2. Nó tạo bản tóm tắt cho từng chunk, gộp theo ngân sách của từng nhánh, rồi soạn và ghép các mục thành bản nháp toàn sách. [Ví dụ có sơ đồ](./adaptive_pyramid_walkthrough.md)

**Trạng thái triển khai.** Luồng Summary v2 hiện có executor theo token, chọn nhóm merge theo hồ sơ retention, giữ bảng/công thức nguyên văn, Checker/Refiner, báo cáo kiểm tra và cổng `needs_review`. Các mốc 1–4 đã được triển khai và kiểm thử offline. Mốc 5 còn mở: chưa có kết quả đo trên endpoint Qwen3-4B và tập sách giữ lại, nên profile vẫn phải là `provisional`. [Kế hoạch và trạng thái Phase 2](../Implementation/phase2_summary_plan.md)

[Quyết định điều phối Python và điều kiện xem xét LangGraph](#7-điều-phối-và-vận-hành)

## 1. Đầu vào và cách gọi các tầng

| Đầu vào trong thư mục job | Phase 2 dùng để làm gì |
| --- | --- |
| `00_ACTIVE_LEDGER.md` | Xác định job Process v2, kiểm tra trạng thái bàn giao và hồ sơ context. |
| `01_TASK_CONSTITUTION.md` | Đọc mode, yêu cầu `REQ_*`, quy tắc giữ bảng và công thức, khoảng độ dài và đơn vị ưu tiên của bản cuối. |
| `pyramid/chapter_manifest.json` | Xác định thứ tự chương, phạm vi từng mục và các chunk thuộc từng chương. |
| `pyramid/L0_chunks/`, `pyramid/L0_sources/` | Đọc văn bản nguồn và truy xuất nguyên văn bảng, công thức qua các tham chiếu. |
| `pyramid/pyramid_plan.json` | Đọc đồ thị dự kiến, giới hạn theo tác vụ, cấu hình model và ngân sách từng node. |

`SummaryOrchestrator.run(job_dir)` kiểm tra handoff trước khi thực thi. Process giữ kế hoạch ban đầu. Summary lưu thay đổi khi chạy vào `pyramid/execution_plan.json`. [Hợp đồng Process–Summary](./adaptive_pyramid_design.md#4-hợp-đồng-bàn-giao)

| Cách gọi | Ý nghĩa |
| --- | --- |
| **L0** | Chunk văn bản nguồn do Process tạo. |
| **L1** | Bản tóm tắt đầu tiên của một chunk L0. |
| **L2, L3** | Tên cho bản tóm tắt chương và cụm chương trong thiết kế ban đầu. Khi mô tả v2, dùng *lượt gộp 1, lượt gộp 2…* để chỉ độ sâu thực tế. |
| **L4** | Tên bản nháp toàn sách sau khi ghép các mục. Mỗi mục có thể đi qua số lượt gộp khác nhau. |

## 2. Thuật toán v2 theo token

### Tạo L1 và chọn bước đích

1. Chạy các node theo quan hệ phụ thuộc trong kế hoạch. Mỗi chunk L0 có một node `extract` tạo L1. Prompt mang nội dung chunk, ngữ cảnh chương, yêu cầu người dùng và tham chiếu nguồn.
2. Xác định bước đích và các bản con thuộc phạm vi của bước đó. Bước đích có thể là gộp, lập dàn ý hoặc soạn mục. Một node cha chỉ chạy sau khi có kết quả của các node con.
3. Dựng prompt từ đầu ra con thực tế và đếm bằng tokenizer cùng chat template của model. Prompt gồm chỉ dẫn, nội dung bản con, nhãn, yêu cầu và tham chiếu được đưa vào. Cận đầu vào là giá trị nhỏ nhất trong cận hồ sơ của tác vụ, cận của node nếu có và context endpoint trừ token dành cho đầu ra. Ngân sách này áp dụng cho một request. [Công thức ngân sách](./adaptive_pyramid_design.md#2-ngân-sách-từng-node)

### Gom nhóm và lặp khi vượt cận

1. **Thử bước đích.** Nếu prompt vừa cận, thực hiện bước đó. Nếu vượt cận, duyệt các node con theo thứ tự hiện tại đã được xác định từ nguồn.
2. **Thử thêm từng node.** Dựng prompt gộp cho nhóm hiện tại cộng node mới. Nếu vẫn vừa cận gộp, giữ node trong nhóm. Nếu vượt, chốt nhóm hiện tại và dùng node mới để mở nhóm kế tiếp.
3. **Tạo một node cha cho mỗi nhóm từ hai node trở lên.** Nhóm chỉ có một node được chuyển tiếp. Mỗi node cha ghi `child_ids` theo thứ tự, phạm vi chương và hợp của các ID chunk nguồn. Một node cha có thể nhận cả bản đã gộp và node được chuyển tiếp.
4. **Thử lại bằng kết quả mới.** Thay mỗi nhóm bằng node cha hoặc node lẻ, dựng lại prompt bước đích và lặp nếu cần. Một lượt gộp phải giảm số node đang chờ. Nếu một node vượt cận gộp khi đứng riêng hoặc mọi nhóm đều chỉ có một node, ghi lỗi thực thi cho bước đang xử lý.

Process lập tuyến ban đầu dựa trên đầu ra ước lượng. Summary kiểm tra lại trước khi gọi model và ghi revision cùng lý do khi phải thêm lượt gộp. Nó có thể dùng lại bản đã lưu nếu nội dung prompt, model, phiên bản prompt và ngân sách khớp fingerprint. [Thực thi khi vượt cận](../../src/phase2_summary/pyramid_executor.py)

### Soạn và ghép bản nháp

| Mode | Cách xác định các mục |
| --- | --- |
| 1 · `quick_overview` | Soạn bốn mục tổng quan từ các bản đại diện cho toàn sách. |
| 2 · `book_structure` | Soạn một mục cho mỗi chương theo thứ tự. Mỗi chương có tuyến gộp riêng. |
| 3 · `synthesized_structure` | Lập dàn ý 4–7 mục. Mỗi mục trỏ đến các chương liên quan. Kiểm tra dàn ý bao phủ các chương nguồn và kết thúc bằng đại ý hoặc thông điệp. Sau đó phân bổ độ dài và soạn từng mục. |

Nếu một mục cần đầu ra dài hơn ngân sách của một request, Phase 2 có thể soạn thành nhiều phần. Ghép các mục theo thứ tự và ghi tham chiếu L0. Sau khi ghép, đếm lại văn bản nhìn thấy theo đơn vị trong constitution, đồng thời kiểm tra số mục. [Ngân sách độ dài bản cuối](./adaptive_pyramid_design.md#ngân-sách-từ-của-bản-cuối)

## 3. Chọn nhóm theo khả năng giữ ý

Một nhóm chỉ được chấp nhận khi **prompt vừa cận** và **mức đầu ra có phép đo retention bao phủ tải nhóm**. `PyramidExecutor` áp dụng quy tắc này cho cả merge node có sẵn từ Process lẫn node phát sinh khi replan.

1. **Tính tải vận hành của nhóm.** Runtime đếm số node con trực tiếp, số đường dẫn `protected_source_refs` khác nhau và số `REQ_*` khác nhau trong nhóm. Nó cũng dựng và đếm chính xác prompt merge bằng tokenizer/runtime template. Tải này là proxy cấu trúc, không phải bộ đếm số mệnh đề ngữ nghĩa thực có trong sách.
2. **Chọn mức đầu ra đã đo.** Profile có `output_token_levels` và các ô retention gồm `max_input_tokens`, `max_required_units`, `output_tokens`, `observed_recall`, `sample_count`, `max_fan_in`, `max_protected_references` và `max_requirements`. Runtime chỉ dùng ô có đủ cả ba chiều tải merge; kết quả từ cấu hình khác nhau không được gộp chung. Runtime chọn mức đầu ra nhỏ nhất có cận input và tải đơn vị đủ bao phủ nhóm, recall tối thiểu 95%, đồng thời còn vừa endpoint context.
3. **Gom nhóm thích nghi.** Khi nhóm vượt prompt cap hoặc không có ô retention bao phủ, executor chốt nhóm trước đó, giữ thứ tự nguồn và thử tiếp với nhóm nhỏ hơn. Node đơn lẻ được chuyển tiếp. Nếu không thể giảm nhánh mà vẫn vừa cận, executor báo lỗi thay vì bỏ nguồn. Trong profile `provisional`, ô chưa đo được dùng đường token fallback kèm cảnh báo; profile `calibrated` không được dùng fallback này.
4. **Ghi quyết định và kiểm tra đầu ra.** `execution_plan.json` lưu `child_ids`, token input ước tính, tải đơn vị, mức output chọn và lý do. Kết quả có `finish_reason`; `length`/`max_tokens` được thử lại một lần với mức tối đa đã đo. Nếu merge vẫn bị cắt, executor chia nhóm lại rồi chạy lại. Các operation khác thất bại nếu vẫn bị cắt ở mức tối đa.

Runner Needle tạo dữ liệu merge với fan-in, số tham chiếu bảo vệ và số yêu cầu thay đổi độc lập. Mỗi đơn vị được gắn với một dữ kiện tổng hợp để chấm JSON theo đúng bộ key và giá trị đầy đủ; khớp một phần chuỗi không được tính đúng. Kết quả bị cắt (`finish_reason=length` hoặc `max_tokens`) được tính sai và lưu cùng lý do kết thúc. Profile chỉ ghi ô có tối thiểu 20 mẫu cho đúng một hình dạng tải và recall từ 95%; nó vẫn được xuất ở trạng thái `provisional` cho đến khi tập giữ lại được nghiệm thu. Không suy rộng ô ngoài grid đã chạy.

Hồ sơ ghi theo phiên bản model, tokenizer và prompt. Phase 2 so khớp model, revision, tokenizer, revision tokenizer và chat-template hash của runtime với Process profile; mismatch dừng Summary. Nếu profile còn `provisional` nhưng runtime không công bố một số định danh, Summary ghi cảnh báo. Các định danh runtime cũng nằm trong node-cache fingerprint để không tái sử dụng kết quả sinh bởi model hoặc template khác. Khi chưa có số đo cho cổng giữ ý, luồng thử nghiệm vẫn dùng cổng token và ghi hồ sơ `provisional`. Ngưỡng cho một tác vụ chỉ được dùng sau khi qua phép đo giữ ý và kiểm tra trên tập sách giữ lại. [Quy trình hiệu chuẩn](../Implementation/adaptive_pyramid_evaluation.md#2-đo-ngưỡng-theo-tác-vụ)

## 4. Kiểm tra và sửa bản nháp

1. **Kiểm tra bằng Python.** Kiểm tra số mục theo mode, mục rỗng, độ dài hiển thị theo constitution và phạm vi nguồn theo manifest. Lỗi cấu trúc, độ dài và yêu cầu không đạt là `blocking`.
2. **Đối chiếu nguồn.** Checker nhận bản nháp, tóm tắt node cha, L1, chunk L0 và các file bảng/công thức có liên quan trong giới hạn prompt. Chỉ `pyramid/L0_chunks/...` hoặc nguồn bảo vệ `pyramid/L0_sources/...` được chấp nhận làm đường dẫn nguồn đã xác minh; file tóm tắt trung gian chỉ là ngữ cảnh. Nguồn `deferred` được mở lại từ job và đối chiếu. Báo cáo ghi yêu cầu, đường dẫn, locator tùy chọn và finding theo section.
3. **Kiểm tra độ phủ bản nháp và claim.** Checker phải phân loại mọi câu hoặc đoạn văn bản có thể chỉnh sửa thành đơn vị đánh giá, echo lại chính xác nội dung và đánh dấu có claim thực tế hay không. Mỗi claim phải trỏ về `draft_unit_id`; mọi đơn vị được đánh dấu là có claim phải có ít nhất một claim được liệt kê. Python chặn đơn vị bị thiếu, lặp, lạ hoặc bị sửa; claim không gắn đơn vị; và đơn vị có claim nhưng không có claim tương ứng. Các phần quá dài được chia tiếp thành mảnh nhỏ hơn để vừa prompt. Báo cáo lưu `draft_units` cùng `claims`, vì vậy có thể truy ngược claim về đúng câu hoặc mảnh văn bản đã kiểm tra.
4. **Kiểm tra nguồn cho từng claim.** Mỗi claim có trạng thái và quote nguyên văn. Python kiểm tra đường dẫn đã được cấp cho đúng lần gọi và quote xuất hiện nguyên văn trong nội dung nguồn gửi model. Claim không hỗ trợ, quote sai, citation không được cấp hoặc thiếu độ phủ làm kết quả `blocking`. Kiểm tra chuỗi xác nhận citation có thật trong evidence đã gửi; việc quote có thực sự hàm ý claim vẫn là phán đoán ngữ nghĩa của model và phải được đo trên model thật.
5. **Vừa giới hạn prompt.** Section dài được chia thành các lô theo đoạn, câu rồi mảnh nhỏ hơn khi cần; bộ ghép lô đo lại prompt sau mỗi lần thêm nội dung. Mỗi lô phải còn ít nhất một nguồn được phép nếu nguồn có sẵn. Bảng dài được rút gọn thành tiêu đề và các hàng liên quan trong prompt Checker; khối được xuất trong draft vẫn được đối chiếu nguyên văn với file gốc, nên phần rút gọn không làm thay đổi đầu ra.
6. **Giữ khối nguyên văn.** Khi constitution yêu cầu giữ bảng/công thức, executor ghép nội dung từ file nguồn đúng một lần vào mục phù hợp. Refiner không viết lại khối có marker này; sau mỗi lượt hệ thống gắn lại đúng byte văn bản trước khi kiểm tra lại độ dài và nội dung.
7. **Sửa từng mục lỗi.** Tối đa ba lượt sửa mỗi mục. Refiner nhận finding cùng nguồn, viết lại phần tóm tắt có thể chỉnh sửa; sau đó Checker chạy lại trên toàn bộ bản ghép. Chọn theo số blocker, số yêu cầu chưa xác minh, rồi sai lệch độ dài; nếu không tốt hơn thì giữ bản trước.
8. **Cổng bàn giao.** Báo cáo còn blocker thì ledger ở `SUMMARY_REVIEW` với `needs_review`. Không còn blocker nhưng có cảnh báo thì `completed_with_warning`; không có finding thì `completed`. Profile `provisional` tự tạo cảnh báo nên chưa thể báo `passed`.

## 5. Đầu ra và trạng thái bàn giao

| Artifact | Nội dung |
| --- | --- |
| `pyramid/L1_chunk_summaries/`, `pyramid/reductions/` | Bản trung gian, route fingerprint, token và `finish_reason`; cache chỉ dùng khi fingerprint khớp. |
| `pyramid/execution_plan.json` | Route thực thi, node động, revision, nguồn, tải retention và lý do replan. |
| `pyramid/L4_drafts/L4_draft_v1.md`, `L4_draft_v2.md` | Bản đầu và bản được Checker chọn nếu Refiner cải thiện nội dung. Khối bảng/công thức được giữ nguyên theo constitution. |
| `pyramid/summary_check.json` | `schema_version`, `quality_version`, verdict, độ dài/cấu trúc, đơn vị bản nháp đã rà soát, claim, yêu cầu, nguồn, findings, hash handoff, hash kế hoạch và hash draft. |
| `00_ACTIVE_LEDGER.md`, `03_PROGRESS_AND_STRIKES.md` | Lưu trạng thái, đường dẫn report/draft và `summary_check_sha256`; ledger được ghi sau report và progress để làm mốc công bố. |

Summary chỉ chuyển ledger sang `FINISH` sau khi đã ghi draft, report Checker và progress. Draft có blocker ở lại `SUMMARY_REVIEW`; lỗi thực thi ở lại `SUMMARY`. Hợp đồng của Phase 2 dừng ở report và draft đã chỉ định. Phase 3 nhận gói bàn giao hợp lệ để xuất `pyramid/FINAL_SUMMARY.md`; chi tiết triển khai nằm trong [thiết kế Phase 3](./phase3_finish_design_19_11_26.md) và [kế hoạch Phase 3](../Implementation/phase3_finish_plan.md).

### Hợp đồng báo cáo Checker

`pyramid/summary_check.json` là báo cáo của **bản nháp được chọn**. JSON dùng `schema_version=1`. Báo cáo và các tham chiếu được đọc từ thư mục job. Đây là hợp đồng hiện được ghi và kiểm tra bởi Summary v2.

| Trường | Nội dung |
| --- | --- |
| `quality_version`, `draft_path`, `draft_sha256` | Phiên bản checker, đường dẫn tương đối và SHA-256 của toàn bộ byte tệp Markdown, gồm cả metadata. |
| `process_plan_fingerprint`, `process_handoff_sha256`, `execution_revision`, `execution_plan_sha256` | Định danh plan Process, hash các artifact Process v2, revision tuyến Summary và SHA-256 của `execution_plan.json`. |
| `verdict` | `passed`, `passed_with_warning` hoặc `needs_review`, tính từ kết quả kiểm tra và các lỗi còn mở. |
| `length`, `structure_passed`, `requirements` | Độ dài hiển thị có `unit`, `minimum`, `maximum`, `actual`; trạng thái `REQ_*` là `verified`, `unsupported` hoặc `missing`. |
| `draft_units` | Từng câu hoặc mảnh văn bản có thể chỉnh sửa theo section; lưu `unit_id`, exact `draft_quote` và cờ `contains_factual_claims`. Đây là bằng chứng Checker đã rà toàn bộ phần văn bản được giao. |
| `claims` | Từng claim theo section, `draft_unit_id` liên kết claim với câu/mảnh đã rà, trạng thái `supported`/`unsupported`, đường dẫn nguồn và quote nguyên văn đã kiểm tra. |
| `verified_sources` | Đường dẫn chunk L0 hoặc file bảng/công thức đã mở, mã yêu cầu nếu có và locator tùy chọn. |
| `findings` | `severity`, `code`, `message`, `section_id`, `requirement_id` và `source_refs`. |

Tham chiếu chỉ được đưa vào `verified_sources` khi Checker đã nhận đúng nội dung nguồn; đường dẫn đến L1/reduction không được tính là citation. Mọi đơn vị bản nháp phải được trả lại đúng một lần với nội dung khớp chính xác. Mỗi đơn vị có claim phải có claim gắn bằng `draft_unit_id`; claim không thể đứng ngoài một đơn vị đã rà. Claim chỉ được giữ là `supported` nếu đường dẫn nằm trong tập được cấp, quote xuất hiện nguyên văn trong đoạn gửi Checker và cũng là một chuỗi liên tục trong artifact nguồn gốc. Quy tắc này ngăn các đoạn được rút gọn rồi nối lại tạo thành quote chưa từng tồn tại trong nguồn. Các cổng Python xác nhận độ phủ và tính toàn vẹn của citation; model vẫn chịu trách nhiệm phân loại câu nào mang thông tin thực tế và phán đoán claim có thực sự được nguồn hàm ý hay không. Phần đánh giá ngữ nghĩa cần nghiệm thu trên model thật. Sai cấu trúc, vượt khoảng độ dài, yêu cầu chưa xác minh, độ phủ bản nháp thiếu, claim thiếu/không hỗ trợ, quote sai hoặc citation không được cấp là `blocking`. Verdict phải khớp với severity của findings: có finding chặn thì `needs_review`, chỉ có cảnh báo thì `passed_with_warning`, không có finding thì `passed`. `passed_with_warning` chỉ áp dụng khi mọi kiểm tra bắt buộc đã qua và chỉ còn cảnh báo.

Ví dụ báo cáo của một bản đã qua kiểm tra. Các mã SHA-256 dưới đây là giá trị minh họa.

```json
{
  "schema_version": 1,
  "draft_path": "pyramid/L4_drafts/L4_draft_v2.md",
  "draft_sha256": "61a02d9ca8835f954d899037993e97515d89f5389a9cf18da8db87e9148d2ab4",
  "process_handoff_sha256": "03bf8ab52c5e773aab83a1bceeb013d995e56631569eb47b35a95e3c6261bb63",
  "process_plan_fingerprint": "0cb7550a1d5080369d21cf43a225261bf22f59088ac76294a3a1ff20b835f894",
  "execution_revision": 3,
  "execution_plan_sha256": "47000eda19b708f8ba42123d40d1bb05b3a9876c85021d218ef8be81ae114da4",
  "quality_version": "quality_v5",
  "verdict": "passed",
  "length": {"unit": "words", "minimum": 200, "maximum": 450, "actual": 320},
  "structure_passed": true,
  "draft_units": [
    {
      "section_id": "L4_chapter_01",
      "unit_id": "L4_chapter_01:batch-001:unit-001",
      "draft_quote": "The chapter links the policy change to the measured outcome.",
      "contains_factual_claims": true
    }
  ],
  "claims": [
    {
      "section_id": "L4_chapter_01",
      "draft_unit_id": "L4_chapter_01:batch-001:unit-001",
      "claim": "The chapter links the policy change to the measured outcome.",
      "status": "supported",
      "evidence": [
        {"source_ref": "pyramid/L0_chunks/L0_chunk_0001.md", "quote": "The measured outcome followed the policy change."}
      ]
    }
  ],
  "requirements": [{"requirement_id": "REQ_01", "status": "verified"}],
  "verified_sources": [
    {
      "requirement_id": "REQ_01",
      "source_path": "pyramid/L0_sources/table_0001.md",
      "locator": {"row": "Total", "column": "Units"}
    }
  ],
  "findings": []
}
```

### Trạng thái và cách công bố bàn giao

| Kết quả | Trạng thái trong ledger | Hành vi |
| --- | --- | --- |
| Qua kiểm tra | `completed`, `SUMMARY_TO_FINISH` | Ghi `summary_check_path` và `summary_revision` cùng trạng thái `FINISH`. Finish nhận bản nháp do báo cáo chỉ định. |
| Qua kiểm tra, còn cảnh báo nhẹ | `completed_with_warning`, `SUMMARY_TO_FINISH` | Bàn giao cùng cảnh báo. Cảnh báo phải xuất hiện trong báo cáo. Hồ sơ `provisional` dùng cho luồng thử nghiệm. |
| Sửa hết lượt và còn lỗi bắt buộc | `needs_review`, `SUMMARY_REVIEW` | Ghi `summary_check_path` và giữ `current_phase=SUMMARY`. Lưu bản tốt nhất cùng lỗi để xử lý tiếp. |
| Lỗi thực thi | `failed`, `SUMMARY` | Giữ ở Summary để chẩn đoán hoặc chạy lại. Ghi nguyên nhân lỗi. |

1. **Summary giữ khóa của job.** Sau khi chọn bản nháp, ghi `execution_plan.json`, bản nháp được chọn, báo cáo và nhật ký. Dùng cách ghi tệp tạm rồi thay thế của `StaticMemoryManager` cho từng tệp. [Cách ghi tệp hiện có](../../src/memory/static_memory.py)
2. **Cập nhật ledger sau cùng.** Khi các tệp đã ghi đủ, cập nhật ledger để công bố trạng thái và đường dẫn báo cáo. Nếu tiến trình bị ngắt trước bước này, các tệp trên đĩa giúp Summary phục hồi, còn trạng thái bàn giao vẫn lấy từ ledger.
3. **Kiểm tra lại package trước khi trả kết quả.** Summary xác minh hash report trong ledger, draft, execution plan, Process plan và handoff trước khi replay một package đã công bố. Nếu một artifact bị thay đổi hoặc thiếu, nó dừng với lỗi integrity.
4. **Chạy lại theo cùng định danh.** Package đã công bố được đọc lại mà không gọi model. Nếu tiến trình ngắt sau khi ghi report nhưng trước khi cập nhật ledger, Summary kiểm tra package đã chuẩn bị, bao gồm tính nhất quán giữa verdict và findings, rồi công bố lại mà không chạy Checker lần nữa. Ledger cũ chưa có hash report được kiểm tra lại trước khi công bố theo hợp đồng hiện tại.

Job Summary v2 cũ có thể chỉ có bản nháp và `SUMMARY_TO_FINISH`. Khi chạy qua orchestrator hiện tại, các job này được kiểm tra lại để tạo report theo hợp đồng trước khi công bố hoặc chuyển sang `SUMMARY_REVIEW`.

## 6. Chạy thử luồng hiện có

Chạy các ca luồng offline từ thư mục repo. Chúng dùng client giả lập để kiểm tra thực thi, số lượt gộp, phạm vi nguồn và cách soạn các mục.

```bash
python -m pytest -q test/test_pyramid_plan.py test/test_adaptive_pyramid_summary.py
```

Khi có tokenizer và endpoint tương ứng với hồ sơ context, ứng dụng có thể đi qua hai phase như sau. Ví dụ dùng `offline=True` ở Process để dùng bộ quy tắc phân loại và tokenizer cục bộ. Summary gọi endpoint qua client được truyền vào.

```python
from pathlib import Path

from src.config.settings import Settings
from src.llm.token_budget import HuggingFaceTokenCounter
from src.llm.vllm_client import SharedVLLMClient
from src.models.schemas import ProcessInput, SummaryMode
from src.phase1_process.orchestrator import process_document
from src.phase2_summary.orchestrator import SummaryOrchestrator


def summarize_book(file_path: Path, job_id: str, profile_path: Path, base_url: str) -> str:
    settings = Settings(
        offline=True,
        pyramid_plan_version=2,
        pyramid_context_profile_path=profile_path,
    )
    request = ProcessInput(job_id=job_id, file_path=str(file_path), mode=SummaryMode.BOOK_STRUCTURE)
    processed = process_document(request, settings=settings)
    if not processed.success or processed.job_dir is None:
        raise RuntimeError(processed.error_message or "Process did not produce a handoff.")

    counter = HuggingFaceTokenCounter.from_settings(settings)
    client = SharedVLLMClient(
        base_url=base_url,
        model=settings.model_name,
        model_revision=settings.model_revision,
    )
    return SummaryOrchestrator(counter, client).run(processed.job_dir).final_text
```

Ví dụ dùng model và revision mặc định của `Settings`. `base_url` là địa chỉ vLLM đến `/v1`. `profile_path` phải trỏ đến hồ sơ của cùng model, tokenizer và chat template đã có sẵn. Hồ sơ `provisional` cho phép chạy thử và kết quả giữ cảnh báo. [Cách tạo hồ sơ chạy thử](../Implementation/adaptive_pyramid_evaluation.md#5-chạy-runner-đã-triển-khai)

## 7. Điều phối và vận hành

**Chọn bộ điều phối Python hiện có cho Phase 2.** `SummaryOrchestrator.run(job_dir)` là điểm vào. `PyramidExecutor` quản lý phụ thuộc, dựng prompt, gộp và dùng lại kết quả. Checker và Refiner nhận dữ liệu qua cùng hợp đồng thư mục job. Giữ `ChatClient` và bộ đếm token dưới dạng giao diện tiêm vào để chạy với client giả lập hoặc vLLM. [Điểm vào Summary](../../src/phase2_summary/orchestrator.py) · [Bộ thực thi](../../src/phase2_summary/pyramid_executor.py)

| Việc cần điều phối | Thành phần chịu trách nhiệm |
| --- | --- |
| Chọn số node con, cận token, thứ tự nguồn và số lượt gộp | Planner và executor bằng Python. |
| Sinh L1, bản gộp, dàn ý, mục L4 và đề xuất sửa | Model qua client hiện có. |
| Giới hạn đồng thời và thử lại lỗi vận chuyển | Client vLLM. Cấu hình hiện có giới hạn một request mỗi cặp endpoint/model trong một tiến trình. |
| Xác minh kết quả, chọn bản nháp và công bố bàn giao | Checker và orchestrator. Ledger là điểm công bố, fingerprint dùng để khôi phục và đối chiếu. |

**Xem xét LangGraph khi có nhu cầu** dừng để người duyệt kiểm tra, lưu checkpoint điều phối qua nhiều phiên chạy hoặc tích hợp với nền tảng LangGraph của đội nhận. Khi đó thử ở ranh giới các phase. Trạng thái của lớp điều phối có thể giữ `job_id`, bước và đường dẫn gói bàn giao. Thuật toán chia nhóm, bằng chứng và kiểm tra vẫn gọi các thành phần Python đã có. Nếu dùng cơ chế dừng và tiếp tục, thao tác cập nhật ledger và công bố bản nháp phải chịu được việc chạy lại. [LangGraph Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [LangGraph Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
