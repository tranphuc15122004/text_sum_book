# Thiết kế pyramid thích nghi theo ngân sách context

**Trạng thái triển khai.** Ma trận offline của Process v2 đạt 54/54 ca bàn giao trên sáu sách, ba mode và ba định dạng. Summary v2 đã có executor thích nghi, Checker/Refiner, report và phục hồi handoff; mốc 1–4 được kiểm thử offline. OCR với Marker, hiệu chuẩn Qwen3-4B và so sánh trên tập giữ lại vẫn chờ nghiệm thu. [Kế hoạch và kết quả kiểm thử](../Implementation/adaptive_pyramid_plan.md) · [Trạng thái Phase 2](../Implementation/phase2_summary_plan.md)

[Ví dụ từng bước từ sáu node con đến bản nháp L4](./adaptive_pyramid_walkthrough.md) · [Thuật toán Phase 2](./phase2_summary_algorithm.md) · [Kế hoạch triển khai pyramid](../Implementation/adaptive_pyramid_plan.md) · [Quy trình đánh giá model](../Implementation/adaptive_pyramid_evaluation.md)

Các thành phần đã có trong `src/phase1_process/pyramid_planner.py`, `src/phase2_summary/` và `src/evaluation/pyramid_context.py`. Hồ sơ do runner tạo luôn mang trạng thái `provisional`; chỉ được chuyển sang `calibrated` sau khi qua cổng dữ liệu và đánh giá tại tài liệu quy trình.

## 1. Quyết định kiến trúc

- **Process** chia tài liệu sạch thành L0 và lập kế hoạch ban đầu dựa trên yêu cầu người dùng và hồ sơ context của model.
- **Summary** tạo các bản tóm tắt L1, kiểm tra lại ngân sách với đầu ra thực tế và thêm lượt gộp cho từng nhánh khi cần. Một chương dài có thể cần nhiều lượt hơn một chương ngắn.

```mermaid
flowchart LR
    P["Process lập kế hoạch từ L0 và hồ sơ model"] --> L1["Summary tạo L1"]
    L1 --> B{"Prompt bước kế tiếp vừa ngân sách?"}
    B -- "Có" --> C["Soạn từng mục và lắp bản nháp L4"]
    B -- "Vượt" --> M["Chia nhóm và gộp nhánh cần thiết"]
    M --> B
```

Planner tiếp tục gộp theo ngân sách trên từng nhánh cho đến khi prompt đích vừa giới hạn. Mỗi lượt phải giảm số node con. Nếu không còn nhóm nhiều node nào có thể gộp mà vẫn giữ trọn nguồn, job ghi lỗi cấu hình/model để xử lý.

| Phương án | Quyết định |
| --- | --- |
| Chọn tuyến bằng số chương và số chunk | Giữ làm baseline để so sánh và đọc lại các job cũ. |
| Lập kế hoạch bằng token và ngưỡng chất lượng đo được | Chọn cho bản thích nghi. Cho phép kiểm tra trước, tái lập và giải thích vì sao mỗi nhánh cần thêm tầng. |
| Để model tự quyết định cấu trúc thực thi | Mode 3 có thể dùng model để đề xuất chủ đề. Python kiểm soát nhóm nguồn, ngân sách và số lượt gộp. |

`L4` là tên của bản nháp toàn sách đã lắp ghép. Số lượt gộp được ghi riêng trong kế hoạch. Một node ở lượt sau có thể nhận cả bản đã gộp và node lẻ được chuyển tiếp từ lượt trước.

## 2. Ngân sách từng node

Một hồ sơ model được định danh bằng model, revision, tokenizer và revision, hash của chat template và phiên bản prompt của từng tác vụ. Lưu cấu hình sinh, giới hạn endpoint và đường dẫn đến kết quả đánh giá. Hồ sơ chứa các cặp giới hạn `(max_input_tokens, max_new_tokens)` đã đo riêng cho `extract`, `merge` và `compose`. Nghĩa của `max_input_tokens` là số token của **toàn bộ prompt đã render**. Một cấu hình tạm để thử planner phải ghi `provisional`. Mặc định hiện tại chỉ đổi sau khi hồ sơ đã hiệu chỉnh qua cổng nghiệm thu. Khi v2 được chọn mà hồ sơ thiếu hoặc lệch model/template, trả lỗi cấu hình `5` trước khi gọi model.

Với mỗi request, chọn một cặp giới hạn phù hợp với tác vụ và độ dài đầu ra cần thiết. Nếu đo được nhiều cặp, dùng mức đầu ra nhỏ nhất vẫn chứa được các ý cần giữ của node. Ngân sách đầu vào thực tế là:

```text
input_cap = min(profile.max_input_tokens, endpoint_context - reserved_output_tokens)
actual_input_tokens = tokenize(render_chat(messages, add_generation_prompt=True))
actual_input_tokens <= input_cap
reserved_output_tokens <= profile.max_new_tokens
```

Đếm cả chỉ dẫn, yêu cầu người dùng, metadata, nguồn được tải và phần ngữ cảnh nối. Các phép cộng token của từng thành phần chỉ dùng để ước lượng. Ngân sách đầu ra phải chứa cả cấu trúc phản hồi và danh sách tham chiếu. Giữ riêng ngân sách từ của bản cuối do constitution quy định.

**L0 và L1.** Process ghép các khối nguồn theo thứ tự trong một chương đến khi prompt đầy đủ chạm giới hạn. Nó ưu tiên ranh giới tiểu mục hoặc đoạn. V2 hiện tạo một node L1 cho mỗi chunk L0.

Khi có nhiều bảng, công thức hoặc dữ kiện phải giữ, phần ngữ cảnh còn lại cho văn xuôi giảm. Process chia bảng lớn theo hàng và lặp tiêu đề. Với công thức hoặc hàng bảng vượt trần, Process lưu nguồn nguyên văn riêng và giữ tham chiếu để xác minh.

**Các lượt gộp.** Runtime đếm prompt đã render và tải vận hành của nhóm: số node con trực tiếp, số nguồn bảo vệ duy nhất và số yêu cầu duy nhất. Nếu profile có retention cell đã đo bao phủ input và tải đó, runtime chọn mức output nhỏ nhất còn vừa endpoint; nếu chưa có cell, profile `provisional` dùng fallback theo token kèm cảnh báo. Đây là proxy có thể kiểm toán, không phải số đo đầy đủ về mọi mệnh đề ngữ nghĩa. Việc hiệu chuẩn model thật và xác nhận held-out vẫn là cổng mở. [Quy trình hiệu chuẩn](../Implementation/adaptive_pyramid_evaluation.md#2-đo-ngưỡng-theo-tác-vụ)

Các ID nguồn đầy đủ luôn được giữ trong metadata của node. Prompt `extract` nhận chính xác danh sách ref của chunk. Prompt `merge`/`compose` chỉ đưa trực tiếp tối đa 8 ID mỗi nhóm ref; nếu nhiều hơn, prompt nhận số lượng và chỉ dẫn rằng danh sách đầy đủ nằm trong metadata, đồng thời chỉ sao chép ID xuất hiện nguyên văn trong summary con. Ref deferred vẫn không được xem là đã xác minh. Giới hạn này ngăn danh sách ref lớn lấn ngân sách bằng chứng; phiên bản prompt được tăng để profile cũ không được dùng nhầm.

**L4.** Mode 1 có bốn mục cố định. Mode 2 giữ đủ chương, theo thứ tự nguồn. Mode 3 lập 4–7 đề mục theo thiết kế Summary và ánh xạ mỗi đề mục về nguồn. Process lập kế hoạch tới các node dùng để dựng outline. Summary tạo các node soạn mục sau khi outline hợp lệ. Nếu bản cuối dài hơn ngân sách đầu ra một request, sinh từng mục rồi lắp ghép theo thứ tự. Các đoạn nối và mở đầu/tổng kết, nếu có, dùng chung ngân sách toàn bài.

### Ngân sách từ của bản cuối

Giữ khoảng độ dài toàn bài theo đặc tả triển khai Process và thứ tự ưu tiên hiện có. Mức tối thiểu kỹ thuật là một đơn vị độ dài cho mỗi mục bắt buộc. Nâng mức này lên khi có nội dung phải chép nguyên văn và có thể đếm trước. Phân bổ phần còn lại theo trọng số dựa trên token nguồn và ý bắt buộc, làm tròn theo phần dư lớn nhất, dùng thứ tự nguồn khi bằng nhau. Phân bổ hai lượt. Tổng mức dưới bằng cận dưới khả thi của toàn bài, sau đó phân bổ phần chênh đến cận trên để có cận trên từng mục. Mọi mức dự trù cho mở đầu/tổng kết thuộc cùng phép tính. Mode 3 chỉ gán budget từng mục sau khi có outline.

Nếu cận dưới toàn bài thấp hơn tổng mức tối thiểu cần cho các mục nhưng cận trên vẫn đủ, điều chỉnh khoảng khả thi dùng để phân bổ và ghi lý do. Nếu cận trên do người dùng đặt thấp hơn số từ tối thiểu cần để có đủ các mục, ghi xung đột trong constitution và trả lỗi độ dài `1`. Nếu người dùng chọn đơn vị token, phân bổ và kiểm tra toàn bài bằng token, ghi rõ đơn vị. Budget từ lúc đó chỉ dùng để hướng dẫn, còn Checker đếm lại văn bản hoàn chỉnh bằng tokenizer. Dữ kiện hoặc bảng cần chép toàn văn được tính vào độ dài đầu ra theo cùng quy tắc của Checker.

## 3. Thuật toán lập tuyến

### Chọn bước đích

Bước đích là công việc tiếp theo cần đủ bằng chứng, chẳng hạn soạn một mục hoặc lập dàn ý. V2 thử dùng trực tiếp các node đã có. Với Mode 2, bước đích là soạn mục của từng chương. Với Mode 3, một đề mục có thể lấy nguồn từ nhiều chương.

### Tạo một lượt gộp

1. **Duyệt node con theo thứ tự nguồn.** Mở nhóm với node đầu tiên. Với mỗi node tiếp theo, dựng thử prompt gộp của nhóm hiện tại cộng node mới.
2. **Chốt nhóm khi vượt cận.** Nếu thêm node mới làm prompt quá dài, dùng nhóm đang vừa để tạo node cha. Mở nhóm tiếp theo bằng node chưa được thêm. Ví dụ, `m1` nhận `[n1, n2, n3]` và `m2` nhận `[n4, n5, n6]`. Một nhóm chỉ có một node được chuyển tiếp.
3. **Thay danh sách node đang chờ.** Mỗi nhóm từ hai node trở lên được thay bằng một bản tóm tắt cha. Node cha giữ `child_ids` và các ID nguồn. Lượt kế tiếp thử dùng các node cha cùng những node lẻ được chuyển tiếp. [Ví dụ có sơ đồ và phép tính](./adaptive_pyramid_walkthrough.md)

### Lặp hoặc soạn mục

- **Khi lập kế hoạch**, Process dùng đầu ra ước lượng của các node con để chọn nhóm và dự trù ngân sách.
- **Khi thực thi**, Summary dựng prompt từ đầu ra thực tế. Nếu vừa cận, nó thực hiện bước đích. Nếu vượt cận, nó tính tiếp lượt gộp cho nhánh đó, ghi lý do và dùng lại kết quả có cùng fingerprint. Nếu một lượt không thể giảm số node mà vẫn giữ đủ nguồn, Summary báo lỗi thực thi.
- **Khi đầu ra dài hoặc bị cắt**, Summary có thể soạn một mục qua nhiều request. Client giữ `finish_reason`; phản hồi `length` được thử lại một lần ở mức output tối đa cho phép. Merge bị cắt tiếp thì được chia nhóm lại; operation khác hoặc nhánh không còn cách chia hợp lệ sẽ báo lỗi thay vì chuyển nội dung bị cắt xuống tầng sau.

Các ca kiểm thử gồm sách có 24 chương ngắn, sách có một chương dài hơn hẳn các chương còn lại và chương nhiều bảng làm thay đổi kích thước L0. Mỗi ca đếm token của prompt hoàn chỉnh để kiểm tra tuyến dự kiến.

## 4. Hợp đồng bàn giao

| Tệp | Chủ sở hữu và nội dung |
| --- | --- |
| `00_ACTIVE_LEDGER.md` | Process. Sau khi hoàn tất, ghi `current_seam=PROCESS_TO_SUMMARY`, `pyramid_plan_version` và fingerprint hồ sơ cho v2. |
| `01_TASK_CONSTITUTION.md` | Process. Ràng buộc bất biến, đơn vị độ dài ưu tiên, chương bắt buộc theo mode và tham chiếu kế hoạch ban đầu. |
| `pyramid/L0_chunks/`, `pyramid/L0_sources/` | Process. Chunk sạch với `content_char_count` trong YAML và bảng/công thức truy xuất được theo ID nguồn. |
| `pyramid/L2_chapters/` | Process. Tệp nguồn chương sạch và danh sách L0 của chương, được ghi cho cả v1 và v2. |
| `pyramid/chapter_manifest.json` | Process. ID, nhãn và thứ tự chương, cờ suy ra, danh sách L0 và tham chiếu nguồn. Có thể truy xuất văn bản chương qua L0 và các tệp nguồn liên quan. |
| `pyramid/pyramid_plan.json` | Process. Kế hoạch bất biến `schema_version: 2`, đính kèm hồ sơ model, node, cạnh và reason của quyết định tuyến. |
| `pyramid/execution_plan.json` | Summary. Kế hoạch đang áp dụng, revision tăng dần, fingerprint kế hoạch Process, lý do điều chỉnh và liên kết đến kết quả đã có. |
| `pyramid/L1_chunk_summaries/`, `pyramid/reductions/`, `pyramid/L4_drafts/` | Summary. Lưu đầu ra L1, kết quả mọi lượt gộp và bản nháp L4. L4 có thể lắp từ nhiều kết quả theo mục. |

Mỗi node khai báo `node_id`, `operation` (`extract`, `merge`, `compose`, `assemble`), `child_ids`, `source_chunk_ids` và `chapter_ids` theo thứ tự, `protected_source_refs`, `deferred_source_refs` và `requirement_ids`. Node gọi model có thêm `prompt_version`, `input_cap`, `estimated_input_tokens` và `reserved_output_tokens`. Kết quả ghi `actual_input_tokens`, `actual_output_tokens` và tham chiếu nguồn. Việc điền danh sách nguồn đã đối chiếu thuộc kế hoạch Checker. Bước lắp bản nháp dùng Python để ghép các mục thành phần.

ID node ổn định trong cùng một kế hoạch. Cache/resume đối chiếu fingerprint của nội dung cục bộ, đầu ra con, hồ sơ model, prompt và budget. Validate trước publish và khi đọc lại: đồ thị không chu trình, tham chiếu tồn tại, đủ L0 trong phạm vi bàn giao, đủ mục theo mode, nguồn hoãn thuộc tập nguồn bảo vệ và không thể được coi là đã xác minh chỉ vì đã chuyển tiếp ID. Một nguồn có thể được dùng lại làm bằng chứng ở nhiều mục. Việc dùng lại bằng chứng không thay đổi phạm vi nguồn của mục hay thứ tự của mode 2.

Process mặc định tạo v1. Để dùng `SummaryOrchestrator`, tạo handoff bằng `Settings(pyramid_plan_version=2, pyramid_context_profile_path=...)`. Summary kiểm tra phiên bản trong ledger và đọc constitution, manifest, plan cùng các chunk L0. Process ghi kế hoạch và ledger vào staging trước khi công bố thư mục job. Chạy lại với cùng đầu vào và cấu hình sẽ kiểm tra handoff đã lưu. Khi đổi phiên bản hoặc hồ sơ, dùng job ID mới. Process vẫn có thể đọc lại job v1.

Process khi chạy lại job và Summary khi nhận bàn giao dùng chung bộ đọc L0. Bộ đọc đối chiếu `content_char_count` với vị trí của dòng `## Preserved Source References` để giữ nguyên nội dung có heading lồng nhau. Với artifact cũ thiếu trường đếm, bộ đọc tìm dòng đánh dấu cuối cùng. Nếu ranh giới phần thân sai, Process trả mã `5` kèm tên tệp và Summary dừng trước khi gọi model. Phép kiểm tra xác nhận ranh giới và độ dài phần thân. [Bộ đọc L0](../../src/memory/static_memory.py)
