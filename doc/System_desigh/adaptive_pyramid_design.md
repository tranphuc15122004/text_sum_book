# Thiết kế pyramid thích nghi theo ngân sách context

**Trạng thái triển khai.** Ma trận offline của Process v2 đạt 54/54 ca bàn giao trên sáu sách, ba mode và ba định dạng. Kế hoạch sâu nhất có bốn lượt gộp. Summary v2 có kiểm thử thực thi riêng bằng client giả lập. OCR với Marker, hiệu chuẩn với Qwen3-4B và so sánh trên tập giữ lại vẫn chờ nghiệm thu. [Kế hoạch và kết quả kiểm thử](../Implementation/adaptive_pyramid_plan.md)

[Kế hoạch triển khai](../Implementation/adaptive_pyramid_plan.md) · [Quy trình đánh giá model](../Implementation/adaptive_pyramid_evaluation.md)

Các thành phần đã có trong `src/phase1_process/pyramid_planner.py`, `src/phase2_summary/` và `src/evaluation/pyramid_context.py`. Hồ sơ do runner tạo luôn mang trạng thái `provisional`; chỉ được chuyển sang `calibrated` sau khi qua cổng dữ liệu và đánh giá tại tài liệu quy trình.

## 1. Quyết định kiến trúc

Process lập kế hoạch từ tài liệu sạch, yêu cầu người dùng và hồ sơ context của model. Summary thực thi kế hoạch, kiểm tra lại ngân sách với đầu ra thực tế của các node con và điều chỉnh nhánh cần thiết. Độ sâu có thể khác nhau giữa các nhánh. Một cuốn sách ít chương nhưng có chương dài vẫn có thể cần nhiều bước gộp hơn cuốn sách có nhiều chương ngắn.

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

`L0` là nguồn. `L1` tóm tắt trực tiếp từ L0. Các lượt merge được thêm theo nhu cầu của từng nhánh. Một node merge có thể nhận đầu ra đã gộp cùng các node con được chuyển tiếp. Số lượt được ghi trong plan và phải tăng theo từng lượt. `L4` là bản nháp đã lắp ghép, có thể gồm nhiều request theo mục. Mỗi tầng trung gian cần thu gọn lượng đầu vào của công việc phía trên hoặc tạo một bản tóm tắt chương cần dùng cho mode 2.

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

**L0 và L1.** Thử ghép block theo thứ tự trong một chương đến khi prompt đầy đủ chạm giới hạn. Ưu tiên ranh giới tiểu mục hoặc đoạn. Khi có nhiều bảng, công thức hoặc dữ kiện phải giữ, phần ngữ cảnh còn lại cho văn xuôi sẽ giảm. Bảng lớn chia theo hàng và lặp tiêu đề. Công thức hoặc hàng bảng vượt trần được lưu nguyên văn và đánh dấu cần xác minh nếu liên quan đến yêu cầu. Node L1 có thể nhận một hoặc nhiều L0 liền kề trong cùng chương khi prompt đã render vừa ngân sách.

**L2 và L3.** Với cùng kiểu tác vụ, phân bổ đầu ra dựa trên số ý riêng biệt cần giữ và số mục/chương được đại diện. Ban đầu dùng ước lượng từ số tiểu mục, token nguồn, yêu cầu đã gắn nguồn và số bằng chứng được bảo vệ. Summary cập nhật ước lượng từ kết quả con thực tế. Đánh dấu yêu cầu chưa được định vị để Checker truy xuất bổ sung.

Các ID nguồn đầy đủ luôn được giữ trong metadata của node. Prompt `extract` nhận chính xác danh sách ref của chunk. Prompt `merge`/`compose` chỉ đưa trực tiếp tối đa 8 ID mỗi nhóm ref; nếu nhiều hơn, prompt nhận số lượng và chỉ dẫn rằng danh sách đầy đủ nằm trong metadata, đồng thời chỉ sao chép ID xuất hiện nguyên văn trong summary con. Ref deferred vẫn không được xem là đã xác minh. Giới hạn này ngăn danh sách ref lớn lấn ngân sách bằng chứng; phiên bản prompt được tăng để profile cũ không được dùng nhầm.

**L4.** Mode 1 có bốn mục cố định. Mode 2 giữ đủ chương, theo thứ tự nguồn. Mode 3 lập 4–7 đề mục theo thiết kế Summary và ánh xạ mỗi đề mục về nguồn. Process lập kế hoạch tới các node dùng để dựng outline. Summary tạo các node soạn mục sau khi outline hợp lệ. Nếu bản cuối dài hơn ngân sách đầu ra một request, sinh từng mục rồi lắp ghép theo thứ tự. Các đoạn nối và mở đầu/tổng kết, nếu có, dùng chung ngân sách toàn bài.

### Ngân sách từ của bản cuối

Giữ khoảng độ dài toàn bài theo đặc tả triển khai Process và thứ tự ưu tiên hiện có. Mức tối thiểu kỹ thuật là một đơn vị độ dài cho mỗi mục bắt buộc. Nâng mức này lên khi có nội dung phải chép nguyên văn và có thể đếm trước. Phân bổ phần còn lại theo trọng số dựa trên token nguồn và ý bắt buộc, làm tròn theo phần dư lớn nhất, dùng thứ tự nguồn khi bằng nhau. Phân bổ hai lượt. Tổng mức dưới bằng cận dưới khả thi của toàn bài, sau đó phân bổ phần chênh đến cận trên để có cận trên từng mục. Mọi mức dự trù cho mở đầu/tổng kết thuộc cùng phép tính. Mode 3 chỉ gán budget từng mục sau khi có outline.

Nếu cận dưới toàn bài thấp hơn tổng mức tối thiểu cần cho các mục nhưng cận trên vẫn đủ, điều chỉnh khoảng khả thi dùng để phân bổ và ghi lý do. Nếu cận trên do người dùng đặt thấp hơn số từ tối thiểu cần để có đủ các mục, ghi xung đột trong constitution và trả lỗi độ dài `1`. Nếu người dùng chọn đơn vị token, phân bổ và kiểm tra toàn bài bằng token, ghi rõ đơn vị. Budget từ lúc đó chỉ dùng để hướng dẫn, còn Checker đếm lại văn bản hoàn chỉnh bằng tokenizer. Dữ kiện hoặc bảng cần chép toàn văn được tính vào độ dài đầu ra theo cùng quy tắc của Checker.

## 3. Thuật toán lập tuyến

1. Process đo token và lập danh mục L0 theo thứ tự, ID chương, tiểu mục, đặc điểm bảng/công thức và nguồn nguyên văn. Tạo node L1 và ước lượng đầu ra từ budget đã chọn. Ghi cả trường hợp cần kiểm chứng nguồn.
2. Với từng tác vụ đích, thử dùng trực tiếp đầu ra đã có. Đối với mode 2, mỗi chương phải có đúng một mục đầu ra, nhưng chương có ít nguồn có thể đi từ L1 thẳng tới mục tương ứng. Mode 3 có thể dùng bằng chứng từ các chương khác nhau cho cùng một đề mục.
3. Khi một bước hợp nhất vượt ngân sách, gom các node con liên tiếp sao cho mỗi nhóm vừa giới hạn và có ít nhất hai node. Chuyển tiếp node còn lẻ. Ưu tiên nhóm trong cùng chương trước khi gộp liên chương. Tiếp tục tạo lượt gộp cho đến khi prompt đích vừa giới hạn. Các trường hợp nhiều cách gom ưu tiên ít lượt gọi, sau đó ít token, cuối cùng theo thứ tự nguồn.
4. Summary đếm lại prompt bằng văn bản thật trước khi gọi model. Nếu prompt vượt ngân sách, Summary gộp lại các nhóm bị ảnh hưởng, ghi lý do vào kế hoạch thực thi và dùng lại kết quả con có cùng fingerprint. Một mục đầu ra dài có thể được soạn qua nhiều request. Nếu việc gộp không thể giảm số node con, Summary báo lỗi thực thi. Đầu ra có số token đo được vượt mức đã dự trù tạo cảnh báo. Nhận diện đầu ra bị cắt theo `finish_reason` và thử lại với cặp ngân sách khác là phần thiết kế còn mở.

Ví dụ kiểm thử cấu trúc gồm 24 chương ngắn có thể bỏ lượt gộp trong chương, ba chương trong đó một chương dài cần gộp riêng, và một chương có nhiều bảng khiến kích thước L0 thay đổi khi tính bằng chứng. Phép kiểm tra phải dựa trên token đã render của fixture để tuyến mong đợi có thể tái lập.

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
| `pyramid/L1_chunk_summaries/`, `L2_chapter_summaries/`, `L3_cluster_summaries/`, `L4_drafts/` | Summary. L2 cấp chương dùng `L2_chap_*`. Nhóm dùng để gộp trung gian ở mọi lượt được lưu tại `pyramid/reductions/` cùng metadata về lượt gộp. L4 có thể lắp từ nhiều kết quả theo mục. |

Mỗi node khai báo `node_id`, `operation` (`extract`, `merge`, `compose`, `assemble`), `child_ids`, `source_chunk_ids` và `chapter_ids` theo thứ tự, `protected_source_refs`, `deferred_source_refs` và `requirement_ids`. Node gọi model có thêm `prompt_version`, `input_cap`, `estimated_input_tokens` và `reserved_output_tokens`. Kết quả ghi `actual_input_tokens`, `actual_output_tokens` và các nguồn đã xác minh. Node `assemble` chạy bằng Python và có nguồn từ các mục thành phần.

ID node ổn định trong cùng một kế hoạch. Cache/resume đối chiếu fingerprint của nội dung cục bộ, đầu ra con, hồ sơ model, prompt và budget. Validate trước publish và khi đọc lại: đồ thị không chu trình, tham chiếu tồn tại, đủ L0 trong phạm vi bàn giao, đủ mục theo mode, nguồn hoãn thuộc tập nguồn bảo vệ và không thể được coi là đã xác minh chỉ vì đã chuyển tiếp ID. Một nguồn có thể được dùng lại làm bằng chứng ở nhiều mục. Việc dùng lại bằng chứng không thay đổi phạm vi nguồn của mục hay thứ tự của mode 2.

Process mặc định tạo v1. Để dùng `SummaryOrchestrator`, tạo handoff bằng `Settings(pyramid_plan_version=2, pyramid_context_profile_path=...)`. Summary kiểm tra phiên bản trong ledger và đọc constitution, manifest, plan cùng các chunk L0. Process ghi kế hoạch và ledger vào staging trước khi công bố thư mục job. Chạy lại với cùng đầu vào và cấu hình sẽ kiểm tra handoff đã lưu. Khi đổi phiên bản hoặc hồ sơ, dùng job ID mới. Process vẫn có thể đọc lại job v1.

Process khi chạy lại job và Summary khi nhận bàn giao dùng chung bộ đọc L0. Bộ đọc đối chiếu `content_char_count` với vị trí của dòng `## Preserved Source References` để giữ nguyên nội dung có heading lồng nhau. Với artifact cũ thiếu trường đếm, bộ đọc tìm dòng đánh dấu cuối cùng. Nếu ranh giới phần thân sai, Process trả mã `5` kèm tên tệp và Summary dừng trước khi gọi model. Phép kiểm tra xác nhận ranh giới và độ dài phần thân. [Bộ đọc L0](../../src/memory/static_memory.py)
