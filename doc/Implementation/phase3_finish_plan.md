# Kế hoạch triển khai Phase 3 Finish

**Mục tiêu.** Nhận bản nháp đã qua Checker của Phase 2, biên tập và kiểm tra phần thay đổi, rồi xuất bản tóm tắt Markdown kèm mã trạng thái sản phẩm.

**Kiến trúc.** Dùng một bộ điều phối Python chạy trên cùng thư mục job với Process và Summary. Triển khai luồng xác minh và xuất bản bằng Python trước, sau đó bật biên tập bằng model theo từng mục.

**Nền tảng.** Python 3.11+, Pydantic, `markdown-it-py` cho phân tích cấu trúc Markdown dùng chung giữa Summary và Finish, pytest, bộ đếm token và `SharedVLLMClient` hiện có. Các mốc triển khai dùng fixture offline. Nghiệm thu trên model thật dùng cùng cấu hình vLLM đã nghiệm thu cho Summary. [Thiết kế Finish](../System_desigh/phase3_finish_design_19_11_26.md) · [Hợp đồng Summary](../System_desigh/phase2_summary_algorithm.md#5-đầu-ra-và-trạng-thái-bàn-giao)

**Trạng thái ngày 30/11/2026.** Phase 3 đã hoàn thành triển khai và kiểm thử offline theo bốn mốc dưới đây. Điểm vào ba phase, cổng xác minh, xuất bản/phục hồi và biên tập có kiểm tra đều có fixture dùng client giả lập. Rà soát hồi quy bao phủ heading inline code có dấu góc, fence trong danh sách/blockquote/code thụt lề/comment, payload nguồn lặp lại trong code, cổng `SUMMARY_REVIEW` tại điểm vào sản phẩm và telemetry của Checker khi endpoint timeout, cùng các ca polish, chia lô Checker, quy thuộc lỗi theo section và replay. Các ca Markdown mới kiểm tra backtick không ghép cặp, URL có backtick, dấu phân cách dòng Unicode, công thức trong văn xuôi, danh sách và blockquote, giá tiền, bảng GFM rộng trong blockquote và văn bản sát sau bảng. Toàn bộ suite hiện đạt `298 passed, 2 skipped`. Nghiệm thu bằng vLLM thật trên tập held-out chưa chạy; profile vẫn `provisional`, vì vậy kết quả offline chưa chứng minh chất lượng đầu ra model thật. [Kế hoạch Phase 2](./phase2_summary_plan.md)

## 1. Hợp đồng tích hợp

```mermaid
flowchart LR
    P["Process v2<br/>Tạo thư mục job"] --> S["Summary<br/>Chọn draft và ghi report"]
    S -->|"SUMMARY_REVIEW"| R["Giữ job ở Summary"]
    S -->|"SUMMARY_TO_FINISH"| V["Finish xác minh gói"]
    V -->|"Gói hợp lệ"| E["Biên tập theo mục<br/>Chuẩn hóa và kiểm tra"]
    V -->|"Gói thiếu hoặc sai"| B["Dừng trước khi gọi model"]
    E -->|"Đạt cổng cuối"| F["FINISH_COMPLETE<br/>Trả bản Markdown"]
    E -->|"Còn lỗi bắt buộc"| X["Ghi lỗi Finish<br/>Giữ gói Summary để chạy lại"]
```

**Điểm vào đề xuất** là `FinishOrchestrator(counter, client=None).run(job_dir: Path) -> FinishResult`. Khi có client, Finish thử biên tập bằng model. Khi truyền `None`, Finish chạy phần chuẩn hóa và kiểm tra xác định. Hai chế độ dùng cùng cổng đầu vào và đầu ra. Tầng gọi có thể tích hợp cả ba phase qua `summarize_book(request, *, settings, counter, client) -> FinishResult` trong `src/pipeline.py`.

| Đầu vào | Vai trò |
| --- | --- |
| `00_ACTIVE_LEDGER.md` | Chọn đường dẫn report, revision và hash của gói đã công bố. Đầu vào mới của Finish cần `SUMMARY_TO_FINISH`, với verdict `passed` hoặc `passed_with_warning`. |
| `pyramid/summary_check.json` | Chọn đúng `draft_path`, đọc nhận định, bằng chứng, yêu cầu đã xác minh và cảnh báo. Đối chiếu byte report với `summary_check_sha256` trong ledger. |
| Bản nháp được chọn, `pyramid/execution_plan.json` và gói Process v2 | Đối chiếu hash, revision và fingerprint. Dùng `output_node_ids` để xác định thứ tự các mục và phạm vi nguồn. |
| `01_TASK_CONSTITUTION.md` và `02_DOMAIN_GLOSSARY_AND_ARC.md` | Dùng mode, giọng văn, khoảng độ dài, yêu cầu đã lượng hóa và thuật ngữ. Có thể dùng gợi ý nhấn mạnh nếu gói đã cung cấp. |

### Đầu ra và trạng thái

| Artifact hoặc kết quả | Nội dung |
| --- | --- |
| `pyramid/FINAL_SUMMARY.md` | Markdown thuần của bản cuối. Đây là nội dung tầng gọi trả cho người dùng. |
| `pyramid/finish_check.json` | Báo cáo nội bộ với `schema_version=1`, `finish_version`, các trường tạo `input_sha256`, đường dẫn và SHA-256 bản cuối nếu đạt, kết quả kiểm tra theo mục, độ dài, cảnh báo và lỗi. |
| `00_ACTIVE_LEDGER.md` và `03_PROGRESS_AND_STRIKES.md` | Ghi một mục tiến độ Finish. Ledger lưu `finish_state` (`completed`, `completed_with_warning` hoặc `failed`), `finish_status_code`, `finish_check_path` và `finish_check_sha256` khi có report, cùng `final_summary_path` và `final_summary_sha256` khi đạt. Công bố bằng `current_phase=FINISH` và `current_seam=FINISH_COMPLETE`. |
| `FinishResult` | `job_id: str`, `status_code: StatusCode | None`, `final_path: Path | None`, `markdown: str | None`, `warnings: list[str]`, `error_message: str | None`. Tầng API tương lai ánh xạ kết quả này sang phản hồi của job. |

- **`2` hoặc `3`** chỉ trả khi bản cuối qua cổng. `3` giữ cảnh báo từ Process, Summary hoặc Finish, kể cả việc dùng lại đoạn đã duyệt sau khi bản biên tập bị loại.
- **`1`** khi bản dự phòng chỉ còn lỗi độ dài. **`5`** khi lỗi toàn vẹn, ghi tệp, model hoặc cổng bắt buộc khác khiến hệ thống không tạo được bản cuối hợp lệ. Các mã dừng sớm từ Process được truyền qua nguyên trạng.
- **`SUMMARY_REVIEW`** trả trạng thái chờ xử lý với `status_code=None` và `markdown=None` sau khi Finish xác minh report/draft/hash. Gói thiếu hoặc sai trả lỗi toàn vẹn thay vì bị coi là đang chờ hợp lệ. Giá trị `summary_status_code=3` vẫn là dữ liệu nội bộ của Summary.
- Giữ nguyên nghĩa của `run_state` và `status_code` trong ledger Process. Process kiểm tra `status_code=None` khi dùng lại handoff thành công. Finish ghi mã sản phẩm vào `finish_status_code`. [Bộ kiểm tra handoff của Process](../../src/phase1_process/orchestrator.py)

## 2. Các mốc triển khai

### Mốc 1. Đọc và xác minh gói Summary

**Tệp.** Tách phần đọc gói dùng chung vào `src/phase2_summary/handoff.py` và chuyển `src/phase2_summary/orchestrator.py` sang dùng bộ đọc đó. Thêm `src/phase3_finish/orchestrator.py` và các kiểu kết quả trong `src/phase3_finish/models.py`. Kiểm thử ở `test/test_phase3_finish.py` và chạy lại `test/test_pyramid_plan.py`.

- [x] Dùng fixture Process → Summary thật về lưu trữ, với client giả lập, để tạo gói hợp lệ. Thêm ca `needs_review`, sai hash report/draft/plan, sai revision, đường dẫn ngoài job và gói cũ thiếu hash report. Mỗi ca bị từ chối phải có số lần gọi model Finish bằng 0.
- [x] Tách bộ đọc gói để trả draft, report, execution plan và constitution từ dữ liệu đã xác minh. Băm và phân tích cùng một bản đọc của từng artifact. Kiểm tra đường dẫn trong job, trạng thái công bố, phiên bản report, sự nhất quán của verdict và fingerprint handoff Process. Finish gọi bộ đọc này trực tiếp. Bộ điều phối chuyển gói cũ thiếu hash qua luồng kiểm tra lại của Summary trước khi gọi Finish.
- [x] Bao phủ đường đọc gói Summary khi ledger đã mang trạng thái `FINISH_COMPLETE`. Khi gọi lại Summary, dùng gói đã công bố và giữ trạng thái Finish. Nếu gói không còn xác minh được, trả lỗi thay vì khởi động lại Summary trên cùng job đã xuất. Giữ hành vi phục hồi gói Summary đang chuẩn bị cho job cũ.

**Qua mốc khi** ca bàn giao hợp lệ đọc đúng revision và bản nháp đã chọn, còn mọi ca sai dừng trước khi biên tập. Dùng ca chuẩn bị report trước commit và ca replay hiện tại làm kiểm thử hồi quy. [Fixture bàn giao hiện có](../../test/test_pyramid_plan.py)

### Mốc 2. Chuẩn hóa Markdown và chặn sai lệch

**Tệp.** Thêm `src/phase3_finish/markdown.py` để tách mục, giữ khối nguồn và chuẩn hóa. Thêm `src/phase3_finish/validation.py` cho cổng cuối. Thêm fixture ở `test/test_finish_markdown.py`.

- [x] Tạo fixture cho cả ba mode, bảng bảo vệ có nhiều hơn sáu cột, công thức có `⇒`, code fence có dấu `$`, bảng cần đổi dạng và mục có marker thiếu/lặp. Ca giới hạn độ dài phải bao phủ đơn vị từ và token.
- [x] Tách các mục theo thứ tự `output_node_ids`. Giữ byte payload của khối nguồn từ bản nháp đã duyệt, theo thứ tự và vị trí từng mục. Khôi phục mỗi payload đúng một lần. Bỏ wrapper và nhãn đường dẫn job khi xuất. So hash payload sau khi ghép, báo lỗi nếu marker hoặc payload bị thiếu, lặp hay đổi chỗ.
- [x] Tạo một heading H1 từ tiêu đề sẵn có hoặc tiêu đề chung, giữ thứ tự và tên mục H2 cùng phân cấp H3. Chuyển `\(...\)` và `\[...\]` sang Markdown LaTeX ở vùng có thể sửa. Chuẩn hóa bảng ngoài khối bảo vệ. Với bảng vượt sáu cột hoặc lệch cấu trúc, chuyển thành danh sách khi vẫn bảo toàn được giá trị và quan hệ hàng/cột. Nếu cấu trúc không xác định được, báo lỗi định dạng để xem xét. Bỏ comment truy vết và kiểm tra token nội bộ theo mẫu cụ thể. Các vùng công thức, code và payload bảo vệ được nhận diện trước các phép biến đổi. [Thiết kế định dạng](../System_desigh/phase3_finish_design_19_11_26.md)
- [x] Thêm hồi quy cho tiêu đề nằm trong code fence, code có dòng trống, delimiter math không cân bằng, marker nội bộ, fence đóng có thụt lề, Setext H1 và bảng nguồn bảo vệ có escaped pipe. Nội dung code và payload nguồn được giữ nguyên, đồng thời vẫn được tính vào giới hạn độ dài.
- [x] Dùng cùng phép đếm với Phase 2, theo đơn vị và khoảng constitution chỉ định. Đếm trên Markdown thực tế giao cho người dùng, gồm cả payload bảo vệ. Khi bật biên tập, mục tiêu in nghiêng là 3–8% phần được phép định dạng, ưu tiên 1–2 câu hoặc mệnh đề ngắn mỗi mục. Lệch mục tiêu nhấn mạnh là cảnh báo.

**Qua mốc khi** bộ chuẩn hóa chạy hai lần cho cùng nội dung hiển thị, giữ nguyên payload và thứ tự mục, phát hiện Markdown hoặc LaTeX lỗi, và tuân đúng các cận từ/token kể cả ngay tại biên.

### Mốc 3. Công bố, phục hồi và nối cả ba phase

**Tệp.** Hoàn thiện `src/phase3_finish/orchestrator.py`, `src/phase3_finish/models.py` và điểm vào `src/pipeline.py`. Tái sử dụng khóa job và cơ chế tệp tạm, thay thế nguyên tử của repo. Kiểm thử tích hợp nằm trong `test/test_phase3_finish.py`.

- [x] Tạo ca Process → Summary → Finish offline. Kiểm tra trạng thái đạt, đạt kèm cảnh báo, dừng ở Summary, gói sai và lỗi độ dài Finish. Thêm ca ngắt sau khi ghi Markdown, ngắt sau khi ghi report, ledger vẫn lỗi ở lượt phục hồi, hai lượt gọi cùng job, file cuối bị đổi, runtime model lệch profile và Process/Summary được gọi lại sau Finish.
- [x] Trong khóa job, tính `input_sha256` từ hash report Summary, hash glossary, phiên bản thuật toán Finish, chế độ biên tập và cấu hình model/tokenizer/prompt khi chế độ đó dùng model. Dùng JSON canonical có tên trường rõ ràng để băm. Hash report Summary đã ràng buộc draft, execution plan và gói Process. Ghi Markdown, report, progress rồi ledger theo thứ tự. `FINISH_COMPLETE` mới là mốc cho tầng đọc kết quả. Lỗi Finish ghi tiến độ và mã trạng thái riêng, giữ gói Summary để xử lý lại.
- [x] Khi chạy lại job đã công bố, xác minh bản cuối và report theo hash trong ledger, cùng hash đầu vào đã ghi trong report. Đọc cấu hình của lần công bố từ report để có thể trả kết quả đã công bố mà không khởi tạo model. Nếu bị ngắt trước commit, phục hồi khi report xác nhận qua cổng, hash bản cuối khớp và `input_sha256` khớp với lần chạy hiện tại. Nếu report tạm không khớp cấu hình độ dài hiện tại, bỏ report tạm và xuất lại từ handoff Summary đã xác minh. Với gói chưa commit thiếu hoặc lệch artifact, chạy lại Finish sau khi xác minh gói Summary. Nếu gói đã công bố bị thay đổi, báo lỗi toàn vẹn. Giữ một mục nhật ký Finish qua các lần chạy lại.
- [x] Thêm điểm vào Python cho ba phase. Yêu cầu adaptive context profile và nâng cấu hình pipeline lên plan v2 trước khi gọi Process. Truyền nguyên mã dừng sớm. Sau khi Process trả thành công, route job theo bảng bên dưới. `SUMMARY_REVIEW` đi qua cổng đọc/xác minh handoff của Finish rồi mới trả trạng thái chờ; không gọi lại Summary hoặc model Finish. Gói thiếu hoặc sai hash trả lỗi toàn vẹn. API bất đồng bộ tiêu thụ `FinishResult` và trạng thái ledger khi được nối vào. [Giao thức API sản phẩm](../product_ana/19_11_26.md#43-giao-thức-api-bất-đồng-bộ-process-driven-async-api)

| Trạng thái job | Bước tiếp theo |
| --- | --- |
| `PROCESS_TO_SUMMARY` hoặc Summary lỗi thực thi có thể thử lại | Chạy Summary, đọc lại ledger và áp dụng các nhánh dưới. |
| `SUMMARY_REVIEW` | Xác minh report/draft/hash, rồi trả trạng thái chờ để tiếp tục review ở Summary; gói không hợp lệ trả lỗi. |
| `SUMMARY_TO_FINISH` | Gọi Finish. Với gói legacy thiếu hash hoặc dùng phiên bản Checker cũ, chạy lại Summary rồi đọc trạng thái mới trước. |
| `FINISH_COMPLETE` | Đọc và xác minh kết quả Finish đã công bố. |

**Qua mốc khi** có thể nhận bản Markdown cuối từ job mẫu với `client=None` ở Finish. Gói cuối đã công bố và gói phục hồi hợp lệ đều replay mà không gọi lại model. Chạy lại Process, Summary hoặc Finish không làm lùi job.

### Mốc 4. Biên tập theo mục và kiểm tra phần thay đổi

**Tệp.** Thêm `src/phase3_finish/polisher.py`, mở rộng `src/phase3_finish/validation.py` và nối vào orchestrator. Dùng `ChatClient`, `PromptTokenCounter` và logic xác minh claim hoặc quote của Summary. Kiểm thử ở `test/test_finish_polisher.py` và `test/test_phase3_finish.py`.

- [x] Dùng client giả lập trả các trường hợp sửa câu hợp lệ, đổi 10% thành 12%, đổi phủ định, bỏ ý bắt buộc, thêm nhận định, trả placeholder thiếu hoặc dư, bị cắt đầu ra và timeout. Thêm ca một mục dài phải chia đoạn cùng ca cả prompt tối thiểu vẫn vượt cận.
- [x] Gửi phần thân mục cùng giọng văn từ constitution, glossary liên quan và các nhận định đã duyệt. Chia theo đoạn rồi câu, giữ ID và thứ tự khi ghép. Chọn cận input/output cấu hình cho Finish. Trong lần thử đầu có thể dùng cận compose/check làm giới hạn kỹ thuật, và ghi rõ phép đo chất lượng Finish riêng. Đếm prompt đã render cộng ngân sách đầu ra cho cả biên tập và kiểm tra lại. Khi không xếp được một đơn vị hoàn chỉnh hoặc đầu ra bị cắt, giữ đơn vị đã duyệt và ghi lý do.
- [x] Đối chiếu bản sửa với toàn bộ nhận định và yêu cầu đã duyệt của mục. Kiểm tra số liệu, đơn vị và trích dẫn trực tiếp bằng Python. Với câu được diễn đạt lại, yêu cầu Checker xác nhận đủ độ phủ, nguồn gốc của mọi nhận định sau chỉnh sửa và việc giữ các ý đã duyệt. Tái sử dụng kiểm tra quote xuất hiện liên tục trong bằng chứng đã cấp và nguồn gốc. Kiểm tra định dạng thuần có thể chạy xác định.
- [x] Bỏ ứng viên có lỗi hoặc không đủ bằng chứng kiểm tra. Khi lỗi Checker gắn được với một hay nhiều section, khôi phục nội dung Summary đã duyệt chỉ ở các section đó, rồi chạy lại Checker trên toàn bộ bản ghép. Nếu lỗi không gắn được phạm vi an toàn, hoặc bản ghép sau fallback vẫn lỗi, bỏ toàn bộ ứng viên biên tập và giữ bản Summary đã duyệt. Khi model timeout sau các lần thử của client, dùng lại phần đã duyệt. Chạy cổng cuối trên toàn bộ bản ghép. Chỉ ghi bản cuối nếu một ứng viên qua mọi kiểm tra bắt buộc. Ghi số lượt gọi, token prompt đã gửi, token prompt đã thử nhưng bị chặn trước khi gọi model, output token, lý do fallback và thời gian theo mục vào report.

**Qua mốc khi** fixture kiểm tra được sự khác biệt giữa sửa cách diễn đạt và thay đổi dữ kiện. Mọi prompt nằm trong cận, mọi đoạn dự phòng qua cổng cuối trước khi công bố, và đơn vị bị thiếu/bị cắt có lý do trong báo cáo.

## 3. Lệnh kiểm thử và nghiệm thu

Sau mỗi mốc, chạy các ca mới tương ứng và kiểm tra hồi quy Summary. Từ mốc 3, chạy đường đi từ `ProcessInput` tới `FinishResult`. Các tệp kiểm thử Finish trong lệnh dưới được tạo ở mốc tương ứng.

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q test/test_phase3_finish.py test/test_pyramid_plan.py -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q test/test_finish_markdown.py -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q test/test_phase3_finish.py test/test_finish_polisher.py -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q -rs -p no:cacheprovider
```

**Bàn giao phát triển offline (đã đạt 30/11/2026).** Toàn bộ test repository hiện có kết quả `298 passed, 2 skipped`; hai ca bỏ qua cần Marker OCR và endpoint vLLM thật. Test Phase 3 chạy đường Process → Summary → Finish ở cả ba mode/ba tone, cùng các cổng độ dài từ/token, bảng/công thức bảo vệ, chỉnh sửa theo mục, fallback theo section có chạy lại Checker, kiểm tra claim, replay khi chờ duyệt và sau khi đổi phiên bản kiểm tra Summary, kiểm tra runtime profile, phục hồi công bố và xử lý lỗi ledger lặp lại. Kiểm thử Markdown bổ sung các ca giá tiền, công thức trong danh sách và blockquote, bảng có tiền tố trích dẫn tương đương, văn bản sát sau bảng, link URL chứa backtick và dòng Unicode. `git diff --check` cũng đã qua. Các test này dùng client giả lập và không thay cho nghiệm thu trên endpoint/model thật.

**Nghiệm thu với model thật** sau khi có gói Summary từ cấu hình đã qua mốc 5. So sánh cùng một bản nháp đã duyệt, với và không bật biên tập, trên ba thể loại. Dùng checklist nguồn và yêu cầu đã khóa trước khi xem đầu ra. Ghi các thay đổi dữ kiện, độ phủ yêu cầu, độ dài, khả năng hiển thị, giọng văn, số lần dùng đoạn dự phòng, token và thời gian. Điều kiện công bố gồm giữ toàn bộ dữ kiện quan trọng, bảo toàn khối nguồn, đạt giới hạn độ dài và không có lỗi nghiêm trọng do Finish đưa vào. Ghi riêng mức cải thiện về khả năng đọc để quyết định bật biên tập trên cấu hình đã thử. [Quy trình nghiệm thu Phase 2](./adaptive_pyramid_evaluation.md)
