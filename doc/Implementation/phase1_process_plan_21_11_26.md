# Kế hoạch triển khai Phase 1 `Process` và `StaticMemoryCore`

> Thực hiện theo thứ tự bên dưới. Mỗi mốc có một ca kiểm thử độc lập và một tiêu chí bàn giao.

Các mốc Process v1 cung cấp baseline. Process v2 đã có trong mã và được phát triển tiếp theo kế hoạch pyramid thích nghi. [Kế hoạch v2](./adaptive_pyramid_plan.md) · [Quy trình hiệu chỉnh Qwen3-4B](./adaptive_pyramid_evaluation.md)

**Mục tiêu**

Biến sách tiếng Anh và yêu cầu người dùng thành nội dung sạch, chunk có thể truy vết, ràng buộc và cấu hình Checker cho `Summary`.

**Kiến trúc**

Python xử lý tài liệu, cấu trúc chương, ngân sách token và ghi bộ nhớ. Qwen3-4B hỗ trợ phân loại, trích glossary và yêu cầu qua một endpoint vLLM. OCR đi qua adapter riêng. [Đặc tả Phase 1](./phase1_process_impl_20_11_26.md)

**Công nghệ**

Python 3.11+, Pydantic, PyYAML, Transformers tokenizer, PyMuPDF, HTTPX, pytest và vLLM. Marker là ứng viên OCR cục bộ đầu tiên cho ca scan. [Marker](https://github.com/datalab-to/marker)

## Trạng thái triển khai hiện tại

- Process mặc định dùng v1. Để bàn giao sang `SummaryOrchestrator`, bật v2 và cung cấp hồ sơ context khớp với model và tokenizer. [Hợp đồng bàn giao v2](../System_desigh/adaptive_pyramid_design.md#4-hợp-đồng-bàn-giao)
- Process khi chạy lại job và Summary khi nhận bàn giao dùng chung bộ đọc L0. Handoff có `content_char_count` để kiểm tra ranh giới phần thân và giữ heading lồng nhau. Artifact cũ dùng dấu phân cách footer cuối cùng. Ca hồi quy bổ sung một ký tự vào phần thân đã lưu và xác nhận cả hai phase từ chối chunk.
- Runtime chặn context window và output budget theo `Settings` trước khi dựng plan, sau đó tính lại input cap khả dụng. Planner và Summary thêm lượt gộp khi prompt thực tế chưa vừa ngân sách; mỗi lượt phải làm giảm số node. Độ sâu plan/execution được ghi theo số lượt thực, không cố định hai lượt.
- PDF có text layer xử lý được bookmark, mục lục in, trường hợp nhiều trang và lỗi PDF. Nhận diện TOC hỗ trợ số trang La Mã và header `CONTENTS` lặp lại. Fixture Financial Derivatives xác nhận TOC nhiều trang bị loại khỏi thân. PDF scan vẫn phụ thuộc Marker thật và chưa được nghiệm thu.
- Ma trận Process v2 offline đạt **54/54 ca** trên sáu sách × ba mode × TXT/Markdown/PDF, dùng tokenizer Qwen3 cục bộ và cận đầu vào 2.048 token của profile provisional. Mỗi ca tạo job, chạy lại cùng yêu cầu và nạp toàn bộ chunk bằng bộ đọc của Summary. Độ sâu gộp lớn nhất là bốn lượt. Các ca thực thi Summary bằng client giả lập nằm trong bộ test riêng.
- Needle-in-a-Haystack dry-run đã dựng/đếm 120 prompt qua bốn cỡ input và hai cỡ output. Không có ca nào được gửi tới model hoặc chấm điểm; đây chỉ xác minh runner/tokenizer, không hiệu chuẩn ngưỡng.
- Xác minh cục bộ sau khi đồng nhất bộ đọc L0. `python -m pytest -q -rs` đạt **112 passed, 2 skipped** và `python -m compileall -q src test scripts` thành công. Hai bài bị bỏ qua cần Marker OCR và endpoint Qwen3-4B.
- Phạm vi offline đủ để phát triển tiếp Summary. Nghiệm thu PDF scan cần Marker. Đo chất lượng sinh, độ chính xác truy hồi và so sánh baseline cần endpoint Qwen3-4B/vLLM đã xác minh. Môi trường kiểm thử chưa cài Marker và phiên hiện tại chưa xác minh được endpoint, nên profile context vẫn là `provisional`.

## Phạm vi và các quyết định

- Model phát triển là `Qwen/Qwen3-4B` với `enable_thinking=False`. Một job dùng một hồ sơ model cố định. Khi phát hành thêm model trong dải 2B–20B, mỗi cấu hình cần nghiệm thu riêng với cùng chuẩn đầu ra.
- Bắt đầu thử vLLM trên T4 với FP16, `--max-model-len 8192`, `--max-num-seqs 1`, `--gpu-memory-utilization 0.80`. Đây là cấu hình chạy thử. Ghi lại model revision, tokenizer revision, template, phiên bản vLLM, dtype, cấu hình server và thông số sampling trong báo cáo. Tăng đồng thời sau khi đo ổn định trên T4. [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) · [Giới hạn ngữ cảnh vLLM](https://docs.vllm.ai/en/stable/api/vllm/config/model/)
- Baseline v1 dùng `1536` token thân chunk làm mục tiêu ban đầu, với `768` là mức đối chứng. Với cấu hình phát triển v1, mỗi request L1 giữ `512` token đầu ra. V2 chọn ngân sách theo node và chặn tổng token đầu vào đã render cùng phần dành cho đầu ra theo hồ sơ và cấu hình runtime. Process kiểm tra độ dài tài liệu theo số từ. [Ngân sách node v2](../System_desigh/adaptive_pyramid_design.md#2-ngân-sách-từng-node)
- Giữ nguyên thứ tự chương, bảng và khối công thức. Với chương suy ra, ghi `inferred_sections`. Với khối nguyên tử vượt trần, lưu nguồn nguyên văn và bàn giao tham chiếu cùng cảnh báo để Checker xử lý.
- Bộ fixture OCR và engine OCR thật có nguồn riêng. Chỉ công bố hỗ trợ PDF scan khi engine đạt nghiệm thu với PDF scan thực tế.
- `Process` hoàn tất khi tạo được bộ dữ liệu bàn giao có thể đọc lại cho `Summary`. Chất lượng bản tóm tắt được nghiệm thu toàn tuyến khi có `Summary` và `Finish`.

### Số liệu dùng khi lập kế hoạch

Đã chạy tokenizer Qwen3-4B với cache cục bộ, revision `1cfa9a7208912126459214e8b04321603b3df60c`. Mỗi đoạn có 1.200 từ liên tiếp trong `clean.md`, đếm token sau khi nối các từ bằng dấu cách. Loại cửa sổ đuôi ngắn và chỉ đo thân đoạn.

| Mẫu | Số cửa sổ | Token nhỏ nhất | Token trung bình | Token lớn nhất |
| --- | ---: | ---: | ---: | ---: |
| *The Communist Manifesto* | 9 | 1.442 | 1.493 | 1.580 |
| *Dr. Jekyll and Mr. Hyde* | 21 | 1.457 | 1.520 | 1.605 |
| *The Matrix Calculus You Need For Deep Learning* | 10 | 2.038 | 2.832 | 3.702 |

Phép đo không bao gồm prompt L1 và không chạy sinh tóm tắt. Mục đích là kiểm tra độ biến thiên token giữa thể loại. Mức 768 và 1.536 phải được so sánh bằng dữ liệu chất lượng trước khi chốt cấu hình phát hành.

## Mốc 1. Chạy xuyên suốt một mẫu TXT

**File**

`src/config/settings.py`, `src/models/schemas.py`, `src/memory/static_memory.py`, `src/llm/token_budget.py`, `src/phase1_process/{ingestion,cleaner,profiler,structure,chunker,constraint_compiler,orchestrator}.py`, `test/test_phase1_process.py`.

**Giao diện**

Hàm điều phối `process_document(request: ProcessInput, *, settings: Settings) -> Phase1Result`. `Settings` chỉ định thư mục job, hồ sơ model và chế độ offline. Bộ dựng prompt L1 dùng chung cho bước đếm và bước gửi request. Ca offline nạp tokenizer cục bộ và dùng quy tắc cho profiling.

- [x] Viết ca `test_offline_txt_handoff` với `data/sample/general_fiction/medium_jekyll_and_hyde/clean.txt`, `mode=2` và một yêu cầu về diễn biến nhân vật. Kiểm tra `early_status_code is None`, đúng thể loại, 10 chương theo thứ tự, đủ bốn file bộ nhớ và mọi `L0` trỏ tới chương tồn tại. Đọc lại constitution để xác nhận mã `REQ_01` và lộ trình pyramid.
- [x] Chạy `python -m pytest -q test/test_phase1_process.py -k offline_txt_handoff` để ghi nhận ca đỏ trước triển khai.
- [x] Nối luồng đọc, làm sạch, nhận diện, chia chunk, biên dịch ràng buộc và ghi YAML + Markdown. Trước khi render chunk, biên dịch các yêu cầu dùng trong ngữ cảnh bốn lớp. Tính lộ trình pyramid sau khi số chunk đã ổn định. Ghi ledger hoàn tất sau khi mọi artifact bàn giao đã được ghi.
- [x] Chạy lại ca smoke. So sánh ID chunk, thứ tự chương và ràng buộc giữa hai lần chạy cùng đầu vào trong hai thư mục job riêng.

## Mốc 2. Chốt ngân sách token và dữ liệu nguồn

**File**

`src/llm/token_budget.py`, `src/phase1_process/chunker.py`, `src/models/schemas.py`, `test/test_token_budget.py`.

**Giao diện**

`render_l1_messages(chunk, constitution)` tạo đúng messages để `count_prompt_tokens(messages)` và client dùng chung. Chunk xuất `body_token_count`, `l1_prompt_token_count`, `protected_source_refs` và `deferred_source_refs` theo schema.

- [x] Viết ca thử cho đuôi vừa ngân sách, đuôi phải cân lại, công thức vừa trần và công thức vượt trần. Thêm bảng nhiều hàng, hàng bảng vượt trần và đoạn văn dài. Với cấu hình 768 và 1.536, kiểm tra request chừa 512 token đầu ra; ghép nguồn không mất hàng, dấu hay nội dung.
- [x] Chạy `python -m pytest -q test/test_token_budget.py` để ghi nhận ca đỏ.
- [x] Hiện thực đếm token qua đúng template Qwen3, ngưỡng mục tiêu, ngưỡng kỹ thuật, gộp đuôi và lưu nguyên văn khối vượt trần. Kiểm tra prompt thực tế sau khi đã gán `chunk k/M` và hoàn thiện ngữ cảnh. Ghi cảnh báo nếu phải hoãn xác minh một khối nguồn.
- [x] Chạy test với tokenizer Qwen3-4B cục bộ và đọc metadata chunk cùng tham chiếu nguồn. Ca cấu trúc ngân sách ở 768/1536 đã qua; so sánh chất lượng tóm tắt giữa hai cấu hình vẫn còn mở.

## Mốc 3. Đọc PDF có lớp chữ và nghiệm thu OCR

**File**

`src/phase1_process/ingestion.py`, `src/phase1_process/cleaner.py`, `src/phase1_process/structure.py`, `test/test_pdf_ingestion.py`, `test/test_ocr_integration.py`.

**Giao diện**

`OCRAdapter.extract_markdown(pdf_path: Path) -> list[str]` trả một mục cho mỗi trang của PDF nhận vào, theo thứ tự. Router giữ số trang gốc khi ghép lại. `RawDocument` ghi nguồn từng trang để truy vết.

- [x] Viết ca kiểm tra PDF có lớp chữ, PDF scan thiếu backend và fixture OCR. Kiểm tra outline/bookmark khớp thân bài, thứ tự trang và thiếu backend trả mã `4`.
- [x] Chạy `python -m pytest -q test/test_pdf_ingestion.py` để ghi nhận ca đỏ rồi nối PyMuPDF tùy chọn và adapter.
- [x] Bổ sung ca PDF hỗn hợp, PDF hỏng và mục lục in; xác nhận mục lục không lẫn vào nội dung và trang scan rỗng không được xuất bản như nội dung hoàn tất.
- [ ] Dùng Marker cục bộ làm ứng viên đầu tiên cho `scanned_math_excerpt/source.pdf`. Cố định phiên bản đã dùng, bật OCR và xuất Markdown có phân trang. Adapter phải trả đúng 8 trang theo thứ tự. Ghi phiên bản engine, thời gian và đầu ra theo trang. Dùng `clean.md` để `test_ocr_integration.py` đối chiếu các tiêu đề và công thức được đánh dấu quan trọng trước khi chạy. Ca đạt khi giữ đúng thứ tự, đủ mục và không thiếu hoặc sai công thức hay dữ kiện đã đánh dấu. Áp dụng tiêu chí giữ bảng khi bộ mẫu có bảng.
- [x] Chạy `python -m pytest -q test/test_pdf_ingestion.py` cho fixture OCR theo trang.
- [ ] Chạy `TEXTSUM_RUN_OCR_INTEGRATION=1 python -m pytest -q -rs test/test_ocr_integration.py` khi `marker_single` đã có trên PATH. Lưu đầu ra từng trang để nghiệm thu công thức và dữ kiện.

## Mốc 4. Nối Qwen3-4B và chạy nghiệm thu `Process`

**File**

`src/llm/vllm_client.py`, `src/phase1_process/{profiler,constraint_compiler,orchestrator}.py`, `test/test_phase1_process.py`, `test/test_vllm_integration.py`.

**Giao diện**

`SharedVLLMClient.chat(messages, *, max_output_tokens: int) -> str`. Client gửi một request profiling logic, chừa đầu ra cho glossary và `REQ_*`, áp dụng timeout và tối đa một lần thử lại khi gặp lỗi tạm thời.

- [x] Hiện thực ưu tiên `category_hint`, đường offline, giới hạn prompt/đầu ra, `enable_thinking=False` và một lần retry lỗi tạm thời. Client giả lập xác nhận model, giới hạn đầu ra và cờ thinking.
- [x] Bổ sung ca phản hồi sai cấu trúc và timeout; xác nhận lỗi parse được báo rõ và timeout được retry một lần.
- [ ] Chạy endpoint để xác nhận revision, số token thực tế, template và cấu hình server.
- [ ] Khởi chạy vLLM trên máy T4 có backend tương thích. Dùng endpoint cục bộ mặc định `http://127.0.0.1:8000/v1`. Mỗi request đặt `chat_template_kwargs={"enable_thinking": false}`. Với phép so sánh L1, cố định seed 42, temperature 0.7, top-p 0.8 và top-k 20. [Cấu hình Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)

```bash
vllm serve Qwen/Qwen3-4B \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --tokenizer-revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --host 127.0.0.1 --dtype half --max-model-len 8192 \
  --max-num-seqs 1 --gpu-memory-utilization 0.80
```

- [x] Chạy ca giả lập client; mock client vLLM tương thích OpenAI đã qua kiểm tra.
- [ ] Chạy `TEXTSUM_RUN_VLLM_INTEGRATION=1 python -m pytest -q -rs test/test_vllm_integration.py` với endpoint Qwen3-4B. Có thể đặt `TEXTSUM_VLLM_BASE_URL` nếu dùng URL khác mặc định. Test tích hợp kiểm tra một phản hồi thật từ endpoint. Đo revision, template, token và chất lượng theo quy trình đánh giá riêng. [Quy trình đánh giá](./adaptive_pyramid_evaluation.md)
- [x] Kết quả baseline của đợt Process ban đầu (trước phần pyramid thích nghi): `python -m compileall -q src test` thành công; `python -m pytest -q -rs` — 68 passed, 2 integration skipped. Kết quả hiện tại được ghi ở phần trạng thái phía trên.
- [x] Kiểm tra các phần offline của `TC_01`–`TC_07`, gồm handoff sách chính trị/toán, cấu trúc PDF, prompt override, mã lỗi, OCR fixture và ngân sách token.
- [ ] Nghiệm thu tích hợp OCR và vLLM. Nghiệm thu toàn tuyến còn cần Checker và Refiner của Summary, Finish và đánh giá chất lượng bằng model thật.

## Chọn cấu hình L1 và nghiệm thu chất lượng MVP

1. **So sánh hai kích thước chunk với Qwen3-4B.** Chọn một chương hoặc mục đại diện từ mỗi mẫu medium trước khi sinh kết quả. Đánh dấu luận điểm, sự kiện, số liệu, công thức và yêu cầu bắt buộc trong cùng nguồn. So sánh 768 với 1.536 bằng cùng checkpoint, template và thông số sinh. Chấm trên toàn chương/mục và ghi số ý giữ được, lỗi dữ kiện, số request, tổng token đầu vào và đầu ra, số phản hồi chạm giới hạn sinh và thời gian. Chọn cấu hình giữ đủ các ý bắt buộc và không có lỗi nghiêm trọng trên cả ba mẫu. Nếu cả hai đạt, ưu tiên cấu hình giữ nhiều ý quan trọng hơn rồi dùng tổng thời gian xử lý để phân xử. Nếu cả hai trượt, sửa prompt hoặc cách tạo ngữ cảnh và chạy lại trên cùng dữ liệu.
2. **Nghiệm thu toàn tuyến khi có bản triển khai `Summary` và `Finish`.** Trên sáu mẫu có lớp chữ, chạy cả ba chế độ, tổng 18 ca bắt buộc. Thêm ca có prompt riêng cho mỗi nhóm, trong đó mẫu toán yêu cầu giải thích một điều kiện hoặc công thức trong nguồn. Khi công bố PDF scan, chạy cả ba chế độ trên mẫu scan với engine thật. Ghi checklist theo từng cặp sách và chế độ trước khi xem kết quả. Các ca phải bao phủ đủ ý bắt buộc, đúng yêu cầu người dùng và không có lỗi nội dung nghiêm trọng. Kiểm tra độ dài theo constitution, giọng văn, chất lượng Markdown/LaTeX và mã trạng thái. Chấm theo từng ca để một lỗi nghiêm trọng không bị che bởi điểm trung bình. Áp dụng đúng tiêu chí này cho các cấu hình model 2B–20B sau này. [PRD](../product_ana/19_11_26.md)
