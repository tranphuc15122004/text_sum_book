# Benchmark tóm tắt sách với Qwen3-4B trên T4

[Dataset và đáp án](dataset/manifest.json) · [Thiết kế phép đo](plans/benchmark.md) · [Kết quả](results/REPORT.md)

## Bộ dữ liệu

Phiên bản 2 có 9 ca chấm chất lượng. Mỗi thể loại có đủ ba chế độ. Bộ nguồn có hai đoạn trích sách tiếng Anh thuộc phạm vi công cộng và bảy tài liệu tự biên soạn. File manifest lưu nguồn, hash, đáp án, bản tham chiếu, yêu cầu cấu trúc và các lỗi dữ kiện đã định nghĩa trước.

| Ca | Thể loại | Chế độ | Đặc điểm |
|---|---|---|---|
| fiction-door | Tiểu thuyết | Theo chương | Jekyll và Hyde, bồi thường và hai thành phần thanh toán |
| fiction-beacon | Tiểu thuyết | Tổng quan | Tám chương ngắn, tên riêng và sự kiện lặp theo tuyến truyện |
| fiction-cedar | Tiểu thuyết | Tổng hợp | Trình tự thời gian, suy luận theo chủ đề và giới hạn của chứng cứ |
| politics-mill | Chính trị | Tổng hợp | Đoạn trích John Stuart Mill, hai lập trường đối lập |
| politics-council | Chính trị | Theo chương | PDF lớp chữ, phiếu biểu quyết và giới hạn suy luận nhân quả |
| politics-brook | Chính trị | Tổng quan | TXT, hai tỷ lệ phần trăm và thiết kế quan sát |
| technical-cost | Kỹ thuật | Theo chương | Bảng và công thức phải giữ nguyên văn |
| technical-counter | Kỹ thuật | Tổng quan | Số liệu theo tần số, đối tượng độc giả và điều kiện chưa đo |
| technical-falcon | Kỹ thuật | Tổng hợp | Nguồn vượt 8.192 token, chương bất đối xứng và dữ kiện đầu/giữa/cuối |

Bốn ca kiểm tra đầu vào gồm tệp quá ngắn, đường dẫn không tồn tại, PDF chỉ có ảnh, và yêu cầu độ dài viết không kèm từ định tính. Phép thử OCR ở đây xác nhận đường dừng khi host thiếu backend. Chất lượng nhận dạng chữ của Marker cần một lần chạy có Marker.

## Cách đọc điểm

Điểm chính ưu tiên tỷ lệ có đầu ra giao được, tỷ lệ giữ dữ kiện bắt buộc, dữ kiện nghiêm trọng và bảo toàn nguyên khối. Các phương pháp được chấm cùng quy tắc, tham chiếu và giới hạn từ. Một cột chấm văn bản bao gồm cả bản nháp dùng để chẩn đoán vì sao cổng sản phẩm chặn đầu ra. Bản trích xuất Lead là đối chứng từ phần đầu nguồn; Qwen trực tiếp đọc một cửa sổ; map–reduce đọc toàn nguồn bằng chunk cố định 768 hoặc 1.536 token.

Các dấu hiệu regex chỉ đo những dữ kiện đã định nghĩa trong manifest. Chúng có thể bỏ sót cách diễn đạt hoặc nhận nhầm các từ trùng nhau. ROUGE-1/2/L F1 đo trùng lặp từ và thứ tự với bản tham chiếu. Một số mẫu được kiểm tra lại bằng nội dung gốc. [ROUGE](https://aclanthology.org/W04-1013/) · [SummEval](https://aclanthology.org/2021.tacl-1.24/) · [BookSum](https://aclanthology.org/2022.findings-emnlp.488/)

## Chạy lại

Từ thư mục gốc repository. Runtime GPU cần PyTorch phù hợp driver, Transformers, tokenizer và trọng số đúng revision trong cache. Máy chấm cần dependencies của dự án và `rouge-score`. Tạo lại dataset chỉ cần khi muốn đổi phiên bản fixture. Bước đó dùng `reportlab` và `Pillow`.

```bash
export PYTHONPATH=.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p /tmp/textsum-t4-run
# Dùng Python của runtime GPU đã cài.
python -B benchmarks/qwen3_t4/serve.py /tmp/textsum-t4-run/runtime.json
```

Ở terminal thứ hai, cũng dùng các biến môi trường trên.

```bash
python -B benchmarks/qwen3_t4/run.py /tmp/textsum-t4-run/runtime.json /tmp/textsum-t4-run/main --with-guards --with-auto
python -B benchmarks/qwen3_t4/score.py /tmp/textsum-t4-run/main /tmp/textsum-t4-run/metrics
```

Endpoint chỉ bind loopback. Runner dùng cùng model, tokenizer, seed và chính sách sampling cho các phép sinh. Mỗi job lưu prompt, token đầu vào/đầu ra, finish reason, đường dẫn bản nháp/bản cuối và lý do dừng. Cửa sổ 8.192 token là lượt thử với profile provisional. Các ràng buộc để chuyển lên calibrated vẫn theo tài liệu nghiệm thu của dự án. Thời gian job trong lượt chạy song song bao gồm thời gian đợi batch, nên không dùng để so độ trễ production theo từng request.
