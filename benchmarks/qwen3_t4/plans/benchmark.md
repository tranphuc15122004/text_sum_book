# Thử nghiệm tóm tắt end-to-end với Qwen3-4B trên T4

## Câu hỏi

Đo tỷ lệ tạo được bản cuối và chất lượng giữ ý của pipeline thích nghi so với trích xuất đầu tài liệu, Qwen đọc trực tiếp và hai tuyến map–reduce có chunk cố định 768 hoặc 1.536 token. Tất cả phương pháp sinh dùng cùng revision Qwen3-4B, tokenizer, template và cửa sổ 8.192 token. Baseline dùng cùng đầu vào tối đa và yêu cầu báo cáo. Tuyến map–reduce là đối chứng theo ngân sách chunk trong kế hoạch. Tuyến v1 lịch sử chỉ có Process.

## 1. Khóa dữ liệu và cách chấm

Mỗi thể loại gồm ba ca, phân đều ba chế độ. Dữ kiện chấm có câu hỏi, đáp án, dấu hiệu nhận diện tương đương, bằng chứng nguồn và cờ nghiêm trọng. Các ca ngoài phép so chất lượng kiểm tra tài liệu ngắn, đường dẫn lỗi, tài liệu scan và cách nhập độ dài. Có ba định dạng, tài liệu tự biên soạn để kiểm soát đáp án và đoạn trích từ sách mẫu. Ca dài tạo các mục riêng cùng dữ kiện ở đầu, giữa, cuối. Khóa hash trước khi xem đầu ra.

Chấm độ phủ dữ kiện, độ phủ dữ kiện nghiêm trọng, mâu thuẫn đã định nghĩa trước, ROUGE-1/2/L F1, cấu trúc, giới hạn từ, bảo toàn nguyên khối công thức/bảng, tỷ lệ xuất bản và token. Chỉ tính bản cuối vào điểm hiệu quả chính của sản phẩm. Tính thêm điểm của bản nháp để chẩn đoán cổng chất lượng. Chấm kiểm tra thủ công mẫu cố định, ẩn danh phương pháp. Các mẫu số và trường chưa chấm được ghi rõ. Không dùng chỉ số gộp để thay thế các tiêu chí bắt buộc.

## 2. Chạy GPU và đối chứng [INTEGRATION]

Dùng điểm vào `summarize_book` và `SharedVLLMClient` cho pipeline. Endpoint loopback phục vụ trọng số Qwen3-4B FP16 qua Transformers tương thích T4, có gom lô suy luận. Đặt `category_hint` theo bộ dữ liệu khi so sánh chính và chạy một ca thăm dò AUTO. Giữ profile provisional. Log mọi request, số token, finish reason, số L0, trạng thái handoff, việc xuất bản và lỗi. Baseline trực tiếp ghi rõ ca phải cắt đầu vào để vừa cửa sổ. Không nâng bản nháp qua cổng giao nhận.

## 3. Báo cáo

Tổng hợp theo ca và phương pháp. Đối chiếu các kết quả thất bại với log và bản nháp thật. Cổng tài liệu thiết kế giữ tối thiểu 90% ý bắt buộc theo thể loại, giữ toàn bộ ý nghiêm trọng và chênh tối đa 2 điểm phần trăm so với baseline tốt nhất. Bộ thử chẩn đoán có ba ca mỗi thể loại. Nghiệm thu theo thiết kế còn yêu cầu ít nhất 20 mẫu độc lập mỗi thể loại và thí nghiệm Needle ở profile đích.

## Thăm dò định dạng Checker

Chạy thêm cấu hình `pyramid-schema` trên `technical-counter` riêng với bảng so sánh chính. Endpoint nhận schema JSON viết rõ trong system prompt riêng của Checker và ngân sách check 1.050 token. Model tự đánh giá và cung cấp bằng chứng, dùng nguyên các cổng của sản phẩm. Phép thử đồng thời đổi schema hướng dẫn và ngân sách; không quy kết kết quả cho từng thay đổi hoặc gộp nó vào số đo pipeline hiện tại.

Lượt preflight phiên bản 1 phát hiện hai văn bản kỹ thuật chỉ có 136 và 148 từ sau làm sạch, dưới mức 150 từ mặc định. Tăng độ dài nguồn của hai ca bằng lời giải thích thao tác phi đáp án. Khóa phiên bản 2 trước lượt đo chính và lưu lượt preflight riêng. Mọi ca guard dùng chính sách đầu vào thông thường.

## Thăm dò chạy node merge trên GPU

Chạy thêm `fiction-beacon` với profile `pyramid-merge`, hạ giới hạn prompt compose xuống 420 và merge xuống 780 token. Kiểm tra planner xác nhận tuyến này phải gộp tám L1 trước khi compose. Lượt đo này kiểm tra việc thực thi merge và replan khi số token thực tế thay đổi. Giữ ca này ngoài điểm chính vì profile đã đổi.
