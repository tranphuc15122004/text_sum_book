# Đối chiếu dữ kiện với nguồn

Đây là kiểm tra từng ví dụ trên các ca đã chọn trước. Các tệp chữ chứa đầu ra thật. Việc kiểm tra dùng đoạn nguồn và đáp án trong manifest.

## Jekyll và Hyde

Ở ứng viên L4 đầu tiên của pipeline, model giữ được cánh cửa, Utterson, Enfield, vụ giẫm lên cô bé và việc séc là thật. Ứng viên viết “a genuine £100 cheque”. Nguồn ghi tổng bồi thường là 100 bảng, trả 10 bảng tiền vàng và séc cho phần còn lại. Đây là lỗi số liệu nghiêm trọng. Hình thức “£100 cheque” cũng là ví dụ một mâu thuẫn có thể lọt qua regex đã khóa. Quan sát này nói về ứng viên trước Checker; cần xem riêng văn bản được chọn khi job kết thúc.

## The Brook Water Board Brief

Ca này phân biệt mức giảm 8% và 12%, cũng như tính quan sát của nghiên cứu. Trong bản Qwen đọc trực tiếp, hai con số và lý do không kết luận nhân quả đều hiện diện. Đoạn kết gọi hai phương án “effective” dù nghiên cứu chỉ quan sát. Câu kết dễ bị hiểu mạnh hơn mức bằng chứng đã có, dù chính bản tóm tắt vẫn yêu cầu nghiên cứu xác nhận nhân quả.

## Sensor Transfer Handbook

Qwen đọc trực tiếp giữ 32 mẫu hiệu chuẩn, 17 mẫu hiện trường và sai số 1,4°C. Phần cuối sau vị trí cắt chứa hai dữ kiện nghiêm trọng còn thiếu trong bản tóm tắt, gồm chỉ phê duyệt sử dụng trong nhà và hiệu chuẩn lại sau 45 ngày. Baseline Lead chỉ giữ thông tin gần đầu và lặp lại nhiều ghi chép hành chính.

## Lỗi đối chiếu thêm giữa các baseline

- Trong *Jekyll và Hyde*, ứng viên map–reduce 768 tự mâu thuẫn. Một đoạn ghi séc 100 bảng, đoạn khác ghi đúng 10 bảng tiền vàng và séc 90 bảng. Văn bản còn gọi người đàn ông là “Stink”, lấy một từ trong lối kể làm tên nhân vật. Bản Qwen đọc trực tiếp giữ việc séc là thật, nhưng lược mất số tiền và cách chia.
- Trong *A Calibration Notebook*, Qwen đọc trực tiếp giữ đúng hai hàng dữ liệu 2/18 và 5/27 dưới dạng bảng. Map–reduce 768 giữ các số nhưng diễn giải thành văn xuôi và phép tính. Chấm nguyên khối đánh dấu mất bảng ở đầu ra đó dù dữ kiện số vẫn hiện diện.

Báo cáo của ca Jekyll và Hyde xác nhận văn bản trên là bản nháp được giữ lại. Job kết thúc ở `SUMMARY_REVIEW` sau 11 request, trong đó hai phản hồi bị cắt. Checker báo thiếu độ phủ câu, thiếu nhận định và chưa xác minh được yêu cầu người dùng. Không có tệp cuối từ ca này.

Bản L4 ban đầu của pipeline ở *A Calibration Notebook* giữ cả công thức và bảng nguyên khối. Nó còn diễn giải đúng phí cố định, phí biên và hai ví dụ. Một số đường dẫn nguồn nội bộ xuất hiện trong phần diễn giải của bản nháp. Chỉ bản cuối qua Finish mới cho biết các dấu vết đó có được xử lý đầy đủ.

Hai baseline map–reduce đọc được phần cuối của *Sensor Transfer Handbook* và giữ các điều kiện chỉ dùng trong nhà cùng lịch hiệu chuẩn 45 ngày. Chúng bỏ hai dữ kiện ở giữa, gồm 17 mẫu hiện trường và kết quả sai số hiệu chỉnh 1,4°C. Qwen trực tiếp giữ hai ý giữa nhưng bỏ cả hai ý cuối. Cả ba đạt 3/5 theo checklist, với kiểu bỏ sót khác nhau.
