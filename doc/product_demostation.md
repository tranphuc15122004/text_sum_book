# Yêu cầu của ứng dụng (18/11/2026)

### 1. Bối cảnh sử dụng & Phạm vi đầu vào

- Người dùng & hoàn cảnh: Sản phẩm hướng tới người dùng cuối trực tiếp (app/web đọc sách) hay API tích hợp vào một hệ thống khác? Có cần

  hỗ trợ tiếng Anh / đa ngôn ngữ không hay tập trung tiếng Việt?
- Giới hạn file & trang: Bạn muốn đặt ngưỡng mặc định cho 1 lần gọi API khoảng bao nhiêu (ví dụ: tối thiểu 1–2 trang, tối đa 300–500

  trang hay 50 MB)?
- Prompt người dùng: Khi người dùng nhập prompt (ví dụ: "tóm tắt trong 300 chữ" hoặc "chỉ tập trung vào nhân vật A"), mức độ ưu tiên

  giữa prompt và quy tắc của 3 chế độ/kiểm tra độ dài sẽ xử lý thế nào?

### 2. Hành vi của 3 chế độ & 3 nhóm sách

- Thể loại sách (Chính trị / Bình dân-Truyện / Công thức toán): Hệ thống sẽ tự nhận diện thể loại để chọn giọng văn, hay API nên có thêm

  tham số cho người dùng chọn (kèm auto)?
- Chế độ 2 (Theo cấu trúc sách): Nếu gặp truyện hoặc file PDF scan mất mục lục (không tách được chương/mục rõ ràng), hệ thống nên tự suy

  luận cấu trúc, fallback sang Chế độ 3 kèm cảnh báo, hay trả về mã trạng thái riêng?

### 3. Quy tắc định dạng Markdown & Độ dài Output

- Quy ước In đậm / In nghiêng: Trong note bạn có ghi "Đúng chỗ quan trọng thì in nghiêng cho họ. In đậm theo quy tắc (Phụ)" — bạn định

  nghĩa cụ thể quy tắc này thế nào? (Ví dụ: in nghiêng cho luận điểm/thông điệp cốt lõi, trích dẫn; in đậm cho tiêu đề phụ, thuật ngữ/từ
  khóa chính, kết luận?).
- Công thức & Bảng biểu: Công thức toán chuẩn hóa sang LaTeX ($...$ /

$$
...
$$

) là đủ hay cần lưu ý chuẩn render nào khác? Bảng biểu
  trong sách nên tóm tắt thành ý chính hay dựng lại bảng Markdown?

- Ngưỡng độ dài Output: Cần quy định độ dài mục tiêu cho từng chế độ ra sao (ví dụ: Giới thiệu nhanh ~150–300 từ; Theo cấu trúc / Tổng

  hợp ~5–15% bản gốc hoặc theo mức Ngắn/Vừa/Dài) để làm chuẩn kiểm tra output?

### 4. Bộ mã trạng thái (Status Codes)

  Theo gợi ý ban đầu (0: không tóm tắt được, 1: lỗi độ dài, 2: ...), bạn muốn chuẩn hóa bộ mã chính thức gồm những trạng thái nào? Ví dụ
  đề xuất:

- 0: Không tóm tắt được (file toàn rác / không đủ nội dung có nghĩa)
- 1: Lỗi độ dài (đầu vào vượt ngưỡng hoặc đầu ra không đạt chuẩn độ dài sau retry)
- 2: Thành công
- 3: Thành công kèm cảnh báo (VD: dữ liệu nhiễu cao / tự fallback cấu trúc)
- 4: Lỗi đọc file / OCR thất bại
- 5: Lỗi hệ thống / Model API timeout

### 5. Hạ tầng Model, OCR & API Demo

- Model API chung: Hiện tại model đang dùng là model gì, context window tối đa bao nhiêu tokens, và có hỗ trợ đọc ảnh (Vision) cho OCR

  hay OCR tách thành bước riêng?
- Hạ tầng OCR: Có GPU server để chạy các engine OCR mạnh cho toán/bảng biểu (như MinerU, Marker, PaddleOCR...) không?
- Cơ chế API: Với sách dài + OCR có thể mất vài chục giây đến vài phút, API cần chạy bất đồng bộ (trả job_id để polling/webhook) hay

  đồng bộ (chờ trả kết quả luôn)?
- Dữ liệu mẫu & Demo: Bạn đã có sẵn vài file mẫu cho 3 loại sách chưa, và kỳ vọng bản demo đầu tiên cần chạy tốt ở mức nào để bên kia

  phản hồi?
