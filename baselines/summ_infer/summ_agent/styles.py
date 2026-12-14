"""5 văn phong: mô tả ngắn đưa vào prompt + tiêu chí chấm cho judge."""

STYLES = {
    "daily": {
        "name": "sinh hoạt hằng ngày",
        "prompt": "văn phong sinh hoạt hằng ngày: gần gũi, tự nhiên, câu ngắn, dễ hiểu với người đọc phổ thông",
        "rubric": "Ngôn ngữ gần gũi, tự nhiên như kể lại cho người thân; câu ngắn gọn; tránh thuật ngữ nặng nề và "
                  "khẩu hiệu; có thể xưng hô thân mật nhưng không suồng sã, không tiếng lóng thô tục.",
    },
    "journalism": {
        "name": "báo chí",
        "prompt": "văn phong báo chí: khách quan, cô đọng, nêu rõ ai – việc gì – khi nào – ở đâu, "
                  "thông tin quan trọng nhất đặt lên đầu",
        "rubric": "Khách quan, không bộc lộ cảm xúc cá nhân; thông tin quan trọng nhất đặt trước (kim tự tháp ngược); "
                  "đủ yếu tố ai/cái gì/khi nào/ở đâu; số liệu, tên riêng, mốc thời gian chính xác; câu gọn.",
    },
    "scientific": {
        "name": "khoa học",
        "prompt": "văn phong khoa học: chính xác, logic chặt chẽ, dùng đúng thuật ngữ, "
                  "trình bày theo quan hệ vấn đề – nguyên nhân/phương pháp – kết quả",
        "rubric": "Chính xác, trung tính, không cảm thán; dùng đúng thuật ngữ chuyên ngành; lập luận mạch lạc "
                  "(vấn đề – nguyên nhân/phương pháp – kết quả/kết luận); số liệu có đơn vị; không phóng đại.",
    },
    "administrative": {
        "name": "hành chính – công vụ",
        "prompt": "văn phong hành chính – công vụ: trang trọng, chuẩn mực, khuôn mẫu, rõ ràng, không biểu cảm",
        "rubric": "Trang trọng, khách quan, từ ngữ hành chính chuẩn mực (căn cứ, theo đó, đề nghị, triển khai...); "
                  "không xưng 'tôi/bạn', không cảm thán, không khẩu ngữ; nêu rõ chủ thể, nội dung, thời hạn/trách nhiệm.",
    },
    "political": {
        "name": "chính luận",
        "prompt": "văn phong chính luận: lập luận chặt chẽ, quan điểm rõ ràng, ngôn từ chính trị – xã hội chuẩn mực, trang trọng",
        "rubric": "Nêu rõ quan điểm, chủ trương hoặc thông điệp; lập luận chặt chẽ, có dẫn chứng; ngôn từ trang trọng, "
                  "chuẩn mực, dùng đúng thuật ngữ chính trị – xã hội; không suồng sã.",
    },
}

STYLE_NAMES = list(STYLES)

# Văn phong THEO BỘ DỮ LIỆU (bản tham chiếu có khuôn riêng): chỉ dùng ở mode given, không đưa vào danh sách văn phong
# của system prompt (giữ nguyên prompt cho các checkpoint cũ), không tham gia mode infer.
DATASET_STYLES = {
    "huong_dan": {
        "name": "hướng dẫn từng bước (kiểu WikiHow / WikiLingua)",
        "prompt": "văn phong hướng dẫn từng bước: các câu mệnh lệnh ngắn, không chủ ngữ, mỗi câu là một bước "
                  "hoặc một việc cần làm, theo đúng trình tự",
        "rubric": "Mỗi câu là một hành động bắt đầu bằng động từ (Mở, Chọn, Nhấn, Chuẩn bị...); không chủ ngữ, không "
                  "giải thích dài; giữ thứ tự các bước; câu ngắn, cụ thể; khoảng 3-5 câu.",
    },
    "sapo": {
        "name": "sapo báo chí (kiểu Vietnews)",
        "prompt": "văn phong sapo báo chí: một đến hai câu mở đầu bài báo, nêu sự kiện chính (ai, việc gì, ở đâu, "
                  "khi nào) và điểm đáng chú ý nhất",
        "rubric": "Một đến hai câu cô đọng như đoạn sapo dưới tiêu đề bài báo; nêu sự kiện chính và chi tiết quan trọng "
                  "nhất; dùng lại tên riêng, số liệu, cách gọi như bài báo; không bình luận.",
    },
    "sach": {
        "name": "tóm tắt sách (kiểu bộ Book)",
        "prompt": "văn phong tóm tắt sách: kể lại nội dung chính của cuốn sách hoặc chương sách theo mạch của tác phẩm "
                  "(nhân vật, sự kiện, lập luận hoặc thông điệp chính), ở ngôi thứ ba; KHÔNG viết như tin báo, không mở "
                  "đầu bằng 'Bài viết này', 'Bài báo', 'Văn bản này'",
        "rubric": "Kể lại nội dung tác phẩm theo đúng mạch (nhân vật, diễn biến hoặc các luận điểm chính, thông điệp); "
                  "không dùng khung 'Bài viết/Bài báo/Văn bản này nói về'; không bình luận, đánh giá ngoài sách; độ dài "
                  "tương xứng bản tham chiếu.",
    },
}
STYLES_ALL = {**STYLES, **DATASET_STYLES}
