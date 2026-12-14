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
