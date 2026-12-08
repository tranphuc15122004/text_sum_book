# Khảo sát hệ thống tóm tắt sách và tài liệu dài cho Phase 2

Khảo sát ngày 25/11/2026. Ưu tiên hệ thống tóm tắt được sách hoặc tài liệu lớn, mã và tài liệu công khai về cách gộp theo ngân sách, cùng nghiên cứu có phép đo độ phủ và độ đúng của bản tóm tắt. Kết quả dưới đây dựa trên tài liệu chính thức, mã công khai và công trình của tác giả. Chất lượng trên Qwen3-4B và sách của dự án cần đo riêng. [Đặc tả Phase 2](./phase2_summary_algorithm.md)

**Đề xuất chính.** Dùng cây gộp theo token hiện có làm đường cơ sở. Ưu tiên giữ địa chỉ bằng chứng qua các lượt gộp và kiểm thử xem một dữ kiện **có được giữ lại, có đúng nguồn, và mất ở lượt nào**. Sau đó dùng số đo để quyết định có cần giới hạn số node con, tăng ngân sách đầu ra hay chia lại nhóm.

## 1. Hệ thống gần với cơ chế gộp của Phase 2

| Hệ thống | Cơ chế công khai | Bài học áp dụng |
| --- | --- | --- |
| **CompLiTT v2** | Pipeline CLI cho sách lịch sử. Bước `resume` chia văn bản, nén từng phần và lặp cho đến khi nội dung ghép vừa context. Repo lưu kết quả trung gian theo model và quản lý phiên bản prompt. CLI mô tả cận theo **ký tự** và mục tiêu nén khoảng **10%**. Phiên bản v2 được repo ghi là bài báo đang phản biện. [CompLiTT](https://github.com/luishresende/complitt) | Gần nhất trong khảo sát về bài toán tóm tắt sách đầu cuối. Lưu số đo theo từng lượt và phiên bản prompt để tìm nơi mất ý. Phase 2 dùng tokenizer và chọn mức nén theo kết quả thử trên Qwen3-4B. |
| **LlamaIndex TreeSummarize** | Đóng gói lại các đoạn theo dung lượng prompt, tóm tắt các nhóm rồi dùng kết quả làm đầu vào cho vòng kế tiếp. Khi đóng gói còn một nhóm, nó sinh đáp án cuối. [Mã và tài liệu TreeSummarize](https://developers.llamaindex.ai/python/framework-api-reference/response_synthesizers/tree_summarize/) | Đếm lại bằng văn bản thật sau mỗi lượt. Với sách theo chương, đích của mỗi nhánh là **viết được mục**. Một mục có thể soạn ngay từ nhiều node đã vừa prompt. |
| **LangChain Classic `ReduceDocumentsChain`** | Đo độ dài prompt của bước kết hợp, chia các đoạn liên tiếp khi vượt `token_max`, gộp rồi đo lại. Có tùy chọn giới hạn số lần gộp và xử lý lỗi khi một đoạn riêng đã quá cận. [Mã ReduceDocumentsChain](https://github.com/langchain-ai/langchain/blob/master/libs/langchain/langchain_classic/chains/combine_documents/reduce.py) | Dùng làm đối chiếu cho luồng gộp. Quy tắc v2 yêu cầu mỗi lượt làm giảm số node đang chờ. Cần kiểm thử cả trường hợp một node quá lớn, nhóm toàn node lẻ và trường hợp đầu ra gộp làm prompt kế tiếp vẫn vượt cận. |
| **RAPTOR** | Xây cây truy hồi từ các cụm văn bản được gom theo độ liên quan ngữ nghĩa, rồi tóm tắt đệ quy. Khi trả lời câu hỏi, hệ thống có thể lấy thông tin từ nhiều mức chi tiết. [Bài báo RAPTOR](https://arxiv.org/abs/2401.18059) | Tham khảo cho Mode 3 hoặc bước truy bằng chứng theo chủ đề. Với Mode 2, nhóm theo thứ tự và phạm vi chương giúp kiểm tra độ phủ và giữ mạch. Cụm liên chương là phương án thử nếu dàn ý chủ đề hiện tại bỏ sót liên hệ. |

### Truy từ một ý về đoạn gốc

**Gemini Notebook**, tên hiện tại của NotebookLM, cho phép mở trích dẫn để xem đoạn gốc trong ngữ cảnh. **Claude Citations** trả về vị trí theo trang PDF, dải ký tự hoặc dải khối nội dung tùy loại nguồn. Hai sản phẩm này là tham chiếu cho cách biểu diễn và mở nguồn. Các tài liệu được khảo sát mô tả hành vi trích dẫn công khai. [Google Help](https://support.google.com/gemininotebook/answer/16179559) · [Thông báo đổi tên của Google](https://blog.google/innovation-and-ai/products/gemini-notebook/notebooklm-gemini-notebook/) · [Claude Citations](https://platform.claude.com/docs/en/build-with-claude/citations)

**Áp dụng cho Phase 2.** Mỗi dữ kiện bắt buộc cần trỏ đến đoạn L0, khối công thức hoặc ô bảng đủ cụ thể để đối chiếu. Node cha giữ tham chiếu đó trong metadata ngay cả khi phải lược bớt chi tiết khỏi phần văn xuôi. Checker mở đúng nguồn trước khi xác nhận. Ví dụ, lưu ID bảng cùng hàng, cột và đơn vị để phát hiện trường hợp giá trị đúng nhưng đơn vị sai. [Thiết kế giữ và kiểm chứng bằng chứng](./phase2_summary_algorithm.md#3-thiết-kế-chọn-nhóm-theo-khả-năng-giữ-ý)

## 2. Nghiên cứu gần với cách nghiệm thu của dự án

| Công trình | Điều đã được nghiên cứu | Cách dùng trong Phase 2 |
| --- | --- | --- |
| **BooookScore** · ICLR 2024 | So sánh gộp phân cấp với cập nhật bản tóm tắt tuần tự. Trong thí nghiệm của tác giả, gộp phân cấp đạt điểm mạch lạc cao hơn, còn cập nhật tuần tự giữ nhiều chi tiết hơn. [Bài báo BooookScore](https://arxiv.org/abs/2310.00785) | Chấm riêng mạch lạc và độ phủ. Kiểm thử đoạn nối, trình tự và quan hệ nhân quả, nhất là ở ranh giới nhóm gộp. |
| **FABLES** · 2024 | Gắn nhãn từng mệnh đề trong bản tóm tắt sách, đồng thời ghi nhận ý bị bỏ sót. Nghiên cứu phát hiện xu hướng nhấn mạnh phần cuối sách trong mẫu được khảo sát. [Bài báo FABLES](https://arxiv.org/abs/2404.01261) · [Dữ liệu và chú giải](https://github.com/mungg/FABLES) | Đưa ý bắt buộc vào checklist trước khi sinh, ở đầu, giữa và cuối chương. Đối chiếu cả câu có trong L4 và dữ kiện lẽ ra phải xuất hiện. |
| **SummHay** · EMNLP 2024 | Tạo tập tài liệu có danh sách ý và nguồn chuẩn. Đánh giá khả năng giữ ý và trích dẫn bằng các phép đo riêng. Tập gốc dùng tin tức và hội thoại. [Bài báo SummHay](https://aclanthology.org/2024.emnlp-main.552/) | Dùng cách đo cho ca sách nội bộ. Một ý diễn đạt đúng vẫn có thể bị đánh dấu sai nguồn. |
| **HAMLET** · preprint 2025 | Đánh giá khả năng hiểu sách ở mức toàn sách, nhánh và chi tiết. Báo cáo các điểm yếu ở chi tiết và ảnh hưởng của vị trí. [Bài báo HAMLET](https://arxiv.org/abs/2508.19578) | Trong fixture 100 node, đặt dữ kiện ở đầu, giữa và cuối. Đo ở L1, mỗi lượt gộp và L4 để xác định bước đầu tiên làm mất ý. |
| **Stress Testing Factual Consistency Metrics** · ACL 2026 và **DeScribe** · Findings AACL 2026 | Nghiên cứu ACL cho thấy nhiều bộ chấm thiếu ổn định khi câu được diễn đạt lại hoặc có nhiều thông tin. DeScribe kiểm tra cả mệnh đề riêng lẻ và quan hệ giữa các câu. [Nghiên cứu ACL 2026](https://aclanthology.org/2026.acl-long.1472/) · [DeScribe](https://aclanthology.org/2026.findings-aacl.141/) | Cho Checker đối chiếu đoạn gốc đủ ngữ cảnh. Kiểm thử cặp câu tương đương và cặp chỉ sai thời điểm, nguyên nhân hoặc đơn vị. |

Một nghiên cứu năm 2026 cho thấy trên sách nổi tiếng, ở một số trường hợp bản tạo từ kiến thức sẵn có của model có thể đạt điểm cao hơn bản dùng toàn văn. Vì dự án có sách phổ biến trong tập thử, thêm ca đối chứng từ một đoạn sách công cộng được phép chỉnh sửa. Đổi một dữ kiện trong đoạn và kiểm tra model có bám đúng phiên bản đầu vào hay không. Ca này giúp phát hiện khi bản tóm tắt dựa vào thông tin quen thuộc. [Nghiên cứu về đọc và ghi nhớ khi tóm tắt sách](https://arxiv.org/abs/2603.09981)

## 3. Những thay đổi đề xuất cho kế hoạch Phase 2

1. **Dùng tuyến hiện tại làm đường cơ sở có số đo.** Với cùng model, prompt, độ dài đích và văn bản nguồn, ghi số node con, tổng token đầu vào, token đầu ra, số lượt gộp và thời gian. Khi lập lại nhóm ở runtime, mã ước lượng phần dành cho đầu ra gộp bằng `0.55 × số token của các bản con`, làm tròn lên, đặt mức tối thiểu 32 rồi chặn theo cận tác vụ. Ghi đây là quy tắc hiện có để so sánh khi thử hồ sơ đã hiệu chuẩn. [Cách tính trong mã hiện tại](../../src/phase2_summary/pyramid_executor.py#L399-L413)
2. **Lưu bằng chứng cùng node, theo dõi riêng phần văn xuôi.** Cùng một ý có thể được diễn đạt trong bản cha, truy xuất được từ nguồn, hoặc đã được đối chiếu. Ghi đúng trạng thái vì một tham chiếu còn tồn tại chưa xác nhận ý đã vào bản nháp. Ưu tiên kiểm tra dữ kiện nghiêm trọng và các tham chiếu `deferred` trước khi bàn giao. [Claude Citations](https://platform.claude.com/docs/en/build-with-claude/citations) · [FABLES](https://arxiv.org/abs/2404.01261)
3. **Đo số node con độc lập với độ dài.** Giữ tổng token gần bằng nhau rồi thay lần lượt số node con, số dữ kiện và lượng bảng/công thức phải giữ. Đồng thời thử một lượt gộp và nhiều lượt gộp. Nếu số node con ảnh hưởng chất lượng trong vùng token đang dùng, đưa cận đã đo vào hồ sơ tác vụ. Nếu tải dữ kiện giải thích phần lớn sai lệch, dùng tải dữ kiện để quyết định chia nhóm. [Tham chiếu cách đo độ phủ và nguồn của SummHay](https://aclanthology.org/2024.emnlp-main.552/)
4. **Kiểm tra độ đúng và độ phủ có địa chỉ nguồn.** Checker đối chiếu các mệnh đề quan trọng trong L4 với nguồn. Checklist khóa trước dùng để tìm dữ kiện bắt buộc bị bỏ sót. Refiner sửa mục có lỗi rồi kiểm tra lại đoạn nối, độ dài và sự nhất quán. Kiểm tra hai câu riêng lẻ có thể đều đúng nhưng thứ tự hoặc quan hệ nhân quả giữa chúng bị đảo. [FABLES](https://arxiv.org/abs/2404.01261) · [DeScribe](https://aclanthology.org/2026.findings-aacl.141/)

## 4. Ma trận kiểm chứng trước khi chọn cấu hình phát hành

| Ca kiểm chứng | Điều cần đo |
| --- | --- |
| **Chương 100 node L1** | Số lượt, số node con mỗi nhóm, lượt đầu tiên mất từng ý, độ phủ nguồn theo thứ tự. |
| **Cùng tổng token, khác số node con** | Độ phủ và độ đúng nguồn khi thay số node và giữ các biến khác gần như nhau. |
| **Cùng số node, khác tải dữ kiện** | Mức đầu ra cần thiết để giữ bảng, công thức, số liệu và quan hệ nhân quả. |
| **Dữ kiện tổng hợp đã thay đổi và trích dẫn gây nhiễu** | Bám dữ kiện trong bản đầu vào, tìm đúng đoạn gốc và phát hiện nguồn sai. |
| **Hai mục liền kề hoặc buộc truy hai đoạn** | Giữ trình tự, chủ thể và nguyên nhân–kết quả qua ranh giới gộp. |

Báo cáo **tỷ lệ giữ ý**, **tỷ lệ dẫn đúng nguồn trên các ý đã nêu** và **tỷ lệ ý bắt buộc vừa được giữ vừa dẫn đúng nguồn**. Ví dụ, có bốn ý bắt buộc, bản nháp giữ ba ý và dẫn đúng hai. Ba số lần lượt là `3/4`, `2/3` và `2/4`. Kèm theo số lỗi nghiêm trọng và chi phí của từng tuyến. Cặp chỉ số đầu giúp phân biệt bỏ sót với dẫn sai. Chỉ số thứ ba đo phần đã sẵn sàng để đối chiếu. Đây là cách áp dụng riêng của dự án, tham khảo cách đánh giá độ phủ và nguồn trong SummHay. [SummHay](https://aclanthology.org/2024.emnlp-main.552/) · [Quy trình nghiệm thu hiện có](../Implementation/adaptive_pyramid_evaluation.md)

Thứ tự đề xuất là khóa fixture và đường cơ sở, làm truy vết nguồn và Checker cho một mẫu đại diện, rồi đo lợi ích của cổng giữ ý trước khi mở rộng cho đủ ba mode. Sơ đồ cây, schema v2 và contract Process–Summary đã có để thực hiện các phép so sánh trên cùng đầu vào. [Kế hoạch triển khai Phase 2](../Implementation/phase2_summary_plan.md)
