# Kết quả benchmark Qwen3-4B trên Tesla T4

## Thiết kế

Bộ dữ liệu phiên bản 2 có 9 ca chấm chất lượng và 4 ca kiểm tra lỗi đầu vào. Bản tham chiếu và 45 dữ kiện chấm được lưu cùng nguồn đã khóa SHA-256. Hai ca dùng đoạn trích sách thật; bảy ca dùng văn bản có dữ kiện kiểm soát được. Ma trận phủ đủ ba thể loại, ba chế độ và ba dạng nguồn. Có ca giữ nguyên bảng/công thức, ca nhiều chương ngắn, ca chương dài lệch kích thước và ca vượt cửa sổ context. [Nguồn và đáp án](../dataset/manifest.json) · [Kế hoạch](../plans/benchmark.md)

Qwen3-4B chạy FP16 trên Tesla T4 với PyTorch 2.6.0 CUDA 12.4 và Transformers 4.57.6. Revision là `1cfa9a7208912126459214e8b04321603b3df60c`. Product chạy qua `summarize_book` và client HTTP hiện có. Endpoint thử nghiệm tương thích chat completions và gom lô suy luận. Tất cả phép sinh dùng cùng revision, chat template không thinking, cửa sổ 8.192 token, seed 42, temperature 0,7, top-p 0,8 và top-k 20. Profile vẫn là `provisional`. Các lượt chạy dùng chung hàng đợi GPU nên số giây theo job không đại diện cho độ trễ phục vụ riêng từng request.

## Cách chấm

- **Giữ ý** là tỷ lệ dữ kiện trong checklist được nhận diện bằng dấu hiệu đã khóa, trong một vùng văn bản gần nhau. Mỗi ca có cùng trọng số. Giữ ý nghiêm trọng tính riêng trên các dữ kiện được đánh dấu.
- **Giới hạn từ, cấu trúc và khối nguồn** được kiểm tra độc lập. Bản giao đạt độ dài khi số từ nằm trong khoảng của ca. Công thức và bảng được so nguyên khối.
- **ROUGE-L F1** đo trùng lặp dãy từ với tham chiếu. Bảng dữ liệu kèm ROUGE-1/2 F1. Đối chiếu nguồn bổ sung cho các lỗi mà trùng lặp từ không phát hiện được. [ROUGE](https://aclanthology.org/W04-1013/) · [SummEval](https://aclanthology.org/2021.tacl-1.24/)
- **Có đầu ra** của pipeline yêu cầu `FINISH_COMPLETE` và tệp cuối có hash hợp lệ. Baseline yêu cầu có văn bản hoàn thành theo phương thức của nó. Ca không có đầu ra đóng góp 0 vào điểm end-to-end. Bản nháp được chấm riêng và không được tính là bản giao.

Đây là bộ thử chẩn đoán. Dấu hiệu regex phát hiện 42/45 dữ kiện ngay cả trên các bản tham chiếu; có trường hợp diễn đạt tương đương như “8 and 12 percent” không khớp mẫu nhận diện từng giá trị phần trăm. Độ phủ regex không đo độ chính xác tổng quát của mọi nhận định. Các trường hợp quyết định được kiểm tra lại với văn bản nguồn.

## Cổng đầu vào và planner

Tệp quá ngắn, tệp không tồn tại và PDF chỉ có ảnh khi thiếu OCR đều dừng ở Process với các mã lần lượt là 0, 4 và 4. Yêu cầu `250 words` làm Process trả mã 5 vì bộ đọc từ định tính gọi `.casefold()` trên giá trị rỗng. [Guard results](guards.json)

Ca planner có một chương 120 L0 và một chương 1 L0. Việc đọc lại handoff giữ đủ 121 chunk theo thứ tự. Hai node merge có 111 và 10 con; node 111 con có prompt dự kiến 5.196 token, sát trần tác vụ 5.200. Mọi node nằm trong trần token dự kiến. Đây là kết quả lập kế hoạch, không có cuộc gọi model. Độ giữ dữ kiện khi gộp 111 con vẫn chưa được đo. [Planner stress](planner_stress.json)

## Vết lỗi dễ tái hiện

- `technical-falcon` đi qua Process với 9 L0. Node `L1_L0_chunk_0005` bị cắt ở 309 token. Lần thử lại dùng trần 480 token và vẫn bị cắt. Summary kết thúc lỗi trước khi có bản nháp.
- `fiction-door` giữ bản nháp có lỗi ghi séc 100 bảng. Sau hai phản hồi bị cắt và các lỗi xác minh độ phủ, job dừng ở `SUMMARY_REVIEW`. [Đối chiếu với nguồn](manual_audit.md)

## Bốn baseline đã hoàn thành

| Phương pháp | Có đầu ra | Giữ ý | Giữ ý nghiêm trọng | ROUGE-L F1 | Đạt độ dài | Đúng heading | Request model | Token đầu ra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Lead | 9/9 | 71,1% | 71,7% | 22,5% | 7/9 | 3/9 | 0 | 0 |
| Qwen trực tiếp | 9/9 | 75,6% | 76,1% | 20,2% | 4/9 | 8/9 | 9 | 2.980 |
| Qwen map–reduce 768 | 9/9 | 77,8% | 78,9% | 16,9% | 4/9 | 4/9 | 31 | 7.896 |
| Qwen map–reduce 1.536 | 9/9 | 64,4% | 65,9% | 15,0% | 4/9 | 4/9 | 24 | 6.301 |

Map–reduce 768 giữ 35/45 ý. Qwen trực tiếp giữ 34/45 và dùng ít request hơn. Chênh một dữ kiện trên chín tài liệu chỉ mô tả lượt thử này. Lead đứng đầu ROUGE-L vì trích văn bản gần với cách diễn đạt nguồn, trong khi bỏ bốn trong năm dữ kiện của ca dài. Trên ca kỹ thuật có bảng/công thức, Qwen trực tiếp giữ 2/2 khối nguyên văn. Hai tuyến map–reduce giữ số liệu trong văn xuôi nhưng không giữ nguyên các khối. [Ví dụ đối chiếu](manual_audit.md)
