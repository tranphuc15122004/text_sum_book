# Quy trình hiệu chỉnh context và đánh giá pyramid

[Đặc tả pyramid](../System_desigh/adaptive_pyramid_design.md) · [Kế hoạch triển khai](./adaptive_pyramid_plan.md)

Thí nghiệm trả lời hai câu hỏi. Mỗi tác vụ của Qwen3-4B có thể dùng bao nhiêu token mà vẫn giữ thông tin đáng tin cậy? Khi đưa các ngưỡng đó vào planner, độ sâu và mức nén nào giữ được nội dung của cả cuốn sách với chi phí hợp lý?

## 1. Hồ sơ chạy và dữ liệu

Ghim checkpoint và tokenizer tại revision `1cfa9a7208912126459214e8b04321603b3df60c` cho lần đo đầu. Lưu cấu hình endpoint vLLM trên T4, hash chat template và prompt, tham số sinh, seed, số request đồng thời và phiên bản bộ dữ liệu. Khởi đầu với giới hạn endpoint 8.192 token và `enable_thinking=False`, theo cấu hình phát triển hiện có. Mỗi cấu hình đọc cùng bộ nguồn, checklist và quy tắc chấm. [Cấu hình phục vụ](./phase1_process_plan_21_11_26.md#mốc-4-nối-qwen3-4b-và-chạy-nghiệm-thu-process)

| Bộ dữ liệu | Vai trò |
| --- | --- |
| Ba mẫu medium trong `data/sample/manifest.json` | Hiệu chỉnh với *Jekyll and Hyde*, *Communist Manifesto* và *Matrix Calculus*. Chọn trước hai mục mỗi sách theo độ dài hoặc mật độ công thức. |
| Ba mẫu book scale | Tập giữ lại gồm *Treasure Island*, *Representative Government* và *Financial Derivatives*. Chọn trước các mục đại diện, có ca nhiều chương ngắn, chương dài, bảng và công thức. |
| Fixture tổng hợp | Giữ ổn định cấu trúc dễ kiểm tra, gồm nhiều chương ngắn, một nhánh dài hơn hẳn và bảng vượt trần. Dùng cho hồi quy planner và mô phỏng đổi tuyến. |
| PDF scan 8 trang | Nghiệm thu Marker riêng, kiểm tra thứ tự đọc cùng tiêu đề, dữ kiện và công thức đã đánh dấu. |

Trước khi sinh kết quả, khóa danh sách `case_id`, vị trí nguồn, dữ kiện bắt buộc, dạng diễn đạt tương đương được chấp nhận và lỗi nghiêm trọng của mỗi ca. Với bảng, ghi rõ tên bảng, hàng, cột và đơn vị. Với công thức, ghi ký hiệu, điều kiện áp dụng và biểu thức cần giữ. Với truyện và chính trị, chấm theo quan hệ nhân quả, chủ thể, sự kiện và trình tự. Lưu checklist cùng hash nguồn và manifest. Nếu sửa quy tắc sau khi xem tập giữ lại, chạy vòng mới với tập kiểm tra độc lập.

## 2. Đo ngưỡng theo tác vụ

1. **Đo khả năng truy xuất.** Thử prompt đã render quanh `1024, 2048, 4096, 6144` token tại `256` và `512` token đầu ra. Các số này là mốc thử. Đếm thật và lưu số đo. Tạo dữ kiện tổng hợp có đáp án duy nhất, chèn vào khoảng 10%, 50% và 90% của phần nội dung. Dùng một dữ kiện, nhiều dữ kiện và ca cần đối chiếu dữ kiện rải xa nhau. Dùng cả nhiễu dạng nguồn sạch và nhiễu dạng bản tóm tắt con. Chấm exact match sau chuẩn hóa với giá trị đơn giản và điểm đủ từng dữ kiện với ca nhiều bằng chứng. Chạy thử theo ma trận độ dài × vị trí × dạng bài trước, mở rộng ở vùng điểm bắt đầu giảm. [RULER](https://arxiv.org/abs/2404.06654) · [Lost in the Middle](https://arxiv.org/abs/2307.03172)
2. **Đo giữ ý theo prompt sản phẩm.** Dùng cấu trúc prompt dự kiến cho `extract`, `merge` và `compose`. Với `merge` và `compose`, chạy một lượt trên bản tóm tắt con đã được kiểm tra để đo riêng tác vụ, sau đó chạy trên đầu ra do pipeline tạo để đo mất mát tích lũy. Ghi số ý bắt buộc có trong kết quả, ý đã có ở đầu vào nhưng mất tại node, thông tin không có căn cứ, nguồn gắn sai và số lượt sinh chạm trần.
3. **Chọn cặp giới hạn.** Cho mỗi tác vụ và mức đầu ra, dùng mốc input lớn nhất thuộc dải đo liên tục đạt chuẩn. Nếu một nhóm vị trí hoặc loại nội dung trượt, hạ mốc hoặc đo thêm quanh ranh giới. Cho phiên bản đầu, dùng giới hạn bảo thủ nhất giữa các nhóm đã nghiệm thu cho cùng tác vụ. Chỉ đưa các cặp đã đo của đúng hồ sơ model vào cấu hình. Nếu chưa đo được một tác vụ thì hồ sơ vẫn là `provisional`.

## 3. So sánh cách lập pyramid

So sánh ba cấu hình trên cùng ngưỡng endpoint và cùng yêu cầu đầu ra:

- Baseline tuyến cũ, chunk mục tiêu 768 token.
- Baseline tuyến cũ, chunk mục tiêu 1.536 token.
- Tuyến thích nghi dùng hồ sơ vừa hiệu chỉnh.

Giữ cùng prompt sản phẩm, tham số sinh và cách chấm trong phép so sánh. Đo cả ba mode trên sáu sách có lớp chữ bằng Markdown sạch để so chất lượng. Chạy lại ma trận TXT/Markdown/PDF ở mức Process để kiểm tra cấu trúc và handoff. Báo cáo theo sách và mode, ghi từng lỗi nghiêm trọng riêng.

**Cổng nghiệm thu đề xuất cho vòng đầu**

- Truy xuất đúng tối thiểu **95%** ở từng nhóm vị trí và dạng bài của các mốc chọn. Báo cáo số ca và mẫu số mỗi nhóm. Xác nhận lại nhóm ở mốc chọn với ít nhất **20 ca độc lập** mỗi nhóm và công bố khoảng tin cậy. Kết quả này chỉ có ý nghĩa trên bộ ca đã công bố.
- Giữ **tất cả dữ kiện đánh dấu nghiêm trọng**, không có lỗi nghiêm trọng về nguồn, công thức hoặc bảng. Tỷ lệ giữ ý bắt buộc trên tập giữ lại ít nhất **90% cho từng nhóm thể loại** và không thấp hơn baseline đạt tốt nhất quá **2 điểm phần trăm**. Khóa các ngưỡng này trước khi xem đầu ra.
- Không có request vượt trần. Chương, mục và yêu cầu độ dài qua Checker. Nếu nhiều cấu hình qua cổng, chọn cấu hình giữ được nhiều ý hơn, rồi so tổng token và thời gian. Ghi chênh lệch số request và độ sâu lớn nhất để xác định nhánh nào được lợi.

## 4. Kết quả cần lưu

Mỗi request ghi `case_id`, cấu hình, tác vụ, seed, ID node, ID nguồn, mức token dự kiến/thực tế, lý do kết thúc, thời gian và kết quả chấm. Mỗi tài liệu có bảng tóm tắt chất lượng, chi phí, đường gộp và lỗi. Kết quả cần truy từ điểm tổng về dữ kiện, nguồn và đầu ra tương ứng. Lưu riêng hồ sơ JSON dùng cho planner và báo cáo giải thích các ngưỡng được chọn.

Nếu endpoint chưa chạy được, xác minh runner và planner bằng fixture cùng tokenizer cục bộ. Đánh dấu kết quả chất lượng là chưa đo. Chỉ chuyển hồ sơ sang `calibrated` sau khi có log từ endpoint thật và kết quả tập giữ lại đạt cổng.

## 5. Chạy runner đã triển khai

Chạy từ thư mục gốc repository. Tokenizer phải có sẵn trong cache nếu dùng `--local-files-only`; vLLM phải phục vụ model/revision tương ứng. Runner lưu từng ca vào JSONL, nhóm điểm vào file `.summary.json` và tùy chọn xuất hồ sơ JSON. Hồ sơ xuất luôn là `provisional`, kể cả khi mọi fixture trả lời đúng.

```bash
python scripts/evaluate_pyramid_context.py \
  --model Qwen/Qwen3-4B \
  --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --tokenizer Qwen/Qwen3-4B \
  --tokenizer-revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --base-url http://127.0.0.1:8000/v1 \
  --endpoint-context 8192 \
  --tasks extract,merge,compose \
  --input-sizes 1024,2048,4096,6144 \
  --output-sizes 256,512 \
  --replicas 1 \
  --output-jsonl artifacts/pyramid/needle.jsonl \
  --profile-output artifacts/pyramid/context_profile.provisional.json
```

Đây là lượt dò ban đầu, không phải cổng nghiệm thu. `--confirm` nâng số lần lặp lên tối thiểu 20 cho **mọi ô** trong ma trận đã chọn; ma trận mặc định tương ứng 2.400 request. Để xác nhận một cap/output đã chọn, thu hẹp ma trận trước, ví dụ `--input-sizes 2048 --output-sizes 256 --confirm` (100 request cho một tác vụ; 300 nếu chạy cả ba tác vụ). Lưu mỗi lần chạy vào đường dẫn riêng và ghi lại hash checklist/tập dữ liệu cùng endpoint.

`--dry-run` chỉ dựng/đếm prompt, không đo chất lượng. Không dùng hồ sơ dry-run để kết luận cap an toàn. Runner chọn cap provisional từ vùng mốc liên tiếp đạt ngưỡng; mọi cap vẫn cần kiểm tra held-out trước khi được gắn `calibrated`.

**Lượt kiểm tra offline ngày 23/11/2026:** đã dựng và đếm 120 prompt cho ba tác vụ, bốn mức input (`1024, 2048, 4096, 6144`) và hai mức output (`256, 512`) bằng tokenizer Qwen3-4B đã ghim revision. Runner hoàn tất ở chế độ dry-run: **0/120** ca được gửi tới model và chấm, nên accuracy chưa đo và không có ngưỡng nào được hiệu chuẩn. JSONL cùng báo cáo của lượt này nằm trong `/tmp/textsum_pyramid_context_dry_run.jsonl` và các file cùng tiền tố; đây là log cục bộ tạm thời, không phải kết quả nghiệm thu.

## 6. Bật Process v2 để thử nghiệm

Hồ sơ cần khớp model/tokenizer revision, chat-template hash và prompt version của runtime. Trong cấu hình ứng dụng:

```python
Settings(
    pyramid_plan_version=2,
    pyramid_context_profile_path=Path("artifacts/pyramid/context_profile.provisional.json"),
)
```

Hồ sơ provisional chỉ dùng cho thử nghiệm planner và tạo cảnh báo trong kết quả Summary. V1 vẫn là mặc định. Không đổi trạng thái hồ sơ bằng tay để vượt cổng; chỉ tạo hồ sơ calibrated sau khi lưu log đo thật và báo cáo held-out đạt các tiêu chí ở mục 3.
