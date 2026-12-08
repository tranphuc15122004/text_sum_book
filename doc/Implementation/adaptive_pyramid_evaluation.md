# Quy trình hiệu chỉnh context và đánh giá pyramid

[Đặc tả pyramid](../System_desigh/adaptive_pyramid_design.md) · [Kế hoạch triển khai](./adaptive_pyramid_plan.md) · [Kế hoạch nghiệm thu Phase 2](./phase2_summary_plan.md#5-hiệu-chuẩn-và-nghiệm-thu-trên-model-thật)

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

1. **Đo khả năng truy xuất.** Thử prompt đã render quanh `1024, 2048, 4096, 6144` token tại `256` và `512` token đầu ra. Các số này là mốc thử. Đếm thật và lưu số đo. Tạo dữ kiện tổng hợp có đáp án duy nhất, chèn vào khoảng 10%, 50% và 90% của phần nội dung. Dùng một dữ kiện, nhiều dữ kiện và ca cần đối chiếu dữ kiện rải xa nhau. Dùng cả nhiễu dạng nguồn sạch và nhiễu dạng bản tóm tắt con. Bộ chấm yêu cầu JSON có đúng bộ key và đúng toàn bộ giá trị; giá trị chỉ khớp một phần không được tính đúng. Chạy thử theo ma trận độ dài × vị trí × dạng bài trước, mở rộng ở vùng điểm bắt đầu giảm. [RULER](https://arxiv.org/abs/2404.06654) · [Lost in the Middle](https://arxiv.org/abs/2307.03172)
2. **Đo giữ ý theo prompt sản phẩm.** Dùng cấu trúc prompt dự kiến cho `extract`, `merge` và `compose`. Với `merge` và `compose`, chạy một lượt trên bản tóm tắt con đã được kiểm tra để đo riêng tác vụ, sau đó chạy trên đầu ra do pipeline tạo để đo mất mát tích lũy. Ghi số ý bắt buộc có trong kết quả, ý đã có ở đầu vào nhưng mất tại node, thông tin không có căn cứ, nguồn gắn sai và số lượt sinh chạm trần.
3. **Chọn cặp giới hạn.** Cho mỗi tác vụ và mức đầu ra, dùng mốc input lớn nhất thuộc dải đo liên tục đạt chuẩn. Nếu một nhóm vị trí hoặc loại nội dung trượt, hạ mốc hoặc đo thêm quanh ranh giới. Cho phiên bản đầu, dùng giới hạn bảo thủ nhất giữa các nhóm đã nghiệm thu cho cùng tác vụ. Chỉ đưa các cặp đã đo của đúng hồ sơ model vào cấu hình. Nếu chưa đo được một tác vụ thì hồ sơ vẫn là `provisional`.

Để hiệu chuẩn cách chia nhóm của Phase 2, thử các prompt gộp có tổng token gần nhau nhưng thay đổi **số node con**, **số ý bắt buộc** hoặc **token của bảng và công thức phải chép nguyên văn**. Giữ nguyên các yếu tố còn lại trong mỗi phép so sánh. Chấm cùng một chuẩn ở từng node và ở bản cuối sau nhiều lượt gộp. Báo cáo trường hợp cần giảm số node con hoặc tăng token đầu ra. Mỗi ô retention được nhóm riêng theo fan-in, số nguồn bảo vệ và số yêu cầu; không gộp mẫu từ hai cấu hình tải khác nhau dù tổng số đơn vị bằng nhau. [Thiết kế chọn nhóm theo khả năng giữ ý](../System_desigh/phase2_summary_algorithm.md#3-thiết-kế-chọn-nhóm-theo-khả-năng-giữ-ý)

## 3. So sánh cách lập pyramid

So sánh ba cấu hình trên cùng ngưỡng endpoint và cùng yêu cầu đầu ra:

- Baseline tuyến cũ, chunk mục tiêu 768 token.
- Baseline tuyến cũ, chunk mục tiêu 1.536 token.
- Tuyến thích nghi dùng hồ sơ vừa hiệu chỉnh.

Giữ cùng prompt sản phẩm, tham số sinh và cách chấm trong phép so sánh. Đo cả ba mode trên sáu sách có lớp chữ bằng Markdown sạch để so chất lượng. Chạy lại ma trận TXT/Markdown/PDF ở mức Process để kiểm tra cấu trúc và handoff. Báo cáo theo sách và mode, ghi từng lỗi nghiêm trọng riêng.

Khi cổng giữ ý được triển khai, thêm một lượt so sánh trực tiếp giữa **tuyến theo token** và **tuyến theo token cùng tải dữ kiện**. Cố định prompt, yêu cầu đầu ra và dữ liệu cho hai tuyến. Nếu muốn đo ảnh hưởng của thay đổi prompt, ghi thành phép so sánh riêng. Ca chương 100 node kiểm tra số lượt, độ phủ nguồn và giới hạn request, còn tập giữ lại dùng để đo chất lượng trên sách thật.

**Cổng nghiệm thu đề xuất cho vòng đầu**

- Truy xuất đúng tối thiểu **95%** ở từng nhóm vị trí và dạng bài của các mốc chọn. Báo cáo số ca và mẫu số mỗi nhóm. Xác nhận lại nhóm ở mốc chọn với ít nhất **20 ca độc lập** mỗi nhóm và công bố khoảng tin cậy. Kết quả này chỉ có ý nghĩa trên bộ ca đã công bố.
- Giữ **tất cả dữ kiện đánh dấu nghiêm trọng**, không có lỗi nghiêm trọng về nguồn, công thức hoặc bảng. Tỷ lệ giữ ý bắt buộc trên tập giữ lại ít nhất **90% cho từng nhóm thể loại** và không thấp hơn baseline đạt tốt nhất quá **2 điểm phần trăm**. Khóa các ngưỡng này trước khi xem đầu ra.
- Không có request vượt trần. Chương, mục và yêu cầu độ dài qua Checker. Nếu nhiều cấu hình qua cổng, chọn cấu hình giữ được nhiều ý hơn, rồi so tổng token và thời gian. Ghi chênh lệch số request và độ sâu lớn nhất để xác định nhánh nào được lợi.

## 4. Kết quả cần lưu

Mỗi request ghi `case_id`, cấu hình, tác vụ, seed, mức token dự kiến/thực tế, `finish_reason`, thời gian và kết quả chấm. Chỉ completion kết thúc bình thường mới có thể được tính đúng; phản hồi bị cắt hoặc có finish reason khác được tính sai nhưng vẫn lưu output, token và lý do kết thúc. Ca merge còn ghi fan-in, số tham chiếu bảo vệ, số yêu cầu và tổng đơn vị tải. Mỗi báo cáo nhóm theo các chiều này; profile chỉ xuất các ô đủ mẫu và đạt recall, nhưng vẫn luôn ở trạng thái `provisional`. Kết quả cần truy từ điểm tổng về dữ kiện, nguồn và đầu ra tương ứng. Lưu riêng hồ sơ JSON dùng cho planner và báo cáo giải thích các ngưỡng được chọn.

Ghi riêng số ý bắt buộc đã nêu, số ý vừa được nêu vừa dẫn đúng nguồn và lượt đầu tiên làm mất từng ý. Với mỗi chỉ số, công bố mẫu số để phân biệt thiếu ý với sai nguồn. Dùng ca thay đổi một dữ kiện trong nguồn để kiểm tra model bám văn bản đầu vào. [Ma trận kiểm chứng từ khảo sát](../System_desigh/phase2_summary_survey.md#4-ma-trận-kiểm-chứng-trước-khi-chọn-cấu-hình-phát-hành)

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

Đây là lượt dò ban đầu, không phải cổng nghiệm thu. Ngoài năm ca vị trí cơ bản, merge mặc định thay đổi fan-in `1,2,4,8`, protected reference `0,1` và requirement `0,1`; tổ hợp trùng ca cơ sở được bỏ qua. Vì vậy có 5 ca cho extract/compose và 20 ca cho merge ở mỗi cặp input/output. `--confirm` lặp tối thiểu 20 lần cho mỗi ca: ma trận mặc định là **4.800 request** (`4 input × 2 output × 20 replicas × (5 + 20 + 5)`). Với một cặp input/output, xác nhận một tác vụ extract hoặc compose cần 100 request; merge cần 400. Nếu chạy đủ ba tác vụ ở cặp đó cần 600 request. Có thể giảm grid bằng `--merge-fan-in-sizes`, `--protected-reference-counts` và `--requirement-counts`. Lưu mỗi lần chạy vào đường dẫn riêng và ghi hash checklist/tập dữ liệu cùng endpoint.

`--dry-run` chỉ dựng/đếm prompt, không đo chất lượng. Không dùng hồ sơ dry-run để kết luận cap an toàn. Runner chọn cap provisional từ vùng mốc liên tiếp đạt ngưỡng; mọi cap vẫn cần kiểm tra held-out trước khi được gắn `calibrated`.

**Lượt dry-run lịch sử ngày 23/11/2026:** đã dựng và đếm 120 prompt theo ma trận cũ bằng tokenizer Qwen3-4B đã ghim revision. Runner chạy `--dry-run`: **0/120** ca được gửi tới model và chấm, nên accuracy chưa đo và không có ngưỡng nào được hiệu chuẩn. Các log ở `/tmp/textsum_pyramid_context_dry_run*` là dữ liệu tạm, không phải nghiệm thu. Ma trận merge sau đó được mở rộng như mô tả ở trên; cần chạy lại nếu muốn có số đo cho các chiều fan-in/reference/requirement.

## 6. Bật Process v2 để thử nghiệm

Hồ sơ cần khớp model/tokenizer revision, chat-template hash và prompt version của runtime. Trong cấu hình ứng dụng:

```python
Settings(
    pyramid_plan_version=2,
    pyramid_context_profile_path=Path("artifacts/pyramid/context_profile.provisional.json"),
)
```

Hồ sơ provisional chỉ dùng cho thử nghiệm planner và tạo cảnh báo trong kết quả Summary. V1 vẫn là mặc định. Không đổi trạng thái hồ sơ bằng tay để vượt cổng; chỉ tạo hồ sơ calibrated sau khi lưu log đo thật và báo cáo held-out đạt các tiêu chí ở mục 3.

### Điều kiện profile được nhận là `calibrated`

Loader của Process kiểm tra lại bằng chứng trước khi chấp nhận profile calibrated:

- Profile trỏ đến báo cáo Needle và báo cáo held-out bằng đường dẫn tương đối nằm trong cùng thư mục. Hai file phải tồn tại, không đi qua symlink và phải khớp SHA-256 đã ghi trong profile.
- Báo cáo Needle phải khớp model/revision, tokenizer/revision, chat-template hash, prompt versions, `evaluation_run_id`, và phải là lượt chạy thật (`dry_run: false`). Với từng tác vụ `extract`, `merge`, `compose`, cặp `max_input_tokens`/`max_new_tokens` trong profile cần đủ năm nhóm kiểm tra vị trí và loại truy xuất; mỗi nhóm phải có ít nhất 20 mẫu đã đo và recall tối thiểu 95%.
- Mỗi merge retention capacity phải có nhóm fan-in tương ứng trong báo cáo, cùng mức input/output, số node con, nguồn bảo vệ và yêu cầu. Mẫu số và recall trong capacity phải khớp báo cáo; không được suy rộng sang hình dạng tải chưa đo.
- Báo cáo held-out phải khớp danh tính profile, run ID và `calibration_config_fingerprint` của đúng cấu hình model/tokenizer/template, giới hạn endpoint, prompt, task budget và retention capacity; đổi cấu hình thì phải tạo report mới. Báo cáo chứa đúng một nhóm cho mỗi loại `general_fiction`, `political`, `math_technical`. Mỗi nhóm có ít nhất 20 mẫu, recall ý bắt buộc ít nhất 90%, không có lỗi nghiêm trọng và không thấp hơn baseline tốt nhất quá 2 điểm phần trăm.

Vì vậy, JSON profile riêng lẻ hoặc report dry-run không đủ để kích hoạt calibrated. Các giai đoạn này chỉ có thể hoàn tất khi đã có log endpoint thật và đánh giá held-out từ các bộ dữ liệu đã khóa.
