# Cách Phase 2 xây cây tóm tắt từ các node con

Phase 2 xây cây **từ dưới lên**. Ở mỗi lượt, nó đọc danh sách node con theo thứ tự nguồn, gom những node liền nhau thành nhóm và tạo **một node cha cho mỗi nhóm được gộp**. Bản tóm tắt của các node cha trở thành đầu vào cho lượt tiếp theo.

## 1. Từ sáu node con thành hai node cha

Giả sử tầng `L−1` có sáu node `n1` đến `n6`. Một lượt gộp có thể tạo ra hai node ở tầng `L`.

```text
Tầng L                   m1                     m2
                        / | \                  / | \
Tầng L−1              n1  n2  n3             n4  n5  n6
```

| Node được tạo | `child_ids` theo thứ tự | Phạm vi của bản tóm tắt |
| --- | --- | --- |
| `m1` | `[n1, n2, n3]` | Nội dung của `n1` đến `n3` |
| `m2` | `[n4, n5, n6]` | Nội dung của `n4` đến `n6` |

Đây là **hai lần gọi model**. Lần đầu đọc ba bản con để viết `m1`. Lần thứ hai đọc ba bản con tiếp theo để viết `m2`. Mỗi node cha lưu danh sách con và danh sách chunk L0 mà các node con đại diện. Sau lượt này, danh sách đang chờ xử lý là `[m1, m2]`.

## 2. Vì sao nhóm đầu dừng ở n3?

Giả sử tất cả các bản con dài **900 token**. Trong ví dụ, chỉ dẫn và thông tin nguồn chiếm khoảng **300 token** mỗi prompt. Cận đầu vào của tác vụ gộp là **3.200 token** sau khi đã tính phần dành cho đầu ra. Khi chạy thật, hệ thống dựng toàn bộ prompt rồi đếm bằng tokenizer. [Cách tính ngân sách](./adaptive_pyramid_design.md#2-ngân-sách-từng-node)

| Bước thử | Prompt ước tính | Quyết định |
| --- | ---: | --- |
| Bắt đầu với `[n1]` | `1 × 900 + 300 = 1.200` | Mở nhóm đầu |
| Thêm `n2` | `2 × 900 + 300 = 2.100` | Giữ `n2` trong nhóm |
| Thêm `n3` | `3 × 900 + 300 = 3.000` | Giữ `n3` trong nhóm |
| Thử thêm `n4` | `4 × 900 + 300 = 3.900` | Vượt cận. Chốt `[n1, n2, n3]` để tạo `m1`. Mở nhóm mới với `n4` |
| Thêm `n5` rồi `n6` | `3 × 900 + 300 = 3.000` | Hết danh sách. Tạo `m2` từ `[n4, n5, n6]` |

**Ba node con là kết quả của phép tính trong ví dụ.** Nếu mỗi bản con dài 1.300 token và phần chỉ dẫn vẫn khoảng 300 token, hai bản con chiếm 2.900 token, còn ba bản con chiếm 4.200 token. Với cùng cận 3.200, sáu node sẽ thành **ba nhóm hai node**.

Nếu thêm `n7` dài 900 token, nhóm thứ hai cũng vượt cận khi thử nhận node thứ tư. `n7` vừa ngân sách khi đứng riêng, nên được chuyển thẳng sang bước sau. Danh sách lúc đó là `[m1, m2, n7]`. Nhờ vậy một nhánh có thể đi qua ít lượt gộp hơn nhánh khác. [Thuật toán lập tuyến v2](./adaptive_pyramid_design.md#3-thuật-toán-lập-tuyến)

## 3. Khi nào cần tạo thêm một tầng?

Trước khi gộp, Phase 2 thử dựng prompt cho **bước đích**, ví dụ soạn mục tóm tắt của một chương. Dùng cả sáu bản ban đầu sẽ cần khoảng `6 × 900 + 300 = 5.700 token`. Nếu bước đích chỉ cho phép 1.800 token, Phase 2 tạo `m1` và `m2` như trên rồi thử lại.

Giả sử `m1` sinh ra **430 token**, `m2` sinh ra **460 token**. Prompt bước đích giờ còn khoảng `430 + 460 + 300 = 1.190 token`.

| Cận đầu vào của bước đích | Phase 2 làm gì với `[m1, m2]`? |
| ---: | --- |
| **1.800 token** | 1.190 token vừa cận. Soạn mục trực tiếp từ hai bản gộp. |
| **1.000 token** | 1.190 token vượt cận soạn mục, nhưng vẫn vừa cận gộp 3.200. Tạo `p1` ở tầng `L+1` từ `m1` và `m2`. Nếu `p1` sinh 400 token, prompt soạn mục còn khoảng `400 + 300 = 700 token`. |

```text
Trường hợp cần thêm một lượt gộp

Tầng L+1                          p1
                                 /  \
Tầng L                         m1    m2

Bước kế tiếp             Soạn mục từ p1
```

Sau mỗi lượt, Phase 2 đếm lại prompt bằng đầu ra thực tế. Nó dừng gộp ngay khi bước đích vừa ngân sách. Nếu đã hết cách giảm số node mà vẫn giữ đủ nguồn, nó báo lỗi cho nhánh đó. Quy tắc này xác định độ sâu của từng nhánh.

## 4. Ví dụ một chương có 100 bản L1

Giả sử prompt soạn mục của chương vượt cận khi nhận cả 100 bản. Với bộ số liệu minh họa dưới đây, mỗi nhóm gộp nhận tối đa bốn node trong từng lượt.

| Lượt | Cách gộp | Số node chuyển sang bước sau |
| --- | --- | ---: |
| 1 | 25 nhóm, mỗi nhóm gộp 4 node | 25 |
| 2 | 6 nhóm gộp 24 node, chuyển tiếp 1 node lẻ | 7 |
| 3 | Gộp 7 node thành hai nhóm 4 và 3 nếu bước soạn mục vẫn vượt cận | 2 |

Nếu 7 bản đã vừa prompt soạn mục, chương dừng sau lượt 2. Nếu cần lượt 3, Phase 2 thử lại với 2 bản gộp. Khi soạn mục, số lượng đầu vào nhỏ đi nhưng các liên kết cha–con vẫn giữ đường về đủ 100 chunk. Con số bốn trong bảng chỉ dùng để minh họa cách đếm. Khi chạy, mỗi nhóm chốt theo prompt và kích thước các bản con của chính nhóm đó. [Đặc tả thuật toán](./phase2_summary_algorithm.md#2-thuật-toán-v2-theo-token)

## 5. L0, L1 và L4 nằm ở đâu?

- **L0** là các chunk văn bản sạch do Phase 1 bàn giao.
- **L1** là các bản tóm tắt đầu tiên của L0. Trong ví dụ, `n1` đến `n6` có thể là sáu bản L1 của cùng một chương. Khi đó `m1` và `m2` là các node ở lượt gộp đầu tiên.
- **L4** là tên của bản nháp tóm tắt **toàn sách**. Với Mode 2, mỗi chương có một mục. Một chương ngắn có thể soạn mục trực tiếp từ L1, còn chương dài có thể soạn mục từ `m1`, `m2` hoặc `p1`. Phase 2 ghép các mục theo thứ tự chương để tạo L4.

Mỗi lần gọi model có ngân sách token riêng. Khi người dùng yêu cầu **300 từ**, Phase 2 chia ngân sách 300 từ giữa các mục của L4 và kiểm tra lại sau khi ghép. [Ngân sách độ dài bản cuối](./adaptive_pyramid_design.md#ngân-sách-từ-của-bản-cuối)

## 6. Kiểm tra khả năng giữ ý

**V2 hiện có** quy tắc gom theo token và tính lại tuyến bằng đầu ra thực tế. **Phần đề xuất** là kiểm tra thêm lượng dữ kiện bắt buộc mà một node cha phải giữ. Ví dụ, nếu `[n4, n5, n6]` vừa context nhưng chứa nhiều bảng và công thức, nó có thể cần hai nhóm nhỏ hơn hoặc ngân sách đầu ra lớn hơn. Giới hạn này cần được đo bằng bài thử giữ ý qua một và nhiều lượt gộp, kết hợp bài thử truy xuất ở nhiều vị trí trong prompt. Các con số trong tài liệu là giả định minh họa. [Trạng thái triển khai](../Implementation/adaptive_pyramid_plan.md#5-thực-thi-trong-summary-và-nghiệm-thu) · [Quy trình hiệu chuẩn](../Implementation/adaptive_pyramid_evaluation.md#2-đo-ngưỡng-theo-tác-vụ)

Ví dụ, nếu bảng nằm trong chunk gốc của `n5`, Phase 2 có thể lần theo mục trong L4 về `p1` (nếu có), rồi đến `m2`, `n5` và bảng gốc. Theo thiết kế Checker và Refiner, hệ thống dùng đường này để đối chiếu số liệu và sửa mục liên quan. [Thiết kế kiểm tra và sửa theo nguồn](./phase2_summary_design_19_11_26.md#23-vòng-lặp-summarycheckeragent--3-strike-provenance-refiner)
