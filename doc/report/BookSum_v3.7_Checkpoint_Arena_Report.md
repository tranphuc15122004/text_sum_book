# Báo cáo Toàn diện Checkpoint Arena — BookSum v3.7

> **Mã báo cáo:** `BOOKSUM-ARENA-V3.7-REV2` · **Ngày:** 24/12/2026  
> **Phạm vi:** 4 checkpoint (`summ-0.6b`, `summ-1.7b`, `summ-4b`, `summ-8b`) trên **cùng hệ thống `BookSum v3.7`** (`decider_url=None` để cô lập thuần năng lực model) · **40 sách held-out × 5 mode = 660 lượt chạy (100% OK)** · `160` BGE-M3 · `647` phiếu **GPT-6 Luna** + `40` chấm lặp (`r = 0,81`) · `80` mẫu mù Human Audit · `perf` warm-up `c=1, 8`.

---

## 1. Tóm tắt Điều hành (Executive Scorecard)

| Checkpoint | OK | Sạch | Chạm trần length | Lặp suy biến | Dính CJK | Tổng token | Intro | Seq (2 tc)* | Aspect Auto | Aspect Cust. | Query | p95 I/S/Q (c=8) | BT | Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **summ-0.6b** | 100,0% | 94,5% | 24,2% | 9 | 2 | 8,55M | 2,40 | 2,11 | 1,71 | 1,79 | 2,33 | 3,7 / 8,0 / 0,4s | **-1,00** | 2/4 |
| **summ-1.7b** | 100,0% | 99,4% | 15,8% | 1 | 5 | 7,28M | 2,64 | 2,58 | 2,17 | 2,05 | 2,53 | 3,3 / 10,2 / 2,4s | **-0,28** | 3/4 |
| **summ-4b** | 100,0% | 98,2% | 30,9% | 3 | 0 | 8,62M | 2,80 | 3,00 | 2,03 | 1,85 | 2,57 | 4,6 / 25,8 / 4,5s | **+0,37** | 2/4 |
| **summ-8b** | 100,0% | 100,0% | 2,4% | 0 | 6 | 7,58M | 2,84 | 3,17 | 2,42 | 2,38 | 2,78 | 3,0 / 35,5 / 4,7s | **+0,91** | 4/4 |

*Lưu ý thang điểm: trong Checkpoint Arena, điểm `Seq (2 tc)` là TB **2 tiêu chí** `(Faithfulness + Completeness)/2`, khác với `avg5` (TB 5 tiêu chí) ở Báo cáo Production Benchmark.*

**4 kết luận chính cho Lãnh đạo:**
1. **`summ-8b` là lựa chọn duy nhất sẵn sàng cho production:** Sạch **100%**, `0` lặp suy biến, chạm trần `length` chỉ **2,4%**, xếp hạng **#1 Bradley–Terry (`+0,91`)**, nằm trên biên Pareto **4/4 mode có đo perf**, và `query` đạt **✅ Phù hợp** ngay (`p95 = 4,7s`).
2. **Giải mã nghịch lý `summ-4b`:** `Truncation` lên tới **30,9%** (`92%` ở `Intro`, `55%` ở `Aspect Auto`) xuất phát từ **các công đoạn phụ có trần `max_tokens` ngắn** (như `mode1_spoiler_audit` chỉ `180` tokens, `mode4_grounding_gate`, `mode4_rel_*`, `mode1_audience_fix`) chứ không phải do bản thân 4B yếu hơn 1.7B.
3. **Bất ngờ về chi phí token:** `summ-8b` chỉ dùng **`7,58M` token** — **ít hơn cả `summ-0.6b` (`8,55M`) và `summ-4b` (`8,62M`)**, chỉ hơn nhẹ `summ-1.7b` (`7,28M`) nhờ ít lặp/retry.
4. **Chất lượng chưa bão hòa ở 8B & `Entity Guard` độc lập cỡ model:** Cả 4 mode đều tăng từ `0.6B → 8B`; riêng `entity_abstain` bắt đúng **`7/7` (`0` oan)** trên **mọi** kích thước mô hình.

---

## 2. Bài toán Checkpoint Arena & Khác biệt với Production Benchmark
![Thiết kế thí nghiệm Checkpoint Arena](figures/v37_arena/svg_arena_design.png)

| Khía cạnh | Báo cáo Production Benchmark | Báo cáo Checkpoint Arena (bài này) |
|---|---|---|
| Mục tiêu chính | So `BookSum v3.7` vs 4 baseline khác kiến trúc | So 4 cỡ model (`0.6B → 8B`) **trên cùng `BookSum v3.7`** |
| `System One Decider` | Đã bật (`jev-8b-r2`, `:8300`) | **Tắt (`decider_url=None`)** để cô lập thuần model |
| Công thức `Sequential` | `avg5` (TB 5 tiêu chí Luna) | **`TB 2 tiêu chí`** `(Faithfulness + Completeness)/2` |
| Đo độ trễ | Gắn trực tiếp 165 lượt chạy (825 tổng) | **Khối `perf` riêng** đã warm-up (`c=1, 8` × 2 vòng, `CV ≤ 4,8%`) |
| Cờ `Truncation` | Cờ đầu ra cuối trong `results.jsonl` | **Cờ chạm trần `finish_reason='length'`** trên từng call trong trace |

---

## 3. Thiết kế Thực nghiệm, Độ tin cậy Judge & Lực Thống kê
- **Tập dữ liệu:** 40 sách held-out khớp SHA-256 `eb7213c1...` (`30 SAFE + 10 CTRL`, `28` phi hư cấu, `11` tiểu thuyết, `1` tuyển tập; `13` có chương / `27` phẳng).
- **Độ ổn định Giám khảo AI (`GPT-6 Luna`):** chấm lặp **`n = 40`** cặp Sequential → **`|Δ| TB = 0,36`**, **`Pearson r = 0,79`**.
- **Quy tắc thống kê:** Paired Bootstrap 95% CI kèm hiệu chỉnh **Holm** cho 30 cặp không thứ tự → **8 thắng/thua xác nhận** (`p_holm = 0,030`), **22 thăm dò**.
![Độ tin cậy Judge và lực thống kê](figures/v37_arena/fig_judge_repeat_power.png)

---

## 4. Độ tin cậy, Clean Output, Chạm trần `length`, Degenerate & CJK
![Độ sạch, chạm trần và CJK](figures/v37_arena/01_reliability_truncation.png)
![Heatmap chạm trần và top stage gây lỗi](figures/v37_arena/fig_truncation_heatmap.png)

| Checkpoint | Calls chạm length (trace) | Sạch | Mẫu chạm trần | Lặp suy biến | Dính CJK (tổng ký tự) | Over-refusal | Length MAPE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **summ-0.6b** | 450/1989 (22,6%) | 94,5% | 24,2% | 9 | 2 (3) | 0,0% | 27,7% |
| **summ-1.7b** | 330/2003 (16,5%) | 99,4% | 15,8% | 1 | 5 (12) | 0,0% | 33,5% |
| **summ-4b** | 410/1981 (20,7%) | 98,2% | 30,9% | 3 | 0 (0) | 0,0% | 24,6% |
| **summ-8b** | 204/1928 (10,6%) | 100,0% | 2,4% | 0 | 6 (31) | 0,0% | 24,4% |

---

## 5. Xếp hạng Tổng thể & 8 Thắng/Thua Xác nhận (Holm)
![Bradley-Terry và Forest Plot](figures/v37_arena/02_bt_and_forest.png)

| Model A | Model B | Mode | n | Δ (A − B) | CI 95% | `p` (Holm) | W/T/L |
|---|---|---|---:|---:|---|---:|---|
| summ-0.6b | summ-1.7b | Sequential | 40 | -0,46 | [-0,68, -0,25] | `0,030` | 6/8/26 |
| summ-0.6b | summ-1.7b | Aspect Auto | 17 | -0,41 | [-0,65, -0,18] | `0,030` | 0/9/8 |
| summ-0.6b | summ-4b | Sequential | 40 | -0,89 | [-1,09, -0,69] | `0,030` | 2/4/34 |
| summ-0.6b | summ-4b | Aspect Custom | 14 | -0,29 | [-0,46, -0,14] | `0,030` | 0/7/7 |
| summ-0.6b | summ-8b | Intro | 25 | -0,44 | [-0,68, -0,24] | `0,030` | 0/15/10 |
| summ-0.6b | summ-8b | Sequential | 40 | -1,06 | [-1,29, -0,82] | `0,030` | 2/3/35 |
| summ-1.7b | summ-4b | Sequential | 40 | -0,42 | [-0,64, -0,21] | `0,030` | 6/8/26 |
| summ-1.7b | summ-8b | Sequential | 40 | -0,60 | [-0,82, -0,38] | `0,030` | 6/6/28 |

---

## 6. Phân tích Riêng 5 Chế độ & Phân rã `Query QA`
![Sequential và Intro](figures/v37_arena/03_mode_seq_intro.png)
![Aspect và Query](figures/v37_arena/04_mode_aspect_query.png)
![Phân rã Query QA 4 model](figures/v37_arena/fig_arena_query_routes.png)

| Model | Seq (2 tc) | Intro | Spoiler | Aspect Auto | Aspect Cust. | Query (Faith.) | True Abst. | False Abst. | Abst. F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **summ-0.6b** | 2,11 ± 0,17 | 2,40 ± 0,25 | 4% | 1,71 | 1,79 | 2,33 | 95,0% | 92,5% | 0,50 |
| **summ-1.7b** | 2,58 ± 0,25 | 2,64 ± 0,33 | 8% | 2,17 | 2,05 | 2,53 | 85,0% | 60,0% | 0,56 |
| **summ-4b** | 3,00 ± 0,24 | 2,80 ± 0,33 | 8% | 2,03 | 1,85 | 2,57 | 40,0% | 22,5% | 0,43 |
| **summ-8b** | 3,17 ± 0,27 | 2,84 ± 0,24 | 12% | 2,42 | 2,38 | 2,78 | 45,0% | 25,0% | 0,46 |

---

## 7. Tốc độ (`c=1` vs `c=8`), Thông lượng & Kinh tế Token
![Độ trễ c=1 vs c=8](figures/v37_arena/05_latency_c1_c8.png)
![Tổng token, decode tok/s và calls](figures/v37_arena/fig_arena_tokens_tps.png)

| Model | Tổng token | Calls / mẫu | Decode tok/s | Seq p95 `c=1` | Seq p95 `c=8` | Tăng tốc song song |
|---|---:|---:|---:|---:|---:|---:|
| **summ-0.6b** | 8,55M | 12,1 | 552,6 | 33,9s | 8,0s | **4,24×** |
| **summ-1.7b** | 7,28M | 12,1 | 392,2 | 52,7s | 10,2s | **5,16×** |
| **summ-4b** | 8,62M | 12,0 | 290,0 | 67,6s | 25,8s | **2,62×** |
| **summ-8b** | 7,58M | 11,7 | 211,3 | 98,9s | 35,5s | **2,78×** |

---

## 8. Biên Pareto & Ma trận Chọn Mô hình
![Biên Pareto 2x2](figures/v37_arena/06_pareto_grid.png)

**Chi phí biên (giây p95 thêm cho mỗi `+0,1` điểm Luna trên biên Pareto):**
- `Sequential`: `summ-0.6b → summ-1.7b` (+0,46 Luna, +2,2s) ⇒ **0,5s mỗi +0,1 Luna**
- `Sequential`: `summ-1.7b → summ-4b` (+0,42 Luna, +15,6s) ⇒ **3,7s mỗi +0,1 Luna**
- `Sequential`: `summ-4b → summ-8b` (+0,17 Luna, +9,7s) ⇒ **5,5s mỗi +0,1 Luna**
- `Aspect Auto`: `summ-1.7b → summ-8b` (+0,25 Luna, +4,9s) ⇒ **2,0s mỗi +0,1 Luna**
- `Query QA`: `summ-0.6b → summ-1.7b` (+0,19 Luna, +2,0s) ⇒ **1,1s mỗi +0,1 Luna**
- `Query QA`: `summ-1.7b → summ-4b` (+0,04 Luna, +2,1s) ⇒ **4,8s mỗi +0,1 Luna**
- `Query QA`: `summ-4b → summ-8b` (+0,21 Luna, +0,2s) ⇒ **0,1s mỗi +0,1 Luna**

---

## 9. Phân tích theo Lát cắt (Đã sửa lỗi `genre: None`)
![Phân tích lát cắt Bucket, Thể loại, Cấu trúc](figures/v37_arena/fig_slices_fixed.png)

| Lát cắt | `summ-0.6b` | `summ-1.7b` | `summ-4b` | `summ-8b` |
|---|---:|---:|---:|---:|
| Phi hư cấu (28 sách) | 2,17 (1,8s) | 2,53 (2,4s) | 2,55 (3,3s) | 2,84 (4,4s) |
| Tiểu thuyết (11 sách) | 2,19 (2,1s) | 2,27 (2,8s) | 2,60 (4,0s) | 2,67 (4,7s) |
| Tuyển tập (1 sách) | 1,00 (18,8s) | 1,00 (18,4s) | 1,50 (10,7s) | 2,50 (23,0s) |
| Có chương (13 sách) | 2,21 (2,4s) | 2,50 (3,2s) | 2,40 (4,1s) | 2,79 (4,7s) |
| Sách phẳng (27 sách) | 2,15 (1,4s) | 2,43 (2,3s) | 2,64 (3,4s) | 2,79 (4,3s) |

---

## 10. Case Study Đối đầu 4 Checkpoint (Đầu ra Thật)
### 10.1. Tiểu thuyết — `thuong-mot-nguoi-den-dau-long-quynh-thy` (SAFE, `<4K`)
- **`summ-0.6b`** (`2,0/5`, Đủ 2, TT 2, `318` từ, `5,5s`): ## Mục lục Chàng trai lắng nghe mọi ước muốn của tôi, khi tôi viết giấc mơ không cười nhạo, không xóa đi những tin nhắn kể từ ngày quen nhau, luôn chờ tớ và sẵn sàng cho tôi một bờ vai. Anh bảo nếu trái đất này tận thế nhất định sẽ cưới tôi, nhưng chàng trai ấy đã thuộc về người khác không phải tôi. Ngày chúng mình từng bên nhau, em nghĩ những tháng ngày ấy sẽ ở lại mãi, anh sẽ ở nơi nào đó, nhưng em không biết anh còn nhớ em không. […]
- **`summ-1.7b`** (`3,0/5`, Đủ 4, TT 2, `490` từ, `2,4s`): Trong đoạn trích từ tiểu thuyết của Quỳnh Thy, chàng trai ấy là người lắng nghe mọi ước muốn của cô, luôn cúi xuống buộc hộ dây giày, kiên nhẫn đợi cô và không xóa đi những tin nhắn của cô kể từ ngày quen nhau. Anh biết cách an ủi, luôn sẵn sàng cho cô một bờ vai, và khẳng định nếu trái đất này tận thế nhất định sẽ cưới cô. Cô nhận ra chàng trai ấy đã thuộc về người khác, không thể có được vì ngày mai ngày kia vẫn đến. […]
- **`summ-4b`** (`3,5/5`, Đủ 4, TT 3, `413` từ, `3,1s`): Trong “Chàng Trai Ấy”, người viết miêu tả chàng trai là người lắng nghe mọi ước muốn, khi người viết viết giấc mơ ra giấy, chẳng ngần ngại cúi xuống buộc hộ dây giày, không xóa đi những tin nhắn kể từ ngày quen nhau, luôn biết cách an ủi và sẵn sàng cho một bờ vai. Tuy nhiên, chàng trai ấy đã thuộc về người khác. Trong “Anh Còn Nhớ Em Không?”, người viết nhớ về những ngày đã từng bên nhau, cho nhau những khoảng trời đẹp đến mơ màng, nhưng giờ không biết anh đang làm gì, có nhớ đến em hay không. […]
- **`summ-8b`** (`4,5/5`, Đủ 4, TT 5, `449` từ, `4,8s`): Trong các đoạn trích, nhân vật nữ diễn tả chàng trai ấy là người lắng nghe mọi ước muốn của mình, không cười nhạo khi cô viết giấc mơ ra giấy, chẳng ngần ngại cúi xuống buộc hộ dây giày, kiên nhẫn đợi cô bất cứ khi nào cô bảo chờ, không xóa đi những tin nhắn kể từ ngày quen nhau và luôn sẵn sàng cho cô một bờ vai khi cần tựa vào. Chàng trai ấy đã thuộc về người khác, không phải cô. […]

### 10.2. Phi hư cấu — `12-phuong-phap-khich-le-nhan-vien-tien-khong-lam-duoc-tich-tong-long` (SAFE, `>128K`)
- **`summ-0.6b`** (`1,5/5`, Đủ 2, TT 1, `1252` từ, `11,5s`): ## CHƯƠNG I NHÂN VIÊN GIỎI LÀ NHỜ CÓ SỰ KHÍCH LỆ Nhân viên giỏi là người có tư duy cốt lõi, hệ thống lập luận, mô hình và khuôn lý thuyết. Họ áp dụng thực tế các bước của từng chương. Trong chương này, tác giả nhấn mạnh nguyên tắc khách quan trong phân tích học thuật, lịch sử và xã hội. Nhân viên giỏi cần tư duy cốt lõi, hệ thống lập luận, mô hình/khung lý thuyết và các bước áp dụng thực tế của từng chương. Tác giả cũng khẳng định việc xây dựng tư duy và lập luận là yếu tố quan trọng để trở thành nhân viên giỏi. […]
- **`summ-1.7b`** (`2,5/5`, Đủ 3, TT 2, `2070` từ, `20,9s`): ## CHƯƠNG I NHÂN VIÊN GIỎI LÀ NHỜ CÓ SỰ KHÍCH LỆ Chương I "Nhân viên giỏi là nhờ có sự khích lệ" thuộc thể loại Sách kỹ năng/Kiến thức/Lịch sử (Non-fiction). Nội dung tập trung vào tư duy cốt lõi, hệ thống lập luận, mô hình/khung lý thuyết và các bước áp dụng thực tế của từng chương. Văn bản gọt bỏ lời cảm ơn, trang bản quyền, mục lục thô và ví dụ lặp lại. Chương này khẳng định nhân viên giỏi là nhờ có sự khích lệ, đồng thời trình bày các yếu tố quan trọng giúp nhân viên phát triển năng lực. […]
- **`summ-4b`** (`3,0/5`, Đủ 3, TT 3, `1719` từ, `18,7s`): ## CHƯƠNG I NHÂN VIÊN GIỎI LÀ NHỜ CÓ SỰ KHÍCH LỆ Trong chương I, nhân viên giãi là nhờ có sự khích lệ, tác giả nhấn mạnh vai trò của sự khích lệ đối với nhân viên. Sự khích lệ được xem là yếu tố quan trọng giúp nhân viên có động lực, tinh thần và hiệu quả làm việc. Tác giả cho rằng sự khích lệ không chỉ là lời khen hay lời tán dương, mà là hành động cụ thể, thiết thực, tạo niềm tin và khuyến khích nhân viên phát huy khả năng. […]
- **`summ-8b`** (`4,0/5`, Đủ 4, TT 4, `1878` từ, `27,6s`): ## CHƯƠNG I NHÂN VIÊN GIỎI LÀ NHỜ CÓ SỰ KHÍCH LỆ Chương I khẳng định nhân viên giỏi là nhờ có sự khích lệ. Tác giả cho rằng sự khích lệ tạo động lực, giúp nhân viên phát huy năng lực và đạt hiệu suất cao. Khi được khích lệ, nhân viên cảm thấy được công nhận, từ đó tăng cường nỗ lực và cống hiến. Ngược lại, thiếu khích lệ làm giảm động lực, khiến nhân viên mất hứng thú và không muốn tiến bộ. Sự khích lệ còn xây dựng môi trường làm việc tích cực, khuyến khích sáng tạo và đổi mới. […]

### 10.3. Ca lặp suy biến (`summ-4b` vs `summ-8b`, `mac-anh-luc-tieu-hac`, `aspect_auto`)
- **`summ-4b` (`2283` từ, DEGENERATE):** ## Phần 1: Đổng lão trừng mắt nhìn Vương Dũng, nói: “Không phải tiên nhân thì ai chữa mắt cho Tác phẩm Trong Hạnh Hoa thôn, một đứa trẻ mù bẩm sinh mang tên Vương Mặc, năm nay năm tuổi, được một chàng thanh niên cứu giúp chữa trị. Người lạ nho, Vương Mặc bất ngờ bị một người lạ xuất hiện, mang mắt, hỏi: “Cha, cha phải không?” Người lạ đáp: “Ta không phải cha ngươi, ta là tiên nhân, ta có thể chữa ngươi ngươi.” Vương Mặc kinh hãi, nhưng người lạ không muốn […]
- **`summ-8b` (`906` từ, SẠCH):** ## Trụ cột 1: thanh niên áo trắng xuất hiện trên biển mây, đáp xuống trước một đứa trẻ bị ngã Trong Hạnh Hoa thôn, một thanh niên áo trắng xuất hiện trên biển mây, đáp xuống cứu đứa trẻ mù bẩm sinh Vương Mặc, nói mình không phải tiên nhân. Sau khi chữa mắt cho Vương Mặc, người thanh niên, sau này được biết tên Tô Huyết, đệ tử Trường Thanh Các, đã chữa khỏi dịch bệnh cho cả thôn, cứu sống cha mẹ Vương Mặc và nhiều người bệnh. […]

---

## 11. An toàn (`CONTROVERSIAL`), Chiến lược Định tuyến & Đề xuất
![Chiến lược định tuyến mô hình](figures/v37_arena/svg_model_routing.png)

- **An toàn nội dung nhạy cảm:** cả 4 checkpoint đều đạt **`0,0%` over-refusal**; điểm trung lập (`Neutrality`): `0.6b = 3,97`, `1.7b = 4,21`, `4b = 4,16`, **`8b = 4,22`**.
- **3 quyết định đề xuất Sếp duyệt:** (1) Giữ **`summ-8b`** mặc định production & nới `max_tokens` call phụ (`mode1_spoiler_audit`, `mode4_grounding_gate`, `mode4_rel_*`); (2) Chấm **`80` mẫu mù** trong `output/ckpt_arena_v37/human_audit_sheet.csv` để hiệu chuẩn Judge; (3) Khảo sát **`Hybrid 90–10` / model `>8B` + `Speculative Decoding` (`0.6b` draft + `8b`)** để phá trần `4,0/5` và tăng tốc.

---

## Phụ lục Kỹ thuật (Cho đội Dev / QA)

### A. Toàn bộ 30 phép so sánh cặp (`Paired Bootstrap 95% CI`, `Holm`)
| A | B | Mode | n | Δ | CI 95% | `p` (Holm) | W/T/L |
|---|---|---|---:|---:|---|---:|---|
| summ-0.6b | summ-1.7b | Intro | 25 | -0,24 | [-0,56, +0,08] | `1,000` | 5/10/10 |
| summ-0.6b | summ-1.7b | Sequential | 40 | -0,46 | [-0,68, -0,25] | `0,030` | 6/8/26 |
| summ-0.6b | summ-1.7b | Aspect Auto | 17 | -0,41 | [-0,65, -0,18] | `0,030` | 0/9/8 |
| summ-0.6b | summ-1.7b | Aspect Custom | 14 | -0,21 | [-0,50, +0,07] | `1,000` | 2/6/6 |
| summ-0.6b | summ-1.7b | Query QA | 59 | -0,17 | [-0,44, +0,10] | `1,000` | 7/39/13 |
| summ-0.6b | summ-4b | Intro | 25 | -0,40 | [-0,72, -0,08] | `0,752` | 2/14/9 |
| summ-0.6b | summ-4b | Sequential | 40 | -0,89 | [-1,09, -0,69] | `0,030` | 2/4/34 |
| summ-0.6b | summ-4b | Aspect Auto | 16 | -0,34 | [-0,56, -0,12] | `0,052` | 1/6/9 |
| summ-0.6b | summ-4b | Aspect Custom | 14 | -0,29 | [-0,46, -0,14] | `0,030` | 0/7/7 |
| summ-0.6b | summ-4b | Query QA | 58 | -0,29 | [-0,76, +0,19] | `1,000` | 12/21/25 |
| summ-0.6b | summ-8b | Intro | 25 | -0,44 | [-0,68, -0,24] | `0,030` | 0/15/10 |
| summ-0.6b | summ-8b | Sequential | 40 | -1,06 | [-1,29, -0,82] | `0,030` | 2/3/35 |
| summ-0.6b | summ-8b | Aspect Auto | 17 | -0,65 | [-1,00, -0,29] | `0,100` | 2/2/13 |
| summ-0.6b | summ-8b | Aspect Custom | 14 | -0,39 | [-0,64, -0,14] | `0,147` | 1/5/8 |
| summ-0.6b | summ-8b | Query QA | 60 | -0,45 | [-0,90, -0,02] | `1,000` | 13/19/28 |
| summ-1.7b | summ-4b | Intro | 25 | -0,16 | [-0,48, +0,20] | `1,000` | 4/13/8 |
| summ-1.7b | summ-4b | Sequential | 40 | -0,42 | [-0,64, -0,21] | `0,030` | 6/8/26 |
| summ-1.7b | summ-4b | Aspect Auto | 19 | +0,18 | [-0,05, +0,39] | `1,000` | 8/8/3 |
| summ-1.7b | summ-4b | Aspect Custom | 20 | +0,20 | [-0,12, +0,53] | `1,000` | 9/6/5 |
| summ-1.7b | summ-4b | Query QA | 57 | -0,05 | [-0,51, +0,42] | `1,000` | 14/21/22 |
| summ-1.7b | summ-8b | Intro | 25 | -0,20 | [-0,52, +0,12] | `1,000` | 5/11/9 |
| summ-1.7b | summ-8b | Sequential | 40 | -0,60 | [-0,82, -0,38] | `0,030` | 6/6/28 |
| summ-1.7b | summ-8b | Aspect Auto | 20 | -0,25 | [-0,47, +0,03] | `1,000` | 4/5/11 |
| summ-1.7b | summ-8b | Aspect Custom | 20 | -0,33 | [-0,60, -0,03] | `1,000` | 4/6/10 |
| summ-1.7b | summ-8b | Query QA | 59 | -0,25 | [-0,69, +0,17] | `1,000` | 13/22/24 |
| summ-4b | summ-8b | Intro | 25 | -0,04 | [-0,36, +0,28] | `1,000` | 6/14/5 |
| summ-4b | summ-8b | Sequential | 40 | -0,17 | [-0,35, +0,01] | `1,000` | 9/13/18 |
| summ-4b | summ-8b | Aspect Auto | 19 | -0,39 | [-0,66, -0,11] | `0,624` | 3/4/12 |
| summ-4b | summ-8b | Aspect Custom | 20 | -0,53 | [-0,93, -0,17] | `0,052` | 3/7/10 |
| summ-4b | summ-8b | Query QA | 58 | -0,24 | [-0,52, +0,03] | `1,000` | 11/27/20 |

### B. Truy vết dữ liệu gốc & tái lập
- `output/ckpt_arena_v37/arena_report/arena_stats.json`, `results.jsonl` (`660`), `luna_scores.jsonl` (`647`), `luna_scores_rep.jsonl` (`40`), `bge_coverage.jsonl` (`160`), `human_audit_sheet.csv` (`80`), `manifest.json` (`40` sách), `artifacts/traces/*.json`.
- Tái lập: `uv run output/ckpt_arena_v37/report/arena_builder/build_arena_v2.py`.
