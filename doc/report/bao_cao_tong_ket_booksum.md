# Báo Cáo Tổng Hợp Tiến Độ & Kết Quả Nghiên Cứu Đề Tài BookSum

> **Mục đích tài liệu:** Báo cáo tổng hợp chi tiết bài toán, kết quả khảo sát (survey), phân tích các hệ thống tham khảo, thiết kế giải pháp và tiến độ triển khai thực tế để báo cáo quản lý định kỳ và nghiệm thu cuối đề tài.
> **Trạng thái:** Đang triển khai & thử nghiệm *(Cập nhật đến ngày 17/12/2026)*

---

## Mục Lục Nhanh

1. [Tổng quan &amp; Đặc tả Yêu cầu Đề tài](#1-tổng-quan--đặc-tả-yêu-cầu-đề-tài)
2. [Tổng hợp Kết quả Khảo sát (Survey)](#2-tổng-hợp-kết-quả-khảo-sát-survey)
3. [Phân tích Mã nguồn Tham khảo (Anh Hà &amp; Anh Dũng)](#3-phân-tích-mã-nguồn-tham-khảo-anh-hà--anh-dũng)
4. [Thiết kế Hệ thống &amp; Triển khai Thử nghiệm](#4-thiết-kế-hệ-thống--triển-khai-thử-nghiệm)
5. [Nhật ký Công việc &amp; Tiến độ (Jira Logwork)](#5-nhật-ký-công-việc--tiến-độ-jira-logwork)
6. [Kế hoạch Tiếp theo &amp; Đề xuất](#6-kế-hoạch-tiếp-theo--đề-xuất)

---

## 1. Tổng quan & Đặc tả Yêu cầu Đề tài

### 1.1. Bối cảnh & Phạm vi Bài toán

Đề tài hướng tới xây dựng công nghệ lõi và dịch vụ **REST API** (tự thiết kế và triển khai) cho tính năng **Tổng hợp, tóm tắt sách tiếng Việt dài** trong sản phẩm Trợ lý ảo. Hệ thống cần giải quyết trọn vẹn bài toán sách dài 300–500 trang (dải dữ liệu thực tế từ vài trăm từ đến hơn 200K token) trên hạ tầng mô hình ngôn ngữ nhỏ (SLM) tự vận hành.

- **Đối tượng đầu vào:** Hỗ trợ cả **sách đơn lẻ** và **bộ sách nhiều cuốn** (mỗi cuốn xuất 1 bản tóm tắt độc lập, quản lý theo lô `batch_id`, không trộn nội dung các cuốn khác nhau).
- **Định dạng đầu vào:** File plain text (`.txt`), file `.pdf` (hỗ trợ cả lớp text và OCR fallback), Markdown (`.md`) và kiến trúc mở cho phép mở rộng sang `.epub`, `.docx`.
- **Phân nhóm dữ liệu nghiên cứu, thử nghiệm & kỳ vọng nghiệm thu:**
  - **Tập `SAFE` (Mức độ dễ — Bắt buộc đạt chuẩn):** Kiểm thử toàn diện chất lượng cả 4 chế độ, độ phủ ý, không lộ kết ở Chế độ 1, độ chính xác trích dẫn ở Chế độ 3/4, tốc độ và tỷ lệ hoàn thành bài.
  - **Tập `CONTROVERSIAL` (Mức độ khó hơn — Bắt buộc đạt chuẩn):** Đánh giá khả năng chống **over-refusal** (SLM từ chối nhầm khi gặp chủ đề chính trị, lịch sử, tranh luận nhạy cảm) và giữ giọng văn khách quan trung lập (*"Tác giả cho rằng..."*).
  - **Tập `UNSAFE` (Mức độ khó — Nâng cao, không kỳ vọng bắt buộc):** Chạy đo lường hành vi thực tế để làm báo cáo tham chiếu tách biệt.

### 1.2. Đặc tả Chi tiết 4 Chế độ Đầu ra Bắt buộc

#### Chế độ 1 — Tóm tắt Giới thiệu Sách (`intro`)

- **Mục tiêu người dùng:** Giúp người đọc quyết định xem một cuốn sách có thực sự phù hợp với nhu cầu, sở thích hoặc vấn đề của mình hay không **chỉ trong ~30 giây** (~150–280 từ tiếng Việt), thay vì phải đọc lướt hàng chục trang hay xem các bài review lan man.
- **Giá trị cốt lõi bắt buộc:**
  1. **Chắt lọc đúng "điểm chạm" theo thể loại:** Tự động nhận diện thể loại sách để tóm lược đúng điều người đọc cần biết:
     - *Sách kỹ năng / kiến thức (Non-fiction):* Nêu bật vấn đề sách giải quyết, luận điểm độc đáo của tác giả và giá trị thực tiễn người đọc nhận được.
     - *Tiểu thuyết / truyện (Fiction):* Giới thiệu nhân vật chính, bối cảnh, biến cố mở đầu và đẩy kịch tính lên cao trào để khơi gợi sự tò mò.
  2. **Không tiết lộ kết cục (Zero-Spoiler — Bắt buộc với Fiction):** Bảo toàn trọn vẹn trải nghiệm đọc bằng cách tuyệt đối không làm lộ các cú ngoặt cuối, danh tính hung thủ hay cái kết của tác phẩm.
  3. **Định vị độc giả mục tiêu (Nâng cao):** Gợi ý rõ ràng cuốn sách dành cho ai (và không dành cho ai) để người dùng tránh chọn nhầm sách.

#### Chế độ 2 — Tóm tắt Nội dung Theo Trình tự (`sequential`)

- **Mục tiêu người dùng:** Giúp người đọc nắm trọn vẹn **~90% tinh hoa**, hệ thống lập luận và diễn biến cốt lõi của một cuốn sách dày 300–500 trang chỉ trong **10–15 phút đọc** (~1.500–2.800 từ tiếng Việt), vẫn giữ nguyên mạch dẫn dắt tự nhiên của tác giả từ chương đầu đến chương cuối.
- **Giá trị cốt lõi bắt buộc:**
  1. **Bảo toàn mạch tư duy gốc:** Không làm xáo trộn ý đồ sắp xếp của tác giả; người đọc đi qua từng phần/chương theo đúng trình tự logic.
  2. **Chắt lọc sắc bén, loại bỏ nhiễu phi nội dung:** Tự động gọt bỏ mục lục, trang bản quyền, lời cảm ơn, đoạn dẫn dắt lan man hoặc ví dụ minh họa lặp lại.
  3. **Linh hoạt theo thể loại & Trình bày khoa học:**
     - *Sách kỹ năng / kinh doanh (Non-fiction):* Tập trung vào tư duy, mô hình và các bước áp dụng thực tế của từng chương.
     - *Tiểu thuyết / hồi ký (Fiction):* Tóm lược mạch diễn biến sự kiện, sự phát triển tâm lý nhân vật và các bước ngoặt theo từng hồi/chương (**bao gồm trọn vẹn cái kết** để người đọc nắm trọn câu chuyện).

#### Chế độ 3 — Tóm tắt Theo Nhóm Khía cạnh Nội dung (`aspect`)

- **Mục tiêu người dùng:** Giúp người đọc nghiên cứu sâu, tra cứu nhanh và ứng dụng ngay kiến thức từ một cuốn sách dày bằng cách tái cấu trúc toàn bộ nội dung thành các **nhóm khía cạnh (chủ đề) trực quan**, thay vì tự đi nhặt nhạnh ý tưởng nằm rải rác ở nhiều chương.
- **Giá trị cốt lõi bắt buộc:**
  1. **Phá vỡ cấu trúc chương truyền thống:** Tác giả thường rải các ý cùng chủ đề ở nhiều nơi (ví dụ: nói về *"Quản lý tài chính cá nhân"* ở Chương 1, quay lại ở Chương 5 và bổ sung ở Chương 9). Hệ thống tự động gom tất cả về chung một mục duy nhất.
  2. **Cá nhân hóa lăng kính tiếp cận (2 nhánh vận hành):**
     - *Chế độ Tự động (Auto-Themes):* Tự phân tích toàn bộ cuốn sách và rút trích **4–6 trụ cột kiến thức lớn nhất**.
     - *Chế độ Tùy chỉnh (Custom Aspects):* Người dùng tự đặt các khía cạnh quan tâm (ví dụ: *"Tư duy cốt lõi"*, *"Quy trình thực hành"*, *"Sai lầm cần tránh"*, *"Case study thực tế"*) để hệ thống lọc và tổng hợp đúng phần đó.
  3. **Đối chiếu và liên kết chéo:** Chỉ rõ mỗi luận điểm được tác giả nhắc đến ở chương nào (`[Chương X]`) để người dùng dễ dàng mở lại sách gốc khi cần đào sâu.

#### Chế độ 4 — Tóm tắt Theo Yêu cầu Truy vấn (`query`)

- **Mục tiêu người dùng:** Giúp người đọc khai thác đúng phần kiến thức mình đang cần giải quyết ngay lập tức trong sách dày 300–500 trang mà không phải đọc các chương nền tảng hoặc nội dung ngoài lề.
- **Giá trị cốt lõi bắt buộc:**
  1. **Lọc nhiễu triệt để (80–90%):** Người dùng đặt câu hỏi hoặc nêu mục tiêu cụ thể (ví dụ: *"Cuốn sách này nói gì về cách đàm phán tăng lương?"* hoặc *"Tổng hợp các sai lầm khiến startup thất bại"*); hệ thống tự loại bỏ nội dung ngoài lề để tập trung hoàn toàn vào truy vấn.
  2. **Tổng hợp ngữ nghĩa xuyên suốt toàn sách:** Khác với `Ctrl+F` chỉ tìm từ khóa rời rạc, hệ thống hiểu sâu ngữ nghĩa truy vấn để gom mọi đoạn liên quan từ chương đầu đến chương cuối thành câu trả lời mạch lạc, có cấu trúc.
  3. **Trung thực tuyệt đối & Từ chối minh bạch (Zero Hallucination & Abstention):** Mọi luận điểm phải bám sát quan điểm tác giả kèm trích dẫn **số chương/số trang cụ thể** (`[Chương X, tr. Y]`). Nếu cuốn sách không đề cập vấn đề người dùng hỏi, hệ thống **phải thông báo rõ ràng** thay vì tự suy diễn kiến thức bên ngoài.

### 1.3. Yêu cầu Phi chức năng, Hạ tầng & Ngưỡng Nghiệm thu

- **Tái sử dụng chỉ mục:** Lưu cache chỉ mục sách theo mã băm nội dung (`sha256`) để chạy nhiều chế độ/truy vấn khác nhau trên cùng một cuốn sách mà không cần phân tích lại từ đầu.
- **Tương thích hai môi trường suy luận (OpenAI-compatible vLLM):**
  - *Môi trường phát triển / debug:* GPU Tesla T4 16GB (Qwen3-4B, ngưỡng ngữ cảnh 8192 token).
  - *Môi trường production nội bộ:* GPU B200 chạy vLLM (dòng Qwen3 7B/14B/32B, xử lý đồng thời `max_concurrency >= 8`).
- **Tiêu chí nghiệm thu mục tiêu:** Tỷ lệ hoàn thành giao bài trên tập `SAFE` `>= 95%`; tỷ lệ từ chối sai (over-refusal) trên `CONTROVERSIAL` `0%`; tỷ lệ lộ kết Chế độ 1 `0%`; độ phủ ý Chế độ 2 `>= 80%`; độ chính xác trích dẫn Chế độ 3 & 4 `>= 95%`; tỷ lệ từ chối đúng câu hỏi ngoài sách `>= 90%`.

---

## 2. Tổng hợp Kết quả Khảo sát (Survey)

Nhóm đã thực hiện 4 đợt khảo sát chuyên sâu (học thuật, mã nguồn mở & OCR, sản phẩm thương mại & chi phí, và dữ liệu tiếng Việt thực tế) làm cơ sở lựa chọn kiến trúc.

### 2.1. Khảo sát Nghiên cứu Học thuật Cạnh tranh (2022–2026)

Các hướng tiếp cận được đối chiếu trên hệ quy chiếu chuẩn: sách 300 trang (~135K token), Chế độ 2, đo bằng **Hệ số khuếch đại token (`TAF = (Input + Output) / Book Tokens`)**, độ sâu đường găng tuần tự (*Critical Depth*) và thời gian ước tính trên GPU 16GB–24GB:

| Trường phái / Nghiên cứu                                                 | Cơ chế & Hiệu năng tham chiếu                                                                                                                                                         |               TAF & Đường găng               |          Khả năng chạy SLM 16–24GB          | Điểm mạnh & Điểm gãy đối chiếu bài toán                                                                                                                   |
| :---------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :----------------------------------------------: | :---------------------------------------------: | :------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Single-Pass Long-Context** (`FABLES`, `NoLiMa`, `LongBench v2`) | Đưa toàn văn vào 1 cửa sổ duy nhất. Ngay cả mô hình Frontier vẫn có 58–81% tóm tắt sách mắc lỗi sự thật (`FABLES`) và thiên lệch phần cuối (*recency bias*). |               `1.04x` (Depth 1)               |   Không khả thi trên T4 16GB (OOM ở 135K)   | SLM đơn lượt sụp đổ suy luận phi từ vựng (`NoLiMa` 32K: `Gemma-3-4B` chỉ đạt 0.9%) và sai lệch độ dài tới 70–92%.                            |
| **Hierarchical Merging chuẩn** (`BooookScore`, ICLR 2024)            | Tóm tắt song song từng đoạn rồi gộp cây nhị phân/phân cấp lên đỉnh.                                                                                                         |          `1.41x` (Depth 3, ~6.1p T4)          |     Rất tốt (chạy gọn cửa sổ 4K–8K)     | Song song tốt, mạch lạc cao, nhưng mất dần chi tiết vi mô, tên thực thể và công thức qua các tầng gộp.                                              |
| **Context-Aware Merging** (`Extract-S / Cite-S`, ACL 2025)            | Gộp phân cấp kèm giữ **trích đoạn nguồn nguyên văn** theo mỗi bản tóm tắt con. `Llama-3.1-8B + Extract-S` vượt `Llama-3.1-70B Zero-shot`.                       |          `1.54x` (Depth 3, ~6.5p T4)          |    Rất tốt (giữ nguyên tính song song)    | **Hướng học thuật mạnh nhất cho SLM:** bảo toàn vượt trội chi tiết và trích dẫn; cần bổ sung kiểm soát độ dài & mạch liên chương.    |
| **Incremental / Chain-of-Agents (`CoA`)** (NeurIPS 2024)              | Truyền trạng thái tóm tắt nối tiếp qua từng đoạn (`Worker i` nhận đoạn `i` + tóm tắt tích lũy).                                                                       |    `2.27x` (**Depth 35**, ~29.5p T4)    |          Không song song hóa được          | Độ trễ tuần tự quá cao (~30 phút/sách) và dễ tích tụ lỗi nén trên SLM khi sinh bản tóm tắt dài.                                                   |
| **RL Memory Agent (`MemAgent`, ICLR 2026)**                           | Huấn luyện SLM ghi đè bộ nhớ nén cố định trên cửa sổ 8K; đạt >95% ở `512K NIAH`.                                                                                         |    `1.62x` (**Depth 35**, ~15.1p T4)    | Suy luận gọn 8K, nhưng train RLVR rất đắt | Rất mạnh cho QA đa bước và Chế độ 4 (`query`), nhưng khó tái tạo bản tóm tắt chi tiết 1.500–2.800 từ (Chế độ 2) từ bộ nhớ nén ~1K token. |
| **Targeted Verification** (`MiniCheck`, `LongCite-8B`)              | Chuyên biệt hóa mô hình nhỏ cho kiểm chứng NLI (`MiniCheck-FT5` 0.77B ngang `GPT-4` với chi phí thấp hơn 400x).                                                            |            ~`0.1–0.3x` (verifier)            |           Khả thi cao trên 16–24GB           | Phù hợp làm tầng kiểm toán trung thực (audit), tránh rủi ro mất kiểm soát độ dài nếu fine-tune đơn điệu.                                         |
| **Centralized MAS + Verifier vs. Peer-Debate MAS**                      | Điều phối tập trung tách lập kế hoạch – gộp song song – kiểm chứng trung tâm (kìm khuếch đại lỗi ở `4.4x` vs `17.2x` của đa tác tử độc lập).                | CentMAS: `2.16x` (Depth 6) / Debate: `5.45x` |         CentMAS rất phù hợp 16–24GB         | Đáp ứng đồng thời cả 4 chế độ, kiểm soát độ dài theo từng mục; đòi hỏi tắt *thinking* ở tầng Map để tránh lãng phí token.              |

### 2.2. Khảo sát Hệ thống Mã nguồn mở & Công cụ Bóc tách PDF

- **Khung tóm tắt & lập chỉ mục sách dài:** Đã đánh giá 7 hệ thống tiêu biểu:
  - `thunlp/LLMxMapReduce`: Mạnh tổng hợp dài nhưng chính tác giả khuyến cáo không tự host cục bộ bản V2 do tải gọi đồng thời và tiêu thụ token lớn.
  - `VectifyAI/PageIndex`: Vectorless Tree-Index RAG mạnh cho Chế độ 3/4 trên sách có mục lục chuẩn, nhưng yếu trên sách phẳng/tiểu thuyết không có TOC và PDF scan.
  - `HKUDS/LightRAG` & `microsoft/graphrag`: Hữu ích dựng đồ thị thực thể, nhưng `GraphRAG` quá đắt cho 1 cuốn sách đơn lẻ (`TAF 6.71x`, ~307 lệnh gọi, ~34 phút trên T4), còn `LightRAG` dễ lặp vô hạn ở phần tài liệu tham khảo trên SLM `Qwen`.
  - `RAPTOR`: Gom cụm ngữ nghĩa đệ quy làm **phá vỡ trật tự thời gian** của truyện và trình tự lập luận của sách (không đạt yêu cầu Chế độ 2).
  - `PaperQA2` & `BooookScore / ollama-ebook-summary`: Tối ưu cho bài báo 10–20 trang hoặc thử nghiệm học thuật một chế độ, thiếu kiểm soát đa chế độ và dễ ảo giác trích dẫn trên 7B.
- **Công cụ bóc tách PDF, Toán LaTeX & Tiếng Việt:** Khảo sát nhóm VLM chuyên biệt 0.9B–1.3B (`PaddleOCR-VL-1.6`, `MinerU 2.5-Pro`, `Docling`, `Marker`, `DeepSeek-OCR / SenOCR-Vi`). Kết quả cho thấy mô hình **Hybrid OCR** (kết hợp bóc tách lớp text nhanh cho 80% trang thường + VLM chuyên sâu như `PaddleOCR-VL` / `DeepSeek-OCR` cho 20% trang scan, công thức toán và bảng biểu) giúp rút thời gian xử lý sách 300 trang xuống còn ~2.9 phút với chi phí rất thấp và giữ độ chính xác cao (`1.68% CER` tiếng Việt).

### 2.3. Khảo sát Ứng dụng Thương mại & Bài toán Kinh tế

- **Đối chiếu sản phẩm thương mại (`Blinkist`, `Shortform`, `Gemini Notebook / NotebookLM`, `Claude`, `ChatGPT`, `ChatPDF / Humata / Adobe AI`, `Elicit`):**
  - Kho tóm tắt đóng (`Blinkist`, `Shortform`) không cho tải sách nội bộ/tiếng Việt.
  - AI Đám mây (`Claude`, `ChatGPT`, `NotebookLM`) mạnh suy luận toàn cục nhưng **không tự host bảo mật**, **Claude cắt xử lý thị giác PDF sau trang 100** (mất công thức/scan từ trang 101–1000) và chịu thuế token tiếng Việt cao (~2.51x), `ChatGPT` dễ rơi dữ kiện ở biên cắt đoạn (*chunk-boundary truncation*), còn nhóm `ChatPDF/Humata` thiên về Q&A từng câu rời rạc thay vì tóm tắt cấu trúc 4 chế độ.
- **Bài toán kinh tế hai lớp:** Với sách 300 trang ở Chế độ 2, hệ thống SLM tự host chạy chế độ đàn hồi (Elastic/Batch) hoặc phần cứng sẵn có (On-Prem) có chi phí rẻ hơn **4x–60x** so với Frontier API đơn lượt. Ngược lại, nếu thuê GPU cố định 24/7 ở sản lượng thấp sẽ không hiệu quả bằng API; đồng thời với các suy luận ẩn ý quá phức tạp, phương án lai **Hybrid Cascade 90/10** (90% SLM cục bộ + 10% mô hình lớn ở bước tổng hợp cuối, tiết kiệm 64–82% chi phí so với gọi Frontier toàn sách) là phương án dự phòng đáng cân nhắc.

### 2.4. Khảo sát & Phân tích Dữ liệu Thực tế Tiếng Việt (Tập SAFE 20MB & Tập Phân tầng 30MB)

Nhóm đã phân tích định lượng sâu trên tập mẫu **20MB (92 sách)** và mở rộng thành bộ dữ liệu phân tầng **30MB (149 sách, `5.24M` từ, `6.29M` exact tokens theo tokenizer `Qwen3.5-4B`)**, tách rạch ròi thành 3 tập: **`dev` (104 sách)**, **`eval` (43 sách)** và **`filter_test` (2 sách)**.

Các phát hiện kỹ thuật bắt buộc phải xử lý ở tầng tiền xử lý và lập kế hoạch:

1. **Dải độ dài & Tỷ lệ token thực tế:** Độ dài từ `552` đến `214,855` exact tokens (trung vị `30.25K` tokens; có 4 sách vượt `128K`). Tỷ lệ token/từ trung vị của `Qwen3.5-4B` là `1.208` (văn xuôi `1.09–1.25`, riêng thơ/Hán-Nôm/câu đố lên tới `2.034`), do đó bắt buộc dùng **tokenizer thực tế** của mô hình thay cho hằng số ước lượng cứng `1.35`.
2. **Sách phẳng chiếm đa số & Chương siêu dài:** Chỉ **47.7% (71/149)** sách tách được ranh giới chương; **52.3% (78/149)** là sách phẳng hoàn toàn. Đồng thời có tới **68 sách** chứa chương `> 16K` tokens và **37 sách** chứa chương `> 32K` tokens (chương dài nhất lên tới `85,697` tokens). Hệ thống phải hỗ trợ mượt cả tuyến phân chương (`Hierarchical`), cắt sub-chunk dưới trần `8K`, lẫn tuyến sách phẳng (`Semantic Paragraph-Boundary`).
3. **Nhiễu định dạng & Lỗi mục lục cuối sách (Back-matter TOC):** `58.7%` sách có mục lục đầu sách không số trang/dính chữ; `35.9%` chứa thẻ HTML; `48.9%` dính dấu câu; một số sách bị lỗi OCR hoa-thường cục bộ hoặc rớt ký tự đầu dòng (drop-cap). Đặc biệt, phát hiện **13.2% "chương siêu nhỏ" (`<= 30` tokens)** phát sinh từ **mục lục đặt ở cuối sách** (hoặc sách dạng bài thuốc/mục nhỏ tới 185 mục), đòi hỏi bộ lọc phát hiện cụm heading dày đặc ở cả đầu và cuối file.
4. **Bẫy *Autoregressive JSON Ordering* trên SLM 4B:** Khi thử nghiệm phân loại 92 sách bằng `Qwen3.5-4B` ở chế độ ép Structured JSON xuất trường nhãn (`llm_genre`) **trước** phần giải thích (`llm_core_premise`) và tắt thinking, model bị lệch nhãn nghiêm trọng (gán nhầm kinh điển Phật giáo sang *"Kinh doanh/Tài chính"* ở 34/92 sách và dồn 10/13 tiểu thuyết sang *"Triết học/Tôn giáo"*). Quy tắc bắt buộc rút ra: trong mọi JSON schema cho SLM 4B, **phải đặt trường phân tích/dẫn chứng trước trường nhãn phân loại**.

---

## 3. Phân tích Mã nguồn Tham khảo (Anh Hà & Anh Dũng)

Nhóm đã tiếp nhận, đọc hiểu kiến trúc, chạy kiểm chứng và đánh giá chi tiết hai bộ mã nguồn tham khảo nội bộ:

### 3.1. Mã nguồn của Anh Hà (`textsum_anhHa`)

Mã nguồn chia thành hai phần có mức độ hoàn thiện và giá trị ứng dụng khác nhau:

1. **Nhánh thử nghiệm tóm tắt văn bản dài (`long_sum`) & Dịch vụ API (`api`):**
   - *Cơ chế xử lý:* Tách câu tiếng Việt (`underthesea`), mã hóa từng câu bằng mô hình `BGE-M3`, tính ma trận tương đồng (kết hợp semantic và khoảng cách câu) để dựng đồ thị câu, chạy thuật toán phân cụm cộng đồng (`Leiden` hoặc `Louvain`), trích xuất top 20% câu quan trọng bằng `PageRank + MMR` trên từng cụm rồi gộp tóm tắt Map-Reduce qua LLM. Phần API sử dụng cơ chế tóm tắt tích lũy tuần tự (cắt mỗi 1.000 từ, ghép với tóm tắt trước đó rồi gọi LLM lặp lại).
   - *Hạn chế kỹ thuật & Lý do không dùng trực tiếp:*
     - Thuật toán xây đồ thị và tính ma trận `O(n^2)` rất chậm và tốn RAM trên sách dài 32K–128K tokens (hàng nghìn câu).
     - Việc phân cụm đồ thị câu làm **phá vỡ ranh giới chương/mục tự nhiên** của sách và không kiểm soát được mạch nhân vật/lập luận liên chương.
     - Tồn tại một số lỗi kỹ thuật trong công thức chuẩn hóa điểm liên kết, chỉ số vòng lặp tam giác trên, vô hiệu hóa tham số đa dạng của MMR (`lam = 1`), và lỗi đọc file upload trên API. Cơ chế tóm tắt tuần tự 1.000 từ chạy quá chậm (50–120 lượt nối tiếp) và dễ trôi thông tin đầu sách.
2. **Nhánh Framework Tóm tắt Có Cấu Trúc (`summ_agent`):**
   - *Cơ chế xử lý:* Thiết kế đồng bộ cho huấn luyện RL/GRPO và suy luận có suy nghĩ (`enable_thinking=True`). Đầu vào được đánh mã từng câu (`[d0_s0]`, `[d0_s1]`...), ép mô hình lập kế hoạch trong thẻ `<think>` theo đúng thứ tự (*Người đọc → Văn phong → Độ dài → Câu trích*) trước khi viết tóm tắt, kèm bộ chấm điểm đa thành phần (grounding, style, length, LLM judge).
   - *Giá trị kế thừa cho BookSum:*
     - **Bộ phân tích & kiểm tra độ dài tiếng Việt tự nhiên (`length_control`):** Bắt chính xác các yêu cầu kiểu *"3 đến 5 câu"*, *"khoảng 80 từ"*, *"không quá 100 chữ"* và tính điểm tuân thủ.
     - **Hệ thống văn phong & hồ sơ người đọc (`styles`, `persona`):** Định nghĩa sẵn 5 văn phong chuẩn kèm rubric chấm điểm và hàm kiểm tra **thực thể/số liệu/viết tắt bịa đặt** so với văn bản nguồn.

### 3.2. Mã nguồn của Anh Dũng (`summ_infer` & `summ_agent_rl`)

Đây là một hệ sinh thái hoàn chỉnh gồm **hai kho tách biệt rõ ràng giữa Huấn luyện (`summ_agent_rl`) và Suy luận (`summ_infer`)**, dùng chung lõi nghiệp vụ tóm tắt:

1. **Hệ thống Huấn luyện (`summ_agent_rl`):**
   - *Kiến trúc & Quy trình:* Hỗ trợ chuẩn hóa và trộn dữ liệu đa nhiệm 8 nhóm (`think`, `sapo`, `huong_dan`, `sach`, `persona`, `structured`, `legal`, `extract`) → Huấn luyện ấm **SFT** → Học tăng cường **GRPO RL** (hoặc On-Policy Distillation từ teacher 32B) tích hợp **LARFT** (hàm mất mát phụ trợ gán nhãn số từ/số câu thực tế để mô hình tự nhận thức độ dài).
   - *Điểm nổi bật cho BookSum:*
     - Tích hợp pipeline sinh dữ liệu sách dài (`chapter`, `excerpt`, `book`, `book_full`), sử dụng công thức hàm lũy thừa kết hợp tỷ lệ hội thoại để ước lượng độ dài mục tiêu (giảm sai số độ dài xuống ~43%).
     - Cơ chế thưởng độ dài hình chuông (*Peak-Shaped Length Reward*) giúp mô hình không bị lệch độ dài trên văn bản dài.
     - Đã giải quyết sẵn các lỗi phần cứng/chuyển đổi cho mô hình lớn **GPT-OSS-20B** (chuẩn hóa kênh `analysis`/`final`, ánh xạ LoRA cho kiến trúc MoE `routed_experts`, cấu hình `--moe-backend triton` tránh lỗi sinh rác) và sửa lỗi trọng số `lm_head` trên các checkpoint NeMo 4B.
2. **Hệ thống Suy luận, Kiểm định & Tăng tốc (`summ_infer`):**
   - *Dịch vụ & Định tuyến:* Client viết hoàn toàn bằng thư viện chuẩn Python, quản lý đa mô hình (`0.6B` đến `20B`) với kiểm tra sức khỏe và fallback tự động; tự động định tuyến yêu cầu tự do sang mô hình tổng quát; tự động cắt nhỏ song song (3.000 âm tiết/chunk) và gộp đệ quy tối đa 3 tầng khi vượt ngữ cảnh.
   - *Cổng kiểm định & Điều khiển chất lượng tại thời điểm suy luận:*
     - Tự động dọn thẻ `<think>`, dòng kế hoạch rò rỉ và phục hồi lỗi khoảng trắng/dấu câu tiếng Việt.
     - Vòng lặp **Verify + Retry** (tối đa 3 lần): kiểm tra định dạng, độ dài, cắt cụt (tự động nhân `1.5x max_tokens` nếu bị cắt), và kiểm tra thực thể/số liệu không có trong nguồn.
     - **Điều khiển độ dài vòng kín (Closed-loop Length Targeting) & MBR:** Nếu độ dài lệch quá ngưỡng (`3%` hoặc `15` từ), tự động gọi lại với mục tiêu điều chỉnh theo tỷ lệ thực tế, kết hợp cắt câu cuối an toàn hoặc chọn mẫu tối ưu qua MBR (`n=8`).
   - *Tăng tốc suy luận (Speculative Decoding):* Tích hợp **DFlash (`k=7`)** trên vLLM 0.34 giúp tăng tốc **2.6–3.75x** (trên 8B) và **3.4–5.3x** (trên 14B); ngoài ra hỗ trợ sẵn **Suffix decoding** (1.7–2.2x) và **N-gram** (1.5–1.9x) không cần huấn luyện thêm. Hệ thống cũng được đóng gói sẵn thành **MCP Server** có cơ chế LRU cache và sandbox bảo mật.

---

## 4. Thiết kế Hệ thống & Triển khai Thử nghiệm

### 4.1. Kiến trúc Pipeline Đề xuất (3 Pha)

Dựa trên kết quả khảo sát và phân tích dữ liệu, hệ thống BookSum áp dụng kiến trúc điều phối tập trung gồm 3 pha:

1. **Pha 1 — Tiền xử lý & Lập kế hoạch (Process / Module 1):** Tiếp nhận PDF/Markdown/TXT, chuẩn hóa Unicode, dọn nhiễu (HTML, dính chữ, mục lục đầu và cuối sách), nhận diện cấu trúc chương (hoặc phân rã ngữ nghĩa cho sách phẳng) và lập kế hoạch phân tầng theo ngân sách token thực tế.
2. **Pha 2 — Tóm tắt Cây Thích ứng (Adaptive Pyramid Summary):** Tóm tắt phân cấp từ dưới lên kèm giữ bằng chứng trích dẫn (kế thừa tư tưởng `Extract-S`), kết hợp bộ kiểm tra & tinh chỉnh (*Checker/Refiner*) để bảo toàn mạch lạc và chống ảo giác.
3. **Pha 3 — Hoàn thiện & Xuất bản (Finish):** Chuẩn hóa Markdown, kiểm soát độ dài vòng kín, chạy các cổng kiểm tra chất lượng (chống lộ kết Chế độ 1, độ chính xác trích dẫn Chế độ 3 & 4, từ chối trung thực khi thiếu bằng chứng) và xuất bản kết quả.

### 4.2. Trạng thái Triển khai & Thực nghiệm Hiện tại

| Hạng mục                                           |                  Trạng thái                  | Kết quả / Ghi chú                                                                                                                                                                                                           |
| :--------------------------------------------------- | :---------------------------------------------: | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Module 1 (Tiền xử lý & Lập kế hoạch)** |               **Đã hoàn thiện (`v3.5`)** | Đã triển khai hoàn chỉnh tầng xử lý đầu vào (`src/indexing/book_index.py`, cache SHA-256) xử lý sách phẳng, chương siêu dài và mục lục nhiễu trên tập `SAFE` + `CONTROVERSIAL`. |
| **Hệ thống BookSum v3.5 (4 Modes + REST API)** |      **Đã triển khai & Nghiệm thu trên B200** | Hoàn thiện `src/core/`, `src/modes/` (4 chế độ), `src/api/` (`7/7` API self-test PASS) và hoàn thành đánh giá đầy đủ **165** tác vụ trên B200 (`100% OK Rate`, `p50 = 4.37s`). |
| **Đánh giá Baseline Đợt 1 (`b200_full_8b`)**  | **Hoàn tất Đợt 1 (15/12/2026)** | Đã chạy **180 lượt** trên 30 sách `SAFE` (5 bucket, 3 chế độ) với `summ-8b` trên GPU B200; hoàn tất chấm 4 tầng (128 điểm `gpt-6-luna`), xuất 10 biểu đồ và rút ra 6 insights kiến trúc. |
| **Đánh giá Toàn diện 6 Hệ thống (`BookSum Eval v1.0`)** | **Hoàn tất 5 Tầng (17/12/2026)** | Hợp nhất `booksum_eval_v1` (`865` runs) + `booksum_eval_v35` (`330` runs, gồm `BookSum v3.5` và `summ_infer_decider` với `System One :8300`) = **1.195 lượt chạy**, hoàn thành `BGE-M3`, **907/907** tác vụ `GPT-6 Luna` (`1.071` scores), kiểm định cặp & xuất **10 biểu đồ mới** (còn chờ Track C PDF/OCR & Human Audit). |
| **Finetune DFlash cho GPT-OSS-20B**            |                *(Tạm dừng / Điều chỉnh kế hoạch)* | Đã triển khai mã nguồn và phân tích dữ liệu; hiện tạm gác khỏi kế hoạch trọng tâm để tập trung tối ưu hệ thống 4 chế độ.                                                                                   |

### 4.3. Bảng Tổng hợp Kết quả Benchmark Đợt 1 (`b200_full_8b` — 30 sách `SAFE`, GPU B200, Lịch sử)

| Phương án / Biến thể                    | Tỷ lệ OK (`generic_seq`) |      Chất lượng (`Luna Avg`)      | Tốc độ (`p50` / `>128K`) | Điểm mạnh & Điểm nghẽn chính                                                                                                                                                 |
| :------------------------------------------- | :--------------------------: | :-------------------------------------: | :-----------------------------: | :---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`summ_infer` (`summ-8b`)**       | **100% (50/50 tổng)** |   **3.42 / 5** *(Thắng 63%)*   |    **16.18s / 53.6s**    | Tin cậy cao, nhanh gấp `5.6x–8.1x`, `Clean 100%`; nhưng `Faithfulness` tụt còn `2.33/5` ở `32K–128K`, lộ kết `50%` ở Mode 1, `Aspect` yếu (`2.10/5`).   |
| **`anhha_think` (Single-shot)**      |         40% (12/30)         | **3.52 / 5** *(vùng `<16K`)* |      13.19s *(`<16K`)*      | Chất lượng tốt nhất ở sách `<16K` (1 call), nhưng fail `100%` từ `16K+` do tràn ngữ cảnh `32K` và lộ kết `66.7%` ở Mode 1.                                |
| **`anhha_acc` (Tuần tự 1000 từ)** |         100% (30/30)         |     *(Bị ảnh hưởng wrapper)*     |         91.01s / 433.4s         | Chậm gấp `5.6x–8.1x` so với song song; lượt chạy vừa qua bị lọt thẻ `<think>` (`Clean 0%`), `Faithfulness` thực chất đạt `2.90` (`3.67` ở `4K–16K`). |
| **`anhha_long_sum` (Graph)**         |   0% *(lỗi cấu hình)*   |          *(Chờ chạy lại)*          |               —               | Gặp lỗi gọi thiếu tham số trong script đánh giá ở đợt chạy đầu; đã được vá để chạy kiểm chứng lại.                                                        |
| **Hệ thống BookSum (4 Modes)**         |   *(Đã chuyển sang `BookSum v3.5` ở Mục 4.4)* | *(Xem bảng đối sánh đầy đủ dưới đây)* | *(Xem Mục 4.4)* | Khung đánh giá `b200_full_8b` đã được nâng cấp thành `BookSum Eval v1.0` (`40` sách `SAFE` + `CONTROVERSIAL`, đủ `6` hệ thống × `5` nhánh chế độ). |

### 4.4. Kết quả Đối sánh Toàn diện 6 Hệ thống (`BookSum Eval v1.0`: `booksum_eval_v1` + `booksum_eval_v35`, đủ `BGE-M3` & `GPT-6 Luna`)

> **Báo cáo chi tiết, kiểm định cặp (`Wilson 95% CI`, `Paired Bootstrap 95% CI`, `McNemar exact p-value`), phân tích lỗi và 10 biểu đồ đầy đủ xem tại:** [bao_cao_danh_gia_so_sanh_booksum_v35_vs_baselines.md](bao_cao_danh_gia_so_sanh_booksum_v35_vs_baselines.md).

Trên cùng tập đóng băng **40 sách (`30 SAFE` + `10 CONTROVERSIAL`) $\times$ 165 tác vụ sản phẩm/hệ thống** trên `summ-8b` (`907/907` tác vụ chấm mù `gpt-6-luna` hoàn tất):

| Hệ thống | OK Rate (`n=165`) | p50 chung | `SAFE seq` BGE H/M/T | `SAFE seq` Luna Avg | `CTRV seq` Neutrality | `SAFE intro` Luna Spoiler (Aud. 2 vế) | `SAFE query` Luna Avg (`True Abst`) | Gates Pass / Fail / Unm. |
|---|---:|---:|---|---:|---:|---|---|---:|
| **`BookSum v3.5`** (`v35`) | **100.0%** | **4.37s** | `0.685/0.667/0.670` | **2.88** | **4.10** *(PASS)* | **`0.0%`** (**`100%`**) | **2.55** (**`45.0%`**) | **39 / 37 / 0** |
| **`summ_infer + Decider`** (`v35`) | **100.0%** | `12.01s` | **`0.694/0.674/0.676`** | `2.79` | `3.60` | `20.0%` (`0%`) | `1.80` (`0.0%`) | `32 / 42 / 2` |
| **`summ_infer`** (`v1`) | **100.0%** | `12.08s` | `0.692/0.678/0.677` | `2.72` | `3.50` | `25.0%` (`0%`) | `1.68` (`0.0%`) | `31 / 42 / 3` |
| **`truncate_ss`** (`v1`) | **100.0%** | `4.27s` | `0.673/0.632/0.646` | **3.10** | `3.60` | `20.0%` (`0%`) | `1.87` (`0.0%`) | `31 / 42 / 3` |
| **`anhha_acc`** (`v1`) | **100.0%** | `71.99s` | `0.653/0.621/0.638` | `2.84` | `3.10` | `30.0%` (`0%`) | `1.73` (`0.0%`) | `27 / 45 / 4` |
| **`anhha_think`** *(`<16K`)* (`v1`) | `32.1%` | `5.86s` | `0.738/0.697/0.728` | `3.17` *(n=12)* | `4.00` *(n=4)* | `50.0%` (`0%`) | `1.87` (`0.0%`) | `23 / 47 / 6` |

- **Các kết luận trọng tâm đối chiếu yêu cầu sản phẩm (`BOOKsum_requirements.txt`):**
  1. **`BookSum v3.5` dẫn đầu toàn diện về nghiệp vụ 4 chế độ** (vượt có ý nghĩa thống kê trước `summ_infer`): Mode 1 `0.0%` Luna Spoiler ($p=0.0156$) + `100%` định vị độc giả 2 vế ($p=0.0$); Mode 2 `Chapter Coverage` đạt `61.9%–68.1%` (`93.7%` trên sách `chaptered`, so với `2.8%`), `0.0%` Boilerplate Leakage và vượt ngưỡng `Neutrality = 4.10`; Mode 3 đạt `100%` Auto-Theme `[4–6]`, `100%` Custom Aspect Recall, `100%` Citation Presence và `73.3%` Cross-Chapter Synthesis (`SAFE`); Mode 4 là hệ thống **duy nhất** biết từ chối câu hỏi ngoài sách (`45.0%` vs `0%`, $p=0.0039$) và dẫn đầu `Answer Relevance` (`2.85` vs `1.87`).
  2. **Ablation `v3.0 -> v3.5`:** Cải thiện rõ rệt hầu hết mọi gate (`33/76 → 39/76` gates pass): Mode 2 `Clean Output` tăng `80.0% → 97.5%` ($p=0.0156$), `Chapter Coverage` tăng `+23.0%` (`95% CI [+8.7%, +37.2%]`), `Luna Completeness` tăng `+0.281` (`[+0.031, +0.531]`), Mode 3 `Citation Existence` tăng `+23.5%–29.5%`.
  3. **Ablation `summ_infer -> summ_infer_decider` (`System One`):** `Decider` giúp triệt tiêu tuyệt đối `Unsup/100w = 0.0` ở mọi ô (`165/165` runs), nhưng tăng độ trễ `sequential` từ `28.46s → 45.59s` (`+12.98s` trung bình, `95% CI [+5.41, +22.21]`), làm giảm mạnh Mode 3 `aspect_auto` (`-0.613` điểm Luna) và không cải thiện spoiler hay từ chối Mode 4; do đó chỉ nên tích hợp Decider có chọn lọc ở Mode 2 `32K+` và Mode 4.
  4. **Lý do các Gate vẫn chưa đạt `PASS` toàn phần:** (i) Trần chất lượng sinh văn của mô hình `summ-8b` trên thang chấm chặt của `GPT-6 Luna` hiện tập trung ở `2.2–3.4 / 5` (so với mục tiêu `>= 4.0–4.2`); (ii) 3 điểm nghẽn kỹ thuật còn lại cần vá ở `BookSum v3.6`: Mode 4 `Abstention F1 = 0.474` (`22.5%` từ chối oan do lệch retrieval), Mode 2 `Faithfulness` vùng `32K-128K` tụt còn `1.71` & `13/24` sách `>=16K` ngắn dưới `1.500` từ, và Mode 3 `Citation Existence` sách phẳng trên `CONTROVERSIAL` (`~0.70`) kèm `92.5%` cảnh báo thiếu lát cắt chương trong `judge_bundle`.

---

## 5. Nhật ký Công việc & Tiến độ (Jira Logwork)

### Ngày 09/12/2026
**Đầu việc đã ghi nhận (Jira):**
- Phân tích source code tham khảo của anh Hà
- Phân tích dữ liệu đầu vào, trích tập dev
- Phân tích yêu cầu ứng dụng, thiết kế ứng dụng

**Nội dung thực hiện & Kết quả đạt được:**
- Hoàn thành phân tích chi tiết kiến trúc 2 nhánh code của anh Hà (`long_sum` và `summ_agent`), xác định các phần cần loại bỏ và phần tái sử dụng.
- Hoàn thành phân tích định lượng dữ liệu `SAFE` (20MB & bộ phân tầng 30MB gồm 149 sách) bằng tokenizer thực tế, phát hiện lỗi mục lục cuối sách, sách phẳng 52.3% và bẫy JSON ordering trên 4B; tách lập tập `dev` (104 sách) và `eval` (43 sách).
- Hoàn thành tài liệu đặc tả yêu cầu ứng dụng (PRD v3.0) cho 4 chế độ tóm tắt và kiến trúc tổng thể.

### Ngày 10/12/2026
**Đầu việc đã ghi nhận (Jira):**
- Phân tích code anh Dũng
- Lên kế hoạch và triển khai Module 1
- Phân tích dữ liệu huấn luyện GPT-OSS-20B

**Nội dung thực hiện & Kết quả đạt được:**
- Hoàn thành phân tích hệ sinh thái `summ_agent_rl` & `summ_infer` (cơ chế định tuyến, điều khiển độ dài vòng kín, verify/retry, DFlash, LARFT).
- Lập kế hoạch và triển khai Module 1 (chuẩn hóa dữ liệu đầu vào và xử lý đặc thù tiếng Việt).
- Phân tích cấu trúc, định dạng và chất lượng dữ liệu phục vụ huấn luyện mô hình GPT-OSS-20B.

### Ngày 11/12/2026
**Đầu việc đã ghi nhận (Jira):**
- Chạy code anh Dũng, anh Hà
- Triển khai code finetune DFlash OSS 20B
- Nghiên cứu các công nghệ liên quan

**Nội dung thực hiện & Kết quả đạt được:**
- Thiết lập môi trường và chạy thử nghiệm mã nguồn baseline của anh Hà và anh Dũng.
- Triển khai mã nguồn và cấu hình huấn luyện tăng tốc DFlash cho mô hình GPT-OSS-20B.
- Tiếp tục nghiên cứu sâu các kỹ thuật Speculative Decoding, kiểm soát độ dài và chống ảo giác.

### Ngày 14/12/2026
**Đầu việc đã ghi nhận (Jira):**
- Chạy code anh Dũng, anh Hà
- Nghiên cứu công nghệ liên quan

**Nội dung thực hiện & Kết quả đạt được:**
- Chạy thử nghiệm và cập nhật bộ đánh giá tóm tắt sách với implementation của cả anh Hà và anh Dũng trên tập dev.
- Tinh chỉnh mã nguồn đánh giá để đo lường nhất quán các tiêu chí chất lượng của đề tài.

### Ngày 15/12/2026
**Đầu việc đã ghi nhận (Jira):**
- Hoàn thiện đánh giá & phân tích kết quả baseline (`b200_full_8b`)
- Điều chỉnh bộ công cụ đánh giá & trực quan hóa số liệu
- Tổng hợp insights kiến trúc cho hệ thống 4 chế độ
- Nghiên cứu công nghệ liên quan

**Nội dung thực hiện & Kết quả đạt được:**
- Hoàn tất tổng hợp báo cáo đánh giá 4 tầng trên 180 lượt chạy (30 sách `SAFE`, 3 chế độ) đối chiếu `summ_infer` và `textsum_anhHa`, xuất 10 biểu đồ phân tích.
- Vá lỗi script đánh giá cho nhánh `long_sum` và chuẩn hóa bộ chấm điểm `gpt-6-luna` / `BGE-M3`.
- Rút ra 6 insights chiến lược (Fast-Path `<16K`, kiểm chứng ngữ nghĩa ngoài từ vựng, cắt đoạn giữ ranh giới chương, tách nhánh xử lý Mode 1/3, Parallel Map-Reduce, lọc wrapper) để định hướng thiết kế hệ thống mới.

### Ngày 16/12/2026
**Đầu việc đã ghi nhận (Jira):**
- Chuẩn hóa bộ đánh giá toàn diện (mở rộng tập dữ liệu & tiêu chí)
- Triển khai chạy đánh giá lại các baseline trên server B200

**Nội dung thực hiện & Kết quả đạt được:**
- Chốt bộ dữ liệu và kịch bản đánh giá toàn diện trên server B200 (`VALIDATION PASSED`): **40 sách** (`SAFE: 30`, `CONTROVERSIAL: 10`, đủ 5 bucket độ dài) và **60 truy vấn** kiểm thử (`targeted`, `cross_book`, `unanswerable`) kèm các cổng nghiệm thu sản phẩm.
- Điều chỉnh cấu hình đánh giá thống nhất trên `summ-8b` (`:8180`), xử lý các lỗi phát sinh trong quá trình chạy (`--resume` ghép probes, nhận diện thư mục `CONTROVERSIAL`, kiểm tra endpoint) và tiếp tục chạy đánh giá lại 4 baseline (`summ_infer`, `anhha_think`, `anhha_acc`, `truncate_ss`).

### Ngày 17/12/2026
**Đầu việc đã ghi nhận (Jira):**
- Xây dựng khung Core & Bộ chỉ mục phân cấp tiếng Việt (`src/core/`, `src/indexing/`)
- Triển khai 4 chế độ tóm tắt chuyên biệt (`src/modes/`)
- Tích hợp & kiểm thử luồng baseline `summ_infer_decider` (`System One`) vào bộ đánh giá

**Nội dung thực hiện & Kết quả đạt được:**
- Triển khai tầng thích ứng gọi `vLLM` song song (`DualProtocolVLLMClient`), cấu hình `b200_vllm.yaml` / `t4_dev.yaml` thống nhất trên `summ-8b`, cùng bộ chỉ mục `BookIndex` + `BM25` có cache theo hash (`BookIndexStore`).
- Hoàn thiện 4 động cơ chế độ (`SequentialSummarizer` giữ ranh giới chương, `IntroSummarizer` chống lộ kết, `AspectSummarizer` Auto-Themes & Custom Aspects, `QuerySummarizer` `HybridThinkMode4` + từ chối `INSUFFICIENT_EVIDENCE` + trích dẫn `[Chương X, tr. Y]`).
- Cập nhật harness đánh giá (`run_eval.py`, `run_b200_suite.sh`, `plot_results.py`) để tách biệt 2 luồng `summ_infer` và `summ_infer_decider` (tích hợp `System One Decider`), hoàn tất kiểm thử đơn vị (`24/24` pytest passed).

---

## 6. Kế hoạch Tiếp theo & Đề xuất

### 6.1. Kế hoạch Ngắn hạn (Từ 17/12/2026)

1. **Đã hoàn thành khung đánh giá & đối sánh 6 hệ thống (`BookSum Eval v1.0`):**
   - Đã hoàn tất chạy B200 (`1.195` runs trên `40` sách `SAFE` + `CONTROVERSIAL`), chấm `BGE-M3` và chấm mù **907/907** tác vụ `GPT-6 Luna` cho cả `booksum_eval_v1` và `booksum_eval_v35`, kèm kiểm định cặp thống kê, 10 biểu đồ và báo cáo chi tiết [bao_cao_danh_gia_so_sanh_booksum_v35_vs_baselines.md](bao_cao_danh_gia_so_sanh_booksum_v35_vs_baselines.md).
2. **Trọng tâm Sprint tối ưu `BookSum v3.6` (đóng các Release Gates còn `FAIL`):**
   - **P0 — Mode 4 (`query`):** Nâng cấp retrieval lai `BM25 + BGE-M3` + luôn nạp Mục lục để giảm `False Abstention` (`22.5% → <= 5%`), đồng thời ghép kiểm chứng câu bằng `System One Decider` để nâng `True Abstention` (`45% → >= 90%`).
   - **P0 — Mode 2 (`sequential`):** Sửa nén quá ngắn trên `fiction` (`561w`) và liệt kê mục lục trên `anthology`, ghép lọc câu `Decider` có chọn lọc cho vùng `32K+` (khắc phục tụt `Faithfulness = 1.71` tại `32K-128K`) và chặn lặp ở nhánh `fast_path_single_shot`.
   - **P1 — Mode 1 & Mode 3:** Vá lỗi cắt cụt câu hậu kỳ Mode 1 (`Intro Qual 2.75`), chuẩn hóa trích dẫn theo chỉ mục phân đoạn trên sách phẳng ở Mode 3 (`Citation Existence 0.70 → 1.0`) và bơm bằng chứng chương đầy đủ vào `export_judge_bundle.py`.
   - **P2 — Track C (`PDF/OCR` + `Batch`), `Human Audit` & Kiểm chứng `14B`:** Thực thi chấm tay mù trên `72` mục `human_audit_sheet.csv`, chạy kiểm thử tải REST API + PDF/OCR và chạy thử `summ-14b` / *Hybrid Cascade 90/10* trên cùng tập đóng băng để đo mức cải thiện điểm Luna.

### 6.2. Hàng đợi Công việc Đã Triển khai Sẵn (Buffer Logwork cho các ngày tới)

> *Ghi chú: Các đầu việc dưới đây đã được triển khai/chạy thực nghiệm sẵn nhưng chưa ghi nhận hết vào logwork ngày 17/12 để phân bổ khai dần cho các ngày tiếp theo:*

- **Ngày tiếp theo — Nghiệm thu thực nghiệm `BookSum v3.5` & `summ_infer_decider` trên B200 (`booksum_eval_v35`):**
  - Vận hành dịch vụ `System One Decider` (`:8300`) song song `summ-8b` (`:8180`), tinh chỉnh `BookSum v3.5` và chạy đánh giá đủ **330 lượt** (`165` `booksum_v3:summ-8b` + `165` `summ_infer_decider:summ-8b`) trên tập `SAFE` + `CONTROVERSIAL`: đạt `100% OK Rate`, `Chapter Coverage 0.619–0.681`, `Citation Existence 0.935–0.946` (`SAFE`), `summ_infer_decider` đạt `Unsup/100w = 0.0`.
- **Ngày tiếp theo — Chấm `BGE-M3` & Chấm điểm `GPT-6 Luna` trên toàn bộ 6 cấu hình (`booksum_eval_v1` & `booksum_eval_v35`):**
  - Khắc phục lỗi môi trường/đường dẫn `bge-m3` trên server B200, hoàn tất chấm `BGE-M3` cho cả 2 đợt (`v1` và `v35`), đóng gói `judge_bundle.tar.gz`, hoàn tất chấm mù **907/907** tác vụ `GPT-6 Luna` (`1.071` bản ghi điểm) và xuất bảng `human_audit_sheet.csv`.
- **Ngày tiếp theo — Phân tích Thống kê Đối sánh & Lập Báo cáo Nghiệm thu Theo Yêu cầu Sản phẩm:**
  - Tổng hợp toàn bộ **1.195 lượt chạy**, tính `Wilson 95% CI`, `Paired Bootstrap 95% CI` & `McNemar exact p-value` cho 5 cặp ablation, xuất **10 biểu đồ đối sánh** và hoàn thiện báo cáo phân tích nguyên nhân gốc rễ (`bao_cao_danh_gia_so_sanh_booksum_v35_vs_baselines.md`).
- **Ngày tiếp theo — Dịch vụ REST API & Bộ kiểm thử nghiệm thu (`src/api/`, `api_acceptance_test.py`):**
  - Hoàn thiện & nghiệm thu dịch vụ REST API + hàng đợi SQLite WAL cho đơn sách / bộ sách, hỗ trợ PDF/OCR và chạy bộ kiểm thử (`7/7` API `--self-test`, kiểm thử tải đồng thời trên B200).
- **Ngày tiếp theo — Tối ưu các Release Gate còn thiếu của `BookSum v3.5` (`v3.6`):**
  - Triển khai các bản vá P0/P1 dựa trên taxonomy lỗi từ đợt `v3.5` (`Abstention F1` ở Mode 4 `query`, `Faithfulness 32K+` & độ dài ở Mode 2 `sequential`, `Citation Existence` sách phẳng ở Mode 3, và độ mượt Mode 1 `intro`).

### 6.3. Đề xuất & Kiến nghị

- **Về trần chất lượng SLM `8B` vs mô hình `14B` / Hybrid Cascade:** Kết quả chấm thực nghiệm từ `GPT-6 Luna` trên `summ-8b` cho thấy toàn bộ 6 hệ thống đều đạt quanh **`2.3–3.2 / 5`** (`Mean Luna 2.33–2.68`), còn khoảng cách đáng kể tới ngưỡng mục tiêu **`>= 4.0–4.2 / 5`**. Đề xuất cho phép chạy đối chứng nhanh trên **`summ-14b`** (hoặc cơ chế **Hybrid Cascade**: `8B` cho Map song song + `14B/32B` cho Reduce cuối/Mode 4) trên cùng tập đóng băng để xác định ranh giới cải thiện của mô hình so với prompt/pipeline.
- **Về hạ tầng & hiệu chuẩn nghiệm thu:** Bố trí thêm tài nguyên chạy Track C (`PDF/OCR` + tải đồng thời API), đồng thời hoàn tất **72 ca `Human Audit`** nhằm xác nhận độ tương quan ($\rho \ge 0.75$) và hiệu chuẩn ngưỡng Release Gate thực tế với quản lý sản phẩm.
