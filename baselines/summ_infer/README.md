# summ_infer — gọi model tóm tắt đã huấn luyện (tách khỏi summ_agent_rl), có lớp quyết định System One

Chỉ dùng thư viện chuẩn Python (>= 3.10). Chép thư mục `summ_agent/` vào project của bạn (hoặc thêm vào PYTHONPATH).

| File | Vai trò |
|---|---|
| client.py | API: `SummClient.summarize` (think), `.extract` (trích chọn), `.summarize_agent` (agent dùng tool) |
| think_mode.py, persona.py, harmony.py | dựng prompt + đọc đầu ra chế độ think (giống hệt lúc train) |
| extractive.py | prompt + đọc đầu ra trích chọn |
| env_core.py | 4 tool + system prompt của agent (chế độ B) |
| styles.py, length_control.py, textutils.py | 5 văn phong, phân tích yêu cầu độ dài, tách câu tiếng Việt |
| reward.py | think_mode import vài hàm tiện ích từ đây (không gọi judge khi suy luận) |

Serve: think/trích chọn `vllm serve <ckpt>`; agent `vllm serve <ckpt> --enable-auto-tool-choice --tool-call-parser hermes`.
LƯU Ý: khi model được train lại, chép lại cả thư mục từ summ_agent_rl để prompt luôn khớp với lúc train.

## Nhiều cỡ model (0.6B / 1.7B / 4B / 8B / 14B / gpt-oss-20B)
1. Bật server: `MODEL_0_6B=<0.6b_hf> MODEL_1_7B=<1.7b_hf> MODEL_4B=<4b_hf> MODEL_8B=<8b_hf> MODEL_14B=<14b_hf> [MODEL_8B_AGENT=<agent_hf>] bash serve_models.sh`
   (lần lượt từng server trên cùng GPU; `bash serve_models.sh stop` để tắt; chỉnh tỉ lệ bộ nhớ bằng MEM_8B, MEM_1_7B, MEM_0_6B)
2. Cấu hình `models.json`: địa chỉ, tên model, model mặc định, thứ tự dự phòng.
3. Gọi: `SummService("models.json").summarize([text], size="1.7b", ...)` -> kết quả có thêm `model_size`, `latency_s`, `tried`.
   Không truyền size -> dùng "default". Model được chọn không phản hồi -> tự thử theo "fallback" (tắt bằng allow_fallback=False).

## gpt-oss-20b (`20b`, cổng 8120)
Model gpt-oss-20b đã train bằng summ_agent_rl (GPTOSS=1): kế hoạch nằm ở kênh `analysis`, bản tóm tắt ở kênh `final`
(định dạng harmony); client tự chuẩn hoá về dạng think chung (`harmony.py`) nên mọi hàm của SummService dùng như model Qwen3.
```bash
export TIKTOKEN_ENCODINGS_BASE=<thư mục chứa o200k_base.tiktoken>   # bắt buộc trên máy offline (vocab harmony)
export VLLM_USE_V2_MODEL_RUNNER=1
MODEL_20B=<.../20b_all_v2_vn/.../hf> MEM_20B=0.5 bash serve_models.sh          # thêm SPEC_20B=ngram nếu muốn tăng tốc
```
```python
r = svc.summarize([van_ban], style="journalism", request="từ 3 đến 5 câu", size="20b")
r = svc.summarize([van_ban_sach], style="sach", size="20b", long_doc={"max_syllables": 6000})
r = svc.summarize_legal([van_ban_luat], size="20b")
```
- `serve_models.sh` tự thêm `--moe-backend triton` (MoE bf16; backend FlashInfer CUTLASS từng cho đầu ra rác);
  `MOE_BACKEND_20B=auto` để vLLM tự chọn. Bản vLLM không có cờ này thì bỏ qua và cảnh báo: kiểm tra kỹ đầu ra.
- `reasoning_effort: "low"` trong models.json (giống lúc train); đổi ở entry `20b` nếu đã train với mức khác.
- Bộ nhớ: trọng số bf16 ~42 GB -> `MEM_20B` >= 0.5 trên GPU chia phần 110 GB nếu chạy một mình.
- Entry `20b` để `"legal": false` để không đổi model mặc định của `summarize_legal` khi không truyền `size`; muốn 20B là
  mặc định cho pháp luật thì đặt `true` (và `false` ở model khác). So 20B với 4B / 8B: `python run_folder.py ... --sizes 4b 8b 20b`.
- Chưa có draft DFlash cho 20B (chỉ ngram / suffix).

## Kiểm chứng rồi thử lại (verify.py, bật mặc định trong SummService)
Sau mỗi lần sinh, kết quả được kiểm bằng luật: có khối kế hoạch, đúng độ dài, không bị cắt, không có số liệu/tên/viết tắt
vắng mặt trong văn bản gốc, (chế độ B) có nộp bài. Không đạt -> sinh lại với temperature 0.7 (bị cắt thì tăng max_tokens),
tối đa max_attempts lần; trả bản đạt đầu tiên hoặc bản tốt nhất. Kết quả có `verification`:
`{"passed", "failed", "attempts", "history", "length_compliance", "unsupported"}`.
Cấu hình: khoá "verify" trong models.json; ghi đè mỗi lần gọi: `verify={"max_attempts": 5}`, tắt: `verify=False`.
- Rác định dạng (`artifacts.py`): model nhỏ đôi khi in lại kế hoạch hoặc mã câu vào bản tóm tắt (`<think>`, "văn phong:
  ...", "[d0_s0] Nghị định ..."). Client luôn GỠ các phần này khỏi `summary` (ghi lại trong `artifacts`), và tiêu chí
  `clean` coi đó là bản sinh kém -> sinh lại. Nếu tự cấu hình `verify.require` thì thêm "clean" vào danh sách.
- Dấu câu bị tách ("Hiếu , người ... Gia Lai ."): model học từ dữ liệu đã tách token (vd Vietnews) nên in y như vậy.
  Client mặc định gộp lại (`artifacts.detokenize`: dấu câu dính từ trước, bỏ khoảng trắng trong ngoặc / nháy, "Hà_Nội" ->
  "Hà Nội"). Tắt cho một model: `"detokenize": false` trong entry models.json (vd khi chấm ROUGE với tham chiếu Vietnews
  còn tách token mà công cụ chấm không tự tách dấu câu).

## Văn bản dài (khoá "long_doc", chỉ áp dụng cho summarize)
Văn bản dài hơn `max_syllables` (mặc định 4000 âm tiết ~ 6k token, độ dài lúc train) hoặc server báo vượt `--max-model-len`
-> tóm tắt phân cấp: chia theo câu thành đoạn ~`chunk_syllables`, tóm tắt từng đoạn (giữ văn phong), rồi tóm tắt các
bản tóm tắt đoạn (như đa văn bản) theo yêu cầu gốc; đoạn vẫn quá dài thì tự chia nhỏ gấp đôi. Kết quả có `long_doc`
(lý do, số đoạn, các bản tóm tắt đoạn). Chi tiết không có nguồn được kiểm so với VĂN BẢN GỐC. Tắt: `long_doc=False`.
Lỗi 400 của server (vd quá dài khi đã tắt long_doc) không còn bị coi là server hỏng: báo ContextLengthError/RequestError
kèm nguyên văn thông báo của vLLM, không chuyển sang model dự phòng.

## Yêu cầu tự do / bố cục hành chính có cấu trúc (định tuyến sang model tổng quát)
Model đã huấn luyện chỉ hiểu độ dài + văn phong. Yêu cầu tự do (vd "nêu rõ trách nhiệm của các bộ ngành") hoặc bố cục
hành chính Markdown (prompt nghị trường) được chuyển sang một model chat TỔNG QUÁT (vd Qwen3-8B gốc) với prompt sản phẩm.
1. Serve thêm: `MODEL_GENERAL=<Qwen3-8B gốc> bash serve_models.sh` (cổng 8190); models.json có entry `"general": true`.
2. Prompt: `summ_agent/prompts/nghi_truong.txt` ({yeucautomtat} = yêu cầu người dùng, {vanban} = văn bản); sửa tự do,
   hoặc trỏ "template" của entry tới file khác.
3. Gọi: `svc.summarize_auto([text], request=..., style=..., structured=False)`
   - yêu cầu chỉ có độ dài (vd "tóm tắt 3-5 câu") -> model đã huấn luyện (route="trained")
   - yêu cầu tự do hoặc structured=True -> model tổng quát (route="general"); `svc.summarize_general(...)` để gọi thẳng.
   Kiểm chứng cho đầu ra tổng quát: có nội dung, không bị cắt, không bịa số/tên (bỏ qua tiêu đề), đúng bố cục
   (**N. TIÊU ĐỀ VIẾT HOA**, gạch đầu dòng, '---' giữa các mục); không đạt thì sinh lại.

## Tóm tắt hành chính có cấu trúc bằng model đã huấn luyện (structured.py)
Khi model đã được train nhiệm vụ này: đặt `"structured": true` cho entry đó trong models.json, rồi
`svc.summarize_structured([text], n_sections=4)` (hoặc n_bullets=10 / request="từ 3 đến 5 mục").
Kết quả: Markdown + `doc_type`, `format` (các quy tắc định dạng), `metadata` (số hiệu/ngày không có trong văn bản gốc).
Kiểm chứng: có kế hoạch, đúng bố cục (đánh số liên tục, VIẾT HOA, `---` giữa mọi mục, không mục rỗng), số hiệu/ngày
đúng văn bản gốc, đúng số mục/dòng, không bịa. `summarize_auto(..., structured=True)`: ưu tiên model đã học
(route "trained_structured"), chưa có thì dùng model tổng quát + prompt sản phẩm.

## Dùng như tool trong agent harness (MCP)
`mcp_server/`: MCP server `summ-vi` bọc SummService (summarize, summarize_legal, summarize_structured, extract_key_sentences,
summarize_auto, service_status) cho DeepSeek Harness / Claude Code / harness nội bộ; chạy trong venv riêng, không đụng
phần đang chạy. Hướng dẫn: `mcp_server/README.md`.

## Speculative decoding (tăng tốc suy diễn, không đổi phân phối đầu ra)
Một bộ đoán rẻ đề xuất trước K token, model chính kiểm tra cả K token trong MỘT lượt và giữ phần khớp; đầu ra về lý thuyết
giống không dùng speculative (chỉ lệch do sai số bf16). Tăng tốc ~ accept / (1 + K·c), c = chi phí một lượt đoán so với
một bước của model chính: bộ đoán chính xác nhưng đắt có thể thua bộ đoán kém hơn nhưng gần như miễn phí.

**Kết luận đo (12/2026, vLLM 0.34, chi tiết: báo cáo "Đánh giá speculative decoding")** — tăng tốc theo độ trễ p50:
| Bộ đoán | Cần train | 8B (book / văn bản pháp luật) | Ghi chú |
|---|---|---|---|
| ngram k=4 | không | 1,5-1,9x | an toàn, không tốn VRAM |
| suffix k=4 | không (arctic-inference >= 0.1.1) | 1,7-2,2x | nhỉnh hơn ngram |
| draft Qwen3 0.6B k=4 | có sẵn | 1,1-1,6x | chậm hơn base ở văn bản rất dài khi tải cao |
| EAGLE-3 (2k mẫu) | ~1 giờ | 0,6-1,0x | chậm hơn base: accept thấp, vòng đoán ~11 ms |
| **DFlash k=7** | ~6 giờ (8B) / ~12 giờ (14B) | **2,6-3,75x / 3,4-5,3x** | **mặc định cho 8B, 14B** |
| DFlash2 | ~7 giờ, vocab đầy đủ | ngang hoặc chậm hơn DFlash | không dùng |
14B + DFlash: 3,85-4,2x (book ngắn), 2,4-3,0x (book vừa/dài), 3,5-5,4x (văn bản pháp luật). Trên vLLM 0.24 draft model
gần như không tăng tốc (CUDA graph từng phần) -> **serve speculative bằng image vLLM 0.34** (`VLLM_USE_V2_MODEL_RUNNER=1`).

### 1. Bật khi serve
```bash
export VLLM_USE_V2_MODEL_RUNNER=1
MODEL_8B=<8b/hf> SPEC_8B=<thư mục draft DFlash> MEM_8B=0.9 bash serve_models.sh            # 8B một mình (cổng 8180)
MODEL_14B=<14b/hf> SPEC_14B=<thư mục draft DFlash> MEM_14B=0.9 bash serve_models.sh         # 14B một mình (cổng 8114)
MODEL_14B=... SPEC_14B=... MEM_14B=0.5 MODEL_8B=... SPEC_8B=... MEM_8B=0.4 bash serve_models.sh   # cả hai trên 1 GPU
```
`SPEC_<CỠ>` = `ngram` | `suffix` | đường dẫn draft model | thư mục checkpoint DFlash / DFlash2 / EAGLE-3 (tự đọc loại và
số token đoán từ `speculators_config`; DFlash và DFlash2 đều serve qua method `dflash`). Có SPEC thì tự thêm
`--max-num-batched-tokens 16384` (`BATCHED_TOKENS=...`, `0` để tắt): thiếu ngân sách token, prefill văn bản dài chặn
lượt kiểm tra 8 token của DFlash (văn bản 8k âm tiết, c=32: 1,5x -> 3,6x). Client/models.json không đổi.
- Draft DFlash gắn với đúng checkpoint model chính: đổi model (SFT/GRPO tháng mới) thì train lại (`eagle/README.md`).
- KV cache: văn bản rất dài + tải cao cần `MEM_*` cao. 14B trên phần GPU 110 GB: 32 văn bản ~12k token không vừa KV
  khi có draft (DFlash còn ~1,1x) -> SummService chia văn bản dài thành đoạn nên ít gặp; nếu cần, `--kv-cache-dtype fp8`
  hoặc `--max-num-seqs 16`.

### 2. Đo (bench_spec.sh)
```bash
VLLM_USE_V2_MODEL_RUNNER=1 BIG=<8b/hf> DOCS=<thư mục .txt | .jsonl> OUT=bench_out/8b_book N=30 CONC=1,8,32 \
MEM=0.92 EXTRA_ARGS="--max-num-batched-tokens 16384" K=4 NGRAM=1 \
SUFFIX=1 SUFFIX_OPTS='"suffix_decoding_max_cached_requests":0' SUFFIX_TAG=_nocache \
DRAFTS=<0.6b/hf> EAGLES=<ckpt EAGLE-3> DFLASHES="<ckpt DFlash> <ckpt DFlash2>" bash bench_spec.sh
```
Serve lần lượt từng cấu hình MỘT MÌNH trên GPU (cùng văn bản, temperature 0): `base` -> `ngram_k<K>` -> `suffix_...` ->
`draft_<tên>_k<K>` -> `eagle3_<tên>_k<K>` -> `dflash[2]_<tên>_k<k>`; in bảng `<OUT>/compare.txt`. Tên lấy từ đường dẫn
(bỏ hf/actor/global_step). Số token đoán của DFlash đọc từ checkpoint (`DFLASH_K` để ghi đè).
- Nhóm độ dài: `BUCKETS="ngan:0-800,vua:800-2500,dai:2500-6000"` (mặc định), thêm `rat_dai:6000-12000` nếu có văn bản dài.
- Cấu hình đã có kết quả trong OUT thì bỏ qua (`FORCE=1` đo lại). Tên cấu hình = tên file kết quả (đổi tên file để giữ kết
  quả cũ, vd `mv dflash_8b_k7.json dflash_8b_k7_cu.json`).
- suffix có cache sẽ thổi phồng kết quả vì bench gửi lại cùng văn bản -> đo với `suffix_decoding_max_cached_requests:0`.
- Lấy mẫu văn bản đo từ kho lớn (JSONL / thư mục parquet, đọc theo luồng, làm sạch; trường `markdown` của vbpl tự khôi
  phục cấu trúc Điều/khoản): `python sample_bench_docs.py --src <file|thư mục> --field content|markdown --out bench_docs/x
  --n 30 --buckets "ngan:0-800,vua:800-2500,dai:2500-6000,rat_dai:6000-12000"`.
- Gộp nhiều bộ: `python bench_summary.py book=bench_out/8b_book vbpl=bench_out/8b_vbpl [--metric p50|wall] [--csv f.csv]`.

Đọc bảng (so với dòng `base` cùng nhóm, cùng mức concurrency):
| cột | ý nghĩa |
|---|---|
| speedup / p50 nhanh | tổng thời gian / độ trễ trung vị so với base (p50 = người dùng cảm nhận, ít bị văn bản bất thường kéo lệch) |
| tok/s, tok/s/yc | throughput toàn server / tốc độ sinh của một yêu cầu (base 8B trên B200: ~220-245 ở c=1) |
| accept | token nhận được mỗi lượt kiểm tra (gồm 1 token model tự sinh), tối đa K+1; là trần của tăng tốc |
| same / r2_base | % trùng hệt base / ROUGE-2 so với base: chỉ để phát hiện lỗi cài đặt (cấu hình đúng cho r2_base gần như bằng nhau, vd ngram và DFlash cùng ~91/86/79). Chất lượng thật: ROUGE với nhãn vàng |
- **GPU chia phần (Run:ai, vd 110 GB từ một B200)**: bộ nhớ riêng nhưng phần tính toán dùng chung với pod khác -> base có
  lúc chậm 40-60%. Chỉ so các cấu hình trong CÙNG lượt đo; nghi ngờ thì đo lại base (`FORCE=1`).

## Bám độ dài đích và MBR (lúc suy diễn, không train lại)
- `length_target`: yêu cầu "khoảng N từ" được đưa vào prompt dưới dạng khoảng ±15% (vd 425-575), nên với bản dài (sách)
  một bản "đạt" vẫn lệch tới hàng chục âm tiết. Bật `length_target` thì N là đích: lệch quá dung sai
  (`max(tol_abs, tol_rel*N)`) -> gọi lại với độ dài hiệu chỉnh theo độ lệch vừa thấy (viết 650 khi xin 500 -> xin ~385),
  tối đa `max_rounds` lượt, giữ bản gần N nhất trong các bản đạt các tiêu chí khác. `trim: true`: bản cuối vẫn dài quá
  thì bỏ bớt câu cuối nếu việc đó đưa độ dài gần N hơn.
- `mbr`: sinh `n` bản (1 greedy + n-1 lấy mẫu ở `temperature`), chọn bản có ROUGE-2 trung bình cao nhất với các bản khác.
- Bật cố định trong models.json (`"length_target": {"enabled": true}`, `"mbr": {"enabled": true}`), hoặc mỗi lần gọi:
  `svc.summarize(texts, request="tóm tắt khoảng 500 từ", length_target=True, mbr={"n": 8})`.
  Văn bản dài (long_doc): chỉ áp dụng cho bản tóm tắt cuối.
- Đo trước/sau: `python eval_decoding.py --config models.json --docs <txt> --ref_dir <gold> --modes base,lt,lt+trim`
  (Book, yêu cầu độ dài = số âm tiết gold) hoặc
  `--jsonl test.jsonl --doc_field input --ref_field output --style sapo --length none --modes base,mbr` (Vietnews).
  Bảng in len_dev (|âm tiết - gold| trung bình), within, ROUGE nhanh; bản tóm tắt từng chế độ ở `<out>/<chế độ>/` để chấm
  ROUGE chính thức bằng calculate_rouge5.py.

## Tóm tắt sách (văn phong `sach`)
Model đã học từ bộ Book (dữ liệu `scripts/gen_book_data.py` của summ_agent_rl, nhóm `sach`): KHÔNG cần yêu cầu độ dài,
model tự ước lượng độ dài theo văn bản (đúng cách bộ Book chấm).
```python
r = svc.summarize([van_ban_sach], style="sach", size="8b", long_doc={"max_syllables": 6000})
r["summary"], r.get("verification"), r.get("long_doc")
```
- Mặc định `long_doc` chia đoạn khi vượt 4000 âm tiết; model được train với prompt tới ~6000 âm tiết (~8k token) nên đặt
  `max_syllables: 6000` để chương sách vừa phải được tóm tắt MỘT lượt như lúc train (chỉ văn bản dài hơn mới chia đoạn).
- Chấm theo thước đo Book (sai số độ dài tương đối so với tham chiếu + ROUGE): `summ_agent_rl/scripts/book_len_analyze.py
  --doc_dir <sách> --sum_dir <tham chiếu> --pred_dir <đầu ra>`.

## Thử mọi kiểu tóm tắt trên MỘT văn bản (`example_service.py`)
```bash
python example_service.py vanban.txt                      # tự nhận loại: pháp luật (có Điều) / sách (tên file) / thường
python example_service.py vanban_phapluat.txt --size 8b --save kq.jsonl
python example_service.py vanban_sach.txt --only sach extract
python example_service.py --list                          # basic, styles, dataset, persona, extract, structured, legal, legal_prose, sach, auto
# extract với văn bản dài (> long_doc.max_syllables, hoặc server báo vượt --max-model-len): trích từng đoạn rồi trích
# lần cuối trên các câu ứng viên; vẫn là câu nguyên văn, xếp theo thứ tự trong văn bản gốc.
```
Mỗi kiểu in bản tóm tắt + model, thời gian, kiểm chứng (đạt / trượt tiêu chí nào, số lần sinh), rác đã gỡ, route, trích
dẫn sai (pháp luật); kiểu nào lỗi (vd chưa serve model general) thì báo và chạy tiếp.

## Thử / so model trên cả thư mục (`run_folder.py`)
```bash
python run_folder.py --kind sach  --in_dir <thư mục sách .txt> --sizes 4b 8b --out out_book
python run_folder.py --kind legal --in_dir bench_docs/vbpl     --sizes 4b 8b --out out_legal
python run_folder.py --kind summ  --in_dir <...> --style journalism --request "từ 3 đến 5 câu" --sizes 8b
```
Gọi thẳng một server, ghi phẳng (cùng cách đặt thư mục với summarize_folder.py; `--kind` tự đoán theo tên thư mục):
```bash
python run_folder.py --in_dir data_raw/legal --out_dir data_sum/<tên model>/legal --server http://localhost:8180 --model summ-8b
```
(nhật ký ghi ở `<out_dir>_results.jsonl`, cạnh thư mục, để thư mục chỉ chứa file .txt.)
- Thư mục tên có "legal" -> `--kind legal` (khuôn Markdown có mục và trích dẫn Điều/khoản). Muốn bản tóm tắt VĂN XUÔI
  thường cho văn bản pháp luật (vd bộ chấm có bản tham chiếu văn xuôi): `--kind summ --style administrative` và
  `--ref_dir <thư mục tham chiếu>` (độ dài từng file = độ dài tham chiếu ± `--len_tol` 15%, như summarize_folder.py)
  hoặc `--request "khoảng 150 từ"`.
Mỗi cỡ model ghi `<out>/<size>/<tên file>.txt` và `results.jsonl` (độ trễ, kiểm chứng đạt / trượt tiêu chí nào, có chia
đoạn không, số trích dẫn sai với pháp luật); cuối mỗi cỡ in thống kê. Chạy lại thì bỏ qua file đã có. Các model cần
được serve trước (vd `MODEL_8B=... MODEL_4B=... bash serve_models.sh`).

## Văn bản pháp luật (`summarize_legal`)
Model đã học nhiệm vụ này (dữ liệu `scripts/gen_legal_data.py` của summ_agent_rl, nhóm `legal` trong build_mix); đánh dấu
entry trong models.json bằng `"legal": true`.
```python
r = svc.summarize_legal([van_ban])                                   # tự chọn khuôn: sửa đổi -> sua_doi, còn lại tong_quan
r = svc.summarize_legal([van_ban], template="theo_dieu")             # hoặc request="tóm tắt theo từng điều"
r = svc.summarize_legal([van_ban], status="Hết hiệu lực toàn bộ từ ngày 01/7/2025, thay thế bởi Nghị định số ...")
r["summary"], r["legal"]["bad_refs"], r["legal"]["status_claims"], r["document"]   # số hiệu, ngày, số điều...
```
- Trích dẫn "(khoản 2 Điều 5)" được đối chiếu với đúng điều/khoản/điểm của văn bản; trích dẫn sai -> kiểm chứng `citations`
  trượt -> sinh lại.
- `status` là tình trạng hiệu lực HIỆN TẠI lấy từ cơ sở dữ liệu văn bản (văn bản không tự ghi việc nó bị thay thế sau
  này). Không truyền `status` mà bản tóm tắt tự kết luận "còn / hết hiệu lực" -> kiểm chứng `status` trượt.
- Văn bản dài: chia theo chương, tóm tắt từng phần theo điều rồi ghép (không gọi thêm model).
- Đầu vào nên là văn bản đã làm sạch như lúc train (bỏ markdown / bảng của vbpl): `select_legal_docs.clean(text, title)`,
  hoặc lấy mẫu sẵn bằng `sample_bench_docs.py --field markdown` (bench_docs/vbpl).
- So model / chạy cả thư mục: `python run_folder.py --kind legal ...` (mục trên); `r["legal"]["bad_refs"]` = trích dẫn không
  khớp văn bản.
- Kiểm nhất quán pháp lý (`legal_facts.py`, tiêu chí `legal_facts`, mặc định bật): code so từng câu tóm tắt với điều /
  khoản câu đó trích (không trích thì với toàn văn và các câu nguồn gần nhất) để bắt những lỗi đổi nghĩa pháp lý mà câu
  văn vẫn trôi chảy:

  | Loại | Mức | Ví dụ |
  |---|---|---|
  | `so_lieu` | lỗi | "90 ngày" khi nguồn là 60 ngày ("3 triệu" = "3.000.000 đồng", "03 tháng" = "3 tháng") |
  | `don_vi` | lỗi | "5 ngày" khi nguồn là "05 ngày làm việc"; "3 năm" thay "3 tháng" |
  | `ranh_gioi` | lỗi | "không quá 6 tuổi" khi nguồn là "dưới 06 tuổi"; "tối thiểu" thay "tối đa" ("từ A đến B" hiểu là tối thiểu A, tối đa B) |
  | `nghia_vu` | lỗi | "phải" khi nguồn là "có quyền"; "có thể" thay "phải"; "được thu phí" khi nguồn là "không được thu phí" |
  | `ngay` | lỗi | ngày không có trong văn bản |
  | `mat_ranh_gioi` | cảnh báo | nguồn "tối đa 03 tháng", tóm tắt chỉ "3 tháng" |
  | `mat_ngoai_le` | cảnh báo | điều được trích có "trừ trường hợp …", câu tóm tắt không nhắc |
  | `bo_loai_tru` | cảnh báo | văn bản có điều "trường hợp không áp dụng", bản tóm tắt không nhắc |

  Lỗi làm kiểm chứng trượt và sinh lại; cảnh báo chỉ ghi vào `r["verification"]["legal_facts"]` (và hạ thứ hạng khi
  không bản nào đạt). Dùng cho loại tóm tắt khác: thêm `"legal_facts"` vào `verify.require`. Lớp này không thay câu hỏi
  `faithful` của System One (đổi chủ thể, đổi quan hệ, thêm ý); nó rẻ, chắc chắn và chạy trước.
  `legal_facts.perturb(câu)` sinh đúng các lỗi trên làm âm tính khó (jev_decide dùng cho dữ liệu `faithful_sent`).
  Kiểm thử: `python tests/test_legal_facts.py`.
- Kiểm trên bản sao vbpl-vn (tmquan/vbpl-vn, các file parquet, toàn văn ở cột `markdown`), không cần GPU:
  ```
  python check_vbpl_vn.py --data /workspace/storage-shared/nlp/users/dungdx4/data/vbpl-vn --out reports/vbpl_check \
      [--frac 0.05 --limit 2000 --per_type 300] [--types "Nghị định" "Thông tư" "Luật"] [--full_scan]
  ```
  Báo cáo `report.md` / `report.json`:
  1. chất lượng dữ liệu;
  2. tách Điều / Khoản theo từng loại văn bản, và siêu dữ liệu tách được có khớp cột `so_hieu`, `ngay_ban_hanh`, `legal_type` không;
  3. tỉ lệ báo nhầm của `legal_facts` trên khoản chép nguyên văn;
  4. tỉ lệ bắt được các lỗi do `perturb` sinh ra.

  Ví dụ để rà tay nằm trong `fp_examples.jsonl`, `missed_examples.jsonl`, `parse_examples.jsonl`. `parse_legal` tự bỏ ký
  hiệu Markdown (tiêu đề `###`, in đậm `**Điều 1.**`, ký tự thoát `1\.`), nên đưa thẳng markdown của bộ này vào
  `summarize_legal` được. Kiểm thử script trên parquet giả: `python tests/test_check_vbpl_vn.py`.

## System One: kiểm tra trung thực, chọn cỡ model, định tuyến (`decide.py`)

Cần một server mô hình quyết định của jev_decide (đã huấn luyện với các câu hỏi trong `summ_agent/decide.py`):
```
python3 scripts/serve.py --model export/jev-8b-r2 --device cuda:0 --port 8300      # trong jev_decide
```
hoặc bật cùng các model tóm tắt: `DECIDER_MODEL=export/jev-8b-r2 MODEL_8B=... bash serve_models.sh` (System One bật
trước vLLM; `DECIDER_MEM=0.15` = trần bộ nhớ của System One theo tỉ lệ GPU, như `MEM_*` của vLLM, tổng các tỉ lệ < 0.95; khác GPU thì thêm `DECIDER_GPU=1`; `bash serve_models.sh stop` dừng cả hai).
Bật trong models.json (đã có sẵn; `url: null` hoặc bỏ khoá `decider` -> hành vi giống hệt bản không có System One):
```json
"decider": {"url": "http://localhost:8300", "faithful": true, "faithful_threshold": 0.84, "support_k": 3,
            "route": true, "route_min_conf": 0.6},
"cascade": {"enabled": false, "order": ["1.7b", "8b", "14b"], "accept": 0.8}
```
Mô hình hiện dùng: `jev-8b-r2` (Qwen3-8B CPT, SFT trên jev-data + câu hỏi summ). Trên `val_small` summ (333 câu mỗi
loại): `faithful_sent` 96,7%, `route` 100%, `faithful` 99,4%; ECE ngang mức nền ngẫu nhiên; chỉ 0,6% câu `faithful_sent`
vừa có độ tin >= 95% vừa sai. `faithful_threshold` 0,84 = ngưỡng cho độ đúng 98% trên tập val (0,5: 96%; 0,95: 99% nhưng
12% câu rơi vào vùng chưa chắc, quá nhiều bản phải sinh lại). Theo dõi tỉ lệ bản bị sinh lại vì `faithful`; > ~25% thì
hạ về 0,75. `cascade` để tắt cho đến khi đủ server 1.7b / 8b / 14b.
- **Kiểm tra trung thực từng câu** (tiêu chí `faithful` trong verify, tự bật khi có `decider`). Mỗi câu của bản tóm tắt
  được hỏi "có được các câu nguồn hỗ trợ đầy đủ không"; câu nguồn = các câu model ghi ở "Câu trích" cộng 3 câu nguồn
  trùng từ nhiều nhất (`support_k`), nên state ngắn. P của câu kém nhất < `faithful_threshold` -> sinh lại như các tiêu
  chí khác. Bắt được lỗi mà `supported` (chỉ so số liệu, tên riêng, viết tắt) không thấy: đảo phủ định, đổi chủ thể,
  đổi quan hệ, thêm ý suy diễn. Chỉ hỏi khi các tiêu chí khác đã đạt. Kết quả: `verification.faithful` =
  `{"min", "mean", "n", "low": [[câu, p], ...]}`. Có MBR thì MBR chỉ chọn trong các bản đạt, tức là cũng xếp theo tiêu
  chí này.
- **Chọn cỡ model** (`cascade`, chỉ khi gọi `summarize` không truyền `size`): thử 1.7b; đạt kiểm chứng và câu kém nhất
  có P >= `accept` thì trả luôn, không thì lên 8b, rồi 14b. Kết quả có `cascade.trace` (từng cỡ: đạt hay không,
  faithful_min, độ trễ). Chọn `accept` trên tập val: mức thấp nhất mà tỉ lệ lỗi của bản được nhận vẫn chấp nhận được.
- **Định tuyến** (`summarize_auto`): System One chọn một trong `do_dai` (model đã huấn luyện), `trong_tam` (model tổng
  quát), `bo_cuc` (tóm tắt có cấu trúc), `theo_dieu` (pháp luật, nếu có model `"legal": true`), `trich_cau` (trích
  câu). Độ tin cậy < `route_min_conf` hoặc System One không trả lời -> dùng luật `is_free_form` như cũ. Kết quả có
  `route_source` và `route_decision`.
- System One lỗi hoặc chậm quá `timeout` -> bỏ qua tiêu chí `faithful` và dùng luật; không bao giờ chặn việc tóm tắt.
- `decide.py` giống hệt bản trong summ_agent_rl và jev_decide (`jev_decide/integrations/summ_decide.py`); đổi
  câu hỏi hay cách dựng state thì phải sinh lại dữ liệu và huấn luyện lại mô hình quyết định.

Kiểm thử với server giả: `python tests/test_decide.py`.

## Kho văn bản pháp luật (`legal_kb.py`)

`summ_agent/legal_kb.py` giống hệt `jev_decide/legal/kb.py`. Dựng kho bằng jev_decide (`scripts/legal_fetch.py` trên
máy có mạng, `scripts/legal_build_kb.py` trên máy huấn luyện), rồi đặt `"legal_kb": "/đường/dẫn/legal_kb.sqlite"` trong
models.json. `summarize_legal` không truyền `status` thì tình trạng hiệu lực được lấy từ kho theo số hiệu văn bản (kèm
ngày ảnh chụp của kho), nên model không phải tự kết luận còn hay hết hiệu lực.

## Kết quả cho người duyệt (`review`)

Mọi kết quả `summarize*` có thêm trường `review`:
```json
"review": {"required": true,
           "reasons": ["không đạt kiểm chứng: faithful, legal_facts", "văn bản pháp luật: cần chuyên viên đối chiếu ...",
                       "model 8b chưa được huấn luyện cho văn bản pháp luật (\"legal\": true ...)"],
           "items": [{"type": "faithful", "sentence": "...", "p_supported": 0.54},
                     {"type": "legal_facts", "level": "loi", "kind": "nghia_vu", "detail": "...", "line": "..."},
                     {"type": "unsupported", "item": "..."}],
           "parts_failed": [{"part": 1, "passed": false, "failed": ["faithful"]}]}
```
- `required`: bản trượt kiểm chứng, hoặc là văn bản pháp luật (luôn cần người xem; không phải tư vấn pháp lý).
- `items`: đúng những câu / lỗi cần đối chiếu, không phải đọc lại cả bản tóm tắt.
- Văn bản pháp luật dài (chia theo chương): mỗi chương sinh tối đa `verify.max_attempts_long` lần (mặc định 1) thay vì
  `max_attempts`; chương trượt nằm ở `parts_failed`, câu / lỗi của nó ở `items`. Dùng model `"legal": true` khi có.
