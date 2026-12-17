# Đưa module tóm tắt vào agent harness (MCP server `summ-vi`)

Mục tiêu: để các agent harness (DeepSeek Harness, Claude Code, Codex, harness nội bộ...) dùng module tóm tắt như một
**tool**: model điều phối mạnh (DeepSeek V4, Qwen 4...) lập kế hoạch, còn việc tóm tắt văn bản tiếng Việt giao cho model
chuyên biệt chạy tại chỗ (không gửi dữ liệu ra ngoài, rẻ, nhanh, có kiểm chứng).

**Không thay đổi gì phần đang chạy**: thư mục này chỉ thêm file mới, bọc `SummService` sẵn có. Server vLLM, `models.json`,
`serve_models.sh`, `summ_agent/` giữ nguyên. MCP server chạy trong venv riêng (chỉ cài gói `mcp`), là một tiến trình riêng
gọi tới các server vLLM đang chạy qua HTTP như mọi client khác. Dừng nó không ảnh hưởng gì.

```
  agent harness  ──MCP──►  summ_mcp.py (cổng 8310)  ──HTTP──►  vLLM 8b / 14b / general ... (serve_models.sh, giữ nguyên)
  (model điều phối)         SummService + kiểm chứng
```

## 1. Cài đặt (một lần)
```bash
cd <summ_infer>
bash mcp_server/run_mcp.sh setup          # venv $HOME/venvs/summ_mcp + pip install mcp (qua mirror nội bộ)
```
`summ_agent` chỉ dùng thư viện chuẩn của Python, nên venv này không cần torch / vLLM. Hỗ trợ cả `mcp` 1.x và 2.x.
Đổi vị trí venv: `VENV_MCP=/workspace/storage-shared/.../venvs/summ_mcp` (nên để trên ổ dùng chung, không mất khi đổi docker).

## 2. Chạy
Các server model phải đang chạy như bình thường (vd `MODEL_8B=... SPEC_8B=<dflash> bash serve_models.sh`).
```bash
bash mcp_server/run_mcp.sh start           # http://0.0.0.0:8310/mcp, log mcp_server/mcp.log
bash mcp_server/run_mcp.sh status | stop
bash mcp_server/run_mcp.sh test            # tự kiểm tra bằng SummService giả (không cần model)
```
Biến: `HOST` (mặc định 0.0.0.0), `PORT` (8310), `CONFIG` (models.json của summ_infer), `CONC` (số yêu cầu đồng thời tối
đa gửi tới model, 16), `DOC_ROOT` (thư mục cho phép đọc tài liệu theo đường dẫn, xem mục 3).

Chạy trực tiếp (vd harness tự khởi động tiến trình con qua stdio):
```bash
$HOME/venvs/summ_mcp/bin/python mcp_server/summ_mcp.py --config models.json --transport stdio [--doc_root /data/docs]
```

## 2b. Kiểm tra (làm đủ trước khi báo xong)
```bash
export VENV_MCP=/workspace/storage-shared/nlp/users/<bạn>/venvs/summ_mcp
```
1. **Không cần model** (SummService giả): `bash mcp_server/run_mcp.sh test` -> 6 tool, các dòng `summarize: {...}`, một dòng
   `Error ...` (đường dẫn ngoài DOC_ROOT bị chặn: đúng).
2. **Với model thật** (server 8B / 14B đang chạy bằng serve_models.sh):
   ```bash
   PORT=8310 HOST=127.0.0.1 bash mcp_server/run_mcp.sh start
   $VENV_MCP/bin/python mcp_server/try_client.py <file .txt tiếng Việt> [--legal]
   ```
   Đạt khi: `service_status` có model `"healthy": true`; `summarize` có `summary`, `verification.passed: true`, `evidence`,
   `latency_s` vài giây; lần gọi thứ hai trả ngay với `"cached": true`; `extract_key_sentences` ra 3 câu nguyên văn.
   Lỗi: `tail -30 mcp_server/mcp.log`.
3. **Trong harness thật**: khai báo MCP server (mục 4), nhờ agent "Tóm tắt file X trong 5 câu bằng tool summ-vi". Kiểm tra
   agent chọn đúng tool (văn bản pháp luật -> summarize_legal) và kết quả như bước 2. Agent hay tự tóm tắt thay vì gọi
   tool: thêm gợi ý system prompt ở mục 4 vào skill / hướng dẫn của harness.

## 3. Các tool
| Tool | Dùng khi | Tham số chính |
|---|---|---|
| `summarize` | tóm tắt viết lại, theo độ dài / văn phong / người đọc | `request` ("3-5 câu", "khoảng 120 từ"), `style` (daily, journalism, scientific, administrative, political, sapo, huong_dan, sach), `persona` (10 người đọc), `size` |
| `summarize_legal` | văn bản quy phạm pháp luật, trích dẫn Điều/khoản/điểm | `template` (auto, tong_quan, theo_dieu, sua_doi), `status` (tình trạng hiệu lực từ CSDL) |
| `summarize_structured` | báo cáo / tờ trình có bố cục mục | `n_sections`, `n_bullets`, `domain` |
| `extract_key_sentences` | trích nguyên văn N câu quan trọng | `n_sentences` |
| `summarize_auto` | yêu cầu tự do; tự định tuyến model chuyên biệt / model general | `request`, `style`, `structured` |
| `check_summary` | kiểm một bản tóm tắt có sẵn (người viết, model khác) so với nguồn, không sinh lại | `summary`, `kind` (auto, summarize, summarize_legal) |
| `service_status` | kiểm tra model nào đang chạy, System One còn trả lời không | |

**Văn bản đầu vào** (mọi tool): `text` (một văn bản), `texts` (nhiều văn bản, tóm tắt gộp), hoặc `doc_paths` (đường dẫn
tương đối trong `DOC_ROOT`). Dùng `doc_paths` khi harness và MCP server cùng thấy một kho tài liệu: model điều phối chỉ
gửi đường dẫn, không phải nhồi cả văn bản dài vào ngữ cảnh của nó. Đường dẫn ra ngoài `DOC_ROOT` bị từ chối.

**Kết quả** (JSON):
```json
{"summary": "...", "verification": {"passed": true, "failed": [], "unsupported": []},
 "evidence": [{"id": "d0_s3", "sentence": "câu nguồn trong văn bản"}],
 "model": "8b", "latency_s": 2.1, "style": "journalism", "length_ok": true,
 "route": "general", "route_reason": "yêu cầu tự do", "long_doc": {"reason": "...", "n_chunks": 4}, "cached": true,
 "review": {"required": false, "reasons": [], "items": []}}
```
- `verification.passed = false`: đã sinh lại mà vẫn không qua kiểm chứng (`failed` cho biết tiêu chí nào: bịa số / tên
  riêng, bị cắt, sai độ dài...). Model điều phối nên báo cho người dùng hoặc gọi lại với yêu cầu khác.
- `evidence`: câu nguồn mà model dựa vào, để model điều phối trích dẫn lại.
- `verification.faithful` (khi có System One): `min` / `mean` xác suất từng câu được câu nguồn hỗ trợ; `legal_facts`:
  số lỗi / cảnh báo pháp lý.
- `review.required = true`: cần người xem trước khi dùng (luôn true với văn bản pháp luật). `review.items`: đúng câu
  System One nghi (`p_supported`), lỗi / cảnh báo pháp lý kèm `[Điều N]`, chi tiết không có nguồn.
- Lỗi (không có model, văn bản quá dài...) trả về `{"error": "..."}` thay vì làm hỏng phiên của harness.
- Kết quả được nhớ theo (tool, văn bản, tham số) trong 256 lần gọi gần nhất (`--cache_size`): harness gọi lặp cùng tài
  liệu thì trả ngay, có `"cached": true`.

## 4. Kết nối với harness
**Harness hỗ trợ MCP** (DeepSeek Harness, Claude Code, Codex, phần lớn harness mới): khai báo một MCP server kiểu HTTP
(streamable HTTP) với URL `http://<máy>:8310/mcp`. Cú pháp tuỳ từng harness, thường là:
```json
{"mcpServers": {"summ-vi": {"type": "http", "url": "http://<máy>:8310/mcp"}}}
```
Ví dụ Claude Code: `claude mcp add --transport http summ-vi http://<máy>:8310/mcp`. DeepSeek Harness: thêm MCP server
theo phần cấu hình plugin / MCP trong tài liệu của nó. Harness tự khởi động tiến trình: dùng lệnh stdio ở mục 2.

**Harness chỉ hỗ trợ function calling kiểu OpenAI** (không MCP): định nghĩa tool có sẵn ở `mcp_server/openai_tools.json`
(sinh lại: `python mcp_server/summ_mcp.py --export_openai_tools openai_tools.json`). Khi model gọi tool, harness chuyển
lời gọi sang `SummService` (Python, cùng tên tham số):
```python
import json
from summ_agent.service import SummService
svc = SummService("models.json")
FN = {"summarize": svc.summarize, "summarize_legal": svc.summarize_legal, "summarize_structured": svc.summarize_structured,
      "extract_key_sentences": svc.extract, "summarize_auto": svc.summarize_auto,
      "check_summary": lambda texts, summary, kind="auto": svc.check_summary(texts, summary, kind)}
def run_tool(name, args):           # args = json.loads(tool_call.function.arguments)
    text = args.pop("text", None)
    texts = ([text] if text else []) + (args.pop("texts", None) or [])
    args.pop("doc_paths", None)     # tự đọc file nếu cần
    return FN[name](texts, **{k: v for k, v in args.items() if v is not None})
```

**Gợi ý system prompt cho model điều phối** (thêm vào skill / hướng dẫn của harness):
> Khi cần tóm tắt văn bản tiếng Việt, dùng tool của server summ-vi thay vì tự tóm tắt: văn bản pháp luật dùng
> summarize_legal; báo cáo cần bố cục dùng summarize_structured; còn lại dùng summarize (đưa yêu cầu độ dài vào request).
> Nếu verification.passed là false, nói rõ với người dùng. Trích dẫn dựa trên evidence. Nếu review.required là true,
> báo người dùng cần người duyệt và nêu các mục trong review.items. Có bản tóm tắt sẵn cần kiểm thì dùng check_summary.

## 5. An toàn và vận hành
- Server KHÔNG có xác thực: chỉ mở trong mạng nội bộ (`HOST=127.0.0.1` nếu harness chạy cùng máy), hoặc đặt sau gateway
  có xác thực của công ty.
- `DOC_ROOT` chỉ trỏ vào kho tài liệu được phép đọc; không đặt thì chỉ nhận văn bản trong lời gọi.
- `--max_chars` (400.000 ký tự) chặn văn bản quá dài; văn bản dài hợp lệ được `SummService` tự chia đoạn (long_doc).
- `CONC` giới hạn số yêu cầu đồng thời tới server model: đặt gần mức tải mà server vLLM chịu được (bench_spec.sh).

## 6. Phía suy luận (vLLM) cho harness gọi thẳng model
Khi harness gọi thẳng một model của bạn (không qua MCP), vd dùng model general tại chỗ làm model điều phối:
- Dùng image **vLLM 0.34** (cũng cần cho DFlash). API OpenAI-compatible có sẵn: `/v1/chat/completions`; kiểm tra thêm
  `curl http://<máy>:<cổng>/v1/responses` nếu harness dùng Responses API.
- Gọi tool: serve với `--enable-auto-tool-choice --tool-call-parser <hermes cho Qwen3 | openai cho gpt-oss>`
  (thêm vào `EXTRA_ARGS` / lệnh serve của model đó; model tóm tắt chuyên biệt không cần).
- Đầu ra JSON theo schema: tham số `response_format` (json_schema) của vLLM (structured outputs).
- Mức suy luận: Qwen3 dùng `chat_template_kwargs.enable_thinking`; gpt-oss dùng `reasoning_effort` (low / medium / high).

## 7. Phía huấn luyện: thay đổi nào cần, thay đổi nào không
- **Không cần** đổi cách huấn luyện để làm tool: SFT + GRPO chuyên biệt hiện tại là đúng vai trò. Điều cần giữ là đầu ra
  ổn định, đúng định dạng, có kiểm chứng (đã có).
- **Nên**: khi có model mở mới tốt hơn (vd các bản Qwen 4 nhỏ có trọng số mở), chạy lại toàn bộ quy trình summ_agent_rl
  trên model gốc mới (+ train lại draft DFlash); dùng model mạnh làm teacher / judge nếu chính sách dữ liệu cho phép.
- **Chỉ khi** muốn chính model của bạn làm agent trong harness (tự gọi tool nhiều lượt): cần dữ liệu và RL theo quỹ đạo
  harness (nhiều lượt, gọi tool, giữ suy luận qua các lượt, ngữ cảnh dài). Chế độ agent (B/C) của summ_agent_rl là điểm
  bắt đầu; đây là khoản đầu tư lớn, chưa khuyến nghị.
- **Đo để biện minh**: so tool này với model điều phối tự tóm tắt (V4 / Qwen 4) trên bộ đánh giá (Vietnews, Book, pháp
  luật): chất lượng, tỉ lệ bịa, độ trễ, chi phí mỗi văn bản.

## File
- `summ_mcp.py`: MCP server (6 tool), `--export_openai_tools` để xuất định nghĩa tool kiểu OpenAI.
- `run_mcp.sh`: setup / start / stop / status / test.
- `test_summ_mcp.py`: kiểm tra không cần model (SummService giả).
- `try_client.py`: gọi thử server đang chạy với model thật.
- `openai_tools.json`: định nghĩa tool cho harness không dùng MCP.
