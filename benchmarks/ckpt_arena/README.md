# Checkpoint Arena

Đánh giá BookSum v3.5 trên các checkpoint `summ-8b`, `summ-4b`, `summ-1.7b` và `summ-0.6b` qua endpoint do người vận hành quản lý. Runner kiểm tra endpoint và model ID, gửi request và đọc telemetry GPU. Người vận hành tự chuyển model sau khi mỗi lượt hoàn thành.

## Chạy trên B200

Chọn cùng GPU và cấu hình serving cho các checkpoint. `BASE_8B_DIR` là kết quả Production đã chạy đầy đủ, gồm `manifest.json`, `run_meta.json` và `artifacts/books/`. Model ID phải khớp ID trong `/v1/models`.

```bash
export BASE_8B_DIR=benchmarks/safe_baselines/results/booksum_eval_v2
export OUT_DIR=benchmarks/safe_baselines/results/ckpt_arena_v1
export BGE_M3_PATH=/path/to/bge-m3
export MODEL_SERVER=http://localhost:8180

# Sau khi mỗi model được phục vụ, chạy lệnh tương ứng và chờ báo hoàn tất.
MODEL_ID=summ-8b bash benchmarks/ckpt_arena/run_ckpt_arena.sh --phase run
MODEL_ID=summ-4b bash benchmarks/ckpt_arena/run_ckpt_arena.sh --phase run
MODEL_ID=summ-1.7b bash benchmarks/ckpt_arena/run_ckpt_arena.sh --phase run
MODEL_ID=summ-0.6b bash benchmarks/ckpt_arena/run_ckpt_arena.sh --phase run

bash benchmarks/ckpt_arena/run_ckpt_arena.sh --phase score
bash benchmarks/ckpt_arena/run_ckpt_arena.sh --phase snapshot
```

Điều chỉnh `MODEL_SERVER` theo endpoint của từng model. Mỗi lượt chạy smoke, quality và bốn khối perf. Perf dùng `c=1,8`, hai vòng, mỗi khối có warm-up. `c` là số worker LLM song song trong một sách. Dịch vụ và cache được quản lý bên ngoài, vì vậy độ trễ phản ánh endpoint đã warm-up. Thông tin cấu hình serving và trạng thái cache cần được đối chiếu khi diễn giải kết quả.

`--profile smoke` chạy một vòng perf cho mỗi mức concurrency trên tập rút gọn. Dùng `OUT_DIR` riêng cho smoke. Khi gián đoạn, chạy lại cùng lệnh. Kết quả quality hợp lệ được tiếp tục, còn khối perf chưa hoàn tất được lưu lại và đo lại từ đầu.

Sau khi tải archive và file `.sha256` về máy cá nhân, kiểm tra và giải nén, rồi chạy Luna và báo cáo trong checkout repo có đủ phụ thuộc.

```bash
sha256sum -c ckpt_arena_v1_snapshot.tar.gz.sha256
tar -xzf ckpt_arena_v1_snapshot.tar.gz
OUT_DIR=/path/to/ckpt_arena_v1 KIND=arena bash benchmarks/safe_baselines/judge_local.sh
```

`LUNA_BACKEND=codex` là mặc định. Có thể dùng `LUNA_BACKEND=openai` cùng `OPENAI_API_KEY`. `LUNA_MOCK=1` phục vụ kiểm thử offline. Kết quả là `arena_report/ckpt_arena_report.md`, thống kê JSON, biểu đồ và phiếu human audit.
