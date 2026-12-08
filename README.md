# Text Sum Book

## Adaptive pyramid

Process handles TXT, Markdown, and PDF with a text layer in the offline development workflow. Process defaults to v1. To pass a job to `SummaryOrchestrator`, set `pyramid_plan_version=2` and supply a context profile that matches the active model and tokenizer. Phase 2 implementation through Checker/Refiner and handoff recovery is covered by offline tests using a simulated client. Marker OCR and Qwen3-4B quality calibration on held-out books remain pending, so the context profile stays `provisional`.

- [Phase 1 API, artifacts, and input formats](doc/Implementation/phase1_process_impl_20_11_26.md)
- [Design and implementation status](doc/System_desigh/adaptive_pyramid_design.md)
- [Implementation checklist](doc/Implementation/adaptive_pyramid_plan.md)
- [Context evaluation and runner instructions](doc/Implementation/adaptive_pyramid_evaluation.md)

## Phase 2 Summary

- [Ví dụ xây cây tóm tắt và xử lý chương có 100 node](doc/System_desigh/adaptive_pyramid_walkthrough.md)
- [Đặc tả thuật toán và hợp đồng bàn giao](doc/System_desigh/phase2_summary_algorithm.md)
- [Khảo sát hệ thống tóm tắt sách và tài liệu dài](doc/System_desigh/phase2_summary_survey.md)
- [Kế hoạch triển khai và nghiệm thu](doc/Implementation/phase2_summary_plan.md)
- [Quyết định dùng Python và điều kiện xem xét LangGraph](doc/System_desigh/phase2_summary_algorithm.md#7-điều-phối-và-vận-hành)
- [Trạng thái và nghiệm thu từng mốc Phase 2](doc/Implementation/phase2_summary_plan.md)

## Phase 3 Finish

- **Implementation status (30/11/2026):** the offline Finish path is implemented, including the verified Phase 2 handoff, Markdown normalization, quality gates, atomic publication/recovery, optional token-bounded editing, and the Process → Summary → Finish entry point. The pipeline requires an adaptive context profile and promotes its Process plan to v2. Regression coverage includes currency values, display math in lists and blockquotes, Markdown table boundaries, code spans, Unicode line separators, and links containing backticks. The full repository test suite reports `298 passed, 2 skipped`. Acceptance with a live vLLM endpoint and held-out books remains open; the context profile is still provisional.
- The product entry point is [`summarize_book`](src/pipeline.py); the job-level implementation is [`FinishOrchestrator`](src/phase3_finish/orchestrator.py).
- [Kế hoạch triển khai, tích hợp và nghiệm thu](doc/Implementation/phase3_finish_plan.md)
- [Thiết kế biên tập và kiểm tra bản cuối](doc/System_desigh/phase3_finish_design_19_11_26.md)
- Phase 3 offline tests: `PYTHONDONTWRITEBYTECODE=1 python -B -m pytest -q test/test_phase3_finish.py test/test_finish_markdown.py test/test_finish_polisher.py -p no:cacheprovider`.
