# Text Sum Book

## Adaptive pyramid

Process handles TXT, Markdown, and PDF with a text layer in the offline development workflow. Process defaults to v1. To pass a job to `SummaryOrchestrator`, set `pyramid_plan_version=2` and supply a context profile that matches the active model and tokenizer. The offline matrix verified Process handoffs. Separate tests exercise Summary with a simulated client. Marker OCR and Qwen3-4B quality evaluation are pending.

- [Phase 1 API, artifacts, and input formats](doc/Implementation/phase1_process_impl_20_11_26.md)
- [Design and implementation status](doc/System_desigh/adaptive_pyramid_design.md)
- [Implementation checklist](doc/Implementation/adaptive_pyramid_plan.md)
- [Context evaluation and runner instructions](doc/Implementation/adaptive_pyramid_evaluation.md)
