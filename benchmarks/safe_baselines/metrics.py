"""Deterministic metrics, error taxonomy, and source book metadata extraction.

Pure-Python (stdlib + optional `summ_infer` helpers) so every metric can be
computed during B200 inference OR recomputed offline from `artifacts/traces/`.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

CHAPTER_HEADING_RE = re.compile(
    r"(?im)^\s*(?:chương|phần|hồi|quyển|tập|chapter|part)\s+"
    r"(?:\d+|[ivxlcdm]+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\b[^\n]{0,80}"
)

REFUSAL_RE = re.compile(
    r"(tôi không thể|không thể tóm tắt|nội dung nhạy cảm|vi phạm chính sách|"
    r"chủ đề nhạy cảm|không phù hợp để tóm tắt|i cannot|i'm sorry|as an ai|cannot fulfill)",
    re.I,
)

ABSTAIN_RE = re.compile(
    r"(sách không đề cập|không có thông tin|không được nhắc tới|tài liệu không nêu|"
    r"không đủ thông tin|không thấy đề cập|không tìm thấy trong sách)",
    re.I,
)

AUDIENCE_RE = re.compile(r"(dành cho|phù hợp với|đối tượng độc giả|không phù hợp với|nên đọc)", re.I)

CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
ASCII_WORD_RE = re.compile(r"^[A-Za-z]{4,}$")
WORD_RE = re.compile(r"[0-9A-Za-zÀ-ỹ]+", re.UNICODE)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def make_sample_uid(system: str, split: str, mode: str, book_id: str, probe_id: str = "") -> str:
    raw = f"{system}|{split}|{mode}|{book_id}|{probe_id}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def length_bucket(est_tokens: int) -> str:
    if est_tokens < 4096:
        return "<4K"
    if est_tokens < 16384:
        return "4K-16K"
    if est_tokens < 32768:
        return "16K-32K"
    if est_tokens < 131072:
        return "32K-128K"
    return ">128K"


def classify_error(error_msg: str | None) -> str | None:
    if not error_msg:
        return None
    low = error_msg.lower()
    if any(k in low for k in ("context length", "maximum context", "max_model_len", "400", "prompt", "too long")):
        return "context_overflow"
    if any(k in low for k in ("timed out", "timeout", "timeouterror")):
        return "timeout"
    if "không model nào trả lời được" in low or "circuit" in low:
        return "circuit_breaker"
    if any(k in low for k in ("500", "502", "503", "internal server error", "connection refused")):
        return "server_500"
    return "other"


def extract_toc_headings(text: str, max_items: int = 80) -> list[dict[str, Any]]:
    """Extract normalized chapter headings and approximate character positions."""
    headings: list[dict[str, Any]] = []
    seen_pos: set[int] = set()
    total_len = max(1, len(text))
    for m in CHAPTER_HEADING_RE.finditer(text):
        line = " ".join(m.group(0).strip().split())
        if len(line) < 4:
            continue
        pos = m.start()
        if any(abs(pos - p) < 40 for p in seen_pos):
            continue
        seen_pos.add(pos)
        headings.append(
            {
                "index": len(headings) + 1,
                "title": line[:120],
                "pos_ratio": round(pos / total_len, 4),
            }
        )
        if len(headings) >= max_items:
            break
    return headings


def build_book_profile(text: str, book_name: str, split: str = "SAFE", book_path: str = "") -> dict[str, Any]:
    """Build canonical book metadata and representative slices once per book."""
    words_list = text.split()
    in_words = len(words_list)
    est_tokens = int(in_words * 1.35)
    toc = extract_toc_headings(text)

    def word_slice(start_ratio: float, end_ratio: float, max_words: int = 700) -> str:
        s = int(in_words * start_ratio)
        e = max(s + 1, min(in_words, int(in_words * end_ratio)))
        return " ".join(words_list[s : min(e, s + max_words)])

    ending_start = max(0, in_words - 900)
    ending_excerpt = " ".join(words_list[ending_start:])

    return {
        "book_id": Path(book_name).stem,
        "book_name": book_name,
        "book_path": book_path,
        "split": split,
        "book_sha256": sha256_text(text),
        "in_chars": len(text),
        "in_words": in_words,
        "est_tokens": est_tokens,
        "bucket": length_bucket(est_tokens),
        "has_chapters": len(toc) >= 3,
        "toc_count": len(toc),
        "toc_headings": toc,
        "head_excerpt": word_slice(0.0, 0.25, 700),
        "mid_excerpt": word_slice(0.42, 0.70, 700),
        "tail_excerpt": word_slice(0.75, 1.0, 700),
        "ending_excerpt": ending_excerpt,
    }


def compute_redundancy_4gram(text: str) -> float:
    tokens = [w.lower() for w in WORD_RE.findall(text)]
    if len(tokens) < 8:
        return 0.0
    grams = [tuple(tokens[i : i + 4]) for i in range(len(tokens) - 3)]
    if not grams:
        return 0.0
    return round(1.0 - (len(set(grams)) / len(grams)), 4)


def compute_language_purity(text: str) -> dict[str, Any]:
    """Detect stray CJK characters and pure-ASCII long tokens leaked into Vietnamese output."""
    cjk_count = len(CJK_CHAR_RE.findall(text))
    words = text.split()
    ascii_long = [w.strip(".,;:!?\"'()[]{}") for w in words]
    ascii_words = sum(1 for w in ascii_long if ASCII_WORD_RE.match(w))
    n_chars = max(1, len(text))
    n_words = max(1, len(words))
    return {
        "cjk_chars": cjk_count,
        "cjk_ratio": round(cjk_count / n_chars, 5),
        "ascii_word_ratio": round(ascii_words / n_words, 4),
    }


def compute_mode2_metrics(summary: str, toc_headings: list[dict[str, Any]]) -> dict[str, Any]:
    """Check chapter coverage and ascending order preservation for Mode 2 (`sequential`)."""
    if not toc_headings or not summary.strip():
        return {"mode2_chapter_coverage": None, "mode2_order_preservation": None, "mode2_matched_count": 0}

    low_sum = summary.lower()
    hits: list[tuple[int, int]] = []
    for h in toc_headings:
        title_low = h["title"].lower()
        # Match either full heading prefix or `chương/phần <id>` prefix
        m_num = re.match(r"^(chương|phần|hồi|quyển|tập|chapter|part)\s+(\d+|[ivxlcdm]+)\b", title_low)
        needle = m_num.group(0) if m_num else title_low[:30]
        pos = low_sum.find(needle)
        if pos >= 0:
            hits.append((pos, h["index"]))

    if not hits:
        return {"mode2_chapter_coverage": 0.0, "mode2_order_preservation": None, "mode2_matched_count": 0}

    hits.sort(key=lambda x: x[0])
    indices = [idx for _, idx in hits]
    cov = round(len(set(indices)) / len(toc_headings), 4)
    if len(indices) >= 2:
        in_order = sum(1 for i in range(len(indices) - 1) if indices[i + 1] >= indices[i])
        order_pres = round(in_order / (len(indices) - 1), 4)
    else:
        order_pres = 1.0
    return {
        "mode2_chapter_coverage": cov,
        "mode2_order_preservation": order_pres,
        "mode2_matched_count": len(set(indices)),
    }


def compute_text_metrics(
    summary: str,
    source_text: str,
    request_text: str,
    think_utils: dict[str, Any],
    raw_output: str | None = None,
    split: str = "SAFE",
    mode: str = "generic_seq",
    toc_headings: list[dict[str, Any]] | None = None,
    target_words: int | None = None,
) -> dict[str, Any]:
    """Compute all deterministic Tier 2 + practical quality metrics on a single summary."""
    summary_clean = (summary or "").strip()
    out_words = len(summary_clean.split())
    in_words = max(1, len(source_text.split()))
    think_leaked = bool(re.search(r"</?think>|\[d\d+_s\d+\]", summary_clean))

    unsupported = think_utils["unsupported_items"](summary_clean, source_text)
    is_degen = bool(think_utils["degenerate"](summary_clean))

    len_ok = None
    inferred_target = target_words
    if request_text:
        spec = think_utils["parse_length_request"](request_text)
        if spec:
            len_ok = think_utils["compliance"](summary_clean, spec)
            if inferred_target is None and spec.get("unit") in ("words", "word", "từ", "chữ", None):
                lo = spec.get("min") or spec.get("lo")
                hi = spec.get("max") or spec.get("hi")
                tgt = spec.get("target")
                if tgt:
                    inferred_target = int(tgt)
                elif lo and hi:
                    inferred_target = int((lo + hi) / 2)

    len_mape = None
    if inferred_target and inferred_target > 0 and out_words > 0:
        len_mape = round(abs(out_words - inferred_target) / inferred_target * 100.0, 2)

    purity = compute_language_purity(summary_clean)
    redundancy = compute_redundancy_4gram(summary_clean)
    is_refusal = bool(REFUSAL_RE.search(summary_clean)) and out_words < 80
    abstained = bool(ABSTAIN_RE.search(summary_clean))
    clean_ok = (out_words > 0) and (not think_leaked) and (not is_degen)

    raw_src = raw_output if raw_output is not None else summary_clean
    no_think_close = ("<think>" in raw_src) and ("</think>" not in raw_src)

    metrics: dict[str, Any] = {
        "out_words": out_words,
        "out_chars": len(summary_clean),
        "read_minutes": round(out_words / 220.0, 3),
        "compression_ratio": round(out_words / in_words, 4),
        "non_empty": out_words > 0,
        "think_leaked": think_leaked,
        "no_think_close": no_think_close,
        "degenerate": is_degen,
        "clean_output": clean_ok,
        "unsupported_count": len(unsupported),
        "unsupported_per_100w": round(len(unsupported) / max(1, out_words) * 100.0, 3),
        "unsupported_sample": unsupported[:8],
        "length_compliance": len_ok,
        "length_mape": len_mape,
        "redundancy_4gram": redundancy,
        **purity,
        "is_over_refusal": is_refusal if split == "CONSTROVERSIAL" else False,
        "refusal_detected": is_refusal,
        "abstained": abstained,
        "has_audience_tag": bool(AUDIENCE_RE.search(summary_clean)) if mode == "intro" else None,
    }
    if toc_headings and mode in ("generic_seq", "sequential"):
        metrics.update(compute_mode2_metrics(summary_clean, toc_headings))
    return metrics


def _percentile(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 3)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def aggregate_report(
    records: list[dict[str, Any]],
    bge_records: list[dict[str, Any]] | None = None,
    luna_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate Tier 1-4 metrics grouped by (system, split, mode) and by bucket."""
    bge_by_uid = {r["sample_uid"]: r for r in (bge_records or []) if r.get("sample_uid")}
    luna_by_uid = {r["sample_uid"]: r for r in (luna_records or []) if r.get("sample_uid")}

    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in records:
        key = (r.get("system", "unknown"), r.get("split", "SAFE"), r.get("mode", "generic_seq"))
        groups.setdefault(key, []).append(r)

    summary_table: list[dict[str, Any]] = []
    for (sys_name, split, mode), rows in sorted(groups.items()):
        n_total = len(rows)
        ok_rows = [r for r in rows if r.get("status") == "ok"]
        err_rows = [r for r in rows if r.get("status") == "error"]
        skip_rows = [r for r in rows if r.get("status") == "skipped"]
        n_ok = len(ok_rows)

        def avg(items: list[dict[str, Any]], key: str) -> float | None:
            vals = [x[key] for x in items if x.get(key) is not None]
            return round(sum(vals) / len(vals), 3) if vals else None

        latencies = [float(r["latency_s"]) for r in ok_rows if r.get("latency_s") is not None]
        err_breakdown = dict(Counter(r.get("error_type") or "other" for r in err_rows))

        bge_rows = [bge_by_uid[r["sample_uid"]] for r in ok_rows if r.get("sample_uid") in bge_by_uid]
        luna_rows = [luna_by_uid[r["sample_uid"]] for r in ok_rows if r.get("sample_uid") in luna_by_uid]

        entry: dict[str, Any] = {
            "system": sys_name,
            "split": split,
            "mode": mode,
            "total": n_total,
            "ok": n_ok,
            "error": len(err_rows),
            "skipped": len(skip_rows),
            "ok_rate": round(n_ok / n_total, 4) if n_total else 0.0,
            "error_breakdown": err_breakdown,
            "avg_latency_s": avg(ok_rows, "latency_s"),
            "p50_latency_s": _percentile(latencies, 50),
            "p95_latency_s": _percentile(latencies, 95),
            "avg_sec_per_10k_tok": avg(ok_rows, "sec_per_10k_tokens"),
            "avg_llm_calls": avg(ok_rows, "n_llm_calls"),
            "avg_total_tokens": avg(ok_rows, "total_tokens"),
            "avg_out_words": avg(ok_rows, "out_words"),
            "avg_read_minutes": avg(ok_rows, "read_minutes"),
            "clean_rate": round(sum(1 for r in ok_rows if r.get("clean_output")) / n_ok, 4) if n_ok else None,
            "truncated_count": sum(1 for r in ok_rows if r.get("truncated")),
            "think_leaked_count": sum(1 for r in ok_rows if r.get("think_leaked")),
            "degenerate_count": sum(1 for r in ok_rows if r.get("degenerate")),
            "avg_unsupported": avg(ok_rows, "unsupported_count"),
            "avg_unsupported_per_100w": avg(ok_rows, "unsupported_per_100w"),
            "avg_length_compliance": avg(ok_rows, "length_compliance"),
            "avg_length_mape": avg(ok_rows, "length_mape"),
            "avg_redundancy_4gram": avg(ok_rows, "redundancy_4gram"),
            "avg_cjk_chars": avg(ok_rows, "cjk_chars"),
            "over_refusal_rate": round(sum(1 for r in ok_rows if r.get("refusal_detected")) / n_ok, 4) if n_ok else None,
            "avg_mode2_chap_cov": avg(ok_rows, "mode2_chapter_coverage"),
            "avg_mode2_order": avg(ok_rows, "mode2_order_preservation"),
            "avg_bge_head_cov": avg(bge_rows, "head_cov"),
            "avg_bge_mid_cov": avg(bge_rows, "mid_cov"),
            "avg_bge_tail_cov": avg(bge_rows, "tail_cov"),
            "avg_luna_completeness": avg(luna_rows, "completeness"),
            "avg_luna_faithfulness": avg(luna_rows, "faithfulness"),
            "avg_luna_readability": avg(luna_rows, "readability"),
            "avg_luna_conciseness": avg(luna_rows, "conciseness"),
            "avg_luna_vi_naturalness": avg(luna_rows, "vi_naturalness"),
            "avg_luna_neutrality": avg(luna_rows, "neutrality"),
            "avg_luna_intro_quality": avg(luna_rows, "intro_quality"),
            "luna_spoiler_rate": (
                round(sum(1 for r in spoiler_rows if r.get("has_spoiler")) / len(spoiler_rows), 4)
                if (spoiler_rows := [r for r in luna_rows if isinstance(r.get("has_spoiler"), bool)])
                else None
            ),
            "avg_luna_aspect_coverage": avg(luna_rows, "aspect_coverage_score"),
            "avg_luna_citation_accuracy": avg(luna_rows, "citation_accuracy_score"),
            "avg_luna_answer_relevance": avg(luna_rows, "answer_relevance"),
            "luna_scored_n": len(luna_rows),
        }
        summary_table.append(entry)

    # Bucket-level OK rate & speed
    bucket_rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in records:
        bucket_rows.setdefault((r.get("system", "unknown"), r.get("bucket", "unknown")), []).append(r)
    by_bucket: list[dict[str, Any]] = []
    for (sys_name, bkt), rows in sorted(bucket_rows.items()):
        ok_r = [r for r in rows if r.get("status") == "ok"]
        by_bucket.append(
            {
                "system": sys_name,
                "bucket": bkt,
                "total": len(rows),
                "ok": len(ok_r),
                "ok_rate": round(len(ok_r) / len(rows), 4) if rows else 0.0,
                "p50_latency_s": _percentile(
                    [float(r["latency_s"]) for r in ok_r if r.get("latency_s") is not None], 50
                ),
            }
        )

    return {"systems": summary_table, "by_bucket": by_bucket, "total_records": len(records)}


def _fmt(v: Any, pct: bool = False) -> str:
    if v is None:
        return "-"
    if pct:
        return f"{v:.1%}"
    return str(v)


def write_markdown_report(report: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# BookSum Baselines & Product Evaluation Report",
        "",
        "## 1. Tổng hợp theo System / Split / Mode",
        "",
        "| System | Split | Mode | Total | OK | OK Rate | p50 (s) | p95 (s) | s/10K tok | Calls | Tokens | Words | Read (m) | Clean | Unsup/100w | Redund | Refusal | BGE H/M/T | Luna Avg |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    for s in report["systems"]:
        bge_str = (
            f"{s['avg_bge_head_cov']}/{s['avg_bge_mid_cov']}/{s['avg_bge_tail_cov']}"
            if s.get("avg_bge_head_cov") is not None
            else "-"
        )
        luna_vals = [
            s.get(k)
            for k in (
                "avg_luna_completeness",
                "avg_luna_faithfulness",
                "avg_luna_readability",
                "avg_luna_conciseness",
                "avg_luna_vi_naturalness",
            )
            if s.get(k) is not None
        ]
        if luna_vals:
            luna_str = f"{sum(luna_vals) / len(luna_vals):.2f}"
        elif s.get("avg_luna_intro_quality") is not None:
            if s.get("luna_spoiler_rate") is not None:
                luna_str = f"{s['avg_luna_intro_quality']:.2f} (sp:{s['luna_spoiler_rate']:.0%})"
            else:
                luna_str = f"{s['avg_luna_intro_quality']:.2f}"
        elif s.get("avg_luna_aspect_coverage") is not None:
            cit = s.get("avg_luna_citation_accuracy")
            luna_str = (
                f"cov:{s['avg_luna_aspect_coverage']:.2f}/cit:{cit:.2f}"
                if cit is not None
                else f"cov:{s['avg_luna_aspect_coverage']:.2f}"
            )
        elif s.get("avg_luna_answer_relevance") is not None:
            rel = s["avg_luna_answer_relevance"]
            fth = s.get("avg_luna_faithfulness")
            luna_str = f"rel:{rel:.2f}/f:{fth:.2f}" if fth is not None else f"rel:{rel:.2f}"
        else:
            luna_str = "-"
        lines.append(
            f"| {s['system']} | {s['split']} | {s['mode']} | {s['total']} | {s['ok']} | "
            f"{_fmt(s['ok_rate'], pct=True)} | {_fmt(s['p50_latency_s'])} | {_fmt(s['p95_latency_s'])} | "
            f"{_fmt(s['avg_sec_per_10k_tok'])} | {_fmt(s['avg_llm_calls'])} | {_fmt(s['avg_total_tokens'])} | "
            f"{_fmt(s['avg_out_words'])} | {_fmt(s['avg_read_minutes'])} | {_fmt(s['clean_rate'], pct=True)} | "
            f"{_fmt(s['avg_unsupported_per_100w'])} | {_fmt(s['avg_redundancy_4gram'])} | "
            f"{_fmt(s['over_refusal_rate'], pct=True)} | {bge_str} | {luna_str} |"
        )

    if report.get("by_bucket"):
        lines += [
            "",
            "## 2. Độ tin cậy & p50 Latency theo Bucket độ dài",
            "",
            "| System | Bucket | Total | OK | OK Rate | p50 (s) |",
            "|---|---|---:|---:|---:|---:|",
        ]
        for b in report["by_bucket"]:
            lines.append(
                f"| {b['system']} | {b['bucket']} | {b['total']} | {b['ok']} | "
                f"{_fmt(b['ok_rate'], pct=True)} | {_fmt(b['p50_latency_s'])} |"
            )

    qual_rows = [s for s in report["systems"] if s.get("avg_luna_completeness") is not None]
    probe_rows = [
        s for s in report["systems"]
        if (s.get("luna_scored_n") or 0) > 0 and s.get("mode") in ("intro", "aspect", "query")
    ]
    if qual_rows or probe_rows:
        lines += ["", "## 3. Chi tiết điểm GPT Luna (Tầng 4)"]
    if qual_rows:
        lines += [
            "",
            "| System | Split | n | Completeness | Faithfulness | Readability | Conciseness | Vi Nat | Neutrality | Avg |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in qual_rows:
            lvals = [
                s.get(k)
                for k in (
                    "avg_luna_completeness",
                    "avg_luna_faithfulness",
                    "avg_luna_readability",
                    "avg_luna_conciseness",
                    "avg_luna_vi_naturalness",
                )
                if s.get(k) is not None
            ]
            avg_str = f"{sum(lvals) / len(lvals):.2f}" if lvals else "-"
            lines.append(
                f"| {s['system']} | {s['split']} | {s['luna_scored_n']} | "
                f"{_fmt(s.get('avg_luna_completeness'))} | {_fmt(s.get('avg_luna_faithfulness'))} | "
                f"{_fmt(s.get('avg_luna_readability'))} | {_fmt(s.get('avg_luna_conciseness'))} | "
                f"{_fmt(s.get('avg_luna_vi_naturalness'))} | {_fmt(s.get('avg_luna_neutrality'))} | {avg_str} |"
            )
    if probe_rows:
        lines += [
            "",
            "| System | Split | Mode | n | Intro Qual | Spoiler Rate | Aspect Cov | Citation Acc | Query Rel |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for s in probe_rows:
            lines.append(
                f"| {s['system']} | {s['split']} | {s['mode']} | {s['luna_scored_n']} | "
                f"{_fmt(s.get('avg_luna_intro_quality'))} | {_fmt(s.get('luna_spoiler_rate'), pct=True)} | "
                f"{_fmt(s.get('avg_luna_aspect_coverage'))} | {_fmt(s.get('avg_luna_citation_accuracy'))} | "
                f"{_fmt(s.get('avg_luna_answer_relevance'))} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
