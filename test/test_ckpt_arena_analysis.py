"""Offline tests cho benchmarks/ckpt_arena (analyze_ckpt_arena, build_perf_subset, make_repeat_bundle)."""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ARENA = Path(__file__).resolve().parents[1] / "benchmarks" / "ckpt_arena"
if str(ARENA) not in sys.path:
    sys.path.insert(0, str(ARENA))

import analyze_ckpt_arena as A  # noqa: E402
import build_perf_subset as P  # noqa: E402
import make_repeat_bundle as R  # noqa: E402

MODELS = {"summ-8b": 4.2, "summ-4b": 3.9, "summ-1.7b": 3.0, "summ-0.6b": 2.0}
LAT = {"summ-8b": 40.0, "summ-4b": 20.0, "summ-1.7b": 8.0, "summ-0.6b": 5.0}


def _synth(tmp: Path, n_books: int = 30, fail_model: str | None = None):
    """Dựng results/luna/traces giả lập cho 4 hệ thống."""
    rng = random.Random(0)
    results, luna = [], []
    (tmp / "artifacts" / "traces").mkdir(parents=True, exist_ok=True)
    for model, base in MODELS.items():
        for i in range(n_books):
            for mode in ("sequential", "intro"):
                uid = f"{model}-{i}-{mode}"
                status = "error" if (model == fail_model and i < 3) else "ok"
                results.append({
                    "sample_uid": uid, "system": f"booksum_v3:{model}", "split": "SAFE" if i % 5 else "CONSTROVERSIAL",
                    "mode": mode, "book_id": f"b{i}", "probe_id": "", "bucket": "4K-16K", "status": status,
                    "latency_s": LAT[model] * (1 + 0.1 * rng.random()), "clean_output": True, "n_llm_calls": 5,
                    "prompt_tokens": 1000, "completion_tokens": 500, "genre": "fiction",
                })
                sc = max(1, min(5, round(base + rng.uniform(-0.4, 0.4))))
                luna.append({"sample_uid": uid, "task_id": f"{mode}-{i}", "rank": 5 - round(base), "ranking_total": 4,
                             "faithfulness": sc, "completeness": sc, "intro_quality": sc, "readability": sc,
                             "conciseness": sc, "vi_naturalness": sc, "genre_fidelity": sc, "has_spoiler": 0})
                trace = {"raw_output": "<think>a b c</think> out", "call_logs": [
                    {"stage": "mode4_rel_1", "truncated": True, "latency_s": 1.0, "completion_tokens": 100},
                    {"stage": "mode2_l3_synthesis", "truncated": False, "latency_s": 2.0, "completion_tokens": 200}]}
                (tmp / "artifacts" / "traces" / f"{uid}.json").write_text(json.dumps(trace), encoding="utf-8")
    return results, luna


def test_holm_monotone_and_bounded():
    adj = A.holm([0.01, 0.04, 0.03])
    assert adj[0] == pytest.approx(0.03) and adj[2] == pytest.approx(0.06) and adj[1] == pytest.approx(0.06)
    assert all(0 <= x <= 1 for x in adj)


def test_bootstrap_and_labels():
    d = A.bootstrap_diff([4.0] * 30, [3.0] * 30)
    assert d["mean_diff"] == pytest.approx(1.0) and d["ci_low"] > 0
    assert A.label_pair(d, 0.3, 0.001) == "A > B"
    same = A.bootstrap_diff([3.0, 3.1, 2.9, 3.0] * 10, [3.0, 3.0, 3.0, 3.1] * 10)
    assert A.label_pair(same, 0.3, 0.9) == "A ≈ B"
    assert A.label_pair(None, 0.3) == "chưa kết luận"
    wide = A.bootstrap_diff([1, 5, 1, 5, 3, 3], [3, 3, 3, 3, 3, 4])
    assert A.label_pair(wide, 0.3, 0.9) == "chưa kết luận"


def test_pareto_front_drops_dominated():
    pts = {"a": (4.0, 10.0), "b": (3.0, 20.0), "c": (4.5, 30.0), "d": (2.0, 5.0)}
    assert A.pareto_front(pts) == {"a", "c", "d"}  # b bị a trội cả hai trục


def test_latency_tier():
    assert A.latency_tier(5).startswith("Tương tác")
    assert A.latency_tier(30).startswith("Gần realtime")
    assert A.latency_tier(120).startswith("Batch")
    assert A.latency_tier(None) == "chưa đo"


def test_bradley_terry_orders_models():
    wins = {("a", "b"): 20, ("b", "a"): 5, ("b", "c"): 18, ("c", "b"): 4, ("a", "c"): 25, ("c", "a"): 1}
    bt = A.bradley_terry(wins, ["a", "b", "c"])
    assert bt["a"] > bt["b"] > bt["c"]
    assert sum(bt.values()) == pytest.approx(0.0, abs=1e-6)


def test_failed_samples_count_as_failure(tmp_path):
    results, luna = _synth(tmp_path, fail_model="summ-4b")
    samples = A.build_samples(results, luna, [], tmp_path / "artifacts" / "traces")
    s4 = samples["booksum_v3:summ-4b"]
    assert s4[("b0", "sequential", "")]["ok"] is False
    assert A.score_or_fail(s4[("b0", "sequential", "")], "luna", 1.0) == 1.0
    stats = A.analyze(samples)
    assert stats["reliability"]["summ-4b"]["sequential"]["ok_rate"] == pytest.approx(27 / 30)
    # mẫu lỗi kéo điểm xuống so với trường hợp không lỗi
    assert stats["quality"]["summ-4b"]["sequential"]["n"] == 30


def test_truncation_only_counts_final_stage(tmp_path):
    results, luna = _synth(tmp_path)
    samples = A.build_samples(results, luna, [], tmp_path / "artifacts" / "traces")
    s = next(iter(samples["booksum_v3:summ-8b"].values()))
    assert s["truncated"] is False  # stage mode4_rel_1 chạm length nhưng không phải đầu ra cuối
    assert s["trunc_call_frac"] == pytest.approx(0.5)
    assert s["think_tokens"] == 3


def test_paired_comparison_and_suitability(tmp_path):
    results, luna = _synth(tmp_path)
    samples = A.build_samples(results, luna, [], tmp_path / "artifacts" / "traces")
    stats = A.analyze(samples)
    assert stats["models"] == sorted(MODELS)
    seq = [r for r in stats["pairs"] if r["mode"] == "sequential" and r["metric"] == "luna_primary"]
    assert len(seq) == 6  # C(4,2) cặp
    big = next(r for r in seq if r["a"] == "summ-0.6b" and r["b"] == "summ-8b")
    assert big["diff"]["mean_diff"] < -1.0 and big["label"] == "A < B"
    suit = stats["suitability"]["sequential"]
    assert suit["summ-8b"]["level"] == "✅ Phù hợp"
    assert suit["summ-4b"]["level"] == "✅ Phù hợp"  # 4.2 - 3.9 <= δ
    assert suit["summ-0.6b"]["level"] == "🟡 Có đánh đổi"
    # nguồn độ trễ = quality khi chưa có perf
    assert stats["latency"]["source"] == "quality"
    assert "summ-0.6b" in stats["pareto"]["sequential"]["front"]  # nhanh nhất luôn trên biên


def test_floor_failure_marks_not_recommended(tmp_path):
    results, luna = _synth(tmp_path, fail_model="summ-4b")
    for r in results:
        if r["system"].endswith("summ-4b"):
            r["status"] = "error" if r["book_id"] in {"b0", "b1", "b2", "b3", "b4", "b6"} else "ok"
    stats = A.analyze(A.build_samples(results, luna, [], tmp_path / "artifacts" / "traces"))
    assert stats["suitability"]["sequential"]["summ-4b"]["level"] == "❌ Không khuyến nghị"


def test_perf_loading_and_stats(tmp_path):
    for model, lat in (("summ-8b", 10.0), ("summ-4b", 5.0)):
        for conc in (1, 8):
            for rep in (1, 2):
                d = tmp_path / "perf" / model / f"c{conc}_r{rep}"
                d.mkdir(parents=True)
                rows = [{"system": f"booksum_v3:{model}", "status": "ok", "book_id": f"b{i}", "mode": "sequential",
                         "probe_id": "", "latency_s": lat + rep + i} for i in range(5)]
                (d / "results.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    ps = A.perf_stats(A.load_perf(tmp_path / "perf"))
    e = ps["summ-8b"][8]["sequential"]
    assert e["n"] == 5 and e["p50"] == pytest.approx(10.0 + 1.5 + 2)  # trung vị 2 vòng, trung vị 5 cuốn
    assert e["cv_rounds"] is not None and e["cv_rounds"] < 0.1


def test_perf_ignores_archived_interrupted_blocks(tmp_path):
    model_dir = tmp_path / 'summ-8b'
    valid = model_dir / 'c8_r1'
    interrupted = model_dir / 'c8_r1.interrupted.123'
    valid.mkdir(parents=True)
    interrupted.mkdir()
    record = {'status': 'ok', 'book_id': 'b', 'mode': 'sequential', 'latency_s': 10}
    (valid / 'results.jsonl').write_text(json.dumps(record) + '\n')
    record['latency_s'] = 999
    (interrupted / 'results.jsonl').write_text(json.dumps(record) + '\n')
    perf = A.load_perf(tmp_path)
    assert perf['summ-8b'][8][('b', 'sequential', '')] == [10]


def test_parse_vllm_log(tmp_path):
    p = tmp_path / "summ-8b.log"
    p.write_text("INFO Model loading took 15.26 GiB and 12 seconds\nINFO Available KV cache memory: 62.5 GiB\n"
                 "INFO GPU KV cache size: 1,234,567 tokens\n", encoding="utf-8")
    v = A.parse_vllm_log(p)
    assert v == {"weights_gib": 15.26, "kv_gib": 62.5, "kv_tokens": 1234567.0}


def test_make_labels_collision():
    assert A.make_labels(["booksum_v3:summ-8b", "booksum_v3:summ-4b"]) == {"booksum_v3:summ-8b": "summ-8b", "booksum_v3:summ-4b": "summ-4b"}
    lab = A.make_labels(["booksum_v3:summ-8b", "other:summ-8b"])
    assert lab["other:summ-8b"] == "other:summ-8b"


def test_full_report_has_all_sections(tmp_path):
    results, luna = _synth(tmp_path)
    (tmp_path / "results.jsonl").write_text("\n".join(json.dumps(r) for r in results), encoding="utf-8")
    (tmp_path / "luna_scores.jsonl").write_text("\n".join(json.dumps(r) for r in luna), encoding="utf-8")
    stats = A.run(tmp_path)
    report = (tmp_path / "arena_report" / "ckpt_arena_report.md").read_text(encoding="utf-8")
    for n in range(1, 12):
        assert f"\n## {n}. " in report or report.startswith(f"## {n}. "), f"thiếu mục {n}"
    assert (tmp_path / "arena_report" / "arena_stats.json").exists()
    assert stats["bradley_terry"]
    assert all(m in report for m in MODELS)


def test_perf_subset_builder_coverage():
    books = []
    for bk in P.BUCKETS:
        for i in range(8):
            books.append({"book_id": f"{bk}-{i}", "bucket": bk, "split": "SAFE" if i < 6 else "CONSTROVERSIAL", "est_tokens": 100 + i,
                          "roles": ["mode1_intro", "mode4_query"] if i % 2 == 0 else ["mode2_sequential"],
                          "queries": [{"id": "q1", "query_type": "targeted", "answerable": True},
                                      {"id": "q2", "query_type": "unanswerable", "answerable": False}] if i % 2 == 0 else []})
    sub, warm = P.build({"seed": 42, "books": books}, 2, 2, 42)
    assert sub["total_books"] == 10
    assert sub["split_counts"] == {"SAFE": 8, "CONSTROVERSIAL": 2}
    assert all(sub["bucket_counts"][b] == 2 for b in P.BUCKETS)
    assert all(len(b["queries"]) <= 1 for b in sub["books"])
    assert warm["books"][0]["book_id"] not in {b["book_id"] for b in sub["books"]}
    sub2, _ = P.build({"seed": 42, "books": books}, 2, 2, 42)
    assert [b["book_id"] for b in sub["books"]] == [b["book_id"] for b in sub2["books"]]  # xác định theo seed


def test_repeat_bundle_shuffles_and_samples(tmp_path):
    bundle = tmp_path / "judge_bundle"
    bundle.mkdir()
    tasks = [{"task_id": f"t{i}", "task_type": "multi_cand_quality", "book_id": "b",
              "candidates": [{"label": l, "sample_uid": f"{i}{l}", "system": f"s{l}", "summary": "x"} for l in "ABCD"]} for i in range(20)]
    tasks.append({"task_id": "p", "task_type": "mode_query_probe", "book_id": "b"})
    (bundle / "judge_tasks.jsonl").write_text("\n".join(json.dumps(t) for t in tasks), encoding="utf-8")
    (bundle / "books_evidence.jsonl").write_text("{}", encoding="utf-8")
    n = R.build(bundle, tmp_path / "rep", 0.25, 7)
    assert n == 5
    out = R.load_jsonl(tmp_path / "rep" / "judge_bundle" / "judge_tasks.jsonl")
    assert all(t["task_id"].endswith("__rep") and t["task_type"] == "multi_cand_quality" for t in out)
    assert all(sorted(c["label"] for c in t["candidates"]) == list("ABCD") for t in out)
