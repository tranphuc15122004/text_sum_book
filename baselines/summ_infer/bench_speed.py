"""Đo tốc độ suy diễn của MỘT server vLLM (có/không speculative decoding) trên cùng bộ văn bản, rồi so sánh.

1) Đo (mỗi cấu hình serve một lần, cùng --docs/--n/--concurrency/--buckets):
   python bench_speed.py --server http://localhost:8199 --model bench --docs <thư mục .txt | file .jsonl> \
       --n 30 --buckets "ngan:0-800,vua:800-2500,dai:2500-6000" --concurrency 1,8,32 --tag base --out bench_out
   --buckets chia văn bản theo độ dài (số âm tiết = số từ tách bằng khoảng trắng), lấy --n văn bản MỖI nhóm và đo
   riêng từng nhóm (tốc độ + tỉ lệ đoán đúng của speculative phụ thuộc độ dài đầu vào). Bỏ --buckets -> một nhóm "all".
   (lặp lại với server bật SPEC, --tag ngram / --tag draft06 ...)
2) So sánh:  python bench_speed.py --compare bench_out [--baseline base]

Chỉ số (mỗi mức concurrency):
  wall_s        thời gian chạy hết n văn bản            docs_per_min   số văn bản / phút
  out_tok_s     tổng token sinh / wall_s (throughput)    lat_p50/p90    độ trễ mỗi yêu cầu (giây)
  tok_s_req     token sinh / độ trễ, trung bình theo yêu cầu (tốc độ một người dùng cảm nhận)
  accept_len    số token nhận được mỗi bước của model lớn = 1 + accepted/drafts (chỉ khi bật speculative)
  accept_rate   accepted / draft_tokens (tỉ lệ token đoán đúng)
So với baseline: speedup = wall_s(base) / wall_s(cấu hình); same_out = % tóm tắt trùng hệt bản base (temperature 0);
r2_vs_base = ROUGE-2 (âm tiết) giữa tóm tắt của cấu hình và của base — gần 100 nghĩa là chất lượng không đổi.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summ_agent.client import SummClient  # noqa: E402


def load_docs(src: str, field: str, limit: int = 200000):
    p = Path(src)
    if p.is_dir():
        return [(f.stem, f.read_text(encoding="utf-8")) for f in sorted(p.rglob("*.txt"))[:limit]]
    docs = []
    with open(p, encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if not line.strip():
                continue
            r = json.loads(line)
            t = r.get(field) or r.get("document") or r.get("content") or r.get("text")
            if isinstance(t, list):
                t = "\n\n".join(t)
            if t:
                docs.append((str(r.get("id", i)), t))
            if len(docs) >= limit:
                break
    return docs


def parse_buckets(spec: str):
    """'ngan:0-800,vua:800-2500' -> [('ngan', 0, 800), ...]; rỗng -> [('all', 0, inf)]."""
    if not spec:
        return [("all", 0, float("inf"))]
    out = []
    for part in spec.split(","):
        name, rng = part.split(":")
        lo, hi = rng.split("-")
        out.append((name.strip(), int(lo), int(hi) if hi else float("inf")))
    return out


def select_docs(docs, buckets, n):
    """Mỗi nhóm lấy n văn bản đầu tiên (theo thứ tự tên/dòng, cố định giữa các cấu hình) có độ dài trong [lo, hi)."""
    sel = {b[0]: [] for b in buckets}
    for did, t in docs:
        w = len(t.split())
        for name, lo, hi in buckets:
            if lo <= w < hi and len(sel[name]) < n:
                sel[name].append((did, t))
                break
    return sel


SPEC_KEYS = {"vllm:spec_decode_num_drafts_total": "drafts",
             "vllm:spec_decode_num_draft_tokens_total": "draft_tokens",
             "vllm:spec_decode_num_accepted_tokens_total": "accepted"}


def spec_metrics(server: str) -> dict:
    """Cộng dồn các bộ đếm speculative decoding từ /metrics (Prometheus) của vLLM; {} nếu không có."""
    base = server.rstrip("/").removesuffix("/v1")
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
            text = r.read().decode()
    except Exception:
        return {}
    out = {}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        name = line.split("{")[0].split(" ")[0]
        if name in SPEC_KEYS:
            try:
                out[SPEC_KEYS[name]] = out.get(SPEC_KEYS[name], 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                pass
    return out


def run_level(cli, docs, conc, request, max_tokens):
    def one(item):
        did, text = item
        t0 = time.perf_counter()
        try:
            r = cli.summarize([text], request=request, temperature=0.0, max_tokens=max_tokens)
            err = None
        except Exception as e:  # noqa: BLE001
            r, err = {}, f"{type(e).__name__}: {e}"[:200]
        dt = time.perf_counter() - t0
        ntok = (r.get("usage") or {}).get("completion_tokens") or 0
        return {"id": did, "latency": dt, "tokens": ntok, "summary": r.get("summary", ""), "error": err,
                "truncated": r.get("truncated", False)}

    t0 = time.perf_counter()
    with ThreadPoolExecutor(conc) as ex:
        rows = list(ex.map(one, docs))
    return time.perf_counter() - t0, rows


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0.0


def bench(a):
    buckets = parse_buckets(a.buckets)
    sel = select_docs(load_docs(a.docs, a.field), buckets, a.n)
    for name, lo, hi in buckets:
        k = len(sel[name])
        print(f"  nhóm {name} [{lo}, {hi}) âm tiết: {k} văn bản" + ("" if k >= a.n else f"  (thiếu, cần {a.n})"))
    sel = {k: v for k, v in sel.items() if v}
    assert sel, f"không có văn bản nào trong các nhóm độ dài từ {a.docs}"
    cli = SummClient(a.server, a.model, timeout=a.timeout)
    print(f"[{a.tag}] concurrency {a.concurrency}; khởi động nóng...", flush=True)
    for _, t in next(iter(sel.values()))[:2]:  # warmup: CUDA graph, cache prefix
        cli.summarize([t], request=a.request, max_tokens=a.max_tokens)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"tag": a.tag, "server": a.server, "buckets": a.buckets, "runs": {}}
    for bname, docs in sel.items():
        words = [len(t.split()) for _, t in docs]
        print(f"  -- nhóm {bname}: {len(docs)} văn bản, trung bình {statistics.mean(words):.0f} âm tiết", flush=True)
        for c in [int(x) for x in a.concurrency.split(",")]:
            m0 = spec_metrics(a.server)
            wall, rows = run_level(cli, docs, c, a.request, a.max_tokens)
            m1 = spec_metrics(a.server)
            ok = [r for r in rows if not r["error"]]
            tok = sum(r["tokens"] for r in ok)
            lat = [r["latency"] for r in ok]
            lv = {"bucket": bname, "conc": c, "n": len(docs), "words_mean": statistics.mean(words),
                  "wall_s": wall, "docs_per_min": 60 * len(ok) / wall, "out_tok_s": tok / wall,
                  "lat_p50": pct(lat, .5), "lat_p90": pct(lat, .9),
                  "tok_s_req": statistics.mean(r["tokens"] / r["latency"] for r in ok) if ok else 0.0,
                  "tokens_mean": tok / max(1, len(ok)), "errors": len(rows) - len(ok),
                  "truncated": sum(r["truncated"] for r in ok)}
            d = {k: m1.get(k, 0) - m0.get(k, 0) for k in SPEC_KEYS.values()}
            if d["drafts"] > 0:
                lv["accept_len"] = 1 + d["accepted"] / d["drafts"]
                lv["accept_rate"] = d["accepted"] / max(1, d["draft_tokens"])
            key = f"{bname}|{c}"
            res["runs"][key] = lv
            with open(out_dir / f"{a.tag}_{bname}_c{c}.jsonl", "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
            extra = f" accept_len={lv['accept_len']:.2f} rate={lv['accept_rate']:.0%}" if "accept_len" in lv else ""
            errs = [r["error"] for r in rows if r["error"]]
            print(f"     c={c:>3}: {wall:7.1f}s  {lv['docs_per_min']:6.1f} vb/phút  {lv['out_tok_s']:7.0f} tok/s  "
                  f"p50={lv['lat_p50']:.1f}s p90={lv['lat_p90']:.1f}s  {lv['tok_s_req']:.0f} tok/s/yêu cầu"
                  f"{extra}  lỗi={lv['errors']}" + (f" (vd: {errs[0][:80]})" if errs else ""), flush=True)
    (out_dir / f"{a.tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[{a.tag}] đã lưu {out_dir / (a.tag + '.json')}")


def rouge2(a: str, b: str) -> float:
    def bg(s):
        w = s.lower().split()
        out = {}
        for x in zip(w, w[1:]):
            out[x] = out.get(x, 0) + 1
        return out
    x, y = bg(a), bg(b)
    if not x or not y:
        return 1.0 if a.strip() == b.strip() else 0.0
    ov = sum(min(v, y.get(k, 0)) for k, v in x.items())
    p, r = ov / sum(x.values()), ov / sum(y.values())
    return 0.0 if ov == 0 else 2 * p * r / (p + r)


def compare(a):
    d = Path(a.compare)
    runs = {}
    for f in sorted(d.glob("*.json")):
        r = json.loads(f.read_text())
        if "runs" in r:
            r["tag"] = f.stem  # tên file quyết định (đổi tên file kết quả = đổi tên cấu hình)
            runs[f.stem] = r
    assert a.baseline in runs, f"thiếu kết quả baseline '{a.baseline}' trong {d} (có: {list(runs)})"
    base = runs[a.baseline]
    for t, r in runs.items():
        if r.get("buckets") != base.get("buckets"):
            print(f"[cảnh báo] {t} đo với --buckets khác baseline ({r.get('buckets')!r} vs {base.get('buckets')!r})")

    def outs(tag, b, c):
        f = d / f"{tag}_{b}_c{c}.jsonl"
        return {r["id"]: r["summary"] for r in map(json.loads, f.open(encoding="utf-8"))} if f.exists() else {}

    hdr = (f"{'cấu hình':<20}{'nhóm':>8}{'âm tiết':>8}{'conc':>5}{'wall_s':>8}{'vb/phút':>8}{'tok/s':>7}{'p50_s':>7}"
           f"{'tok/s/yc':>9}{'accept':>7}{'speedup':>8}{'p50 nhanh':>10}{'same':>6}{'r2_base':>8}")
    print(hdr)
    print("-" * len(hdr))
    best = {}
    for key, b in base["runs"].items():
        bname, c = b["bucket"], b["conc"]
        bo = outs(a.baseline, bname, c)
        for tag in [a.baseline] + [t for t in runs if t != a.baseline]:
            lv = runs[tag]["runs"].get(key)
            if not lv:
                continue
            o = outs(tag, bname, c)
            ids = [i for i in bo if i in o and bo[i] and o[i]]
            same = sum(o[i] == bo[i] for i in ids) / max(1, len(ids))
            r2 = statistics.mean(rouge2(o[i], bo[i]) for i in ids) if ids else 0.0
            acc = f"{lv['accept_len']:.2f}" if "accept_len" in lv else "-"
            sp = b["wall_s"] / lv["wall_s"]
            if tag != a.baseline and sp > best.get(key, ("", 1.0))[1]:
                best[key] = (tag, sp)
            print(f"{tag[:20]:<20}{bname:>8}{lv['words_mean']:>8.0f}{c:>5}{lv['wall_s']:>8.1f}{lv['docs_per_min']:>8.1f}"
                  f"{lv['out_tok_s']:>7.0f}{lv['lat_p50']:>7.1f}{lv['tok_s_req']:>9.0f}{acc:>7}"
                  f"{sp:>7.2f}x{b['lat_p50'] / max(1e-9, lv['lat_p50']):>9.2f}x{same:>6.0%}{100 * r2:>8.1f}")
        print()
    print("Cấu hình nhanh nhất theo từng (nhóm độ dài, concurrency):")
    for key in base["runs"]:
        bname, c = key.split("|")
        t, sp = best.get(key, ("base (không cấu hình nào nhanh hơn)", 1.0))
        print(f"  {bname:>8} c={c:>3}: {t}  ({sp:.2f}x)")
    print("\nspeedup = wall_s(base)/wall_s(cấu hình), > 1 là nhanh hơn; 'p50 nhanh' = theo độ trễ trung vị mỗi yêu cầu.\n"
          "same thấp nhưng r2_base ~95-100 vẫn bình thường (sai khác số học bf16 ở batch khác nhau); "
          "r2_base < 80 = cấu hình có vấn đề, kiểm tra tokenizer/draft.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server")
    ap.add_argument("--model", default="bench")
    ap.add_argument("--docs", help="thư mục .txt hoặc file .jsonl (trường --field)")
    ap.add_argument("--field", default="document")
    ap.add_argument("--n", type=int, default=30, help="số văn bản MỖI nhóm độ dài")
    ap.add_argument("--buckets", default="", help='nhóm độ dài theo âm tiết, vd "ngan:0-800,vua:800-2500,dai:2500-6000"')
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--request", default="", help="yêu cầu tóm tắt cố định cho mọi văn bản, vd 'tóm tắt khoảng 150 từ'")
    ap.add_argument("--max_tokens", type=int, default=3072)
    ap.add_argument("--timeout", type=float, default=1200)
    ap.add_argument("--tag", default="base")
    ap.add_argument("--out", default="bench_out")
    ap.add_argument("--compare", help="thư mục kết quả để in bảng so sánh")
    ap.add_argument("--baseline", default="base")
    a = ap.parse_args()
    if a.compare:
        compare(a)
    else:
        assert a.server and a.docs, "cần --server và --docs"
        bench(a)


if __name__ == "__main__":
    main()
