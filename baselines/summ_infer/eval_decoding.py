"""So sánh cách suy diễn trên một tập có bản tóm tắt gold: base | lt (bám độ dài đích) | mbr | mbr+lt.

Thư mục:  python eval_decoding.py --config models.json --docs <thư mục .txt> --ref_dir <thư mục gold cùng tên file> \
              --modes base,lt --out eval_out/book
jsonl:    python eval_decoding.py --config models.json --jsonl test.jsonl --doc_field input --ref_field output \
              --style sapo --length none --modes base,mbr --out eval_out/vietnews --limit 500

Độ dài yêu cầu: --length gold (mặc định) -> "khoảng N từ" với N = số âm tiết của bản gold (như tập Book);
--length none -> không yêu cầu độ dài (vd Vietnews kiểu sapo).
Chỉ số mỗi chế độ: len_dev = trung bình |số âm tiết bản tóm tắt - số âm tiết gold| (chỉ số length control),
within = % bản lệch <= --tol âm tiết, R1/R2/RL = ROUGE F1 trên âm tiết (chữ thường, bỏ dấu câu) để so nhanh;
điểm chính thức: chạy calculate_rouge5.py trên <out>/<mode>/ (mỗi file một bản tóm tắt, cùng tên với gold).
"""
import argparse
import json
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summ_agent.service import SummService  # noqa: E402

MODES = {"base": {}, "lt": {"length_target": True}, "mbr": {"mbr": True},
         "mbr+lt": {"mbr": True, "length_target": True}, "lt+trim": {"length_target": {"trim": True}}}


def toks(s: str) -> list[str]:
    return re.findall(r"\w+", (s or "").lower())


def rouge_n(h, r, n):
    def grams(t):
        out = {}
        for g in zip(*[t[i:] for i in range(n)]):
            out[g] = out.get(g, 0) + 1
        return out
    a, b = grams(h), grams(r)
    ov = sum(min(v, b.get(k, 0)) for k, v in a.items())
    if not ov:
        return 0.0
    p, q = ov / sum(a.values()), ov / sum(b.values())
    return 2 * p * q / (p + q)


def rouge_l(h, r):
    if not h or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for x in h:
        cur = [0]
        for j, y in enumerate(r):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.0
    p, q = lcs / len(h), lcs / len(r)
    return 2 * p * q / (p + q)


def n_syl(s: str) -> int:
    return sum(1 for w in (s or "").split() if re.search(r"\w", w))


def load(a):
    items = []
    if a.jsonl:
        for i, line in enumerate(open(a.jsonl, encoding="utf-8")):
            if not line.strip():
                continue
            r = json.loads(line)
            doc, ref = r[a.doc_field], r[a.ref_field]
            doc = "\n\n".join(doc) if isinstance(doc, list) else doc
            ref = " ".join(ref) if isinstance(ref, list) else ref
            items.append((str(r.get("id", i)), doc, ref))
    else:
        for f in sorted(Path(a.docs).glob("*.txt")):
            rp = Path(a.ref_dir) / f.name
            if rp.exists():
                lines = [x.strip() for x in rp.read_text(encoding="utf-8").splitlines() if x.strip()]
                items.append((f.stem, f.read_text(encoding="utf-8"), lines[0] if a.ref_first_line else " ".join(lines)))
    return items[: a.limit] if a.limit else items


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="models.json")
    ap.add_argument("--size", default=None, help="tên model trong models.json (mặc định: default)")
    ap.add_argument("--docs")
    ap.add_argument("--ref_dir")
    ap.add_argument("--ref_first_line", action="store_true")
    ap.add_argument("--jsonl")
    ap.add_argument("--doc_field", default="input")
    ap.add_argument("--ref_field", default="output")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--style", default=None, help="văn phong cố định (vd sapo, huong_dan); bỏ trống = model tự chọn")
    ap.add_argument("--length", choices=["gold", "none"], default="gold")
    ap.add_argument("--modes", default="base,lt")
    ap.add_argument("--mbr_n", type=int, default=8)
    ap.add_argument("--tol", type=int, default=59, help="ngưỡng lệch âm tiết để tính % within")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--out", default="eval_out")
    a = ap.parse_args()

    items = load(a)
    assert items, "không có văn bản nào (kiểm tra --docs/--ref_dir hoặc --jsonl)"
    sv = SummService(a.config)
    out = Path(a.out)
    table = {}
    for mode in a.modes.split(","):
        opts = dict(MODES[mode])
        if "mbr" in opts:
            opts["mbr"] = {"n": a.mbr_n}
        mdir = out / mode
        mdir.mkdir(parents=True, exist_ok=True)

        def one(it):
            did, doc, ref = it
            kw = dict(opts, style=a.style)
            if a.length == "gold":
                kw["request"] = f"tóm tắt khoảng {n_syl(ref)} từ"
            t0 = time.time()
            try:
                r = sv.summarize([doc], size=a.size, **kw)
                err = None
            except Exception as e:  # noqa: BLE001
                r, err = {"summary": ""}, f"{type(e).__name__}: {e}"[:200]
            return {"id": did, "summary": r.get("summary", ""), "ref": ref, "latency": time.time() - t0, "error": err,
                    "length_target": r.get("length_target"), "mbr": r.get("mbr")}

        print(f"=== {mode}: {len(items)} văn bản", flush=True)
        with ThreadPoolExecutor(a.concurrency) as ex:
            rows = list(ex.map(one, items))
        with open(out / f"{mode}.jsonl", "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                (mdir / f"{r['id']}.txt").write_text(r["summary"], encoding="utf-8")
        ok = [r for r in rows if not r["error"]]
        devs = [abs(n_syl(r["summary"]) - n_syl(r["ref"])) for r in ok]
        signed = [n_syl(r["summary"]) - n_syl(r["ref"]) for r in ok]
        table[mode] = {"n": len(ok), "errors": len(rows) - len(ok),
                       "len_dev": statistics.mean(devs) if devs else 0, "len_dev_median": statistics.median(devs) if devs else 0,
                       "signed": statistics.mean(signed) if signed else 0,
                       "within": sum(d <= a.tol for d in devs) / max(1, len(devs)),
                       "R1": 100 * statistics.mean(rouge_n(toks(r["summary"]), toks(r["ref"]), 1) for r in ok) if ok else 0,
                       "R2": 100 * statistics.mean(rouge_n(toks(r["summary"]), toks(r["ref"]), 2) for r in ok) if ok else 0,
                       "RL": 100 * statistics.mean(rouge_l(toks(r["summary"]), toks(r["ref"])) for r in ok) if ok else 0,
                       "latency": statistics.mean(r["latency"] for r in ok) if ok else 0}
        print(f"   {json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in table[mode].items()}, ensure_ascii=False)}")
    (out / "summary.json").write_text(json.dumps(table, indent=2, ensure_ascii=False))
    print(f"\n{'chế độ':<10}{'n':>6}{'len_dev':>9}{'trung vị':>9}{'lệch TB±':>9}{'within':>8}{'R1':>7}{'R2':>7}{'RL':>7}{'giây/vb':>9}")
    for m, t in table.items():
        print(f"{m:<10}{t['n']:>6}{t['len_dev']:>9.1f}{t['len_dev_median']:>9.1f}{t['signed']:>+9.1f}{t['within']:>8.0%}"
              f"{t['R1']:>7.2f}{t['R2']:>7.2f}{t['RL']:>7.2f}{t['latency']:>9.1f}")
    print(f"\nlen_dev = |âm tiết bản tóm tắt - âm tiết gold| trung bình (chỉ tiêu < 59); lệch TB± > 0 = dài hơn gold.\n"
          f"R1/R2/RL ở đây tính nhanh trên âm tiết; điểm chính thức: chạy calculate_rouge5.py trên {out}/<chế độ>/")


if __name__ == "__main__":
    main()
