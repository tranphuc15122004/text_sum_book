"""Gộp kết quả bench_spec.sh của NHIỀU bộ dữ liệu (mỗi bộ một thư mục OUT) thành một bảng: mỗi cấu hình x bộ dữ liệu
x nhóm độ dài -> số token chấp nhận và hệ số tăng tốc so với base CÙNG thư mục.

    python3 bench_summary.py book=bench_out/8b banan=bench_out/8b_banan [--metric p50|wall] [--csv tong_hop.csv]

Hệ số in dạng min-max qua các mức concurrency. Chỉ so trong cùng thư mục (base của bộ nào thì chia cho bộ đó).
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load(d):
    runs = {}
    for f in sorted(Path(d).glob("*.json")):
        r = json.loads(f.read_text())
        if "runs" in r:
            runs[f.stem] = r["runs"]
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="+", help="nhãn=thư_mục_OUT")
    ap.add_argument("--metric", default="p50", choices=["p50", "wall"])
    ap.add_argument("--baseline", default="base")
    ap.add_argument("--csv")
    a = ap.parse_args()
    rows = []
    buckets = []
    for s in a.sets:
        label, d = s.split("=", 1)
        runs = load(d)
        if a.baseline not in runs:
            print(f"[bỏ qua] {d}: chưa có {a.baseline}.json")
            continue
        base = runs[a.baseline]
        for tag, rr in runs.items():
            if tag == a.baseline:
                continue
            agg = defaultdict(lambda: {"sp": [], "acc": [], "syl": 0, "n": 0})
            for key, lv in rr.items():
                b = base.get(key)
                if not b:
                    continue
                bk = lv["bucket"]
                if bk not in buckets:
                    buckets.append(bk)
                sp = b["lat_p50"] / max(1e-9, lv["lat_p50"]) if a.metric == "p50" else b["wall_s"] / lv["wall_s"]
                agg[bk]["sp"].append(sp)
                if "accept_len" in lv:
                    agg[bk]["acc"].append(lv["accept_len"])
                agg[bk]["syl"] = lv.get("words_mean", 0)
            for bk, v in agg.items():
                rows.append({"cấu hình": tag, "bộ": label, "nhóm": bk, "âm tiết TB": round(v["syl"]),
                             "accept": round(sum(v["acc"]) / len(v["acc"]), 2) if v["acc"] else "",
                             "tăng tốc min": round(min(v["sp"]), 2), "tăng tốc max": round(max(v["sp"]), 2)})
    order = [s.split("=", 1)[0] for s in a.sets]
    rows.sort(key=lambda r: (r["cấu hình"], order.index(r["bộ"]), buckets.index(r["nhóm"])))
    print(f"Tăng tốc theo {'độ trễ trung vị (p50)' if a.metric == 'p50' else 'tổng thời gian (wall)'} so với base cùng bộ, "
          "min-max qua các mức concurrency\n")
    print(f"{'cấu hình':<24}{'bộ':<10}{'nhóm':<8}{'âm tiết':>8}{'accept':>8}{'tăng tốc':>14}")
    print("-" * 72)
    last = None
    for r in rows:
        if last and r["cấu hình"] != last:
            print()
        last = r["cấu hình"]
        sp = f"{r['tăng tốc min']:.2f}-{r['tăng tốc max']:.2f}x"
        print(f"{r['cấu hình'][:23]:<24}{r['bộ'][:9]:<10}{r['nhóm']:<8}{r['âm tiết TB']:>8}{str(r['accept']):>8}{sp:>14}")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n-> {a.csv}")


if __name__ == "__main__":
    main()
