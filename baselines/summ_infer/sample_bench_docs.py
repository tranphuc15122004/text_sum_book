"""Lấy mẫu văn bản đo tốc độ (bench_spec.sh) từ một file JSONL lớn (vd bản án 1.7 GB, mỗi dòng một văn bản)
hoặc một thư mục / file parquet / json (vd vbpl-vn, trường markdown):
đọc tuần tự một lượt (không nạp cả file vào RAM), làm sạch, lấy ngẫu nhiên đều N văn bản cho MỖI nhóm độ dài,
ghi ra thư mục .txt dùng thẳng làm DOCS.

    python3 sample_bench_docs.py --src banan.jsonl --field content --out bench_docs/banan --n 30 \
        --buckets "ngan:0-800,vua:800-2500,dai:2500-6000"

    python3 sample_bench_docs.py --src <thư mục vbpl-vn> --field markdown --title_field title --out bench_docs/vbpl

Nên dùng cùng --buckets với bộ đã đo (book) để so được từng nhóm. Làm sạch (--no_clean để tắt): bỏ khoảng trắng
thừa, bỏ dòng chỉ có số trang, nối dòng bị ngắt giữa câu (dòng sau bắt đầu bằng chữ thường), gộp dòng trống.
Trường markdown (--clean legal, tự bật khi --field markdown): bỏ định dạng markdown, khôi phục văn bản bị dồn một dòng
(Số, căn cứ, Chương / Điều / khoản / điểm) như select_legal_docs.py của summ_agent_rl; bỏ văn bản không phải tiếng Việt.
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def clean(t: str) -> str:
    lines = []
    for ln in t.replace("\r", "").split("\n"):
        ln = re.sub(r"[ \t ]+", " ", ln).strip()
        if re.fullmatch(r"\d{1,3}", ln):  # số trang
            continue
        if ln and lines and lines[-1] and (ln[0].islower() or ln[0] in ",;)") and not re.search(r"[.:;!?]$", lines[-1]):
            lines[-1] += " " + ln  # dòng bị ngắt giữa câu
        else:
            lines.append(ln)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--field", default="content")
    ap.add_argument("--id_field", default="_id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=30, help="số văn bản mỗi nhóm")
    ap.add_argument("--buckets", default="ngan:0-800,vua:800-2500,dai:2500-6000")
    ap.add_argument("--no_clean", action="store_true")
    ap.add_argument("--clean", default="auto", choices=["auto", "plain", "legal"],
                    help="auto: legal nếu --field markdown, ngược lại plain")
    ap.add_argument("--title_field", default="title", help="trích yếu (legal: giúp khôi phục phần đầu văn bản)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    bks = []
    for b in a.buckets.split(","):
        name, rng = b.split(":")
        lo, hi = map(int, rng.split("-"))
        bks.append((name, lo, hi))
    rnd = random.Random(a.seed)
    res = {b[0]: [] for b in bks}   # reservoir mỗi nhóm
    seen = {b[0]: 0 for b in bks}
    n_all = n_bad = n_out = 0
    mode = a.clean if a.clean != "auto" else ("legal" if a.field == "markdown" else "plain")
    if mode == "legal":
        from select_legal_docs import clean as legal_clean, is_vietnamese  # noqa: E402
    from select_legal_docs import iter_rows, list_files  # noqa: E402
    n_skip = 0
    for f in list_files(a.src):
        for _, r in iter_rows(f, columns=[a.field, a.id_field, a.title_field]):
            n_all += 1
            t = r.get(a.field) or ""
            if not str(t).strip():
                continue
            if a.no_clean:
                pass
            elif mode == "legal":
                t, _ = legal_clean(t, r.get(a.title_field))
                t = re.sub(r"\b(Điều)[ \t]*\n+[ \t]*(\d+[a-zđ]?\s*[.:])", r"\1 \2", t)  # "Điều\n1." -> "Điều 1."
                if not is_vietnamese(t):
                    n_skip += 1
                    continue
            else:
                t = clean(t)
            n = len(t.split())
            for name, lo, hi in bks:
                if lo <= n < hi:
                    seen[name] += 1
                    k = seen[name]
                    item = (str(r.get(a.id_field) or f"{f.stem}_{n_all}"), t)
                    if len(res[name]) < a.n:
                        res[name].append(item)
                    elif rnd.random() < a.n / k:
                        res[name][rnd.randrange(a.n)] = item
                    break
            else:
                n_out += 1
            if n_all % 100000 == 0:
                print(f"  đọc {n_all} | " + ", ".join(f"{k}={v}" for k, v in seen.items()) + f", ngoài nhóm={n_out}", flush=True)
    if n_skip:
        print(f"  bỏ {n_skip} văn bản không phải tiếng Việt")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, items in res.items():
        for i, t in items:
            (out / f"{name}_{re.sub(r'[^A-Za-z0-9_-]', '_', i)[:40]}.txt").write_text(t + "\n", encoding="utf-8")
    print(f"xong: {n_all} văn bản, {n_out} nằm ngoài mọi nhóm độ dài -> {out}")
    for name, lo, hi in bks:
        ln = [len(t.split()) for _, t in res[name]]
        print(f"  {name} [{lo}, {hi}): có {seen[name]} văn bản, lấy {len(ln)}" + (f", trung bình {sum(ln) / len(ln):.0f} âm tiết" if ln else ""))


if __name__ == "__main__":
    main()
