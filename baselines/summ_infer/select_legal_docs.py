"""Chọn một tập văn bản pháp luật ĐA DẠNG, sạch, không trùng từ kho rất lớn (nhiều thư mục parquet / json / jsonl)
để sinh dữ liệu teacher bằng gen_legal_data.py. Đọc kiểu luồng (không nạp cả kho vào RAM), chạy song song theo file.

Bước 1 - xem cấu trúc (tên trường, mẫu đầu, tỉ lệ văn bản có "Điều" ở đầu dòng):
  python3 scripts/select_legal_docs.py --src /path/parquet_dir:vn_text /path/json_dir:content --inspect

Bước 2 - chọn N văn bản (vd kho vbpl.vn dạng parquet + kho json):
  python3 scripts/select_legal_docs.py --src /path/vbpl_parquet:markdown:item_id /path/json_dir:content \
      --type_field legal_type --group_fields scope --keep_fields title legal_type doc_number issue_date \
      --n 12000 --out data/legal_selected.jsonl
  -> data/legal_selected.jsonl (id, text, loai, n_syl, n_dieu, is_amend, src, + --keep_fields)
     data/legal_selected.report.json

--src: <thư mục hoặc file>:<trường nội dung>[:<trường id>] (id mặc định "id"). Thư mục: đọc mọi *.parquet, *.json,
  *.jsonl bên trong (đệ quy). File .json: mảng JSON hoặc mỗi dòng một JSON.
Lọc: có ít nhất --min_articles Điều, độ dài [--min_syl, --max_syl] âm tiết, bỏ trùng nội dung giữa mọi nguồn.
Văn bản mất xuống dòng (cả văn bản một dòng): tự chèn xuống dòng trước "Chương / Mục / Điều N." để tách được cấu trúc.
Chọn đa dạng: chia nhóm theo (loại văn bản, nhóm độ dài, sửa đổi hay không), phân bổ N theo count^--alpha (0.5: nhóm lớn
vẫn nhiều hơn nhưng nhóm nhỏ không bị lấn át), trong nhóm lấy ngẫu nhiên cố định theo nội dung (chạy lại ra cùng tập).
--exclude: file/thư mục văn bản cần tránh (vd tập đánh giá pháp luật) - bỏ văn bản trùng nội dung.
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from summ_agent.legal import DOC_TYPES  # noqa: E402

_DIEU_LINE = re.compile(r"^\s*Điều\s+\d+[a-zđ]?\s*[.:]", re.M)
_UP = "A-ZĐÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ"
_DIEU_INLINE = re.compile(rf"[ \t]+(?=(?:Điều\s+\d+[a-zđ]?\s*[.:]\s*[-–—]?\s*[{_UP}]|Chương\s+[IVXLC]+\b|"
                          rf"Mục\s+\d+\.?\s+[{_UP}]))")
# văn bản mất hết xuống dòng (vd vbpl.vn: markdownify gộp cả văn bản vào một ô bảng): chèn lại ranh giới phần đầu,
# căn cứ, khoản, điểm
_HEAD_BREAKS = re.compile(rf"[ \t]+(?=(?:Số\s*[:：]|Căn cứ\b|Chiểu\b|Xét đề nghị|Theo đề nghị|Nơi nhận\s*:|"
                          rf"(?:QUYẾT ĐỊNH|NGHỊ ĐỊNH|QUYẾT NGHỊ|NGHỊ QUYẾT|CHỈ THỊ|THÔNG TƯ|LỆNH)\s*:))")
_KHOAN_INLINE = re.compile(rf"(?:(?<=[.;:])[ \t]+(?=\d{{1,2}}\s*\.\s+[{_UP}])|(?<=[^\W\d_])[ \t]+(?=1\s*\.\s+[{_UP}]))")
_DIEM_INLINE = re.compile(rf"(?<=[.;:])[ \t]+(?=[a-zđ]\s*\)\s+\S)")
_AMEND = re.compile(r"sửa đổi,?\s*bổ sung|sửa đổi một số|bổ sung một số|bãi bỏ một số", re.I)
_TAG = re.compile(r"<[^>]{1,200}>")
LEN_BUCKETS = [(0, 1500, "ngắn"), (1500, 4500, "vừa"), (4500, 12000, "dài"), (12000, 10 ** 9, "rất dài")]


def parse_src(s):
    parts = s.split(":")
    return parts[0], (parts[1] if len(parts) > 1 and parts[1] else "content"), (parts[2] if len(parts) > 2 else "id")


def list_files(path):
    p = Path(path)
    if p.is_file():
        return [p]
    return sorted(f for f in p.rglob("*") if f.suffix in (".parquet", ".json", ".jsonl"))


def iter_rows(f: Path, columns=None):
    """(số thứ tự dòng, dict) - đọc luồng."""
    if f.suffix == ".parquet":
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(f)
        cols = [c for c in (columns or []) if c in pf.schema_arrow.names] or None
        i = 0
        for b in pf.iter_batches(batch_size=1000, columns=cols):
            for r in b.to_pylist():
                yield i, r
                i += 1
        return
    with open(f, encoding="utf-8", errors="ignore") as fh:
        head = fh.read(1)
        while head and head.isspace():
            head = fh.read(1)
        fh.seek(0)
        if head == "[":
            d = json.load(fh)
            for i, r in enumerate(d):
                if isinstance(r, dict):
                    yield i, r
            return
        for i, line in enumerate(fh):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(r, dict):
                    yield i, r


def strip_markdown(text):
    """Markdown (vd trường `markdown` do parser sinh) -> văn bản thường, để "Điều N." đứng đầu dòng như văn bản gốc."""
    if not re.search(r"^[ \t]*#{1,6}\s|\*\*|__|^[ \t]*\||\]\(", text, re.M):
        return text
    text = re.sub(r"^[ \t]*#{1,6}[ \t]*Page[ \t]+\d+[ \t]*$", "", text, flags=re.M)  # "## Page N" của PDF
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                  # ảnh
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)              # liên kết -> chữ
    text = re.sub(r"^[ \t]*#{1,6}[ \t]*", "", text, flags=re.M)              # tiêu đề
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)                    # đậm
    text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)\*(?![\w*])", r"\1", text)  # nghiêng
    text = re.sub(r"^[ \t]*\|?[ \t]*:?-{3,}.*$", "", text, flags=re.M)       # dòng kẻ bảng
    text = re.sub(r"^[ \t]*\|(.*?)\|?[ \t]*$", lambda m: "  ".join(c.strip() for c in m.group(1).split("|") if c.strip()),
                  text, flags=re.M)                                     # ô bảng -> một dòng
    text = re.sub(r"^[ \t]*(?:-{3,}|\*{3,})[ \t]*$", "", text, flags=re.M)   # đường kẻ ngang
    text = re.sub(r"^[ \t]*>[ \t]?", "", text, flags=re.M)                    # trích dẫn
    return text


def restore_dense(text, title=None):
    """Văn bản dồn một dòng: chèn xuống dòng trước Số / căn cứ / 'QUYẾT ĐỊNH:' / Chương / Mục / Điều / khoản / điểm; đưa
    tên loại văn bản + trích yếu (lấy từ metadata --title_field nếu khớp) về 2 dòng riêng như văn bản gốc."""
    text = _HEAD_BREAKS.sub("\n", text)
    text = _DIEU_INLINE.sub("\n", text)
    m1 = _DIEU_LINE.search(text)
    head_end = m1.start() if m1 else min(len(text), 2000)
    head, body = text[:head_end], text[head_end:]
    body = _DIEM_INLINE.sub("\n", _KHOAN_INLINE.sub("\n", body))
    up = head.upper()
    for t in DOC_TYPES:  # tên loại VIẾT HOA đứng riêng trong phần đầu (không phải 'QUYẾT ĐỊNH:' đã tách)
        m = re.search(rf"(?<![^\W\d_]){t}(?![^\W\d_]|\s*:)", head)
        if m:
            tail = head[m.end():]
            k = tail.lower().find(title.strip().lower()[:60]) if title and len(title.strip()) >= 8 else -1
            if k >= 0:  # LOẠI \n trích yếu \n phần còn lại (vd 'BỘ TRƯỞNG BỘ LAO ĐỘNG')
                tt = tail[k:k + len(title.strip())]
                head = (head[:m.start()].rstrip() + "\n" + t + "\n" + tt.strip() + "\n"
                        + (tail[:k] + tail[k + len(tt):]).strip() + "\n")
            else:
                head = head[:m.start()].rstrip() + "\n" + t + "\n" + tail.strip() + "\n"
            break
    return head + body


def clean(text, title=None):
    text = unicodedata.normalize("NFC", str(text or ""))
    if "<" in text and _TAG.search(text):
        text = re.sub(r"<\s*(br|/p|/div|/tr|/li|/h\d)\s*/?>", "\n", text, flags=re.I)
        text = _TAG.sub(" ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    text = strip_markdown(text)
    fixed = False
    text = text.replace("ƣ", "ư").replace("Ƣ", "Ư")  # lỗi phông PDF hay gặp
    # biến thể cũ của "Điều N." -> dạng chuẩn để bộ tách nhận: "ĐIỀU 1.", "Điều thứ 1:", "Điều thứ nhất:"
    text = re.sub(r"\bĐIỀU\s+(\d+)", r"Điều \1", text)
    text = re.sub(r"\b(?:Điều|ĐIỀU)\s+thứ\s+(\d+)", r"Điều \1", text, flags=re.I)
    text = re.sub(r"\b(?:Điều|ĐIỀU)\s+thứ\s+(nhất|hai|ba|tư|bốn|năm|sáu|bảy|tám|chín|mười)\b(?=\s*[.:\-–])",
                  lambda m: "Điều " + str(_ORD[m.group(1).lower()]), text, flags=re.I)
    text = re.sub(r"\./\.[ \t]+(?=\S)", "./.\n", text)
    text = re.sub(r"\b(Điều)[ \t]*\n+[ \t]*(\d+[a-zđ]?\s*[.:])", r"\1 \2", text)  # "Điều\n1." -> "Điều 1."  # chữ ký / nơi nhận dính sau "./." -> dòng riêng
    if len(_DIEU_LINE.findall(text)) < 2 and _DIEU_INLINE.search(text):  # mất xuống dòng
        text = restore_dense(text, title)
        fixed = True
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text).strip()
    return text, fixed


def features(text):
    head = text[:1500].upper()
    loai = next((t for t in DOC_TYPES if re.search(rf"(?:^|\n)\s*{t}\b", head)), "KHÁC")
    if loai == "KHÁC":  # mất xuống dòng: tìm tên loại VIẾT HOA trong phần đầu văn bản gốc
        loai = next((t for t in DOC_TYPES if re.search(rf"(?<![^\W\d_]){t}(?![^\W\d_])", text[:800])), "KHÁC")
    n = len(text.split())
    b = next(name for lo, hi, name in LEN_BUCKETS if lo <= n < hi)
    m = _DIEU_LINE.search(text)
    amend = bool(_AMEND.search(text[: m.start() if m else 1500]))
    return loai, n, b, len(_DIEU_LINE.findall(text)), amend


_ORD = {"nhất": 1, "hai": 2, "ba": 3, "tư": 4, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9, "mười": 10}
_VI_CHARS = set("ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ")


def is_vietnamese(text):
    """Bỏ bản dịch tiếng Anh / văn bản rác: tỉ lệ chữ có dấu tiếng Việt trong 3000 ký tự đầu."""
    t = [c for c in text[:3000].lower() if c.isalpha()]
    return len(t) > 50 and sum(c in _VI_CHARS for c in t) / len(t) > 0.08


def content_hash(text):
    return hashlib.md5(" ".join(text.lower().split()).encode()).hexdigest()


def scan_file(args):
    """Bước 1 cho một file: trả các ứng viên (khoá ngẫu nhiên, nhóm, vị trí, hash) + thống kê. Không giữ văn bản."""
    f, field, id_field, a = args
    out, st = [], Counter()
    tf, gfs = a.get("type_field"), a.get("group_fields") or []
    ttf = a.get("title_field")
    for i, r in iter_rows(Path(f), [field, id_field, ttf] + ([tf] if tf else []) + gfs):
        st["đọc"] += 1
        raw = r.get(field)
        if not raw:
            st["không có trường nội dung"] += 1
            continue
        text, fixed = clean(raw, r.get(ttf))
        st["chèn lại xuống dòng"] += fixed
        loai, n, b, nd, amend = features(text)
        if tf and r.get(tf):  # loại văn bản lấy từ metadata (vd legal_type) thay vì đoán từ phần đầu
            loai = str(r[tf]).strip().upper()
        if loai in a["skip_types"]:
            st[f"bỏ loại {loai}"] += 1
            continue
        if not is_vietnamese(text):
            st["không phải tiếng Việt"] += 1
            continue
        if n < a["min_syl"]:
            st["quá ngắn"] += 1
            continue
        if n > a["max_syl"]:
            st["quá dài"] += 1
            continue
        if nd < a["min_articles"]:
            st[f"ít hơn {a['min_articles']} Điều"] += 1
            continue
        if a["types"] and loai not in a["types"]:
            st["loại không chọn"] += 1
            continue
        h = content_hash(text)
        extra = tuple(str(r.get(g) or "-") for g in gfs if g != tf)
        out.append((h, (loai, b, amend) + extra, (f, i), n))
    return f, out, st


def collect_exclude(paths, field):
    hs = set()
    for p in paths:
        pp = Path(p)
        if pp.is_dir() and not list_files(pp):
            for f in pp.rglob("*.txt"):
                hs.add(content_hash(clean(f.read_text(encoding="utf-8", errors="ignore"))[0]))
            continue
        for f in list_files(p):
            for _, r in iter_rows(f, [field]):
                if r.get(field):
                    hs.add(content_hash(clean(r[field])[0]))
    return hs


def allocate(counts: dict, n: int, alpha: float) -> dict:
    """Chia n theo count^alpha, không vượt số có sẵn (rót nước)."""
    alloc, left, rest = {}, n, dict(counts)
    while rest and left > 0:
        w = {k: c ** alpha for k, c in rest.items()}
        tot = sum(w.values())
        give = {k: left * w[k] / tot for k in rest}
        full = [k for k in rest if give[k] >= rest[k]]
        if not full:
            fl = {k: int(give[k]) for k in rest}
            rem = left - sum(fl.values())
            for k in sorted(rest, key=lambda k: give[k] - fl[k], reverse=True)[:rem]:
                fl[k] += 1
            alloc.update(fl)
            break
        for k in full:
            alloc[k] = rest.pop(k)
            left -= alloc[k]
    return alloc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True, help="<thư mục|file>:<trường nội dung>[:<trường id>]")
    ap.add_argument("--inspect", action="store_true", help="chỉ in cấu trúc + thống kê nhanh trên vài file")
    ap.add_argument("--n", type=int, default=12000, help="số văn bản cần chọn")
    ap.add_argument("--out", default="data/legal_selected.jsonl")
    ap.add_argument("--keep_fields", nargs="*", default=[], help="trường giữ lại (vd tình trạng hiệu lực, ngày ban hành)")
    ap.add_argument("--min_articles", type=int, default=2)
    ap.add_argument("--min_syl", type=int, default=300)
    ap.add_argument("--max_syl", type=int, default=30000, help="dài hơn -> bỏ (gen_legal_data chia phần văn bản > 4500)")
    ap.add_argument("--types", nargs="*", default=[], help="chỉ lấy các loại này (vd 'NGHỊ ĐỊNH' 'THÔNG TƯ'); rỗng = mọi loại")
    ap.add_argument("--type_field", default=None, help="trường loại văn bản có sẵn (vd doc_type) để chia nhóm")
    ap.add_argument("--title_field", default="title", help="trường trích yếu (nếu có) để dựng lại phần đầu văn bản")
    ap.add_argument("--group_fields", nargs="*", default=[], help="trường metadata thêm vào nhóm chọn (vd scope)")
    ap.add_argument("--skip_types", nargs="*", default=["Bản dịch văn bản", "Công văn"],
                    help="bỏ các loại này (so theo tên VIẾT HOA của --type_field hoặc loại đoán được)")
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--exclude_field", default="content")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    srcs = [parse_src(s) for s in a.src]
    files = [(str(f), fld, idf) for p, fld, idf in srcs for f in list_files(p)]
    print(f"{len(files)} file từ {len(srcs)} nguồn: " +
          ", ".join(f"{p} ({sum(1 for f in files if f[0].startswith(str(Path(p))))} file, trường {fld})"
                    for p, fld, _ in srcs), flush=True)

    if a.inspect:
        for p, fld, idf in srcs:
            fs = list_files(p)
            if not fs:
                print(f"\n== {p}: không có file .parquet/.json/.jsonl")
                continue
            print(f"\n== {p} (vd {fs[0].name})")
            st, ex, ex_clean = Counter(), None, None
            for f in fs[:3]:
                for i, r in iter_rows(f):
                    if ex is None:
                        ex = r
                        print("   các trường:", {k: type(v).__name__ for k, v in r.items()})
                        for k, v in r.items():
                            if k != fld:
                                print(f"     {k}: {str(v)[:100]!r}")
                    t = r.get(fld)
                    st["dòng"] += 1
                    if not t:
                        st["thiếu trường nội dung"] += 1
                        continue
                    raw = str(t)
                    st["có Điều đầu dòng (gốc)"] += len(_DIEU_LINE.findall(raw)) >= 2
                    text, fixed = clean(raw, r.get(a.title_field))
                    loai, n, b, nd, amend = features(text)
                    st["chèn lại xuống dòng"] += fixed
                    st[f"đủ >= {a.min_articles} Điều sau xử lý"] += nd >= a.min_articles
                    if nd < a.min_articles:
                        st[f"thiếu Điều - loại {loai}"] += 1
                    st["có khoản '1.' đầu dòng"] += bool(re.search(r"^\d{1,2}\s*\.\s", text, re.M))
                    if ex_clean is None and nd >= a.min_articles:
                        ex_clean = text
                    st[f"loại {loai}"] += 1
                    st[f"độ dài {b}"] += 1
                    if st["dòng"] >= 2000:
                        break
                if st["dòng"] >= 2000:
                    break
            if ex is not None and ex.get(fld):
                print(f"   {fld} (800 ký tự đầu):\n" + "\n".join("     | " + l for l in str(ex[fld])[:800].splitlines()))
            if ex_clean:
                print("   SAU XỬ LÝ (văn bản đầu tiên đủ Điều, 1200 ký tự):\n" +
                      "\n".join("     > " + l for l in ex_clean[:1200].splitlines()))
            print("   thống kê trên", st["dòng"], "dòng đầu:", json.dumps(dict(st.most_common()), ensure_ascii=False))
        return

    t0 = time.time()
    excl = collect_exclude(a.exclude, a.exclude_field) if a.exclude else set()
    if excl:
        print(f"tránh {len(excl)} văn bản của --exclude")
    cfg = {"type_field": a.type_field, "title_field": a.title_field, "group_fields": a.group_fields,
           "skip_types": {x.strip().upper() for x in a.skip_types}, "min_syl": a.min_syl, "max_syl": a.max_syl, "min_articles": a.min_articles, "types": {x.strip().upper() for x in a.types}}
    seen, groups, stats = set(), defaultdict(list), Counter()
    with ProcessPoolExecutor(a.workers) as ex:
        for k, (f, cand, st) in enumerate(ex.map(scan_file, [(f, fld, idf, cfg) for f, fld, idf in files]), 1):
            stats.update(st)
            for h, g, loc, n in cand:
                if h in excl:
                    stats["trùng --exclude"] += 1
                    continue
                if h in seen:
                    stats["trùng nội dung"] += 1
                    continue
                seen.add(h)
                groups[g].append((int(hashlib.md5(f"{a.seed}-{h}".encode()).hexdigest()[:12], 16), loc))
            if k % 20 == 0 or k == len(files):
                print(f"  {k}/{len(files)} file | đọc {stats['đọc']} | hợp lệ {len(seen)} | "
                      f"{time.time() - t0:.0f}s", flush=True)

    counts = {g: len(v) for g, v in groups.items()}
    alloc = allocate(counts, min(a.n, sum(counts.values())), a.alpha)
    chosen = {}
    for g, k in alloc.items():
        for key, loc in sorted(groups[g])[:k]:
            chosen[loc] = g
    print(f"chọn {len(chosen)} / {sum(counts.values())} văn bản hợp lệ; đọc lại để ghi...", flush=True)

    by_file = defaultdict(set)
    for (f, i) in chosen:
        by_file[f].add(i)
    fmeta = {f: (fld, idf) for f, fld, idf in files}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    nw = 0
    with open(out, "w", encoding="utf-8") as fo:
        for f, idx in sorted(by_file.items()):
            fld, idf = fmeta[f]
            for i, r in iter_rows(Path(f), [fld, idf, a.title_field] + a.keep_fields):
                if i not in idx:
                    continue
                text, _ = clean(r[fld], r.get(a.title_field))
                loai, n, b, nd, amend = features(text)
                loai = chosen[(f, i)][0]
                rec = {"id": f"{Path(f).stem}:{r.get(idf, i)}", "text": text, "loai": loai, "n_syl": n, "n_dieu": nd,
                       "is_amend": amend, "src": f}
                for k in a.keep_fields:
                    if k in r:
                        rec[k] = r[k] if isinstance(r[k], (str, int, float, bool)) or r[k] is None else str(r[k])
                fo.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                nw += 1
    table = sorted(((" | ".join([g[0], g[1], "sửa đổi" if g[2] else "thường"] + list(g[3:])), counts[g], alloc.get(g, 0))
                    for g in counts), key=lambda x: -x[1])
    rep = {"nguồn": a.src, "thống kê đọc": dict(stats.most_common()), "hợp lệ (sau bỏ trùng)": sum(counts.values()),
           "chọn": nw, "theo nhóm (có sẵn, chọn)": {k: [c, s] for k, c, s in table},
           "theo loại (chọn)": dict(Counter(chosen[l][0] for l in chosen).most_common(40)),
           "theo độ dài (chọn)": dict(Counter(chosen[l][1] for l in chosen).most_common()),
           "thời gian (s)": round(time.time() - t0)}
    rp = out.with_suffix(".report.json")
    rp.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(json.dumps({k: rep[k] for k in ("thống kê đọc", "hợp lệ (sau bỏ trùng)", "chọn", "theo loại (chọn)",
                                          "theo độ dài (chọn)")}, ensure_ascii=False, indent=1))
    print(f"-> {out} ({nw} văn bản); báo cáo {rp}")


if __name__ == "__main__":
    main()
