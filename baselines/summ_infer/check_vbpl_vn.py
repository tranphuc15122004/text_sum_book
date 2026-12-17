#!/usr/bin/env python3
"""Kiểm thử các công cụ văn bản pháp luật trên thư mục vbpl-vn (bản sao tmquan/vbpl-vn: các file *.parquet, toàn văn ở
cột `markdown`). Không cần GPU, không cần mạng; chỉ cần pyarrow.

  python check_vbpl_vn.py --data /workspace/storage-shared/nlp/users/dungdx4/data/vbpl-vn --out reports/vbpl_check
  python check_vbpl_vn.py --data ... --frac 0.02 --limit 3000 --per_type 400        # lấy mẫu rải đều theo loại văn bản
  python check_vbpl_vn.py --data ... --types "Nghị định" "Thông tư" "Luật"           # chỉ vài loại

Bốn phần:
  1. dữ liệu      số dòng, markdown rỗng, trùng nội dung (text_hash), char_len lệch, phân bố loại / nguồn thân văn bản;
  2. tách cấu trúc legal.parse_legal (tự bỏ ký hiệu Markdown **, ##, \\.) so với regex "Điều N" trên markdown thô
                  (cách cũ, để thấy chuẩn hoá giúp bao nhiêu): tỉ lệ nhận được Điều
                  (so với số dòng "Điều N" đếm thô), Điều đánh số liên tục, khoản; loại văn bản / số hiệu / ngày ban hành
                  tách được có khớp cột legal_type / so_hieu / ngay_ban_hanh không;
  3. báo nhầm     legal_facts trên câu "tóm tắt" CHÉP NGUYÊN VĂN từng khoản (kèm "(khoản k Điều n)"): đúng ra không có lỗi
                  nào; mọi lỗi báo ra là báo nhầm, ghi ví dụ để sửa luật;
  4. độ bắt lỗi   legal_facts.perturb sửa từng câu đó (số liệu, đơn vị, ranh giới, nghĩa vụ, bỏ ngoại lệ): tỉ lệ bị bắt
                  (bất kỳ lỗi nào trên câu đó) và tỉ lệ bắt đúng loại.
Đầu ra trong --out: report.json, report.md (bảng tóm tắt), fp_examples.jsonl (báo nhầm), missed_examples.jsonl (sửa mà
không bắt), parse_examples.jsonl (văn bản có "Điều" mà không tách được).
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from summ_agent import legal as L  # noqa: E402
from summ_agent.legal import parse_legal  # noqa: E402
from summ_agent.legal_facts import check_legal_facts, perturb  # noqa: E402

COLS = ["doc_name", "item_id", "title", "doc_type", "legal_type", "so_hieu", "ngay_ban_hanh", "year",
        "co_quan_ban_hanh", "markdown", "char_len", "text_hash", "body_source", "scope"]
RAW_DIEU = re.compile(r"^[\s#>*_\\-]*Điều\s+\d+[a-zđ]?\s*[.:]", re.M)
EXPECT = {"so_lieu": {"so_lieu", "don_vi"}, "don_vi": {"don_vi", "so_lieu"}, "ranh_gioi": {"ranh_gioi"},
          "nghia_vu": {"nghia_vu"}, "mat_ngoai_le": {"mat_ngoai_le"}}


def nfc(s):
    return unicodedata.normalize("NFC", s or "")


def md_plain(md: str) -> str:
    return L.strip_markdown(md)


def norm_code(s):
    s = nfc(s).upper().replace(" ", "").replace("Đ", "D")
    return re.sub(r"[^0-9A-Z/\-]", "", s)


def parse_date(s):
    m = re.match(r"(\d{4})-(\d{2})-(\d{2})", s or "")
    return (int(m.group(3)), int(m.group(2)), int(m.group(1))) if m else None


def iter_rows(data: Path, cols_wanted, frac, seed, types, limit, per_type, full_scan=False):
    import pyarrow.parquet as pq
    files = sorted(data.rglob("*.parquet")) if data.is_dir() else [data]
    if not files:
        sys.exit(f"không thấy file .parquet trong {data}")
    rng = random.Random(seed)
    per = Counter()
    n = 0
    schema_cols = None
    for f in files:
        pf = pq.ParquetFile(f)
        names = pf.schema_arrow.names
        if schema_cols is None:
            schema_cols = names
            yield ("__schema__", {"columns": names, "files": [str(x) for x in files]})
        cols = [c for c in cols_wanted if c in names]
        for batch in pf.iter_batches(batch_size=512, columns=cols):
            for r in batch.to_pylist():
                yield ("__all__", r)
                if n >= limit:
                    if not full_scan:
                        return
                    continue
                if rng.random() > frac:
                    continue
                t = r.get("legal_type") or r.get("doc_type") or "?"
                if types and t not in types:
                    continue
                if not r.get("markdown") or per[t] >= per_type:
                    continue
                per[t] += 1
                n += 1
                yield ("doc", r)


def pick_units(info, k, rng, lo=40, hi=700):
    """Khoản (hoặc điều không có khoản) có độ dài vừa phải -> [(văn bản, trích dẫn)]."""
    units = []
    for a in info["articles"]:
        if a["khoan"]:
            for kn, kh in a["khoan"].items():
                t = re.sub(r"\s+", " ", kh["text"]).strip()
                if lo <= len(t) <= hi:
                    units.append((t, f"khoản {kn} Điều {a['dieu']}{a.get('suffix') or ''}"))
        else:
            t = re.sub(r"\s+", " ", a["text"].split("\n", 1)[-1]).strip()
            if lo <= len(t) <= hi:
                units.append((t, f"Điều {a['dieu']}{a.get('suffix') or ''}"))
    rng.shuffle(units)
    return units[:k]


def numbering(info):
    nums = [a["dieu"] for a in info["articles"] if not a.get("suffix")]
    if not nums:
        return "none"
    dup = len(nums) != len(set(nums))
    gaps = sorted(set(range(min(nums), max(nums) + 1)) - set(nums))
    return "dup" if dup else ("gap" if gaps else "ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="thư mục vbpl-vn (đệ quy tìm *.parquet) hoặc một file")
    ap.add_argument("--out", default="reports/vbpl_check")
    ap.add_argument("--frac", type=float, default=0.05, help="xác suất lấy mỗi văn bản (rải đều cả bộ)")
    ap.add_argument("--limit", type=int, default=2000, help="số văn bản tối đa được kiểm")
    ap.add_argument("--per_type", type=int, default=300, help="tối đa mỗi loại văn bản")
    ap.add_argument("--types", nargs="*", help="chỉ các loại (theo cột legal_type), vd \"Nghị định\" \"Thông tư\"")
    ap.add_argument("--units_per_doc", type=int, default=6, help="số khoản / điều mỗi văn bản cho phần 3-4")
    ap.add_argument("--max_chars", type=int, default=300_000, help="bỏ văn bản dài hơn (phần 2-4)")
    ap.add_argument("--max_examples", type=int, default=300)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--full_scan", action="store_true",
                    help="phần 1 (dữ liệu) đếm cả bộ, kể cả sau khi đủ --limit văn bản (đọc hết các file)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    t0 = time.time()

    data_stats = Counter()
    hashes = Counter()
    body_src, all_types = Counter(), Counter()
    by_type = defaultdict(Counter)
    meta = Counter()
    fp_kind, fp_lines = Counter(), 0
    pert = defaultdict(Counter)
    ex_fp, ex_miss, ex_parse = [], [], []
    schema = {}
    n_units = 0

    for kind, r in iter_rows(Path(a.data), COLS, a.frac, a.seed, set(a.types or []), a.limit, a.per_type, a.full_scan):
        if kind == "__schema__":
            schema = r
            continue
        if kind == "__all__":
            data_stats["rows"] += 1
            md = r.get("markdown")
            all_types[r.get("legal_type") or r.get("doc_type") or "?"] += 1
            body_src[r.get("body_source") or "?"] += 1
            if not md:
                data_stats["markdown_null"] += 1
                continue
            if r.get("text_hash"):
                hashes[r["text_hash"]] += 1
            if r.get("char_len") is not None and abs(int(r["char_len"]) - len(md)) > 0:
                data_stats["char_len_mismatch"] += 1
            continue
        md = r["markdown"]
        t = r.get("legal_type") or r.get("doc_type") or "?"
        st = by_type[t]
        st["docs"] += 1
        if len(md) > a.max_chars:
            st["skip_long"] += 1
            continue
        raw_n = len(RAW_DIEU.findall(md))
        st["has_dieu"] += raw_n > 0
        info_raw = {"articles": [1 for ln in md.splitlines() if L._DIEU.match(ln)]}  # cách cũ: regex trên markdown thô
        plain = md_plain(md)
        info = parse_legal(plain)
        n_raw, n_norm = len(info_raw["articles"]), len(info["articles"])
        if raw_n:
            st["dieu_raw_ok"] += n_raw > 0
            st["dieu_norm_ok"] += n_norm > 0
            st["dieu_lines"] += raw_n
            st["dieu_parsed"] += n_norm
            st["khoan_parsed"] += sum(len(x["khoan"]) for x in info["articles"])
            st[f"numbering_{numbering(info)}"] += 1
            if n_norm == 0 and len(ex_parse) < a.max_examples:
                first = RAW_DIEU.search(md)
                ex_parse.append({"doc": r.get("doc_name") or r.get("item_id"), "type": t, "dieu_lines": raw_n,
                                 "snippet": md[max(0, first.start() - 80): first.start() + 300] if first else md[:300]})
        # siêu dữ liệu tách từ văn bản so với cột
        if info["loai"]:
            meta["loai_found"] += 1
            meta["loai_match"] += nfc(info["loai"]).lower() in nfc(t).lower() or nfc(t).lower() in nfc(info["loai"]).lower()
        col_codes = {norm_code(x) for x in (r.get("so_hieu") or [])}
        if col_codes:
            meta["so_hieu_col"] += 1
            if info["so_hieu"]:
                meta["so_hieu_found"] += 1
                p = norm_code(info["so_hieu"])
                meta["so_hieu_match"] += any(p == c or p.startswith(c) or c.startswith(p) for c in col_codes)
        d = parse_date(r.get("ngay_ban_hanh"))
        if d:
            meta["date_col"] += 1
            if info["ngay"]:
                meta["date_found"] += 1
                meta["date_match"] += tuple(info["ngay"]) == d
        # 3-4: legal_facts trên khoản chép nguyên văn, và trên bản bị sửa
        units = pick_units(info, a.units_per_doc, rng)
        if not units:
            continue
        n_units += len(units)
        lines = [f"- {u} ({c})." if not u.endswith(".") else f"- {u[:-1]} ({c})." for u, c in units]
        rep = check_legal_facts("\n".join(lines), plain, info)
        bad = [i for i in rep["issues"] if i["level"] == "loi" or i["kind"] in ("mat_ranh_gioi", "mat_ngoai_le")]
        fp_lines += len({i["line"] for i in bad})
        for i in bad:
            fp_kind[i["kind"]] += 1
            st[f"fp_{i['kind']}"] += 1
            if len(ex_fp) < a.max_examples:
                ex_fp.append({"doc": r.get("doc_name") or r.get("item_id"), "type": t, "kind": i["kind"],
                              "detail": i["detail"], "line": i["line"][:500], "source": i["source"][:500]})
        st["units"] += len(units)
        plines, meta_p = [], []
        for u, c in units:
            for k, newt in perturb(u, rng):
                if newt == u:
                    continue
                plines.append(f"- {newt.rstrip('.')} ({c}).")
                meta_p.append((k, u, newt))
        if not plines:
            continue
        prep = check_legal_facts("\n".join(plines), plain, info)
        for (k, u, newt), pl in zip(meta_p, plines):
            body = newt.rstrip(".")
            got = {i["kind"] for i in prep["issues"] if i["line"] and (i["line"] in pl or body[:60] in i["line"])}
            pert[k]["n"] += 1
            pert[k]["any"] += bool(got & (set(EXPECT[k]) | {"so_lieu", "don_vi", "ranh_gioi", "nghia_vu", "ngay"}))
            pert[k]["kind"] += bool(got & EXPECT[k])
            if not got & EXPECT[k] and len(ex_miss) < a.max_examples:
                ex_miss.append({"doc": r.get("doc_name") or r.get("item_id"), "kind": k, "got": sorted(got),
                                "original": u[:500], "perturbed": newt[:500]})

    dup = sum(c - 1 for c in hashes.values() if c > 1)
    docs = sum(s["docs"] for s in by_type.values())
    secs = time.time() - t0

    def rate(x, y):
        return round(x / y, 4) if y else None

    type_rows = []
    for t, s in sorted(by_type.items(), key=lambda kv: -kv[1]["docs"]):
        hd = s["has_dieu"]
        type_rows.append({"loai": t, "docs": s["docs"], "co_dieu": hd, "tach_dieu_goc": rate(s["dieu_raw_ok"], hd),
                          "tach_dieu_sau_chuan_hoa": rate(s["dieu_norm_ok"], hd),
                          "dieu_tach_duoc_tren_dem_tho": rate(s["dieu_parsed"], s["dieu_lines"]),
                          "khoan_moi_dieu": rate(s["khoan_parsed"], s["dieu_parsed"]),
                          "danh_so_lien_tuc": rate(s["numbering_ok"], hd), "danh_so_trung": s["numbering_dup"],
                          "units": s["units"], "bao_nham": sum(v for k, v in s.items() if k.startswith("fp_"))})
    report = {
        "data": str(a.data), "schema": schema, "seconds": round(secs, 1),
        "du_lieu": {"rows": data_stats["rows"], "markdown_null": data_stats["markdown_null"],
                    "trung_noi_dung": dup, "char_len_lech": data_stats["char_len_mismatch"],
                    "body_source": dict(body_src.most_common()), "legal_type": dict(all_types.most_common(30))},
        "tach_cau_truc": type_rows,
        "sieu_du_lieu": {"loai_tach_duoc": rate(meta["loai_found"], docs), "loai_khop": rate(meta["loai_match"], meta["loai_found"]),
                         "so_hieu_tach_duoc": rate(meta["so_hieu_found"], meta["so_hieu_col"]),
                         "so_hieu_khop": rate(meta["so_hieu_match"], meta["so_hieu_found"]),
                         "ngay_tach_duoc": rate(meta["date_found"], meta["date_col"]),
                         "ngay_khop": rate(meta["date_match"], meta["date_found"])},
        "bao_nham": {"cau_kiem": n_units, "cau_bi_bao": fp_lines, "ti_le": rate(fp_lines, n_units),
                     "theo_loai": dict(fp_kind.most_common())},
        "bat_loi": {k: {"n": v["n"], "bat_duoc": rate(v["any"], v["n"]), "dung_loai": rate(v["kind"], v["n"])}
                    for k, v in sorted(pert.items())},
        "docs_checked": docs,
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    for name, rows in (("fp_examples", ex_fp), ("missed_examples", ex_miss), ("parse_examples", ex_parse)):
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    md = [f"# Kiểm thử trên vbpl-vn ({docs} văn bản được kiểm, {secs:.0f} giây)", "",
          "## 1. Dữ liệu", "",
          f"- {report['du_lieu']['rows']:,} dòng; markdown rỗng {report['du_lieu']['markdown_null']:,}; "
          f"trùng nội dung {dup:,}; char_len lệch {data_stats['char_len_mismatch']:,}",
          f"- body_source: {dict(body_src.most_common())}", "",
          "## 2. Tách cấu trúc (parse_legal)", "",
          "| Loại | Văn bản | Có \"Điều\" | Regex trên markdown thô | parse_legal | Điều tách / đếm thô | Khoản / điều | Đánh số liên tục | Báo nhầm |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in type_rows:
        md.append(f"| {x['loai']} | {x['docs']} | {x['co_dieu']} | {x['tach_dieu_goc']} | {x['tach_dieu_sau_chuan_hoa']} | "
                  f"{x['dieu_tach_duoc_tren_dem_tho']} | {x['khoan_moi_dieu']} | {x['danh_so_lien_tuc']} | {x['bao_nham']} |")
    sm = report["sieu_du_lieu"]
    md += ["", f"Siêu dữ liệu tách từ văn bản so với cột: loại {sm['loai_tach_duoc']} (khớp {sm['loai_khop']}), số hiệu "
           f"{sm['so_hieu_tach_duoc']} (khớp {sm['so_hieu_khop']}), ngày ban hành {sm['ngay_tach_duoc']} (khớp {sm['ngay_khop']}).",
           "", "## 3. Báo nhầm của legal_facts (câu chép nguyên văn khoản)", "",
           f"{fp_lines} / {n_units} câu bị báo ({report['bao_nham']['ti_le']}); theo loại: {dict(fp_kind.most_common())}. "
           "Ví dụ: fp_examples.jsonl.", "", "## 4. Độ bắt lỗi (perturb)", "",
           "| Loại sửa | Số câu | Bắt được (lỗi bất kỳ) | Đúng loại |", "|---|---|---|---|"]
    for k, v in report["bat_loi"].items():
        md.append(f"| {k} | {v['n']} | {v['bat_duoc']} | {v['dung_loai']} |")
    md += ["", "Câu sửa mà không bắt: missed_examples.jsonl. Văn bản có \"Điều\" mà không tách được: parse_examples.jsonl."]
    (out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
