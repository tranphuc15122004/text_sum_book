#!/usr/bin/env python3
"""check_vbpl_vn.py trên parquet giả cùng schema tmquan/vbpl-vn: markdown thường / in đậm / tiêu đề / ký tự thoát, dòng
markdown rỗng, văn bản trùng. Kiểm: tách được Điều sau chuẩn hoá ở mọi kiểu; báo nhầm = 0 trên khoản chép nguyên văn;
các lỗi sửa đều bị bắt; siêu dữ liệu khớp cột.   python tests/test_check_vbpl_vn.py"""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from test_legal_facts import DOC  # noqa: E402

DOC2 = DOC + """
Điều 8. Phí
1. Người lao động nộp hồ sơ trong 05 ngày làm việc, tối đa 03 tháng, không được thu phí, trừ trường hợp hồ sơ cần xác minh thêm.
2. Cơ quan tiếp nhận phải trả lời trong 10 ngày làm việc, trừ trường hợp phải lấy ý kiến bộ, ngành.
"""


def variants(text):
    import re
    bold = re.sub(r"^(Điều \d+\..*)$", r"**\1**", text, flags=re.M)
    head = re.sub(r"^(Điều \d+\..*)$", r"### \1", text, flags=re.M)
    esc = re.sub(r"^(\d+)\. ", r"\1\\. ", bold, flags=re.M)
    return {"plain": text, "bold": bold, "heading": head, "escaped": esc}


def main():
    rows = []
    for i, (k, md) in enumerate(variants(DOC2).items()):
        for j in range(3):
            body = md + f"\n<!-- {k}{j} -->"
            rows.append({"doc_name": f"{k}-{j}", "legal_type": "Nghị định", "doc_type": "nghi_dinh",
                         "so_hieu": ["975/2026/NĐ-CP"], "ngay_ban_hanh": "2026-11-15", "markdown": body,
                         "char_len": len(body), "text_hash": hashlib.md5(body.encode()).hexdigest(), "body_source": "file"})
    rows.append({"doc_name": "null", "legal_type": "Quyết định", "doc_type": "quyet_dinh", "so_hieu": None,
                 "ngay_ban_hanh": "1995-01-25", "markdown": None, "char_len": 0, "text_hash": None, "body_source": "shell_html"})
    rows.append(dict(rows[0], doc_name="dup"))
    with tempfile.TemporaryDirectory() as d:
        data = Path(d) / "vbpl-vn" / "data"
        data.mkdir(parents=True)
        half = len(rows) // 2
        pq.write_table(pa.Table.from_pylist(rows[:half]), data / "documents-00000.parquet")
        pq.write_table(pa.Table.from_pylist(rows[half:]), data / "documents-00001.parquet")
        out = Path(d) / "rep"
        r = subprocess.run([sys.executable, str(ROOT / "check_vbpl_vn.py"), "--data", str(data.parent), "--out", str(out),
                            "--frac", "1", "--units_per_doc", "20"], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-3000:]
        print(r.stdout)
        rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
        du = rep["du_lieu"]
        assert du["rows"] == len(rows) and du["markdown_null"] == 1 and du["trung_noi_dung"] == 1, du
        nd = next(x for x in rep["tach_cau_truc"] if x["loai"] == "Nghị định")
        assert nd["tach_dieu_sau_chuan_hoa"] == 1.0 and nd["dieu_tach_duoc_tren_dem_tho"] == 1.0, nd
        assert nd["tach_dieu_goc"] < 1.0, "markdown in đậm / tiêu đề phải làm parse_legal gốc trượt (để thấy cần chuẩn hoá)"
        sm = rep["sieu_du_lieu"]
        assert sm["so_hieu_khop"] == 1.0 and sm["ngay_khop"] == 1.0 and sm["loai_khop"] == 1.0, sm
        assert rep["bao_nham"]["cau_bi_bao"] == 0, [json.loads(x) for x in open(out / "fp_examples.jsonl")][:3]
        bl = rep["bat_loi"]
        assert set(bl) >= {"so_lieu", "don_vi", "ranh_gioi", "nghia_vu", "mat_ngoai_le"}, bl
        assert all(v["bat_duoc"] == 1.0 for v in bl.values()), (bl, [json.loads(x) for x in open(out / "missed_examples.jsonl")][:3])
        print("check_vbpl_vn: all checks passed")


if __name__ == "__main__":
    main()
