#!/usr/bin/env python3
"""Kiểm nhất quán pháp lý (legal_facts) trên một nghị định giả lập:
  - bản tóm tắt đúng (có trích điều, viết lại số liệu "3 triệu" / "03 tháng" -> "3 tháng"): không có lỗi;
  - mỗi loại lỗi do perturb sinh ra (số liệu, đơn vị, ranh giới, nghĩa vụ, mất ngoại lệ) đều bị bắt, đúng loại;
  - bỏ ranh giới "tối đa", bỏ nhắc trường hợp loại trừ, bỏ điều kiện "trong trường hợp…", câu dừng trước phần quy
    định: cảnh báo, không chặn;
  - verify.check(summarize_legal) có tiêu chí legal_facts; lỗi -> failed; cảnh báo -> không failed.

  python tests/test_legal_facts.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summ_agent.legal_facts import check_legal_facts, perturb  # noqa: E402
from summ_agent.verify import check  # noqa: E402

DOC = """CHÍNH PHỦ
Số: 975/2026/NĐ-CP
Hà Nội, ngày 15 tháng 11 năm 2026

NGHỊ ĐỊNH
Quy định chính sách hỗ trợ người lao động phải tạm ngừng việc do thiên tai

Điều 1. Phạm vi điều chỉnh
Nghị định này quy định chính sách hỗ trợ người lao động phải tạm ngừng việc do thiên tai.

Điều 2. Đối tượng và điều kiện được hỗ trợ
1. Người lao động làm việc theo hợp đồng lao động có thời hạn từ đủ 01 tháng trở lên.
2. Người lao động phải tạm ngừng việc từ 14 ngày liên tục trở lên.

Điều 3. Trường hợp không áp dụng
Nghị định này không áp dụng đối với người lao động đang hưởng lương hưu hằng tháng.

Điều 4. Mức hỗ trợ
1. Mức hỗ trợ là 3.000.000 đồng/người/tháng, tối đa 03 tháng.
2. Người lao động đang nuôi con dưới 06 tuổi được hỗ trợ thêm 1.000.000 đồng/người/tháng.

Điều 5. Trình tự
1. Người lao động nộp hồ sơ tại Ủy ban nhân dân cấp xã trong thời hạn 60 ngày kể từ ngày bắt đầu tạm ngừng việc.
2. Trong 05 ngày làm việc kể từ ngày nhận đủ hồ sơ, Ủy ban nhân dân cấp xã phải thẩm định, trừ trường hợp hồ sơ cần
xác minh thêm.

Điều 6. Quyền của người lao động
Người lao động có quyền khiếu nại quyết định không hỗ trợ.

Điều 7. Hiệu lực thi hành
Nghị định này có hiệu lực thi hành từ ngày 01 tháng 01 năm 2027.
"""

GOOD = """**1. THÔNG TIN VĂN BẢN**
- Nghị định số 975/2026/NĐ-CP ngày 15/11/2026 về hỗ trợ người lao động tạm ngừng việc do thiên tai.

---

**2. NỘI DUNG CHÍNH**
- Người lao động có hợp đồng từ đủ 1 tháng trở lên và tạm ngừng việc từ 14 ngày liên tục trở lên được hỗ trợ (Điều 2).
- Không áp dụng với người đang hưởng lương hưu (Điều 3).
- Mức hỗ trợ 3 triệu đồng/người/tháng, tối đa 3 tháng (khoản 1 Điều 4); nuôi con dưới 6 tuổi được thêm 1 triệu đồng mỗi tháng (khoản 2 Điều 4).
- Nộp hồ sơ tại Ủy ban nhân dân cấp xã trong 60 ngày (khoản 1 Điều 5); xã phải thẩm định trong 5 ngày làm việc, trừ trường hợp cần xác minh thêm (khoản 2 Điều 5).
- Người lao động có quyền khiếu nại quyết định không hỗ trợ (Điều 6).

---

**3. HIỆU LỰC THI HÀNH**
- Có hiệu lực từ ngày 01/01/2027 (Điều 7).
"""


def ok(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        sys.exit(1)


def kinds(rep, level=None):
    return [i["kind"] for i in rep["issues"] if level is None or i["level"] == level]


def main():
    rep = check_legal_facts(GOOD, DOC)
    ok(rep["ok"] and rep["n_loi"] == 0 and not kinds(rep), f"bản đúng: không lỗi, không cảnh báo ({rep['issues'][:2]})")

    cases = {
        "so_lieu": GOOD.replace("trong 60 ngày", "trong 90 ngày"),
        "don_vi": GOOD.replace("5 ngày làm việc", "5 ngày"),
        "ranh_gioi": GOOD.replace("nuôi con dưới 6 tuổi", "nuôi con không quá 6 tuổi"),
        "ranh_gioi_2": GOOD.replace("tối đa 3 tháng", "tối thiểu 3 tháng"),
        "nghia_vu": GOOD.replace("Người lao động có quyền khiếu nại", "Người lao động phải khiếu nại"),
        "nghia_vu_2": GOOD.replace("xã phải thẩm định", "xã có thể thẩm định"),
        "ngay": GOOD.replace("01/01/2027", "01/07/2027"),
    }
    for name, md in cases.items():
        r = check_legal_facts(md, DOC)
        want = name.split("_2")[0]
        ok(not r["ok"] and want in kinds(r, "loi"), f"bắt lỗi {name}: {[i['detail'] for i in r['issues']][:2]}")

    w = check_legal_facts(GOOD.replace("tối đa 3 tháng", "trong 3 tháng"), DOC)
    ok(w["ok"] and kinds(w) == ["mat_ranh_gioi"], f"bỏ 'tối đa': cảnh báo, không chặn ({w['issues'][0]['detail']})")
    w = check_legal_facts(GOOD.replace(", trừ trường hợp cần xác minh thêm", ""), DOC)
    ok(w["ok"] and "mat_ngoai_le" in kinds(w, "canh_bao"), "bỏ ngoại lệ của điều được trích: cảnh báo")
    w = check_legal_facts(GOOD.replace("- Không áp dụng với người đang hưởng lương hưu (Điều 3).\n", ""), DOC)
    ok(w["ok"] and "bo_loai_tru" in kinds(w, "canh_bao"), "bỏ trường hợp không áp dụng: cảnh báo")

    line = ("Người lao động nộp hồ sơ trong 05 ngày làm việc, tối đa 03 tháng, không được thu phí, "
            "trừ trường hợp hồ sơ cần xác minh thêm.")
    got = dict(perturb(line))
    ok(set(got) == {"so_lieu", "don_vi", "ranh_gioi", "nghia_vu", "mat_ngoai_le"},
       f"perturb sinh đủ 5 loại âm tính khó: {sorted(got)}")
    src = DOC + "\nĐiều 8. Phí\nNgười lao động nộp hồ sơ trong 05 ngày làm việc, tối đa 03 tháng, không được thu phí, " \
                "trừ trường hợp hồ sơ cần xác minh thêm.\n"
    for k, t in got.items():
        r = check_legal_facts(t + " (Điều 8)", src)
        lv = "canh_bao" if k == "mat_ngoai_le" else "loi"
        ok(k in kinds(r, lv), f"perturb {k} -> bị bắt: \"{t[:90]}\"")

    src2 = DOC + ("\nĐiều 9. Hoàn trả\nNgười lao động được hoàn trả lệ phí trong trường hợp hồ sơ bị từ chối do lỗi "
                  "của cơ quan tiếp nhận.\nĐiều 10. Chuyển tiếp\nĐối với hồ sơ đã nộp trước ngày Nghị định này có hiệu "
                  "lực thi hành mà chưa được giải quyết, Ủy ban nhân dân cấp xã tiếp tục giải quyết theo quy định trước "
                  "đây.\n")
    w = check_legal_facts("- Điều 9 (Hoàn trả): Người lao động được hoàn trả lệ phí (Điều 9).", src2)
    ok(w["ok"] and "mat_dieu_kien" in kinds(w, "canh_bao"),
       f"bỏ điều kiện \"trong trường hợp…\": cảnh báo mat_dieu_kien ({[i['detail'] for i in w['issues']][:1]})")
    w = check_legal_facts("- Điều 10 (Chuyển tiếp): Đối với hồ sơ đã nộp trước ngày Nghị định này có hiệu lực thi "
                          "hành mà chưa được giải quyết (Điều 10).", src2)
    ok(w["ok"] and "cau_cut" in kinds(w, "canh_bao"), "câu tóm tắt dừng trước phần quy định: cảnh báo cau_cut")
    w = check_legal_facts("- Điều 9 (Hoàn trả): Người lao động được hoàn trả lệ phí trong trường hợp hồ sơ bị từ chối "
                          "do lỗi của cơ quan tiếp nhận (Điều 9).", src2)
    ok(not [i for i in w["issues"] if i["kind"] in ("mat_dieu_kien", "cau_cut")], "giữ đủ điều kiện: không cảnh báo")
    src3 = src2 + ("\nĐiều 11. Tổ chức thực hiện\nỦy ban nhân dân cấp tỉnh ban hành hướng dẫn phù hợp với điều kiện "
                  "phát triển kinh tế xã hội của địa phương.\nĐiều 12. Mua bổ sung\nPhương án mua bổ sung (nếu có) là "
                  "khả năng chủ đầu tư mua thêm hàng hóa.\n")
    for line in ("- Điều 11: Ủy ban nhân dân cấp tỉnh ban hành hướng dẫn (Điều 11).",
                 "- Điều 12: Phương án mua bổ sung là khả năng chủ đầu tư mua thêm hàng hóa (Điều 12).",
                 "- Điều 9: Người lao động được hoàn trả lệ phí khi hồ sơ bị từ chối do lỗi cơ quan tiếp nhận (Điều 9)."):
        w = check_legal_facts(line, src3)
        ok(not [i for i in w["issues"] if i["kind"] in ("mat_dieu_kien", "cau_cut")],
           f"không cảnh báo nhầm: \"{line[:60]}…\" ({[i['kind'] for i in w['issues']]})")
    w = check_legal_facts(GOOD.replace(", trừ trường hợp cần xác minh thêm", ""), DOC)
    d = [i for i in w["issues"] if i["kind"] == "mat_ngoai_le"]
    ok(d and d[0]["where"].startswith("Điều 5") and "trừ trường hợp" in d[0]["detail"],
       f"mat_ngoai_le chỉ rõ điều và cụm ngoại lệ: {d[0]['detail'][:100] if d else d}")
    w = check_legal_facts("- Điều 9 (Hoàn trả): Người lao động được hoàn trả lệ phí (Điều 9).\n" * 2, src2)
    d = [i for i in w["issues"] if i["kind"] == "mat_dieu_kien"]
    ok(len(d) == 1 and d[0]["count"] == 2, "cùng một cảnh báo lặp ở 2 câu: gộp thành 1, count=2")
    w = check_legal_facts("- Áp dụng theo khoản\n5.\n", src2)
    ok(not [i for i in w["issues"] if i["kind"] in ("mat_ngoai_le", "mat_dieu_kien", "cau_cut")],
       "mẩu \"5.\" do tách câu: không xét như một ý")
    pm = dict(perturb("Người lao động được hoàn trả lệ phí trong trường hợp hồ sơ bị từ chối do lỗi của cơ quan."))
    ok(pm.get("mat_dieu_kien") == "Người lao động được hoàn trả lệ phí.",
       f"perturb mat_dieu_kien (âm tính khó cho faithful_sent): {pm.get('mat_dieu_kien')}")

    from summ_agent.persona import unsupported_items
    u = unsupported_items("**1. THÔNG TIN VĂN BẢN**\n- Quốc hội ban hành Luật Đấu thầu.", "Quốc hội ban hành Luật Đấu thầu.")
    ok("1" not in u, f"số mục in đậm \"**1.\" không bị coi là số liệu thiếu nguồn ({u})")

    res = {"summary": GOOD, "has_plan": True, "format": {"ok": True}, "legal": {"bad_refs": [], "status_claims": []},
           "metadata": {"wrong": []}}
    v = check("summarize_legal", res, [DOC])
    ok(v["passed"] and "legal_facts" in v and v["legal_facts"]["n_loi"] == 0, "verify: bản đúng đạt legal_facts")
    bad = dict(res, summary=cases["ranh_gioi_2"])
    v = check("summarize_legal", bad, [DOC])
    ok(not v["passed"] and v["failed"] == ["legal_facts"], f"verify: bản đổi ranh giới bị chặn: {v['failed']}")
    warn = dict(res, summary=GOOD.replace("tối đa 3 tháng", "trong 3 tháng"))
    v = check("summarize_legal", warn, [DOC])
    ok(v["passed"] and v["legal_facts"]["n_canh_bao"] == 1, "verify: chỉ cảnh báo thì vẫn đạt, cảnh báo ghi lại")
    print("legal_facts: all checks passed")


if __name__ == "__main__":
    main()
