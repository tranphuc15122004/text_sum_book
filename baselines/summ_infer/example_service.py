"""Thử TẤT CẢ các kiểu tóm tắt đã cài đặt trên một văn bản: văn bản thường, văn bản pháp luật, sách.

    python example_service.py vanban.txt                       # tự nhận loại văn bản, chạy mọi kiểu phù hợp
    python example_service.py vanban_phapluat.txt --size 8b    # chỉ dùng model 8b
    python example_service.py vanban_sach.txt --type sach --only sach extract
    python example_service.py vanban.txt --only styles persona --save ket_qua.jsonl
    python example_service.py --list                           # liệt kê các kiểu thử

--type: auto (mặc định: có cấu trúc Điều -> phapluat; tên file có "sach"/"book" -> sach; còn lại thuong) | thuong |
        phapluat | sach. Mỗi kiểu in: bản tóm tắt, model, thời gian, kiểm chứng (đạt / trượt tiêu chí nào), rác định dạng
        đã gỡ, đường xử lý (route). Kiểu nào lỗi (vd chưa serve model general) thì báo lỗi và chạy tiếp kiểu khác.
"""
import argparse
import json
import time
from pathlib import Path

from summ_agent.legal import parse_legal
from summ_agent.service import SummService

# ------------------------------------------------------------------ các kiểu thử: (tên, loại văn bản áp dụng, mô tả, hàm)
# hàm nhận (svc, text, size) và trả list[(nhãn, kết quả)]


def t_basic(svc, text, size):
    return [("tự nhận văn phong, không yêu cầu độ dài", svc.summarize([text], size=size)),
            ("3-5 câu, văn phong báo chí", svc.summarize([text], size=size, request="tóm tắt từ 3 đến 5 câu",
                                                          style="journalism")),
            ("khoảng 100 từ", svc.summarize([text], size=size, request="tóm tắt khoảng 100 từ"))]


def t_styles(svc, text, size):
    return [(f"văn phong {s}", svc.summarize([text], size=size, style=s, request="từ 3 đến 5 câu"))
            for s in ("daily", "journalism", "scientific", "administrative", "political")]


def t_dataset_styles(svc, text, size):
    return [("sapo (kiểu sapo báo chí)", svc.summarize([text], size=size, style="sapo")),
            ("huong_dan (các bước)", svc.summarize([text], size=size, style="huong_dan"))]


def t_persona(svc, text, size):
    return [(f"người đọc {p}", svc.summarize([text], size=size, persona=p, request="từ 3 đến 5 câu"))
            for p in ("leader_assistant", "general_public", "secondary_student")]


def t_extract(svc, text, size):
    return [("trích 5 câu nguyên văn", svc.extract([text], size=size, n_sentences=5))]


def t_structured(svc, text, size):
    return [("bố cục 4 mục", svc.summarize_structured([text], size=size, n_sections=4)),
            ("10 dòng", svc.summarize_structured([text], size=size, n_bullets=10))]


def t_legal(svc, text, size):
    return [("khuôn tự chọn (sửa đổi -> sua_doi, còn lại tong_quan)", svc.summarize_legal([text], size=size)),
            ("theo từng điều", svc.summarize_legal([text], size=size, template="theo_dieu")),
            ("có tình trạng hiệu lực từ CSDL", svc.summarize_legal(
                [text], size=size, status="Còn hiệu lực (thông tin giả định để thử)"))]


def t_legal_prose(svc, text, size):
    return [("văn xuôi hành chính, khoảng 150 từ", svc.summarize([text], size=size, style="administrative",
                                                                 request="tóm tắt khoảng 150 từ"))]


def t_sach(svc, text, size):
    return [("sách (model tự ước lượng độ dài)", svc.summarize([text], size=size, style="sach",
                                                               long_doc={"max_syllables": 6000}))]


def t_auto(svc, text, size):
    return [("yêu cầu tự do (định tuyến)", svc.summarize_auto([text], request="nêu rõ các nhiệm vụ và trách nhiệm chính")),
            ("yêu cầu chỉ có độ dài (định tuyến)", svc.summarize_auto([text], request="tóm tắt 3 câu"))]


TESTS = [  # (tên, loại văn bản, mô tả, hàm)
    ("basic", {"thuong", "phapluat", "sach"}, "tóm tắt cơ bản: tự nhận văn phong / theo câu / theo từ", t_basic),
    ("styles", {"thuong"}, "5 văn phong", t_styles),
    ("dataset", {"thuong"}, "văn phong theo bộ dữ liệu: sapo, huong_dan", t_dataset_styles),
    ("persona", {"thuong", "phapluat"}, "theo người đọc", t_persona),
    ("extract", {"thuong", "phapluat", "sach"}, "trích chọn câu nguyên văn", t_extract),
    ("structured", {"thuong", "phapluat"}, "hành chính có bố cục Markdown", t_structured),
    ("legal", {"phapluat"}, "văn bản pháp luật: khuôn Markdown có trích dẫn Điều/khoản", t_legal),
    ("legal_prose", {"phapluat"}, "văn bản pháp luật dạng văn xuôi", t_legal_prose),
    ("sach", {"sach"}, "tóm tắt sách", t_sach),
    ("auto", {"thuong", "phapluat"}, "định tuyến tự động (yêu cầu tự do -> model general nếu có)", t_auto),
]


def detect_type(path: str, text: str) -> str:
    name = Path(path).name.lower()
    if "sach" in name or "book" in name:
        return "sach"
    try:
        if len(parse_legal(text).get("articles") or []) >= 2:
            return "phapluat"
    except Exception:  # noqa: BLE001
        pass
    return "thuong"


def show(label: str, r: dict, width: int):
    v = r.get("verification") or {}
    info = [f"model {r.get('model_size')}", f"{r.get('latency_s')}s"]
    if v:
        info.append("kiểm chứng: đạt" if v.get("passed") else f"kiểm chứng: TRƯỢT {v.get('failed')}")
        if v.get("attempts", 1) > 1:
            info.append(f"{v['attempts']} lần sinh")
    for k, name in (("route", "route"), ("style", "văn phong"), ("persona", "người đọc"), ("template", "khuôn"),
                    ("length_ok", "đúng độ dài"), ("doc_type", "loại")):
        if r.get(k) is not None:
            info.append(f"{name}: {r[k]}")
    if r.get("artifacts"):
        info.append(f"đã gỡ rác: {r['artifacts']}")
    if r.get("long_doc"):
        info.append(f"chia đoạn: {r['long_doc'].get('n_chunks', '?')} đoạn")
    if r.get("legal"):
        lg = r["legal"]
        info.append(f"trích dẫn sai: {len(lg.get('bad_refs') or [])}, tự kết luận hiệu lực: {len(lg.get('status_claims') or [])}")
    if r.get("metadata", {}).get("wrong"):
        info.append(f"số hiệu/ngày sai: {r['metadata']['wrong']}")
    print(f"\n--- {label}\n    " + " | ".join(str(x) for x in info))
    s = r.get("summary") or ""
    print(s if len(s) <= width else s[:width] + f"\n    ... ({len(s.split())} âm tiết, cắt bớt khi in; --width để in dài hơn)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?")
    ap.add_argument("--type", default="auto", choices=["auto", "thuong", "phapluat", "sach"])
    ap.add_argument("--size", default=None, help="cỡ model trong models.json (bỏ trống = mặc định từng hàm)")
    ap.add_argument("--only", nargs="+", default=None, help="chỉ chạy các kiểu này (xem --list)")
    ap.add_argument("--config", default="models.json")
    ap.add_argument("--save", default=None, help="ghi mọi kết quả ra file .jsonl")
    ap.add_argument("--width", type=int, default=3000, help="số ký tự tối đa khi in mỗi bản tóm tắt")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--style", default=None,
                    help="chạy MỘT bản tóm tắt với văn phong này (giống run_folder --kind summ --style ...); "
                         "kèm --only thì chạy thêm các kiểu đó")
    ap.add_argument("--request", default=None, help='yêu cầu tự do cho bản đó, vd "khoảng 150 từ" (giống run_folder --request)')
    a = ap.parse_args()
    if a.list or not a.file:
        for name, kinds, desc, _ in TESTS:
            print(f"  {name:<12} [{', '.join(sorted(kinds))}] {desc}")
        return

    text = Path(a.file).read_text(encoding="utf-8")
    kind = detect_type(a.file, text) if a.type == "auto" else a.type
    svc = SummService(a.config)
    print("Model:", {k: ("chạy" if v["healthy"] else "không phản hồi") for k, v in svc.status().items()})
    print(f"Văn bản: {a.file} | {len(text.split())} âm tiết | loại: {kind}"
          + (f" | model: {a.size}" if a.size else ""))
    if kind == "phapluat":
        d = parse_legal(text)
        head = " ".join(x for x in (d.get("loai"), d.get("so_hieu") and f"số {d['so_hieu']}",
                                     d.get("ngay") and f"ngày {d['ngay']}") if x)
        print(f"  {head or '(không đọc được số hiệu)'} | {len(d.get('articles') or [])} điều"
              f" | văn bản sửa đổi: {d.get('is_amendment')}")

    out = open(a.save, "a", encoding="utf-8") if a.save else None
    n_ok = n_fail = 0
    tests = list(TESTS)
    if a.style is not None or a.request is not None:  # một lần gọi y như run_folder.py --kind summ
        tests = [("custom", set(), f"summarize(style={a.style}, request={a.request!r}) - giống run_folder --kind summ",
                  lambda svc, text, size: [(f"style={a.style} request={a.request or ''}",
                                            svc.summarize([text], size=size, style=a.style, request=a.request or ""))])] \
            + [x for x in TESTS if a.only and x[0] in a.only]
        a.only = None
    for name, kinds, desc, fn in tests:
        if name != "custom" and ((a.only and name not in a.only) or (not a.only and kind not in kinds)):
            continue
        print(f"\n================ {name}: {desc}")
        t0 = time.time()
        try:
            results = fn(svc, text, a.size)
        except Exception as e:  # noqa: BLE001 - một kiểu lỗi không dừng các kiểu khác
            print(f"  LỖI: {type(e).__name__}: {e}")
            n_fail += 1
            continue
        for label, r in results:
            show(label, r, a.width)
            n_ok += 1
            if out:
                out.write(json.dumps({"file": a.file, "test": name, "label": label,
                                      **{k: v for k, v in r.items() if k not in ("raw", "trajectory", "history")}},
                                     ensure_ascii=False, default=str) + "\n")
        print(f"  ({time.time() - t0:.1f}s)")
    if out:
        out.close()
    print(f"\nXong: {n_ok} bản tóm tắt, {n_fail} kiểu lỗi" + (f" -> {a.save}" if a.save else ""))


if __name__ == "__main__":
    main()
