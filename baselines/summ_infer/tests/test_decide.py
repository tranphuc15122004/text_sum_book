#!/usr/bin/env python3
"""System One trong summ_infer, chạy với server giả (không cần GPU):
  - verify: câu đổi quan hệ (đảo phủ định) qua được 'supported' nhưng bị 'faithful' bắt;
  - cascade: 1.7b viết sai -> lên 8b; ghi vết từng bước;
  - summarize_auto: System One định tuyến "tóm tắt ý chính" về model đã huấn luyện (luật cũ coi là yêu cầu tự do);
  - System One không trả lời -> hành vi như bản cũ.

  python tests/test_decide.py
"""
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from summ_agent import decide  # noqa: E402
from summ_agent.service import SummService, is_free_form  # noqa: E402
from summ_agent.length_control import parse_length_request  # noqa: E402
from summ_agent.verify import check  # noqa: E402

DOC = ("Ngày 12/3, Bộ Y tế công bố kết quả kiểm tra an toàn thực phẩm tại 25 tỉnh. "
       "Kết quả cho thấy phần lớn cơ sở đạt yêu cầu. "
       "Bộ Y tế không xử phạt các cơ sở vi phạm lần đầu mà yêu cầu khắc phục trong 30 ngày.")
GOOD = ("<think>\nVăn phong: journalism\nĐộ dài: không yêu cầu\nCâu trích: d0_s0, d0_s2\n</think>\n\n"
        "Ngày 12/3, Bộ Y tế công bố kết quả kiểm tra an toàn thực phẩm tại 25 tỉnh. "
        "Bộ Y tế không xử phạt các cơ sở vi phạm lần đầu mà yêu cầu khắc phục trong 30 ngày.")
BAD = GOOD.replace("Bộ Y tế không xử phạt các cơ sở vi phạm lần đầu mà yêu cầu",
                   "Bộ Y tế xử phạt các cơ sở vi phạm lần đầu và yêu cầu")


def check_(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        sys.exit(1)


def toks(s):
    return re.findall(r"\w+", s.lower())


class FakeSystemOne(BaseHTTPRequestHandler):
    up = True

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send({"status": "ok", "model": "fake-system-one"})

    def do_POST(self):
        if not FakeSystemOne.up:
            self.send_response(503)
            self.end_headers()
            return
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        st, qs, ans = body["state"], body["questions"], {}
        for qid in qs:
            if qid == "faithful_sent":
                src = " ".join(st["câu nguồn"]).lower()
                sent = st["câu tóm tắt"].lower()
                words_ok = set(toks(sent)) <= set(toks(src)) | {"và", "mà"}
                neg_ok = all(w not in sent or any(" không " + w in " " + s.lower() for s in st["câu nguồn"])
                             == (" không " + w in " " + sent) for w in ("xử phạt",))
                p = 0.95 if words_ok and neg_ok else 0.08
                ans[qid] = {"type": "noul", "noul": p, "confidence": max(p, 1 - p)}
            elif qid == "route":
                r = st["yêu cầu"].lower()
                pick = "trich_cau" if "trích" in r else "bo_cuc" if "mục" in r else "trong_tam" if "tập trung" in r \
                    else "do_dai"
                ans[qid] = {"type": "choice", "choice": pick, "confidence": 0.9, "probabilities": {pick: 0.9}}
        self._send({"answers": ans, "usage": {"input_tokens": 1, "output_tokens": 0}})

    def _send(self, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


class FakeVLLM(FakeSystemOne):
    calls = []

    def do_GET(self):
        self._send({"data": [{"id": "x"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeVLLM.calls.append(body["model"])
        text = BAD if body["model"] == "summ-1.7b" else GOOD
        self._send({"choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {}})


def serve(handler):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}"


def main():
    s1, llm = serve(FakeSystemOne), serve(FakeVLLM)
    d = decide.Decider(s1)
    res_bad = {"summary": BAD.split("</think>")[1].strip(), "has_plan": True, "evidence_ids": ["d0_s0", "d0_s2"]}
    v_old = check("summarize", res_bad, [DOC])
    v_new = check("summarize", res_bad, [DOC], decide={"decider": d, "threshold": 0.5})
    check_(v_old["passed"], "luật cũ: câu đảo phủ định (không xử phạt -> xử phạt) vẫn qua 'supported'")
    check_(not v_new["passed"] and v_new["failed"] == ["faithful"] and len(v_new["faithful"]["low"]) == 1,
           f"System One bắt đúng câu sai: {v_new['faithful']['low']}")
    res_good = {"summary": GOOD.split("</think>")[1].strip(), "has_plan": True, "evidence_ids": ["d0_s0", "d0_s2"]}
    check_(check("summarize", res_good, [DOC], decide={"decider": d})["passed"], "bản đúng: đạt cả 'faithful'")
    v_len = check("summarize", {**res_bad, "length_request": parse_length_request("khoảng 5 từ")}, [DOC],
                  require=["nonempty", "length", "faithful"], decide={"decider": d, "threshold": 0.5})
    check_("length" in v_len["failed"] and "faithful" in v_len and "faithful" in v_len["failed"],
           f"chỉ trượt độ dài vẫn hỏi System One và bắt được câu sai (failed={v_len['failed']})")

    src = ["Về phương án đền bù, chị Thủy nhận được hơn 9 tỷ đồng gồm tiền đất và giá trị công trình.",
           "Ngoài ra, gia đình chị sẽ được mua đất tái định cư, diện tích 80m2.",
           "Như gần 200 hộ dân, gia đình bà Vân được tái định cư bằng đất và nhận đền bù nhân đôi.",
           "Gia đình chị Nguyễn Thu Thủy dự kiến xây nhà sau khi được nhận đất tái định cư.",
           "Gia đình bà Ngọc sẽ được mua một suất đất 80m2 để xây nhà.",
           "Thời tiết hôm nay đẹp."]
    sent = "Chị Thủy nhận hơn 9 tỷ đồng gồm tiền đất và giá trị công trình, đồng thời được mua đất tái định cư 80m2."
    cov = decide.support_sentences(sent, src, k=5)
    old_ = decide.support_sentences(sent, src, k=3, mode="overlap")
    check_(src[0] in cov and src[1] in cov and src[5] not in cov and len(cov) <= 4,
           f"chọn câu nguồn theo độ bao phủ: đủ cả 2 câu ghép thành câu tóm tắt ({len(cov)} câu)")
    check_(len(old_) == 3, "mode='overlap' giữ cách cũ (k câu trùng từ nhất)")
    seen = []

    class Rec:
        def ask_many(self, items):
            seen.extend(st["câu tóm tắt"] for st, _ in items)
            return [{"faithful_sent": {"type": "noul", "noul": 0.99}} for _ in items]

    lst = ("- Điều 44: Hợp đồng được sửa đổi khi: 1. Điều chỉnh dự án dẫn đến thay đổi hợp đồng (khoản 1); "
           "2. Chuyển nhượng dự án theo pháp luật về đầu tư (khoản 2); 3. Trường hợp khác do các bên thỏa thuận.")
    decide.faithful_check(Rec(), lst, "Hợp đồng được sửa đổi khi điều chỉnh dự án. Chuyển nhượng dự án.", [], 0.84, 5)
    check_(len(seen) == 3 and all(x.startswith("Hợp đồng được sửa đổi khi: ") for x in seen)
           and "Chuyển nhượng" in seen[1],
           f"danh sách liệt kê (1. … ; 2. …): kiểm từng ý, mỗi ý giữ câu dẫn ({seen[1][:60]}…)")
    pdf = ("Điều 58. Điều khoản thi hành\n2. Luật này có hiệu lực thi hành từ ngày 01 tháng 3 năm 2027.\n"
           "3. Luật Đấu thầu số 22/2023/QH15 đã được sửa đổi, bổ sung một số điều\ntheo Luật số 57/2024/QH15,\n43\n"
           "116/2025/QH15 hết hiệu lực kể từ ngày Luật này có hiệu lực thi hành, trừ quy\nđịnh tại Điều 59 của Luật này.\n"
           "a) Ký quỹ;\nb) Nộp thư bảo lãnh.")
    u = decide.sentences(decide.unwrap(pdf))
    check_(any(x.startswith("Luật Đấu thầu số 22/2023/QH15") and x.endswith("Điều 59 của Luật này.") for x in u)
           and "a) Ký quỹ;" in decide.unwrap(pdf) and not any(x == "43" for x in u),
           "nối dòng ngắt cứng của văn bản PDF (bỏ số trang, giữ mục a), b), 2.)")
    law = ("Điều 45. Trách nhiệm của chủ đầu tư\n1. Kịp thời giải quyết kiến nghị của nhà thầu.\n"
           "Điều 47. Trách nhiệm của bên mời thầu\n1. Chịu trách nhiệm trước pháp luật và người có thẩm quyền.\n"
           "2. Kịp thời giải quyết kiến nghị của nhà đầu tư.\n3. Tổ chức quản lý việc thực hiện hợp đồng của nhà đầu tư.")
    seen.clear()
    decide.faithful_check(Rec(), "Điều 47 (Bên mời thầu): Chịu trách nhiệm trước pháp luật; Kịp thời giải quyết kiến "
                                 "nghị của nhà đầu tư; Tổ chức quản lý việc thực hiện hợp đồng của nhà đầu tư.", law, [], 0.84, 5)
    check_(len(seen) == 3, "câu liệt kê pháp luật: mỗi nghĩa vụ là một ý riêng")
    sup = decide.support_sentences("Kịp thời giải quyết kiến nghị của nhà đầu tư.", decide.articles_of(law)["47"], [], 5)
    check_(all("nhà thầu" not in x for x in sup), "chỉ lấy câu nguồn trong đúng Điều 47, không lấy câu giống chữ ở Điều 45")
    law2 = ("Điều 19. Hình thức\n1. Đấu thầu rộng rãi.\n2. Đấu thầu hạn chế.\n"
            "Điều 20. Lựa chọn hình thức\n1. Trường hợp gói thầu đáp ứng nhiều hình thức quy định tại Điều 19 thì chủ "
            "đầu tư được quyết định áp dụng một trong các hình thức đó.")
    seen.clear()
    decide.faithful_check(Rec(), "- Điều 20 (Lựa chọn hình thức): Gói thầu chọn hình thức. Trường hợp gói thầu đáp ứng "
                                 "nhiều hình thức quy định tại Điều 19 thì chủ đầu tư được quyết định áp dụng một hình thức.",
                          law2, [], 0.84, 5)
    check_(len(seen) == 2, "nhãn Điều 20 ở đầu dòng áp cho mọi câu của dòng; trích dẫn 'Điều 19' trong câu không đổi vùng tìm")
    c = decide.claim_of("Điều 34 (Mua sắm tập trung)**: Đơn vị mua sắm tập trung lựa chọn nhà thầu theo nhiệm vụ được "
                        "giao (Điều 34, khoản 6).")
    check_(c == "Đơn vị mua sắm tập trung lựa chọn nhà thầu theo nhiệm vụ được giao.",
           f"câu tóm tắt pháp luật: bỏ nhãn điều và trích dẫn trước khi hỏi System One ({c})")
    check_(decide.claim_of("Bộ Y tế đã tiêm 2 triệu liều.") == "Bộ Y tế đã tiêm 2 triệu liều.", "câu thường giữ nguyên")
    cited_all = src[2:5] + ["Câu trích khác của bản tóm tắt số %d về chủ đề khác hẳn." % i for i in range(6)]
    cov2 = decide.support_sentences(sent, src + cited_all[3:], cited=cited_all, k=5)
    check_(src[0] in cov2 and src[1] in cov2 and not any("chủ đề khác" in x for x in cov2),
           "câu trích của cả bản tóm tắt không chiếm chỗ câu đối chiếu cần cho câu đang xét")

    cfg = {"default": "8b", "fallback": [],
           "models": {"1.7b": {"server": llm, "model": "summ-1.7b"}, "8b": {"server": llm, "model": "summ-8b"},
                      "general": {"server": llm, "model": "summ-general", "general": True}},
           "verify": {"max_attempts": 2}, "decider": {"url": s1},
           "cascade": {"enabled": True, "order": ["1.7b", "8b"], "accept": 0.8}}
    svc = SummService(cfg)
    FakeVLLM.calls.clear()
    r = svc.summarize([DOC])
    tr = r["cascade"]["trace"]
    check_(r["model_size"] == "8b" and [t["size"] for t in tr] == ["1.7b", "8b"] and not tr[0]["accepted"]
           and tr[1]["accepted"], f"cascade: 1.7b bị loại (faithful_min={tr[0]['faithful_min']}), dùng 8b")
    check_(FakeVLLM.calls.count("summ-1.7b") == 2 and FakeVLLM.calls.count("summ-8b") == 1,
           "1.7b được sinh lại đủ max_attempts trước khi lên 8b; 8b đạt ngay")

    svc_nc = SummService({**cfg, "cascade": {"enabled": False}})
    r = svc_nc.summarize([DOC], size="8b", long_doc={"max_syllables": 20, "chunk_syllables": 15})
    check_("long_doc" in r and "faithful" in r["verification"],
           f"văn bản dài (tóm tắt phân cấp): vẫn kiểm trung thực so với văn bản gốc "
           f"(min={r['verification'].get('faithful', {}).get('min')})")
    mv = SummService._merge_verifications([
        {"passed": True, "failed": [], "faithful": {"min": 0.9, "mean": 0.95, "n": 2, "low": []},
         "legal_facts": {"ok": True, "n_loi": 0, "n_canh_bao": 1, "issues": [{"level": "canh_bao"}]}},
        {"passed": False, "failed": ["faithful", "legal_facts"],
         "faithful": {"min": 0.2, "mean": 0.5, "n": 2, "low": [["câu x", 0.2]]},
         "legal_facts": {"ok": False, "n_loi": 2, "n_canh_bao": 0, "issues": [{"level": "loi"}, {"level": "loi"}]}}])
    check_(not mv["passed"] and mv["faithful"]["min"] == 0.2 and mv["faithful"]["n"] == 4
           and mv["legal_facts"]["n_loi"] == 2 and mv["legal_facts"]["n_canh_bao"] == 1 and len(mv["by_part"]) == 2,
           "pháp luật dài (chia theo chương): gộp kiểm chứng giữ chi tiết faithful / legal_facts và lỗi theo phần")

    req = "tóm tắt ý chính"
    check_(is_free_form(req), f"luật cũ coi «{req}» là yêu cầu tự do (sẽ chuyển sang model tổng quát)")
    r = svc.summarize_auto([DOC], request=req)
    check_(r["route"] == "trained" and r["route_source"] == "system_one",
           "System One định tuyến về model đã huấn luyện")
    r = svc.summarize_auto([DOC], request="tập trung vào trách nhiệm của Bộ Y tế")
    check_(r["route"] == "general", "yêu cầu có trọng tâm -> model tổng quát")

    FakeSystemOne.up = False
    v = check("summarize", res_bad, [DOC], decide={"decider": d})
    check_(v["passed"] and "faithful" not in v, "System One không trả lời -> bỏ qua tiêu chí, không chặn tóm tắt")
    r = svc.summarize_auto([DOC], request="tập trung vào trách nhiệm của Bộ Y tế")
    check_(r["route"] == "general" and r["route_source"] == "luật", "định tuyến quay về luật cũ")
    import tempfile
    from summ_agent.legal_kb import LegalKB
    kbp = Path(tempfile.mkdtemp()) / "kb.sqlite"
    kb = LegalKB(kbp)
    kb.db.executemany("INSERT INTO docs (id, so_hieu, code, loai, ngay_ban_hanh, tinh_trang) VALUES (?,?,?,?,?,?)",
                      [("1", "68/2020/NĐ-CP", "68/2020/NĐ-CP", "Nghị định", "10/01/2020", "Hết hiệu lực toàn bộ"),
                       ("2", "141/2026/NĐ-CP", "141/2026/NĐ-CP", "Nghị định", "10/05/2026", "Còn hiệu lực")])
    kb.db.execute("INSERT INTO rels VALUES ('2', '1', 'thay_the', 'Văn bản bị thay thế')")
    kb.db.execute("INSERT INTO meta VALUES ('snapshot_date', '2026-07-23')")
    kb.db.commit()
    svc2 = SummService({**cfg, "cascade": {"enabled": False}, "legal_kb": str(kbp)})
    law = "CHÍNH PHỦ\nSố: 68/2020/NĐ-CP\nNGHỊ ĐỊNH\nĐiều 1. Phạm vi điều chỉnh\nNghị định này quy định ngưỡng doanh thu."
    r = svc2.summarize_legal([law], verify=False)
    check_("thay thế bởi Nghị định 141/2026/NĐ-CP" in (r.get("status_input") or ""),
           f"summarize_legal lấy tình trạng hiệu lực từ kho: {r.get('status_input')}")
    rv = r.get("review") or {}
    check_(rv.get("required") and any("chưa được huấn luyện cho văn bản pháp luật" in x for x in rv["reasons"]),
           "pháp luật: luôn cần người duyệt; báo model chưa được huấn luyện cho văn bản pháp luật")
    from summ_agent.verify import build_review
    rb = build_review("summarize", v_new)
    check_(rb["required"] and rb["items"] and rb["items"][0]["type"] == "faithful",
           f"review: bản trượt chỉ ra đúng câu cần xem ({rb['items'][0]['sentence'][:40]}...)")
    check_(not build_review("summarize", {"passed": True, "failed": []})["required"], "review: bản đạt không cần duyệt")
    FakeSystemOne.up = True
    st = svc_nc.decider_status()
    check_(st["configured"] and st["healthy"] and st["model"] == "fake-system-one", f"decider_status: {st}")
    body = GOOD.split("</think>")[1].strip()
    r = svc_nc.check_summary([DOC], body)
    check_(r["kind"] == "summarize" and r["verification"]["passed"] and not r["review"]["required"],
           "check_summary: bản tóm tắt có sẵn, đúng -> đạt, không cần duyệt")
    r = svc_nc.check_summary([DOC], BAD.split("</think>")[1].strip())
    check_(not r["verification"]["passed"] and r["verification"]["failed"] == ["faithful"]
           and any(i["type"] == "faithful" and "xử phạt" in i["sentence"] for i in r["review"]["items"]),
           f"check_summary: câu đảo phủ định bị chỉ ra ({r['review']['items'][:1]})")
    FakeSystemOne.up = False
    r = svc_nc.check_summary([DOC], body)
    check_(r["verification"]["passed"] and r["review"]["required"] and "System One" in r["review"]["reasons"][0],
           "check_summary: System One không trả lời -> vẫn trả kết quả, ghi rõ chưa kiểm trung thực")
    FakeSystemOne.up = True
    print("summ_infer (System One): all checks passed")


if __name__ == "__main__":
    main()
