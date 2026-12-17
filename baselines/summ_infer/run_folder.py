"""Tóm tắt cả thư mục .txt bằng SummService để thử / so model (vd 4B với 8B) cho sách hoặc văn bản pháp luật.

    python run_folder.py --kind sach  --in_dir <thư mục sách .txt>  --sizes 4b 8b --out out_book
    python run_folder.py --kind legal --in_dir bench_docs/vbpl      --sizes 4b 8b --out out_legal
    python run_folder.py --kind summ  --in_dir <...> --style journalism --request "từ 3 đến 5 câu" --sizes 8b

Ghi <out>/<size>/<tên file>.txt (bản tóm tắt) và <out>/<size>/results.jsonl (độ trễ, kiểm chứng, đường xử lý...).
Chạy lại thì bỏ qua file đã có. Có --sizes thì KHÔNG chuyển sang model khác khi model đó lỗi (so sánh cho đúng). Sách: --max_syl (mặc định 6000) = độ dài đưa nguyên vào model, dài hơn mới chia đoạn.
Văn bản pháp luật dạng VĂN XUÔI thường (không phải khuôn Markdown của summarize_legal), độ dài theo bản tham chiếu:
    python run_folder.py --kind summ --style administrative --in_dir data_raw/legal --ref_dir data_ref/legal_sum \
        --out_dir data_sum/<model>/legal --server http://localhost:8180 --model summ-8b
Gọi thẳng một server (không cần models.json), ghi PHẲNG vào một thư mục (giống summarize_folder.py của summ_agent_rl):
    python run_folder.py --kind legal --in_dir data_raw/legal --out_dir data_sum/<tên model>/legal \
        --server http://localhost:8180 --model summ-8b [--reasoning_effort low  (gpt-oss)]
Chấm sách theo thước đo Book: summ_agent_rl/scripts/book_len_analyze.py --pred_dir <out>/<size> ...
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import tempfile
from collections import Counter
from pathlib import Path

from summ_agent.service import SummService


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=["sach", "legal", "summ"], default=None,
                    help="bỏ trống: tự đoán từ tên thư mục (legal / book|sach -> sach, còn lại summ)")
    ap.add_argument("--in_dir", required=True)
    ap.add_argument("--out", default=None, help="ghi <out>/<size>/... (so nhiều model)")
    ap.add_argument("--out_dir", default=None, help="ghi phẳng <out_dir>/<file> (một model)")
    ap.add_argument("--server", default=None, help="gọi thẳng server này thay vì models.json, vd http://localhost:8180")
    ap.add_argument("--model", default=None, help="tên model trên server (--served-model-name), vd summ-8b")
    ap.add_argument("--reasoning_effort", default=None)
    ap.add_argument("--sizes", nargs="+", default=[None], help="cỡ model trong models.json; bỏ trống = mặc định")
    ap.add_argument("--config", default="models.json")
    ap.add_argument("--max_syl", type=int, default=None,
                    help="văn bản dài hơn mới chia đoạn; mặc định sach 6000, summ theo models.json (4000)")
    ap.add_argument("--no_chunk", action="store_true",
                    help="KHÔNG chia đoạn: đưa nguyên văn bản vào model như summarize_folder.py của summ_agent_rl "
                         "(vượt --max-model-len thì báo lỗi file đó)")
    ap.add_argument("--no_detok", action="store_true",
                    help="giữ nguyên dạng model sinh (không gộp dấu câu 'Hiếu , người' -> 'Hiếu, người', không bỏ '_'): "
                         "dùng khi bản tham chiếu cũng ở dạng đã tách từ (VietNews...) và chấm bằng BARTScore / so với "
                         "đầu ra của summarize_folder.py")
    ap.add_argument("--mbr", type=int, default=0,
                    help="sinh N bản (1 greedy + N-1 lấy mẫu), chọn bản đồng thuận ROUGE-2 cao nhất (kind summ / sach); "
                         "thường +0.5-1.5 ROUGE-2 với model nhỏ, chậm hơn ~N lần")
    ap.add_argument("--workers", type=int, default=16,
                    help="số văn bản gửi server cùng lúc (vLLM tự gom batch); 1 = tuần tự như cũ")
    ap.add_argument("--verbose", action="store_true", help="in từng file (mặc định in mỗi 100 file)")
    ap.add_argument("--no_verify", action="store_true", help="tắt kiểm chứng + sinh lại (giống summarize_folder.py)")
    ap.add_argument("--template", default="auto", help="legal: auto | tong_quan | theo_dieu | sua_doi")
    ap.add_argument("--style", default=None)
    ap.add_argument("--request", default="")
    ap.add_argument("--ref_dir", default=None, help="summ / sach: thư mục bản tham chiếu cùng tên file -> yêu cầu độ dài theo "
                    "từng file 'Độ dài yêu cầu: a-b từ', [a, b] = N(1 ± len_tol), N = số âm tiết tham chiếu (như summarize_folder.py)")
    ap.add_argument("--len_tol", type=float, default=0.15)
    ap.add_argument("--ref_lines", choices=["all", "first"], default="all",
                    help="đếm độ dài tham chiếu trên cả file (như summarize_folder.py) hay chỉ dòng đầu "
                         "(như script chấm ViM: raw_sum = lines_sum[0])")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if not (a.out or a.out_dir):
        ap.error("cần --out hoặc --out_dir")
    if a.kind is None:
        low = a.in_dir.lower()
        a.kind = "legal" if "legal" in low or "luat" in low else ("sach" if "book" in low or "sach" in low else "summ")
        print(f"--kind tự đoán: {a.kind}")
    if a.no_detok and not a.server:  # tắt detokenize cho mọi model trong models.json (ghi cấu hình tạm)
        base = json.load(open(a.config, encoding="utf-8"))
        for m in base.get("models", {}).values():
            m["detokenize"] = False
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(base, tmp, ensure_ascii=False)
        tmp.close()
        a.config = tmp.name
    if a.server:  # cấu hình tạm: một model, giữ verify / long_doc của models.json nếu có
        base = json.load(open(a.config, encoding="utf-8")) if Path(a.config).exists() else {}
        m = {"server": a.server, "model": a.model or "summ", "structured": True, "legal": True}
        if a.reasoning_effort:
            m["reasoning_effort"] = a.reasoning_effort
        if a.no_detok:
            m["detokenize"] = False
        cfg = {k: v for k, v in base.items() if k not in ("models", "default", "fallback")}
        cfg.update(models={"x": m}, default="x", fallback=[])
        tmp = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8")
        json.dump(cfg, tmp, ensure_ascii=False)
        tmp.close()
        a.config, a.sizes = tmp.name, ["x"]
    svc = SummService(a.config)
    files = sorted(Path(a.in_dir).glob("*.txt"))[: a.limit or None]
    long_doc = False if a.no_chunk else ({"max_syllables": a.max_syl} if a.max_syl else
                                          ({"max_syllables": 6000} if a.kind == "sach" else None))
    extra = {"verify": False} if a.no_verify else {}
    sum_extra = {**extra, **({"mbr": {"n": a.mbr}} if a.mbr > 1 else {})}
    print(f"kind={a.kind} | chia đoạn: {'tắt' if long_doc is False else (long_doc or 'mặc định models.json')}"
          f" | kiểm chứng: {'tắt' if a.no_verify else 'bật'} | detokenize: {'tắt' if a.no_detok else 'bật'} | mbr: {a.mbr or 'tắt'} | độ dài theo tham chiếu: {'có' if a.ref_dir else 'KHÔNG'}")
    for size in a.sizes:
        od = Path(a.out_dir) if a.out_dir else Path(a.out) / (size or "default")
        od.mkdir(parents=True, exist_ok=True)
        stat, lat, devs = Counter(), [], []
        logf = (od.parent / f"{od.name}_results.jsonl") if a.out_dir else od / "results.jsonl"  # out_dir: chỉ chứa .txt
        todo = [f for f in files if not (od / f.name).exists()]
        print(f"   {len(files) - len(todo)} file đã có (bỏ qua), {len(todo)} file cần chạy, {a.workers} luồng song song")

        def one(f):
            t = f.read_text(encoding="utf-8")
            req, n_ref, multi = a.request, None, False
            ref = Path(a.ref_dir) / f.name if a.ref_dir else None
            if ref and ref.exists():
                rl = [l for l in ref.read_text(encoding="utf-8").splitlines() if l.strip()]
                multi = len(rl) > 1
                n_ref = len((rl[:1] if a.ref_lines == "first" else rl and [" ".join(rl)] or [""])[0].split())
                lo, hi = max(1, round(n_ref * (1 - a.len_tol))), max(1, round(n_ref * (1 + a.len_tol)))
                req = f"Độ dài yêu cầu: {lo}-{hi} từ"
            if a.kind == "sach":
                r = svc.summarize([t], style="sach", request=req, size=size, allow_fallback=size is None,
                                  long_doc=long_doc, **sum_extra)
            elif a.kind == "legal":
                r = svc.summarize_legal([t], size=size, allow_fallback=size is None, template=a.template,
                                        long_doc=long_doc, **extra)
            else:
                r = svc.summarize([t], style=a.style, request=req, size=size, allow_fallback=size is None,
                                  long_doc=long_doc, **sum_extra)
            (od / f.name).write_text(r.get("summary", ""), encoding="utf-8")  # ghi ngay: ngắt giữa chừng không mất
            return t, r, n_ref, multi, ref is not None and not ref.exists()

        done = 0
        with open(logf, "a", encoding="utf-8") as log, ThreadPoolExecutor(max(1, a.workers)) as ex:
            futs = {ex.submit(one, f): f for f in todo}
            for fu in as_completed(futs):
                f = futs[fu]
                done += 1
                try:
                    t, r, n_ref, multi, no_ref = fu.result()
                except Exception as e:  # noqa: BLE001
                    stat["lỗi"] += 1
                    print(f"  {f.name}: LỖI {e}")
                    continue
                stat["tham chiếu nhiều dòng"] += multi
                stat["không có tham chiếu"] += no_ref
                v = r.get("verification") or {}
                rec = {"file": f.name, "model": r.get("model_size"), "latency_s": r.get("latency_s"),
                       "passed": v.get("passed"), "failed": v.get("failed"), "long_doc": bool(r.get("long_doc")),
                       "n_syl_in": len(t.split()), "n_syl_out": len(r.get("summary", "").split()), "n_syl_ref": n_ref}
                if n_ref:
                    rec["len_dev"] = rec["n_syl_out"] - n_ref
                    devs.append((abs(rec["len_dev"]), rec["long_doc"]))
                if a.kind == "legal" and r.get("legal"):
                    rec["bad_refs"] = len(r["legal"].get("bad_refs") or [])
                log.write(json.dumps(rec, ensure_ascii=False) + "\n")
                log.flush()
                stat["đạt" if v.get("passed") else "không đạt"] += 1
                stat["chia đoạn"] += rec["long_doc"]
                stat["trích dẫn sai"] += rec.get("bad_refs", 0)
                lat.append(r.get("latency_s") or 0)
                if a.verbose or done % 100 == 0 or done == len(todo):
                    print(f"  [{size}] {done}/{len(todo)} {f.name}: {rec['n_syl_in']} -> {rec['n_syl_out']} âm tiết, "
                          f"{rec['latency_s']}s, kiểm chứng {'đạt' if v.get('passed') else v.get('failed')}", flush=True)
        print(f"== {size}: {dict(stat)}, độ trễ TB {sum(lat) / max(1, len(lat)):.1f}s -> {od}")
        if devs:  # chỉ các file chạy lần này; chấm đầy đủ bằng script chấm của bạn trên cả thư mục
            ch = [d for d, l in devs if l]
            nc = [d for d, l in devs if not l]
            print(f"   lệch độ dài |out - ref| TB: {sum(d for d, _ in devs) / len(devs):.1f} âm tiết ({len(devs)} file)"
                  + (f"; có chia đoạn {sum(ch) / len(ch):.1f} ({len(ch)} file)" if ch else "")
                  + (f"; không chia {sum(nc) / len(nc):.1f} ({len(nc)} file)" if nc else ""))


if __name__ == "__main__":
    main()
