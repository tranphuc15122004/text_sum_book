"""Tiến độ sinh đầu ra của run_all.sh / run_folder.py: số file xong / tổng, tốc độ, thời gian còn lại.

  python3 check_progress.py qwen8b_thang11                   # mọi chế độ (short, len, full) x mọi bộ
  python3 check_progress.py qwen8b_thang11 qwen4b_thang11    # nhiều model
  python3 check_progress.py qwen8b_thang11 --watch 60        # cập nhật mỗi 60 giây (Ctrl+C để thoát)
  python3 check_progress.py --dir data_sum/qwen8b_cpt_ft_pro_grpo_thang11_nodetok   # một thư mục bất kỳ

Tốc độ = số file được ghi trong --window phút gần nhất (mặc định 10).
"""
import argparse
import json
import os
import time
from pathlib import Path

E = Path(os.getenv("E", "/workspace/storage-shared/nlp/users/dungdx4/textsum_platform_eval"))
MODES = ("short", "len", "full")


def n_txt(d: Path) -> int:
    try:
        return sum(1 for e in os.scandir(d) if e.name.endswith(".txt") and e.is_file())
    except FileNotFoundError:
        return 0


def recent(d: Path, since: float) -> int:
    try:
        return sum(1 for e in os.scandir(d) if e.name.endswith(".txt") and e.stat().st_mtime >= since)
    except FileNotFoundError:
        return 0


def n_err(log: Path) -> tuple[int, int]:
    """(số dòng log, số bản không đạt kiểm chứng) từ <thư mục>_results.jsonl."""
    if not log.exists():
        return 0, 0
    n = bad = 0
    with open(log, encoding="utf-8") as f:
        for line in f:
            n += 1
            try:
                bad += json.loads(line).get("passed") is False
            except json.JSONDecodeError:
                pass
    return n, bad


def fmt_eta(sec: float) -> str:
    if sec <= 0:
        return "-"
    h, m = divmod(int(sec) // 60, 60)
    return f"{h}g{m:02d}" if h else f"{m}p"


def report(dirs: list[tuple[str, Path]], window: int):
    since = time.time() - window * 60
    raw = {ds.name: n_txt(ds) for ds in (E / "data_raw").iterdir() if ds.is_dir()}
    print(f"{'thư mục':<34}{'bộ':<12}{'xong':>8}{'tổng':>8}{'%':>6}{'tốc độ/ph':>11}{'còn lại':>9}{'không đạt':>11}")
    tot_done = tot_all = 0
    for label, base in dirs:
        if not base.exists():
            print(f"{label:<34}(chưa có thư mục)")
            continue
        for ds in sorted(p.name for p in base.iterdir() if p.is_dir()):
            if ds not in raw:
                continue
            d = base / ds
            done, total = n_txt(d), raw[ds]
            rate = recent(d, since) / window
            n_log, bad = n_err(base / f"{ds}_results.jsonl")
            left = total - done
            eta = fmt_eta(left / rate * 60) if rate > 0 and left > 0 else ("xong" if left <= 0 else "đứng yên")
            print(f"{label:<34}{ds:<12}{done:>8}{total:>8}{100 * done / max(1, total):>5.0f}%{rate:>11.1f}{eta:>9}"
                  f"{(f'{bad}/{n_log}' if n_log else '-'):>11}")
            tot_done += done
            tot_all += total
    if tot_all:
        print(f"{'TỔNG':<46}{tot_done:>8}{tot_all:>8}{100 * tot_done / tot_all:>5.0f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", help="NAME đã dùng với run_all.sh (vd qwen8b_thang11)")
    ap.add_argument("--dir", nargs="*", default=[], help="thư mục model bất kỳ trong data_sum (đường dẫn tuyệt đối hoặc tương đối E)")
    ap.add_argument("--modes", nargs="*", default=list(MODES))
    ap.add_argument("--window", type=int, default=10, help="phút để tính tốc độ")
    ap.add_argument("--watch", type=int, default=0, help="cập nhật mỗi N giây")
    a = ap.parse_args()
    dirs = [(f"{n}_{m}", E / "data_sum" / f"{n}_{m}") for n in a.names for m in a.modes]
    dirs += [(Path(d).name, Path(d) if os.path.isabs(d) else E / d) for d in a.dir]
    if not dirs:
        ap.error("cần ít nhất một NAME hoặc --dir")
    while True:
        if a.watch:
            os.system("clear")
            print(time.strftime("%H:%M:%S"))
        report(dirs, a.window)
        if not a.watch:
            break
        time.sleep(a.watch)


if __name__ == "__main__":
    main()
