#!/usr/bin/env python3
"""Build a frozen multi-split evaluation manifest (`manifest.json`) once per benchmark.

Ensures zero duplicate inference across phases by assigning multi-role tags
(e.g., `mode2_sequential`, `mode1_intro`, `mode3_aspect`, `mode4_query`) on the
same stratified book sample.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

try:
    from benchmarks.safe_baselines.metrics import build_book_profile, sha256_text
except ImportError:
    from metrics import build_book_profile, sha256_text

REPO_ROOT = Path(__file__).resolve().parents[2]

MIN_WORDS = 100  # same threshold as the SAFE dev-subset cleaning (doc/Phân tích dữ liệu NLP.docx)
BUCKET_ORDER = ["<4K", "4K-16K", "16K-32K", "32K-128K", ">128K"]


def _filename_priority(path: Path) -> tuple[int, int, str]:
    """Prefer canonical names over copies such as `x.1.txt` / `x-checkpoint.txt`."""
    name = path.name
    is_copy = int(".1." in name or "checkpoint" in name.lower() or "copy" in name.lower())
    return (is_copy, len(name), name)


DEFAULT_NONFICTION_ASPECTS = [
    "Luận điểm & tư duy cốt lõi",
    "Bài học / quy trình áp dụng thực tế",
    "Sai lầm hoặc rủi ro cần tránh",
    "Ví dụ hoặc dẫn chứng tiêu biểu",
]
DEFAULT_CUSTOM_ASPECTS = DEFAULT_NONFICTION_ASPECTS

DEFAULT_FICTION_ASPECTS = [
    "Tuyến nhân vật & động cơ",
    "Xung đột & diễn biến trung tâm",
    "Bước ngoặt cốt truyện",
    "Thông điệp & giá trị nghệ thuật",
]

_ANTHOLOGY_NAME_RE = re.compile(
    r"(cau-do|câu\s*đố|tuyen-tap-tho|tuyển\s*tập\s*thơ|10-van-cau-hoi|hoi-dap|bai-thuoc|bài\s*thuốc|danh-ngon|tu-dien)",
    re.I,
)
_DIALOGUE_LINE_RE = re.compile(r'^\s*(?:[-–—]\s+[A-ZÀ-Ỹa-zà-ỹ]|[“"«])')
_FICTION_CUE_RE = re.compile(
    r"\b(tiểu thuyết|truyện ngắn|nàng|chàng|hắn|lão|nhân vật|cô gái|anh chàng|thám tử|án mạng)\b",
    re.I,
)
_NONFICTION_CUE_RE = re.compile(
    r"\b(nguyên tắc|chiến lược|kinh doanh|tài chính|lịch sử|khoa học|phương pháp|quản lý|kỹ năng|"
    r"nghiên cứu|tâm lý|bài học|nguyên liệu|thực đơn|chế độ dinh dưỡng|luận đề|tài liệu tham khảo)\b",
    re.I,
)
_FRONT_BACK_RE = re.compile(
    r"(?im)(^\s*(?:mục lục|lời cảm ơn|lời nói đầu|lời giới thiệu|lời bạt|tài liệu tham khảo|phụ lục)\b|"
    r"nhà xuất bản|bản quyền|isbn|tải ebook|chia sẻ ebook)",
)


def infer_book_genre(text: str, book_name: str = "") -> str:
    """Classify a book into `anthology`, `fiction`, or `non_fiction` using the canonical BookIndexer heuristic."""
    try:
        from src.indexing.indexer import _infer_genre as _canonical_infer_genre

        return _canonical_infer_genre(text, book_name)
    except Exception:
        if _ANTHOLOGY_NAME_RE.search(book_name):
            return "anthology"
        lines = [ln.strip() for ln in text[:30000].splitlines() if ln.strip()]
        if len(lines) >= 20:
            short_lines = sum(1 for ln in lines[:120] if len(ln.split()) <= 10)
            numbered_q = sum(1 for ln in lines[:120] if re.match(r"^(?:câu\s+)?\d+[.:)]", ln, re.I))
            if short_lines / min(len(lines), 120) >= 0.72 and numbered_q >= 8:
                return "anthology"
        sample = text[:50000]
        sample_lines = [ln for ln in sample.splitlines() if ln.strip()]
        dialogue_hits = sum(1 for ln in sample_lines if _DIALOGUE_LINE_RE.match(ln))
        dialogue_ratio = dialogue_hits / max(1, len(sample_lines))
        fic_score = len(_FICTION_CUE_RE.findall(sample)) + (8 if dialogue_ratio >= 0.14 else 0)
        nonfic_score = len(_NONFICTION_CUE_RE.findall(sample))
        return "fiction" if fic_score > nonfic_score else "non_fiction"


def detect_front_back_matter(text: str) -> bool:
    """Detect whether the text contains front/back matter boilerplate cues."""
    head_tail = text[:15000] + "\n" + text[-10000:]
    return bool(_FRONT_BACK_RE.search(head_tail))


def _read_pdf_file(path: Path) -> tuple[str, int, str]:
    """Extract per-page text from a PDF if `fitz` or `pypdf` is available."""
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(path))
        pages = [doc[i].get_text("text") or "" for i in range(len(doc))]
        page_count = len(doc)
        doc.close()
    except Exception:
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(path))
            pages = [(p.extract_text() or "") for p in reader.pages]
            page_count = len(pages)
        except Exception:
            return "", 0, "pdf_unavailable"

    total_chars = sum(len(p.strip()) for p in pages)
    fmt = "pdf_text" if page_count > 0 and (total_chars / page_count) >= 40 else "pdf_scan"
    rendered = "\n\n".join(
        f"[Trang {idx + 1}]\n{pg.strip()}" if pg.strip() else f"[Trang {idx + 1}]"
        for idx, pg in enumerate(pages)
    )
    return rendered.strip(), page_count, fmt


def _stratified_select(
    items: list[dict[str, Any]],
    limit: int,
    seed: int,
) -> list[dict[str, Any]]:
    if limit <= 0 or limit >= len(items):
        return sorted(items, key=lambda x: x["est_tokens"])

    rng = random.Random(seed)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        by_bucket[it["bucket"]].append(it)
    for lst in by_bucket.values():
        rng.shuffle(lst)

    selected: list[dict[str, Any]] = []
    while len(selected) < limit:
        progressed = False
        for bkt in BUCKET_ORDER:
            if by_bucket[bkt] and len(selected) < limit:
                selected.append(by_bucket[bkt].pop())
                progressed = True
        if not progressed:
            break
    return sorted(selected, key=lambda x: x["est_tokens"])


def _load_excluded_book_ids(
    exclude_paths: list[Path] | None = None,
    auto_exclude_dev: bool = True,
) -> set[str]:
    """Load `book_id` stems to exclude (e.g., `dev` / `filter_test` splits from 30MB survey)."""
    import csv
    import io

    excluded: set[str] = set()
    paths: list[Path] = list(exclude_paths or [])
    default_txt = Path(__file__).resolve().parent / "dev_excluded_ids.txt"
    if auto_exclude_dev and default_txt.exists() and default_txt not in paths:
        paths.append(default_txt)
    default_zip = REPO_ROOT / "server_artifacts" / "sample_data_30mb.zip"
    if auto_exclude_dev and default_zip.exists() and default_zip not in paths:
        paths.append(default_zip)

    for p in paths:
        if not p.exists():
            continue
        suf = p.suffix.lower()
        if suf == ".zip":
            with zipfile.ZipFile(p) as zf:
                for entry in ("repo_data/dataset_manifest_30mb.csv", "repo_data/dev_subset_manifest.csv"):
                    if entry not in zf.namelist():
                        continue
                    rows = csv.DictReader(io.StringIO(zf.read(entry).decode("utf-8", errors="replace")))
                    for row in rows:
                        sp = (row.get("split") or "").strip().lower()
                        if "dev_subset" in entry or sp in ("dev", "filter_test"):
                            fname = row.get("filename") or row.get("rel_path") or row.get("book_id") or ""
                            if fname:
                                excluded.add(Path(fname).stem)
        elif suf == ".csv":
            with p.open("r", encoding="utf-8-sig", newline="") as f:
                for row in csv.DictReader(f):
                    sp = (row.get("split") or "").strip().lower()
                    if not sp or sp in ("dev", "filter_test"):
                        fname = row.get("filename") or row.get("rel_path") or row.get("book_id") or ""
                        if fname:
                            excluded.add(Path(fname).stem)
        elif suf == ".json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            for b in obj.get("books", []):
                if b.get("book_id"):
                    excluded.add(str(b["book_id"]))
        else:
            for line in p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s and not s.startswith("#"):
                    excluded.add(Path(s).stem)
    return excluded


def _word_5gram_sketch(text: str, max_words: int = 5000, k: int = 64) -> set[int]:
    """Return bottom-k 64-bit hashes of word 5-grams for O(N) near-duplicate detection."""
    import zlib

    words = text.lower().split()[:max_words]
    if len(words) < 5:
        return set()
    # Stride by 2 to halve work while preserving overlap sensitivity; pack two 32-bit hashes into 64 bits.
    hashes = {
        (zlib.crc32(" ".join(words[i : i + 3]).encode("utf-8")) << 32)
        | zlib.crc32(" ".join(words[i + 2 : i + 5]).encode("utf-8"))
        for i in range(0, len(words) - 4, 2)
    }
    if len(hashes) <= k:
        return hashes
    return set(sorted(hashes)[:k])


def _load_split_books(
    split_name: str,
    dir_path: Path | None,
    zip_path: Path | None,
    limit: int,
    seed: int,
    extract_root: Path,
    include_pdf: bool = False,
    excluded_ids: set[str] | None = None,
) -> list[tuple[dict[str, Any], str]]:
    files: list[Path] = []
    if dir_path and dir_path.exists():
        files = sorted(dir_path.rglob("*.txt"))
        if include_pdf:
            files.extend(sorted(dir_path.rglob("*.pdf")))
    elif zip_path and zip_path.exists():
        target = extract_root / split_name.lower()
        if not target.exists():
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path) as zf:
                for member in zf.infolist():
                    if member.filename.endswith(".txt") and not member.is_dir():
                        zf.extract(member, target)
        files = sorted(target.rglob("*.txt"))
    else:
        return []

    profiles: list[dict[str, Any]] = []
    texts_by_id: dict[str, str] = {}
    root = dir_path if (dir_path and dir_path.exists()) else extract_root / split_name.lower()
    stats = {"scanned": 0, "hidden": 0, "excluded_dev": 0, "bad_encoding": 0, "too_short": 0, "duplicate": 0, "near_duplicate": 0}
    by_hash: dict[str, list[tuple[Path, str, str, int | None]]] = defaultdict(list)
    excl = excluded_ids or set()
    for p in files:
        stats["scanned"] += 1
        try:
            rel_parts = p.relative_to(root).parts
        except ValueError:
            rel_parts = p.parts[-1:]
        # `.ipynb_checkpoints/` and other hidden folders/files hold copies, never real books.
        if any(part.startswith(".") for part in rel_parts):
            stats["hidden"] += 1
            continue
        if p.stem in excl:
            stats["excluded_dev"] += 1
            continue

        if p.suffix.lower() == ".pdf":
            text, page_count, input_fmt = _read_pdf_file(p)
            if input_fmt == "pdf_unavailable":
                stats["bad_encoding"] += 1
                continue
            if input_fmt == "pdf_scan" and not text.strip():
                text = f"[PDF Scan: {p.name}, {page_count} trang]"
            norm_key = sha256_text(f"pdf:{p.name}:{page_count}:{' '.join(text.split())}")
            by_hash[norm_key].append((p, text, input_fmt, page_count))
            continue

        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            stats["bad_encoding"] += 1
            continue
        if "\ufffd" in text:
            stats["bad_encoding"] += 1
            continue
        text = text.strip()
        if len(text.split()) < MIN_WORDS:
            stats["too_short"] += 1
            continue
        by_hash[sha256_text(" ".join(text.split()))].append((p, text, "txt", None))

    sketches: list[tuple[int, set[int]]] = []
    inv_index: dict[int, list[int]] = defaultdict(list)
    for items in by_hash.values():
        items.sort(key=lambda it: _filename_priority(it[0]))
        stats["duplicate"] += len(items) - 1
        p, text, input_fmt, page_count = items[0]
        wc = len(text.split())
        sketch = _word_5gram_sketch(text)
        if sketch:
            cand_hits: Counter[int] = Counter()
            for h_val in sketch:
                for prev_idx in inv_index.get(h_val, ()):
                    cand_hits[prev_idx] += 1
            is_near_dup = False
            for prev_idx, shared in cand_hits.items():
                if shared >= 16:
                    prev_wc, prev_s = sketches[prev_idx]
                    if min(wc, prev_wc) / max(1, max(wc, prev_wc)) >= 0.80:
                        if len(sketch & prev_s) / max(1, len(sketch | prev_s)) >= 0.80:
                            is_near_dup = True
                            break
            if is_near_dup:
                stats["near_duplicate"] += 1
                continue
            cur_idx = len(sketches)
            sketches.append((wc, sketch))
            for h_val in sketch:
                inv_index[h_val].append(cur_idx)
        prof = build_book_profile(text, p.name, split=split_name, book_path=str(p))
        prof["input_format"] = input_fmt
        prof["page_count"] = page_count
        prof["genre"] = infer_book_genre(text, p.name)
        prof["structure_type"] = "chaptered" if prof["has_chapters"] else "flat"
        prof["has_front_back_matter"] = detect_front_back_matter(text)
        profiles.append(prof)
        texts_by_id[prof["book_id"]] = text
    print(f"[manifest] {split_name} clean-up: {stats} -> {len(profiles)} usable books")

    chosen = _stratified_select(profiles, limit=limit, seed=seed)
    return [(prof, texts_by_id[prof["book_id"]]) for prof in chosen]


def _pick_stratified_ids(
    pool: list[dict[str, Any]],
    limit: int,
    bucket_order: list[str],
    balance_by_genre: bool = False,
) -> set[str]:
    """Select up to `limit` book_ids evenly across `bucket_order` (and genres if requested)."""
    if limit <= 0 or not pool:
        return set()
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for b in pool:
        by_bucket[b["bucket"]].append(b)
    for lst in by_bucket.values():
        # Prefer chaptered non-anthology books deterministically within each bucket
        lst.sort(key=lambda x: (x.get("genre") == "anthology", not x.get("has_chapters"), x.get("est_tokens", 0)))

    chosen: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    genre_toggle = 0
    while len(chosen) < limit:
        progressed = False
        for bkt in bucket_order:
            cand_list = by_bucket[bkt]
            if not cand_list or len(chosen) >= limit:
                continue
            pick_idx = 0
            if balance_by_genre:
                want = "fiction" if genre_toggle % 2 == 0 else "non_fiction"
                for idx, item in enumerate(cand_list):
                    if item.get("genre") == want:
                        pick_idx = idx
                        break
                genre_toggle += 1
            picked = cand_list.pop(pick_idx)
            chosen.append(picked)
            chosen_ids.add(picked["book_id"])
            progressed = True
        if not progressed:
            break
    return chosen_ids


def _tag_roles(books: list[dict[str, Any]], probes_data: dict[str, Any] | None = None) -> None:
    """Attach 2D-stratified multi-role flags and probe metadata across all splits."""
    external_probes = (probes_data or {}).get("books", {})

    # Apply metadata overrides from probes.json first (such as explicit genre labels).
    for b in books:
        ext = external_probes.get(b["book_id"], {})
        if ext.get("genre"):
            b["genre"] = ext["genre"]

    safe_books = [b for b in books if b["split"] == "SAFE"]
    controv_books = [b for b in books if b["split"] == "CONSTROVERSIAL"]
    pdf_books = [b for b in books if b["split"] == "PDF_EVAL"]

    # Mode 1 (`intro`): 20 SAFE stratified across all 5 buckets balancing Fiction & Non-fiction + 5 CONSTROVERSIAL.
    safe_non_anth = [b for b in safe_books if b.get("genre") != "anthology"]
    mode1_ids = _pick_stratified_ids(safe_non_anth or safe_books, 20, BUCKET_ORDER, balance_by_genre=True)
    mode1_ids |= _pick_stratified_ids(controv_books, 5, BUCKET_ORDER, balance_by_genre=True)

    # Mode 3 (`aspect`): 15 SAFE across 4K-16K .. >128K prioritizing chaptered non-anthology books + 5 CONSTROVERSIAL.
    long_buckets = ["4K-16K", "16K-32K", "32K-128K", ">128K"]
    mode3_pool = [b for b in safe_non_anth if b["bucket"] in long_buckets and b["has_chapters"]]
    if len(mode3_pool) < 15:
        seen = {b["book_id"] for b in mode3_pool}
        mode3_pool.extend(b for b in safe_non_anth if b["bucket"] in long_buckets and b["book_id"] not in seen)
    if len(mode3_pool) < 15:
        seen = {b["book_id"] for b in mode3_pool}
        mode3_pool.extend(b for b in safe_books if b["book_id"] not in seen)
    mode3_ids = _pick_stratified_ids(mode3_pool, 15, long_buckets, balance_by_genre=False)
    mode3_ids |= _pick_stratified_ids(controv_books, 5, BUCKET_ORDER, balance_by_genre=False)
    mode3_ids |= {b["book_id"] for b in pdf_books[:2] if b.get("input_format") != "pdf_scan"}

    for b in books:
        bid = b["book_id"]
        ext = external_probes.get(bid, {})
        roles: list[str] = ["generic_seq"]
        if b["split"] in ("SAFE", "CONSTROVERSIAL", "PDF_EVAL") or ext.get("mode2"):
            roles.append("mode2_sequential")
        if ext.get("mode1") or bid in mode1_ids:
            roles.append("mode1_intro")
        if ext.get("mode3") or bid in mode3_ids:
            roles.append("mode3_aspect")
        if ext.get("queries"):
            roles.append("mode4_query")

        b["roles"] = roles
        b["spoiler_keywords"] = ext.get("spoiler_keywords", [])
        default_aspects = DEFAULT_FICTION_ASPECTS if b.get("genre") == "fiction" else DEFAULT_NONFICTION_ASPECTS
        b["custom_aspects"] = ext.get("custom_aspects") or (list(default_aspects) if "mode3_aspect" in roles else [])
        b["aspect_evidence"] = ext.get("aspect_evidence", [])
        b["gold_key_facts"] = ext.get("gold_key_facts", [])
        b["queries"] = ext.get("queries", [])


def build_manifest(
    out_dir: Path,
    safe_dir: Path | None,
    safe_zip: Path | None,
    controversial_dir: Path | None,
    unsafe_dir: Path | None,
    safe_limit: int,
    controversial_limit: int,
    unsafe_limit: int,
    seed: int,
    probes_json: Path | None = None,
    pdf_dir: Path | None = None,
    pdf_limit: int = 8,
    exclude_manifests: list[Path] | None = None,
    auto_exclude_dev: bool = True,
) -> dict[str, Any]:
    """Create `manifest.json` and cache one immutable `artifacts/books/<book_id>.json` per book."""
    out_dir.mkdir(parents=True, exist_ok=True)
    books_meta_dir = out_dir / "artifacts" / "books"
    books_meta_dir.mkdir(parents=True, exist_ok=True)
    extract_root = out_dir / "_extracted_books"
    excluded_ids = _load_excluded_book_ids(exclude_manifests, auto_exclude_dev=auto_exclude_dev)
    if excluded_ids:
        print(f"[manifest] Excluding {len(excluded_ids)} dev/filter_test book IDs for held-out isolation.")

    all_entries: list[dict[str, Any]] = []
    splits = [
        ("SAFE", safe_dir, safe_zip, safe_limit, False),
        ("CONSTROVERSIAL", controversial_dir, None, controversial_limit, False),
        ("PDF_EVAL", pdf_dir, None, pdf_limit, True),
        ("UNSAFE", unsafe_dir, None, unsafe_limit, False),
    ]
    for split_name, d_path, z_path, lim, include_pdf in splits:
        if split_name != "SAFE" and (not d_path or not d_path.exists()):
            continue
        loaded = _load_split_books(
            split_name, d_path, z_path, lim, seed, extract_root,
            include_pdf=include_pdf, excluded_ids=excluded_ids,
        )
        if split_name == "SAFE" and not loaded:
            raise FileNotFoundError(
                f"No SAFE books found (safe_dir={d_path}, safe_zip={z_path}). Pass --safe-dir to the real data folder."
            )
        print(f"[manifest] {split_name}: {len(loaded)} books selected from {d_path or z_path}")
        for prof, _text in loaded:
            # Write full book profile once (includes excerpts + toc for offline judging/recompute).
            (books_meta_dir / f"{prof['book_id']}.json").write_text(
                json.dumps(prof, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            # Keep compact entry in manifest.json (omit verbose excerpts to keep manifest readable).
            compact = {k: v for k, v in prof.items() if not k.endswith("_excerpt")}
            compact["profile_path"] = str(books_meta_dir / f"{prof['book_id']}.json")
            all_entries.append(compact)

    probes_data = json.loads(probes_json.read_text(encoding="utf-8")) if probes_json and probes_json.exists() else None
    _tag_roles(all_entries, probes_data)

    manifest = {
        "version": "booksum_manifest_v2",
        "seed": seed,
        "excluded_dev_count": len(excluded_ids),
        "total_books": len(all_entries),
        "split_counts": dict(Counter(b["split"] for b in all_entries)),
        "bucket_counts": dict(Counter(b["bucket"] for b in all_entries)),
        "genre_counts": dict(Counter(b.get("genre", "unknown") for b in all_entries)),
        "books": all_entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--safe-dir", type=Path, default=None)
    ap.add_argument("--safe-zip", type=Path, default=None, help="Debug-only fallback")
    ap.add_argument("--controversial-dir", type=Path, default=None)
    ap.add_argument("--pdf-dir", type=Path, default=None, help="Optional directory containing PDF/OCR test books")
    ap.add_argument("--unsafe-dir", type=Path, default=None)
    ap.add_argument("--safe-limit", type=int, default=30)
    ap.add_argument("--controversial-limit", type=int, default=10)
    ap.add_argument("--pdf-limit", type=int, default=8)
    ap.add_argument("--unsafe-limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--probes-json", type=Path, default=None, help="Optional JSON defining Mode 1/3/4 probes")
    ap.add_argument("--exclude-manifest", type=Path, action="append", default=[], help="CSV/JSON/TXT manifest of dev books to exclude")
    ap.add_argument("--no-auto-exclude-dev", action="store_true", help="Disable auto-excluding dev books from sample_data_30mb.zip")
    args = ap.parse_args()

    manifest = build_manifest(
        out_dir=args.out_dir,
        safe_dir=args.safe_dir,
        safe_zip=args.safe_zip,
        controversial_dir=args.controversial_dir,
        unsafe_dir=args.unsafe_dir,
        safe_limit=args.safe_limit,
        controversial_limit=args.controversial_limit,
        unsafe_limit=args.unsafe_limit,
        seed=args.seed,
        probes_json=args.probes_json,
        pdf_dir=args.pdf_dir,
        pdf_limit=args.pdf_limit,
        exclude_manifests=args.exclude_manifest,
        auto_exclude_dev=not args.no_auto_exclude_dev,
    )
    print(f"Saved manifest with {manifest['total_books']} books to {args.out_dir / 'manifest.json'}")
    print("Splits :", manifest["split_counts"])
    print("Buckets:", manifest["bucket_counts"])
    print("Genres :", manifest["genre_counts"])


if __name__ == "__main__":
    main()
