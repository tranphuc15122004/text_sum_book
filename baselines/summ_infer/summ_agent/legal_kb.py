"""Kho văn bản pháp luật nội bộ (SQLite) dựng từ bản sao công khai của vbpl.vn.

Nguồn chính: th1nhng0/vietnamese-legal-documents (CC BY 4.0, thu từ vbpl.vn; các config metadata / content /
relationships). Văn bản quy phạm pháp luật không thuộc đối tượng bảo hộ quyền tác giả; phần biên soạn của bộ dữ liệu
theo CC BY 4.0 (ghi công tác giả). Tình trạng hiệu lực là ẢNH CHỤP tại thời điểm thu thập: luôn kèm ngày ảnh chụp, và
cập nhật lại kho định kỳ.

Việc của kho là trả lời các câu hỏi DỮ KIỆN, để mô hình quyết định không phải đoán:
  - văn bản có số hiệu X là văn bản nào (chuẩn hoá số hiệu, kể cả ký tự Cyrillic giả);
  - tình trạng hiệu lực hiện tại; có hiệu lực tại ngày D không (ngày xảy ra sự việc);
  - bị sửa đổi / thay thế / bãi bỏ bởi văn bản nào, từ ngày nào; hướng dẫn bởi văn bản nào;
  - các điều của văn bản; tìm điều theo nội dung (FTS5 BM25).

  kb = LegalKB("legal_kb.sqlite")
  kb.find("68/2026/NĐ-CP")              -> dict văn bản
  kb.status("68/2026/NĐ-CP", at="15/03/2027")
  kb.status_text("68/2026/NĐ-CP")       -> chuỗi cho SummService.summarize_legal(status=...)
  kb.search_articles("ngưỡng doanh thu hộ kinh doanh", k=10)
"""
from __future__ import annotations

import html
import json
import re
import sqlite3
import unicodedata
from datetime import date, datetime
from pathlib import Path

# ------------------------------------------------------------------------------------------- chuẩn hoá
_HOMO = str.maketrans({"А": "A", "В": "B", "С": "C", "Е": "E", "Н": "H", "К": "K", "М": "M", "О": "O", "Р": "P",
                       "Т": "T", "Х": "X", "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "Đ": "Đ"})


def norm_code(code: str) -> str:
    """Số hiệu -> dạng so khớp: NFC, bỏ Cyrillic giả, viết hoa, bỏ khoảng trắng, '_' / '.' -> '/'-'-'."""
    s = unicodedata.normalize("NFC", str(code or "")).translate(_HOMO).upper()
    s = re.sub(r"\s+", "", s).replace("–", "-").replace("—", "-")
    return s.strip(" .;,")


def parse_date(x) -> date | None:
    if x is None or x == "":
        return None
    if isinstance(x, datetime):
        return x.date()
    if isinstance(x, date):
        return x
    s = str(x).strip()
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%d-%m-%Y", "%Y-%m-%dT%H:%M:%S", "%Y/%m/%d"):
        try:
            return datetime.strptime(s[:19] if "T" in s else s[:10], fmt).date()
        except ValueError:
            continue
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        try:
            return date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
        except ValueError:
            return None
    return None


def vn_date(d: date | None) -> str:
    return d.strftime("%d/%m/%Y") if d else "?"


def html_to_text(h: str) -> str:
    if not h:
        return ""
    h = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", h)
    h = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</h\d>|</li>", "\n", h)
    t = html.unescape(re.sub(r"<[^>]+>", " ", h))
    t = re.sub(r"[ \t\xa0]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n", t).strip()


_ART = re.compile(r"^\s*Điều\s+(\d{1,4}[a-zđ]?)\s*[.:]\s*(.*)$", re.M)


def strip_markdown(md: str) -> str:
    """Bỏ ký hiệu Markdown mà vẫn giữ dòng (toàn văn markdown của bản sao vbpl-vn): tiêu đề #, in đậm / nghiêng,
    trích dẫn >, ký tự thoát (1\\. -> 1.), dòng bảng. Giống summ_agent/legal.py strip_markdown."""
    out = []
    for ln in unicodedata.normalize("NFC", md or "").splitlines():
        ln = re.sub(r"^\s{0,3}#{1,6}\s*", "", ln)
        ln = re.sub(r"^\s*>\s?", "", ln)
        ln = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|])", r"\1", ln)
        ln = re.sub(r"(\*\*|__)(.+?)\1", r"\2", ln)
        ln = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", ln)
        ln = ln.replace("**", "")
        if re.match(r"^\s*\|.*\|\s*$", ln):
            ln = re.sub(r"\s*\|\s*", " ", ln).strip()
        out.append(ln)
    return "\n".join(out)


def split_articles(text: str) -> list[dict]:
    """Toàn văn (thường hoặc markdown) -> [{so_dieu, tieu_de, text}] theo dòng bắt đầu bằng 'Điều N.'"""
    text = strip_markdown(text)
    ms = list(_ART.finditer(text or ""))
    out = []
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out.append({"so_dieu": m.group(1), "tieu_de": m.group(2).strip()[:300], "text": text[m.start():end].strip()})
    return out


# ------------------------------------------------------------------------------------------- quan hệ
REL_KINDS = ("sua_doi", "thay_the", "bai_bo", "huong_dan", "can_cu", "hop_nhat", "dinh_chinh", "dinh_chi", "lien_quan")
REL_TEXT = {"sua_doi": "sửa đổi, bổ sung", "thay_the": "thay thế", "bai_bo": "bãi bỏ", "huong_dan": "hướng dẫn, quy định "
            "chi tiết", "can_cu": "căn cứ", "hop_nhat": "hợp nhất", "dinh_chinh": "đính chính", "dinh_chi": "đình chỉ",
            "lien_quan": "liên quan"}


def rel_kind(label: str) -> str:
    s = unicodedata.normalize("NFC", str(label or "")).lower()
    for kw, k in (("sửa đổi", "sua_doi"), ("bổ sung", "sua_doi"), ("thay thế", "thay_the"), ("bãi bỏ", "bai_bo"),
                  ("hủy bỏ", "bai_bo"), ("huỷ bỏ", "bai_bo"), ("hết hiệu lực", "bai_bo"), ("hướng dẫn", "huong_dan"),
                  ("quy định chi tiết", "huong_dan"), ("căn cứ", "can_cu"), ("hợp nhất", "hop_nhat"),
                  ("đính chính", "dinh_chinh"), ("đình chỉ", "dinh_chi"), ("ngưng hiệu lực", "dinh_chi")):
        if kw in s:
            return k
    return "lien_quan"


def passive(label: str) -> bool:
    s = unicodedata.normalize("NFC", str(label or "")).lower()
    return bool(re.search(r"\b(bị|được)\b", s))


# ------------------------------------------------------------------------------------------- kho
SCHEMA = """
CREATE TABLE IF NOT EXISTS docs (id TEXT PRIMARY KEY, so_hieu TEXT, code TEXT, loai TEXT, title TEXT, co_quan TEXT,
  ngay_ban_hanh TEXT, ngay_hieu_luc TEXT, ngay_het_hieu_luc TEXT, tinh_trang TEXT, linh_vuc TEXT, pham_vi TEXT,
  nguoi_ky TEXT, has_text INTEGER DEFAULT 0, head TEXT);
CREATE INDEX IF NOT EXISTS docs_code ON docs(code);
CREATE TABLE IF NOT EXISTS rels (actor TEXT, target TEXT, kind TEXT, label TEXT);
CREATE INDEX IF NOT EXISTS rels_target ON rels(target);
CREATE INDEX IF NOT EXISTS rels_actor ON rels(actor);
CREATE TABLE IF NOT EXISTS articles (doc_id TEXT, so_dieu TEXT, tieu_de TEXT, text TEXT);
CREATE INDEX IF NOT EXISTS articles_doc ON articles(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS articles_fts USING fts5(text, doc_id UNINDEXED, so_dieu UNINDEXED,
  tokenize='unicode61 remove_diacritics 0');
CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT);
"""


class LegalKB:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.db = sqlite3.connect(str(self.path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)

    # ---------------------------------------------------------------- thông tin kho
    def meta(self) -> dict:
        return {r["k"]: r["v"] for r in self.db.execute("SELECT k, v FROM meta")}

    @property
    def snapshot(self) -> str:
        return self.meta().get("snapshot_date", "?")

    # ---------------------------------------------------------------- tra cứu
    def find(self, code_or_id: str) -> dict | None:
        r = self.db.execute("SELECT * FROM docs WHERE id = ?", (str(code_or_id),)).fetchone()
        if r is None:
            rows = self.db.execute("SELECT * FROM docs WHERE code = ? ORDER BY ngay_ban_hanh DESC",
                                   (norm_code(code_or_id),)).fetchall()
            r = rows[0] if rows else None
        return dict(r) if r else None

    def _rels(self, doc_id: str, kinds, as_target=True) -> list[dict]:
        col, other = ("target", "actor") if as_target else ("actor", "target")
        q = f"SELECT DISTINCT r.kind, d.* FROM rels r JOIN docs d ON d.id = r.{other} WHERE r.{col} = ? AND r.kind IN " \
            f"({','.join('?' * len(kinds))})"
        rows = [dict(x) for x in self.db.execute(q, (doc_id, *kinds))]
        return sorted(rows, key=lambda x: parse_date(x["ngay_ban_hanh"]) or date.min)

    def status(self, code_or_id: str, at=None) -> dict | None:
        """-> {doc, tinh_trang (theo ảnh chụp), hieu_luc_tu, het_hieu_luc, in_force_at (nếu có at), sua_doi_boi,
        thay_the_boi, bai_bo_boi, huong_dan_boi, snapshot}. in_force_at = None khi thiếu ngày để kết luận."""
        d = self.find(code_or_id)
        if d is None:
            return None
        start, end = parse_date(d["ngay_hieu_luc"]), parse_date(d["ngay_het_hieu_luc"])
        out = {"doc": d, "tinh_trang": d["tinh_trang"], "hieu_luc_tu": vn_date(start) if start else None,
               "het_hieu_luc": vn_date(end) if end else None, "snapshot": self.snapshot}
        for k in ("sua_doi", "thay_the", "bai_bo", "huong_dan"):
            out[f"{k}_boi"] = [{"so_hieu": x["so_hieu"], "loai": x["loai"], "ngay_ban_hanh": x["ngay_ban_hanh"],
                                "ngay_hieu_luc": x["ngay_hieu_luc"], "id": x["id"]} for x in self._rels(d["id"], (k,))]
        if at is not None:
            t = parse_date(at)
            if t is None:
                out["in_force_at"] = None
            elif start and t < start:
                out["in_force_at"] = False
            elif end and t >= end:
                out["in_force_at"] = False
            elif start and not end and "hết hiệu lực" in (d["tinh_trang"] or "").lower():
                out["in_force_at"] = None  # đã hết hiệu lực nhưng kho không có ngày hết: không kết luận được
            elif start:
                out["in_force_at"] = True
            else:
                out["in_force_at"] = None
            out["at"] = vn_date(t)
        return out

    def status_text(self, code_or_id: str, at=None) -> str | None:
        """Câu tình trạng hiệu lực cho summarize_legal(status=...) / dữ kiện của cổng agent."""
        s = self.status(code_or_id, at)
        if s is None:
            return None
        d = s["doc"]
        parts = [f"{d['loai'] or 'Văn bản'} số {d['so_hieu']}: {s['tinh_trang'] or 'chưa rõ tình trạng'}"
                 f" (theo vbpl.vn, ảnh chụp {s['snapshot']})"]
        if s["hieu_luc_tu"]:
            parts.append(f"có hiệu lực từ {s['hieu_luc_tu']}")
        if s["het_hieu_luc"]:
            parts.append(f"hết hiệu lực từ {s['het_hieu_luc']}")
        for k, name in (("thay_the", "thay thế bởi"), ("bai_bo", "bãi bỏ bởi"), ("sua_doi", "sửa đổi, bổ sung bởi")):
            if s[f"{k}_boi"]:
                parts.append(name + " " + ", ".join(f"{x['loai'] or ''} {x['so_hieu']}".strip() for x in s[f"{k}_boi"]))
        if at is not None:
            v = s.get("in_force_at")
            parts.append(f"tại ngày {s.get('at')}: " + {True: "đang có hiệu lực", False: "KHÔNG có hiệu lực",
                                                         None: "không đủ dữ liệu để kết luận"}[v])
        return "; ".join(parts) + "."

    def articles(self, code_or_id: str) -> list[dict]:
        d = self.find(code_or_id)
        if not d:
            return []
        return [dict(r) for r in self.db.execute("SELECT so_dieu, tieu_de, text FROM articles WHERE doc_id = ? "
                                                 "ORDER BY rowid", (d["id"],))]

    def search_articles(self, query: str, k: int = 10, only_in_force: bool = False) -> list[dict]:
        toks = [t for t in re.findall(r"\w+", unicodedata.normalize("NFC", query).lower()) if len(t) > 1]
        if not toks:
            return []
        q = " OR ".join(f'"{t}"' for t in toks)
        rows = self.db.execute("SELECT f.doc_id, f.so_dieu, bm25(articles_fts) AS s, d.so_hieu, d.loai, d.tinh_trang, "
                               "substr(f.text, 1, 600) AS snippet FROM articles_fts f JOIN docs d ON d.id = f.doc_id "
                               "WHERE articles_fts MATCH ? ORDER BY s LIMIT ?", (q, k * (4 if only_in_force else 1)))
        out = [dict(r) for r in rows]
        if only_in_force:
            out = [r for r in out if (r["tinh_trang"] or "").lower().startswith("còn hiệu lực")]
        return out[:k]

    def facts_for(self, codes, at=None) -> list[str]:
        """Dữ kiện cho cổng agent: mỗi số hiệu được trích -> một dòng tình trạng (hoặc 'không có trong kho')."""
        out = []
        for c in codes:
            t = self.status_text(c, at)
            out.append(t if t else f"{c}: không tìm thấy trong kho văn bản (ảnh chụp {self.snapshot})")
        return out
