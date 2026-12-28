"""Safe Vietnamese text normalization, cleaning, and 0-dependency search tokenization."""
from __future__ import annotations

import html
import re
import unicodedata

# Explicit Unicode character classes to avoid Python regex [a-zà-ỹ] / [A-ZÀ-Ỹ] overlap pitfalls.
VN_UPPER_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZĐ" + "".join(
    sorted({chr(i) for i in range(0x00C0, 0x1EFF) if chr(i).isupper()})
)
VN_LOWER_CHARS = "abcdefghijklmnopqrstuvwxyzđ" + "".join(
    sorted({chr(i) for i in range(0x00C0, 0x1EFF) if chr(i).islower()})
)

_HTML_BR_RE = re.compile(r"<(?:br|p|div|li|h[1-6])\b[^>]*>", re.I)
_HTML_TAG_RE = re.compile(r"</?[a-zA-Z][^>]{0,120}>")
_GLUED_HEADING_RE = re.compile(
    rf"(?<=[^\s\n])((?:Mục\s+lục|Chương|Phần|Hồi|Quyển|Lời\s+cảm\s+ơn|Lời\s+nói\s+đầu|Lời\s+giới\s+thiệu|Phụ\s+lục)"
    rf"(?=\s*(?:\d+|[IVXLCDM]+\b|:|\n\s*\d+)|$))",
    re.I,
)
_BROKEN_CHAP_NUM_RE = re.compile(
    r"(?im)^(\s*(?:chương|phần|hồi|quyển|tập|chapter|part))\s*\n\s*(\d+|[ivxlcdm]+)\b"
)
_CAMEL_WHITELIST = frozenset(
    {
        "iphone", "ipad", "ipod", "imac", "macbook", "youtube", "wordpress", "javascript",
        "typescript", "chatgpt", "openai", "powerpoint", "deepmind", "github", "linkedin",
        "saigonbooks", "alphabooks", "ebook", "ebooks", "okrs", "email", "paywall", "paypal",
        "ebay", "sharepoint", "onedrive", "tiktok", "whatsapp", "wechat", "mckinsey",
        "devos", "amway", "pharma", "biotech", "fintech", "edtech", "saas", "paas", "iaas",
        "mysql", "postgresql", "mongodb", "pytorch", "tensorflow", "fastapi", "nextjs", "graphql",
        "devops", "mlops", "airpods", "appstore", "dropbox", "hubspot", "salesforce", "evernote",
    }
)
_GLUED_WORD_RE = re.compile(rf"([{VN_LOWER_CHARS}]{{2,}})([{VN_UPPER_CHARS}][{VN_LOWER_CHARS}])")
_GLUED_MATTER_UPPER_RE = re.compile(
    r"(?<=[^\s\n])((?:LỜI\s+CẢM\s+ƠN|LỜI\s+NÓI\s+ĐẦU|LỜI\s+GIỚI\s+THIỆU|MỤC\s+LỤC|PHỤ\s+LỤC|BẢN\s+QUYỀN)(?=$|[\s:–—-]))"
)
_GLUED_ALLCAPS_LOWER_RE = re.compile(
    rf"([A-ZÀÁẢÃẠĂẮẰẲẴẶÂẤẦẨẪẬĐÈÉẺẼẸÊẾỀỂỄỆÌÍỈĨỊÒÓỎÕỌÔỐỒỔỖỘƠỚỜỞỠỢÙÚỦŨỤƯỨỪỬỮỰỲÝỶỸỴ]{{3,}})"
    rf"((?:Lời|Chương|Phần|Mục|Phụ|Những)\s+[{VN_LOWER_CHARS}{VN_UPPER_CHARS}])"
)
_GLUED_LIST_ITEM_RE = re.compile(r"(?<=[\)\].])\s+(?=(?:Bài|Câu|Mục)\s+\d+\s*[:.)])")
_GLUED_PUNCT_RE = re.compile(rf"([.!?…])([{VN_UPPER_CHARS}{VN_LOWER_CHARS}])")
_LIST_OR_DIALOG_RE = re.compile(r'^\s*(?:[-–—*•“"\[]|\d+[.)]|(?:chương|phần|hồi|quyển|mục)\b)', re.I)
_HEADING_LINE_RE = re.compile(
    r"^\s*(?:chương|phần|hồi|quyển|tập|chapter|part|mục lục|lời nói đầu|lời cảm ơn|lời bạt|phụ lục)\b",
    re.I,
)
_EBOOK_WATERMARK_RE = re.compile(
    r"(?i)(?:https?://)?(?:www\.)?(?:dtv-ebook|sachvui|tve-4u|isach|thuviensach)\.(?:com|org|net|vn|info)(?:/\S*)?"
)
_EBOOK_LINE_RE = re.compile(
    r"(?im)^\s*(?:nguồn\s*:\s*(?:https?://|www\.)\S+|tải\s+ebook\s+.*|chia\s+sẻ\s+ebook\s+.*|ebook\s+miễn\s+phí\s*)\s*$"
)
_VI_STOPWORDS = frozenset(
    {
        "và", "là", "của", "có", "trong", "cho", "với", "những", "các", "một",
        "này", "đó", "được", "không", "cũng", "nhưng", "như", "khi", "từ", "về",
        "để", "đến", "thì", "mà", "bị", "vào", "ra", "lên", "xuống", "rất",
        "đã", "đang", "sẽ", "lại", "nên", "vì", "hay", "hoặc", "nhiều", "ít",
        "mình", "ta", "nó", "họ", "nếu", "chỉ", "hơn", "nhất", "theo", "tại",
    }
)


def strip_vi_accents(text: str) -> str:
    """Strip Vietnamese diacritics cleanly (preserving `d`/`đ` mapping)."""
    s = unicodedata.normalize("NFD", text or "")
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D")


def tokenize_vi_search(text: str, *, drop_stopwords: bool = True) -> list[str]:
    """Produce unigrams + syllable bigrams + accent-folded tokens for Vietnamese BM25."""
    low = unicodedata.normalize("NFC", text or "").lower()
    words = re.findall(r"[0-9" + VN_LOWER_CHARS + r"]+", low)
    if not words:
        return []
    use_sw = drop_stopwords and len(words) >= 4
    feats = [w for w in words if (not use_sw or w not in _VI_STOPWORDS)]
    if not feats:
        feats = list(words)
    feats.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
    folded = [strip_vi_accents(w) for w in words if (not use_sw or w not in _VI_STOPWORDS)]
    feats.extend(f"ascii:{fw}" for fw in folded if fw)
    return feats


def _unwrap_hard_wraps(lines: list[str]) -> str:
    """Rejoin 60-85 char hard-wrapped prose lines while keeping headings, bullets, and dialogues intact."""
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if len(non_empty) < 12:
        return "\n".join(ln.rstrip() for ln in lines)

    mid_len = sum(1 for ln in non_empty[:200] if 45 <= len(ln) <= 95 and not ln.endswith((".", "!", "?", "…", ":")))
    if mid_len / min(len(non_empty), 200) < 0.35:
        return "\n".join(ln.rstrip() for ln in lines)

    paras: list[str] = []
    buf: list[str] = []
    for raw in lines:
        s = raw.strip()
        if not s:
            if buf:
                paras.append(" ".join(buf))
                buf = []
            continue
        if _HEADING_LINE_RE.match(s) or _LIST_OR_DIALOG_RE.match(s):
            if buf:
                paras.append(" ".join(buf))
                buf = []
            paras.append(s)
            continue
        if buf and buf[-1].endswith((".", "!", "?", "…", '"', "”")) and len(buf[-1]) < 65:
            paras.append(" ".join(buf))
            buf = [s]
        else:
            buf.append(s)
    if buf:
        paras.append(" ".join(buf))
    return "\n\n".join(paras)


def normalize_vietnamese_text(raw: str) -> str:
    """Clean raw book text: NFC, BOM/zero-width strip, HTML strip, glued headings, hard-wrap unwrap."""
    text = unicodedata.normalize("NFC", raw or "")
    text = text.replace("\ufeff", "").replace("\u200b", "").replace("\xa0", " ").replace("\x00", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x0c", "\n\n")

    if "<" in text and ">" in text:
        text = _HTML_BR_RE.sub("\n", text)
        text = _HTML_TAG_RE.sub(" ", text)
    text = html.unescape(text)

    # Strip ebook site watermarks/download lines before structural heading detection.
    text = _EBOOK_LINE_RE.sub("", text)
    text = _EBOOK_WATERMARK_RE.sub(" ", text)

    # Separate glued headings such as `Mục lụcKhông Đời Nào!`, `DEVOSLời cảm ơn`, `kết thúc.Chương 2`
    # Never split `Mục lục:` or `Mục lục,` punctuation.
    text = _GLUED_MATTER_UPPER_RE.sub(r"\n\1", text)
    text = _GLUED_ALLCAPS_LOWER_RE.sub(r"\1\n\2", text)
    text = _GLUED_HEADING_RE.sub(r"\n\1", text)
    text = _BROKEN_CHAP_NUM_RE.sub(r"\1 \2", text)
    text = re.sub(rf"(?<=Mục lục)(?=[{VN_UPPER_CHARS}{VN_LOWER_CHARS}0-9])", "\n", text)
    # Repair glued OCR/ebook word boundaries like `trênVị Khách`, `BảnNhững lời` while protecting CamelCase brands.
    def _split_glued_word(m: re.Match[str]) -> str:
        span_start = max(0, m.start() - 12)
        span_end = min(len(text), m.end() + 12)
        ctx = text[span_start:span_end].lower()
        if any(w in ctx for w in _CAMEL_WHITELIST):
            return m.group(0)
        left, right = m.group(1), m.group(2)
        if right.startswith(("Lờ", "Ch", "Ph", "Mụ", "Nh")) and left in ("bản", "sách", "tác", "đầu", "cuối"):
            return f"{left}\n{right}"
        has_vi = any(ord(ch) > 127 for ch in left + right)
        if has_vi or (len(left) >= 4 and len(right) >= 2 and left.lower() not in ("mc", "de", "la", "le", "van", "von", "mac", "di", "da", "del", "san", "bio", "eco", "neo", "non", "pre", "pro", "sub", "re")):
            return f"{left} {right}"
        return m.group(0)

    text = _GLUED_WORD_RE.sub(_split_glued_word, text)
    # Restore space after sentence-end punctuation when glued before uppercase word (avoid decimals)
    text = _GLUED_PUNCT_RE.sub(
        lambda m: f"{m.group(1)} {m.group(2)}" if m.group(2) in VN_UPPER_CHARS else m.group(0),
        text,
    )

    lines = [re.sub(r"[ \t]{2,}", " ", ln).rstrip() for ln in text.split("\n")]
    # Skip _unwrap_hard_wraps when the file consists mostly of structured short list items (`Bài 1: ...`)
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    list_item_hits = sum(1 for ln in non_empty[:80] if re.match(r"^(?:bài|câu|mục)\s+\d+\s*[:.)]", ln, re.I))
    if non_empty and list_item_hits / min(len(non_empty), 80) >= 0.45:
        text = "\n".join(ln.rstrip() for ln in lines)
    else:
        text = _unwrap_hard_wraps(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()
