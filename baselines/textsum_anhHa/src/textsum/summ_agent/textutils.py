"""Xử lý văn bản tiếng Việt thuần Python: chuẩn hoá, tách câu, token âm tiết, ROUGE-L, BM25."""
import math
import re
import unicodedata
from collections import Counter

VN_UPPER = "A-ZĐ" + "".join(sorted({chr(i) for i in range(0x00C0, 0x1EFF) if chr(i).isupper()}))
_SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+(?=[\"“(\[]?[" + VN_UPPER + r"0-9])")
_WORD = re.compile(r"\w+", re.UNICODE)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "").lower()
    s = re.sub(r"[\"“”'‘’]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: str) -> list[str]:
    return _WORD.findall(norm(s))


def split_sentences(doc: str) -> list[str]:
    out = []
    for para in re.split(r"\n+", doc or ""):
        para = para.strip(" -\t")
        if not para or set(para) <= set("-_=*. "):
            continue
        out += [s.strip() for s in _SENT_SPLIT.split(para) if s.strip()]
    return out


def unigram_f1(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return 0.0
    ov = sum((Counter(a) & Counter(b)).values())
    if ov == 0:
        return 0.0
    p, r = ov / len(a), ov / len(b)
    return 2 * p * r / (p + r)


def rouge_l_f(cand: list[str], ref: list[str], max_len: int = 800) -> float:
    return rouge_l_prf(cand, ref, max_len)[2]


def rouge_l_prf(cand: list[str], ref: list[str], max_len: int = 800) -> tuple[float, float, float]:
    cand, ref = cand[:max_len], ref[:max_len]
    if not cand or not ref:
        return 0.0, 0.0, 0.0
    prev = [0] * (len(ref) + 1)
    for x in cand:
        cur = [0] * (len(ref) + 1)
        for j, y in enumerate(ref, 1):
            cur[j] = prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1])
        prev = cur
    lcs = prev[-1]
    if lcs == 0:
        return 0.0, 0.0, 0.0
    p, r = lcs / len(cand), lcs / len(ref)
    return p, r, 2 * p * r / (p + r)


def bigrams(t: list[str]) -> list[tuple]:
    return list(zip(t, t[1:]))


class BM25:
    """BM25 trên unigram + bigram âm tiết (xấp xỉ từ ghép tiếng Việt)."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.docs = [self._feats(t) for t in texts]
        self.k1, self.b = k1, b
        self.avgdl = sum(len(d) for d in self.docs) / max(1, len(self.docs))
        df = Counter(f for d in self.docs for f in set(d))
        n = len(self.docs)
        self.idf = {f: math.log(1 + (n - c + 0.5) / (c + 0.5)) for f, c in df.items()}
        self.tf = [Counter(d) for d in self.docs]

    @staticmethod
    def _feats(text: str) -> list:
        t = tokens(text)
        return t + ["_".join(bg) for bg in bigrams(t)]

    def scores(self, query: str) -> list[float]:
        q = self._feats(query)
        out = []
        for tf, d in zip(self.tf, self.docs):
            s = 0.0
            for f in q:
                if f in tf:
                    x = tf[f]
                    s += self.idf[f] * x * (self.k1 + 1) / (x + self.k1 * (1 - self.b + self.b * len(d) / self.avgdl))
            out.append(s)
        return out
