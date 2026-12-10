#!/usr/bin/env python3
"""
Comprehensive Top-Down Dataset Analyzer for Vietnamese Book Summarization.

Flow:
  [Level 1 - Macro] Corpus scale, length distributions, context buckets, data hygiene
  [Level 2 - Meso]  TOC separation, chapter hierarchy, per-chapter token stats, chunk readiness
  [Level 3 - Micro] Genre & sub-genre classification, narrative/dialogue style, TF-IDF keywords,
                    summarization strategy routing, and optional Qwen3.5-4B semantic profiling.

Supports both a directory of .txt files and a .zip archive (e.g., sample_data.zip).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# 1. Linguistic & Structural Regex Definitions
# ---------------------------------------------------------------------------

VN_LOWER_DIACRITICS = (
    "ăâđêôơưàảãáạằẳẵắặầẩẫấậèẻẽéẹềểễếệìỉĩíịòỏõóọồổỗốộờởỡớợùủũúụừửữứựỳỷỹýỵ"
)
VN_UPPER_DIACRITICS = (
    "ĂÂĐÊÔƠƯÀẢÃÁẠẰẲẴẮẶẦẨẪẤẬÈẺẼÉẸỀỂỄẾỆÌỈĨÍỊÒỎÕÓỌỒỔỖỐỘỜỞỠỚỢÙỦŨÚỤỪỬỮỨỰỲỶỸÝỴ"
)
VIETNAMESE_DIACRITICS = set(VN_LOWER_DIACRITICS + VN_UPPER_DIACRITICS)

VN_STOPWORDS = {
    "của", "và", "là", "có", "trong", "được", "cho", "không", "một", "những",
    "các", "với", "người", "đã", "để", "này", "khi", "từ", "về", "như", "nhưng",
    "ra", "lại", "thì", "mà", "tôi", "anh", "cô", "ông", "bà", "họ", "chúng",
    "ta", "mình", "sẽ", "cũng", "rất", "nên", "vào", "đến", "theo", "trên",
    "dưới", "sau", "trước", "đó", "vì", "hay", "hoặc", "bởi", "tại", "nhiều",
    "ít", "hơn", "nhất", "còn", "đang", "bị", "phải", "làm", "đi", "nói", "biết",
    "thấy", "muốn", "cần", "lên", "xuống", "qua", "cả", "mỗi", "mọi", "nào",
    "gì", "đâu", "sao", "thế", "vậy", "rồi", "chưa", "đều", "chỉ", "vẫn", "mới",
    "từng", "luôn", "ngay", "cùng", "nhau", "ai", "đây", "ấy", "kia", "nọ",
    "bằng", "giữa", "ngoài", "tới", "vừa", "hết", "xong", "lần", "cách", "điều",
    "việc", "chuyện", "thứ", "loại", "phần", "chương", "trang", "cuốn", "sách",
    "tập", "bạn", "mắt", "tay", "đầu", "lòng", "nhà", "ngày", "năm", "tháng",
    "giờ", "lúc", "nơi", "chỗ", "bên", "mặt", "tiếng", "lời", "câu", "sự",
    "nếu", "tuy", "nhiên", "do", "thể",
}

VN_NUM_WORDS = (
    r"một|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|mươi|trăm|linh|lẻ"
)

TOC_ANCHOR_RE = re.compile(r"^\s*mục\s*lục\b[\s:\-–—]*$", re.IGNORECASE)

PART_HEADING_RE = re.compile(
    rf"^\s*(?:phần|quyển|tập|book|part)\s+(?:\d+|[ivxlcdm]+|"
    rf"(?:{VN_NUM_WORDS})(?:\s+(?:{VN_NUM_WORDS}))*|mở\s+đầu|kết(?:\s+thúc)?)\b",
    re.IGNORECASE,
)

CHAPTER_HEADING_RE = re.compile(
    rf"^\s*(?:chương|hồi|bài|mục|tiết|chapter|section)\s+"
    rf"(?:\d+|[ivxlcdm]+|(?:{VN_NUM_WORDS})(?:\s+(?:{VN_NUM_WORDS}))*|mở\s+đầu|kết(?:\s+thúc)?)\b",
    re.IGNORECASE,
)

NUMBERED_HEADING_RE = re.compile(
    r"^\s*(?:[IVXLCDM]{1,6}|\d{1,3})[\.\:\-\)]\s+"
    r"[A-ZÀÁẠẢÃÂẦẤẬẨẪĂẰẮẶẲẴÈÉẸẺẼÊỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕÔỒỐỘỔỖƠỜỚỢỞỠÙÚỤỦŨƯỪỨỰỬỮỲÝỴỶỸĐ\d]"
)

# Split glued heading boundaries before structural parsing (require structural numbering/suffix)
_STRUCT_SUFFIX_CI = (
    rf"(?i:(?:\d+|[ivxlcdm]+|(?:{VN_NUM_WORDS})(?:\s+(?:{VN_NUM_WORDS}))*|mở\s+đầu|kết(?:\s+thúc)?)\b)"
)
GLUED_HEADING_SPLIT_RE = re.compile(
    rf"([a-z{VN_LOWER_DIACRITICS}0-9][\.!\?]?)(?=(?:"
    rf"(?:Chương|Phần|Quyển|Tập|Hồi|CHƯƠNG|PHẦN|QUYỂN|TẬP|HỒI)\s+{_STRUCT_SUFFIX_CI}|"
    rf"Mục\s*lục\b|MỤC\s*LỤC\b|"
    rf"Lời\s+[Nn]ói\s+[Đđ]ầu\b|LỜI\s+NÓI\s+ĐẦU\b|"
    rf"Lời\s+[Gg]iới\s+[Tt]hiệu\b|LỜI\s+GIỚI\s+THIỆU\b"
    rf"))"
)

SCENE_BREAK_RE = re.compile(r"^\s*(?:[\*\-\=\~\#\_]\s*){3,}\s*$")
DIALOGUE_LINE_RE = re.compile(r"^\s*(?:[-–—]\s+|[\"“«])")
BULLET_LINE_RE = re.compile(r"^\s*(?:[\•\*\+\▪\◦]|\d{1,2}[\.\)])\s+")
TOC_PAGE_NUM_RE = re.compile(r".+\.{2,}\s*\d+\s*$|.+?\s+\d{1,3}\s*$")
HTML_TAG_RE = re.compile(
    r"<(?:p|br|div|span|i|b|em|strong|h[1-6]|/?[a-z]+)[^>]*>|&(?:nbsp|quot|amp|lt|gt);",
    re.IGNORECASE,
)
BOILERPLATE_RE = re.compile(
    r"\b(?:nhà xuất bản|nxb|bản quyền|copyright|isbn|in tại|giấy phép xuất bản|"
    r"biên dịch|hiệu đính|chịu trách nhiệm xuất bản|mục lục|lời nói đầu|"
    r"lời tựa|tài liệu tham khảo|phụ lục|ebook|chia sẻ bởi|tải sách)\b",
    re.IGNORECASE,
)
GLUED_PUNCT_RE = re.compile(rf"[a-z{VN_LOWER_DIACRITICS}][\.!\?][A-Z{VN_UPPER_DIACRITICS}]")
# Avoid CamelCase false positives (iPhone, YouTube, eBook) by requiring at least one Vietnamese diacritic
GLUED_BOUNDARY_RE = re.compile(
    rf"(?:[{VN_LOWER_DIACRITICS}][a-z]*[A-Z{VN_UPPER_DIACRITICS}]|[a-z][{VN_UPPER_DIACRITICS}])"
)

SENTENCE_SPLIT_RE = re.compile(
    r"(?<!\bPGS)(?<!\bTS)(?<!\bThS)(?<!\bGS)(?<!\bBS)(?<!\bKS)"
    r"(?<!\bTP)(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSt)"
    r"[.!?…]+(?:\s+|$)"
)
SENTENCE_END_CHARS = tuple(".!?…\"”'’»)]}")
WORD_RE = re.compile(
    r"[a-zàáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]{2,}"
)
MID_SENTENCE_CAP_RE = re.compile(
    rf"(?<=[a-z{VN_LOWER_DIACRITICS},]\s)(?:[A-Z{VN_UPPER_DIACRITICS}]"
    rf"[a-z{VN_LOWER_DIACRITICS}]+|"
    rf"[A-ZĐ]{{2,6}}\b)"
)

# Multi-word phrases (bigrams/trigrams) + unambiguous unigrams to avoid syllable collision
GENRE_LEXICONS: dict[str, set[str]] = {
    "Văn học / Tiểu thuyết": {
        "nàng", "chàng", "cười", "khóc", "bỗng", "chợt", "thầm",
        "ánh mắt", "lặng lẽ", "giọng nói", "bước chân", "nhìn theo",
        "ngồi xuống", "quay lại", "trái tim", "nước mắt", "đêm khuya",
        "căn phòng", "khuôn mặt", "khẽ nói", "mỉm cười", "ngẩng đầu",
    },
    "Kinh doanh / Tài chính": {
        "doanh nghiệp", "thị trường", "đầu tư", "lợi nhuận", "khách hàng",
        "quản trị", "chiến lược", "tài chính", "công ty", "thương hiệu",
        "lãnh đạo", "kinh doanh", "bán hàng", "cổ phiếu", "chứng khoán",
        "nhà đầu", "doanh thu", "cạnh tranh", "mô hình", "tăng trưởng",
    },
    "Khoa học / Công nghệ": {
        "khoa học", "vũ trụ", "nghiên cứu", "năng lượng", "nguyên tử",
        "tiến hóa", "trái đất", "vật lý", "sinh học", "công nghệ",
        "tế bào", "thí nghiệm", "phân tử", "hệ thống", "cơ thể",
        "thực vật", "động vật", "di truyền", "nhà khoa", "hiện tượng",
    },
    "Lịch sử / Văn hóa / Xã hội": {
        "lịch sử", "thế kỷ", "chiến tranh", "quốc gia", "triều đại",
        "văn hóa", "xã hội", "dân tộc", "chính trị", "cách mạng",
        "đế chế", "truyền thống", "quân đội", "nhà nước", "thời kỳ",
        "cộng hòa", "vương quốc", "phong kiến", "chiến dịch", "nhân loại",
    },
    "Tâm lý / Kỹ năng sống": {
        "tâm lý", "cảm xúc", "hạnh phúc", "thành công", "thói quen",
        "tư duy", "não bộ", "giao tiếp", "tự tin", "mục tiêu",
        "rèn luyện", "bản thân", "tích cực", "căng thẳng", "kỹ năng",
        "niềm tin", "động lực", "trưởng thành", "thái độ", "sáng tạo",
    },
    "Triết học / Tôn giáo": {
        "triết học", "tâm linh", "thiền", "giác ngộ", "linh hồn",
        "chân lý", "vô thường", "từ bi", "trí tuệ", "phật giáo",
        "đức phật", "kinh điển", "nhân quả", "chánh niệm", "tâm thức",
        "thượng đế", "tồn tại", "bản chất", "luân hồi", "nhận thức",
    },
    "Tuyển tập / Câu đố / Tra cứu": {
        "câu đố", "đáp án", "tục ngữ", "ca dao", "danh ngôn",
        "truyện cười", "từ điển", "tra cứu", "mẹo vặt", "câu hỏi",
        "trả lời", "vì sao", "giải đáp", "đố vui", "bí quyết",
    },
}


# ---------------------------------------------------------------------------
# 2. Data Structures
# ---------------------------------------------------------------------------

@dataclass
class BookSource:
    rel_path: str
    raw_bytes: bytes


@dataclass
class ChapterRecord:
    filename: str
    chapter_index: int
    heading_level: str
    chapter_title: str
    start_line: int
    end_line: int
    num_words: int
    tokens: int


@dataclass
class BookDetailedProfile:
    # Identity & Scale
    rel_path: str
    size_kb: float
    num_chars: int
    num_words: int
    num_sentences: int
    num_paragraphs: int
    tokens: int
    token_count_mode: str
    context_bucket: str

    # Ingestion & Hygiene
    encoding_status: str
    replacement_chars: int
    newline_style: str
    wrap_style: str
    median_line_chars: float
    html_tag_hits: int
    glued_punct_hits: int
    glued_boundary_hits: int
    vn_diacritic_ratio: float
    md5_normalized: str

    # Chapter & Structural Architecture
    has_front_toc: bool
    toc_lines_skipped: int
    front_boilerplate_hits: int
    back_boilerplate_hits: int
    part_heading_count: int
    chapter_pattern_type: str
    actual_chapter_count: int
    scene_break_count: int
    chapter_coverage_ratio: float
    chapter_tokens_min: int
    chapter_tokens_median: int
    chapter_tokens_p90: int
    chapter_tokens_max: int
    chapter_length_cv: float
    chapters_over_16k: int
    chapters_over_32k: int

    # Content, Genre & Style
    primary_genre: str
    secondary_genre: str
    genre_confidence: float
    dialogue_line_ratio: float
    bullet_line_ratio: float
    question_line_ratio: float
    digit_char_ratio: float
    entity_cap_density: float
    avg_sentence_words: float
    mattr_1000: float
    top_keywords: str
    sample_chapter_titles: str
    clean_opening_excerpt: str

    # System Routing & Optional LLM Fields
    recommended_summarization_pipeline: str
    quality_flags: str
    llm_genre: str = ""
    llm_summarizability_score: int = 0
    llm_core_premise: str = ""


# ---------------------------------------------------------------------------
# 3. Helper Computation Functions
# ---------------------------------------------------------------------------

def percentile(sorted_vals: list[int | float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return float(sorted_vals[int(k)])
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def summarize_dist(values: list[int | float]) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    return {
        "min": round(float(s[0]), 1),
        "p10": round(percentile(s, 10), 1),
        "p25": round(percentile(s, 25), 1),
        "median": round(percentile(s, 50), 1),
        "mean": round(statistics.mean(s), 1),
        "p75": round(percentile(s, 75), 1),
        "p90": round(percentile(s, 90), 1),
        "p95": round(percentile(s, 95), 1),
        "p99": round(percentile(s, 99), 1),
        "max": round(float(s[-1]), 1),
    }


def get_context_bucket(tokens: int) -> str:
    if tokens < 4_096:
        return "< 4K"
    if tokens < 16_384:
        return "4K - 16K"
    if tokens < 32_768:
        return "16K - 32K"
    if tokens < 65_536:
        return "32K - 64K"
    if tokens < 131_072:
        return "64K - 128K"
    return "> 128K"


def compute_mattr(tokens: list[str], window: int = 1000) -> float:
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return round(len(set(tokens)) / n, 4)

    counts = Counter(tokens[:window])
    unique = len(counts)
    total_ttr = unique / window

    for i in range(window, n):
        out_tok = tokens[i - window]
        counts[out_tok] -= 1
        if counts[out_tok] == 0:
            unique -= 1
        in_tok = tokens[i]
        if counts[in_tok] == 0:
            unique += 1
        counts[in_tok] += 1
        total_ttr += unique / window

    return round(total_ttr / (n - window + 1), 4)


def _is_toc_like_line(ln: str) -> bool:
    if not ln or len(ln) > 100:
        return False
    return bool(
        CHAPTER_HEADING_RE.match(ln)
        or PART_HEADING_RE.match(ln)
        or NUMBERED_HEADING_RE.match(ln)
        or TOC_PAGE_NUM_RE.match(ln)
    )


def _extract_heading_prefix(ln: str) -> str | None:
    """Return normalized structural prefix (e.g. 'chương 1', 'phần i') if line starts with one."""
    m = CHAPTER_HEADING_RE.match(ln) or PART_HEADING_RE.match(ln)
    if not m:
        return None
    return re.sub(r"\s+", " ", m.group(0).lower()).strip()


def detect_toc_end_line(lines: list[str], total_words: int) -> tuple[bool, int]:
    """
    Detect a front Table of Contents block using two paths:
      1. Explicit 'Mục lục' anchor followed by short heading/TOC lines.
      2. Dense cluster of heading/page-number lines in the leading portion of the book.
    Guards against scanning into the main body on short or paragraph-per-line books.
    """
    max_scan_lines = min(len(lines), max(40, int(len(lines) * 0.18)))
    max_scan_words = max(2_500, int(total_words * 0.15))

    # Build word-budget-capped scan limit
    scan_limit = 0
    cum_words = 0
    for idx in range(max_scan_lines):
        cum_words += len(lines[idx].split())
        scan_limit = idx + 1
        if cum_words > max_scan_words:
            break

    # Path A: Anchored by explicit "Mục lục"
    for idx in range(scan_limit):
        ln = lines[idx].strip()
        if not TOC_ANCHOR_RE.match(ln):
            continue
        toc_entries: list[int] = []
        gaps = 0
        end_idx = idx + 1
        seen_titles: set[str] = set()
        seen_prefixes: set[str] = set()
        for j in range(idx + 1, min(len(lines), idx + 150)):
            sub = lines[j].strip()
            if not sub:
                gaps += 1
                if gaps > 4:
                    break
                continue
            # Stop if we hit long prose or a repeated first TOC title / heading prefix (start of body)
            if len(sub) > 100 or len(sub.split()) > 16:
                break
            sub_low = re.sub(r"\s+", " ", sub.lower()).strip()
            prefix = _extract_heading_prefix(sub)
            if prefix and sub_low == prefix:
                norm_sub = prefix
            else:
                norm_sub = re.sub(r"(?:\.{2,}\s*\d+|\s+\d{1,3})\s*$", "", sub_low).strip()
            if len(toc_entries) >= 3 and (
                (norm_sub and norm_sub in seen_titles)
                or (prefix and prefix in seen_prefixes)
            ):
                break
            if _is_toc_like_line(sub) or (len(sub) <= 75 and not sub.endswith((".", "!", "?"))):
                toc_entries.append(j)
                if norm_sub:
                    seen_titles.add(norm_sub)
                if prefix:
                    seen_prefixes.add(prefix)
                end_idx = j + 1
                gaps = 0
            else:
                break
        if len(toc_entries) >= 3:
            skipped_words = sum(len(lines[k].split()) for k in range(end_idx))
            if skipped_words <= total_words * 0.30:
                return True, end_idx

    # Path B: Unanchored dense cluster of structural/page-numbered lines
    toc_candidate_indices: list[int] = []
    for idx in range(scan_limit):
        ln = lines[idx].strip()
        if _is_toc_like_line(ln) and len(ln.split()) <= 14:
            toc_candidate_indices.append(idx)

    if len(toc_candidate_indices) < 3:
        return False, 0

    cluster: list[int] = [toc_candidate_indices[0]]
    best_cluster: list[int] = []
    for idx in toc_candidate_indices[1:]:
        if idx - cluster[-1] <= 4:
            cluster.append(idx)
        else:
            if len(cluster) > len(best_cluster):
                best_cluster = cluster
            cluster = [idx]
    if len(cluster) > len(best_cluster):
        best_cluster = cluster

    # Accept 5+ clustered entries, or 3+ immediately adjacent (gap <= 2 lines) structural lines
    is_tight_short_toc = (
        len(best_cluster) >= 3
        and all(b - a <= 2 for a, b in zip(best_cluster, best_cluster[1:]))
    )
    if len(best_cluster) >= 5 or is_tight_short_toc:
        end_idx = best_cluster[-1] + 1
        skipped_words = sum(len(lines[k].split()) for k in range(end_idx))
        if skipped_words <= total_words * 0.30:
            return True, end_idx
    return False, 0


def _validate_numbered_headings(
    hits: list[tuple[int, str, str]],
    lines: list[str],
) -> list[tuple[int, str, str]]:
    """Filter out numbered lists, riddles, and Q&A items disguised as numbered chapters."""
    filtered = [
        (idx, lvl, ln)
        for idx, lvl, ln in hits
        if len(ln) <= 90 and not ln.endswith(("?", ",", ";"))
    ]
    if len(filtered) < 3:
        return []

    span_words = []
    for c_idx, (start_ln, _, _) in enumerate(filtered, 1):
        end_ln = filtered[c_idx][0] if c_idx < len(filtered) else len(lines)
        span_words.append(sum(len(lines[k].split()) for k in range(start_ln, end_ln)))

    med_words = statistics.median(span_words)
    if med_words < 180:
        return []
    if len(filtered) > 80 and med_words < 300:
        return []
    return filtered


def extract_chapters(
    lines: list[str],
    toc_end_line: int,
    filename: str,
    tok_per_word: float,
) -> tuple[str, int, list[ChapterRecord], float]:
    """
    Extract body chapters after skipping any detected TOC block.
    Priority: explicit_chapter_heading -> validated numbered_or_roman_heading -> part_heading.
    Returns (pattern_type, part_count, chapter_records, coverage_ratio).
    """
    part_hits: list[tuple[int, str, str]] = []
    explicit_hits: list[tuple[int, str, str]] = []
    numbered_hits: list[tuple[int, str, str]] = []

    for idx in range(toc_end_line, len(lines)):
        ln = lines[idx].strip()
        if not ln or len(ln) > 110:
            continue
        if PART_HEADING_RE.match(ln):
            part_hits.append((idx, "part", ln))
        if CHAPTER_HEADING_RE.match(ln):
            explicit_hits.append((idx, "chapter", ln))
        elif NUMBERED_HEADING_RE.match(ln):
            numbered_hits.append((idx, "numbered", ln))

    part_count = len(part_hits)
    validated_numbered = _validate_numbered_headings(numbered_hits, lines)

    if len(explicit_hits) >= 2:
        chosen_type = "explicit_chapter_heading"
        headings = explicit_hits
    elif len(validated_numbered) >= 3:
        chosen_type = "numbered_or_roman_heading"
        headings = validated_numbered
    elif len(part_hits) >= 2:
        chosen_type = "part_heading"
        headings = part_hits
    else:
        return "none", part_count, [], 0.0

    total_words_all = sum(len(ln.split()) for ln in lines)

    # Collapse adjacent duplicate headings (e.g. "Chương Mở Đầu" repeated twice) or TOC stubs (<25 words)
    cleaned_headings: list[tuple[int, str, str]] = []
    for i, (start_ln, level, title) in enumerate(headings):
        next_ln = headings[i + 1][0] if i + 1 < len(headings) else len(lines)
        span_words = sum(len(lines[k].split()) for k in range(start_ln, next_ln))
        if span_words < 25 and i + 1 < len(headings):
            next_title = headings[i + 1][2].lower()
            if title.lower()[:16] == next_title[:16]:
                continue
        cleaned_headings.append((start_ln, level, title))

    headings = cleaned_headings
    if len(headings) < 2:
        return "none", part_count, [], 0.0

    records: list[ChapterRecord] = []
    covered_words = 0

    for c_idx, (start_ln, level, title) in enumerate(headings, 1):
        end_ln = headings[c_idx][0] if c_idx < len(headings) else len(lines)
        chap_words = sum(len(lines[k].split()) for k in range(start_ln, end_ln))
        covered_words += chap_words
        records.append(
            ChapterRecord(
                filename=filename,
                chapter_index=c_idx,
                heading_level=level,
                chapter_title=title[:100],
                start_line=start_ln + 1,
                end_line=end_ln,
                num_words=chap_words,
                tokens=int(round(chap_words * tok_per_word)),
            )
        )

    coverage = round(covered_words / max(1, total_words_all), 4)
    return chosen_type, part_count, records, coverage


def classify_genre_multi(
    unigram_counts: Counter[str],
    bigram_counts: Counter[str],
    total_tokens: int,
    dialogue_ratio: float,
    question_ratio: float,
    bullet_ratio: float,
    digit_ratio: float,
) -> tuple[str, str, float]:
    if total_tokens == 0:
        return "Không xác định", "Không xác định", 0.0

    scores: dict[str, float] = {}
    for genre, lexicon in GENRE_LEXICONS.items():
        hits = 0.0
        for term in lexicon:
            if " " in term:
                # Weight multi-word Vietnamese phrases higher than unigrams
                hits += bigram_counts[term] * 2.0
            else:
                hits += unigram_counts[term]
        scores[genre] = (hits / total_tokens) * 100.0

    # Structural & stylistic adjustments
    if dialogue_ratio >= 0.15 and digit_ratio < 0.01:
        scores["Văn học / Tiểu thuyết"] *= 1.65
    if question_ratio >= 0.12 and dialogue_ratio < 0.10:
        scores["Tuyển tập / Câu đố / Tra cứu"] *= 1.80
    if bullet_ratio >= 0.12:
        scores["Kinh doanh / Tài chính"] *= 1.20
        scores["Tâm lý / Kỹ năng sống"] *= 1.20

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_g, top_s = ranked[0]
    sec_g, sec_s = ranked[1]

    if top_s < 0.35:
        if dialogue_ratio >= 0.18:
            return "Văn học / Tiểu thuyết", sec_g, 0.55
        return "Tổng hợp / Khác", top_g, 0.40

    confidence = round(min(0.99, top_s / max(0.01, top_s + sec_s)), 3)
    return top_g, sec_g, confidence


def route_summarization_pipeline(
    tokens: int,
    chapter_count: int,
    coverage: float,
    max_chap_tokens: int,
    primary_genre: str,
    dialogue_ratio: float,
    vn_diacritic_ratio: float,
    num_words: int,
) -> tuple[str, list[str]]:
    flags: list[str] = []
    if num_words < 300:
        flags.append("too_short")
    if vn_diacritic_ratio < 0.05 and num_words >= 50:
        flags.append("non_vietnamese_or_corrupt_encoding")
    if primary_genre == "Tuyển tập / Câu đố / Tra cứu":
        flags.append("non_narrative_anthology")

    if "too_short" in flags or "non_vietnamese_or_corrupt_encoding" in flags:
        return "Exclude (Invalid/Too Short)", flags

    if primary_genre == "Tuyển tập / Câu đố / Tra cứu":
        return "Exclude / Item-level Extraction (Non-narrative)", flags

    if tokens <= 8_192:
        return "Single-Pass Direct Summarization (<8K)", flags

    if chapter_count >= 2 and coverage >= 0.65:
        if max_chap_tokens <= 24_576:
            return "Chapter-by-Chapter Hierarchical", flags
        flags.append("oversized_chapters_gt_24k")
        return "Chapter + Sub-Chunk Hybrid Hierarchical", flags

    flags.append("no_clear_chapter_boundaries")
    if primary_genre == "Văn học / Tiểu thuyết" or dialogue_ratio >= 0.15:
        return "Sequential Narrative Rolling-State Window", flags
    return "Semantic Paragraph-Boundary Map-Reduce", flags


# ---------------------------------------------------------------------------
# 4. Input Loading & Main Analysis Engine
# ---------------------------------------------------------------------------

def load_book_sources(data_path: Path) -> list[BookSource]:
    if not data_path.exists():
        raise FileNotFoundError(f"Path not found: {data_path}")

    sources: list[BookSource] = []
    if data_path.is_file() and data_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(data_path) as zf:
            for info in sorted(zf.infolist(), key=lambda x: x.filename):
                if info.is_dir() or not info.filename.lower().endswith(".txt"):
                    continue
                if any(part.startswith(".") or part == "__MACOSX" for part in Path(info.filename).parts):
                    continue
                sources.append(BookSource(rel_path=info.filename, raw_bytes=zf.read(info.filename)))
    elif data_path.is_dir():
        txt_files = sorted(
            p for p in data_path.rglob("*.txt")
            if not any(part.startswith(".") for part in p.relative_to(data_path).parts)
        )
        for p in txt_files:
            sources.append(BookSource(rel_path=str(p.relative_to(data_path)), raw_bytes=p.read_bytes()))
    else:
        raise ValueError(f"Expected directory or .zip archive, got: {data_path}")

    if not sources:
        raise FileNotFoundError(f"No .txt files found in {data_path}")
    return sources


def decode_book_bytes(raw_bytes: bytes) -> tuple[str, str]:
    for enc in ("utf-8-sig", "utf-8"):
        try:
            return raw_bytes.decode(enc), enc
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace"), "utf-8-replace"


def analyze_book(
    source: BookSource,
    tokenizer=None,
) -> tuple[BookDetailedProfile, list[ChapterRecord], list[str], str]:
    rel_path = source.rel_path
    raw_bytes = source.raw_bytes
    size_kb = round(len(raw_bytes) / 1024.0, 1)
    text, enc_status = decode_book_bytes(raw_bytes)

    replacement_chars = text.count("\ufffd")
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    newline_style = (
        "CRLF" if (crlf > 0 and lf == 0)
        else ("LF" if (lf > 0 and crlf == 0) else ("MIXED" if crlf > 0 else "NONE"))
    )

    raw_lines = text.splitlines()
    non_empty = [ln.strip() for ln in raw_lines if ln.strip()]
    non_empty_count = len(non_empty)

    line_lens = sorted(len(ln) for ln in non_empty)
    med_line_chars = round(percentile(line_lens, 50), 1)
    p90_line_chars = round(percentile(line_lens, 90), 1)
    prose_lines = [ln for ln in non_empty if len(ln) > 35]
    mid_breaks = sum(1 for ln in prose_lines if not ln.endswith(SENTENCE_END_CHARS))
    mid_break_ratio = mid_breaks / max(1, len(prose_lines))

    if med_line_chars == 0:
        wrap_style = "empty"
    elif med_line_chars <= 95 and p90_line_chars <= 130 and mid_break_ratio >= 0.35:
        wrap_style = "hard_wrap_fixed_width"
    elif med_line_chars >= 140 or p90_line_chars >= 320:
        wrap_style = "paragraph_per_line"
    else:
        wrap_style = "short_or_mixed_lines"

    words = text.split()
    num_words = len(words)
    num_chars = len(text)
    sentences = [s for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]
    num_sentences = len(sentences)
    avg_sent_words = round(num_words / max(1, num_sentences), 1)

    if tokenizer is not None and num_words > 0:
        exact_tokens = len(tokenizer.encode(text, add_special_tokens=False))
        tok_mode = "exact_tokenizer"
        tok_per_word = exact_tokens / max(1, num_words)
    else:
        tok_per_word = 1.35
        exact_tokens = int(round(num_words * tok_per_word))
        tok_mode = "heuristic_1.35"

    alpha_cnt = sum(1 for c in text if c.isalpha())
    vn_cnt = sum(1 for c in text if c in VIETNAMESE_DIACRITICS)
    vn_ratio = round(vn_cnt / max(1, alpha_cnt), 4)

    html_hits = len(HTML_TAG_RE.findall(text))
    glued_punct_hits = len(GLUED_PUNCT_RE.findall(text))
    glued_boundary_hits = len(GLUED_BOUNDARY_RE.findall(text))
    md5_norm = hashlib.md5(" ".join(words).encode("utf-8")).hexdigest() if words else ""

    # Level 2: Structure & Chapter Breakdown (split glued heading boundaries first)
    struct_lines = GLUED_HEADING_SPLIT_RE.sub(r"\1\n", text).splitlines()
    has_toc, toc_end = detect_toc_end_line(struct_lines, num_words)
    chap_type, part_cnt, chap_records, coverage = extract_chapters(
        struct_lines, toc_end, rel_path, tok_per_word
    )
    scene_breaks = sum(1 for ln in non_empty if SCENE_BREAK_RE.match(ln))

    front_slice = non_empty[:150]
    back_slice = non_empty[-120:] if non_empty_count > 120 else []
    front_bp = sum(len(BOILERPLATE_RE.findall(ln)) for ln in front_slice)
    back_bp = sum(len(BOILERPLATE_RE.findall(ln)) for ln in back_slice)

    if chap_records:
        c_toks = sorted(c.tokens for c in chap_records)
        c_min = c_toks[0]
        c_med = int(percentile(c_toks, 50))
        c_p90 = int(percentile(c_toks, 90))
        c_max = c_toks[-1]
        c_mean = statistics.mean(c_toks)
        c_cv = round(statistics.pstdev(c_toks) / max(1.0, c_mean), 3)
        c_gt_16k = sum(1 for t in c_toks if t > 16_384)
        c_gt_32k = sum(1 for t in c_toks if t > 32_768)
    else:
        c_min = c_med = c_p90 = c_max = exact_tokens
        c_cv = 0.0
        c_gt_16k = int(exact_tokens > 16_384)
        c_gt_32k = int(exact_tokens > 32_768)

    # Level 3: Content, Style & Genre
    dialogue_ratio = round(
        sum(1 for ln in non_empty if DIALOGUE_LINE_RE.match(ln)) / max(1, non_empty_count), 4
    )
    bullet_ratio = round(
        sum(1 for ln in non_empty if BULLET_LINE_RE.match(ln)) / max(1, non_empty_count), 4
    )
    question_ratio = round(
        sum(1 for ln in non_empty if ln.endswith("?")) / max(1, non_empty_count), 4
    )
    digit_ratio = round(
        sum(1 for c in text if c.isdigit()) / max(1, num_chars), 4
    )
    # Exclude ALL-CAPS headings when estimating proper-entity density
    non_heading_text = "\n".join(ln for ln in non_empty if not ln.isupper())
    mid_caps = len(MID_SENTENCE_CAP_RE.findall(non_heading_text))
    entity_density = round((mid_caps / max(1, num_words)) * 100.0, 2)

    all_word_tokens = WORD_RE.findall(text.lower())
    mattr = compute_mattr(all_word_tokens, window=1000)

    unigram_counts = Counter(all_word_tokens)
    bigram_counts = Counter(
        f"{a} {b}" for a, b in zip(all_word_tokens, all_word_tokens[1:])
    )
    primary_g, secondary_g, g_conf = classify_genre_multi(
        unigram_counts,
        bigram_counts,
        len(all_word_tokens),
        dialogue_ratio,
        question_ratio,
        bullet_ratio,
        digit_ratio,
    )

    pipeline_rec, q_flags = route_summarization_pipeline(
        tokens=exact_tokens,
        chapter_count=len(chap_records),
        coverage=coverage,
        max_chap_tokens=c_max,
        primary_genre=primary_g,
        dialogue_ratio=dialogue_ratio,
        vn_diacritic_ratio=vn_ratio,
        num_words=num_words,
    )
    if wrap_style == "hard_wrap_fixed_width":
        q_flags.append("needs_line_unwrap")
    if html_hits > 0:
        q_flags.append("has_html_tags")
    if glued_boundary_hits > 5:
        q_flags.append("has_glued_boundaries")
    if has_toc:
        q_flags.append("has_front_toc")

    sample_titles = " | ".join(c.chapter_title for c in chap_records[:5])
    start_body_line = chap_records[0].start_line - 1 if chap_records else toc_end
    body_sample_lines = [
        ln.strip() for ln in struct_lines[start_body_line : start_body_line + 25]
        if len(ln.strip()) > 20
    ]
    clean_excerpt = " ".join(body_sample_lines)[:260].replace("\n", " ")

    tfidf_tokens = [w for w in all_word_tokens if w not in VN_STOPWORDS]

    profile = BookDetailedProfile(
        rel_path=rel_path,
        size_kb=size_kb,
        num_chars=num_chars,
        num_words=num_words,
        num_sentences=num_sentences,
        num_paragraphs=non_empty_count,
        tokens=exact_tokens,
        token_count_mode=tok_mode,
        context_bucket=get_context_bucket(exact_tokens),
        encoding_status=enc_status,
        replacement_chars=replacement_chars,
        newline_style=newline_style,
        wrap_style=wrap_style,
        median_line_chars=med_line_chars,
        html_tag_hits=html_hits,
        glued_punct_hits=glued_punct_hits,
        glued_boundary_hits=glued_boundary_hits,
        vn_diacritic_ratio=vn_ratio,
        md5_normalized=md5_norm,
        has_front_toc=has_toc,
        toc_lines_skipped=toc_end,
        front_boilerplate_hits=front_bp,
        back_boilerplate_hits=back_bp,
        part_heading_count=part_cnt,
        chapter_pattern_type=chap_type,
        actual_chapter_count=len(chap_records),
        scene_break_count=scene_breaks,
        chapter_coverage_ratio=coverage,
        chapter_tokens_min=c_min,
        chapter_tokens_median=c_med,
        chapter_tokens_p90=c_p90,
        chapter_tokens_max=c_max,
        chapter_length_cv=c_cv,
        chapters_over_16k=c_gt_16k,
        chapters_over_32k=c_gt_32k,
        primary_genre=primary_g,
        secondary_genre=secondary_g,
        genre_confidence=g_conf,
        dialogue_line_ratio=dialogue_ratio,
        bullet_line_ratio=bullet_ratio,
        question_line_ratio=question_ratio,
        digit_char_ratio=digit_ratio,
        entity_cap_density=entity_density,
        avg_sentence_words=avg_sent_words,
        mattr_1000=mattr,
        top_keywords="",
        sample_chapter_titles=sample_titles,
        clean_opening_excerpt=clean_excerpt,
        recommended_summarization_pipeline=pipeline_rec,
        quality_flags=",".join(q_flags) if q_flags else "clean",
    )
    return profile, chap_records, tfidf_tokens, text


def attach_corpus_tfidf_keywords(
    profiles: list[BookDetailedProfile],
    doc_tokens: list[list[str]],
    top_k: int = 10,
) -> None:
    df: Counter[str] = Counter()
    for toks in doc_tokens:
        df.update(set(toks))

    n_docs = len(profiles)
    for p, toks in zip(profiles, doc_tokens):
        if not toks:
            continue
        tf = Counter(toks)
        total = len(toks)
        scores = {
            w: (cnt / total) * math.log((n_docs + 1) / (df[w] + 1))
            for w, cnt in tf.items()
            if cnt >= 3
        }
        top_words = [w for w, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]]
        p.top_keywords = ", ".join(top_words)


def enrich_with_qwen_llm(
    profiles: list[BookDetailedProfile],
    texts: list[str],
    model_path: str,
    tokenizer,
    max_model_len: int = 8192,
) -> None:
    """Optional Stage-2 semantic enrichment using local Qwen3.5-4B via vLLM."""
    from vllm import LLM, SamplingParams

    StructuredOutputsParams = None
    GuidedDecodingParams = None
    try:
        from vllm.sampling_params import StructuredOutputsParams as _SOP
        StructuredOutputsParams = _SOP
    except ImportError:
        try:
            from vllm.sampling_params import GuidedDecodingParams as _GDP
            GuidedDecodingParams = _GDP
        except ImportError:
            pass

    schema = {
        "type": "object",
        "properties": {
            "llm_genre": {"type": "string"},
            "llm_summarizability_score": {"type": "integer", "minimum": 1, "maximum": 5},
            "llm_core_premise": {"type": "string"},
        },
        "required": ["llm_genre", "llm_summarizability_score", "llm_core_premise"],
    }

    sys_prompt = (
        "Bạn là chuyên gia phân tích dữ liệu tóm tắt sách tiếng Việt. "
        "Đọc thông tin cấu trúc và 3 lát cắt (Đầu - Giữa - Cuối) của sách, sau đó trả về JSON gồm: "
        "llm_genre (thể loại chính xác), llm_summarizability_score (1-5: mức độ phù hợp để tóm tắt mạch lạc), "
        "và llm_core_premise (tóm tắt cốt lõi nội dung sách trong 1-2 câu ngắn gọn)."
    )

    valid_indices: list[int] = []
    prompts: list[str] = []

    for idx, (p, text) in enumerate(zip(profiles, texts)):
        if p.num_words < 100:
            continue
        ids = tokenizer.encode(text, add_special_tokens=False)
        n_tok = len(ids)
        win = 1400
        if n_tok <= win * 3:
            excerpt = text
        else:
            p1 = min(int(n_tok * 0.05), n_tok - win * 3)
            p2 = max(p1 + win, min(int(n_tok * 0.50) - win // 2, n_tok - win * 2))
            p3 = max(p2 + win, min(int(n_tok * 0.85), n_tok - win))
            excerpt = (
                f"[ĐẦU SÁCH]\n{tokenizer.decode(ids[p1:p1+win], skip_special_tokens=True)}\n\n"
                f"[GIỮA SÁCH]\n{tokenizer.decode(ids[p2:p2+win], skip_special_tokens=True)}\n\n"
                f"[CUỐI SÁCH]\n{tokenizer.decode(ids[p3:p3+win], skip_special_tokens=True)}"
            )

        user_msg = (
            f"File: {p.rel_path} | Số chương: {p.actual_chapter_count} | "
            f"Từ khóa TF-IDF: {p.top_keywords}\n\n{excerpt}"
        )
        msgs = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_msg}]
        try:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        prompts.append(prompt_str)
        valid_indices.append(idx)

    if not prompts:
        return

    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        max_model_len=max_model_len,
        gpu_memory_utilization=0.85,
    )
    sp_kwargs: dict[str, Any] = {"temperature": 0.1, "max_tokens": 350}
    if StructuredOutputsParams is not None:
        sp_kwargs["structured_outputs"] = StructuredOutputsParams(json=schema)
    elif GuidedDecodingParams is not None:
        sp_kwargs["guided_decoding"] = GuidedDecodingParams(json=schema)

    outputs = llm.generate(prompts, SamplingParams(**sp_kwargs))

    for idx, out in zip(valid_indices, outputs):
        if not out.outputs:
            continue
        raw = re.sub(r"<think>.*?</think>", "", out.outputs[0].text, flags=re.DOTALL).strip()
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw).strip()
        try:
            data = json.loads(raw)
            profiles[idx].llm_genre = str(data.get("llm_genre", ""))
            profiles[idx].llm_summarizability_score = int(data.get("llm_summarizability_score", 0))
            profiles[idx].llm_core_premise = str(data.get("llm_core_premise", ""))
        except Exception:
            pass


# ---------------------------------------------------------------------------
# 5. CLI & Report Generation
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Top-Down Detailed Analyzer for Vietnamese Book Summarization Datasets."
    )
    parser.add_argument(
        "--data_dir",
        type=Path,
        default=Path("/workspace/storage-shared/nlp/users/phuctd8/phuc_projects/text_sum_book-main/repo_data/"),
        help="Directory containing .txt files or path to a .zip archive",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("./book_dataset_deep_analysis"),
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/workspace/storage-shared/models/Qwen3.5-4B/",
        help="Path to Qwen3.5-4B for exact tokenization (and LLM profiling if --use_llm is set)",
    )
    parser.add_argument(
        "--exact_tokens",
        action="store_true",
        help="Load HuggingFace tokenizer from --model_path for exact token counts",
    )
    parser.add_argument(
        "--use_llm",
        action="store_true",
        help="Run Qwen3.5-4B via vLLM for semantic genre, summarizability score, and core premise",
    )
    args = parser.parse_args()

    sources = load_book_sources(args.data_dir)

    tokenizer = None
    if args.exact_tokens or args.use_llm:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    profiles: list[BookDetailedProfile] = []
    all_chapters: list[ChapterRecord] = []
    all_tfidf_tokens: list[list[str]] = []
    all_texts: list[str] = []

    for src in sources:
        prof, chaps, tfidf_toks, decoded_text = analyze_book(src, tokenizer=tokenizer)
        profiles.append(prof)
        all_chapters.extend(chaps)
        all_tfidf_tokens.append(tfidf_toks)
        if args.use_llm:
            all_texts.append(decoded_text)

    attach_corpus_tfidf_keywords(profiles, all_tfidf_tokens, top_k=10)

    if args.use_llm and tokenizer is not None:
        enrich_with_qwen_llm(profiles, all_texts, args.model_path, tokenizer)

    # Aggregate Corpus-Level Overview (Macro -> Meso -> Micro)
    n_books = len(profiles)
    hash_groups: dict[str, list[str]] = defaultdict(list)
    for p in profiles:
        if p.md5_normalized:
            hash_groups[p.md5_normalized].append(p.rel_path)
    dup_groups = [g for g in hash_groups.values() if len(g) > 1]

    bucket_order = ["< 4K", "4K - 16K", "16K - 32K", "32K - 64K", "64K - 128K", "> 128K"]
    bucket_counts = Counter(p.context_bucket for p in profiles)
    genre_counts = Counter(p.primary_genre for p in profiles)
    pipeline_counts = Counter(p.recommended_summarization_pipeline for p in profiles)
    wrap_counts = Counter(p.wrap_style for p in profiles)
    pattern_counts = Counter(p.chapter_pattern_type for p in profiles)

    all_chap_tokens = [c.tokens for c in all_chapters]
    books_with_chaps = [p for p in profiles if p.actual_chapter_count >= 2]

    overview = {
        "level_1_corpus_overview": {
            "data_dir": str(args.data_dir),
            "total_books": n_books,
            "total_size_mb": round(sum(p.size_kb for p in profiles) / 1024.0, 2),
            "total_words": sum(p.num_words for p in profiles),
            "total_sentences": sum(p.num_sentences for p in profiles),
            "total_tokens": sum(p.tokens for p in profiles),
            "token_count_mode": profiles[0].token_count_mode,
            "book_length_distributions": {
                "words": summarize_dist([p.num_words for p in profiles]),
                "tokens": summarize_dist([p.tokens for p in profiles]),
                "sentences": summarize_dist([p.num_sentences for p in profiles]),
            },
            "context_window_buckets": {b: bucket_counts.get(b, 0) for b in bucket_order},
            "hygiene_and_anomalies": {
                "wrap_styles": dict(wrap_counts),
                "duplicate_content_groups": len(dup_groups),
                "duplicate_groups_detail": dup_groups,
                "encoding_issues": sum(
                    1 for p in profiles
                    if p.encoding_status not in ("utf-8", "utf-8-sig") or p.replacement_chars > 0
                ),
                "books_with_html_tags": sum(1 for p in profiles if p.html_tag_hits > 0),
                "books_with_glued_punct": sum(1 for p in profiles if p.glued_punct_hits > 5),
                "books_with_glued_boundaries": sum(1 for p in profiles if p.glued_boundary_hits > 5),
            },
        },
        "level_2_chapter_and_structure": {
            "books_with_detected_chapters": len(books_with_chaps),
            "flat_books_without_chapters": n_books - len(books_with_chaps),
            "chapter_pattern_breakdown": dict(pattern_counts),
            "total_extracted_chapters": len(all_chapters),
            "books_with_front_toc": sum(1 for p in profiles if p.has_front_toc),
            "avg_chapter_coverage_ratio": round(
                statistics.mean(p.chapter_coverage_ratio for p in books_with_chaps), 3
            ) if books_with_chaps else 0.0,
            "chapter_token_distribution_across_corpus": summarize_dist(all_chap_tokens),
            "chapters_exceeding_16k_tokens": sum(1 for t in all_chap_tokens if t > 16_384),
            "chapters_exceeding_32k_tokens": sum(1 for t in all_chap_tokens if t > 32_768),
        },
        "level_3_genre_and_routing": {
            "primary_genre_distribution": dict(genre_counts.most_common()),
            "recommended_summarization_pipelines": dict(pipeline_counts.most_common()),
            "avg_dialogue_ratio": round(statistics.mean(p.dialogue_line_ratio for p in profiles), 4),
            "avg_mattr_1000": round(statistics.mean(p.mattr_1000 for p in profiles), 4),
        },
    }

    # Write Outputs
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "01_corpus_overview.json"
    books_csv = args.output_dir / "02_books_detailed_profile.csv"
    chaps_csv = args.output_dir / "03_chapter_breakdown.csv"
    samples_txt = args.output_dir / "04_representative_samples.txt"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(overview, f, ensure_ascii=False, indent=2)

    with books_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(asdict(profiles[0]).keys()))
        writer.writeheader()
        for p in profiles:
            writer.writerow(asdict(p))

    if all_chapters:
        with chaps_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(asdict(all_chapters[0]).keys()))
            writer.writeheader()
            for c in all_chapters:
                writer.writerow(asdict(c))
    elif chaps_csv.exists():
        chaps_csv.unlink()

    # Write human-readable spot check by genre
    with samples_txt.open("w", encoding="utf-8") as f:
        f.write("REPRESENTATIVE BOOK PROFILES BY GENRE & STRUCTURE\n")
        f.write("=" * 90 + "\n\n")
        seen_genres: set[str] = set()
        for p in sorted(profiles, key=lambda x: (-x.genre_confidence, -x.num_words)):
            if p.primary_genre in seen_genres and len(seen_genres) < len(genre_counts):
                continue
            seen_genres.add(p.primary_genre)
            f.write(f"[{p.primary_genre}] {p.rel_path}\n")
            f.write(
                f"  Scale     : {p.num_words:,} words | {p.tokens:,} tokens ({p.context_bucket})\n"
                f"  Structure : {p.actual_chapter_count} chapters [{p.chapter_pattern_type}] "
                f"(coverage={p.chapter_coverage_ratio*100:.1f}%, "
                f"chap_med={p.chapter_tokens_median:,} tok, chap_max={p.chapter_tokens_max:,} tok)\n"
                f"  Style     : Dialogue={p.dialogue_line_ratio*100:.1f}% | Bullets={p.bullet_line_ratio*100:.1f}% | "
                f"Entities={p.entity_cap_density:.2f}% | MATTR={p.mattr_1000:.3f}\n"
                f"  Pipeline  : {p.recommended_summarization_pipeline} (Flags: {p.quality_flags})\n"
                f"  Keywords  : {p.top_keywords}\n"
                f"  Chapters  : {p.sample_chapter_titles or 'N/A'}\n"
                f"  Opening   : {p.clean_opening_excerpt}...\n"
            )
            if p.llm_core_premise:
                f.write(f"  Qwen3.5   : [{p.llm_genre} | Score {p.llm_summarizability_score}/5] {p.llm_core_premise}\n")
            f.write("-" * 90 + "\n\n")

    # Console Summary Report
    l1 = overview["level_1_corpus_overview"]
    l2 = overview["level_2_chapter_and_structure"]

    print("=" * 86)
    print(f"TOP-DOWN BOOK DATASET ANALYSIS ({n_books} books)")
    print("=" * 86)
    print("[LEVEL 1: CORPUS OVERVIEW & HYGIENE]")
    print(f"  Total Scale   : {l1['total_size_mb']:.2f} MB | {l1['total_words']:,} words | {l1['total_tokens']:,} tokens ({l1['token_count_mode']})")
    tok_d = l1["book_length_distributions"]["tokens"]
    print(f"  Book Tokens   : Min={tok_d['min']:,.0f} | Median={tok_d['median']:,.0f} | P90={tok_d['p90']:,.0f} | Max={tok_d['max']:,.0f}")
    print(f"  Context Split : {l1['context_window_buckets']}")
    print(f"  Wrap Styles   : {l1['hygiene_and_anomalies']['wrap_styles']}")
    print(f"  Glued Issues  : punct>5={l1['hygiene_and_anomalies']['books_with_glued_punct']} | boundary>5={l1['hygiene_and_anomalies']['books_with_glued_boundaries']}")

    print("\n[LEVEL 2: CHAPTER & CHUNKING ARCHITECTURE]")
    print(f"  Chapter Books : {l2['books_with_detected_chapters']}/{n_books} ({l2['books_with_detected_chapters']/n_books*100:.1f}%) | Flat Books: {l2['flat_books_without_chapters']}")
    print(f"  Patterns      : {l2['chapter_pattern_breakdown']}")
    print(f"  Total Chapters: {l2['total_extracted_chapters']:,} | Front TOC detected: {l2['books_with_front_toc']} books | Avg Coverage: {l2['avg_chapter_coverage_ratio']*100:.1f}%")
    if l2["chapter_token_distribution_across_corpus"]:
        cd = l2["chapter_token_distribution_across_corpus"]
        print(f"  Chapter Tokens: Min={cd['min']:,.0f} | Median={cd['median']:,.0f} | P90={cd['p90']:,.0f} | Max={cd['max']:,.0f}")
    print(f"  Long Chapters : >16K tokens = {l2['chapters_exceeding_16k_tokens']} | >32K tokens = {l2['chapters_exceeding_32k_tokens']}")

    print("\n[LEVEL 3: GENRE & SUMMARIZATION PIPELINE ROUTING]")
    for g, cnt in genre_counts.most_common():
        print(f"  Genre | {g:<30}: {cnt:>3} ({cnt/n_books*100:>5.1f}%)")
    print("-" * 86)
    for pipe, cnt in pipeline_counts.most_common():
        print(f"  Route | {pipe:<48}: {cnt:>3} ({cnt/n_books*100:>5.1f}%)")
    print("=" * 86)
    print(f"1. Overview JSON  : {json_path}")
    print(f"2. Books CSV      : {books_csv}")
    print(f"3. Chapters CSV   : {chaps_csv if all_chapters else 'N/A (no chapters detected)'}")
    print(f"4. Samples Report : {samples_txt}")


if __name__ == "__main__":
    main()
