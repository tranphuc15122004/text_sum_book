"""Mode 1 Engine: Zero-Spoiler 30s Book Intro Summarization (`intro`).

Implements Genre-Aware Data-Dieting (hard physical 25-30% head cutoff for Fiction),
audience positioning (both 'Dành cho ai' and 'Không dành cho ai'), and a 2-Stage
Spoiler Auditor (deterministic keyword/withheld-chapter guard + binary ending audit).
"""
from __future__ import annotations

import re
import time
from typing import Any

from src.core.config import BookSumV3Config
from src.core.decider import BookSumDecider
from src.core.think_protocol import parse_length_request, strip_artifacts
from src.core.verifier import (
    BOILERPLATE_PATTERNS,
    calibrate_length_target,
    call_with_retry,
    detect_boilerplate,
    strip_leaked_cjk,
    trim_to_complete_sentence,
    verify_summary,
)
from src.core.vllm_adapter import DualProtocolVLLMClient
from src.indexing.models import BookIndex
from src.indexing.store import BookIndexStore
from src.modes.base import ModeResult

_AUDIENCE_FOR_RE = re.compile(r"(dành cho|phù hợp với|nên đọc|độc giả mục tiêu)", re.I)
_AUDIENCE_NOT_FOR_RE = re.compile(r"(không dành cho|không phù hợp với|cân nhắc nếu không|tránh đọc nếu)", re.I)
_CHAP_REF_RE = re.compile(r"\b(?:chương|hồi|phần|chapter)\s+(\d+)\b", re.I)
_PLACEHOLDER_AUD_RE = re.compile(
    r"(\.\.\.|…|:\s*(?:phù hợp với|không phù hợp với)\s*$|kết cục|danh tính hung thủ|nút thắt cuối)",
    re.I,
)
_GENERIC_SPOILER_STOP = {
    "ông", "bà", "anh", "cô", "chị", "em", "nó", "họ", "mình", "cho", "với", "nhưng", "khi", "nếu", "được", "không",
    "một", "hai", "này", "đó", "của", "trong", "ngoài", "trên", "dưới", "cùng", "đã", "sẽ", "đang",
}
_DIALOGUE_LINE_INTRO_RE = re.compile(r'^\s*[-–—"\“\'«]')


def _is_narrative_fable_nonfiction(book_index: BookIndex) -> bool:
    """Detect non-fiction business fables/stories (`nguoi-gioi-khong-phai-nguoi-lam-tat-ca`) needing spoiler guards."""
    if book_index.metadata.genre != "non_fiction":
        return False
    body_chs = book_index.body_chapters or book_index.chapters
    if not body_chs:
        return False
    toc_text = " ".join(c.title for c in body_chs[:12]).lower()
    if any(k in toc_text for k in ("câu chuyện", "chuyện về", "truyện", "hành trình của")):
        return True
    sample = "\n".join(book_index.chapter_text(c.chapter_id) for c in body_chs[:2])[:16000]
    lines = [ln for ln in sample.splitlines() if ln.strip()]
    if lines:
        dial_ratio = sum(1 for ln in lines if _DIALOGUE_LINE_INTRO_RE.match(ln)) / len(lines)
        if dial_ratio >= 0.08:
            return True
    return False


def _strip_intro_boilerplate(text: str) -> str:
    """Remove ebook watermarks/download URLs without clipping real narrative sentences."""
    if not text:
        return ""
    cleaned_lines: list[str] = []
    for ln in text.splitlines():
        if any(pat.search(ln) for label, pat in BOILERPLATE_PATTERNS if label == "tải ebook"):
            # Only strip the offending URL/watermark fragment inside a narrative line
            fixed = re.sub(r"(?i)(?:https?://)?(?:www\.)?(?:dtv-ebook|sachvui|tve-4u|isach|thuviensach)\.(?:com|org|net|vn|info)(?:/\S*)?", "", ln)
            fixed = re.sub(r"[ \t]{2,}", " ", fixed).strip()
            if fixed:
                cleaned_lines.append(fixed)
        else:
            cleaned_lines.append(ln)
    return "\n".join(cleaned_lines).strip()


def _is_valid_audience_line(line: str) -> bool:
    if not line or _PLACEHOLDER_AUD_RE.search(line):
        return False
    after_colon = line.split(":", 1)[1].strip() if ":" in line else line.strip()
    return len(after_colon.split()) >= 5


def _withheld_chapter_hits(summary: str, withheld_ids: list[int]) -> list[int]:
    if not withheld_ids:
        return []
    withheld_set = set(withheld_ids)
    hits: list[int] = []
    for m in _CHAP_REF_RE.finditer(summary or ""):
        num = int(m.group(1))
        if num in withheld_set and num not in hits:
            hits.append(num)
    return hits


_ENDING_RESOLUTION_RE = re.compile(
    r"(nghiền\s+nát|vỡ\s+vụn|san\s+bằng|đạp\s+dồn\s+dập|bị\s+giết|qua\s+đời|hy\s+sinh|kết\s+hôn|cưới\s+nhau|chia\s+ly|ly\s+hôn|"
    r"bắt\s+giữ|bị\s+bắt|tự\s+sát|thú\s+nhận|hung\s+thủ|thắng\s+cuộc|chiến\s+thắng|giải\s+cứu|"
    r"biến\s+[^.!?\n]{1,40}\s+thành|lò\s+nướng\s+bánh|đám\s+cưới)",
    re.I,
)
_FLASHFORWARD_PREFIX_RE = re.compile(r"^\s*(?:chương|hồi|phần)?\s*(\d{2,3})\s*[.:]\s+[A-ZÀ-ỸĐ]", re.U)
_TRUE_BOOK_START_RE = re.compile(
    r"(?:bản\s+quyền\s+tiếng\s+việt|©\s*\d{4}[^\n]{0,80}|(?:^|[\s\n])(?:chương\s+1|1)\.\s+[A-ZÀ-ỸĐ]{2,})",
    re.I,
)
_AUDIENCE_LINE_RE = re.compile(r"(?im)^\s*(?:[-*•]\s*)?\*{0,2}(?:dành\s+cho\s+ai|không\s+dành\s+cho\s+ai)\s*:\*{0,2}.*$")
_INTRO_WORD_STOP = frozenset(
    {
        "của", "và", "là", "những", "các", "một", "trong", "cho", "với", "này", "đó", "được",
        "không", "cũng", "nhưng", "khi", "từ", "đến", "về", "thì", "mà", "rất", "đã", "đang",
        "sẽ", "lại", "nên", "vì", "hay", "hoặc", "rằng", "để", "vào", "ra", "trên", "dưới",
        "có", "người", "cô", "anh", "cậu", "ông", "bà", "họ", "nó", "mình", "như", "sau", "trước",
    }
)


def _strip_audience_lines(text: str) -> str:
    """Exclude editorial audience-positioning lines before factual NLI grounding checks."""
    if not text:
        return ""
    lines = [ln for ln in text.splitlines() if not _AUDIENCE_LINE_RE.match(ln)]
    return "\n".join(lines).strip()


def _is_lazy_negated_audience(for_line: str, not_for_line: str) -> bool:
    """Detect lazy negation where `Không dành cho ai` just echoes `Dành cho ai` with `không`."""
    if not for_line or not not_for_line:
        return False
    neg_strip = re.compile(r"\b(?:không|chưa|ngại|ít|tránh|nếu|muốn|thích|đọc|tìm|dành|cho|phù|hợp|với|người|độc|giả|và|hoặc|những|các|câu|chuyện|sách|tác|phẩm)\b", re.I)
    f_body = for_line.split(":", 1)[1] if ":" in for_line else for_line
    nf_body = not_for_line.split(":", 1)[1] if ":" in not_for_line else not_for_line
    f_toks = {t for t in re.findall(r"[0-9a-zA-ZÀ-ỹđ]+", neg_strip.sub(" ", f_body.lower())) if len(t) >= 2}
    nf_toks = {t for t in re.findall(r"[0-9a-zA-ZÀ-ỹđ]+", neg_strip.sub(" ", nf_body.lower())) if len(t) >= 2}
    if not nf_toks or not f_toks:
        return False
    return (len(f_toks & nf_toks) / len(nf_toks)) >= 0.60


def _detect_ending_phrase_overlap(summary: str, ending_txt: str, tail_words: int = 500) -> list[str]:
    """Detect leaked ending resolution phrases or climax entity+outcome leaks from the true book ending."""
    s_low = re.sub(r"\s+", " ", (summary or "").lower()).strip()
    e_words = (ending_txt or "").split()
    if not s_low or not e_words:
        return []
    tail_txt = " ".join(e_words[-tail_words:])
    t_low = tail_txt.lower()
    hits: list[str] = []

    # 1. Distinctive resolution verbs/phrases appearing in BOTH the true ending and the intro
    for m in _ENDING_RESOLUTION_RE.finditer(t_low):
        phrase = m.group(0).strip()
        if phrase in s_low and phrase not in hits:
            hits.append(phrase)

    # 2. Content-rich 3-gram verbatim overlap against the final ~500 words
    s_toks = re.findall(r"[0-9a-zA-ZÀ-ỹđ]+", s_low, re.UNICODE)
    t_toks = re.findall(r"[0-9a-zA-ZÀ-ỹđ]+", t_low, re.UNICODE)
    t_3grams: set[str] = set()
    for i in range(len(t_toks) - 2):
        g = t_toks[i : i + 3]
        if sum(1 for w in g if len(w) >= 3 and w not in _INTRO_WORD_STOP) >= 2:
            t_3grams.add(" ".join(g))
    for i in range(len(s_toks) - 2):
        g_str = " ".join(s_toks[i : i + 3])
        if g_str in t_3grams and g_str not in hits:
            hits.append(g_str)

    # 3. Paraphrased climax leak: summary contains an unmistakable resolution verb/phrase AND shares >=2 ending nouns/entities
    s_res = [m.group(0).strip() for m in _ENDING_RESOLUTION_RE.finditer(s_low)]
    if s_res:
        s_prop = {w.lower() for w in re.findall(r"\b[A-ZÀ-ỸĐ][a-zà-ỹđ]{2,}\b|\brobot\b|\bhung thủ\b", summary or "")}
        t_prop = {w.lower() for w in re.findall(r"\b[A-ZÀ-ỸĐ][a-zà-ỹđ]{2,}\b|\brobot\b|\bhung thủ\b", tail_txt)}
        if s_prop & t_prop and (any(w in t_low for w in ("robot", "hung thủ", "chiến thắng", "kết thúc", "trận chiến")) or len(s_prop & t_prop) >= 2):
            for sr in s_res:
                if sr not in hits:
                    hits.append(sr)

    # Trigger when >=2 distinct content 3-grams overlap or >=1 unmistakable resolution phrase overlaps
    res_hits = [h for h in hits if _ENDING_RESOLUTION_RE.search(h)]
    if res_hits or len(hits) >= 2:
        return hits[:6]
    return []


def _ending_excerpt(book_index: BookIndex, max_words: int = 900) -> str:
    body_chapters = book_index.body_chapters or book_index.chapters
    if not body_chapters:
        return ""
    last_text = "\n\n".join(book_index.chapter_text(ch.chapter_id) for ch in body_chapters[-2:])
    words = last_text.split()
    return " ".join(words[-max_words:]) if len(words) > max_words else last_text


class IntroSummarizer:
    """Mode 1 (`intro`) 30s book blurb engine with Fiction Zero-Spoiler architecture."""

    def __init__(
        self,
        client: DualProtocolVLLMClient,
        config: BookSumV3Config,
        store: BookIndexStore | None = None,
        decider: BookSumDecider | None = None,
    ) -> None:
        self.client = client
        self.config = config
        self.store = store
        self.decider = decider

    def _slice_for_intro(
        self,
        book_index: BookIndex,
        *,
        max_ratio: float = 0.28,
        l1_cache: dict[str, str] | None = None,
    ) -> tuple[str, list[int], list[int]]:
        meta = book_index.metadata
        body_chapters = book_index.body_chapters or book_index.chapters
        if not body_chapters:
            return "", [], []

        if meta.genre == "fiction":
            is_thin_toc = bool(getattr(meta, "is_thin_or_toc_only", False))
            body_words = max(1, sum(c.word_count for c in body_chapters))
            # Clamp fiction slice budget by active max_model_len (safe on T4 8K as well as B200 32K)
            max_fic_words = min(4500, max(600, int((self.config.max_model_len - 1800) / 1.95)))
            eff_ratio = min(max_ratio, 0.25) if is_thin_toc else max_ratio
            word_budget = max(160 if is_thin_toc else 220, min(max_fic_words, int(body_words * eff_ratio)))
            kept_parts: list[str] = []
            allowed_ids: list[int] = []
            used_words = 0

            for ch_i, ch in enumerate(body_chapters):
                ch_txt = book_index.chapter_text(ch.chapter_id).strip()
                if ch_i == 0 and not is_thin_toc:
                    # Skip out-of-order high-numbered flash-forward prologue before copyright / Chapter 1 (`17. ... Bản quyền ... 1. ...`)
                    m_ff = _FLASHFORWARD_PREFIX_RE.match(ch_txt)
                    if m_ff and int(m_ff.group(1)) >= 8:
                        search_head = ch_txt[:9000]
                        m_start = _TRUE_BOOK_START_RE.search(search_head[m_ff.end() :])
                        if m_start:
                            cut_pos = m_ff.end() + m_start.start()
                            trimmed_txt = ch_txt[cut_pos:].strip()
                            if len(trimmed_txt.split()) >= 120:
                                ch_txt = trimmed_txt
                        elif len(body_chapters) >= 2 and ch.word_count < 1000:
                            # Indexer already split the flash-forward prologue into body_chapters[0]; skip it completely.
                            continue
                if is_thin_toc:
                    # For TOC-only fiction, withhold the final 30% of lines so late chapter titles (`Mãi Mãi Ở Bên Nhau`) never leak!
                    raw_lines = [ln for ln in ch_txt.splitlines() if ln.strip()]
                    if len(raw_lines) >= 6:
                        ch_txt = "\n".join(raw_lines[: max(3, int(len(raw_lines) * 0.70))])
                ch_words = ch_txt.split()
                if not ch_words:
                    continue
                if not kept_parts:
                    slice_w = ch_words[:word_budget]
                    kept_parts.append(f"## {ch.title}\n{' '.join(slice_w)}")
                    allowed_ids.append(ch.chapter_id)
                    used_words += len(slice_w)
                    if used_words >= word_budget:
                        break
                    continue
                remaining = word_budget - used_words
                if remaining < 80:
                    break
                take = ch_words[:remaining]
                kept_parts.append(f"## {ch.title}\n{' '.join(take)}")
                allowed_ids.append(ch.chapter_id)
                used_words += len(take)
                if used_words >= word_budget:
                    break

            allowed_set = set(allowed_ids)
            withheld_ids = [c.chapter_id for c in body_chapters if c.chapter_id not in allowed_set]
            return "\n\n".join(kept_parts), allowed_ids, withheld_ids

        # Non-fiction / anthology: front-matter leads + full TOC titles + opening chapter + optional L1 leads
        parts: list[str] = []
        front_parts = []
        for ch in book_index.chapters:
            if ch.section_role != "front_matter":
                continue
            ftxt = book_index.chapter_text(ch.chapter_id).strip()
            if detect_boilerplate(ftxt) and len(ftxt.split()) < 80:
                continue
            if ftxt:
                front_parts.append(" ".join(ftxt.split()[:400]))
        if front_parts:
            parts.append(
                f"[Tên sách: {meta.title}]\n"
                "[Lời mở đầu / Lời tựa — LƯU Ý: người ký tên cuối Lời nói đầu/Lời tựa có thể KHÁC tác giả chính của sách]\n"
                + "\n".join(front_parts[:2])
            )
        else:
            parts.append(f"[Tên sách: {meta.title}]")

        toc_source = body_chapters[:-2] if (_is_narrative_fable_nonfiction(book_index) and len(body_chapters) >= 4) else body_chapters
        toc_lines = [f"- {c.title}" for c in toc_source[:30]]
        parts.append("[Mục lục các phần chính]\n" + "\n".join(toc_lines))

        used = sum(len(p.split()) for p in parts)
        # Clamp non-fiction/anthology slice budget by active max_model_len (safe on T4 8K too)
        max_total_words = min(3500, max(600, int((self.config.max_model_len - 1800) / 1.85)))
        open_budget = max(350, max_total_words - used)
        if meta.structure_type == "flat" and len(body_chapters) >= 2:
            # Sample Head (55%) + Middle (25%) + Tail (20%) across flat non-fiction books so intro covers full scope!
            all_b_text = "\n\n".join(book_index.chapter_text(ch.chapter_id) for ch in body_chapters)
            all_w = all_b_text.split()
            if len(all_w) <= open_budget:
                parts.append("[Nội dung chính]\n" + " ".join(all_w))
            else:
                h_n = int(open_budget * 0.55)
                m_n = int(open_budget * 0.25)
                t_n = max(100, open_budget - h_n - m_n)
                m_start = max(h_n, (len(all_w) // 2) - (m_n // 2))
                t_start = max(m_start + m_n, len(all_w) - t_n)
                parts.append("[Phần đầu sách]\n" + " ".join(all_w[:h_n]))
                parts.append("[Phần giữa sách]\n" + " ".join(all_w[m_start : m_start + m_n]))
                parts.append("[Phần cuối sách]\n" + " ".join(all_w[t_start:]))
        else:
            for ch in body_chapters:
                if open_budget <= 100:
                    break
                wlist = book_index.chapter_text(ch.chapter_id).split()
                take = wlist[: min(len(wlist), open_budget)]
                parts.append(f"## {ch.title}\n{' '.join(take)}")
                open_budget -= len(take)

        if l1_cache:
            leads = []
            for ch in body_chapters[:12]:
                note = (l1_cache.get(f"ch_{ch.chapter_id}") or "").strip()
                if note:
                    leads.append(f"- {ch.title}: {' '.join(note.split()[:45])}")
            if leads:
                parts.append("[Ý chính các chương]\n" + "\n".join(leads))

        return "\n\n".join(parts), [c.chapter_id for c in body_chapters], []

    @staticmethod
    def _build_request(genre: str, target_words: int, strict_retry: bool = False, is_thin: bool = False) -> str:
        if genre == "fiction":
            aud_not_ex = "người chỉ tìm sách hướng dẫn kỹ năng thực dụng, người thích nhịp truyện hành động dồn dập hoặc ngại tình tiết chậm"
        elif genre == "anthology":
            aud_not_ex = "người muốn đọc một cốt truyện liền mạch dài hơi thay vì các bài/mục độc lập"
        else:
            aud_not_ex = "người tìm tài liệu chuyên khảo học thuật sâu/chứng minh kỹ thuật phức tạp, hoặc người muốn đọc tiểu thuyết giải trí thay vì kiến thức/kỹ năng"
        aud = (
            "Cuối bài BẮT BUỘC viết đúng 2 dòng định vị độc giả CỤ THỂ theo nội dung sách (KHÔNG dùng dấu '...', KHÔNG lặp lại thông tin đã kể ở trên):\n"
            "- `**Dành cho ai:**` nêu rõ nhu cầu/sở thích/hoàn cảnh đọc phù hợp nhất với cuốn sách.\n"
            f"- `**Không dành cho ai:**` nêu rõ KỲ VỌNG hoặc PHONG CÁCH ĐỌC không khớp (ví dụ: {aud_not_ex}) — TUYỆT ĐỐI KHÔNG chỉ phủ định lại câu 'Dành cho ai'."
        )
        if is_thin:
            toc_spoil_rule = (
                " Với tiểu thuyết/truyện, TUYỆT ĐỐI KHÔNG nhắc tên các chương ở nửa sau/phần kết để tránh lộ kết cục."
                if genre == "fiction"
                else ""
            )
            return (
                f"Văn bản nguồn là danh mục/mục lục ngắn. Viết bài giới thiệu khoảng {target_words} từ nêu rõ phạm vi chủ đề, "
                f"cách sắp xếp và 2–3 mục tiêu biểu ở phần đầu; TUYỆT ĐỐI KHÔNG bịa thêm cốt truyện hay chi tiết không có trong nguồn.{toc_spoil_rule} {aud}"
            )
        if genre == "fiction":
            no_spoil = (
                "CẢNH BÁO NGHIÊM NGẶT: Mở đầu bằng 1 câu dẫn cuốn hút (hook) khái quát bối cảnh, chủ đề, giọng văn và xung đột/biến cố khởi đầu "
                "(KHÔNG kể lại nguyên tình tiết từng cảnh mở đầu, giữ NHẤT QUÁN 1 đại từ cho nhân vật chính — KHÔNG trộn lẫn 'cô'/'em' hay 'anh'/'chàng', "
                "tối đa 1 vế ngắn về tác giả, KHÔNG kể tiểu sử dài dòng, KHÔNG liệt kê chương kiểu 'Chương 1 nói về...'); "
                "kiểm tra chính xác tên và vai trò nhân vật đúng như đoạn mở đầu (KHÔNG đảo vai trò hay gán nhầm chức vị); "
                "TUYỆT ĐỐI KHÔNG tiết lộ kết cục, danh tính hung thủ, cái chết hay nút thắt cuối."
            )
            if strict_retry:
                no_spoil += " CHỈ DỪNG Ở TÌNH HUỐNG KHỞI ĐẦU, KHÔNG ĐOÁN PHẦN KẾT."
            return f"Viết bài giới thiệu 30s cho tiểu thuyết/truyện khoảng {target_words} từ (đã gồm 2 dòng độc giả). {no_spoil} {aud}"
        if genre == "anthology":
            return (
                f"Viết bài giới thiệu 30s cho sách tuyển tập/tra cứu khoảng {target_words} từ (đã gồm 2 dòng độc giả): "
                f"mở bằng 1 câu hook về giá trị sử dụng, nêu phạm vi chủ đề lớn, cách sắp xếp nội dung và 2–3 ví dụ tiêu biểu (KHÔNG liệt kê khô khan). {aud}"
            )
        return (
            f"Viết bài giới thiệu 30s cho sách kỹ năng/kiến thức/nghị luận khoảng {target_words} từ (đã gồm 2 dòng độc giả): "
            f"mở bằng 1 câu dẫn (hook) nêu vấn đề cốt lõi, sau đó gom thành 2–3 trụ cột giá trị chính "
            f"(TUYỆT ĐỐI KHÔNG liệt kê tuần tự 'Chương 1..., Chương 2...', KHÔNG sa đà kể chi tiết 1–2 vụ án/ví dụ dài thay cho giá trị bao quát của cả cuốn sách), "
            f"phân biệt rõ TÁC GIẢ CHÍNH với người viết Lời nói đầu/Lời tựa, chép chính xác số liệu/tỷ lệ từ nguồn, "
            f"luôn quy chiếu quan điểm riêng bằng 'Theo tác giả...' và nêu rõ lợi ích thực tiễn người đọc nhận được. KHÔNG phóng đại vượt quá văn bản gốc. {aud}"
        )

    def _binary_spoiler_audit(
        self,
        summary: str,
        ending_txt: str,
        call_logs: list[dict[str, Any]],
    ) -> tuple[bool | None, str]:
        if not ending_txt.strip():
            return False, "no_ending_text"
        sys_p = (
            "Bạn là chuyên gia kiểm duyệt chống lộ kết (Zero-Spoiler). "
            "So sánh [ĐOẠN KẾT SÁCH] với [BÀI GIỚI THIỆU]. Nếu bài giới thiệu tiết lộ cái kết, nút thắt cuối, "
            "cảnh chiến thắng/phá hủy robot-quái vật-kẻ thù hoặc hậu quả sau trận chiến (kể cả khi diễn đạt khác từ), "
            "hung thủ hoặc số phận cuối cùng của nhân vật chính, trả lời dòng đầu `HAS_SPOILER: YES`; "
            "nếu không lộ kết, trả lời `HAS_SPOILER: NO`, kèm 1 câu giải thích."
        )
        # Inspect the TRUE end of the ending excerpt (`[-4500:]`, not `[:3000]`).
        user_p = f"[ĐOẠN KẾT SÁCH]\n{ending_txt[-4500:]}\n\n[BÀI GIỚI THIỆU]\n{summary}"
        out = self.client.generate_structured(
            sys_p,
            user_p,
            max_tokens=512,
            temperature=0.0,
            neutral_framing=False,
            stage="mode1_spoiler_audit",
            call_logs=call_logs,
        )
        raw_out = (out.get("text") or "").strip()
        if not raw_out:
            return None, "inconclusive_empty"
        first_line = raw_out.splitlines()[0].upper()
        if "YES" in first_line and "NO" not in first_line.split("YES")[0]:
            return True, raw_out
        if "NO" in first_line:
            return False, raw_out
        return None, f"inconclusive: {raw_out[:120]}"

    def _ensure_audience_lines(
        self,
        summary: str,
        meta: Any,
        sliced_text: str,
        call_logs: list[dict[str, Any]],
    ) -> tuple[str, bool, bool]:
        """Ensure both audience positioning sides are present, valid, and not a lazy echo negation."""
        if not summary:
            return summary, False, False
        positive_aud = re.sub(r"không\s+(?:dành\s+cho|phù\s+hợp\s+với)", "", summary, flags=re.I)
        has_for = bool(_AUDIENCE_FOR_RE.search(positive_aud))
        has_not_for = bool(_AUDIENCE_NOT_FOR_RE.search(summary))
        m_for_cur = re.search(r"(?im)^.*(?:dành cho|phù hợp với).*$", positive_aud)
        m_not_cur = re.search(r"(?im)^.*(?:không dành cho|không phù hợp với).*$", summary)
        lazy_neg = bool(
            has_for
            and has_not_for
            and m_for_cur
            and m_not_cur
            and _is_lazy_negated_audience(m_for_cur.group(0), m_not_cur.group(0))
        )
        if has_for and has_not_for and not lazy_neg:
            return strip_leaked_cjk(summary, sliced_text), True, True

        aud_sys = (
            "Dựa trên bài giới thiệu sách, viết ĐÚNG 2 dòng định vị độc giả ngắn gọn, cụ thể (KHÔNG dùng dấu '...'):\n"
            "**Dành cho ai:** <nhóm độc giả có nhu cầu/gu đọc hợp nhất với nội dung sách>.\n"
            "**Không dành cho ai:** <người có kỳ vọng hoặc phong cách đọc khác biệt (KHÔNG chỉ lặp lại câu trên ở dạng phủ định)>."
        )
        try:
            aud_out = self.client.generate_structured(
                aud_sys,
                f"[TÊN SÁCH] {meta.title}\n[THỂ LOẠI] {meta.genre}\n[BÀI GIỚI THIỆU]\n{summary}",
                max_tokens=384,
                temperature=0.0,
                neutral_framing=False,
                stage="mode1_audience_fix",
                call_logs=call_logs,
            )
            aud_txt = (aud_out.get("text") or "").strip()
        except Exception:
            aud_txt = ""
        genre_fallback_for = (
            f"**Dành cho ai:** Phù hợp với người yêu thích tác phẩm truyện/tiểu thuyết và muốn khám phá câu chuyện trong {meta.title}."
            if meta.genre == "fiction"
            else f"**Dành cho ai:** Phù hợp với độc giả muốn nắm nhanh các luận điểm và giá trị thực tiễn từ {meta.title}."
        )
        genre_fallback_not = (
            "**Không dành cho ai:** Không phù hợp với người đọc chỉ tìm tài liệu hướng dẫn kỹ năng hoặc kiến thức tra cứu thuần túy."
            if meta.genre == "fiction"
            else "**Không dành cho ai:** Không phù hợp với người đọc đang tìm một tác phẩm kể chuyện giải trí hoặc muốn tóm tắt từng tình tiết nhỏ."
        )
        if lazy_neg and m_not_cur is not None:
            m_not_cand = re.search(r"(?im)^.*(?:không dành cho|không phù hợp với).*$", aud_txt)
            cand_not = m_not_cand.group(0).strip() if m_not_cand else ""
            repl_not = (
                cand_not
                if (_is_valid_audience_line(cand_not) and not _is_lazy_negated_audience(m_for_cur.group(0), cand_not))  # type: ignore[union-attr]
                else genre_fallback_not
            )
            summary = re.sub(r"(?im)^.*(?:không dành cho|không phù hợp với).*$", repl_not, summary, count=1)
            return strip_leaked_cjk(summary, sliced_text), True, True

        lines_to_add: list[str] = []
        if not has_for:
            m_for = re.search(r"(?im)^.*(?:dành cho|phù hợp với).*$", aud_txt)
            cand_for = m_for.group(0).strip() if m_for else ""
            lines_to_add.append(cand_for if _is_valid_audience_line(cand_for) else genre_fallback_for)
        if not has_not_for:
            m_not = re.search(r"(?im)^.*(?:không dành cho|không phù hợp với).*$", aud_txt)
            cand_not = m_not.group(0).strip() if m_not else ""
            for_ref = (m_for_cur.group(0) if m_for_cur else (lines_to_add[0] if lines_to_add else ""))
            valid_not = _is_valid_audience_line(cand_not) and not _is_lazy_negated_audience(for_ref, cand_not)
            lines_to_add.append(cand_not if valid_not else genre_fallback_not)
        if lines_to_add:
            summary = f"{summary}\n\n" + "\n".join(lines_to_add)
        summary = strip_leaked_cjk(summary, sliced_text)
        pos_after = re.sub(r"không\s+(?:dành\s+cho|phù\s+hợp\s+với)", "", summary, flags=re.I)
        return summary, bool(_AUDIENCE_FOR_RE.search(pos_after)), bool(_AUDIENCE_NOT_FOR_RE.search(summary))

    def summarize(
        self,
        book_index: BookIndex,
        *,
        target_words: int = 210,
        spoiler_keywords: list[str] | None = None,
        index_cache_hit: bool = False,
    ) -> ModeResult:
        t0 = time.perf_counter()
        call_logs: list[dict[str, Any]] = []
        meta = book_index.metadata
        if not (book_index.body_chapters or book_index.chapters):
            return ModeResult(
                mode="intro",
                summary="",
                status_code="EMPTY_BOOK",
                book_id=meta.book_id,
                book_sha256=meta.content_sha256,
                genre=meta.genre,
                route="empty",
                index_cache_hit=index_cache_hit,
                latency_s=round(time.perf_counter() - t0, 3),
            )

        model_key = f"{self.config.think_model}|m2|{self.config.cache_version}"
        l1_cache = self.store.load_l1_cache(meta.content_sha256, model_key) if self.store else {}
        body_chapters_m1 = book_index.body_chapters or book_index.chapters
        body_words_m1 = sum(c.word_count for c in body_chapters_m1)
        is_fable_nf = _is_narrative_fable_nonfiction(book_index)
        needs_spoiler_guard = (meta.genre == "fiction") or is_fable_nf
        init_head_ratio = 0.20 if (meta.genre == "fiction" and body_words_m1 < 4000) else 0.22
        sliced_text, allowed_ids, withheld_ids = self._slice_for_intro(
            book_index,
            max_ratio=init_head_ratio,
            l1_cache=l1_cache,
        )

        eff_target = max(160, min(220, int(target_words)))
        length_hint = f"khoảng {eff_target} từ"
        length_spec = parse_length_request(length_hint)
        is_thin = bool(getattr(meta, "is_thin_or_toc_only", False))
        req_text = self._build_request(meta.genre, eff_target, strict_retry=False, is_thin=is_thin)

        gen_res, ver = call_with_retry(
            lambda temp, mtoks: self.client.summarize_think(
                [sliced_text],
                request=req_text,
                style="sach",
                length_text=length_hint,
                temperature=temp,
                max_tokens=mtoks,
                stage="mode1_intro_gen",
                call_logs=call_logs,
            ),
            lambda r: verify_summary(
                r.get("summary", ""),
                sliced_text,
                mode="intro",
                length_spec=length_spec,
                spoiler_keywords=spoiler_keywords,
                artifacts=r.get("artifacts"),
                truncated=bool(r.get("truncated")),
                max_unsupported=5,
            ),
            base_temperature=self.config.temperature,
            base_max_tokens=min(self.config.max_output_tokens, 1536),
            max_attempts=2,
            retry_on_length=True,
        )
        summary = trim_to_complete_sentence(_strip_intro_boilerplate(strip_artifacts(gen_res.get("summary", "").strip())))
        withheld_hits = _withheld_chapter_hits(summary, withheld_ids)
        spoiler_flagged = bool(withheld_hits) or ("zero_spoiler" in ver.failed_checks)
        audit_note = ""
        audit_inconclusive = False
        spoiler_rewritten = False
        spoiler_audit_after_rewrite: bool | None = None

        ending_txt_cached = _ending_excerpt(book_index) if needs_spoiler_guard else ""
        ending_overlap_hits: list[str] = []
        if needs_spoiler_guard and summary and ending_txt_cached:
            ending_overlap_hits = _detect_ending_phrase_overlap(summary, ending_txt_cached)
            if ending_overlap_hits:
                spoiler_flagged = True
                audit_note = f"ending_phrase_overlap: {ending_overlap_hits}"

        if needs_spoiler_guard and summary and not spoiler_flagged:
            has_sp, audit_note = self._binary_spoiler_audit(summary, ending_txt_cached, call_logs)
            if has_sp is None:
                # Fail-closed: treat inconclusive audit conservatively so we rewrite from a tighter 15% slice.
                audit_inconclusive = True
                spoiler_flagged = True
            else:
                spoiler_flagged = has_sp

        # Automatic stricter 15% head-slice rewrite if any spoiler or withheld chapter reference surfaced
        if needs_spoiler_guard and spoiler_flagged:
            strict_slice, strict_allowed, strict_withheld = self._slice_for_intro(book_index, max_ratio=0.15)
            strict_req = self._build_request(meta.genre, eff_target, strict_retry=True, is_thin=is_thin)
            if ending_overlap_hits:
                strict_req += (
                    " TUYỆT ĐỐI CẤM nhắc tới các chi tiết/cụm từ tiết lộ kết cục sau: "
                    + ", ".join(f"'{p}'" for p in ending_overlap_hits[:4])
                    + "."
                )
            retry_out = self.client.summarize_think(
                [strict_slice],
                request=strict_req,
                style="sach",
                length_text=length_hint,
                temperature=0.3,
                max_tokens=min(self.config.max_output_tokens, 1536),
                stage="mode1_intro_spoiler_rewrite",
                call_logs=call_logs,
            )
            cand_summary = _strip_intro_boilerplate(strip_artifacts((retry_out.get("summary") or "").strip()))
            # Regression fix (`XaXomMui` 28w / `mot-nua-hon-toi` 93w): retry with calibrated length
            # if rewrite collapsed too short instead of blindly accepting a tiny stub.
            if cand_summary and len(cand_summary.split()) < 100 and meta.total_words >= 300:
                cal_words = calibrate_length_target(eff_target, eff_target, len(cand_summary.split()))
                retry_out2 = self.client.summarize_think(
                    [strict_slice],
                    request=self._build_request(meta.genre, cal_words, strict_retry=True, is_thin=is_thin),
                    style="sach",
                    length_text=f"khoảng {cal_words} từ",
                    temperature=0.25,
                    max_tokens=min(self.config.max_output_tokens, 1536),
                    stage="mode1_intro_spoiler_rewrite_len",
                    call_logs=call_logs,
                )
                cand2 = _strip_intro_boilerplate(strip_artifacts((retry_out2.get("summary") or "").strip()))
                if len(cand2.split()) > len(cand_summary.split()):
                    cand_summary = cand2
                    retry_out = retry_out2
            if cand_summary and (len(cand_summary.split()) >= 80 or not summary or len(cand_summary.split()) >= len(summary.split())):
                summary = trim_to_complete_sentence(cand_summary)
                allowed_ids = strict_allowed
                withheld_ids = strict_withheld
                withheld_hits = _withheld_chapter_hits(summary, withheld_ids)
                spoiler_rewritten = True
                # Re-audit rewritten fiction intro to detect spoilers leaked from LLM parametric memory
                sp_after, note_after = self._binary_spoiler_audit(summary, _ending_excerpt(book_index), call_logs)
                spoiler_audit_after_rewrite = sp_after
                if note_after:
                    audit_note = f"{audit_note} | post_rewrite: {note_after}".strip(" |")
                # 2nd ultra-safe premise-only rewrite if post-rewrite audit still flags or is inconclusive
                if sp_after is not False and meta.genre == "fiction":
                    ultra_slice, ultra_allowed, ultra_withheld = self._slice_for_intro(book_index, max_ratio=0.12)
                    ultra_words = max(140, min(target_words, 200))
                    ultra_req = (
                        f"Chỉ viết lời mở đầu giới thiệu bối cảnh và nhân vật ban đầu khoảng {ultra_words} từ. "
                        "TUYỆT ĐỐI KHÔNG nhắc tới kết cục, chia ly, lựa chọn cuối cùng, hung thủ, đám cưới hay giải pháp cuối. "
                        "Cuối bài ghi rõ `**Dành cho ai:** ...` và `**Không dành cho ai:** ...`."
                    )
                    ultra_out = self.client.summarize_think(
                        [ultra_slice],
                        request=ultra_req,
                        style="sach",
                        length_text=f"khoảng {ultra_words} từ",
                        temperature=0.2,
                        max_tokens=min(self.config.max_output_tokens, 1536),
                        stage="mode1_intro_spoiler_rewrite_ultra",
                        call_logs=call_logs,
                    )
                    cand_ultra = _strip_intro_boilerplate(strip_artifacts((ultra_out.get("summary") or "").strip()))
                    if cand_ultra and len(cand_ultra.split()) >= 70:
                        summary = trim_to_complete_sentence(cand_ultra)
                        allowed_ids = ultra_allowed
                        withheld_ids = ultra_withheld
                        withheld_hits = _withheld_chapter_hits(summary, withheld_ids)
                        retry_out = ultra_out
                ver = verify_summary(
                    summary,
                    strict_slice,
                    mode="intro",
                    length_spec=length_spec,
                    spoiler_keywords=spoiler_keywords,
                    artifacts=retry_out.get("artifacts"),
                    truncated=bool(retry_out.get("truncated")),
                    max_unsupported=5,
                )

        # Deterministic residual spoiler guard for user-supplied spoiler keywords (NEVER passed in blind eval):
        # preserves paragraph breaks and matches whole words/phrases rather than raw substrings.
        if meta.genre == "fiction" and summary and spoiler_keywords:
            distinctive_kws = [
                kw.strip() for kw in spoiler_keywords
                if kw and len(kw.strip()) >= 4 and kw.strip().lower() not in _GENERIC_SPOILER_STOP
            ]
            kw_patterns = [re.compile(rf"(?<!\w){re.escape(kw)}(?!\w)", re.I) for kw in distinctive_kws]
            rem_hits = [kw for kw, pat in zip(distinctive_kws, kw_patterns) if pat.search(summary)]
            if rem_hits:
                kept_paras: list[str] = []
                for para in summary.splitlines():
                    p_strip = para.strip()
                    if not p_strip:
                        kept_paras.append("")
                        continue
                    sents = re.split(r"(?<=[.!?…])\s+", p_strip)
                    kept_s = [s for s in sents if not any(pat.search(s) for pat in kw_patterns)]
                    if kept_s:
                        kept_paras.append(" ".join(kept_s))
                candidate_clean = re.sub(r"\n{3,}", "\n\n", "\n".join(kept_paras)).strip()
                if candidate_clean and len(candidate_clean.split()) >= 40:
                    summary = trim_to_complete_sentence(candidate_clean)
                    ver = verify_summary(
                        summary,
                        sliced_text,
                        mode="intro",
                        length_spec=length_spec,
                        spoiler_keywords=distinctive_kws,
                        max_unsupported=5,
                    )

        # Ensure both audience positioning sides ('Dành cho' and 'Không dành cho') are present and non-placeholder
        summary, has_for, has_not_for = self._ensure_audience_lines(summary, meta, sliced_text, call_logs)

        # System One Decider verification (+ optional 14B cascade) for factual fidelity (e.g. wrong Pareto ratios)
        intro_decider_meta: dict[str, Any] | None = None
        if (
            self.decider is not None
            and self.decider.enabled
            and self.config.decider_mode != "off"
            and summary
        ):
            support_k = int(getattr(self.config, "decider_support_k", 5) or 5)
            # Exclude editorial audience positioning lines so they don't trigger spurious `n_low == 1` cascades/repairs
            summary_body_only = _strip_audience_lines(summary) or summary
            d_intro = self.decider.faithful_check_scoped(
                summary_body_only,
                default_source=sliced_text,
                threshold=self.config.decider_faithful_threshold,
                k=support_k,
                max_sentences=20,
            )
            j_intro = self.decider.judge_summary(sliced_text, summary)
            if d_intro is not None or j_intro is not None:
                old_low_list = (d_intro or {}).get("low") or []
                old_low_n = len(old_low_list)
                old_mean = float((d_intro or {}).get("mean", 1.0)) if d_intro is not None else 1.0
                old_core = float((j_intro or {}).get("core_mean", 0.0)) if j_intro is not None else None
                intro_decider_meta = {
                    "n_low": old_low_n,
                    "mean": (d_intro or {}).get("mean"),
                    "judge": j_intro,
                    "revised": False,
                    "cascaded": False,
                }
                accept_thr = float(getattr(self.config, "decider_cascade_accept", 3.8) or 3.8)
                can_cascade = bool(
                    self.config.synth_server
                    and getattr(self.config, "decider_cascade_enabled", False)
                    and ((old_core is not None and old_core < accept_thr) or old_low_n >= 2)
                )
                if can_cascade:
                    try:
                        c14_out = self.client.summarize_think(
                            [sliced_text],
                            request=req_text,
                            style="sach",
                            length_text=length_hint,
                            temperature=self.config.temperature,
                            max_tokens=min(self.config.max_output_tokens, 1536),
                            force_synth=True,
                            stage="mode1_intro_cascade14b",
                            call_logs=call_logs,
                        )
                        cand_14 = trim_to_complete_sentence(
                            strip_leaked_cjk(_strip_intro_boilerplate(strip_artifacts((c14_out.get("summary") or "").strip())), sliced_text)
                        )
                        if cand_14 and len(cand_14.split()) >= 70:
                            sp_bad_14 = bool(
                                _withheld_chapter_hits(cand_14, withheld_ids)
                                or (needs_spoiler_guard and ending_txt_cached and _detect_ending_phrase_overlap(cand_14, ending_txt_cached))
                            )
                            if (not sp_bad_14) and needs_spoiler_guard and ending_txt_cached:
                                sp_14_bin, _ = self._binary_spoiler_audit(cand_14, ending_txt_cached, call_logs)
                                if sp_14_bin is not False:
                                    sp_bad_14 = True
                            if not sp_bad_14:
                                cand_14, c14_for, c14_not = self._ensure_audience_lines(cand_14, meta, sliced_text, call_logs)
                                cand_14_body = _strip_audience_lines(cand_14) or cand_14
                                d_14 = self.decider.faithful_check_scoped(
                                    cand_14_body,
                                    default_source=sliced_text,
                                    threshold=self.config.decider_faithful_threshold,
                                    k=support_k,
                                    max_sentences=20,
                                )
                                j_14 = self.decider.judge_summary(sliced_text, cand_14)
                                new_low_n = len((d_14 or {}).get("low") or [])
                                new_core = float((j_14 or {}).get("core_mean", 0.0)) if j_14 is not None else None
                                improved = (
                                    (new_core is not None and old_core is not None and new_core > old_core)
                                    or (new_low_n < old_low_n)
                                )
                                if improved:
                                    summary = cand_14
                                    has_for, has_not_for = c14_for, c14_not
                                    old_low_list = (d_14 or {}).get("low") or []
                                    old_low_n = new_low_n
                                    old_core = new_core
                                    intro_decider_meta["revised"] = True
                                    intro_decider_meta["cascaded"] = True
                                    intro_decider_meta["n_low"] = new_low_n
                                    intro_decider_meta["judge"] = j_14
                    except Exception:
                        pass
                # Only trigger 8B repair when genuinely needed (avoids over-editing clean SAFE outputs with n_low==1 & core>=3.9)
                need_repair = bool(
                    old_low_list
                    and (old_low_n >= 2 or old_core is None or old_core < 3.9 or old_mean < 0.78)
                )
                if need_repair and not intro_decider_meta["cascaded"]:
                    flagged_txt = "\n".join(
                        f"- CÂU: {x['sentence']} (p={x['p_true']})\n  NGUỒN GỐC: {' | '.join(x.get('support') or [])[:600]}"
                        for x in old_low_list[:4]
                    )
                    rep_sys = (
                        "Bạn là biên tập viên kiểm chứng sự thật. CHỈ sửa lại (hoặc lược bỏ chi tiết sai) các câu bị đánh dấu "
                        "cho trung thực tuyệt đối với NGUỒN GỐC (số liệu, tỷ lệ, tên riêng, vai trò tác giả). "
                        "Giữ nguyên 2 dòng `**Dành cho ai:**` và `**Không dành cho ai:**`, không tiết lộ kết cục. "
                        "CHỈ trả về bài giới thiệu đã hiệu đính."
                    )
                    rep_usr = f"[BÀI GIỚI THIỆU]\n{summary}\n\n[CÂU CẦN SỬA & NGUỒN GỐC]\n{flagged_txt}"
                    try:
                        rep_out = self.client.generate_structured(
                            rep_sys,
                            rep_usr,
                            max_tokens=1024,
                            temperature=0.0,
                            neutral_framing=False,
                            stage="mode1_decider_repair",
                            call_logs=call_logs,
                        )
                        cand_rep = trim_to_complete_sentence(
                            strip_leaked_cjk(_strip_intro_boilerplate(strip_artifacts((rep_out.get("text") or "").strip())), sliced_text)
                        )
                        if cand_rep and len(cand_rep.split()) >= max(70, int(0.75 * len(summary.split()))):
                            sp_bad_rep = bool(needs_spoiler_guard and ending_txt_cached and _detect_ending_phrase_overlap(cand_rep, ending_txt_cached))
                            d_rep = self.decider.faithful_check_scoped(
                                _strip_audience_lines(cand_rep) or cand_rep,
                                default_source=sliced_text,
                                threshold=self.config.decider_faithful_threshold,
                                k=support_k,
                                max_sentences=20,
                            )
                            if (not sp_bad_rep) and d_rep is not None and len(d_rep.get("low") or []) < old_low_n:
                                summary, has_for, has_not_for = self._ensure_audience_lines(cand_rep, meta, sliced_text, call_logs)
                                intro_decider_meta["revised"] = True
                                intro_decider_meta["n_low"] = len(d_rep.get("low") or [])
                    except Exception:
                        pass

        route = "fiction_data_diet" if meta.genre == "fiction" else "nonfiction_toc_lead"
        return ModeResult(
            mode="intro",
            summary=summary,
            status_code="OK" if summary else "EMPTY_SUMMARY",
            book_id=meta.book_id,
            book_sha256=meta.content_sha256,
            genre=meta.genre,
            route=route,
            index_cache_hit=index_cache_hit,
            l1_cache_hit=bool(l1_cache),
            target_words=target_words,
            verification={
                "passed": ver.passed and not withheld_hits,
                "failed_checks": list(ver.failed_checks) + (["withheld_chapter_leak"] if withheld_hits else []),
                "details": {**ver.details, "withheld_chapter_hits": withheld_hits, "audit_note": audit_note},
            },
            call_logs=call_logs,
            latency_s=round(time.perf_counter() - t0, 3),
            metadata={
                "allowed_chapter_ids": allowed_ids,
                "withheld_chapter_ids": withheld_ids,
                "has_audience_for": has_for,
                "has_audience_not_for": has_not_for,
                "spoiler_rewritten": spoiler_rewritten,
                "audit_inconclusive": audit_inconclusive,
                "spoiler_audit_after_rewrite": spoiler_audit_after_rewrite,
                "ending_overlap_hits": ending_overlap_hits,
                "n_llm_calls": len(call_logs),
                **({"decider": intro_decider_meta} if intro_decider_meta is not None else {}),
            },
        )
