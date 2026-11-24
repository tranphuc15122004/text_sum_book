#!/usr/bin/env python3
"""Build a compact, clean, multi-format sample dataset in data/sample/.

Covers all 3 product categories (political, general_fiction, math_technical) across
2 length tiers (medium quick-test & book-scale 200-350 pages), plus a compact
scanned image-only PDF for OCR testing. Each sample includes source.pdf, clean.txt,
and clean.md.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import requests
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT_DIR / "data" / "sample"
RAW_DIR = Path("/tmp/textsum_raw")

GUTENBERG_SOURCES = {
    "manifesto": "https://gutenberg.pglaf.org/cache/epub/61/pg61.txt",
    "mill_rep_gov": "https://gutenberg.pglaf.org/cache/epub/5669/pg5669.txt",
    "jekyll_hyde": "https://gutenberg.pglaf.org/cache/epub/43/pg43.txt",
    "treasure_island": "https://gutenberg.pglaf.org/cache/epub/120/pg120.txt",
}

ARXIV_SOURCES = {
    "1802.01528v3": {
        "pdf": "https://arxiv.org/pdf/1802.01528v3",
        "src": "https://arxiv.org/e-print/1802.01528v3",
    },
    "2611.01355v1": {
        "pdf": "https://arxiv.org/pdf/2611.01355v1",
        "src": "https://arxiv.org/e-print/2611.01355v1",
    },
}


def ensure_raw_downloads() -> None:
    """Download raw source files to RAW_DIR if not already cached."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in GUTENBERG_SOURCES.items():
        dest = RAW_DIR / f"{name}.txt"
        if not dest.exists():
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            dest.write_text(resp.content.decode("utf-8-sig"), encoding="utf-8")

    for aid, urls in ARXIV_SOURCES.items():
        pdf_dest = RAW_DIR / f"{aid}.pdf"
        src_dest = RAW_DIR / f"{aid}_src"
        if not pdf_dest.exists():
            resp = requests.get(urls["pdf"], timeout=60)
            resp.raise_for_status()
            pdf_dest.write_bytes(resp.content)
        if not src_dest.exists():
            resp = requests.get(urls["src"], timeout=60)
            resp.raise_for_status()
            src_dest.write_bytes(resp.content)


def extract_gutenberg_body(raw_text: str) -> str:
    """Strip Gutenberg header and license footer."""
    text = raw_text.replace("\r\n", "\n")
    start_idx = text.find("*** START OF THE PROJECT GUTENBERG")
    if start_idx != -1:
        text = text[text.find("\n", start_idx) + 1 :]
    end_idx = text.find("*** END OF THE PROJECT GUTENBERG")
    if end_idx != -1:
        text = text[:end_idx]
    return text.strip()


def unwrap_paragraphs(lines: list[str]) -> list[str]:
    """Join hard-wrapped lines into clean paragraphs separated by blank lines."""
    blocks: list[str] = []
    buf: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if buf:
                blocks.append(" ".join(buf))
                buf = []
        else:
            # Preserve markdown headings as standalone blocks
            if stripped.startswith("#"):
                if buf:
                    blocks.append(" ".join(buf))
                    buf = []
                blocks.append(stripped)
            else:
                buf.append(stripped)
    if buf:
        blocks.append(" ".join(buf))
    return blocks


def normalize_gutenberg_italics(text: str) -> str:
    """Convert _word_ Gutenberg emphasis to clean *word* Markdown."""
    return re.sub(r"(?<!\w)_([^_\n]+?)_(?!\w)", r"*\1*", text)


def md_to_clean_txt(md_text: str) -> str:
    """Produce clean plain text corresponding 1-to-1 with clean Markdown."""
    lines = []
    for line in md_text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            title = re.sub(r"^#+\s*", "", s)
            lines.append(title)
            continue
        # Remove inline emphasis markers while keeping text intact
        s = re.sub(r"\*\*([^*]+)\*\*", r"\1", s)
        s = re.sub(r"\*([^*]+)\*", r"\1", s)
        lines.append(s)
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text


def clean_manifesto() -> tuple[str, int]:
    """Parse The Communist Manifesto into clean Markdown."""
    body = extract_gutenberg_body((RAW_DIR / "manifesto.txt").read_text(encoding="utf-8"))
    start = body.find("A spectre is haunting Europe")
    body = body[start:]
    lines = body.splitlines()

    out_lines: list[str] = [
        "# The Communist Manifesto",
        "",
        "*By Karl Marx and Friedrich Engels*",
        "",
        "## Introduction",
        "",
    ]
    i = 0
    sections = 1
    while i < len(lines):
        s = lines[i].strip()
        if re.match(r"^(I|II|III|IV)\.$", s) and i + 1 < len(lines):
            roman = s[:-1]
            title_parts = [lines[i + 1].strip()]
            j = i + 2
            while j < len(lines) and lines[j].strip():
                title_parts.append(lines[j].strip())
                j += 1
            title = " ".join(title_parts).title()
            out_lines.extend(["", f"## {roman}. {title}", ""])
            sections += 1
            i = j
            continue
        out_lines.append(lines[i])
        i += 1

    blocks = unwrap_paragraphs(out_lines)
    md = normalize_gutenberg_italics("\n\n".join(blocks)) + "\n"
    return md, sections


def clean_mill_rep_gov() -> tuple[str, int]:
    """Parse Considerations on Representative Government into clean Markdown."""
    body = extract_gutenberg_body((RAW_DIR / "mill_rep_gov.txt").read_text(encoding="utf-8"))
    pref_start = body.find("Preface\n")
    pref_end = body.find("LIST OF CONTENTS")
    chap_start = body.find("Chapter I--")

    preface_lines = body[pref_start:pref_end].splitlines()
    chap_lines = body[chap_start:].splitlines()

    out_lines: list[str] = [
        "# Considerations on Representative Government",
        "",
        "*By John Stuart Mill*",
        "",
        "## Preface",
        "",
    ]
    out_lines.extend(preface_lines[1:])
    out_lines.append("")

    chapters = 0
    for line in chap_lines:
        s = line.strip()
        m = re.match(r"^(Chapter\s+[IVXLC]+)--(.+)$", s)
        if m:
            chapters += 1
            out_lines.extend(["", f"## {m.group(1)}: {m.group(2).strip()}", ""])
        else:
            out_lines.append(line)

    blocks = unwrap_paragraphs(out_lines)
    md = normalize_gutenberg_italics("\n\n".join(blocks)) + "\n"
    return md, chapters


def clean_jekyll_hyde() -> tuple[str, int]:
    """Parse Dr. Jekyll and Mr. Hyde into clean Markdown."""
    body = extract_gutenberg_body((RAW_DIR / "jekyll_hyde.txt").read_text(encoding="utf-8"))
    # Skip Contents section (first occurrence) and jump to first chapter in the story body
    toc_hit = body.find("STORY OF THE DOOR")
    first_chap = body.find("STORY OF THE DOOR", toc_hit + 20)
    if first_chap == -1:
        raise ValueError("Could not locate body chapter 'STORY OF THE DOOR' in jekyll_hyde.txt")
    story_lines = body[first_chap:].splitlines()

    chapter_titles = {
        "STORY OF THE DOOR",
        "SEARCH FOR MR. HYDE",
        "DR. JEKYLL WAS QUITE AT EASE",
        "THE CAREW MURDER CASE",
        "INCIDENT OF THE LETTER",
        "INCIDENT OF DR. LANYON",
        "INCIDENT AT THE WINDOW",
        "THE LAST NIGHT",
        "DR. LANYON’S NARRATIVE",
        "HENRY JEKYLL’S FULL STATEMENT OF THE CASE",
    }

    out_lines: list[str] = [
        "# The Strange Case of Dr. Jekyll and Mr. Hyde",
        "",
        "*By Robert Louis Stevenson*",
        "",
    ]
    chapters = 0
    for line in story_lines:
        s = line.strip()
        if s in chapter_titles:
            chapters += 1
            out_lines.extend(["", f"## Chapter {chapters}: {s.title()}", ""])
        else:
            out_lines.append(line)

    blocks = unwrap_paragraphs(out_lines)
    md = normalize_gutenberg_italics("\n\n".join(blocks)) + "\n"
    return md, chapters


def clean_treasure_island() -> tuple[str, int]:
    """Parse Treasure Island into clean Markdown preserving Parts and Chapters."""
    body = extract_gutenberg_body((RAW_DIR / "treasure_island.txt").read_text(encoding="utf-8"))
    start = body.find("PART ONE--The Old Buccaneer")
    story_lines = body[start:].splitlines()

    out_lines: list[str] = [
        "# Treasure Island",
        "",
        "*By Robert Louis Stevenson*",
        "",
    ]
    chapters = 0
    i = 0
    while i < len(story_lines):
        s = story_lines[i].strip()
        m_part = re.match(r"^(PART\s+[A-Z]+)--(.+)$", s)
        if m_part:
            out_lines.extend(["", f"## {m_part.group(1).title()}: {m_part.group(2).strip()}", ""])
            i += 1
            continue
        if re.match(r"^[IVXLC]+$", s) and i + 1 < len(story_lines) and story_lines[i + 1].strip():
            # Next non-empty line is the chapter subtitle
            subtitle = story_lines[i + 1].strip()
            chapters += 1
            out_lines.extend(["", f"### Chapter {s}: {subtitle}", ""])
            i += 2
            continue
        out_lines.append(story_lines[i])
        i += 1

    blocks = unwrap_paragraphs(out_lines)
    md = normalize_gutenberg_italics("\n\n".join(blocks)) + "\n"
    return md, chapters


def build_pdf_from_md(
    md_path: Path,
    pdf_path: Path,
    title: str,
    author: str,
    fontsize: str = "11pt",
    margin: str = "0.75in",
    linestretch: str = "1.15",
) -> None:
    """Compile a clean book-styled PDF using pandoc + pdflatex."""
    header_tex = RAW_DIR / "book_header.tex"
    header_tex.write_text(
        r"""\usepackage{fancyhdr}
\DeclareUnicodeCharacter{2032}{'}
\DeclareUnicodeCharacter{2033}{''}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[LE,RO]{\thepage}
\fancyhead[RE,LO]{\nouppercase{\leftmark}}
\renewcommand{\headrulewidth}{0.4pt}
""",
        encoding="utf-8",
    )
    cmd = [
        "pandoc",
        str(md_path),
        "-f",
        "markdown",
        "-o",
        str(pdf_path),
        "--pdf-engine=pdflatex",
        "-H",
        str(header_tex),
        "-V",
        f"geometry:paperwidth=6in,paperheight=9in,margin={margin}",
        "-V",
        f"fontsize={fontsize}",
        "-V",
        f"linestretch={linestretch}",
        "-V",
        f"title={title}",
        "-V",
        f"author={author}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"pandoc PDF build failed for {md_path}: {res.stderr}")


def normalize_pandoc_math_md(md_text: str) -> str:
    """Normalize pandoc markdown output into clean GFM-friendly Markdown with $ / $$ math."""
    # Convert \( ... \) -> $ ... $ and \[ ... \] -> $$ ... $$
    md_text = re.sub(r"\\\((.+?)\\\)", r"$\1$", md_text, flags=re.S)
    md_text = re.sub(r"\\\[(.+?)\\\]", lambda m: f"\n\n$$\n{m.group(1).strip()}\n$$\n\n", md_text, flags=re.S)
    # Remove image references to external local pngs not bundled in clean.md
    md_text = re.sub(r"!\[[^\]]*\]\([^)]+\)\n*", "", md_text)
    # Remove trailing backslash line-breaks left by pandoc
    md_text = re.sub(r"\\\n", "\n", md_text)
    md_text = re.sub(r"\n{3,}", "\n\n", md_text).strip() + "\n"
    return md_text


def pandoc_md_to_plain_txt(md_path: Path) -> str:
    """Convert Markdown to clean plain text via pandoc."""
    res = subprocess.run(
        ["pandoc", str(md_path), "-f", "markdown", "-t", "plain", "--wrap=none"],
        capture_output=True,
        text=True,
        check=True,
    )
    txt = re.sub(r"\n{3,}", "\n\n", res.stdout).strip() + "\n"
    return txt


def prepare_math_1802(out_dir: Path) -> int:
    """Prepare medium_matrix_calculus from arXiv 1802.01528v3."""
    out_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = RAW_DIR / "src_1802"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(RAW_DIR / "1802.01528v3_src", "r:gz") as tf:
        tf.extractall(extract_dir, filter="data")

    tex = (extract_dir / "matrix-calculus.tex").read_text(encoding="utf-8").replace("\r\n", "\n")
    # Flatten two nested visual tabular diagrams so pandoc parses them cleanly into tables
    tex = re.sub(
        r"\\begin\{center\}\s*\\begin\{tabular\}\{c\|ccl\}.*?\\end\{tabular\}\s*\\end\{center\}",
        r"""\\begin{tabular}{l|cc}
 & scalar $x$ & vector $\\mathbf{x}$ \\\\
\\hline
scalar $f$ & $\\frac{\\partial f}{\\partial x}$ & $\\frac{\\partial f}{\\partial \\mathbf{x}}$ \\\\
vector $\\mathbf{f}$ & $\\frac{\\partial \\mathbf{f}}{\\partial x}$ & $\\frac{\\partial \\mathbf{f}}{\\partial \\mathbf{x}}$ \\\\
\\end{tabular}""",
        tex,
        flags=re.S,
    )
    tex = re.sub(
        r"\\begin\{center\}\s*\\begin\{tabular\}\[t\]\{c\|cccc\}.*?\\end\{tabular\}\s*\\end\{center\}",
        r"""\\begin{tabular}{l|ccc}
 & scalar $x$ (via scalar $u$) & scalar $x$ (via vector $\\mathbf{u}$) & vector $\\mathbf{x}$ (via vector $\\mathbf{u}$) \\\\
\\hline
scalar $f$ & $\\frac{\\partial f}{\\partial u} \\frac{\\partial u}{\\partial x}$ & $\\frac{\\partial f}{\\partial \\mathbf{u}} \\frac{\\partial \\mathbf{u}}{\\partial x}$ & $\\frac{\\partial f}{\\partial \\mathbf{u}} \\frac{\\partial \\mathbf{u}}{\\partial \\mathbf{x}}$ \\\\
vector $\\mathbf{f}$ & $\\frac{\\partial \\mathbf{f}}{\\partial u} \\frac{\\partial u}{\\partial x}$ & $\\frac{\\partial \\mathbf{f}}{\\partial \\mathbf{u}} \\frac{\\partial \\mathbf{u}}{\\partial x}$ & $\\frac{\\partial \\mathbf{f}}{\\partial \\mathbf{u}} \\frac{\\partial \\mathbf{u}}{\\partial \\mathbf{x}}$ \\\\
\\end{tabular}""",
        tex,
        flags=re.S,
    )
    fixed_tex = RAW_DIR / "1802_fixed.tex"
    fixed_tex.write_text(tex, encoding="utf-8")

    raw_md = RAW_DIR / "1802_clean.md"
    subprocess.run(
        [
            "pandoc",
            str(fixed_tex),
            "-f",
            "latex",
            "-t",
            "markdown-raw_html-native_divs-native_spans-header_attributes+pipe_tables+tex_math_dollars",
            "--atx-headers",
            "--wrap=none",
            "-o",
            str(raw_md),
        ],
        check=True,
    )
    md_text = "# The Matrix Calculus You Need For Deep Learning\n\n*By Terence Parr and Jeremy Howard*\n\n" + normalize_pandoc_math_md(
        raw_md.read_text(encoding="utf-8")
    )
    md_path = out_dir / "clean.md"
    md_path.write_text(md_text, encoding="utf-8")
    (out_dir / "clean.txt").write_text(pandoc_md_to_plain_txt(md_path), encoding="utf-8")
    shutil.copy2(RAW_DIR / "1802.01528v3.pdf", out_dir / "source.pdf")

    sections = len(re.findall(r"^##?\s+", md_text, flags=re.M)) - 1
    return sections


def prepare_math_2611(out_dir: Path) -> int:
    """Prepare book_financial_derivatives from arXiv 2611.01355v1."""
    out_dir.mkdir(parents=True, exist_ok=True)
    extract_dir = RAW_DIR / "src_2611"
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(RAW_DIR / "2611.01355v1_src", "r:gz") as tf:
        tf.extractall(extract_dir, filter="data")

    tex_path = extract_dir / "Lecture-Notes-CFRM-504-3.58.tex"
    raw_md = RAW_DIR / "2611_clean.md"
    subprocess.run(
        [
            "pandoc",
            str(tex_path),
            "-f",
            "latex",
            "-t",
            "markdown-raw_html-native_divs-native_spans-header_attributes+pipe_tables+tex_math_dollars",
            "--atx-headers",
            "--wrap=none",
            "-o",
            str(raw_md),
        ],
        check=True,
    )
    md_text = "# An Introduction to Financial Derivatives: Open Lecture Notes\n\n*By Matthew Lorig*\n\n" + normalize_pandoc_math_md(
        raw_md.read_text(encoding="utf-8")
    )
    md_path = out_dir / "clean.md"
    md_path.write_text(md_text, encoding="utf-8")
    (out_dir / "clean.txt").write_text(pandoc_md_to_plain_txt(md_path), encoding="utf-8")
    shutil.copy2(RAW_DIR / "2611.01355v1.pdf", out_dir / "source.pdf")

    chapters = len(re.findall(r"^#\s+", md_text, flags=re.M)) - 1
    return chapters


def prepare_scanned_ocr_test(math_med_dir: Path, out_dir: Path) -> int:
    """Create an 8-page rasterized image-only PDF from 1802.01528v3 for OCR testing."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        subprocess.run(
            [
                "pdftoppm",
                "-png",
                "-gray",
                "-r",
                "130",
                "-f",
                "1",
                "-l",
                "8",
                str(math_med_dir / "source.pdf"),
                str(tmp / "page"),
            ],
            check=True,
        )
        imgs = [Image.open(p).convert("L") for p in sorted(tmp.glob("page-*.png"))]
        imgs[0].save(out_dir / "source.pdf", save_all=True, append_images=imgs[1:], resolution=130.0)

    # Extract corresponding opening pages (1-8, ending right after the identity matrix equation)
    full_md = (math_med_dir / "clean.md").read_text(encoding="utf-8")
    anchor = full_md.find("identity matrix with ones down the diagonal")
    if anchor == -1:
        raise ValueError("Could not find page-8 cutoff marker in 1802 clean.md")
    end_eq = full_md.find("\\end{aligned}$$", anchor)
    if end_eq == -1:
        raise ValueError("Could not find end of equation block at page-8 cutoff")
    excerpt_md = full_md[: end_eq + len("\\end{aligned}$$")].strip() + "\n"
    md_path = out_dir / "clean.md"
    md_path.write_text(excerpt_md, encoding="utf-8")
    (out_dir / "clean.txt").write_text(pandoc_md_to_plain_txt(md_path), encoding="utf-8")
    return len(imgs)


def inspect_pdf(pdf_path: Path) -> dict:
    """Return page count, file size, and whether text layer exists."""
    info = subprocess.run(["pdfinfo", str(pdf_path)], capture_output=True, text=True, check=True).stdout
    m = re.search(r"Pages:\s+(\d+)", info)
    pages = int(m.group(1)) if m else 0
    txt = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True, check=True).stdout
    return {
        "pdf_pages": pages,
        "pdf_size_kb": round(pdf_path.stat().st_size / 1024, 1),
        "has_text_layer": len(txt.strip()) > 50,
    }


def main() -> None:
    ensure_raw_downloads()
    if SAMPLE_DIR.exists():
        shutil.rmtree(SAMPLE_DIR)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    manifest: list[dict] = []

    gutenberg_specs = [
        {
            "id": "political_medium_manifesto",
            "rel_dir": "political/medium_communist_manifesto",
            "category": "political",
            "tier": "medium",
            "title": "The Communist Manifesto",
            "author": "Karl Marx and Friedrich Engels",
            "source_url": GUTENBERG_SOURCES["manifesto"],
            "license": "Public Domain (Project Gutenberg #61)",
            "builder": clean_manifesto,
            "fontsize": "11pt",
        },
        {
            "id": "political_book_representative_gov",
            "rel_dir": "political/book_representative_government",
            "category": "political",
            "tier": "book_scale",
            "title": "Considerations on Representative Government",
            "author": "John Stuart Mill",
            "source_url": GUTENBERG_SOURCES["mill_rep_gov"],
            "license": "Public Domain (Project Gutenberg #5669)",
            "builder": clean_mill_rep_gov,
            "fontsize": "11pt",
        },
        {
            "id": "fiction_medium_jekyll_hyde",
            "rel_dir": "general_fiction/medium_jekyll_and_hyde",
            "category": "general_fiction",
            "tier": "medium",
            "title": "The Strange Case of Dr. Jekyll and Mr. Hyde",
            "author": "Robert Louis Stevenson",
            "source_url": GUTENBERG_SOURCES["jekyll_hyde"],
            "license": "Public Domain (Project Gutenberg #43)",
            "builder": clean_jekyll_hyde,
            "fontsize": "11pt",
        },
        {
            "id": "fiction_book_treasure_island",
            "rel_dir": "general_fiction/book_treasure_island",
            "category": "general_fiction",
            "tier": "book_scale",
            "title": "Treasure Island",
            "author": "Robert Louis Stevenson",
            "source_url": GUTENBERG_SOURCES["treasure_island"],
            "license": "Public Domain (Project Gutenberg #120)",
            "builder": clean_treasure_island,
            "fontsize": "12pt",
            "margin": "0.85in",
            "linestretch": "1.2",
        },
    ]

    for spec in gutenberg_specs:
        out_dir = SAMPLE_DIR / spec["rel_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        md_text, chapters = spec["builder"]()
        md_path = out_dir / "clean.md"
        txt_path = out_dir / "clean.txt"
        pdf_path = out_dir / "source.pdf"

        md_path.write_text(md_text, encoding="utf-8")
        txt_text = md_to_clean_txt(md_text)
        txt_path.write_text(txt_text, encoding="utf-8")
        build_pdf_from_md(
            md_path,
            pdf_path,
            spec["title"],
            spec["author"],
            spec["fontsize"],
            spec.get("margin", "0.75in"),
            spec.get("linestretch", "1.15"),
        )

        pdf_meta = inspect_pdf(pdf_path)
        manifest.append(
            {
                "id": spec["id"],
                "category": spec["category"],
                "tier": spec["tier"],
                "path": spec["rel_dir"],
                "title": spec["title"],
                "author": spec["author"],
                "chapters_or_sections": chapters,
                "txt_words": len(txt_text.split()),
                "md_words": len(md_text.split()),
                **pdf_meta,
                "source_url": spec["source_url"],
                "license": spec["license"],
            }
        )

    # Math / Technical samples
    math_med_dir = SAMPLE_DIR / "math_technical/medium_matrix_calculus"
    med_sections = prepare_math_1802(math_med_dir)
    manifest.append(
        {
            "id": "math_medium_matrix_calculus",
            "category": "math_technical",
            "tier": "medium",
            "path": "math_technical/medium_matrix_calculus",
            "title": "The Matrix Calculus You Need For Deep Learning",
            "author": "Terence Parr and Jeremy Howard",
            "chapters_or_sections": med_sections,
            "txt_words": len((math_med_dir / "clean.txt").read_text(encoding="utf-8").split()),
            "md_words": len((math_med_dir / "clean.md").read_text(encoding="utf-8").split()),
            **inspect_pdf(math_med_dir / "source.pdf"),
            "source_url": "https://arxiv.org/abs/1802.01528v3",
            "license": "arXiv Open Access",
        }
    )

    math_book_dir = SAMPLE_DIR / "math_technical/book_financial_derivatives"
    book_chapters = prepare_math_2611(math_book_dir)
    manifest.append(
        {
            "id": "math_book_financial_derivatives",
            "category": "math_technical",
            "tier": "book_scale",
            "path": "math_technical/book_financial_derivatives",
            "title": "An Introduction to Financial Derivatives: Open Lecture Notes",
            "author": "Matthew Lorig",
            "chapters_or_sections": book_chapters,
            "txt_words": len((math_book_dir / "clean.txt").read_text(encoding="utf-8").split()),
            "md_words": len((math_book_dir / "clean.md").read_text(encoding="utf-8").split()),
            **inspect_pdf(math_book_dir / "source.pdf"),
            "source_url": "https://arxiv.org/abs/2611.01355v1",
            "license": "CC BY-SA 4.0",
        }
    )

    # Compact Scanned PDF OCR Test sample
    ocr_dir = SAMPLE_DIR / "ocr_test/scanned_math_excerpt"
    prepare_scanned_ocr_test(math_med_dir, ocr_dir)
    manifest.append(
        {
            "id": "ocr_test_scanned_math_excerpt",
            "category": "math_technical",
            "tier": "ocr_smoke",
            "path": "ocr_test/scanned_math_excerpt",
            "title": "The Matrix Calculus You Need For Deep Learning (Pages 1-8 Scanned)",
            "author": "Terence Parr and Jeremy Howard",
            "chapters_or_sections": 3,
            "txt_words": len((ocr_dir / "clean.txt").read_text(encoding="utf-8").split()),
            "md_words": len((ocr_dir / "clean.md").read_text(encoding="utf-8").split()),
            **inspect_pdf(ocr_dir / "source.pdf"),
            "source_url": "Derived from arXiv:1802.01528v3 (130 DPI grayscale rasterized PDF)",
            "license": "arXiv Open Access",
        }
    )

    (SAMPLE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Build human-readable README
    total_kb = sum(f.stat().st_size for f in SAMPLE_DIR.rglob("*") if f.is_file()) / 1024
    rows = [
        "| ID | Category | Tier | Pages | PDF (KB) | Text Layer | Words (TXT) | Sections/Chapters |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for item in manifest:
        rows.append(
            f"| `{item['id']}` | `{item['category']}` | `{item['tier']}` | {item['pdf_pages']} | {item['pdf_size_kb']} | {item['has_text_layer']} | {item['txt_words']:,} | {item['chapters_or_sections']} |"
        )

    readme = (
        "# Sample Dataset (`data/sample`)\n\n"
        f"Compact multi-format benchmark dataset covering 3 target book categories across quick-test (`medium`) and target book scale (`book_scale`, 200–350 pages), plus a lightweight scanned image-only PDF for OCR verification.\n\n"
        f"- **Total samples:** {len(manifest)}\n"
        f"- **Total disk footprint:** {total_kb / 1024:.2f} MB\n"
        "- **Formats per sample:** `source.pdf`, `clean.txt`, `clean.md`\n\n"
        "## Inventory\n\n"
        + "\n".join(rows)
        + "\n"
    )
    (SAMPLE_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Total size: {total_kb / 1024:.2f} MB")


if __name__ == "__main__":
    main()
