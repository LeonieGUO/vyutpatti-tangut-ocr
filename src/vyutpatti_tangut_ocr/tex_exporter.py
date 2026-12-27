#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.2 — Layout-Preserving Standalone XeLaTeX (`.tex`) Exporter (`tex_exporter.py`).

Generates directly compilable XeLaTeX documents (`xelatex out.tex`) with automatic
multi-script font switching (`{\\tangutfont ...}` for Unicode Tangut, `xeCJK` for Han,
and `Charis SIL` / `Gentium Plus` fallbacks for Gong/Sofronov IPA & Sanskrit IAST).

Supported conversion paths:
  1. `export_page_results_to_tex(pages, layout_mode="flow" | "absolute")`:
     - Pure-CPU `vyutpatti-ocr --mode page` output (horizontal scholarly prose, centered
       headings, paragraph breaks, two-column pages, vertical R->L woodblock pages, or
       1:1 TikZ absolute bounding-box coordinate overlay).
  2. `markdown_to_tex(markdown_text, layout="auto" | "monograph" | "dictionary" | "vertical" | ...)`:
     - Whole-page `Vyutpatti-Tangut-DocVLM-7B-v3` Markdown + Leipzig ```` ```gloss ```` output
       converted into structured XeLaTeX with `expex`/`gb4e`, `booktabs`, `multicol`, and
       R->L vertical woodblock tables.
  3. `wrap_standalone_tex(body, config=TeXConfig(...))`:
     - Wraps any LaTeX fragment (including `vyutpatti-table-ocr` `expex`/`gb4e` exports)
       into a complete, portable, directly compilable XeLaTeX document.
"""
from __future__ import annotations

import argparse
import re
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_LATEX_SPECIALS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}

DEFAULT_TANGUT_FONTS = (
    "BabelStone Tangut Wenhai",
    "Noto Serif Tangut",
    "Tangut N4694",
    "Tangut Yinchuan",
)
DEFAULT_CJK_FONTS = (
    "Noto Serif CJK SC",
    "Songti SC",
    "Source Han Serif SC",
    "FandolSong",
    "PingFang SC",
)
DEFAULT_MAIN_FONTS = (
    "Charis SIL",
    "Gentium Plus",
    "Doulos SIL",
    "Linux Libertine O",
    "DejaVu Serif",
)


@dataclass
class TeXConfig:
    """Configuration for standalone XeLaTeX document generation."""

    title: str = ""
    author: str = ""
    tangut_font: str = "BabelStone Tangut Wenhai"
    cjk_font: str = "Noto Serif CJK SC"
    main_font: str = "Charis SIL"
    gloss_pkg: str = "expex"  # "expex" or "gb4e"
    include_tikz: bool = False
    include_multicol: bool = True
    include_booktabs: bool = True
    paper: str = "a4paper"
    margin: str = "2.2cm"
    font_size: str = "11pt"
    wrap_tangut: bool = True


def is_tangut_char(ch: str) -> bool:
    """Return True if `ch` is in Unicode Tangut, Components, or Tangut Supplement blocks."""
    if not ch:
        return False
    cp = ord(ch)
    return (0x17000 <= cp <= 0x187FF) or (0x18800 <= cp <= 0x18AFF) or (0x18D00 <= cp <= 0x18D7F)


def escape_latex_text(text: str) -> str:
    """Escape LaTeX special characters while preserving Unicode Tangut, IPA, CJK, and `□`."""
    if not text:
        return ""
    return "".join(_LATEX_SPECIALS.get(ch, ch) for ch in text)


def format_plain_to_latex(text: str, *, wrap_tangut: bool = True) -> str:
    """
    Escape plain text for XeLaTeX and automatically wrap contiguous Unicode Tangut runs
    in `{\\tangutfont ...}` so mixed Tangut/Han/IPA/IAST text compiles without tofu boxes.
    """
    if not text:
        return ""
    if not wrap_tangut:
        return escape_latex_text(text)

    out: List[str] = []
    buf: List[str] = []
    in_tangut = False

    def _flush() -> None:
        if not buf:
            return
        chunk = "".join(buf)
        if in_tangut:
            out.append(r"{\tangutfont " + chunk + "}")
        else:
            out.append(escape_latex_text(chunk))
        buf.clear()

    for ch in text:
        t = is_tangut_char(ch)
        if buf and t != in_tangut:
            _flush()
        in_tangut = t
        buf.append(ch)
    _flush()
    return "".join(out)


def tag_tangut_in_latex_fragment(latex_text: str) -> str:
    """
    Wrap bare Unicode Tangut runs inside an already-escaped LaTeX fragment (such as
    `export_latex_expex` output) with `{\\tangutfont ...}` without disturbing existing
    `{\\tangutfont ...}` wrappers or LaTeX commands.
    """
    if not latex_text:
        return ""
    # Skip runs already prefixed with `\tangutfont `
    pattern = re.compile(r"([\U00017000-\U000187FF\U00018800-\U00018AFF\U00018D00-\U00018D7F]+)")
    parts: List[str] = []
    last = 0
    for m in pattern.finditer(latex_text):
        start, end = m.span()
        prefix = latex_text[max(0, start - 16) : start]
        parts.append(latex_text[last:start])
        if r"\tangutfont" in prefix:
            parts.append(m.group(1))
        else:
            parts.append(r"{\tangutfont " + m.group(1) + "}")
        last = end
    parts.append(latex_text[last:])
    return "".join(parts)


_INLINE_MD_RE = re.compile(
    r"(`[^`]+`|\*\*[^*\n]+?\*\*|\*[^*\n]+?\*)"
)


def format_markdown_inline_to_latex(text: str, *, wrap_tangut: bool = True) -> str:
    """Convert inline Markdown (`**bold**`, `*italic*`, `` `code` ``) + multi-script runs to XeLaTeX."""
    if not text:
        return ""
    out: List[str] = []
    last = 0
    for m in _INLINE_MD_RE.finditer(text):
        if m.start() > last:
            out.append(format_plain_to_latex(text[last : m.start()], wrap_tangut=wrap_tangut))
        tok = m.group(1)
        if tok.startswith("`") and tok.endswith("`"):
            out.append(r"\texttt{" + format_plain_to_latex(tok[1:-1], wrap_tangut=wrap_tangut) + "}")
        elif tok.startswith("**") and tok.endswith("**"):
            out.append(r"\textbf{" + format_plain_to_latex(tok[2:-2], wrap_tangut=wrap_tangut) + "}")
        elif tok.startswith("*") and tok.endswith("*"):
            out.append(r"\textit{" + format_plain_to_latex(tok[1:-1], wrap_tangut=wrap_tangut) + "}")
        else:
            out.append(format_plain_to_latex(tok, wrap_tangut=wrap_tangut))
        last = m.end()
    if last < len(text):
        out.append(format_plain_to_latex(text[last:], wrap_tangut=wrap_tangut))
    return "".join(out)


def _font_fallback_chain(primary: str, defaults: Sequence[str], setter_tpl: str, empty_fallback: str = "") -> str:
    """Generate nested `\\IfFontExistsTF{...}{...}{...}` so generated `.tex` compiles across OSes."""
    ordered: List[str] = []
    for name in [primary, *defaults]:
        clean = (name or "").strip()
        if clean and clean not in ordered:
            ordered.append(clean)

    def _build(idx: int) -> str:
        if idx >= len(ordered):
            return empty_fallback
        font_name = ordered[idx]
        cmd = setter_tpl.format(font=font_name)
        nxt = _build(idx + 1)
        if nxt:
            return f"\\IfFontExistsTF{{{font_name}}}{{{cmd}}}{{%\n  {nxt}\n}}"
        return f"\\IfFontExistsTF{{{font_name}}}{{{cmd}}}{{}}"

    return _build(0)


def build_xelatex_preamble(config: Optional[TeXConfig] = None) -> str:
    """Build a portable, multi-script XeLaTeX preamble with Tangut/CJK/IPA font fallbacks."""
    cfg = config or TeXConfig()
    gloss_pkg = cfg.gloss_pkg if cfg.gloss_pkg in ("expex", "gb4e") else "expex"

    lines = [
        "% !TEX program = xelatex",
        "% Generated by Vyutpatti-Tangut-OCR v3.2 (Layout-Preserving XeLaTeX Exporter)",
        f"\\documentclass[{cfg.font_size},{cfg.paper}]{{article}}",
        f"\\usepackage[margin={cfg.margin}]{{geometry}}",
        "\\usepackage{fontspec}",
        "\\usepackage{xeCJK}",
        "\\usepackage{array}",
        "\\usepackage{enumitem}",
    ]
    if cfg.include_booktabs:
        lines.append("\\usepackage{booktabs}")
        lines.append("\\usepackage{longtable}")
    if cfg.include_multicol:
        lines.append("\\usepackage{multicol}")
    if cfg.include_tikz:
        lines.append("\\usepackage{tikz}")
    if gloss_pkg == "expex":
        lines.append("\\usepackage{expex}")
    else:
        lines.append("\\usepackage{gb4e}")
        lines.append("\\noautomath")

    lines.extend(
        [
            "",
            "% Main Latin / Gong IPA / Sanskrit IAST font with automatic cross-platform fallback",
            _font_fallback_chain(cfg.main_font, DEFAULT_MAIN_FONTS, r"\setmainfont{{{font}}}"),
            "% CJK font with automatic cross-platform fallback",
            _font_fallback_chain(cfg.cjk_font, DEFAULT_CJK_FONTS, r"\setCJKmainfont{{{font}}}"),
            "% Unicode Tangut font with automatic cross-platform fallback",
            _font_fallback_chain(
                cfg.tangut_font,
                DEFAULT_TANGUT_FONTS,
                r"\newfontfamily\tangutfont{{{font}}}",
                empty_fallback=r"\newcommand{\tangutfont}{}",
            ),
            "",
            "\\setlength{\\parskip}{0.45em}",
            "\\setlength{\\parindent}{0pt}",
        ]
    )

    if cfg.title:
        lines.append(f"\\title{{{format_plain_to_latex(cfg.title, wrap_tangut=cfg.wrap_tangut)}}}")
        lines.append(
            f"\\author{{{format_plain_to_latex(cfg.author, wrap_tangut=cfg.wrap_tangut)}}}"
            if cfg.author
            else "\\author{}"
        )
        lines.append("\\date{}")

    return "\n".join(lines)


def wrap_standalone_tex(body: str, *, config: Optional[TeXConfig] = None) -> str:
    """Wrap a XeLaTeX body fragment in a complete, directly compilable XeLaTeX document."""
    cfg = config or TeXConfig()
    preamble = build_xelatex_preamble(cfg)
    parts = [preamble, "", "\\begin{document}"]
    if cfg.title:
        parts.append("\\maketitle")
    parts.append(body.strip())
    parts.append("\\end{document}")
    parts.append("")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Vertical Right-to-Left Woodblock Column Renderer (Pure XeLaTeX)
# ---------------------------------------------------------------------------
def render_vertical_columns_tex(
    columns: Sequence[str],
    *,
    max_cols_per_block: int = 12,
    wrap_tangut: bool = True,
    page_comment: str = "",
) -> str:
    """
    Render vertical Tangut columns (given in classical reading order: col 1 = rightmost,
    col N = leftmost) as a visual right-to-left vertical grid in pure XeLaTeX.
    """
    clean_cols = [c.strip() for c in columns if c and c.strip()]
    if not clean_cols:
        return ""

    out: List[str] = []
    if page_comment:
        out.append(f"% {page_comment}")

    for start in range(0, len(clean_cols), max(1, int(max_cols_per_block))):
        chunk = clean_cols[start : start + max_cols_per_block]
        # Place first-read column on the RIGHTMOST edge to match physical woodblock layout
        visual_ltr = list(reversed(chunk))
        col_spec = "|".join(["c"] * len(visual_ltr))
        col_cells: List[str] = []
        for col_text in visual_ltr:
            glyph_rows = [
                format_plain_to_latex(ch, wrap_tangut=wrap_tangut)
                for ch in col_text
                if not ch.isspace()
            ]
            if not glyph_rows:
                col_cells.append("")
            else:
                inner = " \\\\\n    ".join(glyph_rows)
                col_cells.append(f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}\n    {inner}\n  \\end{{tabular}}")

        out.append(
            f"% Vertical Tangut columns {start + 1}..{start + len(chunk)} (visual right-to-left)"
        )
        out.append("\\begin{center}")
        out.append(f"\\begin{{tabular}}{{|{col_spec}|}}")
        out.append("\\hline")
        out.append(" &\n  ".join(col_cells) + " \\\\")
        out.append("\\hline")
        out.append("\\end{tabular}")
        out.append("\\end{center}")
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Pure-CPU `read_page()` Layout-Preserving Exporters (Flow & Absolute TikZ)
# ---------------------------------------------------------------------------
def _detect_two_column_partition(
    lines: Sequence[Dict],
    page_width: float,
) -> Optional[Tuple[List[Dict], List[Dict]]]:
    """Detect whether horizontal line boxes clearly form a two-column scholarly page."""
    if len(lines) < 6 or page_width <= 0:
        return None
    mid = page_width * 0.50
    left: List[Dict] = []
    right: List[Dict] = []
    spanning: List[Dict] = []
    for ln in lines:
        x0, y0, x1, y1 = ln["bbox"]
        if x1 <= mid * 1.04:
            left.append(ln)
        elif x0 >= mid * 0.96:
            right.append(ln)
        else:
            spanning.append(ln)
    if len(left) >= 3 and len(right) >= 3 and len(spanning) <= max(2, int(0.15 * len(lines))):
        left.sort(key=lambda r: r["bbox"][1])
        right.sort(key=lambda r: r["bbox"][1])
        return left, right
    return None


def _render_horizontal_stream(
    lines: Sequence[Dict],
    page_width: float,
    *,
    wrap_tangut: bool = True,
) -> str:
    valid = [ln for ln in lines if (ln.get("text") or "").strip()]
    if not valid:
        return ""

    heights = [max(1.0, float(ln["bbox"][3] - ln["bbox"][1])) for ln in valid]
    med_h = statistics.median(heights)
    gaps = [
        float(valid[i]["bbox"][1] - valid[i - 1]["bbox"][3])
        for i in range(1, len(valid))
        if valid[i]["bbox"][1] >= valid[i - 1]["bbox"][3]
    ]
    med_gap = statistics.median(gaps) if gaps else med_h * 0.45
    left_margin = min(float(ln["bbox"][0]) for ln in valid)

    blocks: List[str] = []
    cur_para: List[str] = []

    def _flush_para() -> None:
        if cur_para:
            blocks.append(" \\\\\n".join(cur_para))
            cur_para.clear()

    prev_y1: Optional[float] = None
    for ln in valid:
        x0, y0, x1, y1 = [float(v) for v in ln["bbox"]]
        h = max(1.0, y1 - y0)
        w = max(1.0, x1 - x0)
        cx = 0.5 * (x0 + x1)
        text_tex = format_plain_to_latex(ln["text"].strip(), wrap_tangut=wrap_tangut)

        is_centered = page_width > 0 and abs(cx - 0.5 * page_width) <= 0.08 * page_width and w <= 0.72 * page_width
        is_heading = is_centered and (h >= 1.22 * med_h or prev_y1 is None)

        if is_heading:
            _flush_para()
            blocks.append(f"\\subsection*{{{text_tex}}}")
            prev_y1 = y1
            continue

        new_para = False
        if prev_y1 is not None and (y0 - prev_y1) > max(med_gap * 1.55, med_h * 0.75):
            new_para = True
        if x0 - left_margin >= max(med_h * 0.9, page_width * 0.035):
            if cur_para:
                new_para = True
            text_tex = r"\hspace*{1.5em}" + text_tex

        if new_para:
            _flush_para()
        cur_para.append(text_tex)
        prev_y1 = y1

    _flush_para()
    return "\n\n".join(blocks)


def render_page_flow_tex(page: Dict, *, page_index: int = 1, wrap_tangut: bool = True) -> str:
    """Render one `VyutpattiOCREngine.read_page()` result into layout-preserving XeLaTeX flow."""
    source = page.get("source") or page.get("image") or f"Page {page_index}"
    comment = f"Page {page_index}: {source}"
    lines = page.get("lines") or []
    if not lines:
        return f"% {comment} (no text lines detected)"

    if page.get("vertical"):
        return render_vertical_columns_tex(
            [ln.get("text", "") for ln in lines],
            wrap_tangut=wrap_tangut,
            page_comment=comment,
        )

    W = float(page.get("width") or 0.0)
    two_col = _detect_two_column_partition(lines, W)
    if two_col is not None:
        left, right = two_col
        col_w = W * 0.5
        left_tex = _render_horizontal_stream(left, col_w, wrap_tangut=wrap_tangut)
        right_tex = _render_horizontal_stream(right, col_w, wrap_tangut=wrap_tangut)
        return "\n".join(
            [
                f"% {comment} (two-column layout)",
                "\\begin{multicols}{2}",
                left_tex,
                "\\columnbreak",
                right_tex,
                "\\end{multicols}",
            ]
        )

    body = _render_horizontal_stream(lines, W, wrap_tangut=wrap_tangut)
    return f"% {comment}\n{body}"


def render_page_absolute_tex(page: Dict, *, page_index: int = 1, wrap_tangut: bool = True) -> str:
    """
    Render one `read_page()` result with 1:1 absolute bounding-box coordinate positioning
    using TikZ (`remember picture, overlay`) on an A4 canvas (210mm x 297mm).
    """
    source = page.get("source") or page.get("image") or f"Page {page_index}"
    W = max(1.0, float(page.get("width") or 1000.0))
    H = max(1.0, float(page.get("height") or 1414.0))
    # Fit image aspect ratio cleanly inside A4 (210mm x 297mm) with 8mm outer margin
    avail_w_mm = 194.0
    avail_h_mm = 281.0
    scale = min(avail_w_mm / W, avail_h_mm / H)
    off_x_mm = 8.0 + 0.5 * (avail_w_mm - W * scale)
    off_y_mm = 8.0 + 0.5 * (avail_h_mm - H * scale)

    is_vert = bool(page.get("vertical"))
    nodes = [
        f"% Page {page_index}: {source} (absolute bbox overlay)",
        "\\thispagestyle{empty}",
        "\\null",
        "\\begin{tikzpicture}[remember picture, overlay]",
    ]
    for ln in page.get("lines") or []:
        txt = (ln.get("text") or "").strip()
        if not txt:
            continue
        x0, y0, x1, y1 = [float(v) for v in ln["bbox"]]
        px_mm = off_x_mm + x0 * scale
        py_mm = off_y_mm + y0 * scale
        if is_vert:
            col_w_mm = max(3.0, (x1 - x0) * scale)
            font_pt = max(6.5, min(22.0, col_w_mm * 2.2))
            glyph_rows = [
                format_plain_to_latex(ch, wrap_tangut=wrap_tangut)
                for ch in txt
                if not ch.isspace()
            ]
            inner = " \\\\ ".join(glyph_rows)
            content = (
                f"{{\\fontsize{{{font_pt:.1f}pt}}{{{font_pt * 1.15:.1f}pt}}\\selectfont "
                f"\\begin{{tabular}}[t]{{@{{}}c@{{}}}}{inner}\\end{{tabular}}}}"
            )
        else:
            box_h_mm = max(2.5, (y1 - y0) * scale)
            font_pt = max(6.5, min(24.0, box_h_mm * 2.1))
            formatted = format_plain_to_latex(txt, wrap_tangut=wrap_tangut)
            content = (
                f"{{\\fontsize{{{font_pt:.1f}pt}}{{{font_pt * 1.18:.1f}pt}}\\selectfont {formatted}}}"
            )
        nodes.append(
            f"  \\node[anchor=north west, inner sep=0pt] at "
            f"([xshift={px_mm:.2f}mm, yshift=-{py_mm:.2f}mm]current page.north west) {{{content}}};"
        )
    nodes.append("\\end{tikzpicture}")
    return "\n".join(nodes)


def export_page_results_to_tex(
    pages: Sequence[Dict],
    *,
    layout_mode: str = "flow",
    standalone: bool = True,
    config: Optional[TeXConfig] = None,
) -> str:
    """Export one or more `VyutpattiOCREngine.read_page()` dicts to layout-preserving XeLaTeX."""
    cfg = config or TeXConfig()
    if layout_mode == "absolute":
        cfg = TeXConfig(
            title=cfg.title,
            author=cfg.author,
            tangut_font=cfg.tangut_font,
            cjk_font=cfg.cjk_font,
            main_font=cfg.main_font,
            gloss_pkg=cfg.gloss_pkg,
            include_tikz=True,
            include_multicol=cfg.include_multicol,
            include_booktabs=cfg.include_booktabs,
            paper=cfg.paper,
            margin=cfg.margin,
            font_size=cfg.font_size,
            wrap_tangut=cfg.wrap_tangut,
        )

    rendered_pages: List[str] = []
    for idx, page in enumerate(pages, 1):
        if layout_mode == "absolute":
            rendered_pages.append(render_page_absolute_tex(page, page_index=idx, wrap_tangut=cfg.wrap_tangut))
        else:
            rendered_pages.append(render_page_flow_tex(page, page_index=idx, wrap_tangut=cfg.wrap_tangut))

    body = "\n\n\\newpage\n\n".join(rendered_pages)
    if standalone:
        return wrap_standalone_tex(body, config=cfg)
    return body


# ---------------------------------------------------------------------------
# Markdown + Leipzig ```gloss -> XeLaTeX Converter (for DocVLM-7B-v3 & Docs)
# ---------------------------------------------------------------------------
def _gloss_block_to_latex(
    block_lines: Sequence[str],
    *,
    gloss_pkg: str = "expex",
    wrap_tangut: bool = True,
) -> str:
    """Convert a Leipzig ```gloss block (`\\ex`, `\\gla`, `\\glb`, `\\glc`, `\\ft`) to expex or gb4e."""
    tiers: List[List[str]] = []
    free_trans = ""

    for raw in block_lines:
        ln = raw.strip()
        if not ln:
            continue
        m_ft = re.match(r"^\\ft\s+(.*)$", ln)
        if m_ft:
            free_trans = m_ft.group(1).strip()
            continue
        m_tier = re.match(r"^\\(?:ex|gla|glb|glc|gld)\s+(.*)$", ln)
        if m_tier:
            toks = [t for t in m_tier.group(1).strip().split() if t]
            if toks:
                tiers.append(toks)
            continue

    if not tiers:
        return ""

    fmt_tiers = [
        [format_plain_to_latex(tok, wrap_tangut=wrap_tangut) for tok in row]
        for row in tiers
    ]

    if gloss_pkg == "gb4e":
        # gb4e supports \gll (2 tiers) and \glll (3 tiers); if 4 tiers, merge rhyme/middle or keep first 3
        if len(fmt_tiers) == 1:
            lines = [
                "\\begin{exe}",
                f"\\ex {' '.join(fmt_tiers[0])}",
            ]
        elif len(fmt_tiers) == 2:
            lines = [
                "\\begin{exe}",
                "\\ex",
                f"\\gll {' '.join(fmt_tiers[0])} \\\\",
                f"     {' '.join(fmt_tiers[1])} \\\\",
            ]
        else:
            # For 4-line CASS (Tangut, IPA, Rhyme, Gloss), select Tangut + IPA + Gloss for 3-line gb4e
            t0 = fmt_tiers[0]
            t1 = fmt_tiers[1]
            t2 = fmt_tiers[-1]
            lines = [
                "\\begin{exe}",
                "\\ex",
                f"\\glll {' '.join(t0)} \\\\",
                f"      {' '.join(t1)} \\\\",
                f"      {' '.join(t2)} \\\\",
            ]
        if free_trans:
            lines.append(f"\\glt `{format_markdown_inline_to_latex(free_trans, wrap_tangut=wrap_tangut)}'")
        lines.append("\\end{exe}")
        return "\n".join(lines)

    # Default: expex (supports arbitrary number of aligned tiers cleanly!)
    lines = ["\\ex", "\\begingl"]
    for idx, row in enumerate(fmt_tiers):
        cmd = "\\gla" if idx == 0 else ("\\glb" if idx == 1 else "\\glc")
        lines.append(f"{cmd} {' '.join(row)} //")
    if free_trans:
        lines.append(f"\\glft {format_markdown_inline_to_latex(free_trans, wrap_tangut=wrap_tangut)} //")
    lines.extend(["\\endgl", "\\xe"])
    return "\n".join(lines)


def _markdown_table_to_latex(table_lines: Sequence[str], *, wrap_tangut: bool = True) -> str:
    """Convert a GitHub-Flavored Markdown pipe table into a `booktabs` LaTeX `tabular`."""
    rows: List[List[str]] = []
    aligns: List[str] = []
    for raw in table_lines:
        s = raw.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c or "---") for c in cells):
            aligns = []
            for c in cells:
                if c.startswith(":") and c.endswith(":"):
                    aligns.append("c")
                elif c.endswith(":"):
                    aligns.append("r")
                else:
                    aligns.append("l")
            continue
        rows.append(cells)

    if not rows:
        return ""
    ncols = max(len(r) for r in rows)
    if len(aligns) < ncols:
        aligns.extend(["l"] * (ncols - len(aligns)))
    col_spec = "".join(aligns[:ncols])

    tex_lines = [
        "\\begin{center}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
    ]
    for r_idx, row in enumerate(rows):
        padded = row + [""] * (ncols - len(row))
        fmt_cells = [format_markdown_inline_to_latex(c, wrap_tangut=wrap_tangut) for c in padded[:ncols]]
        tex_lines.append(" & ".join(fmt_cells) + " \\\\")
        if r_idx == 0 and len(rows) > 1:
            tex_lines.append("\\midrule")
    tex_lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{center}"])
    return "\n".join(tex_lines)


def markdown_to_tex(
    markdown_text: str,
    *,
    layout: str = "auto",
    standalone: bool = True,
    config: Optional[TeXConfig] = None,
) -> str:
    """
    Convert Markdown + Leipzig ```` ```gloss ```` output (e.g., from `VyutpattiDocVLMv3`)
    into layout-preserving, directly compilable XeLaTeX.

    `layout` options:
      - `"auto"` / `"monograph"` / `"cass4"` / `"dharani3"`: standard structured document
      - `"dictionary"`: wraps bullet entry lists in two-column `multicols`
      - `"vertical"`: renders lines as visual right-to-left vertical Tangut woodblock columns
    """
    cfg = config or TeXConfig()
    lines = markdown_text.replace("\r\n", "\n").split("\n")

    if layout == "vertical":
        # Strip any accidental markdown code fences or blank lines
        cols = [
            ln.strip()
            for ln in lines
            if ln.strip() and not ln.strip().startswith("```") and not ln.strip().startswith("#")
        ]
        body = render_vertical_columns_tex(cols, wrap_tangut=cfg.wrap_tangut)
        return wrap_standalone_tex(body, config=cfg) if standalone else body

    blocks: List[str] = []
    i = 0
    n = len(lines)

    while i < n:
        raw = lines[i]
        stripped = raw.strip()

        if not stripped:
            i += 1
            continue

        # Page break separator (`---` or `***` or `<!-- page N -->`)
        if re.fullmatch(r"(?:-{3,}|\*{3,})", stripped):
            blocks.append("\\newpage")
            i += 1
            continue
        if stripped.startswith("<!--") and stripped.endswith("-->"):
            comment_txt = stripped[4:-3].strip()
            blocks.append(f"% {comment_txt}")
            i += 1
            continue

        # Fenced code / gloss block
        if stripped.startswith("```"):
            lang = stripped[3:].strip().lower()
            i += 1
            fenced: List[str] = []
            while i < n and not lines[i].strip().startswith("```"):
                fenced.append(lines[i])
                i += 1
            if i < n:
                i += 1  # consume closing fence
            if lang == "gloss" or any(ln.strip().startswith(("\\ex ", "\\gla ")) for ln in fenced):
                gl_tex = _gloss_block_to_latex(fenced, gloss_pkg=cfg.gloss_pkg, wrap_tangut=cfg.wrap_tangut)
                if gl_tex:
                    blocks.append(gl_tex)
            else:
                verb_body = "\n".join(fenced)
                blocks.append("\\begin{verbatim}\n" + verb_body + "\n\\end{verbatim}")
            continue

        # Markdown heading
        m_head = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if m_head:
            lvl = len(m_head.group(1))
            cmd = {1: "section*", 2: "subsection*", 3: "subsubsection*", 4: "paragraph*"}[lvl]
            heading_tex = format_markdown_inline_to_latex(m_head.group(2).strip(), wrap_tangut=cfg.wrap_tangut)
            blocks.append(f"\\{cmd}{{{heading_tex}}}")
            i += 1
            continue

        # Markdown pipe table
        if stripped.startswith("|") and stripped.endswith("|"):
            tbl_lines: List[str] = []
            while i < n and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i])
                i += 1
            tbl_tex = _markdown_table_to_latex(tbl_lines, wrap_tangut=cfg.wrap_tangut)
            if tbl_tex:
                blocks.append(tbl_tex)
            continue

        # Unordered bullet list (or dictionary entries)
        if re.match(r"^[-*]\s+", stripped):
            items: List[str] = []
            while i < n and re.match(r"^[-*]\s+", lines[i].strip()):
                item_txt = re.sub(r"^[-*]\s+", "", lines[i].strip())
                items.append(f"  \\item {format_markdown_inline_to_latex(item_txt, wrap_tangut=cfg.wrap_tangut)}")
                i += 1
            list_tex = "\\begin{itemize}[leftmargin=1.4em, itemsep=0.25em]\n" + "\n".join(items) + "\n\\end{itemize}"
            # Auto-enable two-column layout for dictionary mode or dense dictionary entry lists
            looks_like_dict = layout == "dictionary" or (
                len(items) >= 4
                and sum(1 for it in items if r"\tangutfont" in it and "[" in it) >= len(items) // 2
            )
            if looks_like_dict:
                blocks.append("\\begin{multicols}{2}\n" + list_tex + "\n\\end{multicols}")
            else:
                blocks.append(list_tex)
            continue

        # Blockquote
        if stripped.startswith(">"):
            q_lines: List[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            q_tex = " \\\\\n".join(
                format_markdown_inline_to_latex(q, wrap_tangut=cfg.wrap_tangut) for q in q_lines if q
            )
            if q_tex:
                blocks.append(f"\\begin{{quote}}\n{q_tex}\n\\end{{quote}}")
            continue

        # Prose paragraph
        p_lines: List[str] = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur.startswith(("```", "#", "|", ">", "<!--"))
                or re.match(r"^[-*]\s+", cur)
                or re.fullmatch(r"(?:-{3,}|\*{3,})", cur)
            ):
                break
            p_lines.append(format_markdown_inline_to_latex(cur, wrap_tangut=cfg.wrap_tangut))
            i += 1
        if p_lines:
            blocks.append("\n".join(p_lines))

    body = "\n\n".join(blocks)
    if standalone:
        return wrap_standalone_tex(body, config=cfg)
    return body


def main() -> None:
    """CLI entrypoint (`vyutpatti-md2tex`) to convert DocVLM Markdown + ```gloss files into XeLaTeX."""
    ap = argparse.ArgumentParser(
        description="Convert Vyutpatti-Tangut-OCR Markdown + Leipzig ```gloss output to compilable XeLaTeX (.tex)"
    )
    ap.add_argument("input", nargs="?", type=Path, help="Input Markdown file (omit to read stdin)")
    ap.add_argument("--out", "-o", type=Path, default=None, help="Output .tex path (default: stdout)")
    ap.add_argument(
        "--layout",
        choices=("auto", "monograph", "cass4", "dharani3", "dictionary", "vertical"),
        default="auto",
        help="Layout preset matching DocVLM page mode",
    )
    ap.add_argument("--gloss-pkg", choices=("expex", "gb4e"), default="expex")
    ap.add_argument("--snippet", action="store_true", help="Emit body snippet without XeLaTeX preamble")
    ap.add_argument("--tangut-font", default="BabelStone Tangut Wenhai")
    ap.add_argument("--cjk-font", default="Noto Serif CJK SC")
    ap.add_argument("--main-font", default="Charis SIL")
    ap.add_argument("--title", default="")
    args = ap.parse_args()

    md_text = args.input.read_text(encoding="utf-8") if args.input else sys.stdin.read()
    cfg = TeXConfig(
        title=args.title,
        tangut_font=args.tangut_font,
        cjk_font=args.cjk_font,
        main_font=args.main_font,
        gloss_pkg=args.gloss_pkg,
    )
    tex = markdown_to_tex(md_text, layout=args.layout, standalone=not args.snippet, config=cfg)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(tex, encoding="utf-8")
        print(f"Wrote XeLaTeX output -> {args.out}")
    else:
        print(tex)


if __name__ == "__main__":
    main()
