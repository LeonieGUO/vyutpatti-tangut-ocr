#!/usr/bin/env python3
"""Unit & XeLaTeX compilation tests for layout-preserving `.tex` export (`tex_exporter.py`)."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vyutpatti_tangut_ocr import TeXConfig, export_page_results_to_tex, markdown_to_tex
from vyutpatti_tangut_ocr.cass_table_ocr import export_latex_standalone
from vyutpatti_tangut_ocr.tex_exporter import (
    format_markdown_inline_to_latex,
    format_plain_to_latex,
    tag_tangut_in_latex_fragment,
)


class TestTeXExporter(unittest.TestCase):
    def test_multiscript_escaping_and_tangut_font_wrapping(self):
        s = format_plain_to_latex("西夏字 \U00017000\U00017001 (kjwi¹_50% & nji²)")
        self.assertIn(r"{\tangutfont " + "\U00017000\U00017001}", s)
        self.assertIn(r"kjwi¹\_50\% \& nji²", s)

        md_s = format_markdown_inline_to_latex("**標題** \U00017000 *lhjịj²* `1.30`")
        self.assertIn(r"\textbf{標題}", md_s)
        self.assertIn(r"{\tangutfont " + "\U00017000}", md_s)
        self.assertIn(r"\textit{lhjịj²}", md_s)
        self.assertIn(r"\texttt{1.30}", md_s)

        # Idempotent fragment tagging
        frag = r"\gla " + "\U00017000" + r" {\tangutfont " + "\U00017001} //"
        tagged = tag_tangut_in_latex_fragment(frag)
        self.assertEqual(tagged.count(r"\tangutfont"), 2)

    def test_horizontal_flow_heading_paragraphs_and_two_column(self):
        page_single = {
            "source": "monograph_p1.png",
            "vertical": False,
            "width": 1000,
            "height": 1400,
            "lines": [
                {"bbox": [300, 80, 700, 130], "text": "西夏文獻考 \U00017000\U00017001"},
                {"bbox": [100, 180, 900, 210], "text": "第一段首行內容。"},
                {"bbox": [100, 222, 900, 252], "text": "第一段次行內容。"},
                {"bbox": [140, 320, 900, 350], "text": "第二段縮進首行。"},
            ],
        }
        tex = export_page_results_to_tex([page_single], layout_mode="flow", standalone=True)
        self.assertIn(r"\documentclass[11pt,a4paper]{article}", tex)
        self.assertIn(r"\subsection*{西夏文獻考 {\tangutfont " + "\U00017000\U00017001}}", tex)
        self.assertIn(r"\hspace*{1.5em}第二段縮進首行。", tex)
        self.assertIn(r"\IfFontExistsTF{BabelStone Tangut Wenhai}", tex)

        # Two-column page detection
        lines_2col = []
        for i in range(4):
            y = 100 + i * 50
            lines_2col.append({"bbox": [60, y, 440, y + 28], "text": f"左欄詞條 {i + 1}"})
            lines_2col.append({"bbox": [540, y, 920, y + 28], "text": f"右欄詞條 {i + 1}"})
        page_2col = {"source": "dict_p2.png", "vertical": False, "width": 1000, "height": 1400, "lines": lines_2col}
        tex_2col = export_page_results_to_tex([page_2col], layout_mode="flow", standalone=False)
        self.assertIn(r"\begin{multicols}{2}", tex_2col)
        self.assertIn(r"\columnbreak", tex_2col)

    def test_vertical_right_to_left_woodblock_tex(self):
        # Reading order: col 1 (rightmost) is U+17000 U+17001, col 2 (leftmost) is U+17002 U+17003
        vpage = {
            "source": "woodblock.png",
            "vertical": True,
            "width": 800,
            "height": 1200,
            "lines": [
                {"bbox": [550, 80, 620, 900], "text": "\U00017000\U00017001"},
                {"bbox": [250, 80, 320, 900], "text": "\U00017002\U00017003"},
            ],
        }
        tex = export_page_results_to_tex([vpage], layout_mode="flow", standalone=False)
        # Visual LTR table puts col 2 on the left and col 1 on the right
        idx_col2 = tex.index("\U00017002")
        idx_col1 = tex.index("\U00017000")
        self.assertLess(idx_col2, idx_col1)

        # Absolute TikZ overlay mode
        tex_abs = export_page_results_to_tex([vpage], layout_mode="absolute", standalone=True)
        self.assertIn(r"\usepackage{tikz}", tex_abs)
        self.assertIn(r"\begin{tikzpicture}[remember picture, overlay]", tex_abs)
        self.assertIn("current page.north west", tex_abs)

    def test_markdown_to_tex_docvlm_all_layouts(self):
        sample_md = """# 西夏文對譯示例

本節收錄《類林》語例，含 *kjwi¹* 與 **重點**。

```gloss
\\ex \U00017000\U00017001 \U00017002
\\gla kjwi¹-njɨ² ·jɨ²
\\glb 1.30-2.29 2.29
\\glc 國王 說
\\ft 國王說道。
```

| 欄位 | 數值 |
| :--- | ---: |
| 西夏字 | \U00017000 |

---

- \U00017000 [0001] *kjwi¹* (1.30) 王
- \U00017001 [0002] *njɨ²* (2.29) 國
- \U00017002 [0003] *·jɨ²* (2.29) 言
- \U00017003 [0004] *bjuu²* (2.03) 依
"""
        tex_expex = markdown_to_tex(sample_md, layout="auto", standalone=True, config=TeXConfig(gloss_pkg="expex"))
        self.assertIn(r"\usepackage{expex}", tex_expex)
        self.assertIn(r"\section*{西夏文對譯示例}", tex_expex)
        self.assertIn(r"\begingl", tex_expex)
        self.assertIn(r"\glft 國王說道。 //", tex_expex)
        self.assertIn(r"\toprule", tex_expex)
        self.assertIn(r"\newpage", tex_expex)
        self.assertIn(r"\begin{multicols}{2}", tex_expex)

        tex_gb4e = markdown_to_tex(sample_md, layout="auto", standalone=True, config=TeXConfig(gloss_pkg="gb4e"))
        self.assertIn(r"\usepackage{gb4e}", tex_gb4e)
        self.assertIn(r"\noautomath", tex_gb4e)
        self.assertIn(r"\glll", tex_gb4e)

        # Vertical woodblock mode
        v_md = "\U00017000\U00017001\n\U00017002\U00017003\n"
        tex_v = markdown_to_tex(v_md, layout="vertical", standalone=False)
        self.assertLess(tex_v.index("\U00017002"), tex_v.index("\U00017000"))

    def test_cass_table_standalone_tex(self):
        pages = [
            {
                "tables": [
                    {
                        "table_index": 0,
                        "stanzas": [
                            {
                                "columns": [
                                    {"col": 0, "type": "GLYPH", "char": "\U00017000", "ipa": "kjwi¹", "rhyme": "1.30", "gloss": "王"},
                                    {"col": 1, "type": "GLYPH", "char": "\U00017001", "ipa": "njɨ²", "rhyme": "2.29", "gloss": "國"},
                                ],
                                "free_translation": "王國。",
                            }
                        ],
                    }
                ]
            }
        ]
        tex_doc = export_latex_standalone(pages, gloss_pkg="expex")
        self.assertIn(r"\begin{document}", tex_doc)
        self.assertIn(r"{\tangutfont " + "\U00017000}", tex_doc)
        self.assertIn(r"\end{document}", tex_doc)

    def test_xelatex_end_to_end_compilation_if_installed(self):
        xelatex = shutil.which("xelatex") or ("/Library/TeX/texbin/xelatex" if Path("/Library/TeX/texbin/xelatex").exists() else None)
        if not xelatex:
            self.skipTest("xelatex not installed in this environment")

        # Verify both flow+gloss (expex) and absolute TikZ overlay compile cleanly to PDF
        sample_md = """# Tangut Philology Test

Prose with *kjwi¹* and \U00017000\U00017001.

```gloss
\\ex \U00017000 \U00017001
\\gla kjwi¹ njɨ²
\\glb 1.30 2.29
\\glc 王 國
\\ft King and kingdom.
```
"""
        tex_flow = markdown_to_tex(sample_md, layout="auto", standalone=True)
        page_abs = {
            "source": "abs.png",
            "vertical": False,
            "width": 1000,
            "height": 1414,
            "lines": [
                {"bbox": [120, 100, 880, 150], "text": "Absolute Layout Test \U00017000"},
                {"bbox": [120, 220, 760, 260], "text": "Second line kjwi¹_50%"},
            ],
        }
        tex_abs = export_page_results_to_tex([page_abs], layout_mode="absolute", standalone=True)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for name, content in (("flow.tex", tex_flow), ("abs.tex", tex_abs)):
                f = tmp_path / name
                f.write_text(content, encoding="utf-8")
                proc = subprocess.run(
                    [xelatex, "-interaction=nonstopmode", "-halt-on-error", name],
                    cwd=tmp,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                self.assertEqual(
                    proc.returncode,
                    0,
                    msg=f"xelatex failed on {name}:\n{proc.stdout[-1500:]}\n{proc.stderr[-500:]}",
                )
                self.assertTrue((tmp_path / name.replace(".tex", ".pdf")).exists())


if __name__ == "__main__":
    unittest.main()
