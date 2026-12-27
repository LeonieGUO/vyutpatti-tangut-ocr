# Vyutpatti-Tangut-OCR v3.3

**100% Clean-Room, Multi-Script Historical & Philological Tangut (西夏文) OCR Suite**
**多文字西夏文歷史文獻與對譯表格 OCR 引擎（含抗框線負樣本古寫本適應、真實 PDF 閉環、排版 XeLaTeX 匯出與整頁 DocVLM-7B）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU ONNX on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--ocr-yellow)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr)
[![DocVLM-7B on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--docvlm--7b--v3-orange)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](pyproject.toml)

`Vyutpatti-Tangut-OCR v3.3` is a fully independent, clean-room OCR suite engineered specifically for **Tangut philology, Khara-Khoto (黑水城) woodblock & brushed manuscripts, academic monographs, dictionaries, and CASS four-line / three-line interlinear tables (社科院「四行對譯法」／陀羅尼「三行對譯表」)**.

All core pure-CPU neural models (`Vyutpatti-Glyph-v3.1`, `Vyutpatti-Line-v3.3`, `Vyutpatti-BiLM-v3`) are trained from scratch by Vyutpatti, exported to compact **INT8 ONNX (~64.5 MB total including CASS table classifiers)**, and run fast on **pure CPU** with zero PyTorch requirement — paired with optional GPU **Tier-2 Whole-Page `Vyutpatti-Tangut-DocVLM-7B-v3`** (`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`) and lightweight line proofreader (`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`).

### What's New in v3.3 — Border-Robust Negative Rejection, Historical Manuscript Adaptation, Upright Glyph Slicing & Standalone XeLaTeX Export
Building on the v3.2 Real-PDF Round-Trip foundation (69 open-source OpenType fonts across 4 Tangut, 16 Han, and 49 IPA/IAST fonts), **v3.3** eliminates historical-manuscript paper-border hallucinations and adds end-to-end publication XeLaTeX export:
1. **`Vyutpatti-Line-v3.3` (19.49 MB Pure-CPU INT8 ONNX)**: Continual adaptation from `v3.2` combining Real-PDF replay + **45% woodblock frame-rule / neighbor-bleed augmentation (unchanged label)** + **8% pure non-text negative samples (`label=""` exact empty-CTC blank loss)** + **24% historical Khara-Khoto & public BabelStone cursive manuscript columns**:
   - Slashes **Non-Text Paper-Border / Spine / Noise False Positive Rate** from **`67.9%` → `0.42%`** (**162× fewer border hallucinations**, `99.58%` true negative rate, `0.004` mean phantom chars).
   - Cuts **Border & Neighbor-Bleed Positive Line CER** from **`7.87%` → `2.16%`** (**3.64× fewer errors**, `91.6%` exact line match).
   - Cuts **Strictly Blind Khara-Khoto `Tang. 5116`** stitched column CER from **`113.37%` → `73.81%`** (**`-39.56 pts`**) and real lines from **`91.30%` → `89.30%`**, while preserving publication-grade Real-PDF accuracy (`0.00%` Rhyme / `100%` exact, `0.06%` IAST, `1.08%` IPA, `0.41%` Tangut-V, `2.12%` overall across 7,546 crops).
2. **Upgraded `layout_v3.py` & `line_v3.py` Upright Per-Character CTC Slicing**:
   - Automatic horizontal frame-border suppression, adaptive vertical valley splitting, vertical paper-edge/torn-spine artifact rejection, and top/bottom frame-stub trimming.
   - `VyutpattiLineV3.recognize_with_alignment()` maps Viterbi CTC frames back onto the **original unrotated reading axis** to slice every vertical Tangut character **upright** (zero 90° sideways rotation).
3. **Layout-Preserving Standalone XeLaTeX (`.tex`) Exporter (`tex_exporter.py`, `--format tex` / `tex-absolute`, `vyutpatti-md2tex`)**:
   - Portable `\IfFontExistsTF` Tangut/CJK/IPA font fallback chains, automatic `{\tangutfont ...}` tagging, right-to-left vertical woodblock grids, two-column `multicol`, `expex`/`gb4e` gloss conversion, and 1:1 TikZ absolute bounding-box coordinate overlays.

---

## Architecture Overview (v3.3 Clean-Room Stack)

```text
Input Scan / PDF (Woodblock, Brushed Manuscript, or Academic Interlinear Monograph)
 │
 ├──► [1] Clean-Room Layout & Table Engine (`layout_v3.py`, `cass_grid.py`)
 │      • Auto vertical (R→L) vs horizontal (T→B) page segmentation
 │      • Bordered, three-line, and borderless interlinear table grid parser
 │      • Adaptive local-illumination ink extraction for aged/yellowed paper
 │
 ├──► [2] Vyutpatti-Glyph-v3.1 (28.3 MB INT8 ONNX · Radical-Aware ConvNeXt + ArcFace)
 │      • All 6,176 Unicode 16.0 Tangut characters + 402 Tangut IDS component logits + 512d ArcFace
 │      • Trained across modern & historical woodblock typefaces (Wenhai, Yinchuan, Noto, N4694),
 │        public BabelStone cursive specimens, and Khara-Khoto manuscript crops
 │
 ├──► [3] Vyutpatti-Line-v3.3 (19.5 MB INT8 ONNX · Border-Robust & Manuscript Unified 7-Modality SVTR-CTC)
 │      • Single 11,867-token unified recognizer for:
 │        Tangut (H/V) · Classical/Modern Han · Gong/Sofronov IPA (Regular & Italic) ·
 │        Sofronov Rhyme Codes · Sanskrit IAST (Regular & Italic) · Leipzig Glosses
 │      • Real-PDF Round-Trip + Border/Negative Rejection (0.42% Neg FPR) + Khara-Khoto adaptation
 │      • Viterbi CTC forced alignment (`recognize_with_alignment`) for upright per-character slicing
 │
 ├──► [4] Vyutpatti-BiLM-v3 (8.7 MB total: 6.2 MB INT8 Masked Transformer + 2.5 MB 5-gram)
 │      • Joint left+right bidirectional masked cloze rescoring (all 6,176 Tangut chars)
 │      • Native historical manuscript lacuna (`□`) restoration (`--mode restore`)
 │
 ├──► [5] Cross-Row Phonological Joint Decoder (`cass_phonology.py`, `cass_table_ocr.py`)
 │      • Tangut × Gong IPA × Sofronov Rhyme × Gloss MAP verification & variant preservation
 │      • Merged `colspan >= 2` word grouping, cross-page stanza stitching,
 │        Leipzig `gloss` / LaTeX `expex` / `gb4e` / Standalone XeLaTeX / Audit HTML export
 │
 ├──► [6] Layout-Preserving XeLaTeX Exporter (`tex_exporter.py`, `vyutpatti-md2tex`)
 │      • Compilable multi-script XeLaTeX (auto `{\tangutfont ...}` + `\IfFontExistsTF` fallbacks)
 │      • Structured flow (headings, paragraphs, 2-col `multicol`, R→L vertical woodblock grid),
 │        1:1 absolute TikZ bbox overlay (`--format tex-absolute`), & Markdown/`gloss` → `.tex`
 │
 └──► [Optional Tier-2 GPU] Vyutpatti-Tangut-DocVLM-7B-v3 & VLM-OCR-3B (`vlm_tier2.py`, `[vlm]` extra)
        • `VyutpattiDocVLMv3`: End-to-end whole-page & interlinear-table Markdown / ```gloss / `.tex` extraction
        • `VyutpattiVLMTier2`: Whole-line multimodal proofreading for severely damaged/cursive folios
```

---

## Benchmarks (Verified Clean-Room v3.3)

### 1. Weight Footprint & CPU Load Speed

| Component | Architecture | Format | Size |
| :--- | :--- | :--- | ---: |
| **Vyutpatti-Glyph-v3.1** | Radical-Aware ConvNeXt + ArcFace (6,176 Tangut + 402 IDS) | INT8 ONNX | **28.3 MB** |
| **Vyutpatti-Line-v3.3** | Border-Robust + Manuscript + Real-PDF Unified 7-Modality SVTR-CTC (11,867 tokens) | INT8 ONNX | **19.5 MB** |
| **Vyutpatti-BiLM-v3** | 4L Joint Bidirectional Masked Transformer + Kneser-Ney 5-gram | INT8 ONNX + NPZ | **8.7 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **100% Clean-Room (`~/.vyutpatti-ocr`)** | **CPU ONNX** | **~64.5 MB** |
| **Vyutpatti-Tangut-DocVLM-7B-v3** *(optional GPU)* | `Qwen2.5-VL-7B-Instruct` ViT+LLM LoRA `r=64` | PEFT Safetensors | **787 MB** |

Cold-start CPU load time for the complete pure-CPU stack: **0.14 s** (Apple Silicon / x86 CPU).

### 2. Border-Robustness, Negative Rejection & Historical Manuscript Benchmark (`Vyutpatti-Line-v3.3`, `eval_reports/line_v3_3_border_manuscript_eval.json`)

| Suite (Strictly Held-Out / Blind) | `v3.2` Baseline | **`v3.3` Final** | Gain |
| :--- | :---: | :---: | :--- |
| **Non-Text Paper-Border / Spine / Noise Rejection (240 neg crops)** | `67.9%` FPR (`1.371` phantom chars) | **`0.42%` FPR (`99.58%` TNR, `0.004` phantom)** | **162× fewer border hallucinations** |
| **Border & Neighbor-Bleed Positive Lines (500 PDF crops)** | `7.87%` CER / `72.6%` exact | **`2.16%` CER / `91.6%` exact** | **3.64× fewer errors (+19.0 pts exact)** |
| **Blind Khara-Khoto `Tang. 5116` Stitched Columns (100 unseen cols)** | `113.37%` CER | **`73.81%` CER** | **-39.56 pts CER** |
| **Blind Khara-Khoto `Tang. 5116` Real Lines (59 unseen lines)** | `91.30%` CER | **`89.30%` CER** | **-2.00 pts CER** |
| **Clean Real-PDF 7-Modality Suite (7,546 unseen crops)** | `1.43%` CER / `95.8%` exact | **`2.12%` CER / `94.0%` exact** (`0.00%` Rhyme, `0.06%` IAST, `1.08%` IPA, `0.41%` Tangut-V) | Preserves publication Real-PDF accuracy |

### 3. Real-PDF Multi-Script Line & Table-Cell Benchmark (`v3.0` → `v3.2` Real-PDF Round-Trip Foundation, 7,442 Crops)

Evaluated on **7,442** unseen rasterized lines & table cells extracted from degraded WeasyPrint/HarfBuzz academic PDFs across **69 open-source fonts** (`eval_reports/line_v3_2_pdf_eval.json`):

| Modality (Held-Out Real PDF Crops) | `v3.0` CER / Exact | **`v3.2` CER / Exact** | Error Reduction |
| :--- | :---: | :---: | :---: |
| **Overall (7,442 Real-PDF lines/cells)** | `29.60%` / `55.50%` | **`1.31%` / `96.12%`** | **22.6× fewer errors** |
| **Gong / Sofronov IPA (`ipa`, 2,520)** | `38.98%` / `42.14%` | **`0.85%` / `96.27%`** | **45.9× fewer errors** |
| **Sofronov Rhyme Codes (`rhyme`, 1,170)** | `32.80%` / `40.60%` | **`0.04%` / `99.83%`** | **820× fewer errors** |
| **Sanskrit IAST (`iast`, 376)** | `13.15%` / `76.86%` | **`0.29%` / `98.40%`** | **45.3× fewer errors** |
| **Tangut Horizontal (`tangut`, 1,956)** | `9.52%` / `80.16%` | **`0.69%` / `98.67%`** | **13.8× fewer errors** |
| **Tangut Vertical (`tangut_v`, 113)** | `0.11%` / `99.12%` | **`0.00%` / `100.00%`** | **100% Exact** |
| **Leipzig Gloss Tags (`leipzig`, 682)** | `34.96%` / `53.81%` | **`5.90%` / `89.30%`** | **5.9× fewer errors** |
| **Classical / Modern Han (`han`, 625)** | `35.74%` / `41.12%` | **`6.59%` / `85.92%`** | **5.4× fewer errors** |

Pure-CPU inference speed remains **8–32 ms per line/cell** with identical `19.49 MB` INT8 ONNX size.

### 3. Whole-Page & Interlinear-Table Document VLM (`Vyutpatti-Tangut-DocVLM-7B-v3`)

Evaluated on **36 strictly held-out degraded academic PDF pages** across all 6 philological layouts (`eval_reports/docvlm_7b_v3_eval.json`):

| Benchmark / Layout | Zero-Shot `Qwen2.5-VL-7B` | **`Vyutpatti-Tangut-DocVLM-7B-v3`** |
| :--- | :---: | :---: |
| **Overall Whole-Page CER** (36 unseen PDFs) | `105.35%` | **`6.07%`** |
| **IPA / Sanskrit IAST / Rhyme CER** (all combining diacritics `̱` `̣` `̃` `¹` `²`) | N/A (broken) | **`0.86%`** (`99.14%` acc) |
| **CASS 4-Line Interlinear Tables (`cass4`, 9 pages → ```` ```gloss ````)** | ~100%+ | **`1.97%` overall CER** (`86.55%` Tangut acc) |
| **Buddhist Dhāraṇī 3-Line Tables (`dharani3`, 7 pages → ```` ```gloss ````)** | ~100%+ | **`1.32%` overall CER** (`87.50%` Tangut acc) |
| **Academic Monograph Prose (`monograph`, 5 pages → Markdown)** | ~100%+ | **`1.97%` overall CER** (`79.18%` Tangut acc) |
| **Two-Column Dictionary (`dictionary`, 4 pages → Markdown)** | ~100%+ | **`5.82%` overall CER** |
| **Vertical Right-to-Left Woodblock (`vertical`, 6 pages)** | ~100%+ | **`18.31%` overall CER** (`79.79%` Tangut acc) |

### 4. Glyph & Historical Manuscript Recognition (`Vyutpatti-Glyph-v3.1` + `Vyutpatti-BiLM-v3`)

| Benchmark (Strictly Held-Out / Blind) | Metric | Result |
| :--- | :--- | :---: |
| **Clean Printed Tangut** (Noto Serif / Yinchuan / N4694, 6,176 chars) | Top-1 | **99.2% – 100.0%** |
| **Heavy Degraded Woodblock Simulation** (2,000 glyphs) | Top-1 | **100.00%** |
| **Unseen BabelStone Cursive Holdout** (71 glyphs) | Top-1 / Top-5 | **53.52% / 67.61%** |
| **Strictly Blind Khara-Khoto `Tang. 5116`** (848 real manuscript glyphs, INT8 CPU, raw visual) | Top-1 / Top-5 / Top-24 | **51.77% / 71.34% / 86.20%** |
| **BiLM-v3 Bidirectional Rescoring Gain** (`Tang. 5116` / `Tang. 2892`, 2.5–3.6 s CPU) | Top-1 Gain | **+10.85 pts / +14.11 pts** |

---

## Installation & Quick Start

```bash
pip install vyutpatti-tangut-ocr
# Or editable from source:
pip install -e .

# Optional GPU extras (for Vyutpatti-Tangut-DocVLM-7B-v3 & VLM-OCR-3B):
# pip install -e ".[vlm]"
# pip install -e ".[llm]"   # Optional 4B causal LLM rescorer
```

### 1. Download Clean-Room v3.2 Pure-CPU Weights (~64.5 MB from Hugging Face)

```bash
vyutpatti-ocr-download
# Weights are stored in ~/.vyutpatti-ocr/ (override with VYUTPATTI_OCR_HOME)
```

### 2. General Tangut Page, Line, Glyph & Lacuna Restoration CLI (`vyutpatti-ocr`)

```bash
# Auto-detect vertical (R→L) or horizontal (T→B) page & read all lines
vyutpatti-ocr folio.png --mode page --out folio.json

# Export a multi-page PDF or image directly to compilable, layout-preserving XeLaTeX (`.tex`)
vyutpatti-ocr --pdf monograph.pdf --pages 1-5 --format tex --out monograph.tex
# Or preserve 1:1 absolute bounding-box page coordinates via TikZ overlay
vyutpatti-ocr folio.png --mode page --format tex-absolute --out folio_abs.tex
# Whole-page GPU DocVLM-7B-v3 directly to compilable XeLaTeX (monograph / cass4 / dictionary / vertical)
vyutpatti-ocr --pdf monograph.pdf --pages 1-3 --docvlm --docvlm-mode auto --format tex --out docvlm.tex

# Read a single vertical Tangut manuscript column
vyutpatti-ocr column.png --mode line --direction v --script tangut

# Read a single glyph with Top-24 candidates + Tangut IDS radical predictions
vyutpatti-ocr glyph.png --mode glyph

# Restore missing/damaged characters (`□`) using joint bidirectional masked attention
vyutpatti-ocr --mode restore --restore-text "𗼇𘂜□𗢳𗖵"
```

### 3. CASS Four-Line / Three-Line Interlinear Table OCR (`vyutpatti-table-ocr`) & Markdown → TeX (`vyutpatti-md2tex`)

```bash
# Extract Leipzig gloss blocks + interactive Red/Yellow/Green QA Audit HTML from a PDF
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format gloss --out out.md --audit-html audit.html

# Export directly to compilable standalone XeLaTeX (`--format tex`), or raw `expex`/`gb4e` snippets
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format tex --out out.tex
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format expex --out out_snippet.tex
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format gb4e --standalone --out out_gb4e.tex

# Convert any DocVLM Markdown + ```gloss file offline into compilable XeLaTeX
vyutpatti-md2tex out.md --layout auto --out out.tex
```

### 4. Python API (Pure-CPU Suite + Optional Whole-Page GPU `DocVLM-7B-v3` + XeLaTeX Export)

```python
from pathlib import Path
from PIL import Image
from vyutpatti_tangut_ocr import VyutpattiOCREngine, export_page_results_to_tex, markdown_to_tex
from vyutpatti_tangut_ocr.engine_v3 import imread_gray
from vyutpatti_tangut_ocr.vlm_tier2 import VyutpattiDocVLMv3

# Pure-CPU (~64.5 MB INT8 ONNX, 0.14s cold load) -> layout-preserving XeLaTeX
engine = VyutpattiOCREngine()
page = engine.read_page(imread_gray(Path("folio.png")))
tex_flow = export_page_results_to_tex([page], layout_mode="flow")        # headings / 2-col / R→L vertical grid
tex_abs = export_page_results_to_tex([page], layout_mode="absolute")     # 1:1 TikZ bbox coordinate overlay

# Bidirectional lacuna restoration
print(engine.restore_lacunae("𗼇𘂜□𗢳𗖵", top_k=5))

# Optional GPU Whole-Page / Interlinear-Table Document VLM (`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`)
docvlm = VyutpattiDocVLMv3()
gloss_md = docvlm.read_page_markdown(Image.open("cass_table_page.png"), mode="cass4")
compilable_tex = docvlm.read_page_tex(Image.open("cass_table_page.png"), mode="cass4")
```

---

## Testing

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Acknowledgments / 致謝

- Early v1/v2 prototyping of this project drew inspiration from the open-source MIT-licensed [FlagRain/tangut-mixocr](https://github.com/FlagRain/tangut-mixocr) project. Starting from **v3.0**, `Vyutpatti-Tangut-OCR` is a 100% independent clean-room codebase and model suite with no third-party OCR code or weights bundled or required.
- Structural supervision and Real-PDF multi-font training gratefully utilize open scholarly resources from **Andrew West (BabelStone)** (`TangutIDS.txt`, `BabelStoneTangutWenhai.ttf`, and public BabelStone cursive specimens), the **Unicode Consortium** (`TangutSources.txt`, Unicode 16.0 Tangut block), **Google Noto** (`Noto Serif Tangut`, `Noto CJK`, `Noto Serif/Sans`), **Tangut Yinchuan**, **Tangut N4694**, **SIL International** (`Charis SIL`, `Doulos SIL`, `Gentium Plus`, `Andika`), **Linux Libertine**, **EB Garamond**, **DejaVu**, and **Liberation**.
- Phonological reconstruction lookup tables follow the established systems of **Gong Hwang-cherng (龔煌城)**, **Gong Xun (龔勳)**, and **M. V. Sofronov**.
- `Vyutpatti-Tangut-DocVLM-7B-v3` builds on **Qwen2.5-VL-7B-Instruct** (Apache-2.0) via PEFT LoRA fine-tuning.

## License

MIT License — see [LICENSE](LICENSE).
