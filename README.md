# Vyutpatti-Tangut-OCR v4.5

**100% Clean-Room, Multi-Script Historical & Philological Tangut (西夏文) OCR Suite**
**多文字西夏文歷史刻本／寫本與語言學對譯表 OCR 引擎（4.26 萬真實 MTHv2 1–5 字古籍短行刻本漢字 × 1.28 萬真實 12 世紀雕版西夏字頭 `Line-Historical-V-v4.5` × 擴詞表橫排夏漢專精 `Line-H-v4.4` × `Glyph-v4.2` × 5.15 萬真實 MTHv2 刻本漢字 `HanGlyph-v4.3` × 6 層雙向語言模型 `BiLM-v4` × 7.15 MB 古籍漢文 5-gram LM、雙文字三級級聯＋跨文字搶救、自動糾偏版面、混合式 `DocVLM-7B`、主動學習飛輪與獨立 XeLaTeX 匯出）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU ONNX on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--ocr-yellow)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr)
[![DocVLM-7B on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--docvlm--7b--v3-orange)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](pyproject.toml)

`Vyutpatti-Tangut-OCR v4.5` is a fully independent, clean-room OCR suite engineered specifically for **Tangut philology, Khara-Khoto (黑水城) woodblock & brushed manuscripts, bilingual Tangut–Han editions, academic monographs, dictionaries, and CASS four-line / three-line interlinear tables (社科院「四行對譯法」／陀羅尼「三行對譯表」)**.

All core pure-CPU neural models (`Vyutpatti-Line-Historical-V-v4.5`, `Vyutpatti-Line-H-v4.4`, `Vyutpatti-Glyph-v4.2`, `Vyutpatti-HanGlyph-v4.3`, `Vyutpatti-Line-v3.3`, `Vyutpatti-BiLM-v4` + `Han-Ngram-v4.3`) are trained from scratch by Vyutpatti, exported to compact **INT8 ONNX (~266.3 MB total pure-CPU suite, ~0.29 s cold load)**, and run fast on **pure CPU** with zero PyTorch requirement — paired with optional GPU **Hybrid Whole-Page `Vyutpatti-Tangut-DocVLM-7B-v3`** (`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`) and lightweight line proofreader (`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`).

### What's New in v4.5 — Real Short Woodblock Han Sub-Columns `Vyutpatti-Line-Historical-V-v4.5` (42.6k Real 1–5 Char MTHv2 Sub-Columns), `88.33%` Vertical Tangut / `88.33%` Overall Han & `47.74%` Exact Match
1. **`Vyutpatti-Line-Historical-V-v4.5` (48.7 MB INT8 ONNX, 96px Stride-4 Vertical Woodblock & Manuscript, `0.00%` Neg FPR)**:
   - Warm-started from `v4.3` and adapted on **42,563 authentic 1–5 character vertical woodblock Han sub-columns** sliced directly off real MTHv2 woodblock pages (eliminating the synthetic stitching gap for short bilingual dictionary/glossary entries) alongside 44,928 full MTHv2 columns, 54,088 real MTHv2 Han glyphs, and 12,791 real 12th-century Tangut woodblock headwords.
   - **Catapults strictly zero-leakage `FlagRain/TangutOCR-Bench` across the board**:
     - **Vertical Tangut Macro**: `86.98% → 88.33%` (**`+1.35 pts`**, `+45.94 pts` vs `v3.3`)
     - **Overall Han Micro**: `86.12% → 88.33%` (**`+2.21 pts`**, `+48.49 pts` vs `v3.3`)
     - **Overall CER**: `13.94% → 12.77%` (**`-1.17 pts`**, `-43.31 pts` vs `v3.3`)
     - **Overall Exact Match**: `40.62% → 47.74%` (**`+7.12 pts`**, **`5.97×`** vs `v3.3`)
     - **Woodblock breakthroughs**: `jinglu` **`95.22%`** (`4.93%` CER), `luo_preface` **`95.16%`** (`5.24%` CER), `jingang` **`94.43%`** (`70.00%` exact!), `zzz_wb` **`91.60%` Tg / `64.10%` Han** (`+3.36 / +5.13 pts`), `luo_glossary` **`89.52%` Tg / `80.23%` Han** (`+8.14 pts` Han, `72.50%` exact!), `gaowang` **`84.63%`** (`+1.43 pts`).
2. **Expanded-Han Horizontal Branch `Vyutpatti-Line-H-v4.4` (45.8 MB INT8 ONNX, 17,253 Vocab, `MAX_W=2048`, `0.00%` Neg FPR)**:
   - Dedicated horizontal mixed-script route keeping `zzz_typeset` at **`98.02%` Tangut / `96.10%` Han / `9.16%` CER / `50.00%` exact** while routing 7-modality academic rows (`IPA / Rhyme / IAST / Leipzig`) untouched to `Line-v3.3` with zero regression!
3. **Dual-Script 3-Stage Cascade (`Glyph-v4.2` + `HanGlyph-v4.3` 98.64% Real MTHv2 Top-1 + `BiLM-v4` + 7.15 MB Classical Han 5-gram LM)**:
   - Combines tri-branch routing with dual-script Stage-2 upright glyph verification, cross-script Tangut↔Han rescue, 3-view low-confidence verification, and dual-script Stage-3 context rescoring.

---

## Architecture Overview (v4.5 Clean-Room Stack)

```text
Input Scan / PDF (Woodblock, Brushed Manuscript, or Academic Interlinear Monograph)
 │
 ├──► [1] Clean-Room Auto-Deskew Layout & Table Engine (`layout_v3.py`, `cass_grid.py`)
 │      • Automatic skew estimation (±6° deskew) + vertical (R→L) vs horizontal (T→B) segmentation
 │      • Horizontal frame-rule suppression, border/spine rejection, & CASS interlinear table parser
 │
 ├──► [2] Tri-Branch Line Recognition + Upright CTC Alignment (`line_v3.py`)
 │      ├── Vyutpatti-Line-Historical-V-v4.5 (48.7 MB INT8 ONNX · 96px Stride-4 Vertical Woodblock & Brush · 0.00% FPR)
 │      ├── Vyutpatti-Line-H-v4.4 (45.8 MB INT8 ONNX · 64px MAX_W=2048 Horizontal Mixed Tangut+10.6k Han · 0.00% FPR)
 │      └── Vyutpatti-Line-v3.3 (19.5 MB INT8 ONNX · 7-Modality Real-PDF IPA / Rhyme / IAST / Leipzig)
 │
 ├──► [3] Dual-Script Batched Single-Glyph Verification + Cross-Script Rescue (`glyph_v3.py`, `han_glyph_v4.py`)
 │      ├── Vyutpatti-Glyph-v4.2 (73.5 MB INT8 ONNX · Radical-Aware ConvNeXt + ArcFace · 6,176 Tangut + 402 IDS)
 │      └── Vyutpatti-HanGlyph-v4.3 (36.8 MB INT8 ONNX · ConvNeXt-Tiny + ArcFace · 10,500 Han · 98.64% real MTHv2 Top-1)
 │      • 3-view morphological verification for severe low-confidence glyphs (p < 0.62) & cross-script Tangut↔Han rescue
 │
 ├──► [4] Dual-Script Context Rescoring & Lacuna Restoration (`bilm_v3.py`)
 │      ├── Vyutpatti-BiLM-v4 (14.9 MB INT8 6L Masked Transformer + 12.0 MB Tangut 5-gram · PPL 35.07 · `□` restoration)
 │      └── Vyutpatti-Han-Ngram-v4.3 (7.15 MB Classical/MTHv2 5-gram Han LM · strictly 5-gram leak-filtered)
 │
 ├──► [5] Cross-Row Phonological Joint Decoder & Standalone XeLaTeX (`cass_table_ocr.py`, `tex_exporter.py`)
 │      • Tangut × Gong IPA × Sofronov Rhyme × Gloss MAP verification, Leipzig/expex/gb4e/XeLaTeX
 │
 ├──► [6] Active-Learning Data Flywheel (`feedback_flywheel.py`, `vyutpatti-feedback`)
 │      • Privacy-scoped (`public`/`private`) verified line capture, dual-engine disagreement mining,
 │        and 5-gram leak-filtered training manifest export
 │
 └──► [Optional Tier-2 GPU] Hybrid `Vyutpatti-Tangut-DocVLM-7B-v3` (`vlm_tier2.py`, `--docvlm-hybrid`)
        • Injects pure-CPU specialist Tangut anchors into whole-page `DocVLM-7B` Markdown / `.tex`
```

---

## Benchmarks (Verified Clean-Room v4.5, Strictly Zero-Leakage)

### 1. Weight Footprint & CPU Load Speed

| Component | Architecture | Format | Size |
| :--- | :--- | :--- | ---: |
| **Vyutpatti-Line-Historical-V-v4.5** | 96px Stride-4 TextBand 3-Strip CNN + 2L BiLSTM + 2L Transformer + EMA (16,713 tokens; 42.6k real 1–5 char MTHv2 short woodblock Han sub-columns + 44.9k full MTHv2 columns + 12.8k real 12th-c. woodblock Tangut + brushed manuscript) | INT8 ONNX | **48.7 MB** |
| **Vyutpatti-Line-H-v4.4** | 64px `MAX_W=2048` Expanded-Han Horizontal Mixed Tangut+Han SVTR-CTC (17,253 tokens; 31 CJK font faces; `0.00%` Neg FPR) | INT8 ONNX | **45.8 MB** |
| **Vyutpatti-Glyph-v4.2** | Radical-Aware ConvNeXt + ArcFace (6,176 Tangut + 402 IDS; real 12th-c. woodblock Tangut adapted) | INT8 ONNX | **73.5 MB** |
| **Vyutpatti-HanGlyph-v4.3** | ConvNeXt-Tiny + ArcFace (10,500 Traditional/Simplified/Woodblock Han; 51.5k real MTHv2 glyphs + 6 CJK fonts; `98.64%` held-out real Top-1) | INT8 ONNX | **36.8 MB** |
| **Vyutpatti-BiLM-v4 + Han-Ngram-v4.3** | 6L 384d Joint Bidirectional Masked Transformer (13.08M) + Tangut 5-gram + Classical/MTHv2 Han 5-gram | INT8 ONNX + NPZ | **34.0 MB** |
| **Vyutpatti-Line-v3.3** | Unified 7-Modality Real-PDF & Border-Robust SVTR-CTC (IPA / Rhyme / IAST / Leipzig, 11,867 tokens) | INT8 ONNX | **19.5 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **100% Clean-Room (`~/.vyutpatti-ocr`)** | **CPU ONNX** | **~266.3 MB** |
| **Vyutpatti-Tangut-DocVLM-7B-v3** *(optional GPU)* | `Qwen2.5-VL-7B-Instruct` ViT+LLM LoRA `r=64` (supports `--docvlm-hybrid`) | PEFT Safetensors | **787 MB** |

Cold-start CPU load time for the complete v4.5 pure-CPU stack: **~0.29 s** (Apple Silicon / x86 CPU).

### 2. Strictly Read-Only `FlagRain/TangutOCR-Bench` Progression (Zero Benchmark Data in Training or LM)

Evaluated apples-to-apples across all 8 subsets (576 stratified rows via `scripts/eval_tangutocr_bench.py`, `eval_reports/tangutocr_bench_v4_5_eval.json`), plus full 1,085-row `zzz_typeset` (`eval_reports/line_v3_4_expanded_han_eval.json`) and full 7,590-row vertical evaluation (`eval_reports/line_hist_v4_5_eval.json`), with strict 5-gram & exact-span leak filtering excluding all benchmark texts from training and LMs:

| Metric / Subset | `v3.3` Baseline | `v4.3` Cascade | `v4.4` Cascade | **`v4.5` Tri-Branch Dual-Script Cascade** | Total Gain vs `v3.3` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vertical Tangut Macro Acc.** | `42.39%` | `86.98%` | `86.98%` | **`88.33%`** | **`+45.94 pts`** |
| **Tangut Micro Acc.** | `40.20%` | `87.22%` | `87.17%` | **`88.20%`** | **`+48.00 pts`** |
| **Han Micro Acc.** | `39.84%` | `68.41%` | `86.12%` | **`88.33%`** | **`+48.49 pts`** |
| **Overall CER** | `56.08%` | `15.71%` | `13.94%` | **`12.77%`** | **`-43.31 pts`** |
| **Overall Exact Match** | `7.99%` | `38.19%` | `40.62%` | **`47.74%`** | **`5.97×`** |
| `jinglu` (Ming woodblock) | `40.67%` | `93.36%` | `93.36%` | **`95.22%`** (`4.93%` CER) | **`+54.55 pts`** |
| `luo_preface` (woodblock) | `60.89%` | `93.95%` | `93.95%` | **`95.16%`** (`5.24%` CER) | **`+34.27 pts`** |
| `jingang` (concertina sutra) | `49.37%` | `91.92%` | `91.92%` | **`94.43%`** (`5.57%` CER, `70.0%` ex) | **`+45.06 pts`** |
| `zzz_wb` (Tg / Han) | `46.22% / 1.28%` | `88.24% / 58.97%` | `88.24% / 58.97%` | **`91.60% / 64.10%`** (`62.5%` exact) | **`+45.38 pts` Tg / Han `50×`** |
| `luo_glossary` (Tg / Han) | `47.62% / 0.00%` | `87.62% / 72.09%` | `87.62% / 72.09%` | **`89.52% / 80.23%`** (`72.5%` exact) | **`+41.90 pts` Tg / Han `80.2%`** |
| `gaowang` (Ming woodblock) | `34.87%` | `83.20%` | `83.20%` | **`84.63%`** (`19.49%` CER) | **`+49.76 pts`** |
| `suijin741` (regular manuscript) | `17.07%` | `70.60%` | `70.60%` | **`67.78%`** (`33.25%` CER) | **`+50.71 pts` (3.97×)** |
| `zzz_typeset` (Tg / Han) | `100.0% / 59.16%` | `100.0% / 69.67%` | `98.02% / 96.10%` | **`98.02% / 96.10%`** (`9.16%` CER, `50.0%` ex) | **`+36.94 pts` Han (`-13.7` CER)** |
| **Non-Text Border FPR** (`Line-H-v4.4` & `Hist-V-v4.5`) | `0.42%` | `0.00%` | `0.00%` | **`0.00%`** (`0/200`) | **Zero border hallucinations** |

### 3. Real-PDF Academic Multi-Script & CASS Interlinear Table Benchmark (`Line-v3.3` / `v3.2`, 7,442–7,546 Crops)

| Modality (Held-Out Real PDF Crops) | `v3.2` CER / Exact | `v3.3` CER / Exact |
| :--- | :---: | :---: |
| **Overall (Real-PDF 7 modalities)** | **`1.31%` / `96.12%`** | `2.12%` / `94.04%` |
| **Sofronov Rhyme Codes (`rhyme`)** | `0.04%` / `99.83%` | **`0.00%` / `100.00%`** |
| **Sanskrit IAST (`iast`)** | `0.29%` / `98.40%` | **`0.06%` / `99.58%`** |
| **Gong / Sofronov IPA (`ipa`)** | **`0.85%` / `96.27%`** | `1.08%` / `96.13%` |
| **Tangut Horizontal (`tangut`)** | **`0.69%` / `98.67%`** | `2.26%` / `95.99%` |
| **Tangut Vertical (`tangut_v`)** | **`0.00%` / `100.00%`** | `0.41%` / `96.74%` |
| **Border & Neighbor-Bleed Positive Lines (500 crops)** | `7.87%` / `72.6%` | **`2.16%` / `91.6%`** |
| **Non-Text Paper-Border / Spine Rejection (240 crops)** | `67.9%` FPR | **`0.42%` FPR (`99.58%` TNR)** |

### 4. Whole-Page `Vyutpatti-Tangut-DocVLM-7B-v3` & Historical Manuscript Glyphs (`Glyph-v4.2` + `BiLM-v4`)

| Benchmark (Strictly Held-Out / Blind) | Metric | Result |
| :--- | :--- | :---: |
| **Whole-Page `DocVLM-7B-v3`** (36 unseen academic PDFs) | Overall / IPA-IAST / CASS4 / Dhāraṇī3 CER | **`6.07%` / `0.86%` / `1.97%` / `1.32%`** |
| **Unseen 12th-Century Woodblock Pages** (`Glyph-v4.2`, 1,355 held-out glyphs) | Top-1 / Top-5 / Top-24 | **`93.58%` / `98.23%` / `99.41%`** *(up from `49.30%`)* |
| **Strictly Blind Khara-Khoto `Tang. 5116`** (`Glyph-v4.2` raw visual, 848 glyphs) | Top-1 / Top-5 / Top-24 | **`60.73%` / `79.48%` / `89.27%`** *(up from `51.53%`)* |
| **`BiLM-v4` Bidirectional LM** (6L 13.08M, 652k leak-filtered corpus) | Val PPL / `Tang. 5116` & `Tang. 2892` Rescore Gain | **`35.07` PPL** / **`+10.73 pts` & `+14.02 pts`** |

---

## Installation & Quick Start

```bash
pip install vyutpatti-tangut-ocr
# Or editable from source:
pip install -e .

# Optional GPU extras (for Hybrid DocVLM-7B-v3 & VLM-OCR-3B):
# pip install -e ".[vlm]"
# pip install -e ".[llm]"   # Optional 4B causal LLM rescorer
```

### 1. Download Clean-Room v4.5 Pure-CPU Weights (~266.3 MB from Hugging Face)

```bash
vyutpatti-ocr-download
# Weights are stored in ~/.vyutpatti-ocr/ (override with VYUTPATTI_OCR_HOME)
```

### 2. General Tangut Page, Line, Glyph, Hybrid DocVLM & Lacuna Restoration CLI (`vyutpatti-ocr`)

```bash
# Auto-deskew + vertical (R→L) or horizontal (T→B) page OCR with 3-stage cascade (default ON)
vyutpatti-ocr folio.png --mode page --out folio.json

# Export a multi-page PDF or image directly to compilable, layout-preserving XeLaTeX (`.tex`)
vyutpatti-ocr --pdf monograph.pdf --pages 1-5 --format tex --out monograph.tex

# Hybrid GPU DocVLM-7B: injects pure-CPU specialist Tangut anchors into whole-page DocVLM -> `.tex`
vyutpatti-ocr --pdf monograph.pdf --pages 1-3 --docvlm-hybrid --docvlm-mode auto --format tex --out docvlm.tex

# Read a single vertical historical woodblock/manuscript column (auto-routes to 96px Historical-V-v4 + cascade)
vyutpatti-ocr column.png --mode line --direction v --script tangut

# Read a single glyph with Top-24 candidates + 402 Tangut IDS radical predictions
vyutpatti-ocr glyph.png --mode glyph

# Restore missing/damaged characters (`□`) using 6-layer BiLM-v4 joint bidirectional attention
vyutpatti-ocr --mode restore --restore-text "𗼇𘂜□𗢳𗖵"
```

### 3. CASS Interlinear Table OCR (`vyutpatti-table-ocr`), Active-Learning Flywheel (`vyutpatti-feedback`) & Unified Benchmark

```bash
# Extract Leipzig gloss blocks + interactive Red/Yellow/Green QA Audit HTML from a PDF
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format gloss --out out.md --audit-html audit.html
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format tex --out out.tex

# Inspect or export deduplicated, leak-filtered active-learning feedback manifests
vyutpatti-feedback --feedback-root ~/.vyutpatti-ocr/feedback --export verified_public.jsonl

# Run the strictly read-only TangutOCR-Bench benchmark harness
python scripts/eval_tangutocr_bench.py --cascade --jobs 4
```

### 4. Python API

```python
from pathlib import Path
from PIL import Image
from vyutpatti_tangut_ocr import VyutpattiOCREngine, export_page_results_to_tex
from vyutpatti_tangut_ocr.engine_v3 import imread_gray
from vyutpatti_tangut_ocr.vlm_tier2 import VyutpattiDocVLMv3

# Pure-CPU v4.0 (~131 MB INT8 ONNX, 0.24s cold load, auto-deskew + 3-stage cascade)
engine = VyutpattiOCREngine()
page = engine.read_page(imread_gray(Path("folio.png")), use_cascade=True)
tex_flow = export_page_results_to_tex([page], layout_mode="flow")

# Bidirectional lacuna restoration via 6-layer BiLM-v4
print(engine.restore_lacunae("𗼇𘂜□𗢳𗖵", top_k=5))

# Optional GPU Hybrid DocVLM-7B (CPU specialist Tangut anchors + VLM layout/IPA/XeLaTeX)
docvlm = VyutpattiDocVLMv3()
compilable_tex = docvlm.read_page_hybrid_tex(Image.open("cass_table_page.png"), engine, mode="cass4")
```

---

## Testing

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

---

## Acknowledgments / 致謝

- Early v1/v2 prototyping drew inspiration from the open-source MIT-licensed [FlagRain/tangut-mixocr](https://github.com/FlagRain/tangut-mixocr) project, and our read-only cross-engine benchmark harness evaluates against the public [FlagRain/TangutOCR-Bench](https://huggingface.co/datasets/FlagRain/TangutOCR-Bench) dataset with strict 5-gram anti-leakage separation. Starting from **v3.0**, `Vyutpatti-Tangut-OCR` is a 100% independent clean-room codebase and model suite with no third-party OCR code or weights bundled or required.
- Structural supervision, multi-font training, and 12th-century Tangut woodblock glyph adaptation (`v4.2`) gratefully utilize open scholarly resources from **Andrew West (BabelStone)** (`TangutIDS.txt`, `BabelStoneTangutWenhai.ttf`, public BabelStone cursive specimens, and public-domain *Tongyin* A/B/D & *Wenhai* woodblock folio lookup indexes), the **Unicode Consortium** (`TangutSources.txt`, Unicode 16.0 Tangut block), **Google Noto** (`Noto Serif Tangut`, `Noto CJK`, `Noto Serif/Sans`), **Tangut Yinchuan**, **Tangut N4694**, **Arphic (`UMing`/`UKai`)**, **cwTeX**, **SIL International** (`Charis SIL`, `Doulos SIL`, `Gentium Plus`, `Andika`), **Linux Libertine**, **EB Garamond**, **DejaVu**, and **Liberation**.
- Phonological reconstruction lookup tables follow the established systems of **Gong Hwang-cherng (龔煌城)**, **Gong Xun (龔勳)**, and **M. V. Sofronov**.
- Historical woodblock Chinese column & glyph adaptation (`Vyutpatti-Line-Historical-V-v4.1/v4.2`) gratefully utilizes the academic-research **MTHv2** (*Tripitaka Koreana in Han* / *Multiple Tripitaka in Han*) dataset released by **HCIILAB, South China University of Technology** (Ma et al., ICFHR 2020), strictly holding out 10% of pages.
- `Vyutpatti-Tangut-DocVLM-7B-v3` builds on **Qwen2.5-VL-7B-Instruct** (Apache-2.0) via PEFT LoRA fine-tuning.

## License

MIT License — see [LICENSE](LICENSE).
