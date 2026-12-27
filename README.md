# Vyutpatti-Tangut-OCR v4.1

**100% Clean-Room, Multi-Script Historical & Philological Tangut (西夏文) OCR Suite**
**多文字西夏文歷史刻本／寫本與語言學對譯表 OCR 引擎（96px Stride-4 文字帶歸一化古籍豎排分支、4.5 萬列 MTHv2 刻本漢文實訓、三級級聯解碼、6 層雙向語言模型 `BiLM-v4`、自動糾偏版面、混合式 `DocVLM-7B` 專家西夏注入、主動學習飛輪與獨立 XeLaTeX 匯出）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU ONNX on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--ocr-yellow)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr)
[![DocVLM-7B on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--docvlm--7b--v3-orange)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](pyproject.toml)

`Vyutpatti-Tangut-OCR v4.1` is a fully independent, clean-room OCR suite engineered specifically for **Tangut philology, Khara-Khoto (黑水城) woodblock & brushed manuscripts, bilingual Tangut–Han editions, academic monographs, dictionaries, and CASS four-line / three-line interlinear tables (社科院「四行對譯法」／陀羅尼「三行對譯表」)**.

All core pure-CPU neural models (`Vyutpatti-Glyph-v3.1`, `Vyutpatti-Line-v3.3`, `Vyutpatti-Line-Historical-V-v4.1`, `Vyutpatti-BiLM-v4`) are trained from scratch by Vyutpatti, exported to compact **INT8 ONNX (~131 MB total pure-CPU suite, 0.22 s cold load)**, and run fast on **pure CPU** with zero PyTorch requirement — paired with optional GPU **Hybrid Whole-Page `Vyutpatti-Tangut-DocVLM-7B-v3`** (`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`) and lightweight line proofreader (`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`).

### What's New in v4.1 — Stride-4 96px Text-Band Normalization, Real MTHv2 Woodblock Han (44.9k Cols + 54.0k Glyphs), EMA Smoothing & 3-Stage Cascade
1. **`Vyutpatti-Line-Historical-V-v4.1` (48.71 MB Pure-CPU INT8 ONNX, 96 px Stride-4 + TextBand + EMA)**:
   - Upgrades the dedicated historical vertical branch with **percentile text-band cropping** (`textBand: true` in `line_v3.py`, stripping thin margin ruling lines so characters fill ~74 px inside 96 px + always-on local background normalization), **2× temporal resolution (`STRIDE_W = 4`, 12–16 CTC frames/char)**, **EMA weight smoothing (`decay=0.999`)**, **44,921 real MTHv2 Tripitaka woodblock vertical Han columns + 54,040 real woodblock Han glyphs** (strictly holding out 10% of pages), short 1–3 char vertical gloss synthesis, and anisotropic carved-woodblock / calligraphy augmentation across **16,713 unified tokens** (all **6,176 Unicode 16.0 Tangut** + **10,500 Traditional/Simplified/Historical Han**).
   - Maintains **`0.00%` Negative Border False Positive Rate** (`0/200`) and propels strictly zero-leakage read-only **`FlagRain/TangutOCR-Bench`** full 3-stage cascade accuracy from `v3.3` **`42.39%` → `v4.0` `59.24%` → `v4.1` `67.98%` (`+25.59 pts`)** Vertical Tangut Macro Accuracy (**`luo_preface` `91.53%` / `8.87%` CER**, **`jingang` `81.57%`**, **`jinglu` `77.54%`**, **`gaowang` `67.67%`**, **`luo_glossary` Han `0.00% → 67.44%` / `45.0%` exact**, **`zzz_wb` full 4,053-row Han `53.36%`**, **`zzz_typeset` Tangut `100.0%`**), slashing overall CER from **`56.08%` → `30.83%`** (**`-25.25 pts`**, exact line match **`2.39×`**)!
2. **3-Stage Cascade Decoding (`engine_v3.py`, `line_v3.py` — Default ON)** & **`Vyutpatti-BiLM-v4` (6-Layer 13.08M, PPL `35.07`)**:
   - Unites `Line` Stride-4 Viterbi alignment (`recognize_with_alignment` + per-char Top-12 CTC candidates) → batched **`Vyutpatti-Glyph-v3.1`** low-confidence Tangut verification (402 IDS + ArcFace) → **`Vyutpatti-BiLM-v4`** 5-gram + 2-pass bidirectional masked cloze trained on `652,748` strictly 5-gram leak-filtered Tangut characters.
3. **Auto-Deskew Layout (`±6°`), Hybrid `DocVLM-7B` (`--docvlm-hybrid`), Standalone XeLaTeX Export & Active-Learning Flywheel (`vyutpatti-feedback`)**:
   - Automatic projection-sharpness skew correction, CPU-anchored Tangut injection into `DocVLM-7B`, compilable XeLaTeX output, and privacy-scoped (`public`/`private`) active learning with dual-engine disagreement mining and 5-gram anti-leakage export.

---

## Architecture Overview (v4.0 Clean-Room Stack)

```text
Input Scan / PDF (Woodblock, Brushed Manuscript, or Academic Interlinear Monograph)
 │
 ├──► [1] Clean-Room Auto-Deskew Layout & Table Engine (`layout_v3.py`, `cass_grid.py`)
 │      • Automatic skew estimation (±6° deskew) + vertical (R→L) vs horizontal (T→B) segmentation
 │      • Horizontal frame-rule suppression, border/spine rejection, & CASS interlinear table parser
 │
 ├──► [2] Dual-Branch Line Recognition + Upright CTC Alignment (`line_v3.py`)
 │      ├── Vyutpatti-Line-Historical-V-v4 (48.7 MB INT8 ONNX · 96px 3-Strip BiLSTM+Transformer)
 │      │     • Dedicated vertical woodblock & manuscript branch (6,176 Tangut + 10,500 Han, 0.00% Neg FPR)
 │      └── Vyutpatti-Line-v3.3 (19.5 MB INT8 ONNX · Unified 7-Modality Real-PDF SVTR-CTC)
 │            • Modern monographs & tables: Tangut · Han · Gong/Sofronov IPA · Rhyme · IAST · Leipzig
 │
 ├──► [3] Batched Low-Confidence Verification (`Vyutpatti-Glyph-v3.1`, 28.3 MB INT8 ONNX)
 │      • Radical-Aware ConvNeXt + ArcFace (6,176 Unicode 16.0 Tangut + 402 IDS component logits)
 │      • Re-scores upright sliced low-confidence Tangut characters + ArcFace cursive prototypes
 │
 ├──► [4] Bidirectional Context Rescoring & Lacuna Restoration (`Vyutpatti-BiLM-v4`, 26.9 MB total)
 │      • 6-layer 384d Joint Bidirectional Masked Transformer (14.9 MB INT8) + 5-gram LM (12.0 MB)
 │      • Trained on 652k strictly leak-filtered Tangut chars (PPL 35.07); native `□` restoration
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

## Benchmarks (Verified Clean-Room v4.1, Strictly Zero-Leakage)

### 1. Weight Footprint & CPU Load Speed

| Component | Architecture | Format | Size |
| :--- | :--- | :--- | ---: |
| **Vyutpatti-Line-Historical-V-v4.1** | 96px Stride-4 TextBand 3-Strip CNN + 2L BiLSTM + 2L Transformer + EMA (16,713 tokens) | INT8 ONNX | **48.7 MB** |
| **Vyutpatti-Glyph-v3.1** | Radical-Aware ConvNeXt + ArcFace (6,176 Tangut + 402 IDS) | INT8 ONNX | **28.3 MB** |
| **Vyutpatti-BiLM-v4** | 6L 384d Joint Bidirectional Masked Transformer (13.08M) + Kneser-Ney 5-gram | INT8 ONNX + NPZ | **26.9 MB** |
| **Vyutpatti-Line-v3.3** | Unified 7-Modality Real-PDF & Border-Robust SVTR-CTC (11,867 tokens) | INT8 ONNX | **19.5 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **100% Clean-Room (`~/.vyutpatti-ocr`)** | **CPU ONNX** | **~131.4 MB** |
| **Vyutpatti-Tangut-DocVLM-7B-v3** *(optional GPU)* | `Qwen2.5-VL-7B-Instruct` ViT+LLM LoRA `r=64` (supports `--docvlm-hybrid`) | PEFT Safetensors | **787 MB** |

Cold-start CPU load time for the complete v4.1 pure-CPU stack: **0.22 s** (Apple Silicon / x86 CPU).

### 2. Strictly Read-Only `FlagRain/TangutOCR-Bench` Progression (Zero Benchmark Data in Training or LM)

Evaluated apples-to-apples across all 8 subsets (576 stratified rows via `scripts/eval_tangutocr_bench.py`, `eval_reports/tangutocr_bench_v4_1_eval.json`), plus full 7,590-row vertical evaluation (`eval_reports/line_hist_v4_1_eval.json`), with strict 5-gram & exact-span leak filtering excluding all benchmark texts from training and `BiLM-v4`:

| Metric / Subset | `v3.3` Baseline | `v4.0` Full Cascade | **`v4.1` Full 3-Stage Cascade** | Total Gain vs `v3.3` |
| :--- | :---: | :---: | :---: | :---: |
| **Vertical Tangut Macro Acc.** | `42.39%` | `59.24%` | **`67.98%`** | **`+25.59 pts`** |
| **Tangut Micro Acc.** | `40.20%` | `60.09%` | **`69.25%`** | **`+29.05 pts`** |
| **Han Micro Acc.** | `39.84%` | `48.49%` | **`58.75%`** | **`+18.91 pts`** |
| **Overall CER** | `56.08%` | `40.84%` | **`30.83%`** | **`-25.25 pts`** |
| **Overall Exact Match** | `7.99%` | `12.50%` | **`19.10%`** | **`2.39×`** |
| `luo_preface` (woodblock) | `60.89%` | `86.69%` | **`91.53%`** (`8.87%` CER) | **`+30.64 pts`** |
| `jingang` (concertina sutra) | `49.37%` | `73.38%` | **`81.57%`** (`18.66%` CER) | **`+32.20 pts`** |
| `jinglu` (Ming woodblock) | `40.67%` | `65.97%` | **`77.54%`** (`22.91%` CER) | **`+36.87 pts`** |
| `gaowang` (Ming woodblock) | `34.87%` | `50.87%` | **`67.67%`** (`34.23%` CER) | **`+32.80 pts`** |
| `luo_glossary` (Tg / Han) | `47.62% / 0.00%` | `53.33% / 22.09%` | **`68.57% / 67.44%`** (`45.0%` exact) | **Han `0% → 67.44%`** |
| `zzz_wb` (Tg / Han) | `46.22% / 1.28%` | `53.78% / 32.05%` | **`55.46% / 47.44%`** (full 4,053-row Han **`53.36%`**) | **Han `1.3% → 47.4%` (37×)** |
| `suijin741` (regular manuscript) | `17.07%` | `30.68%` | **`33.50%`** | **`+16.43 pts`** |
| `zzz_typeset` (Tg / Han) | `100.0% / 59.16%` | `100.0% / 59.16%` | **`100.0% / 59.16%`** | **100% Tangut preserved** |
| **Non-Text Border FPR** (`Line-Hist-V-v4.1`) | `0.42%` | `0.00%` | **`0.00%`** (`0/200`) | **Zero border hallucinations** |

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

### 4. Whole-Page `Vyutpatti-Tangut-DocVLM-7B-v3` & Historical Manuscript Glyphs (`Glyph-v3.1` + `BiLM-v4`)

| Benchmark (Strictly Held-Out / Blind) | Metric | Result |
| :--- | :--- | :---: |
| **Whole-Page `DocVLM-7B-v3`** (36 unseen academic PDFs) | Overall / IPA-IAST / CASS4 / Dhāraṇī3 CER | **`6.07%` / `0.86%` / `1.97%` / `1.32%`** |
| **Strictly Blind Khara-Khoto `Tang. 5116`** (`Glyph-v3.1` raw visual, 848 glyphs) | Top-1 / Top-5 / Top-24 | **`51.77%` / `71.34%` / `86.20%`** |
| **Unseen BabelStone Cursive Holdout** (71 glyphs) | Top-1 / Top-5 | **`53.52%` / `67.61%`** |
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

### 1. Download Clean-Room v4.0 Pure-CPU Weights (~131 MB from Hugging Face)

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
- Structural supervision and multi-font training gratefully utilize open scholarly resources from **Andrew West (BabelStone)** (`TangutIDS.txt`, `BabelStoneTangutWenhai.ttf`, and public BabelStone cursive specimens), the **Unicode Consortium** (`TangutSources.txt`, Unicode 16.0 Tangut block), **Google Noto** (`Noto Serif Tangut`, `Noto CJK`, `Noto Serif/Sans`), **Tangut Yinchuan**, **Tangut N4694**, **Arphic (`UMing`/`UKai`)**, **cwTeX**, **SIL International** (`Charis SIL`, `Doulos SIL`, `Gentium Plus`, `Andika`), **Linux Libertine**, **EB Garamond**, **DejaVu**, and **Liberation**.
- Phonological reconstruction lookup tables follow the established systems of **Gong Hwang-cherng (龔煌城)**, **Gong Xun (龔勳)**, and **M. V. Sofronov**.
- Historical woodblock Chinese column & glyph adaptation (`Vyutpatti-Line-Historical-V-v4.1`) gratefully utilizes the academic-research **MTHv2** (*Tripitaka Koreana in Han* / *Multiple Tripitaka in Han*) dataset released by **HCIILAB, South China University of Technology** (Ma et al., ICFHR 2020), strictly holding out 10% of pages.
- `Vyutpatti-Tangut-DocVLM-7B-v3` builds on **Qwen2.5-VL-7B-Instruct** (Apache-2.0) via PEFT LoRA fine-tuning.

## License

MIT License — see [LICENSE](LICENSE).
