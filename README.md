# Vyutpatti-Tangut-OCR v4.8

**100% Clean-Room, Multi-Script Historical & Philological Tangut (西夏文) OCR Suite**
**多文字西夏文歷史刻本／寫本與語言學對譯表 OCR 引擎（無幀移字級雙專家融合三級級聯 × 同形字語境校準 × `Line-Historical-V-v4.8` (17,913 詞表、7 字體含 3 套 BabelStone 古字掃描庫) × `Line-Manuscript-V-v4.8` 細筆寫本專家 × 全新專屬豎排刻本漢字專家 `Line-Han-V-v4.8` (11,700 純漢字詞表) × 學術檢索橫排 `Line-H-v4.7` (`3.53%` CER) × 2.72 萬真實刻本／寫本＋1.75 萬掃描古字 `Glyph-v4.3` (`95.42%` 未見雕版 / `65.68%` 盲測 `Tang. 5116`) × 類別平衡 11,700 漢字 `HanGlyph-v4.4` (`99.12%` Top-1) × 6 層雙向語言模型 `BiLM-v5` (PPL `25.01`) × 古今漢語 5-gram LM、按文獻級隔離的主動學習飛輪、自動糾偏版面、混合式 `DocVLM-7B` 與獨立 XeLaTeX 匯出）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU ONNX on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--ocr-yellow)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr)
[![DocVLM-7B on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--docvlm--7b--v3-orange)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](pyproject.toml)

`Vyutpatti-Tangut-OCR v4.8` is a fully independent, clean-room OCR suite engineered specifically for **Tangut philology, Khara-Khoto (黑水城) woodblock & brushed manuscripts, bilingual Tangut–Han editions, academic monographs, dictionaries, and CASS four-line / three-line interlinear tables (社科院「四行對譯法」／陀羅尼「三行對譯表」)**.

All core pure-CPU neural models (`Vyutpatti-Line-Historical-V-v4.8`, `Vyutpatti-Line-Manuscript-V-v4.8`, `Vyutpatti-Line-Han-V-v4.8`, `Vyutpatti-Line-H-v4.7`, `Vyutpatti-Glyph-v4.3`, `Vyutpatti-HanGlyph-v4.4`, `Vyutpatti-Line-v3.3`, `Vyutpatti-BiLM-v5` + `Han-Ngram-v4.6`) are trained from scratch by Vyutpatti, exported to compact **INT8 ONNX (~362.5 MB total pure-CPU suite, ~0.40 s cold load)**, and run fast on **pure CPU** with zero PyTorch requirement — paired with optional GPU **Hybrid Whole-Page `Vyutpatti-Tangut-DocVLM-7B-v3`** (`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`) and lightweight line proofreader (`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`).

> **v4.8.1 hotfix (Windows / Python 3.10):** fixes `NOT_IMPLEMENTED : Could not find an implementation for ConvInteger(10)` on ONNX Runtime ≤ 1.23. `Line-v3.3` weights are re-encoded to uint8 ConvInteger (bit-identical outputs) and the loader now auto-repairs older local weights — see [Troubleshooting](#troubleshooting).

### What's New in v4.8 — Full 8,675-Row CER `9.09%` (`73.42%` Exact), Tangut Micro `94.72%`, Vertical Tangut Macro `94.39%`
1. **New Public Clean-Room Paleographic & Text Resources (Strictly Work-Isolated from All 9 `TangutOCR-Bench` Subsets)**:
   - **3 Decile-Verified Public-Domain BabelStone Tangut Scan Fonts (`LFW1997`, `KYC2006`, `Sofronov1968`)**: **17,523** real scanned historical & hand-brushed Tangut glyph shapes (`96.8%–99.6%` decile-verified exact Unicode alignment), expanding Tangut font training diversity from 4 digital fonts to **7 fonts**.
   - **Real Khara-Khoto Manuscript & Woodblock Expansions**: `507` clean human-transcribed real vertical manuscript columns (`+48` unseen-page validation) from *Vimalakīrtinirdeśa* (`chiaweilinunil/tangutlines`) yielding **`6,555` CTC Viterbi forced-aligned real manuscript glyphs**; **`7,816` consensus-verified real Vol. 7 Khara-Khoto woodblock & human-stroke glyphs** covering `5,001` distinct Tangut characters from `mkpoli/glyph-atlas-tangut` (CC-BY-SA-4.0 / PD) & `mkpoli/tangut-strokes` (CC-BY-4.0); and `39` public-domain Wikimedia Commons Khara-Khoto scans (`Or.12380/1840`, etc.) — expanding our real Tangut glyph bank to **`27,162` real historical glyphs across `5,726` characters**.
   - **Expanded Work-Isolated `BiLM-v5` Corpus (`721,380` clean Tangut chars)**: Added 21 digitized works from `bjargal/LCDTT-tangut`, clean non-benchmark works & UD sentences from `wjhuah/MiCA`, `tinbreaker/tangut-text`, `Vimalakīrti` train split, and `869` Buddhist lexicon compounds — strictly filtered at both work-level and 5-gram level against all 9 `TangutOCR-Bench` subsets and blind `Tang. 5116`.
2. **`Vyutpatti-BiLM-v5` (14.93 MB INT8 + 13.2 MB 5-gram) & `Vyutpatti-Glyph-v4.3` (73.5 MB INT8)**:
   - `BiLM-v5` cuts validation perplexity by **-29%** (`35.07 → 25.01`, val loss `3.5574 → 3.2192`), lifting blind cursive Top-24 reranking by `+11.56 pts` on `Tang. 5116` and `+15.35 pts` on `Tang. 2892`.
   - `Glyph-v4.3` lifts unseen 12th-c. woodblock Top-1 **`93.58% → 95.42%`** (`+1.84 pts`), unseen-page *Vimalakīrti* Top-1 **`72.65% → 94.14%`** (`+21.49 pts`, Top-24 `99.64%`), and **strictly blind cursive `Tang. 5116` Top-1 `60.73% → 65.68%` (`+4.95 pts`, Top-24 `90.45%`)**!
3. **`Vyutpatti-Line-Historical-V-v4.8` (49.2 MB) & `Vyutpatti-Line-Manuscript-V-v4.8` (48.8 MB, `0.00%` Neg FPR)**:
   - Combined with `Glyph-v4.3` and `BiLM-v5`, lifts full 8,675-row Vertical Tangut Macro **`92.57% → 94.39%` (`+1.82 pts`)** and Overall Tangut Micro **`93.21% → 94.72%` (`+1.51 pts`)**: `suijin741` **`87.05% → 91.42%`** (`+4.37 pts`, CER `14.67% → 8.92%`), `gaowang` **`88.95% → 92.68%`** (`+3.73 pts`, exact `40.0% → 60.0%`), `jingang` **`97.82%`**, `jinglu` **`98.75%`**, and unseen-page *Vimalakīrti* real manuscripts **`86.64% → 94.26%`** (CER `13.36% → 5.74%`, **-57% error reduction**!).
4. **NEW Dedicated Vertical Woodblock Han Specialist `Vyutpatti-Line-Han-V-v4.8` (46.9 MB INT8, 11,700 Han-Only Vocab, `0.00%` Neg FPR)**:
   - Strips out Tangut classes so 100% of classifier capacity focuses on vertical woodblock & hand-engraved Han (`+6.02 pts` raw vertical Han over mixed `Line-Hist-V-v4.8`: `68.67%` vs `62.65%`).
   - Wired via drift-free character-level fusion with boundary-dropped char rescue and conservative-disagreement arbitration (`line_v3.py`, `engine_v3.py`), lifting `zzz_wb` Han **`73.94% → 75.56%`** (`+1.62 pts`), `luo_glossary` Han **`72.32% → 73.34%`** (`+1.02 pts`), and full 8,675-row Overall CER **`10.20% → 9.09%`** (`-1.34 pts` better than `mixocr-v4.9`'s `10.43%`, passing the automated 8,675-row promotion gate with **zero regressions**!).

---

## Architecture Overview (v4.6 Clean-Room Stack)

```text
Input Scan / PDF (Woodblock, Brushed Manuscript, or Academic Interlinear Monograph)
 │
 ├──► [1] Clean-Room Auto-Deskew Layout & Table Engine (`layout_v3.py`, `cass_grid.py`)
 │      • Automatic skew estimation (±6° deskew) + vertical (R→L) vs horizontal (T→B) segmentation
 │      • Horizontal frame-rule suppression, border/spine rejection, & CASS interlinear table parser
 │
 ├──► [2] Tri-Branch Line Recognition + Phase-Calibrated Upright CTC Alignment (`line_v3.py`)
 │      ├── Vyutpatti-Line-Historical-V-v4.6 (48.7 MB INT8 ONNX · 96px Stride-4 Vertical Woodblock & Brush · 0.00% FPR)
 │      ├── Vyutpatti-Line-H-v4.6 (45.9 MB INT8 ONNX · 64px MAX_W=2048 Horizontal Tangut+10.7k Han+Cyrillic+Space · 0.00% FPR)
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

## Benchmarks (Verified Clean-Room v4.8, Strictly Zero-Leakage)

### 1. Weight Footprint & CPU Load Speed

| Component | Architecture | Format | Size |
| :--- | :--- | :--- | ---: |
| **Vyutpatti-Line-Historical-V-v4.8** | 96px Stride-4 TextBand 3-Strip CNN + 2L BiLSTM + 2L Transformer + EMA (17,913 tokens; 7 Tangut fonts incl. 3 public-domain BabelStone Scan Fonts + 27.2k real historical glyphs + 511 real columns + class-balanced short MTHv2 Han; `0.00%` Neg FPR) | INT8 ONNX | **49.2 MB** |
| **Vyutpatti-Line-Manuscript-V-v4.8** | 96px Stride-4 Weak-Column Brushed Regular-Script Specialist (drift-free character-level fusion; 2× scan-font weight + real *Vimalakīrti* & Khara-Khoto columns; `91.51%` raw unseen-page *Vimalakīrti*; `0.00%` Neg FPR) | INT8 ONNX | **48.8 MB** |
| **Vyutpatti-Line-Han-V-v4.8** *(NEW)* | 96px Stride-4 Dedicated Vertical Woodblock & Hand-Engraved Han Specialist (11,700 Han-only vocab, zero Tangut capacity contention; `+6.02 pts` raw vertical Han; boundary-char rescue; `0.00%` Neg FPR) | INT8 ONNX | **46.9 MB** |
| **Vyutpatti-Line-H-v4.7** | 64px `MAX_W=2048` Horizontal Mixed Tangut+Han+Cyrillic+Index (`/`, `①–⑩`, `·`, `□`, `○`)+Space SVTR-CTC (17,346 tokens; `0.00%` Neg FPR; `3.53%` CER on `zzz_typeset`) | INT8 ONNX | **45.9 MB** |
| **Vyutpatti-Glyph-v4.3** | Radical-Aware ConvNeXt + ArcFace (6,176 Tangut + 402 IDS; 126.6k sample bank incl. 17.5k BabelStone scan glyphs + 7.8k Vol. 7 Khara-Khoto woodblock & strokes + 6.6k *Vimalakīrti*; `95.42%` unseen woodblock / `65.68%` blind `Tang. 5116` Top-1) | INT8 ONNX | **73.5 MB** |
| **Vyutpatti-HanGlyph-v4.4** | Class-Balanced ConvNeXt-Tiny + ArcFace (11,700 Traditional/Simplified/Woodblock Han; `max_per_char=18` MTHv2 + 6 CJK fonts; **`99.12%`** held-out real MTHv2 Top-1) | INT8 ONNX | **38.5 MB** |
| **Vyutpatti-BiLM-v5 + Han-Ngram-v4.6** | 6L 384d Joint Bidirectional Masked Transformer (13.08M, 721k clean work-isolated corpus, **PPL `25.01`**) + Tangut 5-gram (13.2 MB) + Classical/Academic Han 5-gram (4.1 MB) | INT8 ONNX + NPZ | **32.2 MB** |
| **Vyutpatti-Line-v3.3** | Unified 7-Modality Real-PDF & Border-Robust SVTR-CTC (IPA / Rhyme / IAST / Leipzig, 11,867 tokens) | INT8 ONNX | **19.5 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **100% Clean-Room (`~/.vyutpatti-ocr`)** | **CPU ONNX** | **~362.5 MB** |
| **Vyutpatti-Tangut-DocVLM-7B-v3** *(optional GPU)* | `Qwen2.5-VL-7B-Instruct` ViT+LLM LoRA `r=64` (supports `--docvlm-hybrid`) | PEFT Safetensors | **787 MB** |

Cold-start CPU load time for the complete v4.8 pure-CPU stack: **~0.40 s** (Apple Silicon / x86 CPU).

### 2. Full `FlagRain/TangutOCR-Bench` Evaluation (All 8,675 Rows / 36,875 Chars, Full-Character Accounting)

Evaluated across **all 8,675 rows** of all 8 subsets via `scripts/eval_tangutocr_bench.py --cascade --gate-baseline eval_reports/tangutocr_bench_v4_7_full_eval.json` (`eval_reports/tangutocr_bench_v4_8_full_eval.json`, **promotion gate PASSED with 0 regressions**; full-character Levenshtein accounting counting OOV and punctuation as errors; read alongside our strictly unseen *Vimalakīrti* `94.26%` / `5.74%` CER and blind `Tang. 5116` `65.68%` evaluations):

| Metric / Subset (Rows) | **`v4.8.0` Full 8,675-Row Cascade** | `v4.7.0` Full 8,675-Row | `v4.6.0` Full 8,675-Row | Reference: `mixocr-v4.9` (Same Scorer) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall CER** | **`9.09%`** | `10.20%` | `13.60%` | `10.43%` |
| **Overall Exact Match** | **`73.42%`** | `70.21%` | `62.70%` | `71.26%` |
| **Vertical Tangut Macro Acc.** | **`94.39%`** | `92.57%` | `92.51%` | `95.25%` |
| **Tangut Micro Acc.** | **`94.72%`** | `93.21%` | `93.03%` | `95.49%` |
| **Han Micro Acc.** | **`83.60%`** | `82.77%` | `79.15%` | `83.45%` |
| `jinglu` (81 rows) | **`98.75%`** (`1.33%` CER, `82.7%` ex) | `97.86%` | `98.01%` | `99.04%` (`1.11%` CER) |
| `jingang` (329 rows) | **`97.82%`** (`2.24%` CER, `82.7%` ex) | `96.63%` | `96.34%` | `97.95%` (`2.18%` CER) |
| `luo_preface` (16 rows) | **`94.35%`** (`5.65%` CER) | `94.76%` | `95.16%` | `94.76%` (`5.24%` CER) |
| `luo_glossary` (2,898 rows, Tg / Han) | **`93.68% / 73.34%`** (`15.60%` CER, `72.4%` ex) | `92.41% / 72.32%` | `92.64% / 67.03%` | `93.88% / 79.72%` (`14.44%` CER) |
| `zzz_wb` (4,053 rows, Tg / Han) | **`92.04% / 75.56%`** (`15.67%` CER, `72.2%` ex) | `90.36% / 73.94%` | `89.98% / 68.17%` | `93.45% / 79.34%` (`14.39%` CER) |
| `gaowang` (95 rows) | **`92.68%`** (`8.26%` CER, `60.0%` ex) | `88.95%` | `88.42%` | `93.21%` (`8.12%` CER) |
| `suijin741` (118 rows) | **`91.42%`** (`8.92%` CER, `37.3%` ex) | `87.05%` | `87.05%` | `94.43%` (`8.40%` CER) |
| `zzz_typeset` (1,085 rows, Tg / Han) | **`99.48% / 97.44%`** (**`3.53%` CER**, **`82.5%` ex**) | `99.54% / 97.44%` (`3.52%` CER) | `98.96% / 96.85%` (`9.65%` CER) | `99.80% / 89.55%` (`9.04%` CER) |
| **Unseen *Vimalakīrti* Real Manuscript** (48 cols) | **`94.26%`** (**`5.74%` CER**, `45.8%` ex) | `86.64%` (`13.36%` CER) | — | — |
| **Non-Text Border FPR** (`Line-H/Hist/Ms/Han-V`) | **`0.00%`** (`0/200`) | `0.00%` | `0.00%` | — |

<details>
<summary>Historical fast-eval progression (576 stratified rows: 80/subset; note <code>luo_glossary</code> &amp; <code>zzz_wb</code> are under-weighted relative to the 8,675-row full set)</summary>

| Metric (576-Row Stratified) | `v3.3` Baseline | `v4.4` Cascade | `v4.5` Cascade | `v4.6.0` Cascade |
| :--- | :---: | :---: | :---: | :---: |
| Vertical Tangut Macro Acc. | `42.39%` | `86.98%` | `88.33%` | `93.66%` |
| Han Micro Acc. | `39.84%` | `86.12%` | `88.33%` | `89.13%` |
| Overall CER | `56.08%` | `13.94%` | `12.77%` | `8.15%` |

</details>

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
# pip install -e ".[compat]" # Auto-repair INT8 weights for onnxruntime <= 1.23 (Python 3.10)
```

### 1. Download Clean-Room v4.8 Pure-CPU Weights (~362.5 MB from Hugging Face)

```bash
vyutpatti-ocr-download
# Weights are stored in ~/.vyutpatti-ocr/ (override with VYUTPATTI_OCR_HOME)
```

### Troubleshooting

**`NOT_IMPLEMENTED : Could not find an implementation for ConvInteger(10) node with name '/core/cnn/cnn.0/conv1/Conv_quant'`**

Cause: the old `line_v3` INT8 weights used signed-int8 `ConvInteger` kernels, which ONNX Runtime only implements from **1.24** on — and ORT 1.24+ ships no wheels for **Python 3.10**, so every Python 3.10 environment (typical Windows/conda setup) is capped at ORT 1.23 and fails. It is not Windows-specific. Fix with any one of:

```bash
git pull && pip install -e .            # v4.8.1+: auto-repairs on load if `onnx` is installed
vyutpatti-ocr-download                  # re-download the patched uint8 line_v3 weights (no extra deps)
pip install onnx && python -m vyutpatti_tangut_ocr.ort_compat   # repair every model in ~/.vyutpatti-ocr in place
# or: use Python >= 3.11 with onnxruntime >= 1.24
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

- Structural supervision, multi-font training, and 12th-century Tangut woodblock & brushed-manuscript adaptation (`v4.2–v4.8`) gratefully utilize open scholarly resources from **Andrew West (BabelStone)** (`TangutIDS.txt`, `BabelStoneTangutWenhai.ttf`, public-domain **BabelStone Tangut Scan Fonts** `LFW1997`/`KYC2006`/`Sofronov1968`, public BabelStone cursive specimens, and public-domain *Tongyin* A/B/D & *Wenhai* woodblock folio lookup indexes), the **Unicode Consortium** (`TangutSources.txt`, `Unihan_Variants.txt`, Unicode 16.0 Tangut block), **Google Noto** (`Noto Serif Tangut`, `Noto CJK`, `Noto Serif/Sans`), **Tangut Yinchuan**, **Tangut N4694**, **Arphic (`UMing`/`UKai`)**, **cwTeX**, **SIL International** (`Charis SIL`, `Doulos SIL`, `Gentium Plus`, `Andika`), **Linux Libertine**, **EB Garamond**, **DejaVu**, and **Liberation**.
- Additional open paleographic & corpus resources introduced in **v4.8** (strictly work-isolated & 5-gram leak-filtered from all `TangutOCR-Bench` subsets): **`chiaweilinunil/tangutlines`** (PACLIC 2026 — *Vimalakīrtinirdeśa* real vertical manuscript columns), **`mkpoli/glyph-atlas-tangut`** (CC-BY-SA-4.0 / PD, IOM RAS Vol. 7 secular Khara-Khoto woodblock glyphs) & **`mkpoli/tangut-strokes`** (CC-BY-4.0 handwritten Tangut stroke trajectories), **`bjargal/LCDTT-tangut`** (Lausanne Corpus of Digital Tangut Texts), **`wjhuah/MiCA`** (non-benchmark texts & UD sentences), **`nkay0/Tangut-rhyme-dictionaries-data`**, **`tinbreaker/tangut-text`**, and public-domain **Wikimedia Commons** Khara-Khoto scans (`Or.12380`, Hermitage, Ningxia/Inner Mongolia Museums, BnF Gallica).
- Phonological reconstruction lookup tables follow the established systems of **Gong Hwang-cherng (龔煌城)**, **Gong Xun (龔勳)**, and **M. V. Sofronov**.
- Historical woodblock Chinese column & glyph adaptation (`Vyutpatti-Line-Historical-V-v4.1/v4.2`) gratefully utilizes the academic-research **MTHv2** (*Tripitaka Koreana in Han* / *Multiple Tripitaka in Han*) dataset released by **HCIILAB, South China University of Technology** (Ma et al., ICFHR 2020), strictly holding out 10% of pages.
- `Vyutpatti-Tangut-DocVLM-7B-v3` builds on **Qwen2.5-VL-7B-Instruct** (Apache-2.0) via PEFT LoRA fine-tuning.

## License

MIT License — see [LICENSE](LICENSE).
