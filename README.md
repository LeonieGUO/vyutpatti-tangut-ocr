# Vyutpatti-Tangut-OCR v4.2

**100% Clean-Room, Multi-Script Historical & Philological Tangut (西夏文) OCR Suite**
**多文字西夏文歷史刻本／寫本與語言學對譯表 OCR 引擎（1.4 萬真實 12 世紀雕版西夏字頭實訓 `Glyph-v4.2` × `Line-Historical-V-v4.2`、4.5 萬列 MTHv2 刻本漢文、96px Stride-4 文字帶歸一化、三級級聯解碼、6 層雙向語言模型 `BiLM-v4`、自動糾偏版面、混合式 `DocVLM-7B` 專家西夏注入、主動學習飛輪與獨立 XeLaTeX 匯出）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU ONNX on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--ocr-yellow)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr)
[![DocVLM-7B on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--docvlm--7b--v3-orange)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](pyproject.toml)

`Vyutpatti-Tangut-OCR v4.2` is a fully independent, clean-room OCR suite engineered specifically for **Tangut philology, Khara-Khoto (黑水城) woodblock & brushed manuscripts, bilingual Tangut–Han editions, academic monographs, dictionaries, and CASS four-line / three-line interlinear tables (社科院「四行對譯法」／陀羅尼「三行對譯表」)**.

All core pure-CPU neural models (`Vyutpatti-Glyph-v4.2`, `Vyutpatti-Line-v3.3`, `Vyutpatti-Line-Historical-V-v4.2`, `Vyutpatti-BiLM-v4`) are trained from scratch by Vyutpatti, exported to compact **INT8 ONNX (~176.6 MB total pure-CPU suite, 0.22 s cold load)**, and run fast on **pure CPU** with zero PyTorch requirement — paired with optional GPU **Hybrid Whole-Page `Vyutpatti-Tangut-DocVLM-7B-v3`** (`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`) and lightweight line proofreader (`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`).

### What's New in v4.2 — Real 12th-Century Woodblock Tangut Adaptation (14,146 Verified Headwords Across 5,649 Chars), `Glyph-v4.2` & `Line-Historical-V-v4.2`
1. **Real 12th-Century Tangut Woodblock Harvest (Strictly Zero-Overlap with `TangutOCR-Bench`)**:
   - Aligned and verified **14,146 real 12th-century woodblock Tangut glyphs** spanning **5,649 unique Unicode Tangut characters (91.5% of the entire 6,176-char block)** across **470 historical pages / 2,905 columns** of public-domain *Tongyin* (《同音》甲/乙/丁種) & *Wenhai* (《文海》平/雜類) woodblock facsimiles indexed on Andrew West's BabelStone — holding out 10% of pages (`1,355` unseen-page glyphs) strictly for validation and keeping **zero textual or visual overlap** with `FlagRain/TangutOCR-Bench`.
2. **`Vyutpatti-Glyph-v4.2` (Radical-Aware ConvNeXt + ArcFace, 6,176 Tangut + 402 IDS)**:
   - Continually adapted on **12,791 real 12th-century woodblock Tangut glyphs** + 4 open Tangut fonts + brushed/cursive specimens.
   - Skyrockets **unseen 12th-century woodblock page Top-1 from `49.30%` → `93.58%` (`+44.28 pts`, Top-5 `98.23%`, Top-24 `99.41%`)**, while simultaneously lifting strictly blind Khara-Khoto brushed manuscript **`Tang. 5116` Top-1 from `51.53%` → `60.73%` (`+9.20 pts`, Top-5 `79.48%`, Top-24 `89.27%`)**.
3. **`Vyutpatti-Line-Historical-V-v4.2` (48.71 MB Pure-CPU INT8 ONNX, 96 px Stride-4 + TextBand + EMA)**:
   - Combines **12,791 real 12th-century woodblock Tangut glyphs** stitched dynamically into authentic vertical woodblock & bilingual columns with **44,919 real MTHv2 Tripitaka vertical Han columns + 54,049 real MTHv2 Han glyphs**, Stride-4 3-Strip BiLSTM+Transformer, percentile text-band cropping, and EMA smoothing (`decay=0.999`) across **16,713 unified tokens** (`6,176` Tangut + `10,500` Han).
   - Maintains **`0.00%` Negative Border False Positive Rate** (`0/200`) and propels strictly zero-leakage read-only **`FlagRain/TangutOCR-Bench`** 3-stage cascade accuracy from `v3.3` **`42.39%` → `v4.0` `59.24%` → `v4.1` `67.98%` → `v4.2` `85.86%` (`+43.47 pts` vs `v3.3`, `+17.88 pts` in `v4.2` alone)** Vertical Tangut Macro Accuracy (**`86.55%` Tangut Micro**), slashing overall CER from **`56.08%` → `16.81%`** (**`-39.27 pts`**) and boosting exact line match to **`36.11%` (`4.52×` vs `v3.3`)**!
   - Breaks **92–93.5%** on major historical woodblock classics (**`luo_preface` `93.55%` / `6.85%` CER**, **`jingang` `93.17%` / `7.17%` CER**, **`jinglu` `92.24%` / `7.84%` CER**), jumps **`zzz_wb` Tangut `55.46% → 84.87%` (`+29.41 pts`, full 4,053-row Han `58.00%`)**, **`luo_glossary` `85.71%` Tg / `66.28%` Han (`58.75%` exact)**, **`gaowang` `82.41%`**, and more than doubles handwritten **`suijin741` `33.50% → 69.06%` (`+35.56 pts`)** while preserving **`100.0%`** typeset Tangut!
4. **3-Stage Cascade (`Line-v4.2` → Batched `Glyph-v4.2` → `BiLM-v4`), Auto-Deskew Layout (`±6°`), Hybrid `DocVLM-7B` (`--docvlm-hybrid`), XeLaTeX Export & Active-Learning Flywheel (`vyutpatti-feedback`)**:
   - Unites Stride-4 Viterbi alignment (`recognize_with_alignment`) → batched **`Glyph-v4.2`** verification → 6-layer **`BiLM-v4`** (PPL `35.07`, 652k strictly leak-filtered chars) with automatic deskewing, CPU-anchored `DocVLM-7B` hybrid decoding, compilable XeLaTeX output, and privacy-scoped (`public`/`private`) active learning.

---

## Architecture Overview (v4.2 Clean-Room Stack)

```text
Input Scan / PDF (Woodblock, Brushed Manuscript, or Academic Interlinear Monograph)
 │
 ├──► [1] Clean-Room Auto-Deskew Layout & Table Engine (`layout_v3.py`, `cass_grid.py`)
 │      • Automatic skew estimation (±6° deskew) + vertical (R→L) vs horizontal (T→B) segmentation
 │      • Horizontal frame-rule suppression, border/spine rejection, & CASS interlinear table parser
 │
 ├──► [2] Dual-Branch Line Recognition + Upright CTC Alignment (`line_v3.py`)
 │      ├── Vyutpatti-Line-Historical-V-v4.2 (48.7 MB INT8 ONNX · 96px Stride-4 3-Strip BiLSTM+Transformer)
 │      │     • Real 12th-c. Woodblock Tangut (12.8k) + MTHv2 Han (44.9k cols / 54k glyphs) · 0.00% Neg FPR
 │      └── Vyutpatti-Line-v3.3 (19.5 MB INT8 ONNX · Unified 7-Modality Real-PDF SVTR-CTC)
 │            • Modern monographs & tables: Tangut · Han · Gong/Sofronov IPA · Rhyme · IAST · Leipzig
 │
 ├──► [3] Batched Low-Confidence Verification (`Vyutpatti-Glyph-v4.2`, 73.5 MB INT8/FP32-Conv ONNX)
 │      • Radical-Aware ConvNeXt + ArcFace (6,176 Unicode 16.0 Tangut + 402 IDS, 93.58% unseen woodblock Top-1)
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

## Benchmarks (Verified Clean-Room v4.2, Strictly Zero-Leakage)

### 1. Weight Footprint & CPU Load Speed

| Component | Architecture | Format | Size |
| :--- | :--- | :--- | ---: |
| **Vyutpatti-Line-Historical-V-v4.2** | 96px Stride-4 TextBand 3-Strip CNN + 2L BiLSTM + 2L Transformer + EMA (16,713 tokens; real 12th-c. woodblock Tangut + MTHv2 Han) | INT8 ONNX | **48.7 MB** |
| **Vyutpatti-Glyph-v4.2** | Radical-Aware ConvNeXt + ArcFace (6,176 Tangut + 402 IDS; real 12th-c. woodblock Tangut adapted) | INT8 ONNX | **73.5 MB** |
| **Vyutpatti-BiLM-v4** | 6L 384d Joint Bidirectional Masked Transformer (13.08M) + Kneser-Ney 5-gram | INT8 ONNX + NPZ | **26.9 MB** |
| **Vyutpatti-Line-v3.3** | Unified 7-Modality Real-PDF & Border-Robust SVTR-CTC (11,867 tokens) | INT8 ONNX | **19.5 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **100% Clean-Room (`~/.vyutpatti-ocr`)** | **CPU ONNX** | **~176.6 MB** |
| **Vyutpatti-Tangut-DocVLM-7B-v3** *(optional GPU)* | `Qwen2.5-VL-7B-Instruct` ViT+LLM LoRA `r=64` (supports `--docvlm-hybrid`) | PEFT Safetensors | **787 MB** |

Cold-start CPU load time for the complete v4.2 pure-CPU stack: **0.22 s** (Apple Silicon / x86 CPU).

### 2. Strictly Read-Only `FlagRain/TangutOCR-Bench` Progression (Zero Benchmark Data in Training or LM)

Evaluated apples-to-apples across all 8 subsets (576 stratified rows via `scripts/eval_tangutocr_bench.py`, `eval_reports/tangutocr_bench_v4_2_eval.json`), plus full 7,590-row vertical evaluation (`eval_reports/line_hist_v4_2_eval.json`), with strict 5-gram & exact-span leak filtering excluding all benchmark texts from training and `BiLM-v4`:

| Metric / Subset | `v3.3` Baseline | `v4.0` Cascade | `v4.1` Cascade | **`v4.2` Full 3-Stage Cascade** | Total Gain vs `v3.3` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Vertical Tangut Macro Acc.** | `42.39%` | `59.24%` | `67.98%` | **`85.86%`** | **`+43.47 pts`** |
| **Tangut Micro Acc.** | `40.20%` | `60.09%` | `69.25%` | **`86.55%`** | **`+46.35 pts`** |
| **Han Micro Acc.** | `39.84%` | `48.49%` | `58.75%` | **`59.36%`** | **`+19.52 pts`** |
| **Overall CER** | `56.08%` | `40.84%` | `30.83%` | **`16.81%`** | **`-39.27 pts`** |
| **Overall Exact Match** | `7.99%` | `12.50%` | `19.10%` | **`36.11%`** | **`4.52×`** |
| `luo_preface` (woodblock) | `60.89%` | `86.69%` | `91.53%` | **`93.55%`** (`6.85%` CER) | **`+32.66 pts`** |
| `jingang` (concertina sutra) | `49.37%` | `73.38%` | `81.57%` | **`93.17%`** (`7.17%` CER) | **`+43.80 pts`** |
| `jinglu` (Ming woodblock) | `40.67%` | `65.97%` | `77.54%` | **`92.24%`** (`7.84%` CER) | **`+51.57 pts`** |
| `gaowang` (Ming woodblock) | `34.87%` | `50.87%` | `67.67%` | **`82.41%`** (`20.76%` CER) | **`+47.54 pts`** |
| `luo_glossary` (Tg / Han) | `47.62% / 0.00%` | `53.33% / 22.09%` | `68.57% / 67.44%` | **`85.71% / 66.28%`** (`58.75%` exact) | **`+38.09 pts` Tg / Han `66.3%`** |
| `zzz_wb` (Tg / Han) | `46.22% / 1.28%` | `53.78% / 32.05%` | `55.46% / 47.44%` | **`84.87% / 52.56%`** (full 4,053-row Han **`58.00%`**) | **`+38.65 pts` Tg / Han `41×`** |
| `suijin741` (regular manuscript) | `17.07%` | `30.68%` | `33.50%` | **`69.06%`** (`31.45%` CER) | **`+51.99 pts` (4.05×)** |
| `zzz_typeset` (Tg / Han) | `100.0% / 59.16%` | `100.0% / 59.16%` | `100.0% / 59.16%` | **`100.0% / 59.16%`** | **100% Tangut preserved** |
| **Non-Text Border FPR** (`Line-Hist-V-v4.2`) | `0.42%` | `0.00%` | `0.00%` | **`0.00%`** (`0/200`) | **Zero border hallucinations** |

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
- Structural supervision, multi-font training, and 12th-century Tangut woodblock glyph adaptation (`v4.2`) gratefully utilize open scholarly resources from **Andrew West (BabelStone)** (`TangutIDS.txt`, `BabelStoneTangutWenhai.ttf`, public BabelStone cursive specimens, and public-domain *Tongyin* A/B/D & *Wenhai* woodblock folio lookup indexes), the **Unicode Consortium** (`TangutSources.txt`, Unicode 16.0 Tangut block), **Google Noto** (`Noto Serif Tangut`, `Noto CJK`, `Noto Serif/Sans`), **Tangut Yinchuan**, **Tangut N4694**, **Arphic (`UMing`/`UKai`)**, **cwTeX**, **SIL International** (`Charis SIL`, `Doulos SIL`, `Gentium Plus`, `Andika`), **Linux Libertine**, **EB Garamond**, **DejaVu**, and **Liberation**.
- Phonological reconstruction lookup tables follow the established systems of **Gong Hwang-cherng (龔煌城)**, **Gong Xun (龔勳)**, and **M. V. Sofronov**.
- Historical woodblock Chinese column & glyph adaptation (`Vyutpatti-Line-Historical-V-v4.1/v4.2`) gratefully utilizes the academic-research **MTHv2** (*Tripitaka Koreana in Han* / *Multiple Tripitaka in Han*) dataset released by **HCIILAB, South China University of Technology** (Ma et al., ICFHR 2020), strictly holding out 10% of pages.
- `Vyutpatti-Tangut-DocVLM-7B-v3` builds on **Qwen2.5-VL-7B-Instruct** (Apache-2.0) via PEFT LoRA fine-tuning.

## License

MIT License — see [LICENSE](LICENSE).
