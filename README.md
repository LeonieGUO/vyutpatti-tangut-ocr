# Vyutpatti-Tangut-OCR v4.6.1

**100% Clean-Room, Multi-Script Historical & Philological Tangut (西夏文) OCR Suite**
**多文字西夏文歷史刻本／寫本與語言學對譯表 OCR 引擎（CTC 相位校準三級級聯 × 同形字語境校準 × `Line-Historical-V-v4.6` × 西里爾／彎引號／空格保留橫排 `Line-H-v4.6` × 1.28 萬真實 12 世紀雕版西夏字頭 `Glyph-v4.2` × 5.15 萬真實 MTHv2 刻本漢字 `HanGlyph-v4.3` × 6 層雙向語言模型 `BiLM-v4` × 古今漢語 5-gram LM、按文獻級隔離的主動學習飛輪、自動糾偏版面、混合式 `DocVLM-7B` 與獨立 XeLaTeX 匯出）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU ONNX on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--ocr-yellow)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr)
[![DocVLM-7B on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--docvlm--7b--v3-orange)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](pyproject.toml)

`Vyutpatti-Tangut-OCR v4.6.1` is a fully independent, clean-room OCR suite engineered specifically for **Tangut philology, Khara-Khoto (黑水城) woodblock & brushed manuscripts, bilingual Tangut–Han editions, academic monographs, dictionaries, and CASS four-line / three-line interlinear tables (社科院「四行對譯法」／陀羅尼「三行對譯表」)**.

All core pure-CPU neural models (`Vyutpatti-Line-Historical-V-v4.6`, `Vyutpatti-Line-H-v4.6`, `Vyutpatti-Glyph-v4.2`, `Vyutpatti-HanGlyph-v4.3`, `Vyutpatti-Line-v3.3`, `Vyutpatti-BiLM-v4` + `Han-Ngram-v4.6`) are trained from scratch by Vyutpatti, exported to compact **INT8 ONNX (~263.5 MB total pure-CPU suite, ~0.29 s cold load)**, and run fast on **pure CPU** with zero PyTorch requirement — paired with optional GPU **Hybrid Whole-Page `Vyutpatti-Tangut-DocVLM-7B-v3`** (`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`) and lightweight line proofreader (`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`).

### What's New in v4.6.1 — Homoglyph Normalization, Work-Level Leak Guard & Full 8,675-Row Promotion Gate
1. **Context-Aware Cross-Script Homoglyph Normalization (`engine_v3.py`)**:
   - Eliminates Cyrillic-in-Latin homoglyph leakage in alphanumeric monograph folio citations (`05а2` → `05a2`, `（в22a` → `（B22a`) and normalizes standalone Kangxi radical `囗` → lacuna `□` (while strictly preserving genuine Russian catalog citations `инв. №`, `П.К.Кознов`, and radical discussions like `囗部`).
   - Cuts full 1,085-row `zzz_typeset` CER from `9.65%` → **`7.64%`** (`-2.01 pts`, Exact Match `49.03%` → **`57.88%`**) and full 8,675-row overall CER from `13.60%` → **`12.89%`** with zero regressions across all 8 subsets.
2. **Work-Level Anti-Leakage & Promotion Gate (`feedback_flywheel.py`, `scripts/eval_tangutocr_bench.py`)**:
   - Upgraded the active-learning flywheel from 5-gram filtering to **whole-work + 5-gram isolation** (`DEFAULT_BENCHMARK_WORK_TAGS`), and added `--gate-baseline` (default max allowed per-subset drop `0.3 pts`) on the full **8,675-row** benchmark.
3. **Weak-Column Manuscript Specialist Hook (`v4.6.2`, `line_v3.py`, `engine_v3.py`)**:
   - Added frame-registered CTC posterior fusion (`aux_line`, triggered only when vertical Tangut mean CTC confidence `< 0.85`, leaving high-confidence woodblock columns and Han glosses untouched) ready for optional `Line-Manuscript-V-v4.7` weights.
4. **v4.6 Core Stack (`Line-Historical-V-v4.6`, `Line-H-v4.6`, CTC Phase-Calibrated 3-Stage Cascade)**:
   - Systematic CTC leading-edge phase compensation (`+0.48×step` on 96px vertical columns, `+0.25×step` on 64px horizontal lines) unlocking calibrated Stage-2 `Glyph-v4.2` (`T=0.90`) and `HanGlyph-v4.3` fusion + adjacent-Han cross-script rescue.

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

## Benchmarks (Verified Clean-Room v4.6, Strictly Zero-Leakage)

### 1. Weight Footprint & CPU Load Speed

| Component | Architecture | Format | Size |
| :--- | :--- | :--- | ---: |
| **Vyutpatti-Line-Historical-V-v4.6** | 96px Stride-4 TextBand 3-Strip CNN + 2L BiLSTM + 2L Transformer + EMA (16,713 tokens; 42.6k real short MTHv2 woodblock Han sub-columns + tight 2-char glosses + 12.8k real 12th-c. woodblock Tangut + thin-brush manuscript) | INT8 ONNX | **48.7 MB** |
| **Vyutpatti-Line-H-v4.6** | 64px `MAX_W=2048` Expanded-Han Horizontal Mixed Tangut+Han+Cyrillic+Quotes+Space SVTR-CTC (17,346 tokens; 31 CJK font faces; `0.00%` Neg FPR) | INT8 ONNX | **45.9 MB** |
| **Vyutpatti-Glyph-v4.2** | Radical-Aware ConvNeXt + ArcFace (6,176 Tangut + 402 IDS; phase-calibrated `T=0.90` Stage-2 fusion) | INT8 ONNX | **73.5 MB** |
| **Vyutpatti-HanGlyph-v4.3** | ConvNeXt-Tiny + ArcFace (10,500 Traditional/Simplified/Woodblock Han; 51.5k real MTHv2 glyphs + 6 CJK fonts; `98.64%` held-out real Top-1) | INT8 ONNX | **36.8 MB** |
| **Vyutpatti-BiLM-v4 + Han-Ngram-v4.6** | 6L 384d Joint Bidirectional Masked Transformer (13.08M) + Tangut 5-gram + Classical/Academic Han 5-gram (4.30 MB) | INT8 ONNX + NPZ | **31.2 MB** |
| **Vyutpatti-Line-v3.3** | Unified 7-Modality Real-PDF & Border-Robust SVTR-CTC (IPA / Rhyme / IAST / Leipzig, 11,867 tokens) | INT8 ONNX | **19.5 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **100% Clean-Room (`~/.vyutpatti-ocr`)** | **CPU ONNX** | **~263.5 MB** |
| **Vyutpatti-Tangut-DocVLM-7B-v3** *(optional GPU)* | `Qwen2.5-VL-7B-Instruct` ViT+LLM LoRA `r=64` (supports `--docvlm-hybrid`) | PEFT Safetensors | **787 MB** |

Cold-start CPU load time for the complete v4.6 pure-CPU stack: **~0.29 s** (Apple Silicon / x86 CPU).

### 2. Full `FlagRain/TangutOCR-Bench` Evaluation (All 8,675 Rows / 36,875 Chars, Full-Character Accounting)

Evaluated across **all 8,675 rows** of all 8 subsets via `scripts/eval_tangutocr_bench.py --cascade` (`eval_reports/tangutocr_bench_v4_6_1_full_eval.json`, full-character Levenshtein accounting counting OOV and punctuation as errors; note that because error patterns were inspected across `v4.x` iterations, these numbers should be read alongside our blind `Tang. 5116` & unseen woodblock evaluations below rather than as a strict blind test):

| Metric / Subset (Rows) | **`v4.6.1` Full 8,675-Row Cascade** | `v4.6.0` Full 8,675-Row | Reference: `mixocr-v4.9` (Same Scorer) |
| :--- | :---: | :---: | :---: |
| **Vertical Tangut Macro Acc.** | **`92.51%`** | `92.51%` | `95.25%` |
| **Tangut Micro Acc.** | **`93.03%`** | `93.03%` | `95.49%` |
| **Han Micro Acc.** | **`79.15%`** | `79.15%` | `83.45%` |
| **Overall CER** | **`12.89%`** | `13.60%` | `10.43%` |
| **Overall Exact Match** | **`63.80%`** | `62.70%` | `71.26%` |
| `jinglu` (81 rows) | **`98.01%`** (`2.14%` CER, `72.8%` ex) | `98.01%` | `99.04%` (`1.11%` CER) |
| `jingang` (329 rows) | **`96.34%`** (`3.85%` CER, `72.6%` ex) | `96.34%` | `97.95%` (`2.18%` CER) |
| `luo_preface` (16 rows) | **`95.16%`** (`4.84%` CER, `50.0%` ex) | `95.16%` | `94.76%` (`5.24%` CER) |
| `luo_glossary` (2,898 rows, Tg / Han) | **`92.64% / 67.03%`** (`19.14%` CER) | `92.64% / 67.03%` | `93.88% / 79.72%` (`14.44%` CER) |
| `zzz_wb` (4,053 rows, Tg / Han) | **`89.98% / 68.17%`** (`20.21%` CER) | `89.98% / 68.17%` | `93.45% / 79.34%` (`14.39%` CER) |
| `gaowang` (95 rows) | **`88.42%`** (`13.58%` CER) | `88.42%` | `93.21%` (`8.12%` CER) |
| `suijin741` (118 rows) | **`87.05%`** (`15.35%` CER) | `87.05%` | `94.43%` (`8.40%` CER) |
| `zzz_typeset` (1,085 rows, Tg / Han) | **`98.96% / 96.85%`** (**`7.64%` CER**, `57.9%` ex) | `98.96% / 96.85%` (`9.65%` CER) | `99.80% / 89.55%` (`9.04%` CER) |
| **Non-Text Border FPR** (`Line-H-v4.6` & `Hist-V-v4.6`) | **`0.00%`** (`0/200`) | `0.00%` | — |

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
```

### 1. Download Clean-Room v4.6 Pure-CPU Weights (~263.5 MB from Hugging Face)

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
