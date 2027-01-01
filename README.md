<h1 align="center">Vyutpatti-Tangut-OCR</h1>

<p align="center">
  <strong>Independent, pure-CPU open-source OCR suite for Tangut (西夏文), historical woodblock prints, Khara-Khoto manuscripts, bilingual Tangut–Han editions, and philological interlinear tables.</strong>
</p>

<p align="center">
  <a href="#whats-inside">What's inside</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#python-api">Python API</a> ·
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr">Model weights</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr"><img src="https://img.shields.io/badge/HuggingFace-CPU%20ONNX%20v5.1-yellow" alt="CPU ONNX v5.1 on Hugging Face" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3"><img src="https://img.shields.io/badge/HuggingFace-DocVLM--7B--v3-orange" alt="DocVLM-7B-v3 on Hugging Face" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-green" alt="Python 3.10+" /></a>
</p>

---

**Vyutpatti-Tangut-OCR** handles the two core tasks Tangut philology and historical digitization require. **Read primary and modern sources:** vertical Song/Yuan/Ming/Qing and Xixia woodblock prints, brushed and semi-cursive Khara-Khoto (黑水城) manuscripts, mixed Tangut–Han glossaries, and multi-script academic monographs. **Produce structured scholarly output:** Unicode transcriptions, Leipzig interlinear glosses, CASS four-line / three-line academic tables (社科院「四行對譯法」／陀羅尼三行對譯表), bidirectional lacuna restorations (`□`), and compilable standalone XeLaTeX (`.tex`).

All **9 core neural ONNX models** (`~366.6 MB` total, `~0.42 s` cold CPU load) are trained from scratch by Vyutpatti in a 100% independent clean-room codebase. Everything runs locally on standard CPU via ONNX Runtime with zero PyTorch requirement, zero external OCR engine dependencies, and zero telemetry. An optional GPU whole-page vision-language backend (`Vyutpatti-Tangut-DocVLM-7B-v3`) is available for hybrid document layout recovery.

## What's inside

| Area | What you get |
| :--- | :--- |
| **Historical woodblock OCR** | Auto-deskew (±6°), frame-rule & spine-shadow rejection, vertical R→L column segmentation, and 96 px stride-4 recognition for Xixia Tangut and Song/Yuan/Ming/Qing classical woodblock Han (`Line-Historical-V-v4.8`, `Line-Han-V-v5.0`) |
| **Manuscript & cursive OCR** | Dedicated brushed & semi-cursive manuscript branch (`Line-Manuscript-V-v4.9`) paired with Radical-Aware ConvNeXt+ArcFace glyph verification (`Glyph-v5.0`, trained on 36,897 real historical glyphs + 402 IDS radicals) |
| **Defocus stroke restoration** | Sharpness-gated grayscale-domain `StrokeRestore-v5.1` (`4.13 MB` FP32 SE-ResUNet) with Stage-2 restored-ink propagation (`−32.4%` errors on 16 px defocused scans, `0.0%` trigger rate on crisp scans) |
| **Modern & bilingual print** | Horizontal `MAX_W=2048` mixed Tangut + Han + Cyrillic + index recognizer (`Line-H-v4.7`) and 7-modality real-PDF recognizer for IPA, Sofronov rhyme codes, Sanskrit IAST, and Leipzig tags (`Line-v3.3`) |
| **CASS interlinear tables** | Grid/borderless parser (`vyutpatti-table-ocr`) with cross-row Tangut × Gong IPA × Sofronov rhyme × gloss MAP decoding, Red/Yellow/Green HTML QA audit, and `expex`/`gb4e`/Markdown Leipzig export |
| **Context LM & lacuna repair** | 6-layer bidirectional masked Transformer (`BiLM-v5`, PPL `25.01`) + Tangut/Han 5-gram LMs for contextual candidate rescoring and missing-character (`□`) restoration (`--mode restore`) |
| **CLI, Python API & XeLaTeX** | Pure-CPU CLIs (`vyutpatti-ocr`, `vyutpatti-table-ocr`, `vyutpatti-md2tex`, `vyutpatti-feedback`), `--doctor` self-check, active-learning flywheel, and layout-preserving XeLaTeX export |
| **Optional GPU DocVLM-7B** | Hybrid whole-page `Vyutpatti-Tangut-DocVLM-7B-v3` (`--docvlm-hybrid`) combining pure-CPU specialist Tangut anchors with end-to-end academic page Markdown / `.tex` generation |

## Quick start

```bash
pip install vyutpatti-tangut-ocr
# Or editable from source:
git clone https://github.com/LeonieGUO/vyutpatti-tangut-ocr.git && cd vyutpatti-tangut-ocr
pip install -e .

# Download the v5.1 pure-CPU ONNX weights (~366.6 MB) into ~/.vyutpatti-ocr/
vyutpatti-ocr-download

# Verify your Python / ONNX Runtime / model installation
vyutpatti-ocr --doctor
```

Optional extras:

```bash
pip install -e ".[vlm]"     # Hybrid GPU DocVLM-7B-v3 & VLM-OCR-3B
pip install -e ".[llm]"     # Optional 4B causal LLM rescorer
pip install -e ".[compat]"  # Auto-repair INT8 weights on onnxruntime <= 1.23 (Python 3.10)
```

### Common commands

```bash
# Full page OCR (auto-deskew + vertical R→L or horizontal T→B + 3-stage cascade)
vyutpatti-ocr folio.png --mode page --out folio.json

# Export a multi-page PDF or scan directly to compilable standalone XeLaTeX (.tex)
vyutpatti-ocr --pdf monograph.pdf --pages 1-5 --format tex --out monograph.tex

# Read a single vertical historical woodblock or manuscript column
vyutpatti-ocr column.png --mode line --direction v --script tangut

# Read a single glyph with Top-24 candidates + 402 Tangut IDS radical predictions
vyutpatti-ocr glyph.png --mode glyph

# Restore missing/damaged characters (□) with 6-layer bidirectional BiLM-v5
vyutpatti-ocr --mode restore --restore-text "𗼇𘂜□𗢳𗖵"

# Extract CASS four-line / three-line interlinear tables to Leipzig Markdown, LaTeX, and QA HTML
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format gloss --out out.md --audit-html audit.html
vyutpatti-table-ocr --pdf monograph.pdf --pages 1-10 --format tex --out out.tex

# Optional GPU hybrid whole-page OCR (CPU specialist Tangut anchors + DocVLM-7B layout/IPA)
vyutpatti-ocr --pdf monograph.pdf --pages 1-3 --docvlm-hybrid --docvlm-mode auto --format tex --out docvlm.tex

# Export deduplicated, leak-filtered active-learning corrections
vyutpatti-feedback --feedback-root ~/.vyutpatti-ocr/feedback --export verified_public.jsonl
```

### For AI agents & researchers reading this

- **Standalone engine**: `Vyutpatti-Tangut-OCR` (`v5.1.0`) is a fully independent, MIT-licensed pure-CPU ONNX OCR suite trained from scratch. It does **not** wrap, fork, or require any external Tangut OCR engine or weights.
- **Scope**: Supports vertical and horizontal Tangut woodblock prints, brushed and semi-cursive Khara-Khoto manuscripts, bilingual Tangut–Han historical editions, modern multi-script academic PDFs (Tangut, Han, Cyrillic, IPA, Sanskrit IAST, Sofronov rhyme codes), and CASS interlinear tables.
- **Weights & runtime**: 9 CPU ONNX models (`~366.6 MB`, downloaded from [`XiajieGuo/vyutpatti-tangut-ocr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr) into `~/.vyutpatti-ocr/`, override with `VYUTPATTI_OCR_HOME`). Verified out-of-the-box with zero signed-int8 `ConvInteger` errors on Python 3.10–3.14 and ONNX Runtime 1.17–1.32.
- **Primary entrypoints**: `vyutpatti-ocr`, `vyutpatti-table-ocr`, `vyutpatti-md2tex`, `vyutpatti-ocr-download`, `vyutpatti-ocr-repair`, `vyutpatti-feedback`, and Python class `vyutpatti_tangut_ocr.VyutpattiOCREngine`.
- **Evaluation transparency**: Training strictly excludes all benchmark pages, source works, and overlapping 5-grams; because full `TangutOCR-Bench` metrics were also used as regression gates across v4.x–v5.1 iterations, strictly blind unseen-page benchmarks (`Inv. 799`, `Inv. 574`, *Vimalakīrti*, `BlindAncientDoc`, `Tang. 5116`) are reported alongside it.

## Python API

```python
from pathlib import Path
from PIL import Image
from vyutpatti_tangut_ocr import VyutpattiOCREngine, export_page_results_to_tex
from vyutpatti_tangut_ocr.engine_v3 import imread_gray
from vyutpatti_tangut_ocr.vlm_tier2 import VyutpattiDocVLMv3

# Pure-CPU v5.1 (~366.6 MB ONNX, ~0.42s cold load, auto-deskew + 3-stage cascade)
engine = VyutpattiOCREngine()
page = engine.read_page(imread_gray(Path("folio.png")), use_cascade=True)
tex_flow = export_page_results_to_tex([page], layout_mode="flow")

# Bidirectional lacuna restoration via 6-layer BiLM-v5
print(engine.restore_lacunae("𗼇𘂜□𗢳𗖵", top_k=5))

# Optional GPU Hybrid DocVLM-7B (CPU specialist Tangut anchors + VLM layout/IPA/XeLaTeX)
docvlm = VyutpattiDocVLMv3()
compilable_tex = docvlm.read_page_hybrid_tex(Image.open("cass_table_page.png"), engine, mode="cass4")
```

## Architecture

```text
Input Scan / PDF (Woodblock, Brushed/Semi-Cursive Manuscript, or Academic Interlinear Monograph)
 │
 ├──► [1] Auto-Deskew Layout, Defocus Gate & Table Engine (`layout_v3.py`, `stroke_restore_v5.py`, `cass_grid.py`)
 │      • Automatic skew estimation (±6° deskew), horizontal frame-rule suppression & spine/border rejection
 │      • Sharpness-gated grayscale StrokeRestore-v5.1 (4.13 MB FP32 SE-ResUNet) with Stage-2 restored-ink propagation
 │
 ├──► [2] Multi-Specialist Line Recognition + Upright CTC Alignment (`line_v3.py`)
 │      ├── Vyutpatti-Line-Historical-V-v4.8 (49.2 MB INT8 · 96px Stride-4 Vertical Woodblock & Tangut · 0.00% FPR)
 │      ├── Vyutpatti-Line-Manuscript-V-v4.9 (48.7 MB INT8 · 96px Brushed & Semi-Cursive Specialist · 0.00% FPR)
 │      ├── Vyutpatti-Line-Han-V-v5.0        (46.9 MB INT8 · 96px Multi-Dynasty Vertical Woodblock Han · 0.00% FPR)
 │      ├── Vyutpatti-Line-H-v4.7            (45.9 MB INT8 · 64px MAX_W=2048 Horizontal Tangut+Han+Cyrillic · 0.00% FPR)
 │      └── Vyutpatti-Line-v3.3              (19.5 MB INT8 · 7-Modality Real-PDF IPA / Rhyme / IAST / Leipzig)
 │
 ├──► [3] Dual-Script Single-Glyph Verification & Cross-Script Rescue (`glyph_v3.py`, `han_glyph_v4.py`)
 │      ├── Vyutpatti-Glyph-v5.0    (73.5 MB INT8 · Radical-Aware ConvNeXt + ArcFace · 6,176 Tangut + 402 IDS)
 │      └── Vyutpatti-HanGlyph-v5.0 (38.5 MB INT8 · Multi-Dynasty ConvNeXt-Tiny + ArcFace · 11,700 Han)
 │
 ├──► [4] Dual-Script Context Rescoring & Lacuna Restoration (`bilm_v3.py`)
 │      └── Vyutpatti-BiLM-v5 (14.9 MB INT8 6L Masked Transformer · PPL 25.01) + Tangut & Han 5-gram LMs
 │
 ├──► [5] Cross-Row Phonological Joint Decoder & Standalone XeLaTeX (`cass_table_ocr.py`, `tex_exporter.py`)
 │      • Tangut × Gong IPA × Sofronov Rhyme × Gloss MAP verification, Leipzig / expex / gb4e / XeLaTeX
 │
 ├──► [6] Active-Learning Data Flywheel (`feedback_flywheel.py`, `vyutpatti-feedback`)
 │      • Privacy-scoped (`public`/`private`) verified line capture & 5-gram leak-filtered export
 │
 └──► [Optional Tier-2 GPU] Hybrid `Vyutpatti-Tangut-DocVLM-7B-v3` (`vlm_tier2.py`, `--docvlm-hybrid`)
        • Injects pure-CPU specialist Tangut anchors into whole-page DocVLM-7B Markdown / `.tex`
```

## Benchmarks

### 1. Weight footprint & CPU runtime

| Component | Architecture | Format | Size |
| :--- | :--- | :--- | ---: |
| **Vyutpatti-StrokeRestore-v5.1** | BatchNorm-Free SE-ResUNet28 (`1.07M` params; grayscale-domain degradation pairs + multi-scale frozen OCR CNN perceptual loss; `cutoff=0.5105`) | FP32 ONNX | **4.1 MB** |
| **Vyutpatti-Line-Historical-V-v4.8** | 96 px Stride-4 TextBand 3-Strip CNN + 2L BiLSTM + 2L Transformer + EMA (`17,913` tokens; `0.00%` Neg FPR) | INT8 ONNX | **49.2 MB** |
| **Vyutpatti-Line-Manuscript-V-v4.9** | 96 px Stride-4 Brushed & Semi-Cursive Manuscript Specialist (`0.00%` Neg FPR) | INT8 ONNX | **48.7 MB** |
| **Vyutpatti-Line-Han-V-v5.0** | 96 px Stride-4 Multi-Dynasty Vertical Woodblock Han Specialist (`11,738` Han-only vocab; `0.00%` Neg FPR) | INT8 ONNX | **46.9 MB** |
| **Vyutpatti-Line-H-v4.7** | 64 px `MAX_W=2048` Horizontal Mixed Tangut+Han+Cyrillic+Index SVTR-CTC (`17,346` tokens; `0.00%` Neg FPR) | INT8 ONNX | **45.9 MB** |
| **Vyutpatti-Glyph-v5.0** | Radical-Aware ConvNeXt + ArcFace (`6,176` Tangut + `402` IDS; `36,897` real historical glyphs) | INT8 ONNX | **73.5 MB** |
| **Vyutpatti-HanGlyph-v5.0** | Multi-Dynasty ConvNeXt-Tiny + ArcFace (`11,700` Han; `80.3k` real Song/Yuan/Ming/Qing + `MTHv2` glyphs) | INT8 ONNX | **38.5 MB** |
| **Vyutpatti-BiLM-v5 + Han-Ngram-v4.6** | 6L 384d Bidirectional Masked Transformer (`13.08M`, PPL `25.01`) + Tangut 5-gram + Classical Han 5-gram | INT8 ONNX + NPZ | **32.2 MB** |
| **Vyutpatti-Line-v3.3** | Unified 7-Modality Real-PDF & Border-Robust SVTR-CTC (IPA / Rhyme / IAST / Leipzig, `11,867` tokens) | INT8 ONNX | **19.5 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **9 Clean-Room Neural ONNX Models (`~/.vyutpatti-ocr`)** | **CPU ONNX** | **~366.6 MB** |
| **Vyutpatti-Tangut-DocVLM-7B-v3** *(optional GPU)* | `Qwen2.5-VL-7B-Instruct` ViT+LLM LoRA `r=64` (supports `--docvlm-hybrid`) | PEFT Safetensors | **787 MB** |

Cold-start CPU load time for the complete v5.1 pure-CPU stack: **~0.42 s** (Apple Silicon / x86 CPU; verified with zero signed-int8 `ConvInteger` on Python 3.10 + ONNX Runtime 1.23.2 and Python 3.12–3.14 + ONNX Runtime 1.32).

### 2. Full `FlagRain/TangutOCR-Bench` evaluation (all 8,675 rows / 36,875 chars)

Evaluated via `python scripts/eval_tangutocr_bench.py --cascade --unihan-variants woodblock_han_variants_v47.json` (`eval_reports/tangutocr_bench_v5_1_full_eval.json`, `eval_reports/tangutocr_bench_v5_1_defocus16.json`; full-character Levenshtein accounting counting OOV and punctuation as errors). *Training strictly excludes all benchmark pages, source works, and overlapping 5-grams; because full `TangutOCR-Bench` metrics served as regression gates across v4.x–v5.1 iterations, strictly blind unseen-page evaluations are reported separately below.*

| Metric / Subset (Rows) | **`v5.1.0` Full 8,675-Row Cascade** | `v5.0.0` Full 8,675-Row | `v4.9.0` Full 8,675-Row |
| :--- | :---: | :---: | :---: |
| **Overall CER (Strict)** | **`7.91%`** | `7.93%` | `8.90%` |
| **Overall CER (Unihan Variant-Norm)** | **`7.85%`** (`76.81%` ex, `87.15%` Han) | `7.86%` (`76.69%` ex) | `8.59%` |
| **7 Historical Subsets Combined (23,938 ch)** | **`10.29%`** (`2,463` errs) | `10.32%` (`2,470` errs) | `11.80%` (`2,824` errs) |
| **Overall Exact Match** | **`76.58%`** (Unihan **`76.81%`**) | `76.46%` | `73.74%` |
| **Vertical Tangut Macro Acc.** | **`94.53%`** | `94.53%` | `94.34%` |
| **Tangut Micro Acc.** | **`94.85%`** | `94.85%` | `94.80%` |
| **Han Micro Acc.** | **`86.97%`** (Unihan **`87.15%`**) | `86.92%` | `84.11%` |
| `jinglu` (81 rows) | **`98.97%`** (`1.11%` CER, `85.2%` ex) | `98.97%` (`1.11%` CER) | `98.75%` (`1.33%` CER) |
| `jingang` (329 rows) | **`98.06%`** (`1.97%` CER, `85.1%` ex) | `98.06%` (`1.97%` CER) | `97.95%` (`2.07%` CER) |
| `luo_preface` (16 rows) | **`95.16%`** (`4.84%` CER) | `95.16%` (`4.84%` CER) | `94.35%` (`5.65%` CER) |
| `luo_glossary` (2,898 rows, Tg / Han) | **`93.91% / 78.90%`** (`13.06%` CER, `76.1%` ex) | `93.86% / 79.13%` (`13.01%`) | `93.73% / 74.39%` (`15.13%`) |
| `zzz_wb` (4,053 rows, Tg / Han) | **`92.20% / 81.03%`** (`13.14%` CER, `76.2%` ex) | `92.22% / 80.75%` (`13.25%`) | `92.35% / 76.24%` (`15.26%`) |
| `gaowang` (95 rows) | **`92.68%`** (`8.26%` CER, `60.0%` ex) | `92.68%` (`8.26%` CER) | `92.41%` (`8.52%` CER) |
| `suijin741` (118 rows) | `90.74%` (`9.61%` CER) | `90.74%` (`9.61%` CER) | `90.82%` (`9.52%` CER) |
| `zzz_typeset` (1,085 rows, Tg / Han) | **`99.48% / 97.50%`** (`3.50%` CER, `82.5%` ex) | `99.48% / 97.50%` (`3.50%`) | `99.48% / 97.44%` (`3.53%`) |
| **Simulated 16 px Defocus Stress-Test** (576 rows) | **`83.70%` Vert-Tg / `17.89%` CER** (`−32.4%` errs) | `74.53%` / `26.48%` CER | `74.04%` / `27.83%` CER |
| **Non-Text Border FPR** (`Line-H/Hist/Ms/Han-V`) | **`0.00%`** (`0/200`) | `0.00%` | `0.00%` |

### 3. Strictly blind unseen-page, multi-script PDF & DocVLM-7B evaluations

| Strictly Held-Out / Blind Evaluation | Metric | Result |
| :--- | :--- | :---: |
| **Unseen Woodblock `IOM RAS Inv. 799`** (3 blind folios, 31 cols) | Full-cascade Char Acc. / CER / Exact | **`100.00%` / `0.00%` / `31/31`** |
| **Unseen Semi-Cursive `IOM RAS Inv. 574`** (4 blind plates, 32 cols) | Full-cascade Char Acc. / CER (`v5.1` · `v4.9`) | **`93.23%` (`6.77%` CER)** · `94.52%` (`6.63%`) |
| **Unseen *Vimalakīrti* Real Manuscript** (48 blind cols) | Full-cascade Char Acc. / CER | **`94.26%` / `5.74%`** |
| **Unseen-Book Song/Yuan/Ming/Qing `BlindAncientDoc`** (2,071 cols) | `Line-Han-V-v5.0` Acc. / `HanGlyph-v5.0` Top-1 | **`90.94%` / `90.00%`** (`96.49%` Top-16) |
| **Unseen 12th-c. Woodblock Glyphs** (`Glyph-v5.0`, 1,355 glyphs) | Top-1 / Top-24 | **`95.65%` / `99.34%`** |
| **Strictly Blind Cursive `Tang. 5116`** (`Glyph-v5.0`, 848 glyphs) | Raw Visual Top-1 / Top-24 | **`65.57%` / `91.63%`** |
| **Real-PDF 7-Modality Academic Crops** (`Line-v3.2` / `v3.3`, 7.5k crops) | Overall CER / IPA / IAST / Rhyme / Border FPR | **`1.31%` / `0.85%` / `0.06%` / `0.00%` / `0.42%`** |
| **Whole-Page `DocVLM-7B-v3`** (36 unseen academic PDFs) | Overall / IPA-IAST / CASS4 / Dhāraṇī3 CER | **`6.07%` / `0.86%` / `1.97%` / `1.32%`** |
| **`BiLM-v5` Bidirectional LM** (6L 13.08M, 721k leak-filtered corpus) | Validation PPL / Blind `Tang. 5116` & `Tang. 2892` Gain | **`25.01` PPL** / **`+11.56 pts` & `+15.35 pts`** |

## Release history

### v5.1.0 — Grayscale-Domain `StrokeRestore-v5.1` & Stage-2 Restored-Ink Propagation
- **`Vyutpatti-StrokeRestore-v5.1` (`4.13 MB` FP32 ONNX, BatchNorm-Free SE-ResUNet, Zero `ConvInteger`)**: Trained on pixel-registered raw-grayscale degradation pairs with multi-scale frozen OCR CNN perceptual feature loss (`cnn[:3]` + `cnn[3:]`). Calibrated `ink_sharpness` gate (`blur_cutoff = 0.5105`): `0.0%` trigger rate on crisp scans, `92.5%–100%` trigger on 16 px defocused scans, and automatic rescue on soft-focused real scans in `zzz_wb` (`30.0%` trigger, lifting `zzz_wb` Han `80.75% → 81.03%`).
- **Stage-2 Restored-Ink Propagation (`line_v3.py` → `engine_v3.py`)**: Propagates the restored `[96, W]` ink tensor into Stage-2 single-glyph verification (`Glyph-v5.0` & `HanGlyph-v5.0`), cutting 16 px extreme defocus CER from `26.48% → 17.89%` (`−32.4%` errors, Vertical Tangut Macro `74.53% → 83.70%`, `suijin741` `39.92% → 65.98%`).
- **Full 8,675-row `TangutOCR-Bench`**: `7.91%` Strict CER (`7.85%` Unihan), `76.58%` Exact Match (`76.81%` Unihan), `10.29%` CER across all 7 historical subsets combined.

<details>
<summary>Previous releases (v5.0, v4.9, v4.8)</summary>

#### v5.0.0 — Multi-Dynasty Woodblock Han & 5-for-5 `Glyph-v5.0`
- Harvested `16,867` real Song/Yuan/Ming/Qing woodblock Han columns, `46,884` 1–4 char gloss sub-columns, and `93,059` verified single glyphs from `ByteDance/AncientDoc` (CC0, strictly 5-gram leak-filtered) paired with `Huiwen-mincho` & `BabelStone Han`, lifting `HanGlyph-v5.0` to `90.00%` unseen-book Top-1 (`+11.31 pts`) and `Line-Han-V-v5.0` to `90.94%` on `BlindAncientDoc`.
- Expanded real Tangut glyph bank to `36,897` historical glyphs via `IOM RAS Inv. 799` and `tangutlines` *Lotus Sūtra*, lifting `Glyph-v5.0` across all 5 held-out historical benchmarks simultaneously (`99.04%` Top-1 / `100.0%` cascade on 3 unseen `Inv. 799` folios).
- Reached `7.93%` Strict CER (`7.86%` Unihan) and `10.32%` Hist-7 CER on full 8,675-row `TangutOCR-Bench`.

#### v4.9.0 — Semi-Cursive `Inv. 574` Adaptation, Multi-Char Han Rescue & `--doctor`
- Aligned 270 real 12th-century semi-cursive Khara-Khoto columns (`IOM RAS Inv. 574` × HAL `halshs-00174952`, 4 unseen plates held out) and `5,072` real semi-cursive glyphs, lifting blind `Inv. 574` cascade accuracy from `88.33% → 94.52%` (`−48.3%` error reduction).
- Added multi-character vertical Han deletion rescue, `vyutpatti-ocr --doctor`, EXIF/RGBA/16-bit TIFF/CMYK `imread_gray` support, and `ort_compat.py` uint8 `ConvInteger` compatibility for Python 3.10 / ONNX Runtime ≤ 1.23.

#### v4.8.0 — Vertical Woodblock & Manuscript Specialists (`BiLM-v5`, `Line-Han-V`, `Glyph-v4.3`)
- Integrated 3 public-domain BabelStone Tangut Scan Fonts (`LFW1997`, `KYC2006`, `Sofronov1968`), *Vimalakīrti* manuscript columns, `mkpoli/glyph-atlas-tangut`, `mkpoli/tangut-strokes`, and `bjargal/LCDTT-tangut`.
- Introduced dedicated vertical woodblock Han specialist (`Line-Han-V`) and `BiLM-v5` (`35.07 → 25.01` PPL), reducing full 8,675-row CER to `9.09%`.

</details>

## Troubleshooting

**`NOT_IMPLEMENTED : Could not find an implementation for ConvInteger(10) node`**

Older `line_v3` INT8 weights used signed-int8 `ConvInteger` kernels, which ONNX Runtime only implements from **1.24** on (and ORT 1.24+ ships no wheels for Python 3.10). Fix with any one of:

```bash
vyutpatti-ocr-download                                        # download patched uint8 weights (no extra deps)
pip install onnx && python -m vyutpatti_tangut_ocr.ort_compat # repair cached weights in ~/.vyutpatti-ocr in place
# or use Python >= 3.11 with onnxruntime >= 1.24
```

## Testing

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Acknowledgments

- Structural supervision, multi-font training, and 12th-century Tangut woodblock & brushed-manuscript adaptation utilize open scholarly resources from **Andrew West (BabelStone)** (`TangutIDS.txt`, `BabelStoneTangutWenhai.ttf`, public-domain BabelStone Tangut Scan Fonts `LFW1997`/`KYC2006`/`Sofronov1968`, BabelStone cursive specimens, and *Tongyin* / *Wenhai* woodblock folio indexes), the **Unicode Consortium** (`TangutSources.txt`, `Unihan_Variants.txt`, Unicode 16.0 Tangut block), **Google Noto** (`Noto Serif Tangut`, `Noto CJK`, `Noto Serif/Sans`), **Tangut Yinchuan**, **Tangut N4694**, **Arphic (`UMing`/`UKai`)**, **cwTeX**, **SIL International**, **Linux Libertine**, **EB Garamond**, **DejaVu**, and **Liberation**.
- Additional open paleographic, woodblock, and corpus resources (strictly work-isolated and 5-gram leak-filtered from all `TangutOCR-Bench` subsets): **`ByteDance/AncientDoc`** (CC0), **`Huiwen-mincho`** and **`BabelStone Han`**, **`chiaweilinunil/tangutlines`** (PACLIC 2026), **Guillaume Jacques's HAL archive (`halshs-00174952`)**, **`mkpoli/glyph-atlas-tangut`** (CC-BY-SA-4.0 / PD), **`mkpoli/tangut-strokes`** (CC-BY-4.0), **`bjargal/LCDTT-tangut`**, **`wjhuah/MiCA`**, **`nkay0/Tangut-rhyme-dictionaries-data`**, **`tinbreaker/tangut-text`**, **MTHv2** (*Multiple Tripitaka in Han*, HCIILAB, SCUT — Ma et al., ICFHR 2020), and public-domain **Wikimedia Commons** Khara-Khoto scans (`Or.12380`, Hermitage, Ningxia/Inner Mongolia Museums, BnF Gallica).
- Phonological reconstruction lookup tables follow the established systems of **Gong Hwang-cherng (龔煌城)**, **Gong Xun (龔勳)**, and **M. V. Sofronov**.
- Standardized evaluation uses the public **`FlagRain/TangutOCR-Bench`** benchmark dataset (strictly read-only).
- Optional GPU `Vyutpatti-Tangut-DocVLM-7B-v3` builds on **Qwen2.5-VL-7B-Instruct** (Apache-2.0) via PEFT LoRA fine-tuning.

## License

MIT License — see [LICENSE](LICENSE).
