<h1 align="center">Vyutpatti-Tangut-OCR</h1>

<p align="center">
  <strong>Pure-CPU open-source OCR suite for Tangut (西夏文), historical woodblock prints, Khara-Khoto manuscripts, bilingual Tangut–Han editions, and philological interlinear tables.</strong>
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
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr"><img src="https://img.shields.io/badge/HuggingFace-CPU%20ONNX%20v7.0-yellow" alt="CPU ONNX v7.0 on Hugging Face" /></a>
  <a href="https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3"><img src="https://img.shields.io/badge/HuggingFace-DocVLM--7B--v3-orange" alt="DocVLM-7B-v3 on Hugging Face" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-green" alt="Python 3.10+" /></a>
</p>

---

**Vyutpatti-Tangut-OCR** handles the two core tasks Tangut philology and historical digitization require. **Read primary and modern sources:** vertical Song/Yuan/Ming/Qing and Xixia woodblock prints, brushed and semi-cursive Khara-Khoto (黑水城) manuscripts, mixed Tangut–Han glossaries, and multi-script academic monographs. **Produce structured scholarly output:** Unicode transcriptions, Leipzig interlinear glosses, CASS four-line / three-line academic tables (社科院「四行對譯法」／陀羅尼三行對譯表), bidirectional lacuna restorations (`□`), and compilable standalone XeLaTeX (`.tex`).

All **10 core neural ONNX models** (`~376.0 MB` total, `~0.42 s` cold CPU load) run locally on standard CPU via ONNX Runtime with zero PyTorch requirement, zero external runtime OCR engine dependencies, and zero telemetry. An optional GPU whole-page vision-language backend (`Vyutpatti-Tangut-DocVLM-7B-v3`) is available for hybrid document layout recovery.

## What's inside

| Area | What you get |
| :--- | :--- |
| **Historical woodblock OCR** | Auto-deskew (±6°), frame-rule & spine-shadow rejection, vertical R→L column segmentation, low-DPI (`≤ 32 px`) border/p80 paper normalization, and 96 px stride-4 recognition for Xixia Tangut and Song/Yuan/Ming/Qing classical woodblock Han (`Line-Historical-V-v4.8`, `Line-Han-V-v5.0`) |
| **Manuscript & cursive OCR** | GTC-guided, 4-regime blur-hardened brushed & semi-cursive manuscript branch (`Line-Manuscript-V-v8.0`, augmented with 549 leak-free public IIIF 12th–14th c. *Avataṃsaka Sūtra* woodblock columns) with disagreement-arbitrated vertical fusion (`≤ 0.70` cap on conflict, no-short-overwrite guard) paired with Dual-Teacher Structural ConvNeXt+ArcFace glyph verification (`Glyph-v8.0`, `6,176` Tangut + `402` IDS radicals + Nishida 34-layout + 4-Corner + WG2 stroke-order + `CursiveTangut-Regular.ttf`) |
| **Dual-regime stroke restoration** | Scale-aware sharpness-gated restoration uniting `StrokeRestore-v5.1` (`4.13 MB` FP32 SE-ResUNet for optical defocus / `native_band > 24 px`) and `StrokeRestore-v6.0` (`2.37 MB` FP32 BN-free NAFNet specialist automatically routed for native low-DPI `native_band ≤ 24 px` strips) with direct `float32` Stage-2 restored-ink propagation |
| **Modern & bilingual print** | Horizontal `MAX_W=2048` mixed Tangut + Han + Cyrillic + index recognizer (`Line-H-v4.7`) and 7-modality real-PDF recognizer for IPA, Sofronov rhyme codes, Sanskrit IAST, and Leipzig tags (`Line-v3.3`) |
| **CASS interlinear tables** | Grid/borderless parser (`vyutpatti-table-ocr`) with cross-row Tangut × Gong IPA × Sofronov rhyme × gloss MAP decoding, Red/Yellow/Green HTML QA audit, and `expex`/`gb4e`/Markdown Leipzig export |
| **Context LM & lacuna repair** | 8-layer bidirectional masked Transformer (`BiLM-v6.1`, `1.02M` leak-filtered Tangut corpus, PPL `8.95`) + Tangut/Han 5-gram LMs for contextual candidate rescoring and missing-character (`□`) restoration (`--mode restore`) |
| **CLI, Python API & XeLaTeX** | Pure-CPU CLIs (`vyutpatti-ocr`, `vyutpatti-table-ocr`, `vyutpatti-md2tex`, `vyutpatti-feedback`), `--doctor` self-check, active-learning flywheel, and layout-preserving XeLaTeX export |
| **Optional GPU DocVLM-7B** | Hybrid whole-page `Vyutpatti-Tangut-DocVLM-7B-v3` (`--docvlm-hybrid`) combining pure-CPU specialist Tangut anchors with end-to-end academic page Markdown / `.tex` generation |

## Quick start

```bash
pip install vyutpatti-tangut-ocr
# Or editable from source:
git clone https://github.com/LeonieGUO/vyutpatti-tangut-ocr.git && cd vyutpatti-tangut-ocr
pip install -e .

# Download the v7.0 pure-CPU ONNX weights (~376.0 MB) into ~/.vyutpatti-ocr/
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

# Restore missing/damaged characters (□) with 8-layer bidirectional BiLM-v6.1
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

- **Standalone runtime**: `Vyutpatti-Tangut-OCR` (`v7.0.0`) is a self-contained, MIT-licensed pure-CPU ONNX OCR suite. At inference time it does **not** wrap or require any external Tangut OCR engine or PyTorch runtime.
- **Scope**: Supports vertical and horizontal Tangut woodblock prints, brushed and semi-cursive Khara-Khoto manuscripts, bilingual Tangut–Han historical editions, modern multi-script academic PDFs (Tangut, Han, Cyrillic, IPA, Sanskrit IAST, Sofronov rhyme codes), and CASS interlinear tables.
- **Weights & runtime**: 10 CPU ONNX models (`~376.0 MB`, downloaded from [`XiajieGuo/vyutpatti-tangut-ocr`](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr) into `~/.vyutpatti-ocr/`, override with `VYUTPATTI_OCR_HOME`). Verified out-of-the-box with zero signed-int8 `ConvInteger` errors on Python 3.10–3.14 and ONNX Runtime 1.17–1.32.
- **Primary entrypoints**: `vyutpatti-ocr`, `vyutpatti-table-ocr`, `vyutpatti-md2tex`, `vyutpatti-ocr-download`, `vyutpatti-ocr-repair`, `vyutpatti-feedback`, and Python class `vyutpatti_tangut_ocr.VyutpattiOCREngine`.
- **Evaluation transparency**: Training strictly excludes all benchmark pages, source works, and overlapping 5-grams; because full `TangutOCR-Bench` metrics were also used as regression gates across v4.x–v7.0 iterations, strictly blind unseen-page benchmarks (`Inv. 799`, `Inv. 574`, *Vimalakīrti*, `BlindAncientDoc`, `Tang. 5116`) are reported alongside it.

## Python API

```python
from pathlib import Path
from PIL import Image
from vyutpatti_tangut_ocr import VyutpattiOCREngine, export_page_results_to_tex
from vyutpatti_tangut_ocr.engine_v3 import imread_gray
from vyutpatti_tangut_ocr.vlm_tier2 import VyutpattiDocVLMv3

# Pure-CPU v7.0 (~376.0 MB ONNX, ~0.42s cold load, auto-deskew + 3-stage cascade)
engine = VyutpattiOCREngine()
page = engine.read_page(imread_gray(Path("folio.png")), use_cascade=True)
tex_flow = export_page_results_to_tex([page], layout_mode="flow")

# Bidirectional lacuna restoration via 8-layer BiLM-v6.1
print(engine.restore_lacunae("𗼇𘂜□𗢳𗖵", top_k=5))

# Optional GPU Hybrid DocVLM-7B (CPU specialist Tangut anchors + VLM layout/IPA/XeLaTeX)
docvlm = VyutpattiDocVLMv3()
compilable_tex = docvlm.read_page_hybrid_tex(Image.open("cass_table_page.png"), engine, mode="cass4")
```

## Architecture

```text
Input Scan / PDF (Woodblock, Brushed/Semi-Cursive Manuscript, or Academic Interlinear Monograph)
 │
 ├──► [1] Auto-Deskew Layout, Dual-Regime Defocus Gate & Table Engine (`layout_v3.py`, `stroke_restore_v5.py`, `cass_grid.py`)
 │      • Automatic skew estimation (±6° deskew), horizontal frame-rule suppression, spine/border rejection & low-DPI (≤ 32 px) paper normalization
 │      • Sharpness-gated Dual-Regime StrokeRestore (`v5.1` 4.13 MB optical defocus + `v6.0` 2.37 MB BN-free low-DPI NAFNet at `native_band ≤ 24 px`)
 │
 ├──► [2] Multi-Specialist Line Recognition + Upright CTC Alignment (`line_v3.py`)
 │      ├── Vyutpatti-Line-Historical-V-v4.8 (49.2 MB INT8 · 96px Stride-4 Vertical Woodblock & Tangut · 0.00% FPR)
 │      ├── Vyutpatti-Line-Manuscript-V-v8.0 (48.7 MB INT8 · 96px GTC + IIIF Woodblock + 4-Regime Blur Specialist · 0.00% FPR)
 │      ├── Vyutpatti-Line-Han-V-v5.0        (46.9 MB INT8 · 96px Multi-Dynasty Vertical Woodblock Han · 0.00% FPR)
 │      ├── Vyutpatti-Line-H-v4.7            (45.9 MB INT8 · 64px MAX_W=2048 Horizontal Tangut+Han+Cyrillic · 0.00% FPR)
 │      └── Vyutpatti-Line-v3.3              (19.5 MB INT8 · 7-Modality Real-PDF IPA / Rhyme / IAST / Leipzig)
 │
 ├──► [3] Dual-Script Single-Glyph Verification & Disagreement Arbitration (`glyph_v3.py`, `han_glyph_v4.py`)
 │      ├── Vyutpatti-Glyph-v8.0    (73.5 MB INT8 · Dual-Teacher KD + Domain Sub-Center ArcFace K=4 + Structural Heads · 6,176 Tangut)
 │      └── Vyutpatti-HanGlyph-v5.0 (38.5 MB INT8 · Multi-Dynasty ConvNeXt-Tiny + ArcFace · 11,700 Han)
 │
 ├──► [4] Dual-Script Context Rescoring & Lacuna Restoration (`bilm_v3.py`)
 │      └── Vyutpatti-BiLM-v6.1 (18.4 MB INT8 8L Masked Transformer · PPL 8.95) + Tangut & Han 5-gram LMs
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
| **Vyutpatti-StrokeRestore-v5.1 + v6.0** | Dual-regime sharpness-gated restoration: `v5.1` BN-Free SE-ResUNet28 (`4.13 MB`, optical defocus `native_band > 24 px`) + `v6.0` BN-Free NAFNet (`2.37 MB`, `595k` params, 4-regime raw blur + OCR-CNN perceptual loss, auto-routed at `native_band ≤ 24 px`, clean identity `0.9991`) | FP32 ONNX (×2) | **6.5 MB** |
| **Vyutpatti-Line-Historical-V-v4.8** | 96 px Stride-4 TextBand 3-Strip CNN + 2L BiLSTM + 2L Transformer + EMA (`17,913` tokens; `0.00%` Neg FPR) | INT8 ONNX | **49.2 MB** |
| **Vyutpatti-Line-Manuscript-V-v8.0** | 96 px Stride-4 Brushed, Semi-Cursive & Blur-Hardened Specialist (`2,669` real cols incl. `549` leak-free IIIF *Avataṃsaka* woodblocks + GTC Guided Attention + 4-regime raw-grayscale blur; `0.00%` Neg FPR) | INT8 ONNX | **48.7 MB** |
| **Vyutpatti-Line-Han-V-v5.0** | 96 px Stride-4 Multi-Dynasty Vertical Woodblock Han Specialist (`11,738` Han-only vocab; `0.00%` Neg FPR) | INT8 ONNX | **46.9 MB** |
| **Vyutpatti-Line-H-v4.7** | 64 px `MAX_W=2048` Horizontal Mixed Tangut+Han+Cyrillic+Index SVTR-CTC (`17,346` tokens; `0.00%` Neg FPR) | INT8 ONNX | **45.9 MB** |
| **Vyutpatti-Glyph-v8.0** | Radical-Aware ConvNeXt + Domain-Explicit Sub-Center ArcFace (`K=4`) + Dual-Teacher KD (`v7.0` + `v4.4` cursive anchor) + Nishida 34-Layout / 4-Corner / WG2 Stroke-Order auxiliary heads + `CursiveTangut-Regular.ttf` (`6,176` glyphs) + 8 BabelStone Scan Fonts (`96.24%` clean woodblock / `45.54%` low-DPI Gaussian 16 px / `50.77%` linear defocus 16 px / `87.82%` 7 px motion blur / `95.20%` *Vimalakīrti* / `99.28%` `Inv. 799` Top-1) | INT8 ONNX | **73.5 MB** |
| **Vyutpatti-HanGlyph-v5.0** | Multi-Dynasty ConvNeXt-Tiny + ArcFace (`11,700` Han; `80.3k` real Song/Yuan/Ming/Qing + `MTHv2` glyphs) | INT8 ONNX | **38.5 MB** |
| **Vyutpatti-BiLM-v6.1 + Han-Ngram-v4.6** | 8L 384d Bidirectional Masked Transformer (`1.02M` leak-filtered corpus, pure-`[MASK]` PPL `8.95`, `57.19%` acc) + Tangut 5-gram + Classical Han 5-gram | INT8 ONNX + NPZ | **38.7 MB** |
| **Vyutpatti-Line-v3.3** | Unified 7-Modality Real-PDF & Border-Robust SVTR-CTC (IPA / Rhyme / IAST / Leipzig, `11,867` tokens) | INT8 ONNX | **19.5 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **10 Neural ONNX Models (`~/.vyutpatti-ocr`)** | **CPU ONNX** | **~376.0 MB** |
| **Vyutpatti-Tangut-DocVLM-7B-v3** *(optional GPU)* | `Qwen2.5-VL-7B-Instruct` ViT+LLM LoRA `r=64` (supports `--docvlm-hybrid`) | PEFT Safetensors | **787 MB** |

Cold-start CPU load time for the complete v7.0 pure-CPU stack: **~0.42 s** (Apple Silicon / x86 CPU; verified with zero signed-int8 `ConvInteger` on Python 3.10 + ONNX Runtime 1.23.2 and Python 3.12–3.14 + ONNX Runtime 1.32).

### 2. Full `FlagRain/TangutOCR-Bench` evaluation (all 8,675 rows / 36,875 chars)

Evaluated via `python scripts/eval_tangutocr_bench.py --cascade --unihan-variants Unihan_Variants.txt` (`eval_reports/tangutocr_bench_v7_0_full_eval.json`, `eval_reports/tangutocr_bench_v7_0_defocus16.json`; full-character Levenshtein accounting counting OOV and punctuation as errors). *Training strictly excludes all benchmark pages, source works, and overlapping 5-grams; because full `TangutOCR-Bench` metrics served as regression gates across v4.x–v7.0 iterations, strictly blind unseen-page evaluations are reported separately below.*

| Metric / Subset (Rows) | **`v7.0.0` Full 8,675-Row Cascade** | `v6.0.0` Full 8,675-Row | `v5.1.0` Full 8,675-Row |
| :--- | :---: | :---: | :---: |
| **Overall CER (Strict)** | **`7.42%`** | `7.54%` | `7.91%` |
| **Overall CER (Unihan Variant-Norm)** | **`7.11%`** (`79.17%` ex, `88.00%` Han) | `7.22%` (`78.82%` ex, `87.94%` Han) | `7.85%` (`76.81%` ex, `87.15%` Han) |
| **7 Historical Subsets Combined (23,938 ch)** | **`9.54%`** (`2,283` errs) | `9.72%` (`2,326` errs) | `10.29%` (`2,463` errs) |
| **Overall Exact Match** | **`78.11%`** (Unihan **`79.17%`**) | `77.74%` (`78.82%`) | `76.58%` (`76.81%`) |
| **Vertical Tangut Macro Acc.** | **`95.32%`** | `95.09%` | `94.53%` |
| **Tangut Micro Acc.** | **`95.86%`** | `95.61%` | `94.85%` |
| **Han Micro Acc.** | **`87.04%`** (Unihan **`88.00%`**) | `86.97%` (`87.94%`) | `86.97%` (`87.15%`) |
| `jinglu` (81 rows) | **`98.97%`** (`1.11%` CER, `86.4%` ex) | `98.82%` (`1.25%` CER, `85.2%` ex) | `98.97%` (`1.11%` CER, `85.2%` ex) |
| `jingang` (329 rows) | **`98.09%`** (`1.97%` CER, `85.4%` ex) | `98.01%` (`2.02%` CER, `83.9%` ex) | `98.06%` (`1.97%` CER, `85.1%` ex) |
| `luo_preface` (16 rows) | **`95.56%`** (`4.44%` CER, `56.3%` ex) | `95.56%` (`4.44%` CER, `56.3%` ex) | `95.16%` (`4.84%` CER) |
| `luo_glossary` (2,898 rows, Tg / Han) | **`95.23% / 79.26%`** (`12.25%` CER, `78.0%` ex) | `94.78% / 79.03%` (`12.52%`, `77.2%` ex) | `93.91% / 78.90%` (`13.06%`) |
| `zzz_wb` (4,053 rows, Tg / Han) | **`94.18% / 80.99%`** (`12.06%` CER, `78.0%` ex) | `93.90% / 80.94%` (`12.22%`, `77.7%` ex) | `92.20% / 81.03%` (`13.14%`) |
| `gaowang` (95 rows) | `92.68%` (`8.79%` CER, `53.7%` ex) | **`92.81%`** (`8.12%` CER, `57.9%` ex) | `92.68%` (`8.26%` CER, `60.0%` ex) |
| `suijin741` (118 rows) | **`92.54%`** (`7.80%` CER, `43.2%` ex) | `91.77%` (`8.58%` CER, `44.1%` ex) | `90.74%` (`9.61%` CER) |
| `zzz_typeset` (1,085 rows, Tg / Han) | **`99.48% / 97.50%`** (`3.50%` CER, `82.5%` ex) | `99.48% / 97.50%` (`3.50%`, `82.5%` ex) | `99.48% / 97.50%` (`3.50%`) |
| **Simulated 16 px Defocus Stress-Test** (520 rows) | **`86.87%` Vert-Tg / `16.21%` CER** (`41.5%` ex) | `84.86%` / `17.31%` CER (`39.0%` ex) | `83.70%` / `17.89%` CER |
| **Stratified 4-Condition Stress-Test** (184 rows) | **`95.45%` clean · `92.30%` low-DPI 16 px · `87.45%` defocus16 · `95.08%` motion7** | `94.92%` · `85.52%` · `87.68%` · `95.07%` *(v6.1)* | — |
| **Non-Text Border FPR** (`Line-H/Hist/Ms/Han-V`) | **`0.00%`** (`0/200`) | `0.00%` | `0.00%` |

### 3. Strictly blind unseen-page, multi-script PDF & DocVLM-7B evaluations

| Strictly Held-Out / Blind Evaluation | Metric | Result |
| :--- | :--- | :---: |
| **Unseen Woodblock `IOM RAS Inv. 799`** (3 blind folios, 31 cols) | Full-cascade Char Acc. / CER (`v6.0` zero-LM-overlap · `v5.1`) | **`99.52%` (`0.48%` CER)** · `100.00%` |
| **Unseen Semi-Cursive `IOM RAS Inv. 574`** (4 blind plates, 32 cols) | Full-cascade Char Acc. / CER (`v6.0` zero-LM-overlap · `v5.1`) | **`91.79%` (`9.37%` CER)** · `93.23%` |
| **Unseen *Vimalakīrti* Real Manuscript** (48 blind cols) | Full-cascade Char Acc. / CER (`v6.0` zero-LM-overlap · `v5.1`) | **`93.88%` (`6.12%` CER)** · `94.26%` |
| **Unseen-Book Song/Yuan/Ming/Qing `BlindAncientDoc`** (2,071 cols) | `Line-Han-V-v5.0` Acc. / `HanGlyph-v5.0` Top-1 | **`90.94%` / `90.00%`** (`96.49%` Top-16) |
| **Unseen 12th-c. Woodblock Glyphs** (`Glyph-v8.0`, 1,355 glyphs) | Clean / Low-DPI 16 px / Defocus 16 px / Motion 7 px Top-1 | **`96.24%` / `45.54%` / `50.77%` / `87.82%`** |
| **Unseen *Vimalakīrti* Manuscript Glyphs** (`Glyph-v8.0`) | Top-1 / Top-5 / Top-24 | **`95.20%` / `99.11%` / `99.82%`** |
| **Unseen Woodblock `IOM RAS Inv. 799` Glyphs** (`Glyph-v8.0`) | Top-1 / Top-5 / Top-24 | **`99.28%` / `100.00%` / `100.00%`** |
| **Strictly Blind Cursive `Tang. 5116`** (`Glyph-v8.0`, 848 glyphs) | Raw Visual Top-1 / Top-5 / Top-24 | **`61.67%` / `80.54%` / `90.33%`** |
| **Real-PDF 7-Modality Academic Crops** (`Line-v3.2` / `v3.3`, 7.5k crops) | Overall CER / IPA / IAST / Rhyme / Border FPR | **`1.31%` / `0.85%` / `0.06%` / `0.00%` / `0.42%`** |
| **Whole-Page `DocVLM-7B-v3`** (36 unseen academic PDFs) | Overall / IPA-IAST / CASS4 / Dhāraṇī3 CER | **`6.07%` / `0.86%` / `1.97%` / `1.32%`** |
| **`BiLM-v6.1` Bidirectional LM** (8L 384d, `1.02M` leak-filtered corpus) | Pure-`[MASK]` Validation PPL / Top-1 Cloze Acc | **`8.95` PPL** / **`57.19%`** |

## Release history

### v7.0.0 — Dual-Teacher Structural `Glyph-v8.0`, GTC+IIIF `Line-Manuscript-V-v8.0`, Dual-Regime `StrokeRestore-v6.0` NAFNet & Low-DPI Normalization
- **`Vyutpatti-Glyph-v8.0` (`73.5 MB` QUInt8 ONNX, `eval_reports/glyph_v8_0_eval.json`)**: Trained on NVIDIA A100-40GB with **Domain-Explicit Sub-Center ArcFace (`K=4`)**, **Dual-Teacher Knowledge Distillation** (`Glyph-v7.0` clean-to-blur teacher + `Glyph-v4.4` cursive anchor to prevent cursive forgetting), training-only structural supervision from public repositories (**Nishida 34-class layout**, **4-Corner codes**, **WG2 N4522 17-stroke-type histograms**), and full 6,176-char **`CursiveTangut-Regular.ttf`** augmentation. On held-out 12th-century woodblock glyphs (`n = 1,355`), Top-1 rises across every degradation regime: clean `96.09% → 96.24%`, low-DPI 16 px + Gaussian `42.58% → 45.54%` (`+2.96 pts`), 16 px linear defocus `48.49% → 50.77%` (`+2.28 pts`), 7 px motion blur `84.65% → 87.82%` (`+3.17 pts`); unseen *Vimalakīrti* manuscript Top-1 rises `93.96% → 95.20%` (`99.82%` Top-24); blind cursive `Tang. 5116` recovers `60.61% → 61.67%`; `Inv. 799` stays `99.28%` Top-1 / `100.00%` Top-5.
- **`Vyutpatti-Line-Manuscript-V-v8.0` (`48.7 MB` INT8 ONNX, `eval_reports/line_manuscript_v8_0_eval.json`)**: Trained on NVIDIA A100-40GB with **GTC (Guided Training of CTC)** auxiliary attention head (discarded at inference for zero latency), **549 strictly 5-gram leak-filtered real woodblock columns** segmented from 83 public IIIF 12th–14th c. *Avataṃsaka Sūtra* folios (Kyoto University `RB00033348`/`RB00033349` & Princeton `ark:/88435/9306t0687`), and raw-grayscale 4-regime blur training. Dev accuracy lifts across all 4 regimes simultaneously: clean `92.16% → 93.25%` (`45.45% → 55.05%` exact), low-DPI 16 px `31.07% → 47.40%` (`+16.33 pts`), defocus 16 px `43.12% → 54.71%` (`+11.59 pts`), motion blur `71.73% → 84.69%` (`+12.96 pts`), composite `65.61% → 73.82%`, with `0.00%` non-text FPR.
- **Dual-Regime `StrokeRestore-v5.1 + v6.0` NAFNet & Low-DPI Normalization (`line_v3.py`, `stroke_restore_v5.py`, `engine_v3.py`, `eval_reports/stroke_restore_v6_0_eval.json`)**: Replaces wide Gaussian background subtraction on `≤ 32 px` low-DPI strips with border/p80 paper estimation (`+5.04 pts` standalone on native 16 px blurred strips) and adds a compact **`2.37 MB` BatchNorm-free NAFNet** specialist (`vyutpatti_stroke_restore_lowdpi_v6.onnx`, `clean` identity `0.9991`, `composite 0.9055`) automatically routed for `native_band ≤ 24 px` while preserving `StrokeRestore-v5.1` (`4.13 MB`) for optical defocus (`native_band > 24 px`). Also restores `aux_han_thresh = 1.01` and `aux_thresh = 0.96` so woodblock Han and Tangut specialists arbitrate consistently.
- **Full 8,675-Row `TangutOCR-Bench` & Blur Stress-Tests**: Strict CER drops `7.54% → 7.42%` (Unihan `7.22% → 7.11%`), Hist-7 drops `9.72% → 9.54%` (`2,283` errors), Exact Match rises `77.74% → 78.11%` (Unihan `78.82% → 79.17%`), Vertical Tangut Macro rises `95.09% → 95.32%`, Tangut Micro rises `95.61% → 95.86%`, Han Micro rises `86.97% → 87.04%` (Unihan `88.00%`), 520-row 16 px defocus jumps `84.86% → 86.87%` Vert-Tg / `17.31% → 16.21%` CER (`+2.50 pts` exact), and stratified native 16 px low-DPI Gaussian blur jumps `85.52% → 92.30%` (`+6.78 pts`, CER `12.32% → 8.18%`), while running `11%` faster on CPU (`463.9 s` vs `521.1 s` for all 8,675 rows).

### v6.1.0 — Blind-Degradation Distilled `Glyph-v7.0` & Scale-Aware Float32 Inference Pipeline
- **`Vyutpatti-Glyph-v7.0` (`73.5 MB` QUInt8 ONNX, `eval_reports/glyph_v7_0_eval.json`)**: Trained on NVIDIA L4 from `Glyph-v6.0` with all **8 public-domain BabelStone Scan Fonts** (`41,441` verified historical scan glyph templates: `LFW1997`, `KYC2006`, `Sofronov1968`, `WHYJIndex`, `HXM2004`, `LFW1986`, `LFW1986X`, `Nishida1966`) + `210` BabelStone real cursive cutouts, 2nd-order blind physical degradation (`45%` across low-DPI+Gaussian, defocus down-up, directional motion blur, and paper/ink artifacts), Clean-Teacher→Blur-Student 512d embedding cosine + Top-32 KL distillation, plus training-only Spatial Quadrant IDS (`5,939/6,176` chars) and Sub-Center ArcFace (`K=3`, zero inference overhead). On held-out 12th-century woodblock glyphs (`n = 1,355`), Top-1 rises from `95.50% → 96.09%` (clean), `34.24% → 42.58%` (`+8.34 pts`, low-DPI 16 px + Gaussian), `38.08% → 48.49%` (`+10.41 pts`, 16 px linear defocus), and `70.48% → 84.65%` (`+14.17 pts`, 7 px motion blur).
- **Scale-Aware Blur Gating & `float32` Stage-2 Propagation (`stroke_restore_v5.py`, `line_v3.py`, `engine_v3.py`)**: Preserves restored Stage-2 ink directly in `float32` (preventing Otsu re-clipping of faint restored strokes), adds `native_band` low-DPI threshold relaxation and scale-gated horizontal low-res restoration, adds a no-short-overwrite length guard (`len(a_txt) >= len(text)`) in vertical specialist fusion, and tightens redundant specialist routing (`~12%` faster CPU runtime). On stratified 4-condition stress tests (`184` rows across all 8 `TangutOCR-Bench` subsets), vertical Tangut accuracy improves across all three blur regimes (`+1.31 pts` defocus16, `+1.21 pts` motion blur, `+0.40 pts` low-DPI Gaussian 16 px, and `+17.4 pts` on horizontal defocused `zzz_typeset` Tangut).

### v6.0.0 — Disagreement-Arbitrated Vertical Cascade, `Glyph-v6.0` & 8-Layer `BiLM-v6.1`
- **Disagreement-Arbitrated Vertical Tangut Fusion (`line_v3.py`, `engine_v3.py`)**: Broadens specialist fusion between `Line-Historical-V-v4.8` and `Line-Manuscript-V-v4.9` to cover 1-char pure-Tangut headword columns and columns with any weak slot (`mean_p < 0.96 or min_p < 0.90`, `aux_weight = 0.58`), and caps confidence at `≤ 0.70` whenever the two recognizers disagree so Stage-2 3-view upright `Glyph-v6.0` and Stage-3 `BiLM-v6.1` always arbitrate conflicts.
- **`Vyutpatti-Glyph-v6.0` (`73.5 MB` INT8 ONNX)**: Trained with expanded calligraphic Tangut headword coverage (`5,819 / 6,176` chars), confusable-pair hard oversampling, and 22% native 16 px defocus augmentation — lifting 16 px defocused woodblock Top-1 from `24.94% → 48.93%` (`84.87%` Top-24), `Inv. 799` woodblock Top-1 to `99.28%`, and `Inv. 574` semi-cursive Top-24 to `97.55%`.
- **`Vyutpatti-BiLM-v6.1` (`18.4 MB` INT8 ONNX + `16.2 MB` Tangut 5-gram + `4.1 MB` Han 5-gram)**: 8-layer 384d bidirectional masked Transformer trained with 80/15/5 visual-confusion-aware MLM on `1.02M` strictly 5-gram leak-filtered Tangut characters (`8.95` pure-`[MASK]` validation PPL, `57.19%` Top-1 cloze accuracy).
- **Full 8,675-row `TangutOCR-Bench`**: Reaches **`7.54%`** Strict CER (**`7.22%`** Unihan), **`9.72%`** combined CER across all 7 historical subsets (`2,326` errors across `23,938` chars), **`77.74%`** Exact Match (**`78.82%`** Unihan), **`95.61%`** Tangut Micro (`95.09%` Vertical Tangut Macro, `zzz_wb` `93.90%`, `luo_glossary` `94.78%`, `suijin741` `91.77%` / `44.1%` exact, `gaowang` `92.81%`), and **`84.86%`** Vert-Tg / **`17.31%`** CER on 16 px defocus (`suijin741` `69.86%`, `zzz_wb` `97.25%`).

<details>
<summary>Previous releases (v5.1, v5.0, v4.9, v4.8)</summary>

#### v5.1.0 — Grayscale-Domain `StrokeRestore-v5.1` & Stage-2 Restored-Ink Propagation
- **`Vyutpatti-StrokeRestore-v5.1` (`4.13 MB` FP32 ONNX, BatchNorm-Free SE-ResUNet, Zero `ConvInteger`)**: Trained on pixel-registered raw-grayscale degradation pairs with multi-scale frozen OCR CNN perceptual feature loss (`cnn[:3]` + `cnn[3:]`). Calibrated `ink_sharpness` gate (`blur_cutoff = 0.5105`): `0.0%` trigger rate on crisp scans, `92.5%–100%` trigger on 16 px defocused scans, and automatic rescue on soft-focused real scans in `zzz_wb` (`30.0%` trigger, lifting `zzz_wb` Han `80.75% → 81.03%`).
- **Stage-2 Restored-Ink Propagation (`line_v3.py` → `engine_v3.py`)**: Propagates the restored `[96, W]` ink tensor into Stage-2 single-glyph verification (`Glyph-v5.0` & `HanGlyph-v5.0`), cutting 16 px extreme defocus CER from `26.48% → 17.89%` (`−32.4%` errors, Vertical Tangut Macro `74.53% → 83.70%`, `suijin741` `39.92% → 65.98%`).
- **Full 8,675-row `TangutOCR-Bench`**: `7.91%` Strict CER (`7.85%` Unihan), `76.58%` Exact Match (`76.81%` Unihan), `10.29%` CER across all 7 historical subsets combined.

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

- Structural supervision, multi-font training, and 12th-century Tangut woodblock & brushed-manuscript adaptation utilize open scholarly resources from **Andrew West (BabelStone)** (`TangutIDS.txt`, `BabelStoneTangutWenhai.ttf`, all 8 public-domain BabelStone Tangut Scan Fonts `LFW1997`/`KYC2006`/`Sofronov1968`/`WHYJIndex`/`HXM2004`/`LFW1986`/`LFW1986X`/`Nishida1966`, BabelStone cursive specimens, and *Tongyin* / *Wenhai* woodblock folio indexes), the **Unicode Consortium** (`TangutSources.txt`, `Unihan_Variants.txt`, Unicode 16.0 Tangut block), **Google Noto** (`Noto Serif Tangut`, `Noto CJK`, `Noto Serif/Sans`), **Tangut Yinchuan**, **Tangut N4694**, **Arphic (`UMing`/`UKai`)**, **cwTeX**, **SIL International**, **Linux Libertine**, **EB Garamond**, **DejaVu**, and **Liberation**.
- Additional open paleographic, woodblock, and corpus resources (strictly work-isolated and 5-gram leak-filtered from all `TangutOCR-Bench` subsets): **Kyoto University Digital Library** (`RB00033348`, `RB00033349`) and **Princeton University Library** (`ark:/88435/9306t0687`) public IIIF 12th–14th c. *Avataṃsaka Sūtra* woodblock scans, **`mkpoli/tangut-input`** (`CursiveTangut-Regular.ttf`), **`ivan-cx/tangut-character-finder`** (Nishida structural layout & 4-Corner codes), **Unicode WG2 `N4522`/`N4588`/`N5217r2`** stroke-order specifications, **`Skatophagos/tangut-input`**, **`ByteDance/AncientDoc`** (CC0), **`Huiwen-mincho`** and **`BabelStone Han`**, **`chiaweilinunil/tangutlines`** (PACLIC 2026), **Guillaume Jacques's HAL archive (`halshs-00174952`)**, **`mkpoli/glyph-atlas-tangut`** (CC-BY-SA-4.0 / PD), **`mkpoli/tangut-strokes`** (CC-BY-4.0), **`bjargal/LCDTT-tangut`**, **`wjhuah/MiCA`**, **`nkay0/Tangut-rhyme-dictionaries-data`**, **`tinbreaker/tangut-text`**, **MTHv2** (*Multiple Tripitaka in Han*, HCIILAB, SCUT — Ma et al., ICFHR 2020), and public-domain **Wikimedia Commons** Khara-Khoto scans (`Or.12380`, Hermitage, Ningxia/Inner Mongolia Museums, BnF Gallica).
- Phonological reconstruction lookup tables follow the established systems of **Gong Hwang-cherng (龔煌城)**, **Gong Xun (龔勳)**, and **M. V. Sofronov**.
- Standardized evaluation uses the public **`FlagRain/TangutOCR-Bench`** benchmark dataset (strictly read-only).
- Optional GPU `Vyutpatti-Tangut-DocVLM-7B-v3` builds on **Qwen2.5-VL-7B-Instruct** (Apache-2.0) via PEFT LoRA fine-tuning.

## License

MIT License — see [LICENSE](LICENSE).
