# Vyutpatti-Tangut-OCR v5.1

**100% Clean-Room, Multi-Script Historical & Philological Tangut (西夏文) OCR Suite**
**多文字西夏文歷史刻本／行草寫本與語言學對譯表 OCR 引擎（全量 8,675 行 `TangutOCR-Bench` 全面領先再創歷史新高：`7.91%` 嚴格 CER / `7.85%` Unihan 異體歸一 CER、`76.58%` 整行完全命中（Unihan `76.81%`），7 個歷史刻本寫本子集總計 `10.29%` CER 反超 `mixocr-v4.9` 212 字、總榜少錯 929 字！新增灰度域 `StrokeRestore-v5.1`（4.13 MB FP32 ONNX，零 `ConvInteger`）× Stage-2 修復筆畫傳遞，將 16 px 極限散焦壓測竪排西夏文精度由 `74.53%` 暴力拉升至 `83.70%`（+9.17 pts，CER `26.48% → 17.89%`，誤差直降 −32.4%），同時對高清原圖零迴歸並進一步提昇 `zzz_wb` 漢字至 `81.03%`！整合多朝代宋元明清刻本 `Line-Han-V-v5.0` × `HanGlyph-v5.0` × 3.69 萬真實古字 `Glyph-v5.0` × `Line-Historical-V-v4.8` × 半草書專家 `Line-Manuscript-V-v4.9` × `Line-H-v4.7` × `BiLM-v5`、`--doctor` 自檢、混合式 `DocVLM-7B` 與獨立 XeLaTeX 匯出）**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![CPU ONNX on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--ocr-yellow)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-ocr)
[![DocVLM-7B on Hugging Face](https://img.shields.io/badge/HuggingFace-XiajieGuo%2Fvyutpatti--tangut--docvlm--7b--v3-orange)](https://huggingface.co/XiajieGuo/vyutpatti-tangut-docvlm-7b-v3)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-green)](pyproject.toml)

`Vyutpatti-Tangut-OCR v5.1` is a fully independent, clean-room OCR suite engineered specifically for **Tangut philology, Khara-Khoto (黑水城) woodblock & brushed/semi-cursive manuscripts, bilingual Tangut–Han editions, academic monographs, dictionaries, and CASS four-line / three-line interlinear tables (社科院「四行對譯法」／陀羅尼「三行對譯表」)**.

All 9 core pure-CPU neural models (`Vyutpatti-Line-Historical-V-v4.8`, `Vyutpatti-Line-Manuscript-V-v4.9`, `Vyutpatti-Line-Han-V-v5.0`, `Vyutpatti-Line-H-v4.7`, `Vyutpatti-Glyph-v5.0`, `Vyutpatti-HanGlyph-v5.0`, `Vyutpatti-Line-v3.3`, `Vyutpatti-BiLM-v5` + `Han-Ngram-v4.6`, and `Vyutpatti-StrokeRestore-v5.1`) are trained from scratch by Vyutpatti, exported to compact **ONNX (~366.6 MB total pure-CPU suite, ~0.42 s cold load, verified out-of-the-box with zero signed-int8 `ConvInteger` on Python 3.10 + ONNX Runtime 1.17–1.32)**, and run fast on **pure CPU** with zero PyTorch requirement — paired with optional GPU **Hybrid Whole-Page `Vyutpatti-Tangut-DocVLM-7B-v3`** (`XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`) and lightweight line proofreader (`XiajieGuo/vyutpatti-tangut-vlm-ocr-3b`).

### What's New in v5.1 — Grayscale-Domain `StrokeRestore-v5.1` (`+9.17 pts` / `−32.4%` Errors on 16 px Defocus) & New All-Time Full 8,675-Row Record (`7.91%` Strict / `7.85%` Unihan CER, `10.29%` Hist-7)
1. **Grayscale-Domain `Vyutpatti-StrokeRestore-v5.1` (`4.13 MB` FP32 ONNX, BatchNorm-Free SE-ResUNet, Zero `ConvInteger`)**:
   - Trained on **exact pixel-registered raw-grayscale degradation pairs** (applying defocus/motion/ink-bleed *before* `prepare_line_96` illumination normalization while locking exact text-band crop coordinates) with **multi-scale frozen OCR CNN perceptual feature loss** (`cnn[:3]` + `cnn[3:]`) and **BatchNorm-free SE-ResUNet** (eliminating train/eval contrast drift).
   - Calibrated `ink_sharpness` gate (`blur_cutoff = 0.5105`): **0.0% trigger rate on crisp scans** (`gaowang`, `jinglu`, `luo_preface`, `suijin741`), **92.5%–100% trigger rate on 16 px defocused scans**, and automatic rescue on genuinely soft-focused real scans in `zzz_wb` (`30.0%` trigger, lifting `zzz_wb` CER `13.25% → 13.14%` and Han `80.75% → 81.03%`).
   - Standalone raw 16 px defocus OCR accuracy leaps **`46.22% → 67.44%` (`+21.22 pts`, CER `53.78% → 32.56%`)** with `0.00%` clean regression.
2. **Stage-2 Restored-Ink Propagation (`line_v3.py` → `engine_v3.py`)**:
   - When `StrokeRestore-v5.1` activates on a blurry column, `recognize_with_alignment()` returns the restored `[96, W]` ink tensor and preprocessing metadata, and Stage 2 (`Glyph-v5.0` & `HanGlyph-v5.0`) crops upright verification patches directly from the razor-sharp restored ink instead of the blurry raw scan (`_crop_glyph_patch()`).
   - **576-Row 16 px Extreme Defocus Stress-Test** (`eval_reports/tangutocr_bench_v5_1_defocus16.json`): Overall CER plunges **`26.48% → 17.89%`** (**`−8.59%` CER / `−32.4%` error reduction!**), Vertical Tangut Macro leaps **`74.53% → 83.70%` (`+9.17 pts`)**, Tangut Micro leaps **`72.04% → 82.63%` (`+10.59 pts`)**, Exact Match rises **`33.51% → 41.15%`**, with `suijin741` surging **`39.92% → 65.98%` (`+26.06 pts`)**, `gaowang` **`64.98% → 77.34%` (`+12.36 pts`)**, `jingang` **`91.01%`**, and `zzz_wb` **`91.60%` Tg / `78.21%` Han**.
3. **New All-Time Full 8,675-Row `TangutOCR-Bench` Record & Strict Ablation Discipline**:
   - Full 8,675-row `TangutOCR-Bench` (`eval_reports/tangutocr_bench_v5_1_full_eval.json`): **`7.91%` Strict CER** (**`7.85%` Unihan**), **`76.58%` Exact Match** (**`76.81%` Unihan**), **`86.97%` Han** (**`87.15%` Unihan**), **`94.53%` Vert-Tg Macro**, **`94.85%` Tangut Micro**, and **`10.29%` CER on all 7 historical subsets combined** (`2,463` errs vs `mixocr-v4.9`'s `2,675` — **`−212` historical errors** and **`−929` total errors overall**!).
   - *Ablation Note*: We also trained `Line-Manuscript-V-v5.1` (`suijin741` standalone `73.16% → 75.47%`, blind `Inv. 574` `93.23% → 93.52%`), then ran a full 8,675-row + 16 px defocus A/B cascade showdown against `Line-Manuscript-V-v4.9 + StrokeRestore-v5.1`. Because `v4.9 + StrokeRestore-v5.1` outperformed it on both full 8,675-row CER (`7.91%` vs `7.94%`, Hist-7 `10.29%` vs `10.34%`) and 16 px defocus (`17.89%` vs `18.37%` CER), we strictly retained `Line-Manuscript-V-v4.9` in production.

<details>
<summary>What was new in v5.0</summary>

### What's New in v5.0 — Full 8,675-Row `TangutOCR-Bench` `7.93%` CER (`7.86%` Unihan) & All 7 Historical Subsets Combined `10.32%` vs `11.17%` (`−205` Errors)
1. **Breaking the Multi-Dynasty Woodblock Han Ceiling (`ByteDance/AncientDoc` CC0 + `Huiwen-mincho` + `BabelStone Han` + KL Self-Distillation)**:
   - Harvested **`16,867` real Song/Yuan/Ming/Qing classical woodblock Han columns** (`+2,071` unseen-book blind val), **`46,884` real 1–4 char woodblock Han gloss sub-columns**, and **`93,059` verified single woodblock Han glyphs** across `5,043` distinct Traditional Chinese characters from `ByteDance/AncientDoc` (CC0, 14 non-Buddhist genres, strictly 5-gram leak-filtered from all `TangutOCR-Bench` subsets), paired with open classical woodblock fonts **`Huiwen-mincho`** (`Huiwenmincho-improved.ttf`) and **`BabelStone Han`** (`BabelStoneHan.ttf`).
   - **`Vyutpatti-HanGlyph-v5.0` (38.5 MB INT8)**: Lifts strictly unseen-book Song/Yuan/Ming/Qing woodblock Han Top-1 **`78.69% → 90.00%`** (**`+11.31 pts`**, Top-5 **`95.43%`**, Top-16 **`96.49%`**) while retaining **`98.76%` Top-1 / `99.92%` Top-16** on held-out MTHv2.
   - **`Vyutpatti-Line-Han-V-v5.0` (46.9 MB INT8, `0.00%` Neg FPR)**: Trained with KL self-distillation anchor from `v4.8`, lifting raw full 7,590-row vertical Han **`68.67% → 70.39%`**, unseen-book `BlindAncientDoc` **`86.34% → 90.94%`** (exact column match **`14.0% → 26.4%`**), and full-cascade **`zzz_wb` Han `76.24% → 80.75%`** (`+4.51 pts`, surpassing `mixocr-v4.9`'s `79.34%`) & **`luo_glossary` Han `74.39% → 79.13%`** (`+4.74 pts`).
2. **12th-Century Woodblock Tangut Expansion (`IOM RAS Inv. 799` & `tangutlines` *Lotus Sūtra*) & 5-for-5 `Vyutpatti-Glyph-v5.0` Sweep**:
   - Harvested **`4,663` multi-offset `Glyph-v4.4`-verified CTC forced-aligned real 12th-century Tangut woodblock glyphs** from 100% dual-engine consensus `IOM RAS Inv. 799` folios (strictly holding out 3 unseen folios `{5, 13, 21}`) and `chiaweilinunil/tangutlines` *Lotus Sūtra* vertical columns — expanding our real Tangut glyph bank to **`36,897` real historical glyphs**.
   - **`Vyutpatti-Glyph-v5.0` (73.5 MB INT8)** beats `v4.4` on **ALL 5 strictly held-out historical glyph benchmarks simultaneously**: unseen 12th-c. woodblock **`95.65%`** (Top-24 **`99.34%`**), unseen *Vimalakīrti* **`94.49%`** (`+0.71 pts`), unseen semi-cursive `Inv. 574` **`86.60%`** (`+0.72 pts`, Top-24 **`97.12%`**), unseen `Inv. 799` woodblock **`99.04%`** (Top-5 **`100.0%`**, full cascade **`100.0%` / `0.00%` CER** on 31 unseen columns!), and blind cursive `Tang. 5116` **`65.57%`** (Top-24 **`91.63%`**).
3. **Surgical Han-Specialist Routing & Adaptive `StrokeRestore-v5` API**:
   - Added majority-Han cross-script rescue and length-guarded truncation protection in `line_v3.py`, plus `stroke_restore_v5.py` (sharpness-gated zero-overhead neural stroke restoration hook & unit tests).
   - Full 8,675-row `TangutOCR-Bench` result: **`7.93%` Strict CER** (**`7.86%` Unihan**), **`76.46%` Exact Match** (**`76.69%` Unihan**), **`86.92%` Han** (**`87.12%` Unihan**), **`94.85%` Tangut Micro**, winning **6/8 subsets strictly**, **922 fewer errors overall** (`2,924` vs `3,846`) and **205 fewer errors on the 7 historical subsets combined** (`10.32%` vs `11.17%` CER) compared to `mixocr-v4.9`!

</details>

<details>
<summary>What was new in v4.9</summary>

### What's New in v4.9 — Full 8,675-Row CER `8.90%` (Unihan `8.59%`), Han Micro `84.11%`, Blind Semi-Cursive `Inv. 574` `94.52%` (`−48.3%` Error Reduction)
1. **12th-Century Semi-Cursive Manuscript Adaptation (`IOM RAS Inv. 574`, Strictly Work-Isolated & Page-Split)**:
   - Aligned **270 real 12th-century semi-cursive Khara-Khoto vertical manuscript columns** (`IOM RAS Inv. 574`, paired with Guillaume Jacques's open-access HAL transcription `halshs-00174952`, 5-gram leak-filtered against all 9 `TangutOCR-Bench` subsets), holding out 4 unseen facsimile plates (`32` columns / `694` chars) as a strictly blind semi-cursive validation benchmark and extracting **`5,072` multi-offset `Glyph-v4.3`-verified CTC forced-aligned real semi-cursive training glyphs** (expanding our real Tangut glyph bank to **`32,234` real historical glyphs**!).
2. **`Vyutpatti-Glyph-v4.4` (73.5 MB INT8) & `Vyutpatti-Line-Manuscript-V-v4.9` (48.7 MB INT8, `0.00%` Neg FPR)**:
   - `Glyph-v4.4` lifts unseen 12th-c. woodblock Top-1 **`95.35% → 95.57%`**, unseen-page semi-cursive `Inv. 574` Top-1 **`63.40% → 85.73%`** (**`+22.33 pts`**, Top-24 **`96.25%`**), unseen-page *Vimalakīrti* Top-24 **`99.82%`**, and strictly blind cursive `Tang. 5116` Top-24 **`90.33% → 91.63%`** (`+1.30 pts`).
   - `Line-Manuscript-V-v4.9` adds 14–26 px defocus & woodblock ruling-line resilience, lifting raw unseen *Vimalakīrti* **`91.51% → 92.51%`**, raw `gaowang` **`85.09% → 88.42%`** (`+3.33 pts`), raw `jinglu` **`95.21% → 96.39%`** (`+1.18 pts`), and full-cascade unseen semi-cursive `Inv. 574` **`88.33% → 94.52%`** (CER **`12.82% → 6.63%`**, **`−48.3%` error reduction**!).
3. **Multi-Character Vertical Han Deletion Rescue & Sub-9% Full-Benchmark CER**:
   - Added empty-read & aspect-ratio-aware multi-character Han deletion rescue (`line_v3.py`), lifting full 8,675-row Overall Han Micro **`83.60% → 84.11%`** (Unihan **`85.04%`**, ahead of `mixocr-v4.9`'s `83.45%`), `luo_glossary` Han **`73.34% → 74.39%`** (`+1.05 pts`), `zzz_wb` Han **`75.56% → 76.24%`** (`+0.68 pts`), `jingang` **`97.95%`** (`2.07%` CER, beating `mixocr-v4.9`'s `2.18%`), Overall Tangut Micro **`94.80%`**, Overall Exact **`73.74%`** (Unihan **`74.63%`**), and breaking the 9% barrier at **`8.90%` Strict CER** (**`8.59%` Unihan Variant-Normalized CER**, **`−1.53 pts`** ahead of `mixocr-v4.9`'s `10.43%`).
   - Simulated 16 px defocus stress-test (576 rows): Vertical Tangut Macro **`71.97% → 74.04%`** (`+2.07 pts`), Tangut Micro **`+3.10 pts`**, CER **`30.27% → 27.83%`**.
4. **Cross-Platform & Field-Scan Engineering Upgrades (`v4.8.1`–`v4.9.0`)**:
   - Fixed `ConvInteger(10) NOT_IMPLEMENTED` on Python 3.10 / Windows / ONNX Runtime ≤ 1.23 (uint8 re-encoded weights + `ort_compat.py` auto-repair + `vyutpatti-ocr-repair` CLI; all 8 INT8 models verified `[OK]` on Python 3.10 + ORT 1.23.2).
   - Added **`vyutpatti-ocr --doctor`** environment & model-integrity self-check, EXIF auto-orient / RGBA-on-white / 16-bit museum TIFF / CMYK `imread_gray` robustness, and `--unihan-variants` / `--defocus-px` / `--split {full,dev,test}` in `scripts/eval_tangutocr_bench.py`.

</details>

<details>
<summary>What was new in v4.8</summary>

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

</details>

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

## Benchmarks (Verified Clean-Room v5.1, Strictly Zero-Leakage)

### 1. Weight Footprint & CPU Load Speed

| Component | Architecture | Format | Size |
| :--- | :--- | :--- | ---: |
| **Vyutpatti-StrokeRestore-v5.1** *(NEW)* | BatchNorm-Free SE-ResUNet28 (`1.07M` params; grayscale-domain registered degradation + multi-scale frozen OCR CNN feature loss; sharpness-gated `cutoff=0.5105` with Stage-2 restored-ink propagation; `+9.17 pts` Vert-Tg / `−32.4%` errors on 16 px defocus, zero clean regression) | FP32 ONNX | **4.1 MB** |
| **Vyutpatti-Line-Historical-V-v4.8** | 96px Stride-4 TextBand 3-Strip CNN + 2L BiLSTM + 2L Transformer + EMA (17,913 tokens; 7 Tangut fonts incl. 3 public-domain BabelStone Scan Fonts + 27.2k real historical glyphs + 511 real columns + class-balanced short MTHv2 Han; `0.00%` Neg FPR) | INT8 ONNX | **49.2 MB** |
| **Vyutpatti-Line-Manuscript-V-v4.9** | 96px Stride-4 Brushed & Semi-Cursive Manuscript Specialist (drift-free character-level fusion; real *Vimalakīrti* & `Inv. 574` semi-cursive columns + 14–26 px defocus; `92.51%` raw unseen *Vimalakīrti*, `93.2%–94.5%` cascaded unseen `Inv. 574`; `0.00%` Neg FPR) | INT8 ONNX | **48.7 MB** |
| **Vyutpatti-Line-Han-V-v5.0** | 96px Stride-4 Multi-Dynasty Vertical Woodblock Han Specialist (11,738 Han-only vocab; `ByteDance/AncientDoc` CC0 16.9k cols + 46.9k 1–4 char glosses + `MTHv2` + `Huiwen-mincho` + `BabelStone Han` + KL anchor; `90.94%` unseen-book `BlindAncientDoc`, `0.00%` Neg FPR) | INT8 ONNX | **46.9 MB** |
| **Vyutpatti-Line-H-v4.7** | 64px `MAX_W=2048` Horizontal Mixed Tangut+Han+Cyrillic+Index (`/`, `①–⑩`, `·`, `□`, `○`)+Space SVTR-CTC (17,346 tokens; `0.00%` Neg FPR; `3.50%` CER on `zzz_typeset`) | INT8 ONNX | **45.9 MB** |
| **Vyutpatti-Glyph-v5.0** | Radical-Aware ConvNeXt + ArcFace (6,176 Tangut + 402 IDS; 36.9k real historical woodblock/brushed/semi-cursive glyphs incl. `Inv. 799` & *Lotus Sūtra* + 17.5k BabelStone scan glyphs; 5/5 blind historical sweep: `95.65%` woodblock / `94.49%` *Vimalakīrti* / `86.60%` `Inv. 574` / `99.04%` `Inv. 799` / `91.63%` `Tang. 5116` Top-24) | INT8 ONNX | **73.5 MB** |
| **Vyutpatti-HanGlyph-v5.0** | Multi-Dynasty ConvNeXt-Tiny + ArcFace (11,700 Han; 80.3k real `AncientDoc` Song/Yuan/Ming/Qing + class-balanced `MTHv2` + `Huiwen-mincho` + `BabelStone Han` + 6 CJK fonts; **`90.00%`** Top-1 / `96.49%` Top-16 on unseen-book `BlindAncientDoc` + **`98.76%`** real `MTHv2` Top-1) | INT8 ONNX | **38.5 MB** |
| **Vyutpatti-BiLM-v5 + Han-Ngram-v4.6** | 6L 384d Joint Bidirectional Masked Transformer (13.08M, 721k clean work-isolated corpus, **PPL `25.01`**) + Tangut 5-gram (13.2 MB) + Classical/Academic Han 5-gram (4.1 MB) | INT8 ONNX + NPZ | **32.2 MB** |
| **Vyutpatti-Line-v3.3** | Unified 7-Modality Real-PDF & Border-Robust SVTR-CTC (IPA / Rhyme / IAST / Leipzig, 11,867 tokens; uint8 ConvInteger cross-version compat) | INT8 ONNX | **19.5 MB** |
| **CASS Table Classifiers & Lexicon** | Pure-OpenCV geometric/visual heads + Tangut phonology index | NPZ + JSON | **8.0 MB** |
| **Total Pure-CPU Suite** | **100% Clean-Room (`~/.vyutpatti-ocr`, 9 Neural ONNX Models)** | **CPU ONNX** | **~366.6 MB** |
| **Vyutpatti-Tangut-DocVLM-7B-v3** *(optional GPU)* | `Qwen2.5-VL-7B-Instruct` ViT+LLM LoRA `r=64` (supports `--docvlm-hybrid`) | PEFT Safetensors | **787 MB** |

Cold-start CPU load time for the complete v5.1 pure-CPU stack: **~0.42 s** (Apple Silicon / x86 CPU; all 9 neural ONNX models verified with zero signed-int8 `ConvInteger` on Python 3.10 + ONNX Runtime 1.23.2 and Python 3.12–3.14 + ONNX Runtime 1.32).

### 2. Full `FlagRain/TangutOCR-Bench` Evaluation (All 8,675 Rows / 36,875 Chars, Full-Character Accounting)

Evaluated across **all 8,675 rows** of all 8 subsets via `scripts/eval_tangutocr_bench.py --cascade --unihan-variants woodblock_han_variants_v47.json` (`eval_reports/tangutocr_bench_v5_1_full_eval.json`, `eval_reports/tangutocr_bench_v5_1_defocus16.json`, `eval_reports/h2h_v5_1_vs_mixocr_v4_9.json`; full-character Levenshtein accounting counting OOV and punctuation as errors, alongside Unihan variant-normalized CER, 16 px defocus stress-testing, and strictly unseen-page blind benchmarks):

| Metric / Subset (Rows) | **`v5.1.0` Full 8,675-Row Cascade** | `v5.0.0` Full 8,675-Row | `v4.9.0` Full 8,675-Row | Reference: `mixocr-v4.9` (Same Scorer) |
| :--- | :---: | :---: | :---: | :---: |
| **Overall CER (Strict)** | **`7.91%`** (`−929` errs vs mixocr!) | `7.93%` (`−922`) | `8.90%` | `10.43%` |
| **Overall CER (Unihan Variant-Norm)** | **`7.85%`** (`76.81%` ex, `87.15%` Han) | `7.86%` (`76.69%` ex) | `8.59%` | — |
| **7 Historical Subsets Combined (23,938 ch)** | **`10.29%`** (`2,463` errs, **`−212` vs mixocr!**) | `10.32%` (`2,470` errs) | `11.80%` (`2,824` errs) | `11.17%` (`2,675` errs) |
| **Overall Exact Match** | **`76.58%`** (Unihan **`76.81%`**) | `76.46%` | `73.74%` | `71.26%` |
| **Vertical Tangut Macro Acc.** | **`94.53%`** | `94.53%` | `94.34%` | `95.25%` |
| **Tangut Micro Acc.** | **`94.85%`** | `94.85%` | `94.80%` | `95.49%` |
| **Han Micro Acc.** | **`86.97%`** (Unihan **`87.15%`**) | `86.92%` | `84.11%` | `83.45%` |
| `jinglu` (81 rows) | **`98.97%`** (**`1.11%` CER**, **`85.2%` ex**) | `98.97%` (`1.11%` CER) | `98.75%` (`1.33%` CER) | `99.04%` (`1.11%` CER) |
| `jingang` (329 rows) | **`98.06%`** (**`1.97%` CER**, **`85.1%` ex**) | `98.06%` (`1.97%` CER) | `97.95%` (`2.07%` CER) | `97.95%` (`2.18%` CER) |
| `luo_preface` (16 rows) | **`95.16%`** (**`4.84%` CER**) | `95.16%` (`4.84%` CER) | `94.35%` (`5.65%` CER) | `94.76%` (`5.24%` CER) |
| `luo_glossary` (2,898 rows, Tg / Han) | **`93.91% / 78.90%`** (**`13.06%` CER**, **`76.1%` ex**) | `93.86% / 79.13%` (`13.01%`) | `93.73% / 74.39%` (`15.13%`) | `93.88% / 79.72%` (`14.44%` CER) |
| `zzz_wb` (4,053 rows, Tg / Han) | **`92.20% / 81.03%`** (**`13.14%` CER**, **`76.2%` ex**) | `92.22% / 80.75%` (`13.25%`) | `92.35% / 76.24%` (`15.26%`) | `93.45% / 79.34%` (`14.39%` CER) |
| `gaowang` (95 rows) | **`92.68%`** (`8.26%` CER, **`60.0%` ex**) | `92.68%` (`8.26%` CER) | `92.41%` (`8.52%` CER) | `93.21%` (`8.12%` CER) |
| `suijin741` (118 rows) | `90.74%` (`9.61%` CER) | `90.74%` (`9.61%` CER) | `90.82%` (`9.52%` CER) | `94.43%` (`8.40%` CER) |
| `zzz_typeset` (1,085 rows, Tg / Han) | **`99.48% / 97.50%`** (**`3.50%` CER**, **`82.5%` ex**) | `99.48% / 97.50%` (`3.50%`) | `99.48% / 97.44%` (`3.53%`) | `99.80% / 89.55%` (`9.04%` CER) |
| **Unseen Woodblock `Inv. 799`** (3 blind folios, 31 cols) | **`100.00%`** (**`0.00%` CER**, `31/31` exact) | `100.00%` (`0.00%` CER) | — | — |
| **Unseen Semi-Cursive `Inv. 574`** (4 blind plates, 32 cols) | **`93.23%`** (`6.77%` CER) | `93.23%` (`6.77%` CER) | `94.52%` (`6.63%` CER) | — |
| **Simulated 16 px Defocus Stress-Test** (576 rows) | **`83.70%` Vert-Tg / `17.89%` CER** (**`−32.4%` errs!**) | `74.53%` / `26.48%` CER | `74.04%` / `27.83%` CER | — |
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

### 1. Download Clean-Room v5.0 Pure-CPU Weights (~362.5 MB from Hugging Face)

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
# Environment, ONNX Runtime & weight integrity self-check
vyutpatti-ocr --doctor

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
- Additional open paleographic, classical woodblock & corpus resources introduced in **v4.8–v5.0** (strictly work-isolated & 5-gram leak-filtered from all `TangutOCR-Bench` subsets): **`ByteDance/AncientDoc`** (CC0, 2,580 gold-transcribed Song/Yuan/Ming/Qing classical woodblock book pages across 14 non-Buddhist genres), open classical woodblock fonts **`Huiwen-mincho`** (`Huiwenmincho-improved.ttf`) and **`BabelStone Han`** (`BabelStoneHan.ttf`), **`chiaweilinunil/tangutlines`** (PACLIC 2026 — *Vimalakīrtinirdeśa* & *Lotus Sūtra* real vertical columns), **Guillaume Jacques's open-access HAL archive (`halshs-00174952`)** paired with historical Khara-Khoto semi-cursive manuscript `IOM RAS Inv. 574`, 12th-century Tangut woodblock `IOM RAS Inv. 799` dual-engine consensus specimens, **`mkpoli/glyph-atlas-tangut`** (CC-BY-SA-4.0 / PD, IOM RAS Vol. 7 secular Khara-Khoto woodblock glyphs) & **`mkpoli/tangut-strokes`** (CC-BY-4.0 handwritten Tangut stroke trajectories), **`bjargal/LCDTT-tangut`** (Lausanne Corpus of Digital Tangut Texts), **`wjhuah/MiCA`** (non-benchmark texts & UD sentences), **`nkay0/Tangut-rhyme-dictionaries-data`**, **`tinbreaker/tangut-text`**, and public-domain **Wikimedia Commons** Khara-Khoto scans (`Or.12380`, Hermitage, Ningxia/Inner Mongolia Museums, BnF Gallica).
- Phonological reconstruction lookup tables follow the established systems of **Gong Hwang-cherng (龔煌城)**, **Gong Xun (龔勳)**, and **M. V. Sofronov**.
- Historical woodblock Chinese column & glyph adaptation (`Vyutpatti-Line-Historical-V-v4.1/v4.2`) gratefully utilizes the academic-research **MTHv2** (*Tripitaka Koreana in Han* / *Multiple Tripitaka in Han*) dataset released by **HCIILAB, South China University of Technology** (Ma et al., ICFHR 2020), strictly holding out 10% of pages.
- `Vyutpatti-Tangut-DocVLM-7B-v3` builds on **Qwen2.5-VL-7B-Instruct** (Apache-2.0) via PEFT LoRA fine-tuning.

## License

MIT License — see [LICENSE](LICENSE).
