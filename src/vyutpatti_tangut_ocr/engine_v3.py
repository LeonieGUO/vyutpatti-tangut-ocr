#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.0 — Unified Clean-Room OCR Engine (`engine_v3.py`).

100% independent Tangut OCR suite (zero third-party Tangut OCR dependencies):
  - `Vyutpatti-Glyph-v3`  : Radical-Aware Dual-Head ConvNeXt + ArcFace (6,176 Unicode Tangut)
  - `Vyutpatti-Line-v3`   : Unified Multi-Script SVTR-CTC (Tangut + Han + IPA + Rhyme + IAST + Leipzig)
  - `Vyutpatti-BiLM-v3`   : Joint Bidirectional Tangut Masked Transformer + Kneser-Ney 5-gram
  - `layout_v3`           : Clean-room vertical (R->L) & horizontal (T->B) page segmenter
  - `vlm_tier2` (optional): GPU `Vyutpatti-Tangut-VLM-OCR-3B` proofreading for severe manuscripts
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from .bilm_v3 import VyutpattiBiLMV3, VyutpattiNgramLM
from .glyph_v3 import VyutpattiGlyphV3, normalize_ink_96
from .han_glyph_v4 import VyutpattiHanGlyphV4
from .layout_v3 import segment_page_lines
from .line_v3 import VyutpattiLineV3
from .stroke_restore_v5 import VyutpattiStrokeRestoreV5


def default_ocr_home() -> Path:
    return Path(os.environ.get("VYUTPATTI_OCR_HOME") or (Path.home() / ".vyutpatti-ocr"))


def imread_gray(path: Path) -> np.ndarray:
    """
    Robust historical-document image loader:
      - Auto-applies mobile EXIF orientation tags (`ImageOps.exif_transpose`)
      - Composites RGBA/LA transparency onto white paper (prevents black-background ink inversion)
      - Converts 16-bit museum TIFFs (`I;16`/`uint16`) and CMYK scans cleanly to 8-bit grayscale
    Falls back to OpenCV `imdecode` if Pillow cannot decode the file.
    """
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                im = Image.alpha_composite(bg, rgba).convert("L")
                return np.array(im, dtype=np.uint8)
            if im.mode.startswith("I;16") or im.mode == "I":
                arr16 = np.array(im, dtype=np.float32)
                hi = float(np.percentile(arr16, 99.5)) if arr16.size else 65535.0
                lo = float(np.percentile(arr16, 0.5)) if arr16.size else 0.0
                if hi > lo:
                    arr8 = np.clip((arr16 - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
                else:
                    arr8 = np.clip(arr16 / 257.0, 0.0, 255.0).astype(np.uint8)
                return arr8
            if im.mode == "CMYK":
                im = im.convert("RGB").convert("L")
                return np.array(im, dtype=np.uint8)
            return np.array(im.convert("L"), dtype=np.uint8)
    except Exception:
        g = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
        if g is None:
            sys.exit(f"Cannot read image: {path}")
        return g


def run_doctor(ocr_home: Optional[Path] = None) -> int:
    """Environment, ONNX Runtime compatibility, weight integrity & GPU self-check (`--doctor`)."""
    import platform
    import onnxruntime as ort
    from . import __version__
    from .ort_compat import create_cpu_session

    home = Path(ocr_home) if ocr_home else default_ocr_home()
    print(f"Vyutpatti-Tangut-OCR v{__version__} — Environment Self-Check (--doctor)")
    print(f"  Python      : {platform.python_version()} ({platform.system()} {platform.machine()})")
    print(f"  ONNXRuntime : {ort.__version__} | providers={ort.get_available_providers()}")
    try:
        import onnx as _onnx  # noqa: F401
        has_onnx = True
    except ImportError:
        has_onnx = False
    ort_parts = tuple(int(p) for p in ort.__version__.split(".")[:2] if p.isdigit())
    if ort_parts < (1, 24) and not has_onnx:
        print("  [WARN] onnxruntime < 1.24 without `onnx` package: install `onnx` (`pip install -e \".[compat]\"`) or re-download weights if loading older INT8 models.")
    else:
        print(f"  ORT Compat  : OK (onnx installed={has_onnx})")

    # Optional GPU check for Tier-2 VLM / DocVLM
    try:
        import torch
        if torch.cuda.is_available():
            gpu_str = f"CUDA ({torch.cuda.get_device_name(0)})"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            gpu_str = "Apple Silicon MPS"
        else:
            gpu_str = "CPU only (torch installed)"
    except ImportError:
        gpu_str = "CPU only (pure-CPU ONNX mode; torch optional)"
    print(f"  Accelerator : {gpu_str}")
    print(f"  OCR Home    : {home} (exists={home.exists()})")

    expected = [
        ("line_v3/vyutpatti_line_v3_int8.onnx", True),
        ("line_hist_v4/vyutpatti_line_hist_v4_int8.onnx", True),
        ("line_h_v4/vyutpatti_line_h_v4_int8.onnx", False),
        ("line_manuscript_v4/vyutpatti_line_manuscript_v4_int8.onnx", False),
        ("line_han_v4/vyutpatti_line_han_v4_int8.onnx", False),
        ("glyph_v3/vyutpatti_glyph_v3_int8.onnx", True),
        ("han_glyph_v4/vyutpatti_han_glyph_v4_int8.onnx", False),
        ("bilm_v4/vyutpatti_bilm_v4_int8.onnx", False),
        ("stroke_restore_v5/vyutpatti_stroke_restore_v5.onnx", False),
        ("stroke_restore_v5/vyutpatti_stroke_restore_lowdpi_v6.onnx", False),
    ]
    missing_core = 0
    load_errors = 0
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.log_severity_level = 3
    for rel, required in expected:
        p = home / rel
        if not p.exists():
            tag = "MISS [REQUIRED]" if required else "MISS (optional)"
            if required:
                missing_core += 1
            print(f"  [{tag:15s}] {rel}")
            continue
        mb = p.stat().st_size / (1024 * 1024)
        try:
            create_cpu_session(p, so)
            print(f"  [OK  {mb:5.1f} MB   ] {rel}")
        except Exception as exc:
            load_errors += 1
            print(f"  [FAIL           ] {rel} -> {exc}")

    if missing_core or load_errors:
        print(f"\nDoctor found {missing_core} missing core weight(s) and {load_errors} load error(s).")
        if missing_core:
            print("  Run: vyutpatti-ocr-download")
        return 1
    print("\nAll core pure-CPU ONNX models loaded cleanly. Ready!")
    return 0


def _is_tangut_char(ch: str) -> bool:
    if not ch or len(ch) != 1:
        return False
    cp = ord(ch)
    return (0x17000 <= cp <= 0x187FF) or (0x18D00 <= cp <= 0x18D7F)


def _is_han_char(ch: str) -> bool:
    if not ch or len(ch) != 1:
        return False
    cp = ord(ch)
    return (0x3400 <= cp <= 0x4DBF) or (0x4E00 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF)


# Uniquely Cyrillic letters (not visually confusable with Latin)
_STRICT_CYRILLIC_CHARS = frozenset("БГДЁЖЗИЙЛПФЦЧШЩЪЫЬЭЮЯбгдёжзийлнпфцчшщъыьэюя")
_CYRILLIC_TO_LATIN_HOMOGLYPHS = str.maketrans(
    {
        "А": "A",
        "В": "B",
        "Е": "E",
        "К": "K",
        "М": "M",
        "Н": "H",
        "О": "O",
        "Р": "P",
        "С": "C",
        "Т": "T",
        "Х": "X",
        "У": "Y",
        "а": "a",
        "в": "B",
        "е": "e",
        "к": "k",
        "м": "m",
        "о": "o",
        "р": "p",
        "с": "c",
        "т": "t",
        "х": "x",
        "у": "y",
    }
)
_ALNUM_CYR_TOKEN_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")
_LACUNA_KANGXI_RE = re.compile(r"囗(?![部旁框字])")


def normalize_script_homoglyphs(text: str) -> str:
    """
    Resolve cross-script visual homoglyphs introduced when a unified recognizer
    covers Latin, Cyrillic, Han, and Tangut simultaneously:
      1. Converts Cyrillic-confusable letters inside Latin/numeric tokens (e.g.
         folio citations `05а2` -> `05a2`, `（в22a` -> `（B22a`) back to Latin while
         strictly preserving genuine Cyrillic words (`инв. №`, `П.К.Кознов`) and
         Cyrillic prepositions adjacent to genuine Cyrillic words.
      2. Normalizes standalone Kangxi radical `囗` (U+56D7) to the philological
         lacuna box `□` (U+25A1) unless explicitly discussing the radical (`囗部`).
    """
    if not text:
        return text

    if any(("А" <= ch <= "я" or ch in "Ёё") for ch in text):

        def _fix_token(m: re.Match) -> str:
            tok = m.group(0)
            if any(ch in _STRICT_CYRILLIC_CHARS for ch in tok):
                return tok
            if not any(("А" <= ch <= "я" or ch in "Ёё") for ch in tok):
                return tok
            s0, s1 = m.start(), m.end()
            ctx = text[max(0, s0 - 6) : s0] + text[s1 : min(len(text), s1 + 6)]
            if any(ch in _STRICT_CYRILLIC_CHARS for ch in ctx) and not any(
                ch.isdigit() or ("A" <= ch <= "z") for ch in tok
            ):
                return tok
            return tok.translate(_CYRILLIC_TO_LATIN_HOMOGLYPHS)

        text = _ALNUM_CYR_TOKEN_RE.sub(_fix_token, text)

    if "囗" in text:
        text = _LACUNA_KANGXI_RE.sub("□", text)
    return text


def _fuse_line_han_glyph_cands(
    line_cands: List[Tuple[str, float]],
    han_glyph_cands: List[Tuple[str, float]],
    line_top1_prob: float,
    *,
    high_authority: bool = False,
) -> List[Tuple[str, float]]:
    """
    Adaptive probability fusion between Line CTC per-char candidates and
    upright HanGlyph-v4.3 ConvNeXt-Tiny + ArcFace candidates for low-confidence Han chars.
    When `high_authority=True` (e.g., verifying smaller-vocab Line-v3.3 Han outputs with
    the 10,500-char HanGlyph-v4.3 specialist), confident HanGlyph predictions can rescue
    OOV/traditional Han characters even when the line model was overconfident.
    """
    if not han_glyph_cands:
        return line_cands
    if not line_cands:
        return han_glyph_cands

    top1_is_han = _is_han_char(line_cands[0][0])
    if not top1_is_han:
        han_mass = sum(float(p) for c, p in line_cands if _is_han_char(c))
        if han_mass < 0.14 and float(han_glyph_cands[0][1]) < 0.82:
            return line_cands
        w_glyph = 0.42 if line_top1_prob < 0.55 else 0.28
    elif high_authority:
        if line_top1_prob < 0.55:
            w_glyph = 0.78
        elif line_top1_prob < 0.80:
            w_glyph = 0.66
        elif float(han_glyph_cands[0][1]) >= 0.86:
            w_glyph = 0.58
        else:
            w_glyph = 0.40
    elif line_top1_prob < 0.45:
        w_glyph = 0.68
    elif line_top1_prob < 0.65:
        w_glyph = 0.54
    else:
        w_glyph = 0.44 if float(han_glyph_cands[0][1]) >= 0.90 else 0.38
    w_line = 1.0 - w_glyph

    scores: Dict[str, float] = {}
    for ch, p in line_cands:
        if top1_is_han and not _is_han_char(ch):
            continue
        scores[ch] = scores.get(ch, 0.0) + w_line * float(p)
    for ch, p in han_glyph_cands:
        if _is_han_char(ch):
            g_scale = 1.0 if top1_is_han else min(1.0, 0.55 + sum(float(lp) for lc, lp in line_cands if _is_han_char(lc)))
            scores[ch] = scores.get(ch, 0.0) + w_glyph * g_scale * float(p)

    line_top5 = {c for c, _ in line_cands[:5]}
    glyph_top5 = {c for c, _ in han_glyph_cands[:5]}
    for ch in line_top5 & glyph_top5:
        if ch in scores:
            scores[ch] *= 1.18

    if not scores:
        return line_cands
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:16]
    tot = sum(p for _, p in ranked) or 1.0
    return [(c, round(p / tot, 6)) for c, p in ranked]


def _rescore_han_run_ngram(
    run_cands: List[List[Tuple[str, float]]],
    han_ngram: VyutpattiNgramLM,
    *,
    alpha: float = 0.24,
    gamma: float = 0.55,
    beam_size: int = 12,
    uncertain_thresh: float = 0.88,
) -> List[str]:
    """Conservative 5-gram Classical Han beam rescoring over uncertain positions in a Han run."""
    n = len(run_cands)
    if n < 2:
        return [c[0][0] if c else "" for c in run_cands]
    beams: List[Tuple[str, float]] = [("", 0.0)]
    for i in range(n):
        cands_i = run_cands[i]
        if not cands_i:
            continue
        top1_ch, top1_p = cands_i[0]
        # Lock high-confidence visual Han characters so LM never hallucinates over clear glyphs
        step_cands = [(top1_ch, top1_p)] if float(top1_p) >= uncertain_thresh else cands_i[:10]
        nxt: List[Tuple[str, float]] = []
        for pre, sc in beams:
            for ch, pv in step_cands:
                vlp = math.log(max(float(pv), 1e-6))
                ng = (han_ngram.logp(pre, ch) - gamma * han_ngram.logp("", ch)) if pre else 0.0
                nxt.append((pre + ch, sc + vlp + alpha * ng))
        nxt.sort(key=lambda x: -x[1])
        beams = nxt[:beam_size]
    return list(beams[0][0]) if beams else [c[0][0] if c else "" for c in run_cands]


def _fuse_line_glyph_cands(
    line_cands: List[Tuple[str, float]],
    glyph_cands: List[Tuple[str, float]],
    line_top1_prob: float,
) -> List[Tuple[str, float]]:
    """
    Adaptive probability fusion between Line CTC per-char candidates and
    upright Glyph-v4.2 Radical-ConvNeXt + ArcFace candidates.
    When Line confidence is low, Glyph receives higher authority.
    Preserves non-Tangut line candidates in mixed Tangut-Han contexts so genuine
    Han glyphs are only overridden when Glyph-v4.2 + CTC cross-script evidence is strong.
    """
    if not glyph_cands:
        return line_cands
    if not line_cands:
        return glyph_cands

    top1_is_tangut = _is_tangut_char(line_cands[0][0])

    # Smoothly shift weight toward Glyph-v4.2 when Line CTC confidence drops
    if not top1_is_tangut:
        # Cross-script rescue mode: protect genuine Han characters unless Tangut evidence is strong
        tg_mass = sum(float(p) for c, p in line_cands if _is_tangut_char(c))
        if tg_mass < 0.12 and float(glyph_cands[0][1]) < 0.80:
            return line_cands
        w_glyph = 0.45 if line_top1_prob < 0.55 else 0.30
    elif line_top1_prob < 0.45:
        w_glyph = 0.72
    elif line_top1_prob < 0.65:
        w_glyph = 0.58
    else:
        w_glyph = 0.42
    w_line = 1.0 - w_glyph

    scores: Dict[str, float] = {}
    for ch, p in line_cands:
        if top1_is_tangut and not _is_tangut_char(ch):
            continue
        scores[ch] = scores.get(ch, 0.0) + w_line * float(p)
    for ch, p in glyph_cands:
        if _is_tangut_char(ch):
            # In cross-script mode, scale Tangut glyph prior slightly by line Tangut plausibility
            g_scale = 1.0 if top1_is_tangut else min(1.0, 0.55 + sum(float(lp) for lc, lp in line_cands if _is_tangut_char(lc)))
            scores[ch] = scores.get(ch, 0.0) + w_glyph * g_scale * float(p)

    # Small consensus bonus when both engines agree in their Top-5
    line_top5 = {c for c, _ in line_cands[:5]}
    glyph_top5 = {c for c, _ in glyph_cands[:5]}
    for ch in line_top5 & glyph_top5:
        if ch in scores:
            scores[ch] *= 1.18

    if not scores:
        return line_cands
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:16]
    tot = sum(p for _, p in ranked) or 1.0
    return [(c, round(p / tot, 6)) for c, p in ranked]


class VyutpattiOCREngine:
    """Unified clean-room v3/v4 Tangut OCR engine (pure CPU ONNX + 3-stage cascade + optional GPU VLM Tier-2)."""

    def __init__(
        self,
        ocr_home: Optional[Path] = None,
        *,
        threads: int = 4,
        load_glyph: bool = True,
        load_line: bool = True,
        load_bilm: bool = True,
        vlm_model: Optional[str] = None,
    ) -> None:
        self.home = ocr_home or default_ocr_home()
        self.glyph: Optional[VyutpattiGlyphV3] = None
        self.han_glyph: Optional[VyutpattiHanGlyphV4] = None
        self.line: Optional[VyutpattiLineV3] = None
        self.line_h: Optional[VyutpattiLineV3] = None
        self.line_hist: Optional[VyutpattiLineV3] = None
        self.line_manuscript: Optional[VyutpattiLineV3] = None
        self.line_han: Optional[VyutpattiLineV3] = None
        self.stroke_restore: Optional[VyutpattiStrokeRestoreV5] = None
        self.bilm: Optional[VyutpattiBiLMV3] = None
        self.han_ngram: Optional[VyutpattiNgramLM] = None
        self.vlm = None

        if load_glyph and (self.home / "glyph_v3" / "vyutpatti_glyph_v3.json").exists():
            self.glyph = VyutpattiGlyphV3(self.home / "glyph_v3", threads=threads)
        if load_glyph and (self.home / "han_glyph_v4" / "vyutpatti_han_glyph_v4.json").exists():
            self.han_glyph = VyutpattiHanGlyphV4(self.home / "han_glyph_v4", threads=threads)
        if load_line and (self.home / "line_v3" / "vyutpatti_line_v3.json").exists():
            self.line = VyutpattiLineV3(self.home / "line_v3", threads=threads)
        if load_line and (self.home / "line_h_v4" / "vyutpatti_line_h_v4.json").exists():
            self.line_h = VyutpattiLineV3(
                self.home / "line_h_v4",
                threads=threads,
                meta_filename="vyutpatti_line_h_v4.json",
            )
        if load_line and (self.home / "line_hist_v4" / "vyutpatti_line_hist_v4.json").exists():
            self.line_hist = VyutpattiLineV3(
                self.home / "line_hist_v4",
                threads=threads,
                meta_filename="vyutpatti_line_hist_v4.json",
            )
        if load_line and (self.home / "line_manuscript_v4" / "vyutpatti_line_manuscript_v4.json").exists():
            self.line_manuscript = VyutpattiLineV3(
                self.home / "line_manuscript_v4",
                threads=threads,
                meta_filename="vyutpatti_line_manuscript_v4.json",
            )
        if load_line and (self.home / "line_han_v4" / "vyutpatti_line_han_v4.json").exists():
            self.line_han = VyutpattiLineV3(
                self.home / "line_han_v4",
                threads=threads,
                meta_filename="vyutpatti_line_han_v4.json",
            )
        if load_line and (self.home / "stroke_restore_v5" / "vyutpatti_stroke_restore_v5.json").exists():
            self.stroke_restore = VyutpattiStrokeRestoreV5(self.home / "stroke_restore_v5", threads=threads)
        if load_bilm:
            if (self.home / "bilm_v4" / "vyutpatti_bilm_v4.json").exists():
                self.bilm = VyutpattiBiLMV3(self.home / "bilm_v4", threads=threads)
            elif (self.home / "bilm_v3" / "vyutpatti_bilm_v3.json").exists():
                self.bilm = VyutpattiBiLMV3(self.home / "bilm_v3", threads=threads)
            han_ng_p = self.home / "bilm_v4" / "vyutpatti_han_ngram_v4.npz"
            if han_ng_p.exists():
                self.han_ngram = VyutpattiNgramLM(han_ng_p)
        if vlm_model:
            from .vlm_tier2 import VyutpattiVLMTier2

            self.vlm = VyutpattiVLMTier2(vlm_model)

    def read_glyph(self, gray: np.ndarray, *, top_k: int = 24, cursive_boost: float = 0.0) -> Dict:
        if self.glyph is None:
            raise RuntimeError(f"Glyph-v3 weights not found under {self.home / 'glyph_v3'}")
        res = self.glyph.recognize(gray, top_k=top_k, three_view=True, cursive_boost=cursive_boost)
        res.pop("embedding", None)
        return res

    def read_glyph_sequence(
        self,
        crops: List[np.ndarray],
        *,
        top_k: int = 24,
        cursive_boost: float = 0.0,
        use_bilm: bool = True,
    ) -> Dict:
        if self.glyph is None:
            raise RuntimeError(f"Glyph-v3 weights not found under {self.home / 'glyph_v3'}")
        seq_cands = []
        per_glyph = []
        for g in crops:
            r = self.glyph.recognize(g, top_k=top_k, three_view=True, cursive_boost=cursive_boost)
            seq_cands.append(r["candidates"])
            per_glyph.append({"raw_top1": r["char"], "radicals": r["radicals"], "top5": r["candidates"][:5]})

        if use_bilm and self.bilm is not None:
            rescored = self.bilm.rescore(seq_cands)
        else:
            raw = "".join(p["raw_top1"] for p in per_glyph)
            rescored = {"text": raw, "raw_top1_text": raw, "changed_positions": []}

        return {**rescored, "glyphs": per_glyph}

    def read_line(
        self,
        gray: np.ndarray,
        *,
        script: str = "auto",
        vertical: bool = False,
        use_vlm: bool = False,
        use_cascade: bool = True,
        glyph_verify_thresh: float = 0.94,
        cursive_boost: float = 0.0,
        use_bilm: bool = True,
        use_historical: bool = True,
        lm_alpha: float = 0.0,
        lm_gamma: float = 1.0,
        tta_thresh: float = 0.0,
        three_view_thresh: float = 0.72,
    ) -> Dict:
        # Smart branch routing:
        #   - Vertical woodblock/manuscript -> 96px Line-Historical-V-v4
        #   - Horizontal Tangut/Han/Mixed   -> 96px Line-H-v4 (when installed)
        #   - IPA / Rhyme / IAST / Leipzig  -> 7-modality Line-v3.3
        if vertical and use_historical and script in ("auto", "tangut", "han") and self.line_hist is not None:
            active_line = self.line_hist
            engine_tag = "line_hist_v4"
        elif (not vertical) and script in ("auto", "tangut", "han") and self.line_h is not None:
            active_line = self.line_h
            engine_tag = "line_h_v4"
        else:
            active_line = self.line
            engine_tag = "line_v3"
        draft = ""
        final = ""
        cascade_meta: Dict = {
            "glyph_verified": 0,
            "han_glyph_verified": 0,
            "glyph_three_view": 0,
            "cross_script_rescued": 0,
            "bilm_changed": 0,
            "han_lm_changed": 0,
            "tta_used": False,
            "manuscript_specialist_used": False,
            "han_specialist_used": False,
            "stroke_restored": False,
            "ngram_fused": False,
            "engine": engine_tag,
        }

        if active_line is not None:
            if not use_cascade or script in ("ipa", "rhyme", "iast", "leipzig"):
                draft = active_line.recognize_line(gray, script=script, vertical=vertical)
                final = draft
            else:
                ngram_lm = self.bilm.ngram if (use_bilm and self.bilm is not None) else None
                use_shallow_lm = bool(ngram_lm is not None and lm_alpha > 0.0 and vertical and active_line is self.line_hist)
                use_tta = tta_thresh if (vertical and active_line is self.line_hist) else 0.0
                aux_ms = self.line_manuscript if (vertical and active_line is self.line_hist) else None
                aux_han = self.line_han if (vertical and active_line is self.line_hist) else None
                aligned = active_line.recognize_with_alignment(
                    gray,
                    script=script,
                    vertical=vertical,
                    ngram_lm=ngram_lm if use_shallow_lm else None,
                    lm_alpha=lm_alpha if use_shallow_lm else 0.0,
                    lm_gamma=lm_gamma,
                    tta_thresh=use_tta,
                    aux_line=aux_ms,
                    aux_thresh=0.96,
                    aux_weight=0.58,
                    aux_tangut_only=True,
                    aux_han_line=aux_han,
                    aux_han_thresh=1.01,
                    aux_han_weight=0.60,
                    stroke_restorer=self.stroke_restore if active_line in (self.line_hist, self.line_h) else None,
                )
                cascade_meta["tta_used"] = bool(aligned.get("tta_used", False))
                cascade_meta["manuscript_specialist_used"] = bool(aligned.get("aux_used", False))
                cascade_meta["han_specialist_used"] = bool(aligned.get("han_aux_used", False))
                cascade_meta["stroke_restored"] = bool(aligned.get("stroke_restored", False))
                cascade_meta["ngram_fused"] = use_shallow_lm
                draft = aligned["text"]
                chars = list(draft)
                spans = aligned["char_spans"]
                probs = aligned["char_probs"]
                char_topk = aligned.get("char_topk") or [[(c, p)] for c, p in zip(chars, probs)]
                restored_ink = aligned.get("restored_ink")
                prep_meta = aligned.get("prep_meta")

                def _crop_glyph_patch(s0_i: int, s1_i: int, H_i: int, W_i: int) -> np.ndarray:
                    if restored_ink is not None and prep_meta is not None:
                        cw_pad = max(float(prep_meta.get("cw_pad", 1.0)), 1.0)
                        nw = float(prep_meta.get("nw", restored_ink.shape[1]))
                        xs_min = float(prep_meta.get("xs_min", 0.0))
                        pad_x = float(prep_meta.get("pad_x", 0.0))
                        scale_x = nw / cw_pad
                        x0_r = max(0, int(round((s0_i - xs_min + pad_x) * scale_x)))
                        x1_r = min(restored_ink.shape[1], int(round((s1_i - xs_min + pad_x) * scale_x)))
                        if x1_r - x0_r >= 6:
                            patch_ink = restored_ink[:, x0_r:x1_r]
                            if vertical:
                                patch_ink = np.rot90(patch_ink, k=-1)
                            # Keep normalized float32 ink directly so normalize_ink_96 does not
                            # re-run Otsu/thresholding and clip faint restored strokes.
                            return np.clip(patch_ink, 0.0, 1.0).astype(np.float32)
                    return gray[max(0, s0_i) : min(H_i, s1_i), :] if vertical else gray[:, max(0, s0_i) : min(W_i, s1_i)]

                # Stage 2: Batched upright single-glyph re-verification on low-confidence Tangut
                # and cross-script-ambiguous chars (3-view morphological ensemble for severe cases)
                fused_cands: List[List[Tuple[str, float]]] = [list(c) for c in char_topk]
                if self.glyph is not None and len(chars) == len(spans):
                    H, W = gray.shape[:2]
                    fast_pos: List[int] = []
                    fast_probs: List[float] = []
                    fast_sq: List[np.ndarray] = []
                    hard_pos: List[int] = []
                    hard_probs: List[float] = []
                    hard_sq: List[np.ndarray] = []

                    for i, ch in enumerate(chars):
                        p_i = float(probs[i]) if i < len(probs) else 1.0
                        if p_i >= glyph_verify_thresh:
                            continue
                        is_tg = _is_tangut_char(ch)
                        has_tg_alt = (not is_tg) and any(_is_tangut_char(c) for c, _ in fused_cands[i][:6])
                        if not is_tg and not has_tg_alt:
                            continue
                        s0, s1 = spans[i]
                        if s1 - s0 < 6:
                            continue
                        crop = _crop_glyph_patch(s0, s1, H, W)
                        if crop.size == 0:
                            continue
                        sq = normalize_ink_96(crop)
                        if sq is None:
                            continue
                        if p_i < three_view_thresh:
                            hard_pos.append(i)
                            hard_probs.append(p_i)
                            hard_sq.append(sq)
                        else:
                            fast_pos.append(i)
                            fast_probs.append(p_i)
                            fast_sq.append(sq)

                    g_chars = self.glyph.chars
                    for b_pos, b_probs, b_sq, use_3v in (
                        (fast_pos, fast_probs, fast_sq, False),
                        (hard_pos, hard_probs, hard_sq, True),
                    ):
                        if not b_sq:
                            continue
                        g_probs, _, _ = self.glyph.infer_batch(
                            b_sq,
                            three_view=use_3v,
                            cursive_boost=cursive_boost,
                            temperature=0.90,
                        )
                        for bi, pos_i in enumerate(b_pos):
                            prev_ch = chars[pos_i]
                            pv = g_probs[bi]
                            top_ids = np.argsort(-pv)[:16]
                            g_cands = [(g_chars[int(j)], float(pv[int(j)])) for j in top_ids]
                            fused_cands[pos_i] = _fuse_line_glyph_cands(fused_cands[pos_i], g_cands, b_probs[bi])
                            chars[pos_i] = fused_cands[pos_i][0][0]
                            cascade_meta["glyph_verified"] += 1
                            if use_3v:
                                cascade_meta["glyph_three_view"] += 1
                            if (not _is_tangut_char(prev_ch)) and _is_tangut_char(chars[pos_i]):
                                cascade_meta["cross_script_rescued"] += 1

                # Stage 2b: Batched upright single-Han verification (`HanGlyph-v4.3`) on low-confidence Han chars
                if self.han_glyph is not None and len(chars) == len(spans):
                    H, W = gray.shape[:2]
                    han_high_auth = bool(vertical and active_line is self.line_hist)
                    han_thresh = glyph_verify_thresh if han_high_auth else min(glyph_verify_thresh, 0.88)
                    is_short_vert = bool(vertical and active_line is self.line_hist and len(chars) <= 2)
                    h_fast_pos: List[int] = []
                    h_fast_probs: List[float] = []
                    h_fast_sq: List[np.ndarray] = []
                    h_hard_pos: List[int] = []
                    h_hard_probs: List[float] = []
                    h_hard_sq: List[np.ndarray] = []
                    for i, ch in enumerate(chars):
                        p_i = float(probs[i]) if i < len(probs) else 1.0
                        is_han = _is_han_char(ch)
                        has_adj_han = (i > 0 and _is_han_char(chars[i - 1])) or (i + 1 < len(chars) and _is_han_char(chars[i + 1]))
                        eff_thresh = max(han_thresh, 0.96) if (han_high_auth and has_adj_han and not is_han) else han_thresh
                        if p_i >= eff_thresh:
                            continue
                        has_han_alt = (not is_han) and (
                            (p_i < glyph_verify_thresh and any(_is_han_char(c) for c, _ in fused_cands[i][:6]))
                            or (is_short_vert and p_i < 0.88)
                            or (han_high_auth and has_adj_han and p_i < 0.96)
                        )
                        if not is_han and not has_han_alt:
                            continue
                        s0, s1 = spans[i]
                        if s1 - s0 < 6:
                            continue
                        crop = _crop_glyph_patch(s0, s1, H, W)
                        if crop.size == 0:
                            continue
                        sq = normalize_ink_96(crop)
                        if sq is None:
                            continue
                        if p_i < three_view_thresh:
                            h_hard_pos.append(i); h_hard_probs.append(p_i); h_hard_sq.append(sq)
                        else:
                            h_fast_pos.append(i); h_fast_probs.append(p_i); h_fast_sq.append(sq)

                    for b_pos, b_probs, b_sq, use_3v in (
                        (h_fast_pos, h_fast_probs, h_fast_sq, False),
                        (h_hard_pos, h_hard_probs, h_hard_sq, True),
                    ):
                        if not b_sq:
                            continue
                        hg_cands_list = self.han_glyph.infer_batch_topk(b_sq, top_k=16, three_view=use_3v)
                        for bi, pos_i in enumerate(b_pos):
                            prev_ch = chars[pos_i]
                            fused_cands[pos_i] = _fuse_line_han_glyph_cands(
                                fused_cands[pos_i],
                                hg_cands_list[bi],
                                b_probs[bi],
                                high_authority=han_high_auth,
                            )
                            chars[pos_i] = fused_cands[pos_i][0][0]
                            cascade_meta["han_glyph_verified"] += 1
                            if (not _is_han_char(prev_ch)) and _is_han_char(chars[pos_i]):
                                cascade_meta["cross_script_rescued"] += 1

                # Stage 3a: Bidirectional BiLM rescoring over contiguous Tangut runs (length >= 2)
                if use_bilm and self.bilm is not None and chars:
                    n = len(chars)
                    idx_i = 0
                    while idx_i < n:
                        if _is_tangut_char(chars[idx_i]):
                            j = idx_i
                            while j < n and _is_tangut_char(chars[j]):
                                j += 1
                            if j - idx_i >= 2:
                                run_cands = []
                                for pos in range(idx_i, j):
                                    tg_only = [(c, p) for c, p in fused_cands[pos] if _is_tangut_char(c)]
                                    if not tg_only:
                                        tg_only = [(chars[pos], 1.0)]
                                    run_cands.append(tg_only)
                                resc = self.bilm.rescore(run_cands)
                                new_run = list(resc["text"])
                                if len(new_run) == (j - idx_i):
                                    for off, new_ch in enumerate(new_run):
                                        if new_ch != chars[idx_i + off]:
                                            chars[idx_i + off] = new_ch
                                            cascade_meta["bilm_changed"] += 1
                            idx_i = j
                        else:
                            idx_i += 1

                # Stage 3b: Classical Han 5-gram rescoring over contiguous Han runs (length >= 2)
                if use_bilm and self.han_ngram is not None and chars:
                    n = len(chars)
                    idx_i = 0
                    while idx_i < n:
                        if _is_han_char(chars[idx_i]):
                            j = idx_i
                            while j < n and _is_han_char(chars[j]):
                                j += 1
                            if j - idx_i >= 2:
                                run_cands = []
                                for pos in range(idx_i, j):
                                    han_only = [(c, p) for c, p in fused_cands[pos] if _is_han_char(c)]
                                    if not han_only:
                                        han_only = [(chars[pos], 1.0)]
                                    run_cands.append(han_only)
                                new_run = _rescore_han_run_ngram(run_cands, self.han_ngram)
                                if len(new_run) == (j - idx_i):
                                    for off, new_ch in enumerate(new_run):
                                        if new_ch != chars[idx_i + off]:
                                            chars[idx_i + off] = new_ch
                                            cascade_meta["han_lm_changed"] += 1
                            idx_i = j
                        else:
                            idx_i += 1

                final = "".join(chars)

            if script in ("auto", "tangut", "han") and final:
                final = normalize_script_homoglyphs(final)

        if use_vlm and self.vlm is not None:
            final = self.vlm.recognize_line(gray, draft_text=final)
        return {
            "text": final,
            "draft": draft,
            "vlm_used": bool(use_vlm and self.vlm is not None),
            "cascade": cascade_meta,
        }

    def read_page(
        self,
        gray: np.ndarray,
        *,
        vertical: Optional[bool] = None,
        script: str = "auto",
        use_vlm: bool = False,
        use_cascade: bool = True,
        glyph_verify_thresh: float = 0.85,
        cursive_boost: float = 0.0,
        use_bilm: bool = True,
        use_historical: bool = True,
    ) -> Dict:
        t0 = time.perf_counter()
        seg = segment_page_lines(gray, vertical=vertical)
        is_vert = seg["vertical"]
        work_gray = seg.get("gray", gray)
        lines_out = []
        for box in seg["boxes"]:
            x0, y0, x1, y1 = box
            crop = work_gray[y0:y1, x0:x1]
            r = self.read_line(
                crop,
                script=script,
                vertical=is_vert,
                use_vlm=use_vlm,
                use_cascade=use_cascade,
                glyph_verify_thresh=glyph_verify_thresh,
                cursive_boost=cursive_boost,
                use_bilm=use_bilm,
                use_historical=use_historical,
            )
            lines_out.append({"bbox": list(box), **r})
        return {
            "vertical": is_vert,
            "deskew_angle": float(seg.get("deskew_angle", 0.0)),
            "width": int(work_gray.shape[1]),
            "height": int(work_gray.shape[0]),
            "lines": lines_out,
            "seconds": round(time.perf_counter() - t0, 2),
        }

    def restore_lacunae(self, text: str, top_k: int = 5) -> List[Dict]:
        if self.bilm is None:
            raise RuntimeError(f"BiLM-v3 weights not found under {self.home / 'bilm_v3'}")
        return self.bilm.restore_lacunae(text, top_k=top_k)


def _parse_page_range(spec: str, total: int) -> List[int]:
    if not spec:
        return list(range(1, total + 1))
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = map(int, part.split("-"))
            out.extend(range(max(1, a), min(total, b) + 1))
        else:
            p = int(part)
            if 1 <= p <= total:
                out.append(p)
    return sorted(set(out))


def main() -> None:
    ap = argparse.ArgumentParser(description="Vyutpatti-Tangut-OCR v3.2 Clean-Room CLI")
    ap.add_argument("images", nargs="*", type=Path, help="Input line, page, or glyph image(s)")
    ap.add_argument("--pdf", type=Path, default=None, help="Input PDF path (for `--mode page` or `--docvlm`)")
    ap.add_argument("--pages", default="", help="PDF page range (e.g. 1-5,8)")
    ap.add_argument("--dpi", type=int, default=200, help="PDF rasterization DPI (default: 200)")
    ap.add_argument("--mode", choices=("page", "line", "glyph", "glyph-seq", "restore"), default="page")
    ap.add_argument("--script", choices=("auto", "tangut", "ipa", "rhyme", "iast", "leipzig"), default="auto")
    ap.add_argument("--direction", choices=("auto", "h", "v"), default="auto")
    ap.add_argument("--cursive-boost", type=float, default=0.0, help="ArcFace cursive prototype fusion boost")
    ap.add_argument("--no-cascade", action="store_true", help="Disable 3-stage Line -> Glyph -> BiLM cascade decoding")
    ap.add_argument("--no-historical", action="store_true", help="Disable dedicated 96px historical vertical recognizer even if installed")
    ap.add_argument("--restore-text", default="", help="Tangut string with lacuna `□` for `--mode restore`")
    ap.add_argument("--vlm-model", default=None, help="Optional GPU Tier-2 VLM model ID (e.g. XiajieGuo/vyutpatti-tangut-vlm-ocr-3b)")
    ap.add_argument("--docvlm", action="store_true", help="Use GPU whole-page Vyutpatti-Tangut-DocVLM-7B-v3 (supports Markdown & XeLaTeX output)")
    ap.add_argument("--docvlm-hybrid", action="store_true", help="Hybrid mode: inject pure-CPU specialist Tangut cascade drafts into DocVLM-7B")
    ap.add_argument("--docvlm-model", default=None, help="Override DocVLM model ID/path (default: XiajieGuo/vyutpatti-tangut-docvlm-7b-v3)")
    ap.add_argument(
        "--docvlm-mode",
        choices=("auto", "cass4", "dharani3", "monograph", "dictionary", "vertical"),
        default="auto",
        help="Layout prompt preset for `--docvlm`",
    )
    ap.add_argument(
        "--format",
        choices=("auto", "text", "json", "tex", "tex-absolute", "markdown"),
        default="auto",
        help="Output format (`tex` = layout-preserving XeLaTeX flow, `tex-absolute` = 1:1 TikZ bbox overlay)",
    )
    ap.add_argument("--snippet", action="store_true", help="For `--format tex`/`tex-absolute`, omit XeLaTeX preamble")
    ap.add_argument("--gloss-pkg", choices=("expex", "gb4e"), default="expex")
    ap.add_argument("--tangut-font", default="BabelStone Tangut Wenhai")
    ap.add_argument("--cjk-font", default="Noto Serif CJK SC")
    ap.add_argument("--main-font", default="Charis SIL")
    ap.add_argument("--title", default="")
    ap.add_argument("--ocr-home", type=Path, default=None, help="Model directory (default: ~/.vyutpatti-ocr)")
    ap.add_argument("--doctor", action="store_true", help="Run environment, ONNX Runtime & weight integrity self-check and exit")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    if args.doctor:
        sys.exit(run_doctor(args.ocr_home))

    fmt = args.format
    if fmt == "auto" and args.out is not None:
        suf = args.out.suffix.lower()
        if suf == ".tex":
            fmt = "tex"
        elif suf == ".md":
            fmt = "markdown"
        elif suf == ".json":
            fmt = "json"

    # Whole-page GPU DocVLM path (Markdown or layout-preserving XeLaTeX, optional Hybrid Tangut injection)
    if args.docvlm or args.docvlm_hybrid or args.docvlm_model:
        from PIL import Image
        from .tex_exporter import TeXConfig, markdown_to_tex
        from .vlm_tier2 import DEFAULT_DOCVLM_MODEL, VyutpattiDocVLMv3

        docvlm = VyutpattiDocVLMv3(args.docvlm_model or DEFAULT_DOCVLM_MODEL)
        cpu_eng = VyutpattiOCREngine(ocr_home=args.ocr_home, threads=args.threads) if args.docvlm_hybrid else None
        page_imgs: List[tuple[str, Image.Image]] = []
        for p in args.images:
            page_imgs.append((p.name, Image.open(p).convert("RGB")))
        if args.pdf:
            import pymupdf

            with pymupdf.open(str(args.pdf)) as doc:
                for pno in _parse_page_range(args.pages, len(doc)):
                    pix = doc[pno - 1].get_pixmap(dpi=args.dpi, colorspace=pymupdf.csRGB)
                    pil = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                    page_imgs.append((f"{args.pdf.name}#p{pno}", pil))

        md_pages: List[str] = []
        for src_name, pil in page_imgs:
            if cpu_eng is not None:
                md_txt = docvlm.read_page_hybrid_markdown(pil, cpu_eng, mode=args.docvlm_mode)
            else:
                md_txt = docvlm.read_page_markdown(pil, mode=args.docvlm_mode)
            md_pages.append(f"<!-- {src_name} -->\n{md_txt}")
        combined_md = "\n\n---\n\n".join(md_pages)

        if fmt in ("tex", "tex-absolute"):
            cfg = TeXConfig(
                title=args.title,
                tangut_font=args.tangut_font,
                cjk_font=args.cjk_font,
                main_font=args.main_font,
                gloss_pkg=args.gloss_pkg,
            )
            rendered = markdown_to_tex(
                combined_md,
                layout=args.docvlm_mode,
                standalone=not args.snippet,
                config=cfg,
            )
        else:
            rendered = combined_md

        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered, encoding="utf-8")
            print(f"Wrote {fmt if fmt != 'auto' else 'markdown'} output -> {args.out}")
        else:
            print(rendered)
        return

    eng = VyutpattiOCREngine(ocr_home=args.ocr_home, threads=args.threads, vlm_model=args.vlm_model)
    vert = {"auto": None, "v": True, "h": False}[args.direction]

    if args.mode == "restore":
        res = eng.restore_lacunae(args.restore_text)
        out_obj = {"input": args.restore_text, "restorations": res}
        print(json.dumps(out_obj, ensure_ascii=False, indent=2))
    elif args.mode == "glyph-seq":
        crops = [imread_gray(p) for p in args.images]
        out_obj = eng.read_glyph_sequence(crops, cursive_boost=args.cursive_boost)
        print(out_obj["text"])
    else:
        inputs: List[tuple[str, np.ndarray]] = [(str(p), imread_gray(p)) for p in args.images]
        if args.pdf:
            import pymupdf

            with pymupdf.open(str(args.pdf)) as doc:
                for pno in _parse_page_range(args.pages, len(doc)):
                    pix = doc[pno - 1].get_pixmap(dpi=args.dpi, colorspace=pymupdf.csGRAY)
                    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
                    inputs.append((f"{args.pdf.name}#p{pno}", gray))

        results = []
        for src_label, g in inputs:
            if args.mode == "glyph":
                r = eng.read_glyph(g, cursive_boost=args.cursive_boost)
                if fmt in ("auto", "text"):
                    print(" ".join(c for c, _ in r["candidates"][:10]))
            elif args.mode == "line":
                r = eng.read_line(
                    g,
                    script=args.script,
                    vertical=bool(vert),
                    use_vlm=bool(args.vlm_model),
                    use_cascade=not args.no_cascade,
                    cursive_boost=args.cursive_boost,
                    use_historical=not args.no_historical,
                )
                if fmt in ("auto", "text"):
                    print(r["text"])
            else:
                r = eng.read_page(
                    g,
                    vertical=vert,
                    script=args.script,
                    use_vlm=bool(args.vlm_model),
                    use_cascade=not args.no_cascade,
                    cursive_boost=args.cursive_boost,
                    use_historical=not args.no_historical,
                )
                if fmt in ("auto", "text"):
                    print("\n".join(ln["text"] for ln in r["lines"]))
            results.append({"image": src_label, "source": src_label, **r})
        out_obj = results

        if args.mode == "page" and fmt in ("tex", "tex-absolute"):
            from .tex_exporter import TeXConfig, export_page_results_to_tex

            cfg = TeXConfig(
                title=args.title,
                tangut_font=args.tangut_font,
                cjk_font=args.cjk_font,
                main_font=args.main_font,
                gloss_pkg=args.gloss_pkg,
            )
            tex_str = export_page_results_to_tex(
                results,
                layout_mode="absolute" if fmt == "tex-absolute" else "flow",
                standalone=not args.snippet,
                config=cfg,
            )
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(tex_str, encoding="utf-8")
                print(f"Wrote {fmt} output -> {args.out}")
            else:
                print(tex_str)
            return

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        if fmt == "text" and isinstance(out_obj, list):
            lines_txt = [
                "\n".join(ln["text"] for ln in r["lines"]) if "lines" in r else r.get("text", "")
                for r in out_obj
            ]
            args.out.write_text("\n\n".join(lines_txt), encoding="utf-8")
        else:
            args.out.write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
