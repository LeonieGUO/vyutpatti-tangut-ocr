#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v5.0 — Adaptive Neural Stroke Restorer (`stroke_restore_v5.py`).

Compact (~1.2 MB FP32 ONNX) 3-scale Residual U-Net trained with Frozen-OCR Perceptual Loss
(`L1 + Sobel Edge + Frozen Line-Hist-V CNN Feature & CTC KL`).

Key design property — **Zero-Overhead Sharpness Gating**:
  - Computes `ink_sharpness(x)` (Laplacian-to-Sobel energy ratio) in < 0.15 ms.
  - Crisp scans (`sharpness >= blur_cutoff`) bypass the neural restorer completely
    (0.0 ms overhead, 0.00% risk of altering crisp glyphs).
  - Defocused, low-resolution (14–28 px), or motion-blurred scans automatically pass through
    `VyutpattiStrokeRestoreV5` before `Line-Hist-V` / `Line-Han-V` / `Line-Manuscript-V`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .ort_compat import create_cpu_session


def ink_sharpness(x: np.ndarray) -> float:
    """Laplacian-to-Sobel energy ratio on normalized [H, W] ink map (ignores zero-padded edges)."""
    if x.ndim != 2 or min(x.shape) <= 8:
        return 1.0
    z = x[2:-2, 2:-2].astype(np.float32)
    lap = cv2.Laplacian(z, cv2.CV_32F)
    dx = cv2.Sobel(z, cv2.CV_32F, 1, 0, ksize=1)
    dy = cv2.Sobel(z, cv2.CV_32F, 0, 1, ksize=1)
    energy = float((dx * dx + dy * dy).sum())
    if energy < 1.0:
        return 1.0
    return float(np.sqrt(float((lap * lap).sum()) / energy))


def ink_anisotropy(x: np.ndarray, span: int = 2) -> float:
    """Directional gradient anisotropy in [0, 1]; high values indicate directional blur or smear."""
    if x.ndim != 2 or min(x.shape) <= 2 * span + 6:
        return 0.0
    y = x[3:-3, 3:-3].astype(np.float32)
    a = y[span:-span, 2 * span :] - y[span:-span, : -2 * span]
    b = y[2 * span :, span:-span] - y[: -2 * span, span:-span]
    xx = float((a * a).sum())
    yy = float((b * b).sum())
    xy = float((a * b).sum())
    return float(np.hypot(xx - yy, 2.0 * xy) / max(1e-5, xx + yy))


class VyutpattiStrokeRestoreV5:
    """Pure-CPU ONNX adaptive stroke restorer gated by `ink_sharpness(x)`."""

    def __init__(self, model_dir: Path, threads: int = 4) -> None:
        meta_path = model_dir / "vyutpatti_stroke_restore_v5.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing StrokeRestore-v5 metadata: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.img_h: int = int(self.meta.get("imgH", 96))
        self.blur_cutoff: float = float(self.meta.get("blurCutoff", 0.58))
        self.restore_weight: float = float(self.meta.get("restoreWeight", 1.0))

        onnx_name = self.meta.get("onnxFile", "vyutpatti_stroke_restore_v5.onnx")
        onnx_path = model_dir / onnx_name
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing StrokeRestore-v5 ONNX weights: {onnx_path}")

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3
        self.sess = create_cpu_session(onnx_path, so)

        lowdpi_name = self.meta.get("lowDpiOnnxFile", "vyutpatti_stroke_restore_lowdpi_v6.onnx")
        lowdpi_path = model_dir / lowdpi_name
        self.lowdpi_band_max: int = int(self.meta.get("lowDpiBandMax", 24))
        self.lowdpi_sess = create_cpu_session(lowdpi_path, so) if lowdpi_path.exists() else None

    def restore(self, x: np.ndarray, *, use_lowdpi: bool = False) -> np.ndarray:
        """Unconditionally restore a normalized `[img_h, W]` float32 ink tensor."""
        if x.ndim != 2 or x.shape[0] != self.img_h:
            return x
        orig_w = x.shape[1]
        pad_w = ((orig_w + 15) // 16) * 16
        if pad_w != orig_w:
            buf = np.zeros((self.img_h, pad_w), dtype=np.float32)
            buf[:, :orig_w] = x
        else:
            buf = np.ascontiguousarray(x, dtype=np.float32)
        sess = self.lowdpi_sess if (use_lowdpi and self.lowdpi_sess is not None) else self.sess
        out = sess.run(None, {"image": buf[None, None]})[0][0, 0, :, :orig_w]
        if self.restore_weight < 1.0:
            w = self.restore_weight
            out = (1.0 - w) * x + w * out
        return np.clip(out, 0.0, 1.0).astype(np.float32)

    def maybe_restore(
        self,
        x: np.ndarray,
        *,
        blur_cutoff: Optional[float] = None,
        native_band: Optional[int] = None,
        force: bool = False,
    ) -> Tuple[np.ndarray, bool, float]:
        """
        Restore `x` when `ink_sharpness(x)` falls below the effective cutoff (or `force=True`).
        When `native_band` indicates a genuine low-resolution source (`<= 24 px` or `<= 34 px`),
        relax the sharpness threshold so bicubic upscaling ringing does not mask low-DPI blur,
        and route native low-DPI inputs (`<= lowdpi_band_max`) to the BN-free NAFNet specialist
        when present.
        """
        rate = ink_sharpness(x)
        cutoff = self.blur_cutoff if blur_cutoff is None else float(blur_cutoff)
        use_lowdpi = False
        if native_band is not None and native_band > 0:
            if native_band <= self.lowdpi_band_max:
                use_lowdpi = True
            if blur_cutoff is None:
                if native_band <= 24:
                    cutoff = max(cutoff, 0.72)
                elif native_band <= 34:
                    cutoff = max(cutoff, 0.62)
        if (not force) and rate >= cutoff:
            return x, False, rate
        return self.restore(x, use_lowdpi=use_lowdpi), True, rate
