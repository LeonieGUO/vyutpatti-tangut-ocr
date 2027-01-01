#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v4.3 — Clean-Room Woodblock/Printed Single-Han Glyph Verifier
(`han_glyph_v4.py`).

Wraps `vyutpatti_han_glyph_v4_int8.onnx` (ConvNeXt-Tiny + ArcFace over 10,500 Traditional,
Simplified & Historical Woodblock Han characters trained on 54k real MTHv2 woodblock Han
glyphs + 6 CJK fonts), outputting direct Top-16 `(char, prob)` candidates for Stage-2
cascade Han verification and cross-script Tangut<->Han disambiguation.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .ort_compat import create_cpu_session

from .glyph_v3 import normalize_ink_96


class VyutpattiHanGlyphV4:
    """Clean-room ConvNeXt-Tiny + ArcFace single-character Han recognizer (CPU ONNX)."""

    def __init__(self, model_dir: Path, threads: int = 4) -> None:
        meta_path = model_dir / "vyutpatti_han_glyph_v4.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing HanGlyph-v4 metadata: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.chars: List[str] = self.meta["chars"]
        self.char_to_id: Dict[str, int] = {c: i for i, c in enumerate(self.chars)}

        onnx_name = self.meta.get("onnxFile", "vyutpatti_han_glyph_v4_int8.onnx")
        onnx_path = model_dir / onnx_name
        if not onnx_path.exists():
            onnx_path = model_dir / "vyutpatti_han_glyph_v4.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing HanGlyph-v4 ONNX weights under {model_dir}")

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3
        self.sess = create_cpu_session(onnx_path, so)

    def infer_batch_topk(
        self,
        imgs_96: List[np.ndarray],
        *,
        top_k: int = 16,
        three_view: bool = False,
    ) -> List[List[Tuple[str, float]]]:
        """Return per-image Top-K `(han_char, prob)` distributions for a batch of 96x96 float32 inks."""
        n = len(imgs_96)
        if n == 0:
            return []

        batch: List[np.ndarray] = []
        k = np.ones((2, 2), np.uint8)
        for x in imgs_96:
            batch.append(x)
            if three_view:
                batch.append((x + cv2.dilate(x, k, iterations=1)) * 0.5)
                batch.append((x + cv2.erode(x, k, iterations=1)) * 0.5)

        n_views = 3 if three_view else 1
        idx_l, prob_l = [], []
        for i in range(0, len(batch), 48):
            chunk = np.stack(batch[i : i + 48])[:, None].astype(np.float32)
            ti, tp = self.sess.run(None, {"image": chunk})
            idx_l.append(ti)
            prob_l.append(tp)

        all_i = np.concatenate(idx_l, axis=0)
        all_p = np.concatenate(prob_l, axis=0)
        out: List[List[Tuple[str, float]]] = []
        n_chars = len(self.chars)

        for i in range(n):
            acc: Dict[str, float] = {}
            for v in range(n_views):
                row_i = all_i[i * n_views + v].tolist()
                row_p = all_p[i * n_views + v].tolist()
                w = 0.50 if (three_view and v == 0) else (0.25 if three_view else 1.0)
                for cid, p in zip(row_i, row_p):
                    if 0 <= cid < n_chars and p > 0.0:
                        ch = self.chars[cid]
                        acc[ch] = acc.get(ch, 0.0) + w * float(p)
            ranked = sorted(acc.items(), key=lambda kv: -kv[1])[:top_k]
            tot = sum(p for _, p in ranked) or 1.0
            out.append([(c, round(p / tot, 6)) for c, p in ranked])
        return out

    def recognize_topk(
        self,
        gray_or_ink: np.ndarray,
        *,
        top_k: int = 16,
        three_view: bool = False,
    ) -> List[Tuple[str, float]]:
        sq = normalize_ink_96(gray_or_ink)
        if sq is None:
            return []
        return self.infer_batch_topk([sq], top_k=top_k, three_view=three_view)[0]
