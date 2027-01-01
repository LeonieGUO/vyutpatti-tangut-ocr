#!/usr/bin/env python3
"""Unit tests for v4.9 engineering & robustness upgrades:
- EXIF orientation auto-transpose, RGBA-on-white compositing, 16-bit TIFF & CMYK loading in `imread_gray`
- `vyutpatti-ocr --doctor` environment & weight self-check
- Unihan variant normalization in `eval_tangutocr_bench.py`
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from vyutpatti_tangut_ocr.engine_v3 import imread_gray, run_doctor


class TestV49Engineering(unittest.TestCase):
    def test_imread_gray_rgba_on_white_and_16bit_and_cmyk(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # 1. Transparent RGBA PNG with dark stroke: transparent background must become white (255), not black (0)!
            rgba = np.zeros((40, 40, 4), dtype=np.uint8)
            rgba[15:25, 15:25] = [10, 10, 10, 255]
            p_rgba = td_p / "rgba.png"
            Image.fromarray(rgba, mode="RGBA").save(p_rgba)
            g = imread_gray(p_rgba)
            self.assertEqual(g.shape, (40, 40))
            self.assertGreater(int(g[0, 0]), 240)
            self.assertLess(int(g[20, 20]), 30)

            # 2. 16-bit museum TIFF
            arr16 = np.full((32, 32), 60000, dtype=np.uint16)
            arr16[10:20, 10:20] = 2000
            p_t16 = td_p / "museum16.tif"
            Image.fromarray(arr16).save(p_t16)
            g16 = imread_gray(p_t16)
            self.assertEqual(g16.dtype, np.uint8)
            self.assertGreater(int(g16[0, 0]), 230)
            self.assertLess(int(g16[15, 15]), 30)

            # 3. CMYK JPEG
            cmyk = Image.new("CMYK", (30, 30), (0, 0, 0, 0))
            p_cmyk = td_p / "scan_cmyk.jpg"
            cmyk.save(p_cmyk)
            gc = imread_gray(p_cmyk)
            self.assertEqual(gc.shape, (30, 30))
            self.assertGreater(int(gc[15, 15]), 220)

    def test_doctor_reports_missing_on_empty_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rc = run_doctor(Path(td))
            self.assertEqual(rc, 1)

    def test_unihan_variant_normalization(self) -> None:
        scripts_dir = Path(__file__).resolve().parents[1] / "scripts"
        if str(scripts_dir) not in sys.path:
            sys.path.insert(0, str(scripts_dir))
        from eval_tangutocr_bench import load_unihan_variant_map, normalize_variants

        vmap = load_unihan_variant_map()
        self.assertEqual(normalize_variants("去歳", vmap), normalize_variants("去歲", vmap))
        self.assertEqual(normalize_variants("眞爲", vmap), normalize_variants("真為", vmap))


if __name__ == "__main__":
    unittest.main()
