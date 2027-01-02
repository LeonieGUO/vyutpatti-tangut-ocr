#!/usr/bin/env python3
"""Unit tests for Vyutpatti-Tangut-OCR v3.0 clean-room modules (zero third-party OCR dependency)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from vyutpatti_tangut_ocr.glyph_v3 import normalize_ink_96
from vyutpatti_tangut_ocr.layout_v3 import detect_orientation, segment_page_lines, to_clean_ink
from vyutpatti_tangut_ocr.line_v3 import _ctc_viterbi_char_frames, _refine_char_pixel_spans, prepare_line_64, prepare_line_64_with_meta
from vyutpatti_tangut_ocr.vlm_tier2 import DEFAULT_DOCVLM_MODEL, PAGE_PROMPTS, VyutpattiDocVLMv3, VyutpattiVLMTier2


class TestV3CleanRoom(unittest.TestCase):
    def test_normalize_ink_96_centers_glyph(self):
        img = np.full((80, 100), 245, dtype=np.uint8)
        cv2.rectangle(img, (20, 15), (70, 65), 10, -1)
        sq = normalize_ink_96(img)
        self.assertIsNotNone(sq)
        self.assertEqual(sq.shape, (96, 96))
        self.assertGreater(float(sq[48, 48]), 0.7)
        self.assertLess(float(sq[0, 0]), 0.05)

    def test_prepare_line_64_rotates_vertical_column(self):
        # Tall vertical column (200x40) with 3 stacked blocks -> rotates to horizontal (64 x W)
        col = np.full((200, 48), 250, dtype=np.uint8)
        for y in (20, 80, 140):
            cv2.rectangle(col, (10, y), (38, y + 32), 15, -1)
        h_img = prepare_line_64(col, vertical=True)
        self.assertIsNotNone(h_img)
        self.assertEqual(h_img.shape[0], 64)
        self.assertGreater(h_img.shape[1], 128)
        self.assertEqual(h_img.shape[1] % 16, 0)

    def test_prepare_line_low_dpi_preserves_blurred_ink_contrast(self):
        # Low-DPI 18px-wide blurred vertical column: border/p80 bg must preserve strong ink
        # rather than letting sigma=12 Gaussian blur smear dark strokes into the background.
        col = np.full((120, 18), 235, dtype=np.uint8)
        for y in (12, 42, 72, 98):
            cv2.rectangle(col, (3, y), (14, y + 12), 40, -1)
        blurred = cv2.GaussianBlur(col, (0, 0), 0.7)
        arr, meta = prepare_line_64_with_meta(blurred, vertical=True, img_h=96, text_band=True)
        self.assertIsNotNone(arr)
        self.assertIsNotNone(meta)
        self.assertGreater(float(arr.max()), 0.80)
        self.assertGreater(float((arr > 0.35).mean()), 0.12)

    def test_layout_v3_vertical_right_to_left_and_horizontal_top_to_bottom(self):
        # Vertical page: 3 columns -> must be ordered right-to-left!
        vpage = np.full((320, 260), 250, dtype=np.uint8)
        for x in (30, 110, 190):
            cv2.rectangle(vpage, (x, 30), (x + 28, 280), 20, -1)
        v_ink = to_clean_ink(vpage)
        self.assertTrue(detect_orientation(v_ink))
        v_seg = segment_page_lines(vpage, vertical=True)
        self.assertEqual(len(v_seg["boxes"]), 3)
        xs = [b[0] for b in v_seg["boxes"]]
        self.assertEqual(xs, sorted(xs, reverse=True))

        # Horizontal page: 3 lines -> must be ordered top-to-bottom!
        hpage = np.full((260, 340), 250, dtype=np.uint8)
        for y in (30, 110, 190):
            cv2.rectangle(hpage, (30, y), (300, y + 26), 20, -1)
        h_seg = segment_page_lines(hpage, vertical=False)
        self.assertEqual(len(h_seg["boxes"]), 3)
        ys = [b[1] for b in h_seg["boxes"]]
        self.assertEqual(ys, sorted(ys))

    def test_layout_v3_vertical_with_horizontal_frame_borders(self):
        # Framed woodblock page with solid top & bottom horizontal frame rules bridging all 4 columns
        page = np.full((520, 440), 248, dtype=np.uint8)
        cv2.rectangle(page, (20, 20), (420, 30), 15, -1)    # top frame rule
        cv2.rectangle(page, (20, 490), (420, 500), 15, -1)  # bottom frame rule
        for x in (60, 150, 240, 330):
            for y in range(60, 440, 42):
                cv2.rectangle(page, (x, y), (x + 34, y + 30), 20, -1)
        seg = segment_page_lines(page, vertical=True)
        self.assertEqual(len(seg["boxes"]), 4)
        xs = [b[0] for b in seg["boxes"]]
        self.assertEqual(xs, sorted(xs, reverse=True))
        # Broken top/bottom horizontal frame stubs inside a column must be trimmed out of [y0, y1]
        stub_page = np.full((520, 440), 248, dtype=np.uint8)
        for x in (60, 150, 240, 330):
            cv2.rectangle(stub_page, (x, 22), (x + 36, 28), 20, -1)   # broken top frame stub
            cv2.rectangle(stub_page, (x, 492), (x + 36, 498), 20, -1) # broken bottom frame stub
            for y in range(70, 430, 46):
                cv2.rectangle(stub_page, (x, y), (x + 34, y + 32), 20, -1)
        seg_stub = segment_page_lines(stub_page, vertical=True)
        self.assertEqual(len(seg_stub["boxes"]), 4)
        for _, y0, _, y1 in seg_stub["boxes"]:
            self.assertGreater(y0, 45)
            self.assertLess(y1, 475)

    def test_layout_v3_rejects_vertical_paper_border_shadow(self):
        # 3 real vertical text columns + 1 thick continuous dark vertical paper-edge shadow strip on the right
        page = np.full((520, 460), 248, dtype=np.uint8)
        # Paper-edge shadow strip (continuous dark edge + halftone noise, not discrete square glyphs)
        cv2.rectangle(page, (395, 24), (407, 496), 25, -1)
        page[24:496, 408:435] = 175  # halftone shadow band next to edge
        for x in (70, 175, 280):
            for y in range(55, 450, 44):
                cv2.rectangle(page, (x, y), (x + 34, y + 28), 20, -1)
        seg = segment_page_lines(page, vertical=True)
        self.assertEqual(len(seg["boxes"]), 3)
        self.assertTrue(all(b[0] < 360 for b in seg["boxes"]))

    def test_ctc_alignment_produces_upright_vertical_char_spans(self):
        # Vertical column with 3 discrete square glyphs at y=20..52, 80..112, 140..172
        col = np.full((200, 48), 250, dtype=np.uint8)
        for y in (20, 80, 140):
            cv2.rectangle(col, (10, y), (38, y + 32), 15, -1)
        arr, meta = prepare_line_64_with_meta(col, vertical=True)
        self.assertIsNotNone(arr)
        self.assertIsNotNone(meta)
        # Synthetic CTC top-1 matrix (T=36 frames) peaking at frames 7, 18, 29 for token IDs [10, 20, 30]
        T = 36
        idx = np.zeros((T, 2), dtype=np.int64)
        prob = np.full((T, 2), 0.05, dtype=np.float32)
        prob[:, 0] = 0.92
        for frame, tid in ((7, 10), (18, 20), (29, 30)):
            idx[frame, 0] = tid
            prob[frame, 0] = 0.95
        frame_spans, mean_p = _ctc_viterbi_char_frames(idx, prob, [10, 20, 30])
        self.assertGreater(mean_p, 0.90)
        px_spans = _refine_char_pixel_spans(col, frame_spans, T, meta, vertical=True)
        self.assertEqual(len(px_spans), 3)
        # Each cut must fall cleanly in order top-to-bottom around the 3 glyphs
        self.assertLess(px_spans[0][1], 80)
        self.assertGreater(px_spans[1][0], 50)
        self.assertLess(px_spans[1][1], 140)
        self.assertGreater(px_spans[2][0], 110)

    def test_vlm_tier2_lazy_import_guard(self):
        self.assertTrue(callable(VyutpattiVLMTier2))
        self.assertTrue(callable(VyutpattiDocVLMv3))
        self.assertEqual(DEFAULT_DOCVLM_MODEL, "XiajieGuo/vyutpatti-tangut-docvlm-7b-v3")
        for key in ("auto", "cass4", "dharani3", "monograph", "dictionary", "vertical"):
            self.assertIn(key, PAGE_PROMPTS)
        try:
            import torch  # noqa: F401
        except ImportError:
            with self.assertRaises(ImportError) as ctx:
                VyutpattiVLMTier2("dummy")
            self.assertIn("[vlm]", str(ctx.exception))

    def test_stroke_restore_dual_regime_lowdpi_routing(self):
        from vyutpatti_tangut_ocr.stroke_restore_v5 import VyutpattiStrokeRestoreV5

        class _FakeSess:
            def __init__(self, fill_val: float):
                self.fill_val = fill_val
                self.calls = 0

            def run(self, _out, feeds):
                self.calls += 1
                arr = feeds["image"]
                return [np.full_like(arr, self.fill_val, dtype=np.float32)]

        sr = object.__new__(VyutpattiStrokeRestoreV5)
        sr.img_h = 96
        sr.blur_cutoff = 0.52
        sr.restore_weight = 1.0
        sr.lowdpi_band_max = 24
        sr.sess = _FakeSess(0.25)
        sr.lowdpi_sess = _FakeSess(0.75)

        # Smooth blurred strip triggers restoration
        x = cv2.GaussianBlur(np.zeros((96, 64), dtype=np.float32), (0, 0), 3.0)
        x[20:76, 16:48] = 0.8
        x = cv2.GaussianBlur(x, (0, 0), 3.5)

        out_low, used_low, _ = sr.maybe_restore(x, native_band=16, force=True)
        self.assertTrue(used_low)
        self.assertEqual(sr.lowdpi_sess.calls, 1)
        self.assertEqual(sr.sess.calls, 0)
        self.assertAlmostEqual(float(out_low.mean()), 0.75, places=4)

        out_def, used_def, _ = sr.maybe_restore(x, native_band=64, force=True)
        self.assertTrue(used_def)
        self.assertEqual(sr.lowdpi_sess.calls, 1)
        self.assertEqual(sr.sess.calls, 1)
        self.assertAlmostEqual(float(out_def.mean()), 0.25, places=4)


if __name__ == "__main__":
    unittest.main()
