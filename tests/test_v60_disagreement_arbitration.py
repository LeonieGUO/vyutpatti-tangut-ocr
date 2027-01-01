#!/usr/bin/env python3
"""Unit tests for Vyutpatti-Tangut-OCR v6.0.0 disagreement arbitration & 1-char Tangut aux fusion."""
from __future__ import annotations

import unittest
from unittest.mock import MagicMock

import numpy as np

from vyutpatti_tangut_ocr.line_v3 import VyutpattiLineV3


class _DummyLine(VyutpattiLineV3):
    """Minimal mock VyutpattiLineV3 that returns deterministic CTC top-K peaks."""

    def __init__(self, charset, emit_seq, peak_prob=0.95):
        self.meta = {"ctcPhaseShift": 0.48}
        self.charset = list(charset)
        self.c2i = {c: i for i, c in enumerate(self.charset)}
        self.img_h = 96
        self.max_w = 1536
        self.robust_ink = True
        self.text_band = True
        self.vertical_mode = "rot90"
        self.all_ids = set(range(len(self.charset)))
        self.tangut_ids = {0} | {i for i, c in enumerate(self.charset) if c and 0x17000 <= ord(c) <= 0x18DFF}
        self.ipa_ids = {0}
        self.rhyme_ids = {0}
        self.iast_ids = {0}
        self.tag_ids = {0}
        self._emit_seq = emit_seq
        self._peak_prob = peak_prob
        self.sess = MagicMock()
        self.sess.run.side_effect = self._fake_run

    def _fake_run(self, _out, feed):
        x = feed["image"]
        T = max(8, x.shape[-1] // 4)
        idx = np.zeros((1, T, 4), dtype=np.int64)
        prob = np.zeros((1, T, 4), dtype=np.float32)
        prob[:, :, 0] = 0.98
        step = max(2, T // (len(self._emit_seq) + 1))
        for k, ch in enumerate(self._emit_seq):
            t = min(T - 1, (k + 1) * step)
            cid = self.c2i[ch]
            idx[0, t, 0] = cid
            prob[0, t, 0] = self._peak_prob
            idx[0, t, 1] = 0
            prob[0, t, 1] = max(0.01, 1.0 - self._peak_prob)
        return idx, prob


class TestV60DisagreementArbitration(unittest.TestCase):
    def _synthetic_col(self, h=180, w=64):
        img = np.full((h, w), 240, dtype=np.uint8)
        img[20:h - 20, 14:w - 14] = 30
        return img

    def test_disagreement_caps_confidence_for_stage2_arbitration(self):
        # Two Tangut characters where primary and aux agree on pos 0 (𗼇) but disagree on pos 1 (𗿳 vs 𗹙)
        charset = ["", "𗼇", "𗿳", "𗹙"]
        pri = _DummyLine(charset, ["𗼇", "𗿳"], peak_prob=0.92)
        aux = _DummyLine(charset, ["𗼇", "𗹙"], peak_prob=0.92)
        res = pri.recognize_with_alignment(
            self._synthetic_col(),
            vertical=True,
            aux_line=aux,
            aux_thresh=0.96,
            aux_weight=0.58,
            aux_tangut_only=True,
        )
        self.assertTrue(res["aux_used"])
        self.assertEqual(len(res["text"]), 2)
        self.assertEqual(res["text"][0], "𗼇")
        # Pos 0 agreed -> stays high confidence (> 0.85)
        self.assertGreater(res["char_probs"][0], 0.85)
        # Pos 1 disagreed -> capped <= 0.70 so Stage-2 3-view upright Glyph-v6.0 always arbitrates!
        self.assertLessEqual(res["char_probs"][1], 0.70)

    def test_single_char_tangut_aux_fusion_enabled(self):
        charset = ["", "𗼇", "𗹙"]
        pri = _DummyLine(charset, ["𗼇"], peak_prob=0.80)
        aux = _DummyLine(charset, ["𗹙"], peak_prob=0.95)
        res = pri.recognize_with_alignment(
            self._synthetic_col(h=96, w=64),
            vertical=True,
            aux_line=aux,
            aux_thresh=0.96,
            aux_weight=0.58,
            aux_tangut_only=True,
        )
        self.assertTrue(res["aux_used"])
        self.assertEqual(res["text"], "𗹙")
        self.assertLessEqual(res["char_probs"][0], 0.70)


if __name__ == "__main__":
    unittest.main()
