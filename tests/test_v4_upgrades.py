#!/usr/bin/env python3
"""Unit tests for Vyutpatti-Tangut-OCR v4.0 upgrades:
- Auto-deskew on tilted vertical woodblock scans
- 3-stage cascade adaptive Line+Glyph candidate fusion
- Hybrid OCR-guided DocVLM prompt injection
- Active-Learning Data Flywheel (public/private isolation, disagreement mining, leak filter)
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from vyutpatti_tangut_ocr.engine_v3 import _fuse_line_glyph_cands
from vyutpatti_tangut_ocr.feedback_flywheel import (
    export_leak_filtered_manifest,
    mine_dual_engine_disagreements,
    record_verified_line,
)
from vyutpatti_tangut_ocr.layout_v3 import estimate_page_skew_angle, segment_page_lines, to_clean_ink
from vyutpatti_tangut_ocr.vlm_tier2 import VyutpattiVLMTier2


class TestV4Upgrades(unittest.TestCase):
    def test_auto_deskew_straightens_tilted_vertical_page(self) -> None:
        # Build a clean 5-column vertical woodblock page with discrete square glyph blocks
        H, W = 600, 420
        page = np.full((H, W), 240, dtype=np.uint8)
        for col_x in (60, 130, 200, 270, 340):
            for row_y in range(60, 520, 46):
                cv2.rectangle(page, (col_x, row_y), (col_x + 28, row_y + 28), 35, -1)
        # Tilt the entire page by +3.6 degrees
        M = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), 3.6, 1.0)
        tilted = cv2.warpAffine(page, M, (W, H), borderValue=240)

        ink = to_clean_ink(tilted)
        est = estimate_page_skew_angle(ink, vertical=True)
        # Should detect negative rotation (around -3.6 deg) to straighten the +3.6 deg tilt
        self.assertLess(est, -2.0)
        self.assertGreater(est, -5.0)

        seg = segment_page_lines(tilted, vertical=True, auto_deskew=True)
        self.assertTrue(seg["vertical"])
        self.assertEqual(len(seg["boxes"]), 5)
        # Columns must remain strictly right-to-left ordered
        xs = [b[0] for b in seg["boxes"]]
        self.assertEqual(xs, sorted(xs, reverse=True))

    def test_cascade_adaptive_line_glyph_fusion(self) -> None:
        # When line confidence is low (0.35), Glyph's strong Top-1 should win
        line_c = [("𗀀", 0.35), ("𗀁", 0.30), ("𗀂", 0.20)]
        glyph_c = [("𗀁", 0.85), ("𗀀", 0.08)]
        fused = _fuse_line_glyph_cands(line_c, glyph_c, line_top1_prob=0.35)
        self.assertEqual(fused[0][0], "𗀁")
        self.assertAlmostEqual(sum(p for _, p in fused), 1.0, places=4)

    def test_hybrid_docvlm_prompt_injects_tangut_anchors(self) -> None:
        cpu_res = {
            "lines": [
                {"text": "1.23 Introduction"},
                {"text": "𗼇𘂜𗢳𗖵"},
                {"text": "𗀀𗻊 毒"},
            ]
        }
        prompt = VyutpattiVLMTier2.build_hybrid_tangut_prompt("Base prompt.", cpu_res)
        self.assertIn("Base prompt.", prompt)
        self.assertIn("[L2] 𗼇𘂜𗢳𗖵", prompt)
        self.assertIn("[L3] 𗀀𗻊 毒", prompt)
        self.assertNotIn("Introduction", prompt)

    def test_feedback_flywheel_privacy_and_leak_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img1 = np.full((64, 180), 220, dtype=np.uint8)
            cv2.rectangle(img1, (10, 10), (40, 40), 20, -1)
            img2 = img1.copy()
            cv2.rectangle(img2, (50, 10), (80, 40), 20, -1)
            img3 = img1.copy()
            cv2.rectangle(img3, (90, 10), (120, 40), 20, -1)

            record_verified_line(img1, "𗼇𘂜𗢳𗖵𗀀", feedback_root=root, privacy_scope="public", draft_text="𗼇𘂜𗀁𗖵𗀀")
            record_verified_line(img2, "𗀁𗀂𗀃𗀄𗀅", feedback_root=root, privacy_scope="public")  # leaked span!
            record_verified_line(img3, "𗀆𗀇𗀈𗀉𗀊", feedback_root=root, privacy_scope="private")  # private!

            out_pub = root / "pub.jsonl"
            stats = export_leak_filtered_manifest(
                root,
                out_pub,
                include_private=False,
                blocked_texts=["𗀁𗀂𗀃𗀄𗀅"],
            )
            self.assertEqual(stats["exported"], 1)
            self.assertEqual(stats["skipped_leaked"], 1)
            self.assertNotIn("𗀆𗀇𗀈𗀉𗀊", out_pub.read_text(encoding="utf-8"))

        mined = mine_dual_engine_disagreements(
            ["𗼇𘂜", "𗀀𗀁𗀂"],
            ["𗼇𘂜", "𗀀𗀉𗀂"],
            vyutpatti_scores=[0.95, 0.72],
        )
        self.assertEqual(len(mined["consensus"]), 1)
        self.assertEqual(len(mined["disagreements"]), 1)
        self.assertEqual(mined["disagreements"][0]["edit_distance"], 1)

    def test_text_band_strips_thin_margin_ruling_line(self) -> None:
        from vyutpatti_tangut_ocr.line_v3 import prepare_line_64_with_meta

        # Vertical column (H=300, W=120) with characters in x=35..85 and a thin ruling line at x=4
        col = np.full((300, 120), 235, dtype=np.uint8)
        cv2.line(col, (4, 10), (4, 290), 40, thickness=2)
        for y in range(20, 270, 50):
            cv2.rectangle(col, (36, y), (84, y + 36), 30, -1)

        arr_std, _ = prepare_line_64_with_meta(col, vertical=True, img_h=96, text_band=False)
        arr_tb, _ = prepare_line_64_with_meta(col, vertical=True, img_h=96, text_band=True)
        self.assertIsNotNone(arr_std)
        self.assertIsNotNone(arr_tb)
        # Text-band mode should keep characters markedly taller inside the 96px frame than raw min/max
        h_std = int(((arr_std > 0.25).mean(axis=1) > 0.10).sum())
        h_tb = int(((arr_tb > 0.25).mean(axis=1) > 0.10).sum())
        self.assertGreater(h_tb, h_std + 8)

    def test_v43_han_glyph_fusion_and_cross_script_protection(self) -> None:
        from vyutpatti_tangut_ocr.engine_v3 import _fuse_line_han_glyph_cands

        # Low-confidence Han line char should be rescued by strong HanGlyph-v4.3 prediction
        line_c = [("天", 0.36), ("夫", 0.30), ("大", 0.15)]
        han_g = [("夫", 0.88), ("天", 0.06)]
        fused = _fuse_line_han_glyph_cands(line_c, han_g, line_top1_prob=0.36)
        self.assertEqual(fused[0][0], "夫")
        self.assertAlmostEqual(sum(p for _, p in fused), 1.0, places=4)

        # Genuine Tangut Top-1 with zero Han alt should NOT be overwritten by HanGlyph
        tg_line = [("𗼇", 0.72), ("𗀀", 0.18)]
        fused_tg = _fuse_line_han_glyph_cands(tg_line, [("天", 0.65)], line_top1_prob=0.72)
        self.assertEqual(fused_tg[0][0], "𗼇")

        # Cross-script rescue: Tangut misread as low-conf Han with Tangut in Top-5 gets rescued by Glyph
        cross_line = [("人", 0.38), ("𗼇", 0.32), ("𗀀", 0.10)]
        tg_g = [("𗼇", 0.90), ("𗀀", 0.05)]
        fused_cross = _fuse_line_glyph_cands(cross_line, tg_g, line_top1_prob=0.38)
        self.assertEqual(fused_cross[0][0], "𗼇")

    def test_v43_multiview_ctc_merge_and_shallow_lm_beam(self) -> None:
        from vyutpatti_tangut_ocr.sequence_ocr import constrained_ctc_beam, merge_multiview_ctc_topk

        # Frame-aligned multi-view fusion should promote consensus candidate
        v0_i = np.array([[[1, 2], [2, 1]]], dtype=np.int64)
        v0_p = np.array([[[0.46, 0.44], [0.50, 0.40]]], dtype=np.float32)
        v1_i = np.array([[[2, 1], [2, 1]]], dtype=np.int64)
        v1_p = np.array([[[0.80, 0.15], [0.85, 0.10]]], dtype=np.float32)
        mi, mp = merge_multiview_ctc_topk([v0_i, v1_i], [v0_p, v1_p], weights=(0.5, 0.5), top_k=2)
        self.assertEqual(int(mi[0, 0, 0]), 2)
        self.assertGreater(float(mp[0, 0, 0]), 0.60)

        # Shallow LM fusion inside constrained_ctc_beam should prefer coherent Tangut bigram
        class _DummyLM:
            order = 3
            def logp(self, ctx: str, ch: str) -> float:
                if ctx == "𗼇" and ch == "𘂜":
                    return -0.2
                return -6.0

        charset = ["", "𗼇", "𘂜", "𗀀"]
        idx = np.array([[[1, 0], [0, 1], [3, 2]]], dtype=np.int64)
        prob = np.array([[[0.95, 0.05], [0.95, 0.05], [0.52, 0.48]]], dtype=np.float32)
        raw_no_lm = constrained_ctc_beam(idx, prob, charset, {0, 1, 2, 3}, beam_size=6, top_k=2, lm_alpha=0.0)
        raw_lm = constrained_ctc_beam(idx, prob, charset, {0, 1, 2, 3}, beam_size=6, top_k=2, ngram_lm=_DummyLM(), lm_alpha=0.35, lm_gamma=1.0)
        self.assertEqual(raw_no_lm[0][0], "𗼇𗀀")
        self.assertEqual(raw_lm[0][0], "𗼇𘂜")

    def test_v461_homoglyph_normalization_and_cyrillic_preservation(self) -> None:
        from vyutpatti_tangut_ocr.engine_v3 import normalize_script_homoglyphs

        # Folio citations with Cyrillic homoglyphs must normalize to Latin
        self.assertEqual(normalize_script_homoglyphs("0972 𘁤 05b2 05а2/07а2"), "0972 𘁤 05b2 05a2/07a2")
        self.assertEqual(normalize_script_homoglyphs("（в22a，инв. №216-22a）"), "（B22a，инв. №216-22a）")
        # Genuine Russian citations and surnames must stay untouched
        self.assertEqual(
            normalize_script_homoglyphs("科茲洛夫（П.К.Кознов）инв. №214 в СПб"),
            "科茲洛夫（П.К.Кознов）инв. №214 в СПб",
        )
        # Noisy Russian token with strictly-Cyrillic н must stay Cyrillic
        self.assertEqual(normalize_script_homoglyphs("（п.К Ко3ноB）"), "（п.К Ко3ноB）")
        # Standalone Kangxi radical 囗 -> lacuna box □, while radical discussion 囗部 stays intact
        self.assertEqual(normalize_script_homoglyphs("𘜸𗱭𗑁𗨍囗"), "𘜸𗱭𗑁𗨍□")
        self.assertEqual(normalize_script_homoglyphs("漢語字典囗部收字"), "漢語字典囗部收字")

    def test_v461_work_level_isolation_in_feedback_flywheel(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img1 = np.full((64, 180), 220, dtype=np.uint8)
            cv2.rectangle(img1, (10, 10), (40, 40), 20, -1)
            img2 = img1.copy()
            cv2.rectangle(img2, (55, 10), (85, 40), 20, -1)

            record_verified_line(
                img1, "𗼇𘂜𗢳𗖵", feedback_root=root, privacy_scope="public", work_tag="tongyin_a"
            )
            record_verified_line(
                img2, "𗀆𗀇𗀈𗀉", feedback_root=root, privacy_scope="public", work_tag="suijin_ed2"
            )
            out_pub = root / "pub.jsonl"
            stats = export_leak_filtered_manifest(root, out_pub, include_private=False)
            self.assertEqual(stats["exported"], 1)
            self.assertEqual(stats["skipped_work"], 1)

    def test_v462_weak_column_manuscript_specialist_fusion(self) -> None:
        from vyutpatti_tangut_ocr.line_v3 import VyutpattiLineV3

        class _FakeSess:
            def __init__(self, idx_arr: np.ndarray, prob_arr: np.ndarray) -> None:
                self._i = idx_arr
                self._p = prob_arr
                self.calls = 0

            def run(self, _out, _inp):
                self.calls += 1
                return self._i, self._p

        def _make_line(sess, charset):
            obj = VyutpattiLineV3.__new__(VyutpattiLineV3)
            obj.meta = {"ctcPhaseShift": 0.48}
            obj.charset = charset
            obj.c2i = {c: i for i, c in enumerate(charset)}
            obj.img_h = 96
            obj.max_w = 1536
            obj.robust_ink = True
            obj.text_band = True
            obj.vertical_mode = "rot90"
            obj.sess = sess
            obj.all_ids = set(range(len(charset)))
            obj.tangut_ids = {0, 1, 2}
            obj.ipa_ids = {0}
            obj.rhyme_ids = {0}
            obj.iast_ids = {0}
            obj.tag_ids = {0}
            return obj

        charset = ["", "𗼇", "𘂜", "天"]
        # Synthetic vertical column crop (H=120, W=48) with dark ink block
        col = np.full((120, 48), 240, dtype=np.uint8)
        cv2.rectangle(col, (10, 20), (38, 100), 25, -1)

        # Case 1: Weak 2-char Tangut column (p=0.52) -> triggers aux specialist and flips 𗼇𗼇 -> 𘂜𘂜
        p_sess = _FakeSess(
            np.array([[[1, 2], [0, 1], [1, 2], [0, 1]]], np.int64),
            np.array([[[0.52, 0.40], [0.95, 0.05], [0.52, 0.40], [0.95, 0.05]]], np.float32),
        )
        a_sess = _FakeSess(
            np.array([[[0, 2], [2, 1], [0, 2], [2, 1]]], np.int64),  # shifted 1 frame vs primary!
            np.array([[[0.95, 0.05], [0.90, 0.08], [0.95, 0.05], [0.90, 0.08]]], np.float32),
        )
        r1 = _make_line(p_sess, charset).recognize_with_alignment(
            col, vertical=True, aux_line=_make_line(a_sess, charset), aux_thresh=0.85, aux_weight=0.52, aux_tangut_only=True
        )
        self.assertTrue(r1["aux_used"])
        self.assertEqual(a_sess.calls, 1)
        self.assertEqual(r1["text"], "𘂜𘂜")

        # Case 2: High-confidence Tangut column (p=0.95) -> must SKIP aux specialist
        p_hi = _FakeSess(np.array([[[1, 2], [0, 1]]], np.int64), np.array([[[0.95, 0.03], [0.95, 0.05]]], np.float32))
        a_hi = _FakeSess(np.array([[[2, 1], [0, 2]]], np.int64), np.array([[[0.99, 0.01], [0.95, 0.05]]], np.float32))
        r2 = _make_line(p_hi, charset).recognize_with_alignment(
            col, vertical=True, aux_line=_make_line(a_hi, charset), aux_thresh=0.85
        )
        self.assertFalse(r2["aux_used"])
        self.assertEqual(a_hi.calls, 0)
        self.assertEqual(r2["text"], "𗼇")

        # Case 3: Weak pure-Han column -> must SKIP Tangut manuscript specialist
        p_han = _FakeSess(np.array([[[3, 0], [0, 3]]], np.int64), np.array([[[0.55, 0.45], [0.95, 0.05]]], np.float32))
        a_han = _FakeSess(np.array([[[2, 3], [0, 2]]], np.int64), np.array([[[0.90, 0.10], [0.95, 0.05]]], np.float32))
        r3 = _make_line(p_han, charset).recognize_with_alignment(
            col, vertical=True, aux_line=_make_line(a_han, charset), aux_thresh=0.85, aux_tangut_only=True
        )
        self.assertFalse(r3["aux_used"])
        self.assertEqual(a_han.calls, 0)
        self.assertEqual(r3["text"], "天")

    def test_v48_weak_column_vertical_han_specialist_fusion(self) -> None:
        from vyutpatti_tangut_ocr.line_v3 import VyutpattiLineV3

        class _FakeSess:
            def __init__(self, idx_arr, prob_arr):
                self.idx_arr = idx_arr
                self.prob_arr = prob_arr
                self.calls = 0

            def run(self, _out, _feed):
                self.calls += 1
                return self.idx_arr, self.prob_arr

        def _make_line(sess, charset):
            obj = VyutpattiLineV3.__new__(VyutpattiLineV3)
            obj.meta = {"ctcPhaseShift": 0.48}
            obj.charset = charset
            obj.c2i = {c: i for i, c in enumerate(charset)}
            obj.img_h = 96
            obj.max_w = 1536
            obj.robust_ink = True
            obj.text_band = True
            obj.vertical_mode = "rot90"
            obj.sess = sess
            obj.all_ids = set(range(len(charset)))
            obj.tangut_ids = {0, 1}
            obj.ipa_ids = {0}
            obj.rhyme_ids = {0}
            obj.iast_ids = {0}
            obj.tag_ids = {0}
            return obj

        pri_charset = ["", "𗼇", "天", "夫"]
        han_charset = ["", "天", "夫"]  # Han-only specialist vocab!
        col = np.full((120, 48), 240, dtype=np.uint8)
        cv2.rectangle(col, (10, 20), (38, 100), 25, -1)

        # Case 1: Weak vertical Han gloss column (p=0.58) -> triggers Han specialist (frame-shifted!) and flips 天 -> 夫
        p_sess = _FakeSess(
            np.array([[[2, 3], [0, 2]]], np.int64),
            np.array([[[0.58, 0.35], [0.95, 0.05]]], np.float32),
        )
        h_sess = _FakeSess(
            np.array([[[0, 2], [2, 1]]], np.int64),  # 1-frame shift, top1 = idx 2 ('夫')
            np.array([[[0.95, 0.05], [0.92, 0.06]]], np.float32),
        )
        r1 = _make_line(p_sess, pri_charset).recognize_with_alignment(
            col, vertical=True, aux_han_line=_make_line(h_sess, han_charset), aux_han_thresh=0.88, aux_han_weight=0.56
        )
        self.assertTrue(r1["han_aux_used"])
        self.assertEqual(h_sess.calls, 1)
        self.assertEqual(r1["text"], "夫")

        # Case 2: Weak pure-Tangut column -> must SKIP Han specialist
        p_tg = _FakeSess(np.array([[[1, 0], [0, 1]]], np.int64), np.array([[[0.55, 0.45], [0.95, 0.05]]], np.float32))
        h_tg = _FakeSess(np.array([[[2, 1], [0, 2]]], np.int64), np.array([[[0.95, 0.05], [0.95, 0.05]]], np.float32))
        r2 = _make_line(p_tg, pri_charset).recognize_with_alignment(
            col, vertical=True, aux_han_line=_make_line(h_tg, han_charset), aux_han_thresh=0.88
        )
        self.assertFalse(r2["han_aux_used"])
        self.assertEqual(h_tg.calls, 0)
        self.assertEqual(r2["text"], "𗼇")


if __name__ == "__main__":
    unittest.main()
