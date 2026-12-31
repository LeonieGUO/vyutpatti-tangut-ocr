"""Unit tests for Vyutpatti-Tangut-OCR v5.0 adaptive StrokeRestore-v5 gating & restoration."""
from __future__ import annotations

import cv2
import numpy as np

from vyutpatti_tangut_ocr.stroke_restore_v5 import VyutpattiStrokeRestoreV5, ink_sharpness


class _DummySession:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, _outputs, inputs):
        self.calls += 1
        x = inputs["image"]
        return [np.clip(x * 1.15, 0.0, 1.0).astype(np.float32)]


def _make_dummy_restorer(cutoff: float = 0.60, weight: float = 1.0) -> VyutpattiStrokeRestoreV5:
    obj = VyutpattiStrokeRestoreV5.__new__(VyutpattiStrokeRestoreV5)
    obj.img_h = 96
    obj.blur_cutoff = cutoff
    obj.restore_weight = weight
    obj.sess = _DummySession()
    return obj


def test_ink_sharpness_separates_crisp_from_defocused() -> None:
    crisp = np.zeros((96, 256), dtype=np.float32)
    for x0 in range(20, 230, 32):
        cv2.rectangle(crisp, (x0, 18), (x0 + 20, 78), 1.0, thickness=2)
        cv2.line(crisp, (x0, 48), (x0 + 20, 48), 1.0, thickness=2)
    blur = cv2.resize(
        cv2.resize(crisp, (42, 16), interpolation=cv2.INTER_AREA),
        (256, 96),
        interpolation=cv2.INTER_LINEAR,
    )
    s_crisp = ink_sharpness(crisp)
    s_blur = ink_sharpness(blur)
    assert s_crisp > s_blur + 0.35, f"Expected crisp ({s_crisp:.3f}) >> blur ({s_blur:.3f})"


def test_maybe_restore_bypasses_crisp_and_restores_blurry() -> None:
    restorer = _make_dummy_restorer(cutoff=0.65)
    crisp = np.zeros((96, 160), dtype=np.float32)
    cv2.line(crisp, (20, 16), (20, 80), 1.0, thickness=2)
    cv2.line(crisp, (60, 16), (60, 80), 1.0, thickness=2)

    out_c, used_c, _ = restorer.maybe_restore(crisp)
    assert used_c is False
    assert restorer.sess.calls == 0
    assert np.array_equal(out_c, crisp)

    blur = cv2.resize(
        cv2.resize(crisp, (26, 16), interpolation=cv2.INTER_AREA),
        (160, 96),
        interpolation=cv2.INTER_LINEAR,
    )
    out_b, used_b, _ = restorer.maybe_restore(blur)
    assert used_b is True
    assert restorer.sess.calls == 1
    assert out_b.shape == blur.shape
    assert float(out_b.max()) <= 1.0 and float(out_b.min()) >= 0.0


def test_restore_handles_non_multiple_of_16_width() -> None:
    restorer = _make_dummy_restorer(cutoff=0.99, weight=0.5)
    x = np.full((96, 173), 0.4, dtype=np.float32)
    out = restorer.restore(x)
    assert out.shape == (96, 173)
    assert np.allclose(out, 0.5 * 0.4 + 0.5 * (0.4 * 1.15), atol=1e-5)
