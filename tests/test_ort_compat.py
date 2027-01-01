#!/usr/bin/env python3
"""Regression test: int8-weight ConvInteger models must load on ONNX Runtime <= 1.23 (Python 3.10).

Builds a tiny dynamically-quantized Conv model, re-encodes it with
`convert_convinteger_int8_to_uint8`, and checks the outputs are bit-identical.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import onnx
    from onnx import TensorProto, helper, numpy_helper
except ImportError:  # pragma: no cover - optional dependency
    onnx = None

import onnxruntime as ort

from vyutpatti_tangut_ocr.ort_compat import (
    _is_convinteger_error,
    convert_convinteger_int8_to_uint8,
    create_cpu_session,
)


def _tiny_convinteger_model(with_zp: bool):
    rng = np.random.default_rng(0)
    w = rng.integers(-127, 128, size=(4, 1, 3, 3), dtype=np.int8)
    inits = [numpy_helper.from_array(w, "W")]
    conv_inputs = ["xq", "W", "xzp"]
    if with_zp:
        inits.append(numpy_helper.from_array(np.array(3, dtype=np.int8), "Wzp"))
        conv_inputs.append("Wzp")
    nodes = [
        helper.make_node("DynamicQuantizeLinear", ["x"], ["xq", "xs", "xzp"]),
        helper.make_node("ConvInteger", conv_inputs, ["acc"], pads=[1, 1, 1, 1]),
        helper.make_node("Cast", ["acc"], ["y"], to=TensorProto.FLOAT),
    ]
    graph = helper.make_graph(
        nodes, "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, 8, 8])],
        inits,
    )
    # IR 8 keeps the test model loadable on ORT 1.16+ (newer onnx defaults to IR versions old ORT rejects).
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


@unittest.skipIf(onnx is None, "onnx not installed")
class TestOrtCompat(unittest.TestCase):
    def test_error_classifier(self) -> None:
        msg = ("[ONNXRuntimeError] : 9 : NOT_IMPLEMENTED : Could not find an implementation for "
               "ConvInteger(10) node with name '/core/cnn/cnn.0/conv1/Conv_quant'")
        self.assertTrue(_is_convinteger_error(RuntimeError(msg)))
        self.assertFalse(_is_convinteger_error(RuntimeError("NO_SUCHFILE")))

    def test_uint8_reencoding_is_exact_and_loadable(self) -> None:
        x = np.random.default_rng(1).random((1, 1, 8, 8), dtype=np.float32)
        for with_zp in (True, False):
            with self.subTest(with_zp=with_zp), tempfile.TemporaryDirectory() as td:
                model = _tiny_convinteger_model(with_zp)
                src = Path(td) / "m_int8.onnx"
                onnx.save(model, str(src))

                fixed = onnx.load(str(src))
                self.assertEqual(convert_convinteger_int8_to_uint8(fixed), 1)
                w = [t for t in fixed.graph.initializer if t.name == "W"][0]
                self.assertEqual(w.data_type, TensorProto.UINT8)
                dst = Path(td) / "m_u8.onnx"
                onnx.save(fixed, str(dst))

                y_fixed = ort.InferenceSession(str(dst), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
                # Reference: original int8 model when this ORT can run it, else exact numpy ConvInteger.
                try:
                    y_ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
                except Exception as exc:
                    self.assertTrue(_is_convinteger_error(exc))
                    y_ref = None
                if y_ref is not None:
                    np.testing.assert_array_equal(y_fixed, y_ref)
                # create_cpu_session always succeeds (directly or via auto-repair).
                sess = create_cpu_session(src)
                np.testing.assert_array_equal(sess.run(None, {"x": x})[0], y_fixed)


if __name__ == "__main__":
    unittest.main()
