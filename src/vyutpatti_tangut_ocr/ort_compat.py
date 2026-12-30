#!/usr/bin/env python3
"""
Cross-version ONNX Runtime compatibility for Vyutpatti INT8 weights.

Why this exists
---------------
Dynamically quantized models (`quantize_dynamic(weight_type=QInt8)`) contain
`ConvInteger` nodes with *signed* int8 weights. ONNX Runtime <= 1.23 only ships a
CPU ConvInteger kernel for uint8 weights, so loading fails with

    NOT_IMPLEMENTED : Could not find an implementation for ConvInteger(10) node ...

ORT >= 1.24 has the int8 kernel but ships no Python 3.10 wheels, so every Python
3.10 environment (common default for Windows/conda) hits this error.

`create_cpu_session()` loads a model normally and, if that specific error occurs,
transparently re-encodes the int8 ConvInteger weights as uint8 (shift by +128 on both
weight and weight zero-point — mathematically exact: (w - w_zp) is unchanged) into a
cached `*.u8compat.onnx` sibling and loads that instead. The repair needs the optional
`onnx` package (`pip install onnx`); without it a clear, actionable error is raised.

CLI:  python -m vyutpatti_tangut_ocr.ort_compat [--ocr-home DIR]   # repair all weights in place
"""
from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path
from typing import Optional

import onnxruntime as ort

COMPAT_SUFFIX = ".u8compat.onnx"

_HELP = (
    "This ONNX Runtime build ({ver}) cannot run int8-weight ConvInteger nodes in {path}.\n"
    "Fix (any one of):\n"
    "  1. Re-download the patched weights:  vyutpatti-ocr-download\n"
    "  2. pip install onnx   (Vyutpatti then auto-repairs the model on first load), or run\n"
    "     python -m vyutpatti_tangut_ocr.ort_compat\n"
    "  3. Use Python >= 3.11 with onnxruntime >= 1.24."
)


def _is_convinteger_error(exc: BaseException) -> bool:
    msg = str(exc)
    return "ConvInteger" in msg and ("NOT_IMPLEMENTED" in msg or "Could not find an implementation" in msg)


def convert_convinteger_int8_to_uint8(model) -> int:
    """Re-encode int8 ConvInteger weights / weight zero-points of an `onnx.ModelProto` as uint8.

    Operates in place and returns the number of ConvInteger nodes patched. Integer
    accumulations — and hence model outputs — are bit-identical.
    """
    import numpy as np
    from onnx import TensorProto, numpy_helper

    inits = {t.name: t for t in model.graph.initializer}
    consumers: dict = {}
    for n in model.graph.node:
        for i, name in enumerate(n.input):
            consumers.setdefault(name, set()).add((n.op_type, i))

    def shift(name: str) -> None:
        t = inits.get(name)
        if t is None or t.data_type != TensorProto.INT8:
            return
        if any(op != "ConvInteger" or idx not in (1, 3) for op, idx in consumers.get(name, ())):
            raise RuntimeError(f"Initializer {name!r} is shared with non-ConvInteger-weight consumers")
        arr = numpy_helper.to_array(t).astype(np.int16) + 128
        t.CopyFrom(numpy_helper.from_array(arr.astype(np.uint8), name))

    patched = 0
    for n in model.graph.node:
        if n.op_type != "ConvInteger":
            continue
        w_name = n.input[1]
        if w_name not in inits or inits[w_name].data_type != TensorProto.INT8:
            continue
        shift(w_name)
        if len(n.input) > 3 and n.input[3]:
            shift(n.input[3])
        else:
            # Implicit int8 zero-point 0  ->  explicit uint8 zero-point 128.
            zp_name = f"{w_name}_u8_zero_point"
            if zp_name not in inits:
                zp = numpy_helper.from_array(np.array(128, dtype=np.uint8), zp_name)
                model.graph.initializer.append(zp)
                inits[zp_name] = zp
            while len(n.input) < 4:
                n.input.append("")
            n.input[3] = zp_name
        patched += 1
    return patched


def repair_onnx_file(src: Path, dst: Optional[Path] = None) -> int:
    """Patch `src` (in place unless `dst` given). Returns number of nodes patched (0 = untouched)."""
    import onnx

    src = Path(src)
    dst = Path(dst) if dst is not None else src
    model = onnx.load(str(src))
    patched = convert_convinteger_int8_to_uint8(model)
    if patched:
        # (No onnx.checker here: its strictness varies across onnx versions; ORT validates on load.)
        # Atomic write so an interrupted repair never leaves a truncated model behind.
        fd, tmp = tempfile.mkstemp(suffix=".onnx", dir=str(dst.parent))
        os.close(fd)
        try:
            onnx.save(model, tmp)
            os.replace(tmp, dst)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    return patched


def _compat_path(onnx_path: Path) -> Path:
    return onnx_path.with_name(onnx_path.name[: -len(".onnx")] + COMPAT_SUFFIX) if onnx_path.suffix == ".onnx" \
        else onnx_path.with_name(onnx_path.name + COMPAT_SUFFIX)


def create_cpu_session(onnx_path, sess_options: Optional[ort.SessionOptions] = None) -> ort.InferenceSession:
    """`ort.InferenceSession(path, providers=["CPUExecutionProvider"])` with automatic ConvInteger repair."""
    onnx_path = Path(onnx_path)
    providers = ["CPUExecutionProvider"]
    try:
        return ort.InferenceSession(str(onnx_path), sess_options, providers=providers)
    except Exception as exc:  # onnxruntime raises its own pybind exception types
        if not _is_convinteger_error(exc):
            raise
        first_exc = exc

    compat = _compat_path(onnx_path)
    if not (compat.exists() and compat.stat().st_mtime >= onnx_path.stat().st_mtime):
        try:
            import onnx  # noqa: F401
        except ImportError:
            raise RuntimeError(_HELP.format(ver=ort.__version__, path=onnx_path)) from first_exc
        try:
            repair_onnx_file(onnx_path, compat)
        except OSError:
            # Weights dir not writable -> fall back to a per-user cache dir.
            cache = Path(tempfile.gettempdir()) / "vyutpatti-ocr-compat"
            cache.mkdir(parents=True, exist_ok=True)
            compat = cache / compat.name
            repair_onnx_file(onnx_path, compat)
    return ort.InferenceSession(str(compat), sess_options, providers=providers)


def repair_ocr_home(ocr_home: Path) -> int:
    total = 0
    for p in sorted(Path(ocr_home).rglob("*.onnx")):
        if p.name.endswith(COMPAT_SUFFIX):
            continue
        n = repair_onnx_file(p)
        if n:
            print(f"patched {n:3d} ConvInteger node(s): {p}")
        total += n
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="Repair Vyutpatti INT8 ONNX weights for ONNX Runtime <= 1.23 (Python 3.10).")
    ap.add_argument("--ocr-home", type=Path,
                    default=Path(os.environ.get("VYUTPATTI_OCR_HOME") or (Path.home() / ".vyutpatti-ocr")))
    ap.add_argument("files", nargs="*", type=Path, help="Specific .onnx files (default: every model under --ocr-home)")
    args = ap.parse_args()
    total = sum(repair_onnx_file(f) for f in args.files) if args.files else repair_ocr_home(args.ocr_home)
    print(f"Done: {total} ConvInteger node(s) re-encoded int8 -> uint8 (onnxruntime {ort.__version__}).")


if __name__ == "__main__":
    main()
