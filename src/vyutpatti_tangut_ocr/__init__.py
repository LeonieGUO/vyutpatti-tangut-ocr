"""Vyutpatti-Tangut-OCR v3.3: Clean-Room Multi-Script, Border-Robust Historical Manuscript & Real-PDF Tangut OCR Suite."""
from __future__ import annotations

__version__ = "3.3.0"

__all__ = [
    "__version__",
    "default_ocr_home",
    "TeXConfig",
    "export_page_results_to_tex",
    "markdown_to_tex",
    "VyutpattiBiLMV3",
    "VyutpattiDocVLMv3",
    "VyutpattiGlyphV3",
    "VyutpattiLineV3",
    "VyutpattiOCREngine",
    "VyutpattiVLMTier2",
]


def __getattr__(name: str):
    if name in ("TeXConfig", "export_page_results_to_tex", "markdown_to_tex"):
        from . import tex_exporter

        return getattr(tex_exporter, name)
    if name == "VyutpattiBiLMV3":
        from .bilm_v3 import VyutpattiBiLMV3

        return VyutpattiBiLMV3
    if name == "VyutpattiGlyphV3":
        from .glyph_v3 import VyutpattiGlyphV3

        return VyutpattiGlyphV3
    if name == "VyutpattiLineV3":
        from .line_v3 import VyutpattiLineV3

        return VyutpattiLineV3
    if name in ("VyutpattiDocVLMv3", "VyutpattiVLMTier2"):
        from . import vlm_tier2

        return getattr(vlm_tier2, name)
    if name in ("VyutpattiOCREngine", "default_ocr_home"):
        from . import engine_v3

        return getattr(engine_v3, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
