"""Vyutpatti-Tangut-OCR v4.5: Clean-Room Multi-Script, Real 12th-Century Woodblock Tangut + 42.6k Real Short MTHv2 Han Sub-Columns (Line-Historical-V-v4.5 + Line-H-v4.4 + HanGlyph-v4.3 + Han 5-gram LM), Dual-Script 3-Stage Cascade & Hybrid DocVLM Tangut OCR Suite."""
from __future__ import annotations

__version__ = "4.5.0"

__all__ = [
    "__version__",
    "default_ocr_home",
    "TeXConfig",
    "export_page_results_to_tex",
    "markdown_to_tex",
    "record_verified_line",
    "mine_dual_engine_disagreements",
    "export_leak_filtered_manifest",
    "VyutpattiBiLMV3",
    "VyutpattiDocVLMv3",
    "VyutpattiGlyphV3",
    "VyutpattiHanGlyphV4",
    "VyutpattiLineV3",
    "VyutpattiOCREngine",
    "VyutpattiVLMTier2",
]


def __getattr__(name: str):
    if name in ("TeXConfig", "export_page_results_to_tex", "markdown_to_tex"):
        from . import tex_exporter

        return getattr(tex_exporter, name)
    if name in ("record_verified_line", "mine_dual_engine_disagreements", "export_leak_filtered_manifest"):
        from . import feedback_flywheel

        return getattr(feedback_flywheel, name)
    if name == "VyutpattiBiLMV3":
        from .bilm_v3 import VyutpattiBiLMV3

        return VyutpattiBiLMV3
    if name == "VyutpattiGlyphV3":
        from .glyph_v3 import VyutpattiGlyphV3

        return VyutpattiGlyphV3
    if name == "VyutpattiHanGlyphV4":
        from .han_glyph_v4 import VyutpattiHanGlyphV4

        return VyutpattiHanGlyphV4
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
