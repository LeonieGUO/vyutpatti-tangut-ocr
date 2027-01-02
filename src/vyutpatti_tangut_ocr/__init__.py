"""Vyutpatti-Tangut-OCR v7.0: Multi-Script Historical & Philological Tangut OCR Suite — Dual-Teacher Structural Glyph-v8.0 (Nishida 34-Layout + 4-Corner + WG2 Stroke-Order + Domain-Explicit Sub-Center ArcFace K=4 + CursiveTangut 6,176) + GTC/IIIF Blur-Robust Vertical Cascade (Line-Historical-V-v4.8 + Line-Manuscript-V-v8.0 + Line-Han-V-v5.0 + Line-H-v4.7) + Dual-Regime StrokeRestore (v5.1 Optical Defocus + v6.0 BN-Free Low-DPI NAFNet) + Low-DPI Border Background Normalization + 8-Layer 1.02M-Char BiLM-v6.1 + HanGlyph-v5.0."""
from __future__ import annotations

__version__ = "7.0.0"

__all__ = [
    "__version__",
    "default_ocr_home",
    "normalize_script_homoglyphs",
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
    if name in ("VyutpattiOCREngine", "default_ocr_home", "normalize_script_homoglyphs"):
        from . import engine_v3

        return getattr(engine_v3, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
