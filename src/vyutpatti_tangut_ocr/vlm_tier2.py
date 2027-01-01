#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.2 — Optional GPU Tier-2 VLM & Whole-Page DocVLM Engine (`vlm_tier2.py`).

Supports two optional GPU Vision-Language OCR backends:
  1. `XiajieGuo/vyutpatti-tangut-docvlm-7b-v3` (Default for whole-page / interlinear-table PDFs):
     `Qwen2.5-VL-7B-Instruct` adapted via ViT+LLM LoRA (r=64) on 100% clean-room Real-PDF
     Round-Trip academic monographs, CASS 4-line tables, Buddhist Dhāraṇī 3-line tables,
     dictionaries, and vertical woodblock pages across 69 open-source OpenType fonts.
  2. `XiajieGuo/vyutpatti-tangut-vlm-ocr-3b` (Lightweight line-level manuscript proofreader):
     `Qwen2.5-VL-3B-Instruct` adapted on Tangut historical manuscripts & woodblock lines.

Automatically detects PEFT LoRA adapters vs full merged checkpoints and uses strictly lazy
imports (`torch`, `transformers`, `peft`) so pure-CPU ONNX users incur zero PyTorch overhead.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

DEFAULT_VLM_MODEL = "XiajieGuo/vyutpatti-tangut-vlm-ocr-3b"
DEFAULT_DOCVLM_MODEL = "XiajieGuo/vyutpatti-tangut-docvlm-7b-v3"

DOCVLM_SYSTEM_PROMPT = (
    "You are Vyutpatti-Tangut-DocVLM-v3, an expert philological OCR engine for Tangut (西夏文) "
    "academic monographs, CASS four-line/three-line interlinear tables, dictionaries, and vertical "
    "woodblock pages. Transcribe every Unicode Tangut character, IPA reconstruction (including all "
    "combining diacritics and superscript tone numbers ¹ ²), Sofronov rhyme code, Sanskrit IAST, "
    "and Han/English text with exact fidelity and zero hallucination."
)

PAGE_PROMPTS = {
    "auto": (
        "Transcribe this Tangut philological PDF page accurately into clean Markdown (using Leipzig "
        "```gloss blocks for interlinear tables), preserving exact Unicode Tangut characters, "
        "IPA reconstructions with diacritics/tones, Sofronov rhyme codes, Sanskrit IAST, and Han/English text."
    ),
    "cass4": (
        "Extract all CASS interlinear Tangut tables on this academic PDF page into clean "
        "Leipzig ```gloss blocks (`\\ex`, `\\gla`, `\\glb`, `\\glc`), preserving exact Unicode Tangut, "
        "IPA diacritics/tones, merged compound glosses, and gloss tags."
    ),
    "dharani3": (
        "Extract all three-line Tangut–Sanskrit IAST–Han dhāraṇī interlinear tables on this PDF page "
        "into clean ```gloss blocks preserving exact Tangut characters, Sanskrit IAST diacritics, and Han phonetic glosses."
    ),
    "monograph": (
        "Transcribe this academic Tangut philology PDF page into clean Markdown, accurately preserving "
        "all Unicode Tangut characters, italicized IPA reconstructions with diacritics/tones, Sofronov rhyme codes, and Han/English prose."
    ),
    "dictionary": (
        "Extract every Tangut dictionary entry from this two-column PDF page in reading order "
        "(left column top-to-bottom, then right column) as Markdown bullet items: "
        "`- <Tangut> [<ID>] *<IPA>* (<Rhyme>) <Gloss>；例：<Compound>`."
    ),
    "vertical": (
        "Transcribe this vertical right-to-left Tangut woodblock page column by column "
        "(from rightmost column to leftmost column, one column per line) into exact Unicode Tangut."
    ),
}


def _is_peft_adapter(model_id_or_path: str) -> Optional[str]:
    """Return base_model_name_or_path if `model_id_or_path` is a PEFT LoRA adapter repo/dir."""
    import json

    p = Path(model_id_or_path)
    cfg_path: Optional[Path] = None
    if p.is_dir() and (p / "adapter_config.json").exists():
        cfg_path = p / "adapter_config.json"
    elif not p.exists():
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(repo_id=model_id_or_path, filename="adapter_config.json")
            cfg_path = Path(downloaded)
        except Exception:
            cfg_path = None
    if cfg_path and cfg_path.exists():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cfg.get("base_model_name_or_path")
    return None


class VyutpattiVLMTier2:
    """Optional GPU Vision-Language OCR backend (supports both line VLM and DocVLM-7B-v3)."""

    def __init__(
        self,
        model_id_or_path: str = DEFAULT_VLM_MODEL,
        *,
        device: Optional[str] = None,
        max_new_tokens: int = 128,
        min_pixels: int = 256 * 28 * 28,
        max_pixels: int = 1024 * 28 * 28,
    ) -> None:
        try:
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        except ImportError as exc:
            raise ImportError(
                "VyutpattiVLMTier2 requires optional GPU VLM dependencies.\n"
                "Install with: `pip install 'vyutpatti-tangut-ocr[vlm]'` (torch, transformers, accelerate, peft)."
            ) from exc

        self._torch = torch
        self.model_id_or_path = model_id_or_path
        self.max_new_tokens = int(max_new_tokens)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if (self.device.startswith("cuda") and torch.cuda.is_bf16_supported()) else torch.float32

        base_id = _is_peft_adapter(model_id_or_path)
        self.processor = AutoProcessor.from_pretrained(
            model_id_or_path,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            trust_remote_code=True,
        )
        load_target = base_id or model_id_or_path
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            load_target,
            torch_dtype=dtype,
            device_map=self.device if self.device.startswith("cuda") else None,
            trust_remote_code=True,
        )
        if base_id:
            try:
                from peft import PeftModel
            except ImportError as exc:
                raise ImportError(
                    "Loading a LoRA DocVLM adapter requires `peft`.\n"
                    "Install with: `pip install 'vyutpatti-tangut-ocr[vlm]'`."
                ) from exc
            self.model = PeftModel.from_pretrained(self.model, model_id_or_path)
        if not self.device.startswith("cuda"):
            self.model.to(self.device)
        self.model.eval()

    def recognize_line(self, image: np.ndarray | Image.Image, *, draft_text: str = "") -> str:
        """Transcribe a historical Tangut manuscript line image (optionally proofreading a draft)."""
        torch = self._torch
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        if draft_text:
            prompt = (
                "Transcribe the Tangut characters in this historical manuscript image accurately. "
                f"Initial OCR draft (may contain errors): {draft_text}\n"
                "Output ONLY the corrected Unicode Tangut text."
            )
        else:
            prompt = (
                "Transcribe all Tangut characters in this historical manuscript image into exact Unicode Tangut. "
                "Output ONLY the transcribed Tangut text."
            )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_in], images=[pil_img], return_tensors="pt", padding=True).to(self.device)

        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(gen, skip_special_tokens=True).strip()

    def read_page_markdown(
        self,
        image: np.ndarray | Image.Image,
        *,
        mode: str = "auto",
        custom_prompt: Optional[str] = None,
        max_new_tokens: int = 896,
    ) -> str:
        """Transcribe an entire academic Tangut PDF page or interlinear table into Markdown / ```gloss."""
        torch = self._torch
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        prompt = custom_prompt or PAGE_PROMPTS.get(mode, PAGE_PROMPTS["auto"])
        messages = [
            {"role": "system", "content": [{"type": "text", "text": DOCVLM_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": prompt},
                ],
            },
        ]
        text_in = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text_in], images=[pil_img], return_tensors="pt", padding=True).to(self.device)

        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        gen = out_ids[0, inputs["input_ids"].shape[1] :]
        return self.processor.decode(gen, skip_special_tokens=True).strip()

    def read_page_tex(
        self,
        image: np.ndarray | Image.Image,
        *,
        mode: str = "auto",
        custom_prompt: Optional[str] = None,
        max_new_tokens: int = 896,
        standalone: bool = True,
        config: Optional["TeXConfig"] = None,
    ) -> str:
        """Transcribe an entire academic Tangut PDF page directly into layout-preserving XeLaTeX (`.tex`)."""
        from .tex_exporter import markdown_to_tex

        md = self.read_page_markdown(
            image,
            mode=mode,
            custom_prompt=custom_prompt,
            max_new_tokens=max_new_tokens,
        )
        return markdown_to_tex(md, layout=mode, standalone=standalone, config=config)

    @staticmethod
    def build_hybrid_tangut_prompt(base_prompt: str, cpu_page_result: dict) -> str:
        """
        Build a Hybrid OCR-guided DocVLM prompt by injecting exact Unicode Tangut drafts
        extracted by the pure-CPU specialist engine (`Line + Glyph + BiLM`).
        """
        tg_lines = []
        for idx, ln in enumerate(cpu_page_result.get("lines", []), 1):
            txt = (ln.get("text") or "").strip()
            if not txt:
                continue
            has_tg = any((0x17000 <= ord(c) <= 0x187FF) or (0x18D00 <= ord(c) <= 0x18D7F) for c in txt)
            if has_tg:
                tg_lines.append(f"[L{idx}] {txt}")
        if not tg_lines:
            return base_prompt
        anchor_block = "\n".join(tg_lines[:40])
        return (
            f"{base_prompt}\n\n"
            "Verified pure-CPU specialist Tangut OCR line drafts (prefer these exact Unicode Tangut "
            "codepoints wherever visually consistent with the image; you remain responsible for "
            "exact layout structure, CASS/dhāraṇī alignment, IPA diacritics/tones, Sofronov rhyme codes, "
            "Sanskrit IAST, and Han/English text):\n"
            f"{anchor_block}"
        )

    def read_page_hybrid_markdown(
        self,
        image: np.ndarray | Image.Image,
        cpu_engine,
        *,
        mode: str = "auto",
        max_new_tokens: int = 896,
    ) -> str:
        """
        Hybrid Whole-Page OCR: runs pure-CPU specialist Tangut cascade (`Line + Glyph + BiLM`)
        to anchor exact 6,176-char Unicode Tangut glyphs, then runs `DocVLM-7B` for layout,
        interlinear table structure, IPA/IAST diacritics, and Han/English prose.
        """
        pil_img = image if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")
        gray = np.array(pil_img.convert("L"), dtype=np.uint8)
        is_vert = True if mode == "vertical" else (False if mode in ("cass4", "dharani3", "monograph", "dictionary") else None)
        cpu_res = cpu_engine.read_page(gray, vertical=is_vert, use_cascade=True)
        base_prompt = PAGE_PROMPTS.get(mode, PAGE_PROMPTS["auto"])
        hybrid_prompt = self.build_hybrid_tangut_prompt(base_prompt, cpu_res)
        return self.read_page_markdown(
            pil_img,
            mode=mode,
            custom_prompt=hybrid_prompt,
            max_new_tokens=max_new_tokens,
        )

    def read_page_hybrid_tex(
        self,
        image: np.ndarray | Image.Image,
        cpu_engine,
        *,
        mode: str = "auto",
        max_new_tokens: int = 896,
        standalone: bool = True,
        config: Optional["TeXConfig"] = None,
    ) -> str:
        """Hybrid Whole-Page OCR directly to compilable layout-preserving XeLaTeX (`.tex`)."""
        from .tex_exporter import markdown_to_tex

        md = self.read_page_hybrid_markdown(image, cpu_engine, mode=mode, max_new_tokens=max_new_tokens)
        return markdown_to_tex(md, layout=mode, standalone=standalone, config=config)


class VyutpattiDocVLMv3(VyutpattiVLMTier2):
    """Convenience wrapper defaulting to flagship whole-page `XiajieGuo/vyutpatti-tangut-docvlm-7b-v3`."""

    def __init__(
        self,
        model_id_or_path: str = DEFAULT_DOCVLM_MODEL,
        *,
        device: Optional[str] = None,
        max_new_tokens: int = 896,
    ) -> None:
        super().__init__(
            model_id_or_path=model_id_or_path,
            device=device,
            max_new_tokens=max_new_tokens,
            min_pixels=256 * 28 * 28,
            max_pixels=1280 * 28 * 28,
        )
