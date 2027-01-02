#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v3.0 — Clean-Room Unified Multi-Script Line Recognizer (`line_v3.py`).

Wraps `vyutpatti_line_v3_int8.onnx` (all 6,176 Unicode Tangut + 5,500 Han +
Gong/Sofronov IPA + Rhyme codes + Sanskrit IAST + Leipzig tags) with:
  - Unified horizontal & vertical (90 deg CCW auto-rotation) preprocessing
  - Native script-constrained CTC prefix beam decoding (`auto`, `tangut`, `han`,
    `ipa`, `rhyme`, `iast`, `leipzig`) eliminating cross-script hallucinations.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from .ort_compat import create_cpu_session

from .sequence_ocr import (
    GLOSS_TAG_ALPHABET,
    IAST_ALPHABET,
    IPA_ALPHABET,
    RHYME_ALPHABET,
    clean_iast_seq,
    clean_ipa_seq,
    clean_rhyme_seq,
    constrained_ctc_beam,
    merge_multiview_ctc_topk,
)


def _extract_robust_text_band(ink: np.ndarray) -> Tuple[int, int, int, int]:
    """
    Find tight `(y0, y1, x0, x1)` ink bounds on a rotated horizontal strip while
    ignoring thin isolated margin ruling lines / speckles that would otherwise
    shrink character scale inside the normalized 96px frame.
    """
    H, W = ink.shape
    ys, xs = np.nonzero(ink > 0.14)
    if len(ys) < 6:
        return 0, 0, 0, 0
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    # Compute row-wise ink density along the strip's height axis
    row_prof = (ink[:, x0 : x1 + 1] > 0.18).mean(axis=1)
    peak = float(row_prof.max()) if len(row_prof) else 0.0
    if peak <= 0.01:
        return y0, y1, x0, x1

    # Find contiguous active vertical bands above 10% of peak density
    active = row_prof >= max(0.018, peak * 0.10)
    bands: List[Tuple[int, int, float]] = []
    in_b = False
    st = 0
    for r in range(H):
        if active[r] and not in_b:
            in_b = True
            st = r
        elif not active[r] and in_b:
            in_b = False
            mass = float(row_prof[st:r].sum())
            bands.append((st, r - 1, mass))
    if in_b:
        bands.append((st, H - 1, float(row_prof[st:H].sum())))

    if len(bands) >= 2:
        # Keep main text band(s) carrying >= 15% of total mass; drop thin outer ruling-line bands
        tot_mass = sum(m for _, _, m in bands) or 1.0
        main_bands = [b for b in bands if b[2] >= tot_mass * 0.12 or (b[1] - b[0] + 1) >= H * 0.18]
        if main_bands:
            y0 = main_bands[0][0]
            y1 = main_bands[-1][1]

    # Recompute tight x bounds inside the cleaned y-band
    ys2, xs2 = np.nonzero(ink[y0 : y1 + 1, :] > 0.14)
    if len(xs2) >= 6:
        x0, x1 = int(xs2.min()), int(xs2.max())
    return y0, y1, x0, x1


def prepare_line_64_with_meta(
    gray_or_ink: np.ndarray,
    *,
    vertical: bool = False,
    img_h: int = 64,
    max_w: int = 1024,
    robust_ink: bool = False,
    vertical_mode: str = "rot90",
    text_band: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, float]]]:
    """
    Normalize a line or column crop into height=`img_h` float32 ink [0, 1], and return
    coordinate mapping metadata so CTC frame indices map directly back onto the original
    unrotated reading axis (`y` for vertical columns, `x` for horizontal lines).
    """
    if gray_or_ink.dtype == np.uint8:
        g = gray_or_ink.astype(np.float32)
        h0, w0 = g.shape
        p90 = float(np.percentile(g, 90))
        if min(h0, w0) <= 32:
            # Low-DPI strips (<= 32 px short side): estimate paper from border/p80 instead of a
            # wide Gaussian blur that would smear dark strokes into the background and erase ink.
            border = np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])
            bg = max(float(np.percentile(g, 80)), float(np.median(border)), 60.0)
            lo = float(np.percentile(g, 1))
            ink = (bg - g) / max(12.0, bg - lo)
            ink = np.clip((ink - 0.12) / 0.88, 0.0, 1.0)
        elif text_band or (robust_ink and (p90 < 215.0 or float(np.percentile(g, 50)) < 195.0)):
            # Smooth local paper background subtraction (handles both bright & aged yellowed scans)
            sig = max(12.0, min(h0, w0) * 0.35)
            bg = cv2.GaussianBlur(g, (0, 0), sig)
            bg = np.maximum(bg, max(p90 * 0.80, 55.0))
            diff = np.clip(bg - g, 0.0, 255.0)
            ink = diff / np.maximum(bg, 55.0)
            ink[ink < 0.11] = 0.0
            if np.any(ink > 0.11):
                p98 = float(np.percentile(ink[ink > 0.11], 98))
                ink = np.clip(ink / max(p98, 0.30), 0.0, 1.0)
        else:
            bg = p90 if p90 >= 60.0 else 255.0
            ink = np.clip((bg - g) / max(bg, 1.0), 0.0, 1.0)
            ink[ink < 0.14] = 0.0
    else:
        ink = np.clip(gray_or_ink.astype(np.float32), 0.0, 1.0)

    axis_len = int(ink.shape[0] if vertical else ink.shape[1])
    if vertical:
        if vertical_mode == "transpose":
            ink = ink.T.copy()
        else:
            ink = np.rot90(ink, k=1)

    if text_band:
        y0, y1, xs_min, xs_max = _extract_robust_text_band(ink)
        if y1 <= y0 or xs_max <= xs_min:
            return None, None
        crop = ink[y0 : y1 + 1, xs_min : xs_max + 1]
        ch, cw = crop.shape
        # Tight ~15% margin so characters occupy ~74px inside 96px (instead of shrinking to 52px!)
        pad_y = max(4, int(round(ch * 0.15)))
        pad_x = max(6, int(round(ch * 0.22)))
    else:
        ys, xs = np.nonzero(ink > 0.14)
        if len(ys) < 6:
            return None, None
        xs_min = int(xs.min())
        xs_max = int(xs.max())
        crop = ink[ys.min() : ys.max() + 1, xs_min : xs_max + 1]
        ch, cw = crop.shape
        pad_y = max(4, int(round(ch * 0.24)))
        pad_x = max(6, int(round(ch * 0.30)))

    crop = np.pad(crop, ((pad_y, pad_y), (pad_x, pad_x)), constant_values=0.0)
    cw_pad = int(crop.shape[1])

    nw = max(16, min(max_w, int(round(cw_pad * (img_h / float(crop.shape[0]))))))
    # Round width to multiple of 16 for clean stride-4/8 CNN alignment
    nw = ((nw + 15) // 16) * 16
    out = cv2.resize(crop, (nw, img_h), interpolation=cv2.INTER_AREA if crop.shape[0] > img_h else cv2.INTER_CUBIC)
    meta = {
        "xs_min": float(xs_min),
        "xs_max": float(xs_max),
        "pad_x": float(pad_x),
        "cw_pad": float(cw_pad),
        "nw": float(nw),
        "axis_len": float(axis_len),
        "native_band": float(ch),
    }
    return np.clip(out, 0.0, 1.0).astype(np.float32), meta


def prepare_line_64(
    gray_or_ink: np.ndarray,
    *,
    vertical: bool = False,
    img_h: int = 64,
    max_w: int = 1024,
    robust_ink: bool = False,
    vertical_mode: str = "rot90",
    text_band: bool = False,
) -> Optional[np.ndarray]:
    """Normalize a line or column crop into height=`img_h` float32 ink [0, 1]."""
    arr, _ = prepare_line_64_with_meta(
        gray_or_ink,
        vertical=vertical,
        img_h=img_h,
        max_w=max_w,
        robust_ink=robust_ink,
        vertical_mode=vertical_mode,
        text_band=text_band,
    )
    return arr


def _ctc_viterbi_char_frames(
    idx: np.ndarray,
    prob: np.ndarray,
    token_ids: List[int],
) -> Tuple[List[Tuple[int, int, float]], float]:
    """
    Forced Viterbi CTC alignment of `token_ids` against top-K frame probabilities `(T, K)`.
    Returns `([(t_start, t_end, peak_prob), ...], mean_char_prob)`.
    """
    if idx.ndim == 3:
        idx = idx[0]
        prob = prob[0]
    T = int(idx.shape[0])
    L = len(token_ids)
    if T == 0 or L == 0:
        return [], 0.0

    # Extended CTC state sequence: [blank, c0, blank, c1, ..., c_{L-1}, blank]
    S = 2 * L + 1
    ext = [0] * S
    for k, tid in enumerate(token_ids):
        ext[2 * k + 1] = tid

    # Build sparse per-frame log-prob lookup
    eps = 1e-6
    log_eps = float(np.log(eps))
    frame_maps: List[Dict[int, float]] = []
    for t in range(T):
        mp: Dict[int, float] = {}
        for j in range(idx.shape[1]):
            cid = int(idx[t, j])
            p = max(float(prob[t, j]), eps)
            if cid not in mp or p > mp[cid]:
                mp[cid] = p
        frame_maps.append(mp)

    neg_inf = -1e18
    dp = np.full((T, S), neg_inf, dtype=np.float64)
    bp = np.zeros((T, S), dtype=np.int32)

    dp[0, 0] = float(np.log(frame_maps[0].get(0, eps)))
    if S > 1:
        dp[0, 1] = float(np.log(frame_maps[0].get(ext[1], eps)))

    for t in range(1, T):
        fm = frame_maps[t]
        prev = dp[t - 1]
        for s in range(S):
            emit = float(np.log(fm.get(ext[s], eps))) if ext[s] in fm else log_eps
            best_val = prev[s]
            best_p = s
            if s > 0 and prev[s - 1] > best_val:
                best_val = prev[s - 1]
                best_p = s - 1
            if s > 1 and ext[s] != 0 and ext[s] != ext[s - 2] and prev[s - 2] > best_val:
                best_val = prev[s - 2]
                best_p = s - 2
            dp[t, s] = best_val + emit
            bp[t, s] = best_p

    end_s = S - 1
    if S > 1 and dp[T - 1, S - 2] > dp[T - 1, S - 1]:
        end_s = S - 2

    path = [0] * T
    cur = end_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = int(bp[t, cur])

    spans: List[Tuple[int, int, float]] = []
    probs_out: List[float] = []
    for k in range(L):
        state_id = 2 * k + 1
        frames = [t for t, st in enumerate(path) if st == state_id]
        if frames:
            t0, t1 = frames[0], frames[-1]
            pk = max(frame_maps[t].get(token_ids[k], eps) for t in frames)
        else:
            approx = int(round((k + 0.5) * T / float(L)))
            approx = max(0, min(T - 1, approx))
            t0 = t1 = approx
            pk = frame_maps[approx].get(token_ids[k], eps)
        spans.append((t0, t1, float(pk)))
        probs_out.append(float(pk))

    mean_p = float(np.mean(probs_out)) if probs_out else 0.0
    return spans, mean_p


def _refine_char_pixel_spans(
    gray_or_ink: np.ndarray,
    frame_spans: List[Tuple[int, int, float]],
    T: int,
    meta: Dict[str, float],
    *,
    vertical: bool,
    phase_shift: float = 0.0,
) -> List[Tuple[int, int]]:
    """Map CTC frame spans back onto the original unrotated reading axis and snap cuts to ink valleys."""
    L = len(frame_spans)
    axis_len = int(meta["axis_len"])
    if L == 0 or T <= 0 or axis_len <= 0:
        return []

    xs_min = meta["xs_min"]
    xs_max = meta["xs_max"]
    pad_x = meta["pad_x"]
    cw_pad = meta["cw_pad"]
    nw = meta["nw"]

    if L == 1:
        return [(max(0, int(round(xs_min)) - 2), min(axis_len, int(round(xs_max)) + 3))]

    def _frame_to_px(t_val: float) -> float:
        x_res = (t_val + 0.5) * (nw / float(T))
        x_pad = x_res * (cw_pad / float(nw))
        return xs_min + (x_pad - pad_x)

    raw_pos = [max(0.0, min(float(axis_len - 1), _frame_to_px(0.5 * (t0 + t1)))) for t0, t1, _ in frame_spans]

    # Estimate typical character pitch along reading axis
    diffs = [raw_pos[i + 1] - raw_pos[i] for i in range(L - 1) if raw_pos[i + 1] > raw_pos[i] + 4.0]
    med_step = float(np.median(diffs)) if diffs else max(18.0, (xs_max - xs_min + 1.0) / float(L))
    half_step = 0.56 * med_step

    # Compensate for CTC leading-edge spike emission phase (e.g., +0.48 step for 96px BiLSTM+Transformer,
    # +0.25 step for 64px SVTR-CTC) so every character center aligns directly with its true glyph body!
    centers = [max(0.0, min(float(axis_len - 1), p + phase_shift * med_step)) for p in raw_pos]

    # Build 1D ink density profile along original reading axis to snap cuts cleanly into whitespace valleys
    if gray_or_ink.dtype == np.uint8:
        bg = float(np.percentile(gray_or_ink, 90))
        if bg < 60.0:
            bg = 255.0
        ink = np.clip((bg - gray_or_ink.astype(np.float32)) / max(bg, 1.0), 0.0, 1.0)
        ink[ink < 0.14] = 0.0
    else:
        ink = np.clip(gray_or_ink.astype(np.float32), 0.0, 1.0)
    proj = ink.mean(axis=1) if vertical else ink.mean(axis=0)

    first_cut = max(0, int(round(centers[0] - half_step)) - 2)
    cuts: List[int] = [first_cut]
    for i in range(L - 1):
        mid = 0.5 * (centers[i] + centers[i + 1])
        rad = max(3, int(round(0.28 * max(centers[i + 1] - centers[i], 8.0))))
        lo = max(int(round(centers[i])) + 2, int(round(mid)) - rad)
        hi = min(int(round(centers[i + 1])) - 2, int(round(mid)) + rad)
        if hi > lo:
            cut = lo + int(np.argmin(proj[lo : hi + 1]))
        else:
            cut = int(round(mid))
        cut = max(cuts[-1] + 4, min(axis_len - 1, cut))
        cuts.append(cut)
    last_cut = min(axis_len, int(round(centers[-1] + half_step)) + 2)
    cuts.append(max(cuts[-1] + 4, last_cut))

    return [(max(0, cuts[i]), min(axis_len, max(cuts[i] + 4, cuts[i + 1]))) for i in range(L)]


class VyutpattiLineV3:
    """Clean-room unified multi-script CTC line recognizer (CPU ONNX)."""

    def __init__(self, model_dir: Path, threads: int = 4, meta_filename: Optional[str] = None) -> None:
        if meta_filename is not None:
            meta_path = model_dir / meta_filename
        else:
            meta_path = model_dir / "vyutpatti_line_v3.json"
            if not meta_path.exists():
                for cand in ("vyutpatti_line_hist_v4.json", "vyutpatti_line_v4.json"):
                    if (model_dir / cand).exists():
                        meta_path = model_dir / cand
                        break
        if not meta_path.exists():
            raise FileNotFoundError(f"Missing Line metadata: {meta_path}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.charset: List[str] = self.meta["charset"]
        self.c2i: Dict[str, int] = {c: i for i, c in enumerate(self.charset)}
        self.img_h: int = int(self.meta.get("imgHeight", 64))
        self.max_w: int = int(self.meta.get("maxWidth", 1024))
        self.robust_ink: bool = bool(self.meta.get("robustInk", False))
        self.text_band: bool = bool(self.meta.get("textBand", False))
        self.vertical_mode: str = str(self.meta.get("verticalMode", "rot90"))

        onnx_name = self.meta.get("onnxFile", "vyutpatti_line_v3_int8.onnx")
        onnx_path = model_dir / onnx_name
        if not onnx_path.exists():
            onnx_path = model_dir / "vyutpatti_line_v3.onnx"
        if not onnx_path.exists():
            raise FileNotFoundError(f"Missing Line ONNX weights under {model_dir}")

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.enable_cpu_mem_arena = False
        so.log_severity_level = 3
        self.sess = create_cpu_session(onnx_path, so)

        # Precompute script-constrained CTC allowed token sets
        self.all_ids: Set[int] = set(range(len(self.charset)))
        self.tangut_ids: Set[int] = {0} | {
            i for i, c in enumerate(self.charset)
            if c and (0x17000 <= ord(c) <= 0x187FF or 0x18D00 <= ord(c) <= 0x18D7F or c in "□…，。、；：")
        }
        self.ipa_ids = self._allow(IPA_ALPHABET)
        self.rhyme_ids = self._allow(RHYME_ALPHABET)
        self.iast_ids = self._allow(IAST_ALPHABET)
        self.tag_ids = self._allow(GLOSS_TAG_ALPHABET)

    def _allow(self, chars) -> Set[int]:
        return {0} | {self.c2i[c] for c in chars if c in self.c2i}

    def recognize_topk(
        self,
        gray_or_ink: np.ndarray,
        *,
        script: str = "auto",
        vertical: bool = False,
        top_k: int = 8,
        beam_size: int = 12,
        ngram_lm=None,
        lm_alpha: float = 0.0,
        lm_gamma: float = 0.75,
        lm_beta: float = 0.0,
    ) -> List[Tuple[str, float]]:
        x = prepare_line_64(
            gray_or_ink,
            vertical=vertical,
            img_h=self.img_h,
            max_w=self.max_w,
            robust_ink=self.robust_ink,
            vertical_mode=self.vertical_mode,
            text_band=self.text_band,
        )
        if x is None:
            return []
        idx, prob = self.sess.run(None, {"image": x[None, None]})

        allowed = {
            "auto": self.all_ids,
            "tangut": self.tangut_ids,
            "ipa": self.ipa_ids,
            "rhyme": self.rhyme_ids,
            "iast": self.iast_ids,
            "leipzig": self.tag_ids,
        }.get(script, self.all_ids)

        raw = constrained_ctc_beam(
            idx,
            prob,
            self.charset,
            allowed,
            beam_size=beam_size,
            top_k=top_k * 2,
            ngram_lm=ngram_lm,
            lm_alpha=lm_alpha,
            lm_gamma=lm_gamma,
            lm_beta=lm_beta,
        )
        if script == "ipa":
            return [(clean_ipa_seq(s), p) for s, p in raw[:top_k] if clean_ipa_seq(s)]
        if script == "rhyme":
            cleaned = [(clean_rhyme_seq(s), p) for s, p in raw if clean_rhyme_seq(s) == "?" or re.fullmatch(r"[12]\.\d{2}", clean_rhyme_seq(s))]
            return cleaned[:top_k] if cleaned else [(clean_rhyme_seq(s), p) for s, p in raw[:top_k]]
        if script == "iast":
            return [(clean_iast_seq(s), p) for s, p in raw[:top_k] if clean_iast_seq(s)]
        return raw[:top_k]

    def recognize_line(self, gray_or_ink: np.ndarray, *, script: str = "auto", vertical: bool = False) -> str:
        cands = self.recognize_topk(gray_or_ink, script=script, vertical=vertical, top_k=1)
        return cands[0][0] if cands else ""

    def recognize_with_alignment(
        self,
        gray_or_ink: np.ndarray,
        *,
        script: str = "auto",
        vertical: bool = False,
        beam_size: int = 12,
        char_top_k: int = 12,
        ngram_lm=None,
        lm_alpha: float = 0.0,
        lm_gamma: float = 0.75,
        lm_beta: float = 0.0,
        tta_thresh: float = 0.0,
        aux_line: Optional["VyutpattiLineV3"] = None,
        aux_thresh: float = 0.85,
        aux_weight: float = 0.52,
        aux_tangut_only: bool = True,
        aux_han_line: Optional["VyutpattiLineV3"] = None,
        aux_han_thresh: float = 1.01,
        aux_han_weight: float = 0.60,
        stroke_restorer=None,
    ) -> Dict:
        """
        Recognize a line/column and also return mean per-character CTC confidence,
        valley-refined upright pixel spans `[(p0, p1), ...]` along the original unrotated
        reading axis (`y` for vertical columns, `x` for horizontal lines), and per-character
        Top-K visual CTC candidate distributions for downstream Glyph + BiLM cascade decoding.

        Optionally fuses a 5-gram LM inside CTC Prefix Beam Search (`lm_alpha > 0`),
        runs batched 3-view morphological TTA on weak lines (`mean_prob < tta_thresh`),
        and fuses a frame-registered specialist recognizer (`aux_line`, e.g. brushed
        manuscript specialist) when primary confidence drops below `aux_thresh`.
        """
        x, meta = prepare_line_64_with_meta(
            gray_or_ink,
            vertical=vertical,
            img_h=self.img_h,
            max_w=self.max_w,
            robust_ink=self.robust_ink,
            vertical_mode=self.vertical_mode,
            text_band=self.text_band,
        )
        if x is None or meta is None:
            return {
                "text": "",
                "score": 0.0,
                "char_spans": [],
                "char_probs": [],
                "char_topk": [],
                "tta_used": False,
                "aux_used": False,
                "stroke_restored": False,
            }
        stroke_restored = False
        ink_sharp_val = 1.0
        native_band = int(round(float(meta.get("native_band", 0.0)))) or None
        if stroke_restorer is not None:
            sr_h = getattr(stroke_restorer, "img_h", 96)
            if self.img_h == sr_h:
                x, stroke_restored, ink_sharp_val = stroke_restorer.maybe_restore(x, native_band=native_band)
            elif native_band is not None and native_band <= 26:
                # Scale-gated horizontal low-res restoration: zero overhead on crisp horizontal lines
                orig_h, orig_w = x.shape
                w96 = max(16, int(round(orig_w * (sr_h / float(orig_h)))))
                w96 = ((w96 + 15) // 16) * 16
                x96 = cv2.resize(x, (w96, sr_h), interpolation=cv2.INTER_CUBIC)
                x96_r, stroke_restored, ink_sharp_val = stroke_restorer.maybe_restore(x96, native_band=native_band)
                if stroke_restored:
                    x = np.clip(cv2.resize(x96_r, (orig_w, orig_h), interpolation=cv2.INTER_AREA), 0.0, 1.0).astype(np.float32)
        idx, prob = self.sess.run(None, {"image": x[None, None]})
        allowed = {
            "auto": self.all_ids,
            "tangut": self.tangut_ids,
            "ipa": self.ipa_ids,
            "rhyme": self.rhyme_ids,
            "iast": self.iast_ids,
            "leipzig": self.tag_ids,
        }.get(script, self.all_ids)
        # Fast visual beam first; activate 5-gram CTC prefix beam search only on weak lines
        # so crisp lines pay zero LM overhead while blurry/cursive lines recover CTC deletions.
        raw = constrained_ctc_beam(
            idx,
            prob,
            self.charset,
            allowed,
            beam_size=beam_size,
            top_k=2,
        )
        if not raw or not raw[0][0]:
            # Rescue empty primary vertical read with dedicated Han or Manuscript specialist
            if vertical and aux_han_line is not None and aux_han_line.img_h == self.img_h:
                h_idx0, h_prob0 = aux_han_line.sess.run(None, {"image": x[None, None]})
                raw_h0 = constrained_ctc_beam(h_idx0, h_prob0, aux_han_line.charset, aux_han_line.all_ids, beam_size=beam_size, top_k=2)
                if raw_h0 and raw_h0[0][0]:
                    h_txt0 = raw_h0[0][0]
                    h_tids0 = [aux_han_line.c2i.get(ch, 0) for ch in h_txt0]
                    h_fspans0, h_mean_p0 = _ctc_viterbi_char_frames(h_idx0, h_prob0, h_tids0)
                    hi20 = h_idx0[0] if h_idx0.ndim == 3 else h_idx0
                    hp20 = h_prob0[0] if h_prob0.ndim == 3 else h_prob0
                    h_ps0 = float(aux_han_line.meta.get("ctcPhaseShift", 0.48))
                    if h_mean_p0 >= 0.42:
                        spans0 = _refine_char_pixel_spans(gray_or_ink, h_fspans0, int(hi20.shape[0]), meta, vertical=vertical, phase_shift=h_ps0)
                        topk0 = []
                        for k0, (t0, t1, pk0) in enumerate(h_fspans0):
                            agg0: Dict[str, float] = {h_txt0[k0]: max(float(pk0), 1e-4)}
                            for t in range(max(0, t0), min(int(hi20.shape[0]) - 1, t1) + 1):
                                for j in range(hi20.shape[1]):
                                    cid0 = int(hi20[t, j])
                                    if cid0 > 0 and cid0 < len(aux_han_line.charset) and aux_han_line.charset[cid0]:
                                        p0 = float(hp20[t, j])
                                        if p0 > agg0.get(aux_han_line.charset[cid0], 0.0):
                                            agg0[aux_han_line.charset[cid0]] = p0
                            items0 = sorted(agg0.items(), key=lambda kv: -kv[1])[:char_top_k]
                            tot0 = sum(p for _, p in items0) or 1.0
                            topk0.append([(c, round(p / tot0, 6)) for c, p in items0])
                        return {
                            "text": h_txt0,
                            "score": round(min(float(h_mean_p0), 0.72), 4),
                            "char_spans": spans0,
                            "char_probs": [round(min(float(p), 0.72), 4) for _, _, p in h_fspans0],
                            "char_topk": topk0,
                            "tta_used": False,
                            "aux_used": False,
                            "han_aux_used": True,
                        }
            return {
                "text": "",
                "score": 0.0,
                "char_spans": [],
                "char_probs": [],
                "char_topk": [],
                "tta_used": False,
                "aux_used": False,
            }

        text = raw[0][0]
        token_ids = [self.c2i.get(ch, 0) for ch in text]
        frame_spans, mean_p = _ctc_viterbi_char_frames(idx, prob, token_ids)

        if ngram_lm is not None and lm_alpha > 0.0 and mean_p < 0.92 and len(text) >= 2:
            raw_lm = constrained_ctc_beam(
                idx,
                prob,
                self.charset,
                allowed,
                beam_size=max(beam_size, 14),
                top_k=2,
                ngram_lm=ngram_lm,
                lm_alpha=lm_alpha,
                lm_gamma=lm_gamma,
                lm_beta=lm_beta,
            )
            if raw_lm and raw_lm[0][0]:
                text = raw_lm[0][0]
                token_ids = [self.c2i.get(ch, 0) for ch in text]
                frame_spans, mean_p = _ctc_viterbi_char_frames(idx, prob, token_ids)

        # Batched 3-view morphological TTA on weak lines (pixel-registered frames -> exact 1:1 fusion!)
        tta_used = False
        if tta_thresh > 0.0 and mean_p < tta_thresh and len(text) >= 1:
            k2 = np.ones((2, 2), dtype=np.uint8)
            x_dil = np.clip(0.5 * (x + cv2.dilate(x, k2, iterations=1)), 0.0, 1.0).astype(np.float32)
            x_ero = np.clip(0.5 * (x + cv2.erode(x, k2, iterations=1)), 0.0, 1.0).astype(np.float32)
            aux_batch = np.stack([x_dil, x_ero], axis=0)[:, None]
            aux_idx, aux_prob = self.sess.run(None, {"image": aux_batch})
            idx_f, prob_f = merge_multiview_ctc_topk(
                [idx, aux_idx[0:1], aux_idx[1:2]],
                [prob, aux_prob[0:1], aux_prob[1:2]],
                weights=(0.50, 0.25, 0.25),
                top_k=int(idx.shape[-1]),
            )
            raw_f = constrained_ctc_beam(
                idx_f,
                prob_f,
                self.charset,
                allowed,
                beam_size=beam_size,
                top_k=2,
                ngram_lm=ngram_lm,
                lm_alpha=lm_alpha,
                lm_gamma=lm_gamma,
                lm_beta=lm_beta,
            )
            if raw_f and raw_f[0][0]:
                idx, prob = idx_f, prob_f
                text = raw_f[0][0]
                token_ids = [self.c2i.get(ch, 0) for ch in text]
                frame_spans, mean_p = _ctc_viterbi_char_frames(idx, prob, token_ids)
                tta_used = True

        idx2 = idx[0] if idx.ndim == 3 else idx
        prob2 = prob[0] if prob.ndim == 3 else prob
        T = int(idx2.shape[0])
        phase_shift = float(self.meta.get("ctcPhaseShift", 0.48 if (self.img_h >= 96 or self.text_band) else 0.25))
        char_spans = _refine_char_pixel_spans(
            gray_or_ink, frame_spans, T, meta, vertical=vertical, phase_shift=phase_shift
        )

        def _extract_char_topk(
            i2: np.ndarray,
            p2: np.ndarray,
            f_spans: List[Tuple[int, int, float]],
            txt_s: str,
            cset: List[str],
            allow_ids: Set[int],
        ) -> List[List[Tuple[str, float]]]:
            t_len = int(i2.shape[0])
            out_tk: List[List[Tuple[str, float]]] = []
            for k, (t0, t1, pk) in enumerate(f_spans):
                ch_top1 = txt_s[k]
                agg: Dict[str, float] = {ch_top1: max(float(pk), 1e-4)}
                lo = max(0, t0)
                hi = min(t_len - 1, t1)
                for t in range(lo, hi + 1):
                    for j in range(i2.shape[1]):
                        cid = int(i2[t, j])
                        if cid == 0 or cid not in allow_ids or cid >= len(cset):
                            continue
                        ch = cset[cid]
                        if not ch:
                            continue
                        p = float(p2[t, j])
                        if p > agg.get(ch, 0.0):
                            agg[ch] = p
                items = sorted(agg.items(), key=lambda kv: -kv[1])[:char_top_k]
                tot = sum(p for _, p in items) or 1.0
                out_tk.append([(c, round(p / tot, 6)) for c, p in items])
            return out_tk

        char_topk = _extract_char_topk(idx2, prob2, frame_spans, text, self.charset, allowed)
        char_probs = [round(float(p), 4) for _, _, p in frame_spans]

        # Drift-free character-level specialist fusion on vertical Tangut columns:
        # Independently decodes `aux_line` so 1-2 frame CTC spike timing drift between
        # independently fine-tuned models never blurs spikes or shifts Stage-2 glyph crops!
        # Covers 1-char pure-Tangut headword columns as well as multi-char columns when
        # either mean confidence < aux_thresh or any position drops below 0.90, and caps
        # disagreement positions <= 0.70 so Stage-2 3-view upright Glyph-v6.0 always arbitrates.
        aux_used = False
        min_p_tg = min(char_probs) if char_probs else 1.0
        if (
            aux_line is not None
            and vertical
            and aux_thresh > 0.0
            and (mean_p < aux_thresh or min_p_tg < 0.86)
            and len(text) >= 1
            and aux_line.img_h == self.img_h
        ):
            n_tg = sum(1 for ch in text if 0x17000 <= ord(ch) <= 0x18DFF)
            is_tg_col = (n_tg == 1) if len(text) == 1 else (n_tg >= max(2, int(len(text) * 0.7)))
            if (not aux_tangut_only) or is_tg_col:
                aux_idx, aux_prob = aux_line.sess.run(None, {"image": x[None, None]})
                aux_allow = aux_line.tangut_ids if script == "tangut" else aux_line.all_ids
                raw_a = constrained_ctc_beam(
                    aux_idx,
                    aux_prob,
                    aux_line.charset,
                    aux_allow,
                    beam_size=beam_size,
                    top_k=2,
                    ngram_lm=ngram_lm,
                    lm_alpha=lm_alpha,
                    lm_gamma=lm_gamma,
                    lm_beta=lm_beta,
                )
                if raw_a and raw_a[0][0]:
                    a_txt = raw_a[0][0]
                    a_tids = [aux_line.c2i.get(ch, 0) for ch in a_txt]
                    a_fspans, a_mean_p = _ctc_viterbi_char_frames(aux_idx, aux_prob, a_tids)
                    ai2 = aux_idx[0] if aux_idx.ndim == 3 else aux_idx
                    ap2 = aux_prob[0] if aux_prob.ndim == 3 else aux_prob
                    a_topk = _extract_char_topk(ai2, ap2, a_fspans, a_txt, aux_line.charset, aux_allow)
                    if len(a_txt) == len(text):
                        w_aux = min(max(float(aux_weight), 0.10), 0.75)
                        w_pri = 1.0 - w_aux
                        new_chars: List[str] = []
                        new_probs: List[float] = []
                        new_topk: List[List[Tuple[str, float]]] = []
                        for k in range(len(text)):
                            sc: Dict[str, float] = {}
                            for c, p in char_topk[k]:
                                sc[c] = sc.get(c, 0.0) + w_pri * float(p)
                            for c, p in a_topk[k]:
                                sc[c] = sc.get(c, 0.0) + w_aux * float(p)
                            pri_top3 = {c for c, _ in char_topk[k][:3]}
                            aux_top3 = {c for c, _ in a_topk[k][:3]}
                            for c in pri_top3 & aux_top3:
                                if c in sc:
                                    sc[c] *= 1.15
                            ranked = sorted(sc.items(), key=lambda kv: -kv[1])[:char_top_k]
                            tot = sum(p for _, p in ranked) or 1.0
                            normed = [(c, round(p / tot, 6)) for c, p in ranked]
                            new_topk.append(normed)
                            new_chars.append(normed[0][0])
                            pk_p, pk_a = float(char_probs[k]), float(a_fspans[k][2])
                            if text[k] != a_txt[k]:
                                new_probs.append(round(min(pk_p, pk_a, 0.70), 4))
                            else:
                                new_probs.append(round(w_pri * pk_p + w_aux * pk_a, 4))
                        text = "".join(new_chars)
                        char_topk = new_topk
                        char_probs = new_probs
                        mean_p = float(np.mean(char_probs)) if char_probs else mean_p
                        aux_used = True
                    elif len(a_txt) >= len(text) and a_mean_p >= mean_p + 0.07:
                        a_T = int(ai2.shape[0])
                        a_ps = float(aux_line.meta.get("ctcPhaseShift", phase_shift))
                        text = a_txt
                        char_topk = a_topk
                        char_probs = [round(min(float(p), 0.78), 4) for _, _, p in a_fspans]
                        char_spans = _refine_char_pixel_spans(
                            gray_or_ink, a_fspans, a_T, meta, vertical=vertical, phase_shift=a_ps
                        )
                        mean_p = a_mean_p
                        aux_used = True

        # Drift-free character-level dedicated Vertical Han specialist fusion on pure-Han
        # vertical columns (e.g. woodblock bilingual gloss boxes in zzz_wb / luo_glossary):
        # Strictly skips columns with strong Tangut mass so Stage-2 Tangut cross-script rescue
        # is never hijacked; strips spurious low-prob Tangut bleed when Line-Han-V is confident;
        # rescues boundary-dropped Han chars (e.g. 令->勒令, 阿力->阿力傍); and keeps confidence
        # conservative (<= 0.72) on disagreement so Stage-2 upright HanGlyph-v4.4 always arbitrates!
        han_aux_used = False
        if (
            aux_han_line is not None
            and vertical
            and aux_han_thresh > 0.0
            and len(text) >= 1
            and aux_han_line.img_h == self.img_h
        ):
            n_han = sum(1 for ch in text if (0x3400 <= ord(ch) <= 0x4DBF or 0x4E00 <= ord(ch) <= 0x9FFF))
            if len(text) == 1:
                has_tg_mass = sum(float(p) for c, p in char_topk[0] if 0x17000 <= ord(c) <= 0x18DFF) >= 0.22
            else:
                has_tg_mass = (
                    float(np.mean([sum(float(p) for c, p in tk if 0x17000 <= ord(c) <= 0x18DFF) for tk in char_topk]))
                    >= 0.25
                )
            min_p = min(char_probs) if char_probs else 1.0
            is_pure_han_col = (n_han == len(text)) and (not has_tg_mass) and (
                mean_p < aux_han_thresh or min_p < 0.88
            )
            # Also check majority-Han short columns where 1 Han glyph was misread as noisy Tangut (e.g. '𗹳緊' -> '風緊')
            is_maj_han_rescue = (
                (not is_pure_han_col)
                and (2 <= len(text) <= 6)
                and (n_han >= (len(text) + 1) // 2)
                and (mean_p < 0.78)
            )
            if is_pure_han_col or is_maj_han_rescue:
                h_idx, h_prob = aux_han_line.sess.run(None, {"image": x[None, None]})
                raw_h = constrained_ctc_beam(
                    h_idx,
                    h_prob,
                    aux_han_line.charset,
                    aux_han_line.all_ids,
                    beam_size=beam_size,
                    top_k=2,
                )
                if raw_h and raw_h[0][0]:
                    h_txt = raw_h[0][0]
                    h_tids = [aux_han_line.c2i.get(ch, 0) for ch in h_txt]
                    h_fspans, h_mean_p = _ctc_viterbi_char_frames(h_idx, h_prob, h_tids)
                    hi2 = h_idx[0] if h_idx.ndim == 3 else h_idx
                    hp2 = h_prob[0] if h_prob.ndim == 3 else h_prob
                    h_topk = _extract_char_topk(hi2, hp2, h_fspans, h_txt, aux_han_line.charset, aux_han_line.all_ids)
                    if is_maj_han_rescue:
                        # Strict guard: only rescue noisy Tangut-as-Han when Line-Han-V is overwhelmingly confident!
                        if len(h_txt) == len(text) and h_mean_p >= 0.80 and h_mean_p >= mean_p + 0.14:
                            h_T = int(hi2.shape[0])
                            h_ps = float(aux_han_line.meta.get("ctcPhaseShift", phase_shift))
                            text = h_txt
                            char_topk = h_topk
                            char_probs = [round(min(float(p), 0.78), 4) for _, _, p in h_fspans]
                            char_spans = _refine_char_pixel_spans(
                                gray_or_ink, h_fspans, h_T, meta, vertical=vertical, phase_shift=h_ps
                            )
                            mean_p = float(np.mean(char_probs)) if char_probs else h_mean_p
                            han_aux_used = True
                    elif len(h_txt) == len(text):
                        w_h = min(max(float(aux_han_weight), 0.15), 0.72)
                        w_p = 1.0 - w_h
                        new_chars_h: List[str] = []
                        new_probs_h: List[float] = []
                        new_topk_h: List[List[Tuple[str, float]]] = []
                        for k in range(len(text)):
                            sc: Dict[str, float] = {}
                            for c, p in char_topk[k]:
                                if h_mean_p >= 0.72 and (0x17000 <= ord(c) <= 0x18DFF):
                                    continue
                                sc[c] = sc.get(c, 0.0) + w_p * float(p)
                            for c, p in h_topk[k]:
                                sc[c] = sc.get(c, 0.0) + w_h * float(p)
                            pri_top3 = {c for c, _ in char_topk[k][:3]}
                            h_top3 = {c for c, _ in h_topk[k][:3]}
                            for c in pri_top3 & h_top3:
                                if c in sc:
                                    sc[c] *= 1.18
                            ranked = sorted(sc.items(), key=lambda kv: -kv[1])[:char_top_k]
                            tot = sum(p for _, p in ranked) or 1.0
                            normed = [(c, round(p / tot, 6)) for c, p in ranked]
                            new_topk_h.append(normed)
                            new_chars_h.append(normed[0][0])
                            pk_p, pk_h = float(char_probs[k]), float(h_fspans[k][2])
                            if text[k] != h_txt[k]:
                                new_probs_h.append(round(min(pk_p, pk_h, 0.72), 4))
                            else:
                                new_probs_h.append(round(w_p * pk_p + w_h * pk_h, 4))
                        text = "".join(new_chars_h)
                        char_topk = new_topk_h
                        char_probs = new_probs_h
                        mean_p = float(np.mean(char_probs)) if char_probs else mean_p
                        han_aux_used = True
                    elif 1 <= len(h_txt) <= 8:
                        shared = sum(1 for c in text if c in h_txt)
                        is_boundary_rescue = (
                            (len(h_txt) == len(text) + 1)
                            and (shared >= max(1, len(text) - 1))
                            and (h_mean_p >= 0.62)
                        )
                        is_much_stronger = (len(h_txt) >= len(text)) and (h_mean_p >= mean_p + 0.12) and (h_mean_p >= 0.75)
                        # Rescue severe multi-char Han deletion on tall vertical boxes (e.g. 4-char box collapsed to 1 weak char)
                        H_img, W_img = gray_or_ink.shape[:2]
                        aspect_cap = max(2, int(round((H_img / max(W_img, 1)) * 1.35)))
                        is_severe_del_rescue = (
                            (len(h_txt) > len(text))
                            and (len(h_txt) <= aspect_cap)
                            and (mean_p < 0.55)
                            and (h_mean_p >= mean_p + 0.06)
                            and (h_mean_p >= 0.34)
                        )
                        if is_boundary_rescue or is_much_stronger or is_severe_del_rescue:
                            h_T = int(hi2.shape[0])
                            h_ps = float(aux_han_line.meta.get("ctcPhaseShift", phase_shift))
                            text = h_txt
                            char_topk = h_topk
                            cap_p = 0.70 if is_severe_del_rescue else 0.78
                            char_probs = [round(min(float(p), cap_p), 4) for _, _, p in h_fspans]
                            char_spans = _refine_char_pixel_spans(
                                gray_or_ink, h_fspans, h_T, meta, vertical=vertical, phase_shift=h_ps
                            )
                            mean_p = float(np.mean(char_probs)) if char_probs else h_mean_p
                            han_aux_used = True

        return {
            "text": text,
            "score": round(float(mean_p), 4),
            "char_spans": char_spans,
            "char_probs": char_probs,
            "char_topk": char_topk,
            "tta_used": tta_used,
            "aux_used": aux_used,
            "han_aux_used": han_aux_used,
            "stroke_restored": stroke_restored,
            "ink_sharpness": round(float(ink_sharp_val), 4),
            "restored_ink": x if stroke_restored else None,
            "prep_meta": meta if stroke_restored else None,
        }
