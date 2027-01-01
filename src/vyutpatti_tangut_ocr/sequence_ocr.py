#!/usr/bin/env python3
"""
Script-Constrained CTC Sequence Decoding (`sequence_ocr.py`) for Vyutpatti-Tangut-OCR v3.0.

Provides strict script-specific CTC prefix beam search masks (Tangut, Gong/Sofronov IPA,
Sofronov rhyme codes, Sanskrit IAST transliteration, and Leipzig grammatical gloss tags)
plus confidence-gated multi-source candidate fusion, completely eliminating cross-script
hallucinations inside academic interlinear tables and multilingual lines.
"""
from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


# Phonological / transliteration alphabets supported by `Vyutpatti-Line-v3`
IPA_ALPHABET: Tuple[str, ...] = tuple(
    list("abcdefghijklmnopqrstuvwxyzɨəŋɣśźịạọụẹãĩũẽõ·ˑꞏʔ'¹²12-/?()[]")
    + ["a̱", "e̱", "i̱", "o̱", "u̱", "ə̱", "ɨ̱", "\u0331", "\u0323", "\u0303", "\u032f"]
)

RHYME_ALPHABET: Tuple[str, ...] = tuple(list("0123456789.?？"))

IAST_ALPHABET: Tuple[str, ...] = tuple(
    list("abcdefghijklmnopqrstuvwxyzāīūṛṝḷṅñṭḍṇśṣṃḥ'-() ")
)

GLOSS_TAG_ALPHABET: Tuple[str, ...] = tuple(
    list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789△/-()")
)


def _lse(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def clean_ipa_seq(text: str) -> str:
    """Normalize visual dot variants emitted by neural CTC (`ˑ`/`ꞏ` -> `·`)."""
    if not text:
        return ""
    s = text.strip()
    s = s.replace("\u02d1", "·").replace("\ua78f", "·")
    return s


def clean_rhyme_seq(text: str) -> str:
    s = text.strip().replace("？", "?")
    if s == "?":
        return "?"
    m = re.search(r"([12])\.(\d{1,2})", s)
    if m:
        tone, num = m.group(1), m.group(2)
        if len(num) == 1:
            num = num + "0"
        return f"{tone}.{num}"
    return s


def clean_iast_seq(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip())


def _is_tangut_cp(ch: str) -> bool:
    if not ch or len(ch) != 1:
        return False
    cp = ord(ch)
    return (0x17000 <= cp <= 0x187FF) or (0x18D00 <= cp <= 0x18D7F)


def merge_multiview_ctc_topk(
    idx_views: List[np.ndarray],
    prob_views: List[np.ndarray],
    weights: Tuple[float, ...] = (0.50, 0.25, 0.25),
    top_k: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fuse frame-aligned sparse top-K CTC probability tensors across multiple morphological views
    (e.g., original + 2x2 dilate blend + 2x2 erode blend on the same normalized strip).
    All views must share identical frame count `T`.
    """
    if len(idx_views) == 1:
        return idx_views[0], prob_views[0]

    v0_idx = idx_views[0][0] if idx_views[0].ndim == 3 else idx_views[0]
    T = int(v0_idx.shape[0])
    out_idx = np.zeros((1, T, top_k), dtype=np.int64)
    out_prob = np.zeros((1, T, top_k), dtype=np.float32)

    norm_idx = [arr[0] if arr.ndim == 3 else arr for arr in idx_views]
    norm_prob = [arr[0] if arr.ndim == 3 else arr for arr in prob_views]
    w_sum = sum(weights[: len(norm_idx)]) or 1.0
    w_norm = [w / w_sum for w in weights[: len(norm_idx)]]

    for t in range(T):
        acc: Dict[int, float] = {}
        for vi in range(len(norm_idx)):
            w = w_norm[vi]
            row_i = norm_idx[vi][t].tolist()
            row_p = norm_prob[vi][t].tolist()
            for cid, p in zip(row_i, row_p):
                if p > 0.0:
                    acc[cid] = acc.get(cid, 0.0) + w * float(p)
        if not acc:
            continue
        ranked = sorted(acc.items(), key=lambda kv: -kv[1])[:top_k]
        for j, (cid, p) in enumerate(ranked):
            out_idx[0, t, j] = cid
            out_prob[0, t, j] = p
    return out_idx, out_prob


def constrained_ctc_beam(
    idx: np.ndarray,
    prob: np.ndarray,
    charset: List[str],
    allowed_ids: Set[int],
    *,
    beam_size: int = 10,
    top_k: int = 8,
    min_frame_prob: float = 1e-4,
    ngram_lm=None,
    lm_alpha: float = 0.0,
    lm_gamma: float = 0.75,
    lm_beta: float = 0.0,
) -> List[Tuple[str, float]]:
    """
    CTC prefix beam search strictly constrained to `allowed_ids` (must include 0 = blank),
    with optional 5-gram LM shallow fusion for contiguous Tangut character transitions.

    Re-normalizes per-frame probability mass over allowed tokens in the top-K frame
    predictions so out-of-script tokens (e.g., Chinese/Tangut chars in an IAST/IPA cell)
    can never be emitted.

    Returns Top-K `(text, posterior_prob)` sorted descending by probability.
    """
    if idx.ndim == 3:
        idx, prob = idx[0], prob[0]
    T = len(idx)
    if T == 0:
        return []

    use_lm = ngram_lm is not None and lm_alpha > 0.0
    lm_order_ctx = max(1, int(getattr(ngram_lm, "order", 5)) - 1) if use_lm else 0
    tg_flags = [_is_tangut_cp(c) for c in charset] if use_lm else []
    beams: Dict[Tuple[int, ...], Tuple[float, float]] = {(): (0.0, -math.inf)}

    for t in range(T):
        raw_pairs: List[Tuple[int, float]] = []
        for k, p in zip(idx[t].tolist(), prob[t].tolist()):
            if k in allowed_ids and p >= min_frame_prob:
                raw_pairs.append((int(k), float(p)))

        if not raw_pairs:
            raw_pairs = [(0, 1.0)]

        mass = sum(p for _, p in raw_pairs)
        norm_lp: Dict[int, float] = {}
        for k, p in raw_pairs:
            norm_lp[k] = math.log(max(p / max(mass, 1e-12), 1e-12))

        lp_blank = norm_lp.get(0, math.log(1e-6))
        cands = [(k, lp) for k, lp in norm_lp.items() if k != 0]

        next_beams: Dict[Tuple[int, ...], List[float]] = defaultdict(lambda: [-math.inf, -math.inf])
        for pre, (pb, pnb) in beams.items():
            ptot = _lse(pb, pnb)
            nb_same = next_beams[pre]
            nb_same[0] = _lse(nb_same[0], ptot + lp_blank)
            if pre and pre[-1] in norm_lp:
                nb_same[1] = _lse(nb_same[1], pnb + norm_lp[pre[-1]])

            # Precompute trailing contiguous Tangut context once per beam prefix
            tg_ctx = ""
            if use_lm and pre:
                ctx_chars: List[str] = []
                for prev_k in reversed(pre):
                    if prev_k < len(tg_flags) and tg_flags[prev_k]:
                        ctx_chars.append(charset[prev_k])
                        if len(ctx_chars) >= lm_order_ctx:
                            break
                    else:
                        break
                if ctx_chars:
                    tg_ctx = "".join(reversed(ctx_chars))

            for k, lp_k in cands:
                lm_add = 0.0
                if use_lm and tg_ctx and k < len(tg_flags) and tg_flags[k]:
                    ch = charset[k]
                    lm_add = lm_alpha * (ngram_lm.logp(tg_ctx, ch) - lm_gamma * ngram_lm.logp("", ch)) + lm_beta
                new_pre = pre + (k,)
                nb_new = next_beams[new_pre]
                if pre and k == pre[-1]:
                    nb_new[1] = _lse(nb_new[1], pb + lp_k + lm_add)
                else:
                    nb_new[1] = _lse(nb_new[1], ptot + lp_k + lm_add)

        ranked = sorted(
            next_beams.items(),
            key=lambda kv: _lse(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_size]
        beams = {k: (v[0], v[1]) for k, v in ranked}

    str_scores: Dict[str, float] = {}
    for seq, (pb, pnb) in beams.items():
        s = "".join(charset[k] for k in seq).strip()
        sc = _lse(pb, pnb)
        if s in str_scores:
            str_scores[s] = _lse(str_scores[s], sc)
        else:
            str_scores[s] = sc

    items = [(s, sc) for s, sc in str_scores.items() if s]
    if not items:
        return []

    items.sort(key=lambda x: -x[1])
    items = items[:top_k]
    max_sc = items[0][1]
    exps = [math.exp(sc - max_sc) for _, sc in items]
    z = sum(exps) + 1e-12
    return [(s, e / z) for (s, _), e in zip(items, exps)]


def fuse_candidate_lists(
    local_cands: Optional[List[Tuple[str, float]]],
    seq_cands: Optional[List[Tuple[str, float]]],
    *,
    local_weight: float = 0.55,
    seq_weight: float = 0.45,
    top_k: int = 8,
    norm_fn=None,
) -> List[Tuple[str, float]]:
    """
    Fuse a local visual classifier's Top-K candidates with `Vyutpatti-Line-v3` sequence Top-K.

    Automatically shifts weight toward the neural sequence OCR when the local visual
    classifier is uncertain (e.g., unseen book font or out-of-vocabulary syllable).
    """
    if not local_cands and not seq_cands:
        return []
    if not seq_cands:
        return list(local_cands[:top_k]) if local_cands else []
    if not local_cands:
        return list(seq_cands[:top_k])

    local_top = float(local_cands[0][1])
    seq_top = float(seq_cands[0][1])

    w_loc = local_weight
    w_seq = seq_weight
    if local_top < 0.45 and seq_top >= 0.55:
        w_loc, w_seq = 0.25, 0.75
    elif local_top >= 0.80 and seq_top < 0.45:
        w_loc, w_seq = 0.78, 0.22

    scores: Dict[str, float] = defaultdict(float)
    seq_norms: Dict[str, float] = {}
    if norm_fn is not None:
        for s, p in seq_cands:
            ns = norm_fn(s)
            if ns:
                seq_norms[ns] = max(seq_norms.get(ns, 0.0), float(p))

    for s, p in local_cands:
        bonus = 0.0
        if norm_fn is not None:
            ns = norm_fn(s)
            if ns and ns in seq_norms:
                bonus = 0.15 * seq_norms[ns]
        scores[s] += w_loc * float(p) + bonus

    for s, p in seq_cands:
        scores[s] += w_seq * float(p)

    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    tot = sum(v for _, v in ranked) + 1e-12
    return [(s, v / tot) for s, v in ranked]
