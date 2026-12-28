#!/usr/bin/env python3
"""
Vyutpatti-Tangut-OCR v4.0 — Active-Learning Data Flywheel & Dual-Engine Disagreement Mining
(`feedback_flywheel.py`).

Powers continuous, zero-leakage self-improvement from everyday philological proofreading:
  1. `record_verified_line`: Stores deduplicated `(grayscale PNG crop, gold_text, draft_text,
     domain, orientation)` records with strict separation between `public/` (open-domain/public
     scans eligible for public checkpoint training) and `private/` (local-only private materials).
  2. `mine_dual_engine_disagreements`: Compares Vyutpatti-OCR vs a second reference engine
     to separate high-confidence consensus pseudo-labels from high-value human-review disagreements.
  3. `export_leak_filtered_manifest`: Exports clean JSONL training manifests with automatic
     5-gram anti-leakage filtering against held-out benchmarks (e.g. `TangutOCR-Bench`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

_TG_OR_HAN_RE = re.compile(r"[\U00017000-\U000187ff\U00018d00-\U00018d7f\u3400-\u9fff]+")

# Canonical work-level tags corresponding to FlagRain/TangutOCR-Bench source texts.
# Excluding by whole work prevents indirect leakage across editions of the same classic.
DEFAULT_BENCHMARK_WORK_TAGS = (
    "suijin",
    "suijin741",
    "gaowang",
    "jingang",
    "jinglu",
    "zhangzhongzhu",
    "zzz",
    "luo_glossary",
    "luo_preface",
)


def edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            tmp = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = tmp
    return dp[n]


def record_verified_line(
    gray: np.ndarray,
    gold_text: str,
    *,
    feedback_root: Path,
    vertical: bool = True,
    domain: str = "woodblock",
    draft_text: str = "",
    privacy_scope: str = "private",
    source_tag: str = "",
    work_tag: str = "",
) -> Dict:
    """
    Save a human-verified OCR line/column pair into the deduplicated Active Learning store.
    `privacy_scope` MUST be `"public"` (open-domain/public scans) or `"private"` (local-only).
    """
    if privacy_scope not in ("public", "private"):
        raise ValueError("privacy_scope must be 'public' or 'private'")
    gold_clean = gold_text.strip()
    scope_dir = feedback_root / privacy_scope
    img_dir = scope_dir / "crops"
    img_dir.mkdir(parents=True, exist_ok=True)

    ok, enc = cv2.imencode(".png", gray)
    if not ok:
        raise RuntimeError("Failed to PNG-encode grayscale line crop")
    img_bytes = enc.tobytes()
    digest = hashlib.sha256(img_bytes).hexdigest()[:16]
    rel_img = f"crops/{domain}_{digest}.png"
    out_png = scope_dir / rel_img
    if not out_png.exists():
        out_png.write_bytes(img_bytes)

    ed = edit_distance("".join(gold_clean.split()), "".join(draft_text.split())) if draft_text else 0
    rec = {
        "id": digest,
        "image": rel_img,
        "gold_text": gold_clean,
        "draft_text": draft_text.strip(),
        "edit_distance": int(ed),
        "vertical": bool(vertical),
        "domain": domain,
        "privacy_scope": privacy_scope,
        "source_tag": source_tag,
        "work_tag": work_tag,
        "height": int(gray.shape[0]),
        "width": int(gray.shape[1]),
        "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    manifest_path = scope_dir / "manifest.jsonl"
    with manifest_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def mine_dual_engine_disagreements(
    vyutpatti_texts: Sequence[str],
    reference_texts: Sequence[str],
    *,
    vyutpatti_scores: Optional[Sequence[float]] = None,
    consensus_min_score: float = 0.88,
) -> Dict[str, List[Dict]]:
    """
    Compare two OCR engines over the same lines and partition into:
      - `consensus`: identical non-empty predictions with high confidence (pseudo-label candidates)
      - `disagreements`: differing predictions sorted by edit distance descending (human review queue)
    """
    consensus: List[Dict] = []
    disagreements: List[Dict] = []
    for idx, (v_txt, r_txt) in enumerate(zip(vyutpatti_texts, reference_texts)):
        v_s = "".join((v_txt or "").split())
        r_s = "".join((r_txt or "").split())
        sc = float(vyutpatti_scores[idx]) if vyutpatti_scores and idx < len(vyutpatti_scores) else 1.0
        if v_s and v_s == r_s:
            if sc >= consensus_min_score:
                consensus.append({"index": idx, "text": v_s, "score": round(sc, 4)})
        elif v_s or r_s:
            ed = edit_distance(v_s, r_s)
            disagreements.append(
                {
                    "index": idx,
                    "vyutpatti": v_s,
                    "reference": r_s,
                    "edit_distance": ed,
                    "score": round(sc, 4),
                }
            )
    disagreements.sort(key=lambda d: (-d["edit_distance"], d["score"]))
    return {"consensus": consensus, "disagreements": disagreements}


def build_leak_blocklist(blocked_texts: Iterable[str]) -> Tuple[set, set]:
    """Build 5-gram and exact-span anti-leakage sets from held-out benchmark transcriptions."""
    b5, bexact = set(), set()
    for t in blocked_texts:
        for sp in _TG_OR_HAN_RE.findall(str(t)):
            if len(sp) >= 3:
                bexact.add(sp)
            for i in range(len(sp) - 4):
                b5.add(sp[i : i + 5])
    return b5, bexact


def _matches_blocked_work(rec: Dict, blocked_tags: Sequence[str]) -> bool:
    if not blocked_tags:
        return False
    hay = " ".join(
        str(rec.get(k, "") or "") for k in ("work_tag", "source_tag", "domain", "image")
    ).lower()
    return any(tag.lower() in hay for tag in blocked_tags if tag)


def export_leak_filtered_manifest(
    feedback_root: Path,
    out_jsonl: Path,
    *,
    include_private: bool = False,
    blocked_texts: Iterable[str] = (),
    blocked_work_tags: Sequence[str] = DEFAULT_BENCHMARK_WORK_TAGS,
) -> Dict[str, int]:
    """
    Deduplicate feedback records (latest record wins per image ID), enforce privacy scope,
    strip both whole-work matches (`blocked_work_tags`) and 5-gram text overlap with held-out
    benchmarks, and export a clean training manifest.
    """
    b5, bexact = build_leak_blocklist(blocked_texts)
    scopes = ["public", "private"] if include_private else ["public"]
    latest_by_id: Dict[str, Dict] = {}

    for sc in scopes:
        mf = feedback_root / sc / "manifest.jsonl"
        if not mf.exists():
            continue
        for line in mf.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                rec["abs_image"] = str((feedback_root / sc / rec["image"]).resolve())
                latest_by_id[rec["id"]] = rec
            except Exception:
                continue

    kept = []
    skipped_leaked = 0
    skipped_work = 0
    for rec in latest_by_id.values():
        if _matches_blocked_work(rec, blocked_work_tags):
            skipped_work += 1
            continue
        txt = rec.get("gold_text", "")
        leaked = False
        for sp in _TG_OR_HAN_RE.findall(txt):
            if sp in bexact or any(sp[i : i + 5] in b5 for i in range(len(sp) - 4)):
                leaked = True
                break
        if leaked:
            skipped_leaked += 1
            continue
        kept.append(rec)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in kept) + ("\n" if kept else ""), encoding="utf-8")
    return {
        "exported": len(kept),
        "skipped_leaked": skipped_leaked,
        "skipped_work": skipped_work,
        "scopes": len(scopes),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Vyutpatti-Tangut-OCR Active-Learning Data Flywheel CLI")
    ap.add_argument("--feedback-root", type=Path, default=Path.home() / ".vyutpatti-ocr" / "feedback")
    ap.add_argument("--export", type=Path, default=None, help="Export deduplicated leak-filtered training JSONL")
    ap.add_argument("--include-private", action="store_true", help="Include local-only private scope (NEVER for public HF upload)")
    args = ap.parse_args()

    if args.export:
        stats = export_leak_filtered_manifest(args.feedback_root, args.export, include_private=args.include_private)
        print(json.dumps(stats, indent=2))
    else:
        for sc in ("public", "private"):
            mf = args.feedback_root / sc / "manifest.jsonl"
            n = len(mf.read_text(encoding="utf-8").splitlines()) if mf.exists() else 0
            print(f"Scope [{sc}]: {n} records ({mf})")


if __name__ == "__main__":
    main()
