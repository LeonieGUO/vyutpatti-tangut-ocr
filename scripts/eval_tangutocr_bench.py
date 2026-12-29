#!/usr/bin/env python3
"""
Unified Read-Only Benchmark Harness for `FlagRain/TangutOCR-Bench` (8,675 items across 8 subsets).

Strictly read-only evaluation (zero benchmark data ever enters training or LM corpora).
Computes Tangut character accuracy, Han character accuracy, overall CER, and exact line match
per subset and overall, supporting both `vyutpatti` (baseline or cascade) and optional
side-by-side comparison.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

VERTICAL_SUBSETS = ("gaowang", "jingang", "jinglu", "luo_glossary", "luo_preface", "suijin741", "zzz_wb")
STANDARD_SUBSETS = (*VERTICAL_SUBSETS, "zzz_typeset")


def script_of(ch: str) -> str:
    cp = ord(ch)
    if 0x17000 <= cp <= 0x18DFF:
        return "tg"
    if 0x3400 <= cp <= 0x9FFF or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x323AF:
        return "han"
    return "other"


def score_pair(ref: str, hyp: str) -> Counter:
    """Levenshtein edit-distance scoring matching TangutOCR-Bench full-character accounting."""
    ref = "".join(ref.split())
    hyp = "".join(hyp.split())
    m, n = len(ref), len(hyp)
    d = [list(range(n + 1))]
    for i, a in enumerate(ref, 1):
        prev = d[-1]
        row = [i]
        for j, b in enumerate(hyp, 1):
            cost = 0 if a == b else 1
            v = prev[j] + 1
            v2 = row[-1] + 1
            v3 = prev[j - 1] + cost
            row.append(v if v <= v2 and v <= v3 else (v2 if v2 <= v3 else v3))
        d.append(row)

    i, j = m, n
    c = Counter(rows=1, exact=int(ref == hyp), n=m, errors=d[m][n])
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i -= 1
            j -= 1
            s = script_of(ref[i])
            c[s + "_n"] += 1
            if ref[i] == hyp[j]:
                c[s + "_ok"] += 1
            else:
                c[s + "_sub"] += 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            i -= 1
            s = script_of(ref[i])
            c[s + "_n"] += 1
            c[s + "_del"] += 1
        else:
            j -= 1
            c["ins"] += 1
    return c


def _eval_worker(task: Tuple) -> Dict[str, Dict[str, int]]:
    import pyarrow.parquet as pq

    (
        parquet_paths,
        shard,
        jobs,
        max_per_subset,
        ocr_home,
        cascade,
        use_glyph,
        use_bilm,
        glyph_thresh,
        cursive_boost,
        use_historical,
    ) = task
    cv2.setNumThreads(1)
    # Import inside worker
    repo_src = Path(__file__).resolve().parents[1] / "src"
    if str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    from vyutpatti_tangut_ocr.engine_v3 import VyutpattiOCREngine

    eng = VyutpattiOCREngine(
        ocr_home=Path(ocr_home) if ocr_home else None,
        threads=1,
        load_glyph=use_glyph,
        load_line=True,
        load_bilm=use_bilm,
    )

    stats: Dict[str, Counter] = defaultdict(Counter)
    fields = ["id", "subset", "orientation", "image", "text", "height", "width"]
    for p_str in parquet_paths:
        p = Path(p_str)
        subset = p.parent.name
        vertical = subset in VERTICAL_SUBSETS
        table = pq.read_table(p, columns=fields)
        n_rows = table.num_rows
        if max_per_subset > 0 and n_rows > max_per_subset:
            # Deterministic evenly spaced indices for stratified fast benchmark
            idxs = np.linspace(0, n_rows - 1, max_per_subset, dtype=np.int64)
        else:
            idxs = np.arange(n_rows, dtype=np.int64)
        my_idxs = idxs[shard::jobs]
        if len(my_idxs) == 0:
            continue
        sub_rows = table.take(my_idxs).to_pylist()
        for row in sub_rows:
            g = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
            if g is None:
                continue
            if cascade:
                res = eng.read_line(
                    g,
                    script="auto",
                    vertical=vertical,
                    use_cascade=True,
                    glyph_verify_thresh=glyph_thresh,
                    cursive_boost=cursive_boost,
                    use_bilm=use_bilm,
                    use_historical=use_historical,
                )
            else:
                res = eng.read_line(
                    g,
                    script="auto",
                    vertical=vertical,
                    use_cascade=False,
                    use_historical=use_historical,
                )
            hyp = res.get("text", "")
            stats[subset].update(score_pair(row["text"], hyp))

    return {k: dict(v) for k, v in stats.items()}


def summarize(subset_counts: Dict[str, Counter]) -> Dict:
    out_subsets: Dict[str, Dict] = {}
    vert_tg_accs: List[float] = []
    tot_all = Counter()
    tot_han_ok = 0
    tot_han_n = 0

    for sub in STANDARD_SUBSETS:
        c = subset_counts.get(sub, Counter())
        if not c["rows"]:
            continue
        tot_all.update(c)
        tg_acc = (c["tg_ok"] / c["tg_n"]) if c["tg_n"] else None
        han_acc = (c["han_ok"] / c["han_n"]) if c["han_n"] else None
        cer = (c["errors"] / c["n"]) if c["n"] else 0.0
        exact = c["exact"] / c["rows"]
        if sub in VERTICAL_SUBSETS and tg_acc is not None:
            vert_tg_accs.append(tg_acc)
        tot_han_ok += c["han_ok"]
        tot_han_n += c["han_n"]
        out_subsets[sub] = {
            "rows": int(c["rows"]),
            "chars": int(c["n"]),
            "tg_n": int(c["tg_n"]),
            "tg_acc": round(tg_acc, 4) if tg_acc is not None else None,
            "han_n": int(c["han_n"]),
            "han_acc": round(han_acc, 4) if han_acc is not None else None,
            "cer": round(cer, 4),
            "exact": round(exact, 4),
        }

    overall = {
        "rows": int(tot_all["rows"]),
        "chars": int(tot_all["n"]),
        "vertical_tangut_macro_acc": round(sum(vert_tg_accs) / len(vert_tg_accs), 4) if vert_tg_accs else 0.0,
        "tangut_micro_acc": round(tot_all["tg_ok"] / max(tot_all["tg_n"], 1), 4),
        "han_micro_acc": round(tot_han_ok / max(tot_han_n, 1), 4),
        "overall_cer": round(tot_all["errors"] / max(tot_all["n"], 1), 4),
        "overall_exact": round(tot_all["exact"] / max(tot_all["rows"], 1), 4),
    }
    return {"overall": overall, "subsets": out_subsets}


def check_promotion_gate(
    current: Dict,
    baseline: Dict,
    *,
    max_drop: float = 0.003,
) -> Dict:
    """
    Verify that no subset's Tangut or Han accuracy drops more than `max_drop`
    (default 0.3 percentage points) and overall CER does not regress.
    """
    cur_subs = current.get("subsets", {})
    base_subs = baseline.get("subsets", {})
    failures: List[str] = []

    for sub in STANDARD_SUBSETS:
        cs = cur_subs.get(sub)
        bs = base_subs.get(sub)
        if not cs or not bs:
            continue
        for key, n_key in (("tg_acc", "tg_n"), ("han_acc", "han_n")):
            cv, bv = cs.get(key), bs.get(key)
            n_chars = int(cs.get(n_key) or 0)
            # Allow a 1-character statistical floor on tiny subsets (e.g. luo_preface with 248 chars)
            eff_drop = max(max_drop, (1.0 / n_chars) + 1e-4) if 0 < n_chars < 500 else max_drop
            if cv is not None and bv is not None and (bv - cv) > eff_drop:
                failures.append(f"{sub}.{key} regressed: {bv*100:.2f}% -> {cv*100:.2f}% (drop {(bv-cv)*100:.2f} pts)")

    cur_cer = current.get("overall", {}).get("overall_cer")
    base_cer = baseline.get("overall", {}).get("overall_cer")
    if cur_cer is not None and base_cer is not None and (cur_cer - base_cer) > max_drop:
        failures.append(f"overall_cer regressed: {base_cer*100:.2f}% -> {cur_cer*100:.2f}%")

    return {"passed": len(failures) == 0, "max_drop": max_drop, "failures": failures}


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate Vyutpatti-Tangut-OCR on FlagRain/TangutOCR-Bench (read-only)")
    ap.add_argument(
        "--bench-dir",
        type=Path,
        default=Path.home() / ".vyutpatti-ocr" / "benchmarks" / "TangutOCR-Bench" / "data",
    )
    ap.add_argument("--ocr-home", type=Path, default=None)
    ap.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--max-per-subset", type=int, default=0, help="0 = full 8,675 items (default); >0 = stratified fast eval")
    ap.add_argument("--cascade", action="store_true", help="Enable 3-stage cascade (Line + Glyph + BiLM)")
    ap.add_argument("--no-glyph", action="store_true")
    ap.add_argument("--no-bilm", action="store_true")
    ap.add_argument("--no-historical", action="store_true")
    ap.add_argument("--glyph-thresh", type=float, default=0.94)
    ap.add_argument("--cursive-boost", type=float, default=0.0)
    ap.add_argument("--gate-baseline", type=Path, default=None, help="Optional baseline JSON to enforce promotion gate")
    ap.add_argument("--max-drop", type=float, default=0.003, help="Max allowed per-subset accuracy drop for gate (default: 0.003)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    parquet_paths = []
    for sub in STANDARD_SUBSETS:
        p = args.bench_dir / sub / "test-00000-of-00001.parquet"
        if p.exists():
            parquet_paths.append(str(p))
    if not parquet_paths:
        sys.exit(f"No TangutOCR-Bench parquet files found under {args.bench_dir}")

    t0 = time.perf_counter()
    tasks = [
        (
            parquet_paths,
            sh,
            args.jobs,
            args.max_per_subset,
            str(args.ocr_home) if args.ocr_home else None,
            args.cascade,
            not args.no_glyph,
            not args.no_bilm,
            args.glyph_thresh,
            args.cursive_boost,
            not args.no_historical,
        )
        for sh in range(args.jobs)
    ]

    merged: Dict[str, Counter] = defaultdict(Counter)
    if args.jobs <= 1:
        for t in tasks:
            res = _eval_worker(t)
            for k, v in res.items():
                merged[k].update(v)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as ex:
            for res in ex.map(_eval_worker, tasks):
                for k, v in res.items():
                    merged[k].update(v)

    summary = summarize(merged)
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    summary["config"] = {
        "max_per_subset": args.max_per_subset,
        "cascade": args.cascade,
        "use_glyph": not args.no_glyph,
        "use_bilm": not args.no_bilm,
        "use_historical": not args.no_historical,
        "glyph_thresh": args.glyph_thresh,
    }

    if args.gate_baseline and args.gate_baseline.exists():
        base_obj = json.loads(args.gate_baseline.read_text(encoding="utf-8"))
        # Support either flat summary JSON or nested {"full_8675_cascade": ...}
        if "subsets" not in base_obj:
            for k in ("full_8675_cascade", "vy", "stratified_576_cascade_v4_6"):
                if isinstance(base_obj.get(k), dict) and "subsets" in base_obj[k]:
                    base_obj = base_obj[k]
                    break
        gate = check_promotion_gate(summary, base_obj, max_drop=args.max_drop)
        summary["promotion_gate"] = gate

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if summary.get("promotion_gate") and not summary["promotion_gate"]["passed"]:
        sys.exit(f"Promotion gate FAILED: {summary['promotion_gate']['failures']}")


if __name__ == "__main__":
    main()
