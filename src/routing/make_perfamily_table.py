"""Per-family LOFO table (paper Table 2) + per-expert Table-1 rows, DFDM->CDF alias.

Under the corrected family grouping (DFDM aliased into CDF -> 12 held-out units),
compute per-family pooled video AUC for each raw expert and for the inverse-Brier
(invb) OOF combiner under leave-one-family-out folds, mean over seeds (FSFM single
frozen seed), and emit:
  - perfamily.json      -- every cell (per-seed values + mean/std), plus the
                           per-expert family-macro / pooled-micro AUC that feed
                           Table 1's expert rows (traceability).
  - perfamily_body.tex  -- the tabular body (header + 4 expert rows + invb row,
                           best expert per column in bold) pasted verbatim into
                           sections/tables/results_perfamily.tex.

Reuses run_operating_points machinery (family_of / family_folds / combiners_oof /
group_macro) so metric conventions match the operating-points artifact EXACTLY:
per-family video AUC pooled within family, macro = equal-weight mean over
two-class families. CPU-only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from routing.io_join import load_expert_scores, join_experts_n
from routing.run_operating_points import (
    CANON, FROZEN, VARIANT, combiners_oof, family_folds, family_of)

# Display names for the singleton dataset columns (paper column headers).
DISPLAY = {"DFD-C23": "DFD", "FFIW10K": "FFIW", "KoDF-BM": "KoDF"}
# Grouped (multi-dataset) families lead the column order, as in the paper.
GROUPED_FIRST = ["CDF", "DFDC", "DS", "FFpp"]
# Paper row order and LaTeX labels for the four experts.
ROW_ORDER = ["dinov3", "vjepa", "freq", "fsfm"]
ROW_TEX = {"dinov3": r"\textbf{DINOv3}", "vjepa": r"\textbf{V-JEPA\,2.1}",
           "freq": r"\textbf{FREQ-DCT}", "fsfm": r"\textbf{FSFM}"}
INVB_TEX = r"\invb{} (recipe)"


_REPO = Path(__file__).resolve().parents[2]

def family_order(families) -> list[str]:
    """Grouped families first (paper order), then singletons sorted by display name."""
    fams = list(dict.fromkeys(families))
    head = [f for f in GROUPED_FIRST if f in fams]
    tail = sorted((f for f in fams if f not in GROUPED_FIRST),
                  key=lambda f: DISPLAY.get(f, f))
    return head + tail


def per_family_auc(y, s, fam) -> dict[str, float | None]:
    """Pooled video AUC within each family; None for single-class families.
    Mirrors run_operating_points.group_macro cell-by-cell (macro = mean of these)."""
    y = np.asarray(y); s = np.asarray(s, float); fam = np.asarray(fam)
    out = {}
    for g in pd.unique(fam):
        m = fam == g
        out[str(g)] = (float(roc_auc_score(y[m], s[m]))
                       if len(np.unique(y[m])) > 1 else None)
    return out


def macro_of(cells: dict[str, float | None]) -> float:
    vals = [v for v in cells.values() if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def seed_table(df: pd.DataFrame, seed: int) -> dict:
    """One seed's per-family AUC cells for each raw expert and for the invb OOF
    combiner under leave-one-FAMILY-out folds (the honest protocol)."""
    fam = df["dataset"].map(family_of).to_numpy()
    y = df["label"].astype(int).to_numpy()
    pred_cols = [f"p_{n}" for n in CANON]
    rows = {n: per_family_auc(y, df[f"p_{n}"].to_numpy(float), fam) for n in CANON}
    Z, _, _ = combiners_oof(df, pred_cols, family_folds(df), seed)
    rows["invb"] = per_family_auc(y, Z["invb"], fam)
    micro = {n: float(roc_auc_score(y, df[f"p_{n}"].to_numpy(float))) for n in CANON}
    micro["invb"] = float(roc_auc_score(y, Z["invb"]))
    return {"cells": rows, "micro": micro}


def _agg(vals: list[float]) -> dict:
    a = np.asarray([v for v in vals if v is not None], float)
    if not len(a):
        return {"mean": None, "std": None, "values": []}
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "values": [float(v) for v in a]}


def aggregate(per_seed: list[dict]) -> dict:
    """Mean over seeds for every (row, family) cell, plus macro and micro per row."""
    rows = list(per_seed[0]["cells"])
    fams = family_order(per_seed[0]["cells"][rows[0]])
    out = {"families": fams, "rows": {}}
    for r in rows:
        cells = {f: _agg([t["cells"][r].get(f) for t in per_seed]) for f in fams}
        out["rows"][r] = {
            "cells": cells,
            "macro": _agg([macro_of(t["cells"][r]) for t in per_seed]),
            "micro": _agg([t["micro"][r] for t in per_seed]),
        }
    return out


def render_body(agg: dict) -> str:
    """LaTeX tabular body (toprule..bottomrule) in the paper's Table 2 format.
    Best EXPERT per column (families + Macro) in bold; invb row never bolded."""
    fams = agg["families"]
    heads = [DISPLAY.get(f, f) for f in fams]

    def cell_mean(row, f):
        return agg["rows"][row]["cells"][f]["mean"]

    def fmt(v, bold):
        if v is None:
            return "--"
        s = f"{v:.3f}"
        return rf"$\mathbf{{{s}}}$" if bold else f"${s}$"

    best = {}
    for f in fams:
        vals = {r: cell_mean(r, f) for r in ROW_ORDER if cell_mean(r, f) is not None}
        best[f] = max(vals, key=vals.get) if vals else None
    macro_vals = {r: agg["rows"][r]["macro"]["mean"] for r in ROW_ORDER}
    best_macro = max(macro_vals, key=macro_vals.get)

    L = [r"\toprule",
         "expert & " + " & ".join(heads) + r" & Macro \\", r"\midrule"]
    for r in ROW_ORDER:
        cells = [fmt(cell_mean(r, f), best[f] == r) for f in fams]
        cells.append(fmt(macro_vals[r], best_macro == r))
        L.append(f"{ROW_TEX[r]:<20} & " + " & ".join(cells) + r" \\")
    L.append(r"\midrule")
    inv = [fmt(cell_mean("invb", f), False) for f in fams]
    inv.append(fmt(agg["rows"]["invb"]["macro"]["mean"], False))
    L.append(f"{INVB_TEX:<20} & " + " & ".join(inv) + r" \\")
    L.append(r"\bottomrule")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root", default=str(_REPO / "results" / "scores"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 1729])
    ap.add_argument("--fsfm-seed", type=int, default=42)
    ap.add_argument("--out", type=Path,
                    default=_REPO / "results" / "analysis" / "perfamily_dfdm_alias")
    a = ap.parse_args(argv)

    per_seed = []
    for seed in a.seeds:
        dirs = {n: Path(a.scores_root) / f"{n}--{VARIANT[n]}_s{a.fsfm_seed if n in FROZEN else seed}"
                for n in CANON}
        df = join_experts_n({n: load_expert_scores(dirs[n]) for n in CANON})
        per_seed.append(seed_table(df, seed))
    agg = aggregate(per_seed)
    agg["seeds"] = list(a.seeds)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "perfamily.json").write_text(json.dumps(agg, indent=2))
    body = render_body(agg)
    (a.out / "perfamily_body.tex").write_text(body)
    print(body)
    # win map + spread, for the caption / prose audit
    fams = agg["families"]
    for r in ROW_ORDER:
        wins = [f for f in fams
                if max((agg["rows"][x]["cells"][f]["mean"] or -1) for x in ROW_ORDER)
                == agg["rows"][r]["cells"][f]["mean"]]
        print(f"# {r}: macro={agg['rows'][r]['macro']['mean']:.4f} "
              f"micro={agg['rows'][r]['micro']['mean']:.4f} wins={wins}")
    print(f"# invb: macro={agg['rows']['invb']['macro']['mean']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
