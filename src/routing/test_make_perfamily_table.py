"""Tests for make_perfamily_table -- the per-family LOFO table (paper Table 2).

Bug-prone NEW logic (combiner OOF itself is already tested via run_operating_points):
  * per-family pooled AUC cells (single-class families -> None, macro skips them),
    with the DFDM->CDF alias pooling DFDM videos INTO the CDF cell;
  * paper column order (grouped families first, singletons by display name, no DFDM);
  * LaTeX body rendering (bold best EXPERT per column incl. Macro, invb never bolded,
    ASCII-only, 3-decimal cells);
  * end-to-end smoke on a tiny synthetic scores tree (exercises family folds + invb).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from routing import make_perfamily_table as pf


def test_per_family_auc_pools_alias_and_skips_single_class():
    # CDFv1 + DFDM-C23 share the CDF family -> ONE pooled cell; KoDF-BM single-class -> None
    df = pd.DataFrame({
        "dataset": ["CDFv1", "CDFv1", "DFDM-C23", "DFDM-C23", "KoDF-BM", "KoDF-BM"],
        "label":   [0, 1, 0, 1, 1, 1],
        "s":       [0.1, 0.9, 0.2, 0.8, 0.5, 0.6],
    })
    fam = df["dataset"].map(pf.family_of)
    assert set(fam) == {"CDF", "KoDF-BM"}          # alias active: no DFDM family
    cells = pf.per_family_auc(df["label"], df["s"], fam)
    assert cells["CDF"] == 1.0                     # pooled over BOTH datasets
    assert cells["KoDF-BM"] is None                # single-class -> skipped
    assert pf.macro_of(cells) == 1.0               # macro ignores the None cell


def test_family_order_grouped_first_then_display_sorted_singletons():
    fams = ["UADFV", "KoDF-BM", "FFpp", "DFD-C23", "CDF", "DS", "DeFo", "DFDC"]
    assert pf.family_order(fams) == \
        ["CDF", "DFDC", "DS", "FFpp", "DFD-C23", "DeFo", "KoDF-BM", "UADFV"]


def _tiny_agg():
    fams = ["CDF", "KoDF-BM"]
    rows = {}
    vals = {"dinov3": (0.9, 0.7), "vjepa": (0.8, 0.8), "freq": (0.5, 0.6), "fsfm": (0.7, 0.75),
            "invb": (0.95, 0.85)}
    for r, (a, b) in vals.items():
        cells = {"CDF": {"mean": a}, "KoDF-BM": {"mean": b}}
        rows[r] = {"cells": cells, "macro": {"mean": (a + b) / 2}, "micro": {"mean": a}}
    return {"families": fams, "rows": rows}


def test_render_body_bolds_best_expert_per_column_not_invb():
    body = pf.render_body(_tiny_agg())
    assert body.isascii()
    lines = body.splitlines()
    assert lines[1] == r"expert & CDF & KoDF & Macro \\"      # display name + Macro col
    dino = next(l for l in lines if "DINOv3" in l)
    vjepa = next(l for l in lines if "V-JEPA" in l)
    invb = next(l for l in lines if "recipe" in l)
    assert r"$\mathbf{0.900}$" in dino                        # best on CDF
    assert r"$\mathbf{0.800}$" in vjepa and r"$\mathbf{0.800}$" in vjepa  # KoDF + Macro
    assert "mathbf" not in invb                               # invb never bolded
    assert "$0.950$" in invb and "$0.850$" in invb
    # every expert row has exactly 1 + n_fams + 1 columns
    assert dino.count("&") == 3


def test_end_to_end_smoke(tmp_path):
    """Synthetic 4-expert tree: alias pools DFDM into CDF; invb OOF under family
    folds produces a full row; outputs written and parseable."""
    rng = np.random.default_rng(0)
    datasets = ["CDFv1", "DFDM-C23", "KoDF-BM", "DeFo"]
    n = 40
    for expert in pf.CANON:
        seed_tag = f"s{42}"
        d = tmp_path / f"{expert}--{pf.VARIANT[expert]}_{seed_tag}"
        for ds in datasets:
            p = d / "per_dataset" / ds
            p.mkdir(parents=True)
            label = np.tile([0, 1], n // 2)
            # noisy enough that calibrated train Brier > 0 (invb weights finite)
            pred = np.clip(0.5 + (label - 0.5) * 0.4 + rng.normal(0, 0.35, n), 0.01, 0.99)
            pd.DataFrame({"video_id": [f"{ds}/v{i}" for i in range(n)],
                          "task": ["FS_X"] * n, "label": label,
                          "prediction": pred, "frame_count": 32}).to_csv(
                p / "videos.csv", index=False)
    out = tmp_path / "out"
    rc = pf.main(["--scores-root", str(tmp_path), "--seeds", "42",
                  "--fsfm-seed", "42", "--out", str(out)])
    assert rc == 0
    agg = json.loads((out / "perfamily.json").read_text())
    assert agg["families"] == ["CDF", "DeFo", "KoDF-BM"]      # DFDM folded into CDF
    for r in [*pf.ROW_ORDER, "invb"]:
        assert set(agg["rows"][r]["cells"]) == {"CDF", "DeFo", "KoDF-BM"}
        assert agg["rows"][r]["macro"]["mean"] is not None
    body = (out / "perfamily_body.tex").read_text()
    assert body.isascii()
    assert "DFDM" not in body                                  # no DFDM column
    assert body.splitlines()[1] == r"expert & CDF & DeFo & KoDF & Macro \\"
