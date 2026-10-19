"""Tests for run_tail_family_robustness -- tail claims under alternative family maps.

Bug-prone NEW logic (metrics/combiners reuse already-tested run_tail_robustness /
run_operating_points code):
  * the grouping table itself: unit counts on the real WACV dataset names
    (paper=12 with the DFDM->CDF alias; dfdm_singleton restores the original 13;
    merge_defo_ffpp=11; split_dfdc_ds=14) and that the two shared variants are
    byte-identical to run_family_robustness's;
  * analyze(): per-grouping LOFO tail block (structure, n_units sensitivity to the map);
  * the baseline-reproduction guard against the committed tail artifact;
  * the report renderer (verdicts, LaTeX rows, repro command).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from routing import run_family_robustness as fr
from routing import run_tail_family_robustness as tfr
from routing.run_operating_points import FAMILY

# the 22 dataset names present in the WACV retrain score archive
WACV_DATASETS = [
    "CDFv1", "CDFv2", "CDFv3", "DFD-C23", "DFDC", "DFDCP", "DFDM-C23", "DSv1",
    "DSv2", "DeFo", "FAVC", "FF-DF-C23", "FF-F2F-C23", "FF-FS-C23", "FF-FSH-C23",
    "FF-NT-C23", "FF-ORIGINAL-C23", "FFIW10K", "IDFv1", "KoDF-BM", "PGF", "UADFV",
]


def _units(overrides) -> int:
    fam = {**FAMILY, **overrides}
    return len({fr.family_of(d, fam) for d in WACV_DATASETS})


def test_grouping_unit_counts_on_real_dataset_names():
    assert _units(tfr.GROUPINGS["paper"]) == 12            # corrected: DFDM->CDF
    assert _units(tfr.GROUPINGS["dfdm_singleton"]) == 13   # original submission map
    assert _units(tfr.GROUPINGS["merge_defo_ffpp"]) == 11  # coarser
    assert _units(tfr.GROUPINGS["split_dfdc_ds"]) == 14    # finer


def test_shared_variants_match_run_family_robustness_exactly():
    assert tfr.GROUPINGS["merge_defo_ffpp"] == fr.GROUPINGS["merge_defo_ffpp"]
    assert tfr.GROUPINGS["split_dfdc_ds"] == fr.GROUPINGS["split_dfdc_ds"]


def test_dfdm_singleton_restores_original_family_and_label():
    fam = {**FAMILY, **tfr.GROUPINGS["dfdm_singleton"]}
    # the family LABEL must be the dataset's own name (as in the pre-alias map), so
    # the cluster-bootstrap family set -- sorted labels -- matches the committed run
    assert fr.family_of("DFDM-C23", fam) == "DFDM-C23"
    assert fr.family_of("DFDM-C23", {**FAMILY, **tfr.GROUPINGS["paper"]}) == "CDF"
    # the check grouping is the one the committed tail artifacts used (13 units)
    assert tfr.CHECK_GROUPING == "dfdm_singleton"


# --------------------------------------------------------------------- analyze()
def _toy_df(seed=0, n_per=120):
    """4 toy datasets x n_per videos, 3 experts: a/b informative, c complementary."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in ("D1", "D2", "D3", "D4"):
        y = (np.arange(n_per) % 2).astype(int)
        base = np.where(y == 1, 0.75, 0.25)
        hard = rng.random(n_per) < 0.2         # a shared blind spot for a & b
        flip = np.where(y == 1, 0.2, 0.8)
        pa = np.clip(np.where(hard, flip, base) + rng.normal(0, 0.05, n_per), 0.01, 0.99)
        pb = np.clip(np.where(hard, flip, base) + rng.normal(0, 0.05, n_per), 0.01, 0.99)
        pc = np.clip(np.where(hard, base, flip) + rng.normal(0, 0.05, n_per), 0.01, 0.99)
        rows.append(pd.DataFrame({"dataset": d, "label": y, "p_a": pa, "p_b": pb, "p_c": pc}))
    return pd.concat(rows, ignore_index=True)


@pytest.fixture(scope="module")
def toy_results():
    df = _toy_df()
    kw = dict(seeds=[0], n_boot=50, ci_seed=0, experts=["a", "b", "c"])
    four = tfr.analyze([df], {}, **kw)                      # 4 singleton units
    three = tfr.analyze([df], {"D4": "D3"}, **kw)           # D3+D4 merged -> 3 units
    return four, three


def test_analyze_reports_units_of_the_supplied_map(toy_results):
    four, three = toy_results
    assert four["n_units"] == 4 and three["n_units"] == 3
    assert four["n_families"] == 4 and three["n_families"] == 3


def test_analyze_block_structure(toy_results):
    four, _ = toy_results
    assert set(four["allwrong_curve"]) == {"K1", "K2", "K3"}
    assert set(four["diversity_law"]) == {"K1_minus_K2", "K1_minus_K3", "K2_minus_K3"}
    assert set(four["fusion_robustness"]) == {"worst_family_auc", "aurc_lower", "tpr_at_1pct"}
    for v in {**four["diversity_law"], **four["fusion_robustness"]}.values():
        assert {"delta", "lo", "hi", "significant"} <= set(v)
    assert sorted(four["expert_order"]) == ["a", "b", "c"]
    assert four["n_videos"] == 480


def test_analyze_diversity_law_on_complementary_toy(toy_results):
    # a & b share a 20% blind spot; c is right exactly there -> all-wrong falls at K3
    four, _ = toy_results
    c = four["allwrong_curve"]
    assert c["K3"] < c["K2"] <= c["K1"]


# ------------------------------------------------------------------ baseline guard
def _fake_result():
    ci = {"delta": 0.05, "lo": 0.03, "hi": 0.07, "significant": True}
    return {
        "expert_order": ["a", "b"],
        "allwrong_curve": {"K1": 0.15, "K2": 0.07},
        "diversity_law": {"K1_minus_K2": dict(ci)},
        "fusion_robustness": {"worst_family_auc": dict(ci),
                              "aurc_lower": dict(ci),
                              "tpr_at_1pct": dict(ci)},
    }


def test_check_tail_baseline_passes_on_match_and_aborts_on_drift(tmp_path):
    ref = tmp_path / "tail_robustness.json"
    ref.write_text(json.dumps({"by_protocol": {"lofo": _fake_result()}}))
    tfr._check_tail_baseline(_fake_result(), ref)           # must not raise

    off = _fake_result()
    off["allwrong_curve"]["K2"] += 0.01                     # 1pp drift on the curve
    with pytest.raises(SystemExit):
        tfr._check_tail_baseline(off, ref)

    off2 = _fake_result()
    off2["fusion_robustness"]["tpr_at_1pct"]["delta"] -= 0.01
    with pytest.raises(SystemExit):
        tfr._check_tail_baseline(off2, ref)

    off3 = _fake_result()
    off3["diversity_law"]["K1_minus_K2"]["significant"] = False   # verdict flip
    with pytest.raises(SystemExit):
        tfr._check_tail_baseline(off3, ref)


# ------------------------------------------------------------------------ report
def _fake_out():
    g = _fake_result()
    g["n_units"] = 12
    ns = {"delta": 0.001, "lo": -0.02, "hi": 0.03, "significant": False}
    g2 = json.loads(json.dumps(g))
    g2["n_units"] = 13
    g2["fusion_robustness"]["tpr_at_1pct"] = ns             # one n.s. cell
    return {"seeds": [42, 137, 1729], "fsfm_seed": 42, "n_boot": 2000, "ci_seed": 0,
            "experts": ["a", "b"], "overrides": {"paper": {}, "dfdm_singleton": {"X": "X"}},
            "check": {"grouping": "dfdm_singleton", "passed": True},
            "groupings": {"paper": g, "dfdm_singleton": g2}}


def test_verdicts_flag_the_nonsurviving_metric():
    v = tfr._metric_verdicts(_fake_out())
    assert "SURVIVES" in v["allwrong_curve"]
    assert "SURVIVES" in v["worst_family_auc"]
    assert "SURVIVES" in v["aurc_lower"]
    assert "dfdm_singleton" in v["tpr_at_1pct"] and "SURVIVES" not in v["tpr_at_1pct"]


def test_render_md_has_table_verdicts_latex_and_repro():
    md = tfr._render_md(_fake_out())
    assert "| paper | 12 |" in md
    assert "dfdm_singleton" in md
    assert "^{*}" in md and "\\\\" in md                    # LaTeX-ready rows
    assert "python -m tools.routing.run_tail_family_robustness" in md
    for metric in ("worst_family_auc", "aurc_lower", "tpr_at_1pct"):
        assert metric in md
