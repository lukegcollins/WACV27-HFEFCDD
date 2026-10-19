"""Tests for run_operating_points -- the AI4MFDD routing study's honest table.

The bug-prone NEW logic (the combiner OOF reuses already-tested router_n machinery):
  * family grouping + leave-one-FAMILY-out folds -- the protocol that exposes LODO's
    sibling-dataset leakage; a wrong grouping silently changes the headline result.
  * the operating-point / calibration metric helpers (rank-based pAUC/TPR, ECE, AURC,
    group-macro that skips single-class groups like FF-ORIGINAL/FF-DF).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from routing import run_operating_points as op


def test_family_of_groups_siblings_and_keeps_singletons():
    assert op.family_of("FF-DF-C23") == "FFpp"
    assert op.family_of("FF-ORIGINAL-C23") == "FFpp"
    assert op.family_of("FF-NT-C23") == "FFpp"
    assert op.family_of("CDFv1") == op.family_of("CDFv3") == "CDF"
    assert op.family_of("DFDC") == op.family_of("DFDCP") == "DFDC"
    assert op.family_of("DSv1") == op.family_of("DSv2") == "DS"
    # singletons map to themselves
    assert op.family_of("KoDF-BM") == "KoDF-BM"
    assert op.family_of("DeFo") == "DeFo"


def test_family_folds_partition_and_hold_siblings_together():
    df = pd.DataFrame({"dataset": ["FF-DF-C23", "FF-NT-C23", "CDFv1", "KoDF-BM"]})
    folds = op.family_folds(df)
    # 3 groups: FFpp (2 rows), CDF (1), KoDF-BM (1)
    assert len(folds) == 3
    te_sets = [set(te.tolist()) for _, te in folds]
    # every row held out exactly once; tr is always the complement
    assert sorted(i for s in te_sets for i in s) == [0, 1, 2, 3]
    for tr, te in folds:
        assert set(tr.tolist()) == set(range(4)) - set(te.tolist())
    # the two FF datasets are held out TOGETHER (no FF sibling leaks into its own train)
    assert {0, 1} in te_sets


def test_group_macro_skips_single_class_groups():
    # group A is perfectly separable (auc 1); group B is single-class -> skipped
    y = np.array([0, 0, 1, 1, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9, 0.5, 0.6])
    groups = np.array(["A", "A", "A", "A", "B", "B"])
    from sklearn.metrics import roc_auc_score
    val = op.group_macro(y, s, groups, lambda yy, ss: roc_auc_score(yy, ss))
    assert abs(val - 1.0) < 1e-9          # only group A counts


def test_tpr_at_fpr_perfect_separator():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert op.tpr_at_fpr(y, s, 0.01) > 0.99


def test_ece_zero_when_calibrated_and_high_when_not():
    y = np.array([0, 0, 1, 1])
    assert op.ece(np.array([0.0, 0.0, 1.0, 1.0]), y) < 1e-9
    assert op.ece(np.array([0.9, 0.9, 0.1, 0.1]), y) > 0.5   # confidently wrong


def test_aurc_lower_when_confidence_tracks_correctness():
    # most-confident sample correct vs most-confident sample wrong
    good = op.aurc(np.array([0.9, 0.1]), np.array([1, 0]))   # confident & correct
    bad = op.aurc(np.array([0.9, 0.1]), np.array([0, 1]))    # confident & wrong
    assert good < bad
    assert op.aurc(np.array([0.9, 0.1]), np.array([1, 1])) == 0.0   # all correct -> 0 risk


def test_robustness_block_micro_is_pooled_and_ci_detects_dominance():
    """Video-weighted companion to the family-macro `rank` block: micro AUC is the
    POOLED roc_auc (no grouping); a strictly-separating combiner beats a reversed
    one with a significant paired CI."""
    from sklearn.metrics import roc_auc_score
    grp = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    stack = np.array([0.1, 0.9, 0.2, 0.8, 0.15, 0.85, 0.05, 0.95])   # separates each family
    mean_ = 1.0 - stack                                              # reversed -> per-family AUC 0
    sc = {"best_single": stack, "mean": mean_, "stack": stack, "invb": stack, "gate": mean_}
    block = op.robustness_block([sc, sc], [y, y], [grp, grp], n_boot=200, ci_seed=0)
    assert block["micro"]["auc"]["stack"]["mean"] == pytest.approx(roc_auc_score(y, stack))
    assert block["micro"]["auc"]["stack"]["std"] == pytest.approx(0.0)
    assert block["ci_auc"]["stack_minus_mean"]["delta"] > 0
    assert block["ci_auc"]["stack_minus_mean"]["significant"] is True
    assert block["ci_auc"]["gate_minus_mean"]["delta"] == pytest.approx(0.0)
    assert block["ci_auc"]["gate_minus_mean"]["significant"] is False
    assert block["aurc"]["stack"]["mean"] is not None


def test_recal_brier_matches_isotonic_recipe_and_does_not_worsen_calibration():
    """`_recal_brier` IS the deployed recipe (Table 1 Brier): recalibrate the combined
    OOF score with the same in-fold isotonic recal used for mean_iso, then Brier. A
    monotone-but-compressed (high-Brier) score is improved by isotonic recalibration."""
    rng = np.random.default_rng(0)
    n = 400
    y = np.array([0] * (n // 2) + [1] * (n // 2))
    # ranked but compressed toward 0.5 -> well-ordered yet badly calibrated (high Brier)
    s = np.where(y == 1, rng.uniform(0.50, 0.60, n), rng.uniform(0.40, 0.50, n))
    recal = op._recal_brier(s, y, seed=0)
    # contract: equals Brier of the isotonic-recalibrated score (the deployed recipe)
    assert recal == pytest.approx(op.brier(op._recal(s, y, 5, 0, "isotonic"), y))
    # isotonic recalibration of a compressed score reduces Brier (does not worsen it)
    assert recal < op.brier(s, y)


def test_calib_block_emits_recal_brier_for_all_combiners_and_mean_matches_iso():
    """The calib block must emit a recalibrated Brier for EVERY combiner (so Table 1's
    best/stack/invB/gate Brier are traceable), and mean's recal Brier must equal the
    pre-existing `mean_iso` Brier (same recipe -> one source of truth, no drift)."""
    rng = np.random.default_rng(1)
    n = 300
    y = rng.integers(0, 2, n)

    def mk(noise):
        return np.clip(np.where(y == 1, 0.6, 0.4) + rng.normal(0, noise, n), 1e-3, 1 - 1e-3)

    Z = {"mean": mk(0.15), "stack": mk(0.10), "invb": mk(0.12), "gate": mk(0.20)}
    C = np.column_stack([mk(0.20), mk(0.25)])
    cb = op.calib_block(Z, C, best_k=0, y=y, seed=0)
    # every combiner has a recalibrated Brier
    assert set(cb["recal_brier"]) == set(op.COMBINERS)
    # mean's recal Brier IS the mean_iso recipe (consistency: no second, divergent source)
    assert cb["recal_brier"]["mean"] == pytest.approx(cb["mean_iso"]["brier"])
    # best_single's recal Brier is the recipe applied to the chosen expert column C[:,best_k]
    assert cb["recal_brier"]["best_single"] == pytest.approx(op._recal_brier(C[:, 0], y, seed=0))
    # pre-existing keys preserved unchanged (additive change only)
    assert set(cb) >= {"mean_raw", "mean_iso", "mean_temp", "gate", "best_single"}


def test_manip_family_array_is_finer_and_two_class():
    # CDFv3-style: one dataset, reals + 3 manipulation types -> 3 two-class families
    df = pd.DataFrame({
        "dataset": ["CDFv3"] * 12,
        "task": ["CR", "YTR", "CR", "YTR", "CR", "YTR",          # 6 reals -> 2 per family
                 "FS_BLEND", "FS_GHOST", "FR_LIA", "FR_DAGAN", "TF_SAD", "TF_ANI"],
        "label": [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1],
    })
    fam = op.manip_family_array(df)
    assert set(fam) == {"CDFv3::FS", "CDFv3::FR", "CDFv3::TF"}     # split by method prefix
    # reals round-robined so EVERY finer family is two-class
    for g in set(fam):
        m = fam == g
        assert (df.label[m] == 0).any() and (df.label[m] == 1).any()
    folds = op.manip_folds(df)
    assert len(folds) == 3
