"""Tests for the corrected Tier-1 soft-vs-hard oracle theorem.

Routing family: z_i = convex combination of the ACTUAL expert scores, so the
achievable z_i lies in [min_k c_k_i, max_k c_k_i] (the convex hull). The G1 fix:
z_i is NOT free in [0,1] (that would be a label-reading perfect classifier).

Claim A (AUC): the AUC-optimal within-hull oracle is the HARD corner assignment
(positives -> max expert, negatives -> min expert); no soft assignment beats it.
Identity: that corner assignment equals the existing BCE-argmin per-video oracle.
Claim B (realizability): soft helps only the label-blind realized gate; the
winner-predictability curve interpolates random-route -> hard-oracle as q: .5->1.
"""
import numpy as np
import pytest

from routing.oracle import oracle_labels_n, routed_scores_n
from routing.tier0_stats import macro_auc
from routing.oracle import baseline_table_n
import pandas as pd

from routing.tier1_oracle_theorem import (
    corner_oracle_scores,
    verify_auc_soft_equals_hard,
    coordinate_ascent_auc,
    winner_predictability_curve,
    brier,
)


def _toy(n_ds=4, per=40, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_ds):
        for _ in range(per):
            y = int(rng.integers(0, 2))
            # two experts, noisily informative
            cv = np.clip((0.6 if y else 0.4) + rng.normal(0, 0.25), 0, 1)
            cd = np.clip((0.65 if y else 0.35) + rng.normal(0, 0.25), 0, 1)
            rows.append((f"ds{d}", y, cv, cd))
    df = pd.DataFrame(rows, columns=["dataset", "label", "p_vjepa", "p_dinov3"])
    return df


# --------------------------- corner = hard, = BCE oracle --------------------------- #
def test_corner_picks_max_for_positive_min_for_negative():
    preds = [np.array([0.2, 0.9]), np.array([0.7, 0.1])]
    y = np.array([1, 0])
    z = corner_oracle_scores(preds, y)
    assert z[0] == pytest.approx(0.7)   # positive -> max(0.2,0.7)
    assert z[1] == pytest.approx(0.1)   # negative -> min(0.9,0.1)


def test_corner_oracle_equals_bce_argmin_oracle_2expert():
    df = _toy(seed=1)
    preds = [df["p_vjepa"].to_numpy(), df["p_dinov3"].to_numpy()]
    y = df["label"].to_numpy()
    z_corner = corner_oracle_scores(preds, y)
    z_bce = routed_scores_n(preds, oracle_labels_n(preds, y))
    np.testing.assert_allclose(z_corner, z_bce)


def test_corner_oracle_macro_auc_matches_baseline_table_oracle_pervideo():
    df = _toy(n_ds=5, per=60, seed=2)
    preds = [df["p_vjepa"].to_numpy(), df["p_dinov3"].to_numpy()]
    y = df["label"].to_numpy(); ds = df["dataset"].to_numpy()
    bt = baseline_table_n(df, ["p_vjepa", "p_dinov3"], ["vjepa", "dinov3"], seed=0)
    assert macro_auc(corner_oracle_scores(preds, y), y, ds) == pytest.approx(bt["oracle_pervideo"])


# --------------------------- Claim A: soft never beats hard under AUC --------------------------- #
def test_no_random_soft_assignment_beats_corner_under_auc():
    df = _toy(n_ds=4, per=50, seed=3)
    preds = [df["p_vjepa"].to_numpy(), df["p_dinov3"].to_numpy()]
    y = df["label"].to_numpy(); ds = df["dataset"].to_numpy()
    res = verify_auc_soft_equals_hard(preds, y, ds, n_random=300, seed=4)
    assert res["verified"] is True
    assert res["max_soft_macro_auc"] <= res["corner_macro_auc"] + 1e-9
    assert res["gap"] >= -1e-9


def test_coordinate_ascent_reaches_corner_optimum_not_just_random():
    # A genuine supremum search (greedy over a per-video hull grid, metric-driven)
    # must converge to EXACTLY the corner macro-AUC -- strong evidence the corner is
    # the optimum, unlike random Dirichlet mixing which is generically far below it.
    df = _toy(n_ds=4, per=40, seed=11)
    preds = [df["p_vjepa"].to_numpy(), df["p_dinov3"].to_numpy()]
    y = df["label"].to_numpy(); ds = df["dataset"].to_numpy()
    corner = macro_auc(corner_oracle_scores(preds, y), y, ds)
    ca = coordinate_ascent_auc(preds, y, ds, levels=9, max_iter=8)
    assert ca == pytest.approx(corner, abs=1e-9)          # reaches the corner
    # and never exceeds it (corner is the supremum)
    assert ca <= corner + 1e-9


def test_verify_reports_coordinate_ascent_optimum_equal_to_corner():
    df = _toy(n_ds=3, per=40, seed=12)
    preds = [df["p_vjepa"].to_numpy(), df["p_dinov3"].to_numpy()]
    y = df["label"].to_numpy(); ds = df["dataset"].to_numpy()
    res = verify_auc_soft_equals_hard(preds, y, ds, n_random=100, seed=4)
    # the real evidence is the coordinate-ascent optimum, which must equal the corner
    assert res["coord_ascent_macro_auc"] == pytest.approx(res["corner_macro_auc"], abs=1e-9)
    assert res["verified"] is True


# --------------------------- G1 distinction: NOT a perfect classifier --------------------------- #
def test_corner_oracle_not_perfect_when_experts_both_wrong():
    # A positive both experts score LOW, and a negative both score HIGH -> the
    # within-hull corner cannot separate them -> AUC < 1 (unlike the free-z bug).
    preds = [np.array([0.2, 0.8, 0.3, 0.7]), np.array([0.25, 0.75, 0.35, 0.65])]
    y = np.array([1, 0, 1, 0])
    ds = np.array(["d", "d", "d", "d"])
    auc = macro_auc(corner_oracle_scores(preds, y), y, ds)
    assert auc < 1.0


# --------------------------- Brier oracle also at corners --------------------------- #
def test_brier_within_hull_minimized_at_corner():
    # For y=1 the hull point closest to 1 is the max; for y=0 closest to 0 is the min.
    cv, cd = np.array([0.3, 0.6]), np.array([0.8, 0.2])
    y = np.array([1, 0])
    z_corner = corner_oracle_scores([cv, cd], y)
    # any convex blend has Brier >= corner Brier, elementwise
    for g in (0.0, 0.25, 0.5, 0.75, 1.0):
        z = g * cv + (1 - g) * cd
        assert brier(z_corner, y) <= brier(z, y) + 1e-12


# --------------------------- Claim B: winner-predictability ceiling --------------------------- #
def test_winner_curve_q1_equals_hard_oracle_and_is_monotonic():
    df = _toy(n_ds=5, per=80, seed=5)
    preds = [df["p_vjepa"].to_numpy(), df["p_dinov3"].to_numpy()]
    y = df["label"].to_numpy(); ds = df["dataset"].to_numpy()
    curve = winner_predictability_curve(preds, y, ds, q_grid=[0.5, 0.75, 1.0],
                                        n_trials=40, seed=6)
    corner_auc = macro_auc(corner_oracle_scores(preds, y), y, ds)
    assert curve[1.0] == pytest.approx(corner_auc)          # perfect prediction -> hard oracle
    assert curve[1.0] >= curve[0.75] >= curve[0.5] - 1e-9   # monotone non-decreasing in q
