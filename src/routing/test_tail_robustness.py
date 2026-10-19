"""Tests for run_tail_robustness -- the constructive tail positive.

Bug-prone NEW logic (the loading/combiners reuse already-tested code):
  * all_wrong: unanimous misclassification @0.5 over a chosen expert subset;
  * worst_family_auc: min per-family AUC over two-class families;
  * cluster_boot: family-resample CI that flags a real delta and clears a null;
  * the diversity law: all-wrong falls when a complementary expert is added.
"""
from __future__ import annotations

import numpy as np

from routing import run_tail_robustness as tr


def test_all_wrong_flags_only_unanimous_misclassification():
    y = np.array([0, 1, 0, 1])
    C = np.array([[0.9, 0.9],   # real, both predict fake -> both wrong
                  [0.2, 0.8],   # fake, expert0 wrong / expert1 right
                  [0.1, 0.1],   # real, both right
                  [0.9, 0.2]])  # fake, expert0 right / expert1 wrong
    assert tr.all_wrong(C, y, [0, 1]).tolist() == [True, False, False, False]
    assert tr.all_wrong(C, y, [0]).tolist() == [True, True, False, False]


def test_all_wrong_decreases_when_a_complementary_expert_is_added():
    n = 200
    y = (np.arange(n) % 2).astype(int)
    hard = np.zeros(n, bool); hard[:50] = True          # a shared 25% blind spot
    right = np.where(y == 1, 0.8, 0.2)
    wrong = np.where(y == 1, 0.2, 0.8)
    A = np.where(hard, wrong, right)                    # A,B wrong exactly on the hard set
    B = A.copy()
    C = np.where(hard, right, wrong)                    # the complementary expert: right there
    M = np.column_stack([A, B, C])
    aw_ab = tr.all_wrong(M, y, [0, 1]).mean()
    aw_abc = tr.all_wrong(M, y, [0, 1, 2]).mean()
    assert aw_ab > 0.2                                  # A,B jointly blind on 25%
    assert aw_abc < aw_ab                               # diversity (adding C) rescues the tail


def test_diversity_pairs_reproduce_k4_and_add_marginal_for_k5():
    # k_max=4 must reproduce the historical key set EXACTLY (byte-identical 4-expert output)
    assert tr.diversity_pairs(4) == [
        ("K1_minus_K2", 1, 2),
        ("K1_minus_K4", 1, 4),
        ("K2_minus_K4", 2, 4),
    ]
    # k_max=5: the same three (generalised to K5) PLUS the marginal value of the 5th expert
    p5 = tr.diversity_pairs(5)
    assert p5[:3] == [
        ("K1_minus_K2", 1, 2),
        ("K1_minus_K5", 1, 5),
        ("K2_minus_K5", 2, 5),
    ]
    assert ("K4_minus_K5", 4, 5) in p5


def test_worst_family_auc_is_min_over_two_class_families():
    y = np.array([0, 0, 1, 1, 0, 1])
    grp = np.array(["A", "A", "A", "A", "B", "B"])
    s = np.array([0.1, 0.2, 0.8, 0.9, 0.9, 0.1])        # A perfect (1.0), B reversed (0.0)
    assert tr.worst_family_auc(y, s, grp) == 0.0


def test_cluster_boot_flags_real_delta_and_clears_null():
    fams = list("ABCDEFGH")
    grp = np.repeat(fams, 10)                            # 8 families x 10 videos
    # consistently-positive per-family delta -> resampling families keeps CI > 0 (sig)
    pos_f = dict(zip(fams, [0.05, 0.045, 0.055, 0.04, 0.06, 0.05, 0.048, 0.052]))
    pos = np.array([pos_f[f] for f in grp])
    s = tr.cluster_boot(lambda idx: pos[idx].mean(), grp, n_boot=400, seed=0)
    assert s["significant"] is True and s["delta"] > 0
    # balanced large +/- per-family delta (grand mean ~0, big between-family variance)
    # -> the family-cluster CI must straddle 0 (null)
    null_f = dict(zip(fams, [0.10, -0.12, 0.08, -0.09, 0.11, -0.10, 0.07, -0.08]))
    null = np.array([null_f[f] for f in grp])
    ns = tr.cluster_boot(lambda idx: null[idx].mean(), grp, n_boot=400, seed=0)
    assert ns["significant"] is False
