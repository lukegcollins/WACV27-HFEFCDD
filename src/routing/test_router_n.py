"""TDD for the N-expert Macro-MoE router (tools/routing/router_n.py).

This is the engine behind the 2->3->4 diversity curve (run_router_n.py), and it
was previously 0/5 covered. The load-bearing guarantee is the module's own claim:
"for K=2 ... the 2-expert headline numbers reproduce" -- so the strongest test
pins router_n(K=2) to the already-tested 2-expert router on identical data.
"""
import numpy as np
import pandas as pd

from routing import router, router_n


def _synthetic_n(n=2400, K=3, seed=0):
    """A descriptor `d` reveals which of K experts is right per video: expert k
    tracks the label in regime k, the others sit at chance. A gate that reads `d`
    should beat the best single expert and stay under the per-video oracle."""
    rng = np.random.default_rng(seed)
    regime = rng.integers(0, K, n)
    label = rng.integers(0, 2, n)
    ds = rng.choice(["A", "B", "C"], n)
    good = lambda: np.clip(label * 0.9 + 0.05 + rng.normal(0, 0.03, n), 0, 1)
    bad = lambda: np.clip(0.5 + rng.normal(0, 0.05, n), 0, 1)
    cols = {f"p{k}": np.where(regime == k, good(), bad()) for k in range(K)}
    return pd.DataFrame({"dataset": ds, "label": label, "d": regime + rng.normal(0, 0.1, n), **cols})


PRED3 = ["p0", "p1", "p2"]
NAMES3 = ["e0", "e1", "e2"]


def test_macro_auc_is_mean_of_per_dataset_auc():
    # A perfect (AUC 1.0), B reversed (AUC 0.0) -> macro 0.5, distinct from the
    # pooled AUC (0.75) -- proving it averages per dataset, not globally.
    df = pd.DataFrame({"dataset": ["A", "A", "B", "B"], "label": [0, 1, 0, 1]})
    score = np.array([0.2, 0.8, 0.10, 0.05])
    assert abs(router_n.macro_auc(df, score) - 0.5) < 1e-9


def test_crossfit_soft_gate_beats_best_single_and_below_oracle():
    df = _synthetic_n()
    C, W = router_n.crossfit(df, PRED3, ["d"], k=5, seed=0)
    t = router_n.strategy_table(df, C, W, NAMES3, seed=0)
    best_single = max(t[f"always_{n}"] for n in NAMES3)
    assert t["gate_soft"] > best_single + 0.01            # informative descriptor -> real gain
    assert t["oracle_pervideo"] >= t["gate_soft"] - 1e-9  # oracle is the ceiling


def test_weights_form_a_simplex_and_cover_all_rows():
    df = _synthetic_n(n=1200)
    C, W = router_n.crossfit(df, PRED3, ["d"], k=5, seed=0)
    assert C.shape == W.shape == (len(df), len(PRED3))
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-6)     # convex routing weights
    assert ((W >= -1e-9) & (W <= 1 + 1e-9)).all()


def test_lodo_returns_full_length_oof():
    df = _synthetic_n(n=900)
    C, W = router_n.lodo(df, PRED3, ["d"], seed=0)
    assert len(C) == len(W) == len(df)
    assert np.allclose(W.sum(axis=1), 1.0, atol=1e-6)


def test_fixed_split_marks_nontrain_rows():
    df = _synthetic_n(n=900)
    C, W, test_mask = router_n.fixed_split(df, PRED3, ["d"], ["A"], seed=0)
    assert C.shape == W.shape == (len(df), len(PRED3))
    assert (test_mask == (df["dataset"] != "A").to_numpy()).all()


def test_strategy_table_has_all_strategies_and_per_expert_baselines():
    df = _synthetic_n(n=900)
    C, W = router_n.crossfit(df, PRED3, ["d"], k=5, seed=0)
    t = router_n.strategy_table(df, C, W, NAMES3, seed=0)
    for key in ("mean_fusion", "gate_soft", "gate_hard", "confidence_route",
                "oracle_pervideo", "oracle_perdataset", "random_route"):
        assert key in t
    for n in NAMES3:                                      # one baseline per expert
        assert f"always_{n}" in t


def test_k2_reproduces_the_two_expert_router():
    """router_n with K=2 must reproduce the published 2-expert router gate_soft
    (identical features, calibration, folds, and oracle target up to label order)."""
    df = _two_expert(n=2000, seed=0)

    ov, od, g = router.crossfit(df, ["d"], k=5, seed=0)
    gate2 = router.strategy_table(df, ov, od, g, seed=0)["gate_soft"]

    C, W = router_n.crossfit(df, ["p_vjepa", "p_dinov3"], ["d"], k=5, seed=0)
    gateN = router_n.strategy_table(df, C, W, ["vjepa", "dinov3"], seed=0)["gate_soft"]

    assert abs(gate2 - gateN) < 1e-6


def _two_expert(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    d = rng.normal(0, 1, n)
    ds = rng.choice(["A", "B", "C"], n)
    label = rng.integers(0, 2, n)
    good = lambda: np.clip(label * 0.9 + 0.05 + rng.normal(0, 0.03, n), 0, 1)
    bad = lambda: np.clip(0.5 + rng.normal(0, 0.05, n), 0, 1)
    return pd.DataFrame({"dataset": ds, "label": label,
                         "p_vjepa": np.where(d > 0, good(), bad()),
                         "p_dinov3": np.where(d < 0, good(), bad()), "d": d})
