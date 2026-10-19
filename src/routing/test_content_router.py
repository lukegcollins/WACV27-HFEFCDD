"""Tests for run_content_router -- the WACV'27 round-2 content-aware router
(gate input = frozen X-CLIP per-video content embedding; output = soft weights
over the K=4 calibrated expert scores).

Bug-prone NEW logic (score baselines reuse the already-tested combiners_oof;
feature loading reuses the already-tested load_expert_features):
  * the DFDM->CDF family-alias guard (the tool must refuse to run without it);
  * pairing the feature rows to the SCORE join on (dataset, task, video_id, label)
    with coverage accounting and restriction of ALL combiners to covered rows;
  * the in-fold feature-conditioned router: soft weights sum to 1, the routed
    score stays inside the convex hull of the calibrated expert scores (the
    corner-theorem precondition), hard routing picks the argmax expert;
  * inner-group-CV C selection stays on the strong-regularization grid;
  * the end-to-end analysis emits every combiner/router macro AUC, the q block,
    paired CIs vs invb/mean/gate, and a verdict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from routing import run_content_router as cr


# ---------------------------------------------------------------- fixtures
def _toy(seed=0, n_per=30, k=2, fams=("CDFv1", "DSv1", "DFDC", "FF-DF-C23")):
    """Score df (io_join schema) + aligned feature matrix with class signal."""
    rng = np.random.default_rng(seed)
    rows, feats = [], []
    for f in fams:
        for i in range(n_per):
            lab = i % 2
            row = {"dataset": f, "task": "m0", "video_id": f"{f}-{i}", "label": lab}
            for e in range(k):
                row[f"p_e{e}"] = float(np.clip(0.45 + lab * 0.1 + rng.normal(0, 0.15), 0.01, 0.99))
            rows.append(row)
            feats.append([lab * 3.0 + rng.normal(0, 0.3), rng.normal(0, 0.3)] * k)
    return pd.DataFrame(rows), np.asarray(feats, np.float32)


# ---------------------------------------------------------------- alias guard
def test_family_alias_guard_passes_on_current_map():
    cr.check_family_alias()          # current map aliases DFDM -> CDF: no raise


def test_family_alias_guard_raises_when_alias_missing(monkeypatch):
    from routing import run_operating_points as op
    broken = {k: v for k, v in op.FAMILY.items() if not k.startswith("DFDM")}
    monkeypatch.setattr(op, "FAMILY", broken)
    with pytest.raises(RuntimeError, match="DFDM"):
        cr.check_family_alias()


# ---------------------------------------------------------------- pairing
def test_attach_features_pairs_on_key_and_reports_coverage():
    df = pd.DataFrame([
        {"dataset": "CDFv1", "task": "FS", "video_id": "a", "label": 1, "p_x": 0.9},
        {"dataset": "CDFv1", "task": "FS", "video_id": "b", "label": 0, "p_x": 0.1},
        {"dataset": "DSv1", "task": "LS", "video_id": "c", "label": 1, "p_x": 0.8},
    ])
    feats = {"x": {("CDFv1", "FS", "a"): {"feat": np.array([3.0, 4.0]), "label": 1, "pred": 0.9},
                   ("CDFv1", "FS", "b"): {"feat": np.array([1.0, 0.0]), "label": 0, "pred": 0.1}}}
    out, X, cov = cr.attach_features(df, feats)
    assert cov["n_scored"] == 3 and cov["n_covered"] == 2
    assert cov["coverage"] == pytest.approx(2 / 3)
    assert set(out.video_id) == {"a", "b"}                     # video c dropped (no feature)
    ai = out.index[out.video_id == "a"][0]
    np.testing.assert_allclose(X[ai], [0.6, 0.8], atol=1e-6)   # L2-normed, row-aligned
    assert out.loc[ai, "p_x"] == 0.9                           # score column is the CSV score


def test_attach_features_label_mismatch_rows_are_dropped():
    df = pd.DataFrame([{"dataset": "CDFv1", "task": "FS", "video_id": "a", "label": 1, "p_x": 0.9}])
    feats = {"x": {("CDFv1", "FS", "a"): {"feat": np.array([1.0, 0.0]), "label": 0, "pred": 0.9}}}
    out, X, cov = cr.attach_features(df, feats)
    assert len(out) == 0 and cov["n_covered"] == 0


# ---------------------------------------------------------------- router core
def test_router_oof_soft_weights_convex_and_hard_is_argmax():
    df, X = _toy(seed=1)
    y = df["label"].to_numpy()
    folds = cr.family_folds(df)
    Z, C, _ = cr.combiners_oof(df, ["p_e0", "p_e1"], folds, seed=0)
    res = cr.router_oof(X, C, y, folds, model="gbm", seed=0)
    W = res["W"]
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-6)          # soft weights
    lo, hi = C.min(axis=1), C.max(axis=1)
    s = res["soft"]
    assert np.all(s >= lo - 1e-9) and np.all(s <= hi + 1e-9)           # convex hull
    hard_idx = np.argmax(W, axis=1)
    np.testing.assert_allclose(res["hard"], C[np.arange(len(y)), hard_idx])
    assert res["winner"].shape == (len(y),)
    assert 0.0 <= res["q"] <= 1.0


def test_router_oof_degenerate_train_winner_routes_to_majority():
    df, X = _toy(seed=2)
    y = df["label"].to_numpy()
    folds = cr.family_folds(df)
    # expert 1 strictly dominates -> oracle winner is (nearly) constant
    C = np.column_stack([np.full(len(y), 0.5), np.where(y == 1, 0.99, 0.01)])
    res = cr.router_oof(X, C, y, folds, model="logit", seed=0)
    assert res["q"] > 0.95                                             # trivially predictable
    np.testing.assert_allclose(res["soft"], C[:, 1], atol=1e-2)        # routes to the winner


def test_select_c_multiclass_stays_on_strong_reg_grid():
    df, X = _toy(seed=3, n_per=40)
    grp = df["dataset"].map(cr.family_of).to_numpy()
    winner = (df["label"].to_numpy() + np.arange(len(df)) % 2) % 2     # 2-class target
    c = cr._select_c_router(X, winner, grp, seed=0)
    assert c in cr.CGRID


# ---------------------------------------------------------------- end to end
def test_run_content_gate_reports_everything():
    df, X = _toy(seed=4, n_per=40)
    res = cr.run_content_gate(df, X, n_boot=100, seed=0)
    for c in ["best_single", "mean", "stack", "invb", "gate",
              "logit_soft", "logit_hard", "gbm_soft", "gbm_hard"]:
        assert c in res["macro_auc"], c
        assert 0.0 <= res["macro_auc"][c] <= 1.0
        assert c in res["brier"], c
    assert set(res["q"]) >= {"q_feature_logit", "q_feature_gbm", "q_score_gbm", "q_majority"}
    for router in ("logit_soft", "gbm_soft", "gbm_hard"):
        assert set(res["ci_router_minus"][router]) == {"invb", "mean", "gate"}
    assert res["n_families"] == 4
    assert isinstance(res["verdict"], str) and len(res["verdict"]) > 0


def test_run_content_gate_uses_family_folds_not_datasets():
    # CDFv1+CDFv3 are one family: folds must be 3, macro over 3 families
    df, X = _toy(seed=5, fams=("CDFv1", "CDFv3", "DFDC", "DSv1"))
    res = cr.run_content_gate(df, X, n_boot=50, seed=0)
    assert res["n_families"] == 3
