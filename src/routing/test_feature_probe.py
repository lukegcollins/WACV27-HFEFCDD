"""Tests for run_feature_probe -- the WACV feature-fusion decision gate.

Bug-prone NEW logic (the score-fusion baselines reuse already-tested combiners_oof):
  * mean-pooling per-FRAME features.npz rows into one per-video vector;
  * the inner-join across experts on (dataset, video_id) with X rows aligned to df
    and per-expert-block L2 normalization;
  * the in-fold (leakage-free) linear probe scored OOF under leave-one-FAMILY-out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from routing import run_feature_probe as fp


def _write_npz(path, video_ids, features, labels, predictions):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, video_ids=np.array(video_ids), features=np.asarray(features, np.float32),
                        labels=np.asarray(labels, np.int32), predictions=np.asarray(predictions, np.float32),
                        tasks=np.array(["t"] * len(video_ids)))


def test_load_expert_features_mean_pools_frames(tmp_path):
    # one dataset, 2 videos, 2 frames each (repeated video_ids) -> per-video mean
    ds = tmp_path / "dinov3--32FA_s42" / "per_dataset" / "CDFv1"
    _write_npz(ds / "features.npz",
               video_ids=["a", "a", "b", "b"],
               features=[[0.0, 0.0], [2.0, 4.0], [1.0, 1.0], [3.0, 3.0]],
               labels=[1, 1, 0, 0],
               predictions=[0.2, 0.4, 0.8, 0.6])
    feats = fp.load_expert_features(tmp_path / "dinov3--32FA_s42")
    # keyed on (dataset, task, video_id) -- task "t" from the npz
    assert set(feats) == {("CDFv1", "t", "a"), ("CDFv1", "t", "b")}
    np.testing.assert_allclose(feats[("CDFv1", "t", "a")]["feat"], [1.0, 2.0])   # mean of frames
    assert feats[("CDFv1", "t", "a")]["label"] == 1
    assert feats[("CDFv1", "t", "a")]["pred"] == pytest.approx(0.3)              # mean of 0.2,0.4 (float32)


def test_build_joined_intersects_and_l2_normalizes_blocks():
    # expert A has an extra video that B lacks -> inner join drops it
    A = {("CDFv1", "a"): {"feat": np.array([3.0, 4.0]), "label": 1, "pred": 0.9},
         ("CDFv1", "b"): {"feat": np.array([1.0, 0.0]), "label": 0, "pred": 0.1},
         ("CDFv1", "x"): {"feat": np.array([1.0, 1.0]), "label": 1, "pred": 0.5}}
    B = {("CDFv1", "a"): {"feat": np.array([0.0, 5.0]), "label": 1, "pred": 0.8},
         ("CDFv1", "b"): {"feat": np.array([2.0, 0.0]), "label": 0, "pred": 0.2}}
    df, X, names = fp.build_joined({"dinov3": A, "vjepa": B}, l2norm=True)
    assert names == ["dinov3", "vjepa"]
    assert len(df) == 2 and "x" not in set(df.video_id)        # inner join
    assert list(df.columns) == ["dataset", "video_id", "task", "label", "p_dinov3", "p_vjepa"]
    assert X.shape == (2, 4)                                    # 2 blocks of dim 2
    # each per-expert block row is unit-norm (3-4-5 triangle -> 0.6,0.8)
    np.testing.assert_allclose(np.linalg.norm(X[:, :2], axis=1), [1.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(X[:, 2:], axis=1), [1.0, 1.0], atol=1e-6)
    # row order matches df: df row for 'a' has the 'a' features
    ai = df.index[df.video_id == "a"][0]
    np.testing.assert_allclose(X[ai, :2], [0.6, 0.8], atol=1e-6)


def test_probe_oof_is_leakage_free_and_learns_separable_signal():
    rng = np.random.default_rng(0)
    fams = ["CDFv1", "DSv1", "DFDC", "FF-DF-C23"]   # 4 distinct families
    rows, feats = [], []
    for f in fams:
        for i in range(20):
            lab = i % 2
            rows.append({"dataset": f, "video_id": f"{f}-{i}", "label": lab})
            feats.append([lab * 3.0 + rng.normal(0, 0.3), rng.normal(0, 0.3)])
    df = pd.DataFrame(rows)
    X = np.array(feats)
    folds = fp.family_folds(df)
    assert len(folds) == 4                                      # one per family
    oof = fp.probe_oof(X, df.label.to_numpy(), folds, seed=0)
    # OOF (each family scored by a probe trained on the OTHER families) still ranks well
    macro = fp.group_macro(df.label.to_numpy(), oof, df.dataset.map(fp.family_of).to_numpy(),
                           lambda y, s: __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(y, s))
    assert macro > 0.9


def test_run_gate_reports_all_combiners_and_a_verdict():
    rng = np.random.default_rng(1)
    fams = ["CDFv1", "DSv1", "DFDC", "FF-DF-C23"]
    rows, feats = [], []
    for f in fams:
        for i in range(30):
            lab = i % 2
            # informative preds so combiners_oof has signal; feature carries same signal
            # overlapping preds so in-fold isotonic never hits brier=0 (inf invb weight)
            rows.append({"dataset": f, "video_id": f"{f}-{i}", "label": lab,
                         "p_dinov3": np.clip(0.45 + lab * 0.1 + rng.normal(0, 0.15), 0.01, 0.99),
                         "p_vjepa": np.clip(0.45 + lab * 0.1 + rng.normal(0, 0.15), 0.01, 0.99)})
            feats.append([lab * 3.0 + rng.normal(0, 0.3), rng.normal(0, 0.3),
                          lab * 3.0 + rng.normal(0, 0.3), rng.normal(0, 0.3)])
    df = pd.DataFrame(rows)
    res = fp.run_gate(df, np.array(feats), n_boot=200, seed=0)
    for c in fp.COMBINERS + ["probe"]:
        assert c in res["macro_auc"] and c in res["micro_auc"]
    assert 0.0 <= res["macro_auc"]["probe"] <= 1.0
    assert res["verdict"] in {
        "PROBE BEATS invb (build the fuser)",
        "PROBE TIES invb (ceiling is the experts, not the combiner)",
        "PROBE BELOW invb (feature fusion does not help)"}
    assert set(res["ci_probe_minus"]) == {"invb", "mean", "best_single"}
    assert set(res["ci_probe_minus_micro"]) == {"invb", "mean", "best_single"}


def test_paired_micro_ci_detects_pooled_dominance_and_tie():
    grp = np.array(["A", "A", "A", "A", "B", "B", "B", "B"])
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    good = np.array([0.1, 0.9, 0.2, 0.8, 0.15, 0.85, 0.05, 0.95])   # separates
    bad = 1.0 - good                                                # reversed
    win = fp.paired_micro_ci(good, bad, y, grp, n_boot=300, seed=0)
    assert win["delta"] > 0 and win["significant"] is True
    tie = fp.paired_micro_ci(good, good, y, grp, n_boot=300, seed=0)
    assert tie["delta"] == 0.0 and tie["significant"] is False


def test_nested_c_selection_runs_and_picks_from_grid():
    import numpy as np, pandas as pd
    rng = np.random.default_rng(0)
    fams = ["CDFv1", "DSv1", "DFDC", "FF-DF-C23"]
    rows, feats = [], []
    for f in fams:
        for i in range(40):
            lab = i % 2
            rows.append({"dataset": f, "video_id": f"{f}-{i}", "label": lab})
            feats.append([lab * 3.0 + rng.normal(0, 0.3), rng.normal(0, 0.3)])
    df = pd.DataFrame(rows); X = np.array(feats)
    grp = df.dataset.map(fp.family_of).to_numpy(); folds = fp.family_folds(df)
    cbest = fp._select_C(X, df.label.to_numpy(), grp, seed=0)
    assert cbest in fp.CGRID
    oof = fp.probe_oof(X, df.label.to_numpy(), folds, C="auto", seed=0, grp=grp)
    macro = fp.group_macro(df.label.to_numpy(), oof, grp,
                           lambda a, b: __import__("sklearn.metrics", fromlist=["roc_auc_score"]).roc_auc_score(a, b))
    assert macro > 0.85


def test_dataset_axis_fold_modes_run_and_differ_from_family():
    # dataset-axis ladder: sibling datasets CDFv1+CDFv3 share family CDF. LODO holds out
    # one DATASET (leaks the sibling into train); LOFO holds out the whole FAMILY. So the
    # dataset folds (4) must differ from the family folds (3), and run_gate must accept the
    # new fold_modes and still report every combiner + the honest (family) eval grouping.
    import numpy as np, pandas as pd
    from routing.run_operating_points import folds_for, family_folds
    rng = np.random.default_rng(3)
    rows, feats = [], []
    for ds in ["CDFv1", "CDFv3", "DFDC", "DSv1"]:        # families {CDF (2 siblings), DFDC, DS}
        for i in range(30):
            lab = i % 2
            rows.append({"dataset": ds, "video_id": f"{ds}-{i}", "label": lab,
                         "p_dinov3": np.clip(0.45 + lab * 0.1 + rng.normal(0, 0.15), 0.01, 0.99),
                         "p_vjepa": np.clip(0.45 + lab * 0.1 + rng.normal(0, 0.15), 0.01, 0.99)})
            feats.append([lab * 3.0 + rng.normal(0, 0.3), rng.normal(0, 0.3),
                          lab * 3.0 + rng.normal(0, 0.3), rng.normal(0, 0.3)])
    df = pd.DataFrame(rows); X = np.array(feats)
    assert len(folds_for(df, "lodo", 0)) == 4           # one fold per DATASET
    assert len(family_folds(df)) == 3                   # CDF siblings held out TOGETHER
    for mode in ("dataset", "random"):
        res = fp.run_gate(df, X, n_boot=100, seed=0, fold_mode=mode, eval_mode="family")
        assert res["fold_mode"] == mode and res["eval_mode"] == "family"
        assert 0.0 <= res["macro_auc"]["probe"] <= 1.0
        assert set(res["ci_probe_minus"]) == {"invb", "mean", "best_single"}
