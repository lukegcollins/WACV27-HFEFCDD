"""Macro-MoE per-video router: calibrated soft gate over expert features + descriptors.

The gate is a classifier predicting the per-video oracle winner; its probability
is the soft gate weight g, giving the routed score z = g*P_vjepa + (1-g)*P_dinov3.
Calibration is fit strictly inside training folds (no leakage). Macro video-AUC is
the mean of per-dataset AUC over the FULL per-dataset rows (FF subsets legitimately
share real videos), matching the E0 oracle definition.

Reuses: calibration.IsotonicCalibrator, splits.{kfold_indices,lodo_indices},
oracle.{oracle_labels,routed_scores}, metrics.auc.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from routing.calibration import IsotonicCalibrator
from routing.splits import kfold_indices, lodo_indices
from routing.oracle import oracle_labels, routed_scores
from routing.metrics import auc


def _impute(X: np.ndarray) -> np.ndarray:
    if X.shape[1] == 0:
        return X
    X = X.astype(float).copy()
    with np.errstate(all="ignore"):
        med = np.nanmedian(X, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    ii = np.where(np.isnan(X))
    X[ii] = np.take(med, ii[1])
    return X


def _expert_feats(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """[score_v, score_d, conf_v, conf_d, disagreement]."""
    return np.column_stack([a, b, np.abs(a - 0.5), np.abs(b - 0.5), np.abs(a - b)])


def _make_gate(model: str, seed: int):
    if model == "mlp":
        return make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=seed))
    return HistGradientBoostingClassifier(random_state=seed)


def macro_auc(df: pd.DataFrame, score, dataset_col: str = "dataset") -> float:
    t = df.assign(_s=np.asarray(score))
    vals = [auc(g["_s"].to_numpy(), g["label"].astype(int).to_numpy()) for _, g in t.groupby(dataset_col)]
    return float(np.mean(vals)) if vals else 0.5


def _fit_apply_fold(pv_tr, pd_tr, y_tr, pv_te, pd_te, Xd_tr, Xd_te,
                    *, use_calibration, gate_inputs, model, seed):
    if use_calibration:
        cv = IsotonicCalibrator().fit(pv_tr, y_tr)
        cd = IsotonicCalibrator().fit(pd_tr, y_tr)
        atr, btr, ate, bte = cv.apply(pv_tr), cd.apply(pd_tr), cv.apply(pv_te), cd.apply(pd_te)
    else:
        atr, btr, ate, bte = pv_tr, pd_tr, pv_te, pd_te
    tgt = oracle_labels(atr, btr, y_tr)
    parts_tr, parts_te = [], []
    if "expert" in gate_inputs:
        parts_tr.append(_expert_feats(atr, btr)); parts_te.append(_expert_feats(ate, bte))
    if "desc" in gate_inputs and Xd_tr.shape[1] > 0:
        parts_tr.append(Xd_tr); parts_te.append(Xd_te)
    Ftr, Fte = np.column_stack(parts_tr), np.column_stack(parts_te)
    if len(np.unique(tgt)) < 2:                       # degenerate fold
        g = np.full(len(pv_te), float(tgt.mean()))
    else:
        g = _make_gate(model, seed).fit(Ftr, tgt).predict_proba(Fte)[:, 1]
    return ate, bte, g


def _run(df, desc_cols, fold_iter, *, use_calibration, gate_inputs, model, seed):
    N = len(df)
    pv, pd_ = df["p_vjepa"].to_numpy(), df["p_dinov3"].to_numpy()
    y = df["label"].astype(int).to_numpy()
    Xd = _impute(df[desc_cols].to_numpy(float)) if desc_cols else np.zeros((N, 0))
    ov, od, g = np.zeros(N), np.zeros(N), np.zeros(N)
    for fold in fold_iter:
        tr, te = fold[0], fold[1]
        a, b, gg = _fit_apply_fold(pv[tr], pd_[tr], y[tr], pv[te], pd_[te], Xd[tr], Xd[te],
                                   use_calibration=use_calibration, gate_inputs=gate_inputs,
                                   model=model, seed=seed)
        ov[te], od[te], g[te] = a, b, gg
    return ov, od, g


def crossfit(df, desc_cols, *, k=5, seed=42, use_calibration=True,
             gate_inputs="expert+desc", model="gbm"):
    """5-fold cross-fit OOF: returns (cal_v, cal_d, gate_weight)."""
    return _run(df, desc_cols, list(kfold_indices(df, k=k, seed=seed)),
                use_calibration=use_calibration, gate_inputs=gate_inputs, model=model, seed=seed)


def lodo(df, desc_cols, *, seed=42, use_calibration=True,
         gate_inputs="expert+desc", model="gbm"):
    """Leave-one-dataset-out OOF: each held-out dataset is fully unseen in training."""
    return _run(df, desc_cols, [(tr, te) for tr, te, _ in lodo_indices(df)],
                use_calibration=use_calibration, gate_inputs=gate_inputs, model=model, seed=seed)


def fixed_split(df, desc_cols, train_datasets, *, seed=42, use_calibration=True,
                gate_inputs="expert+desc", model="gbm"):
    """Fit calibration + gate on `train_datasets`, apply to ALL rows. Returns
    (cal_v, cal_d, gate_weight, test_mask) where test_mask marks held-out
    (non-train) cross-domain rows to evaluate on."""
    import numpy as np
    tr_mask = df["dataset"].isin(set(train_datasets)).to_numpy()
    idx_tr, idx_all = np.where(tr_mask)[0], np.arange(len(df))
    ov, od, g = _run(df, desc_cols, [(idx_tr, idx_all)], use_calibration=use_calibration,
                     gate_inputs=gate_inputs, model=model, seed=seed)
    return ov, od, g, ~tr_mask


def strategy_table(df, ov, od, g, *, seed=42) -> dict[str, float]:
    """Macro V-AUC for every routing strategy given OOF calibrated scores + gate."""
    y = df["label"].astype(int).to_numpy()
    rng = np.random.default_rng(seed)
    out = {"always_vjepa": macro_auc(df, ov), "always_dinov3": macro_auc(df, od),
           "mean_fusion": macro_auc(df, (ov + od) / 2),
           "confidence_route": macro_auc(df, routed_scores(ov, od, (np.abs(ov - .5) >= np.abs(od - .5)).astype(int))),
           "gate_hard": macro_auc(df, routed_scores(ov, od, (g >= 0.5).astype(int))),
           "gate_soft": macro_auc(df, g * ov + (1 - g) * od),
           "oracle_pervideo": macro_auc(df, routed_scores(ov, od, oracle_labels(ov, od, y)))}
    rate = float((g >= 0.5).mean())
    out["random_route"] = macro_auc(df, routed_scores(ov, od, (rng.uniform(size=len(df)) < rate).astype(int)))
    choice = {}
    tmp = df.assign(_v=ov, _d=od)
    for ds, gg in tmp.groupby("dataset"):
        yy = gg["label"].astype(int).to_numpy()
        choice[ds] = auc(gg["_v"].to_numpy(), yy) >= auc(gg["_d"].to_numpy(), yy)
    out["oracle_perdataset"] = macro_auc(df, routed_scores(ov, od, df["dataset"].map(choice).to_numpy()))
    return out
