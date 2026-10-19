"""N-expert Macro-MoE router: calibrated soft gate over >=2 frozen experts.

Faithful generalisation of `router.py` (which is hard-wired to V-JEPA+DINOv3).
The gate is a *multiclass* classifier predicting the per-video oracle winner
among K experts; its class-probabilities W (rows sum to 1) are the soft routing
weights, giving the convex combination

    z = sum_k W[:, k] * c_k      (c_k = in-fold isotonic-calibrated expert k)

For K=2 this is exactly g*c_v + (1-g)*c_d with g = W[:, 0], so the 2-expert
headline numbers reproduce. Calibration is fit strictly inside training folds.
Macro video-AUC is the mean of per-dataset AUC over the FULL per-dataset rows,
matching the E0 oracle definition.

Reuses calibration.IsotonicCalibrator, splits.{kfold_indices,lodo_indices},
oracle.{oracle_labels_n,routed_scores_n}, metrics.auc.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from routing.calibration import IsotonicCalibrator
from routing.splits import kfold_indices, lodo_indices
from routing.oracle import oracle_labels_n, routed_scores_n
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


def _expert_feats_n(C: np.ndarray) -> np.ndarray:
    """C is [N, K] calibrated scores -> [scores, confidences, pairwise disagreements]."""
    conf = np.abs(C - 0.5)
    pair = [np.abs(C[:, i] - C[:, j]) for i, j in itertools.combinations(range(C.shape[1]), 2)]
    parts = [C, conf] + ([np.column_stack(pair)] if pair else [])
    return np.column_stack(parts)


def _make_gate(model: str, seed: int):
    if model == "mlp":
        return make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(32,), max_iter=500, random_state=seed))
    return HistGradientBoostingClassifier(random_state=seed)


def macro_auc(df: pd.DataFrame, score, dataset_col: str = "dataset") -> float:
    t = df.assign(_s=np.asarray(score))
    vals = [auc(g["_s"].to_numpy(), g["label"].astype(int).to_numpy()) for _, g in t.groupby(dataset_col)]
    return float(np.mean(vals)) if vals else 0.5


def _proba_to_weights(clf, F: np.ndarray, K: int) -> np.ndarray:
    """Map a (possibly class-subset) predict_proba to a dense [N, K] weight matrix."""
    proba = clf.predict_proba(F)
    W = np.zeros((F.shape[0], K))
    for j, cls in enumerate(clf.classes_):
        W[:, int(cls)] = proba[:, j]
    return W


def _fit_apply_fold(P_tr, y_tr, P_te, Xd_tr, Xd_te, K,
                    *, use_calibration, gate_inputs, model, seed):
    """P_tr/P_te: [n, K] raw expert scores. Returns (C_te [m,K], W_te [m,K])."""
    if use_calibration:
        cals = [IsotonicCalibrator().fit(P_tr[:, k], y_tr) for k in range(K)]
        C_tr = np.column_stack([cals[k].apply(P_tr[:, k]) for k in range(K)])
        C_te = np.column_stack([cals[k].apply(P_te[:, k]) for k in range(K)])
    else:
        C_tr, C_te = P_tr, P_te
    tgt = oracle_labels_n([C_tr[:, k] for k in range(K)], y_tr)
    parts_tr, parts_te = [], []
    if "expert" in gate_inputs:
        parts_tr.append(_expert_feats_n(C_tr)); parts_te.append(_expert_feats_n(C_te))
    if "desc" in gate_inputs and Xd_tr.shape[1] > 0:
        parts_tr.append(Xd_tr); parts_te.append(Xd_te)
    Ftr, Fte = np.column_stack(parts_tr), np.column_stack(parts_te)
    if len(np.unique(tgt)) < 2:                       # degenerate fold -> one-hot to majority
        W = np.zeros((C_te.shape[0], K)); W[:, int(tgt[0])] = 1.0
    else:
        clf = _make_gate(model, seed).fit(Ftr, tgt)
        W = _proba_to_weights(clf, Fte, K)
    return C_te, W


def _run(df, pred_cols, desc_cols, fold_iter, *, use_calibration, gate_inputs, model, seed):
    N, K = len(df), len(pred_cols)
    P = df[pred_cols].to_numpy(float)
    y = df["label"].astype(int).to_numpy()
    Xd = _impute(df[desc_cols].to_numpy(float)) if desc_cols else np.zeros((N, 0))
    C = np.zeros((N, K)); W = np.zeros((N, K))
    for fold in fold_iter:
        tr, te = fold[0], fold[1]
        C[te], W[te] = _fit_apply_fold(P[tr], y[tr], P[te], Xd[tr], Xd[te], K,
                                       use_calibration=use_calibration, gate_inputs=gate_inputs,
                                       model=model, seed=seed)
    return C, W


def crossfit(df, pred_cols, desc_cols, *, k=5, seed=42, use_calibration=True,
             gate_inputs="expert+desc", model="gbm"):
    return _run(df, pred_cols, desc_cols, list(kfold_indices(df, k=k, seed=seed)),
                use_calibration=use_calibration, gate_inputs=gate_inputs, model=model, seed=seed)


def lodo(df, pred_cols, desc_cols, *, seed=42, use_calibration=True,
         gate_inputs="expert+desc", model="gbm"):
    return _run(df, pred_cols, desc_cols, [(tr, te) for tr, te, _ in lodo_indices(df)],
                use_calibration=use_calibration, gate_inputs=gate_inputs, model=model, seed=seed)


def fixed_split(df, pred_cols, desc_cols, train_datasets, *, seed=42, use_calibration=True,
                gate_inputs="expert+desc", model="gbm"):
    tr_mask = df["dataset"].isin(set(train_datasets)).to_numpy()
    idx_tr, idx_all = np.where(tr_mask)[0], np.arange(len(df))
    C, W = _run(df, pred_cols, desc_cols, [(idx_tr, idx_all)], use_calibration=use_calibration,
                gate_inputs=gate_inputs, model=model, seed=seed)
    return C, W, ~tr_mask


def strategy_table(df, C, W, names, *, seed=42) -> dict[str, float]:
    """Macro V-AUC for each strategy. C [N,K] calibrated scores, W [N,K] gate weights."""
    y = df["label"].astype(int).to_numpy()
    K = C.shape[1]
    rng = np.random.default_rng(seed)
    out = {f"always_{names[k]}": macro_auc(df, C[:, k]) for k in range(K)}
    out["mean_fusion"] = macro_auc(df, C.mean(axis=1))
    out["gate_soft"] = macro_auc(df, (W * C).sum(axis=1))
    hard = np.argmax(W, axis=1)
    out["gate_hard"] = macro_auc(df, routed_scores_n([C[:, k] for k in range(K)], hard))
    # confidence routing: pick the most-confident calibrated expert per video
    conf_pick = np.argmax(np.abs(C - 0.5), axis=1)
    out["confidence_route"] = macro_auc(df, routed_scores_n([C[:, k] for k in range(K)], conf_pick))
    ov = oracle_labels_n([C[:, k] for k in range(K)], y)
    out["oracle_pervideo"] = macro_auc(df, routed_scores_n([C[:, k] for k in range(K)], ov))
    # per-dataset oracle
    choice = {}
    tmp = df.assign(**{f"_c{k}": C[:, k] for k in range(K)})
    for ds, gg in tmp.groupby("dataset"):
        yy = gg["label"].astype(int).to_numpy()
        choice[ds] = int(np.argmax([auc(gg[f"_c{k}"].to_numpy(), yy) for k in range(K)]))
    ds_idx = df["dataset"].map(choice).to_numpy()
    out["oracle_perdataset"] = macro_auc(df, routed_scores_n([C[:, k] for k in range(K)], ds_idx))
    rnd = rng.integers(0, K, size=len(df))
    out["random_route"] = macro_auc(df, routed_scores_n([C[:, k] for k in range(K)], rnd))
    return out
