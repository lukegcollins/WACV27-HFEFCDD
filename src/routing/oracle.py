"""Per-video routing oracle, baselines, and disagreement analysis.

oracle_labels(): per video, choose the expert with lower BCE (the practical
upper-bound proxy; AUC is rank-based so this is approximate, not provably
optimal). routed_scores(): assemble the mixed score vector. baseline_table():
macro-over-datasets AUC for always-X, per-video oracle, per-dataset oracle,
and random routing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from routing.metrics import auc, bce


def oracle_labels(p_vjepa: np.ndarray, p_dinov3: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """1 => route to V-JEPA, 0 => route to DINOv3 (lower per-video BCE wins)."""
    lv = bce(p_vjepa, labels)
    ld = bce(p_dinov3, labels)
    return (lv <= ld).astype(int)


def routed_scores(p_vjepa: np.ndarray, p_dinov3: np.ndarray, choose_vjepa: np.ndarray) -> np.ndarray:
    choose_vjepa = np.asarray(choose_vjepa).astype(bool)
    return np.where(choose_vjepa, np.asarray(p_vjepa), np.asarray(p_dinov3))


def oracle_labels_n(preds: list[np.ndarray], labels: np.ndarray) -> np.ndarray:
    """N-expert generalisation of oracle_labels.

    Given a list of K per-video score vectors, return the index 0..K-1 of the
    expert with the lowest per-video BCE (the per-video oracle winner). Ties
    resolve to the lowest index (np.argmin), matching the 2-expert `<=` rule.
    """
    losses = np.column_stack([bce(np.asarray(p), labels) for p in preds])  # (N, K)
    return np.argmin(losses, axis=1)


def routed_scores_n(preds: list[np.ndarray], choice_idx: np.ndarray) -> np.ndarray:
    """Gather, per video, the score of the chosen expert (choice_idx in 0..K-1)."""
    P = np.column_stack([np.asarray(p) for p in preds])  # (N, K)
    idx = np.asarray(choice_idx).astype(int)
    return P[np.arange(len(idx)), idx]


def _macro_auc(df: pd.DataFrame, score: np.ndarray) -> float:
    """Mean over datasets of per-dataset video-AUC (matches AI4MFDD macro)."""
    tmp = df.copy()
    tmp["_s"] = score
    per_ds = [auc(g["_s"].to_numpy(), g["label"].to_numpy()) for _, g in tmp.groupby("dataset")]
    return float(np.mean(per_ds)) if per_ds else 0.5


def baseline_table(df: pd.DataFrame, *, pred_col_vjepa: str, pred_col_dinov3: str,
                   seed: int = 42) -> dict[str, float]:
    pv = df[pred_col_vjepa].to_numpy()
    pd_ = df[pred_col_dinov3].to_numpy()
    y = df["label"].to_numpy()

    always_v = _macro_auc(df, pv)
    always_d = _macro_auc(df, pd_)

    # per-video oracle
    ov = oracle_labels(pv, pd_, y)
    oracle_pv = _macro_auc(df, routed_scores(pv, pd_, ov))

    # per-dataset oracle: pick the better single expert per dataset
    per_ds_choice = {}
    for ds, g in df.groupby("dataset"):
        a_v = auc(g[pred_col_vjepa].to_numpy(), g["label"].to_numpy())
        a_d = auc(g[pred_col_dinov3].to_numpy(), g["label"].to_numpy())
        per_ds_choice[ds] = a_v >= a_d
    choose_v_ds = df["dataset"].map(per_ds_choice).to_numpy()
    oracle_pds = _macro_auc(df, routed_scores(pv, pd_, choose_v_ds))

    # random routing at the oracle's V-JEPA rate (control)
    rng = np.random.default_rng(seed)
    rate = float(ov.mean())
    rnd = (rng.uniform(size=len(df)) < rate).astype(int)
    random_route = _macro_auc(df, routed_scores(pv, pd_, rnd))

    return {
        "always_vjepa": always_v,
        "always_dinov3": always_d,
        "oracle_pervideo": oracle_pv,
        "oracle_perdataset": oracle_pds,
        "random_route": random_route,
        "headroom_pervideo_pp": (oracle_pv - max(always_v, always_d)) * 100.0,
    }


def baseline_table_n(df: pd.DataFrame, pred_cols: list[str],
                     names: list[str] | None = None, *, seed: int = 42) -> dict[str, float]:
    """N-expert generalisation of baseline_table (for >=3 frozen experts).

    Reports always-<name> macro video-AUC per expert, the per-video oracle
    (argmin per-video BCE), the per-dataset oracle (best single expert by AUC
    within each dataset), a uniform-random-routing control, and headroom over
    the best single expert. Reduces exactly to baseline_table for K=2.
    """
    names = names or list(pred_cols)
    preds = [df[c].to_numpy() for c in pred_cols]
    y = df["label"].to_numpy()

    out: dict[str, float] = {}
    for nm, p in zip(names, preds):
        out[f"always_{nm}"] = _macro_auc(df, p)
    best_single = max(out[f"always_{nm}"] for nm in names)

    # per-video oracle
    ov = oracle_labels_n(preds, y)
    oracle_pv = _macro_auc(df, routed_scores_n(preds, ov))

    # per-dataset oracle: pick the best-AUC expert within each dataset
    per_ds_choice: dict[str, int] = {}
    for ds, g in df.groupby("dataset"):
        yy = g["label"].to_numpy()
        per_ds_choice[ds] = int(np.argmax([auc(g[c].to_numpy(), yy) for c in pred_cols]))
    ds_idx = df["dataset"].map(per_ds_choice).to_numpy()
    oracle_pds = _macro_auc(df, routed_scores_n(preds, ds_idx))

    # uniform-random routing control
    rng = np.random.default_rng(seed)
    rnd = rng.integers(0, len(preds), size=len(df))
    random_route = _macro_auc(df, routed_scores_n(preds, rnd))

    out.update({
        "best_single": best_single,
        "oracle_pervideo": oracle_pv,
        "oracle_perdataset": oracle_pds,
        "random_route": random_route,
        "headroom_pervideo_pp": (oracle_pv - best_single) * 100.0,
        "headroom_perdataset_pp": (oracle_pds - best_single) * 100.0,
    })
    return out


def disagreement(df: pd.DataFrame, *, thresh: float = 0.5,
                 pred_col_vjepa: str = "p_vjepa", pred_col_dinov3: str = "p_dinov3") -> dict[str, int]:
    y = df["label"].to_numpy()
    v_correct = ((df[pred_col_vjepa].to_numpy() >= thresh).astype(int) == y)
    d_correct = ((df[pred_col_dinov3].to_numpy() >= thresh).astype(int) == y)
    return {
        "both_correct": int(np.sum(v_correct & d_correct)),
        "both_wrong": int(np.sum(~v_correct & ~d_correct)),
        "exactly_one_correct": int(np.sum(v_correct ^ d_correct)),
        "n": int(len(df)),
    }
