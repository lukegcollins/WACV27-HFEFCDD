"""Scalar metric helpers shared by the oracle and winner-analysis code."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Video-level ROC-AUC. Returns 0.5 if only one class is present."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return 0.5
    return float(roc_auc_score(labels, np.asarray(scores)))


def bce(probs: np.ndarray, labels: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Elementwise binary cross-entropy (per-video loss)."""
    p = np.clip(np.asarray(probs, dtype=float), eps, 1 - eps)
    y = np.asarray(labels, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Equal error rate."""
    labels = np.asarray(labels)
    if len(np.unique(labels)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, np.asarray(scores))
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2)
