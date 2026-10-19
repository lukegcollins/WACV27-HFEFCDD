"""Per-expert score calibration.

Routing mixes scores from two experts into one AUC; AUC is rank-based, so
the experts' score scales must be reconciled or routing can corrupt the
ranking. We fit one isotonic map per expert on TRAIN folds only.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression


class IsotonicCalibrator:
    def __init__(self) -> None:
        self._iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        self._fitted = False

    def fit(self, raw: np.ndarray, labels: np.ndarray) -> "IsotonicCalibrator":
        self._iso.fit(np.asarray(raw, dtype=float), np.asarray(labels, dtype=float))
        self._fitted = True
        return self

    def apply(self, raw: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("IsotonicCalibrator.apply called before fit")
        return np.asarray(self._iso.predict(np.asarray(raw, dtype=float)), dtype=float)
