"""Video-level cross-fit and leave-one-dataset-out splitters.

Cross-fit gives every video an out-of-fold routed prediction (no test
probing); stratifying by dataset x label keeps fold composition balanced.
"""
from __future__ import annotations

from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold


def kfold_indices(df: pd.DataFrame, k: int = 5, seed: int = 42
                  ) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_idx, test_idx) positional arrays, stratified by dataset x label."""
    strata = (df["dataset"].astype(str) + "|" + df["label"].astype(str)).to_numpy()
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    dummy_x = np.zeros(len(df))
    for tr, te in skf.split(dummy_x, strata):
        yield tr, te


def lodo_indices(df: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray, str]]:
    """Yield (train_idx, test_idx, held_out_dataset) for each dataset."""
    pos = np.arange(len(df))
    ds = df["dataset"].to_numpy()
    for held in sorted(pd.unique(ds)):
        te = pos[ds == held]
        tr = pos[ds != held]
        yield tr, te, held
