import numpy as np
import pandas as pd
from routing.splits import kfold_indices, lodo_indices

def _df():
    rows = []
    for ds in ["A", "B"]:
        for lab in [0, 1]:
            for i in range(20):
                rows.append({"video_id": f"{ds}{lab}{i}", "dataset": ds, "label": lab})
    return pd.DataFrame(rows)

def test_kfold_covers_every_row_once_as_test():
    df = _df()
    seen = np.zeros(len(df), dtype=int)
    for tr, te in kfold_indices(df, k=5, seed=42):
        assert set(tr).isdisjoint(set(te))      # no leakage
        seen[te] += 1
    assert (seen == 1).all()                    # every row is test exactly once

def test_kfold_stratifies_dataset_and_label():
    df = _df()
    for _, te in kfold_indices(df, k=5, seed=42):
        sub = df.iloc[te]
        # each (dataset,label) stratum present in each fold (80 rows / 5 = 16; 4 per stratum)
        assert sub.groupby(["dataset", "label"]).size().min() >= 1

def test_lodo_holds_out_exactly_one_dataset():
    df = _df()
    folds = list(lodo_indices(df))
    assert len(folds) == 2
    for tr, te, held in folds:
        assert set(df.iloc[te]["dataset"]) == {held}
        assert held not in set(df.iloc[tr]["dataset"])
