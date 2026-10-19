import numpy as np
import pandas as pd
from routing.oracle import (
    oracle_labels, routed_scores, baseline_table, disagreement,
    oracle_labels_n, routed_scores_n, baseline_table_n,
)

def _toy():
    # 4 videos. vjepa nails videos 0,1 (fakes); dinov3 nails 2,3 (reals).
    return pd.DataFrame({
        "video_id": ["v0", "v1", "v2", "v3"],
        "dataset":  ["A", "A", "A", "A"],
        "label":    [1, 1, 0, 0],
        "p_vjepa":  [0.9, 0.8, 0.7, 0.6],   # bad on reals
        "p_dinov3": [0.4, 0.3, 0.1, 0.2],   # bad on fakes
    })

def test_oracle_label_picks_lower_loss_expert():
    df = _toy()
    lab = oracle_labels(df["p_vjepa"].to_numpy(), df["p_dinov3"].to_numpy(), df["label"].to_numpy())
    # fakes -> vjepa (1), reals -> dinov3 (0)
    assert list(lab) == [1, 1, 0, 0]

def test_routed_scores_uses_chosen_expert():
    df = _toy()
    choose_vjepa = np.array([1, 1, 0, 0])
    s = routed_scores(df["p_vjepa"].to_numpy(), df["p_dinov3"].to_numpy(), choose_vjepa)
    assert list(s) == [0.9, 0.8, 0.1, 0.2]

def test_baseline_table_has_expected_keys():
    df = _toy()
    bt = baseline_table(df, pred_col_vjepa="p_vjepa", pred_col_dinov3="p_dinov3")
    for k in ["always_vjepa", "always_dinov3", "oracle_pervideo", "oracle_perdataset", "random_route"]:
        assert k in bt
    assert bt["oracle_pervideo"] >= max(bt["always_vjepa"], bt["always_dinov3"]) - 1e-9

def test_disagreement_counts_split_decisions():
    df = _toy()
    d = disagreement(df, thresh=0.5)
    # at 0.5: vjepa calls all fake; dinov3 calls all real -> exactly one correct on every video
    assert d["exactly_one_correct"] == 4


# ---- N-expert (>=3) oracle generalisation --------------------------------

def _toy3():
    # 6 videos, 3 experts; each expert is decisively best on a distinct pair.
    return pd.DataFrame({
        "video_id": [f"v{i}" for i in range(6)],
        "dataset":  ["A"] * 6,
        "label":    [1, 1, 0, 0, 1, 0],
        "pA": [0.90, 0.90, 0.50, 0.50, 0.50, 0.50],   # nails fakes v0,v1
        "pB": [0.50, 0.50, 0.10, 0.10, 0.50, 0.50],   # nails reals v2,v3
        "pC": [0.50, 0.50, 0.50, 0.50, 0.95, 0.05],   # nails v4 (fake), v5 (real)
    })

def test_oracle_labels_n_picks_lowest_loss_expert():
    df = _toy3()
    preds = [df["pA"].to_numpy(), df["pB"].to_numpy(), df["pC"].to_numpy()]
    idx = oracle_labels_n(preds, df["label"].to_numpy())
    assert list(idx) == [0, 0, 1, 1, 2, 2]

def test_routed_scores_n_gathers_chosen_expert():
    df = _toy3()
    preds = [df["pA"].to_numpy(), df["pB"].to_numpy(), df["pC"].to_numpy()]
    s = routed_scores_n(preds, np.array([0, 0, 1, 1, 2, 2]))
    assert list(s) == [0.90, 0.90, 0.10, 0.10, 0.95, 0.05]

def test_baseline_table_n_oracle_beats_best_single():
    df = _toy3()
    bt = baseline_table_n(df, ["pA", "pB", "pC"], ["A", "B", "C"])
    for k in ["always_A", "always_B", "always_C", "oracle_pervideo",
              "oracle_perdataset", "random_route", "best_single",
              "headroom_pervideo_pp"]:
        assert k in bt
    assert bt["oracle_pervideo"] >= bt["best_single"] - 1e-9
    # the per-video oracle separates this toy perfectly
    assert bt["oracle_pervideo"] == 1.0

def test_baseline_table_n_matches_2expert_table():
    # N-expert path must reduce to the legacy 2-expert numbers exactly.
    df = _toy()
    legacy = baseline_table(df, pred_col_vjepa="p_vjepa", pred_col_dinov3="p_dinov3")
    n = baseline_table_n(df, ["p_vjepa", "p_dinov3"], ["vjepa", "dinov3"])
    assert abs(n["oracle_pervideo"] - legacy["oracle_pervideo"]) < 1e-9
    assert abs(n["oracle_perdataset"] - legacy["oracle_perdataset"]) < 1e-9
    assert abs(n["always_vjepa"] - legacy["always_vjepa"]) < 1e-9
