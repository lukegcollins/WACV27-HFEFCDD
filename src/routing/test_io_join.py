import csv
from pathlib import Path

import pandas as pd

from routing.io_join import (
    coverage_report,
    join_experts,
    join_experts_n,
    load_expert_scores,
    _key_cols,
)

def _write(scores_dir: Path, dataset: str, rows):
    d = scores_dir / "per_dataset" / dataset
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "videos.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["video_id", "label", "prediction", "frame_count", "task"])
        for r in rows: w.writerow(r)

def test_load_and_join_intersection(tmp_path):
    vj = tmp_path / "vj"; dn = tmp_path / "dn"
    _write(vj, "A", [["v0", 1, 0.9, 64, "x"], ["v1", 0, 0.2, 64, "x"]])
    _write(dn, "A", [["v0", 1, 0.6, 32, "x"], ["v2", 0, 0.1, 32, "x"]])
    j = join_experts(load_expert_scores(vj), load_expert_scores(dn))
    # only v0 is in both
    assert list(j["video_id"]) == ["v0"]
    assert float(j.iloc[0]["p_vjepa"]) == 0.9
    assert float(j.iloc[0]["p_dinov3"]) == 0.6
    assert int(j.iloc[0]["label"]) == 1

def test_skips_empty_frame_and_keeps_int_label(tmp_path):
    # An empty (header-only) videos.csv must not promote label to object dtype
    # (which would break roc_auc_score downstream).
    vj = tmp_path / "vj"
    _write(vj, "A", [["v0", 1, 0.9, 64, "x"], ["v1", 0, 0.2, 64, "x"]])
    _write(vj, "EMPTY", [])
    out = load_expert_scores(vj)
    assert out["label"].dtype.kind in ("i", "u")   # integer, not object
    assert len(out) == 2
    assert set(out["dataset"]) == {"A"}            # EMPTY dataset skipped

def test_join_experts_n_intersection_of_all(tmp_path):
    a = tmp_path / "a"; b = tmp_path / "b"; c = tmp_path / "c"
    _write(a, "A", [["v0", 1, 0.9, 64, "x"], ["v1", 0, 0.2, 64, "x"]])
    _write(b, "A", [["v0", 1, 0.6, 32, "x"], ["v1", 0, 0.3, 32, "x"], ["v2", 0, 0.1, 32, "x"]])
    _write(c, "A", [["v0", 1, 0.7, 32, "x"], ["v1", 0, 0.25, 32, "x"]])
    j = join_experts_n({
        "vjepa": load_expert_scores(a),
        "dinov3": load_expert_scores(b),
        "fsfm": load_expert_scores(c),
    })
    assert list(j["video_id"]) == ["v0", "v1"]        # intersection of all three
    for col in ("p_vjepa", "p_dinov3", "p_fsfm"):
        assert col in j.columns
    assert float(j[j.video_id == "v0"]["p_fsfm"].iloc[0]) == 0.7
    assert "label" in j.columns and "label_r" not in j.columns


def test_paired_video_id_keeps_both_classes_but_collapses_same_label_dupes(tmp_path):
    # FFIW10K / IDForge case: a real (label 0) and its paired fake (label 1) share
    # ONE video_id, so the join must key on (dataset, video_id, label) to keep BOTH
    # (otherwise the dataset collapses to a single class and is dropped from macro
    # AUC). A genuine same-label duplicate (a real listed under two fake pairings)
    # must still collapse to one row.
    a = tmp_path / "a"; b = tmp_path / "b"
    _write(a, "FFIW", [["v0", 0, 0.2, 32, "x"], ["v0", 1, 0.8, 32, "x"],
                       ["dup", 0, 0.10, 32, "x"], ["dup", 0, 0.15, 32, "x"]])
    _write(b, "FFIW", [["v0", 0, 0.3, 32, "x"], ["v0", 1, 0.7, 32, "x"],
                       ["dup", 0, 0.40, 32, "x"], ["dup", 0, 0.45, 32, "x"]])
    la = load_expert_scores(a)
    assert sorted(la[la.video_id == "v0"]["label"]) == [0, 1]   # paired real+fake kept
    assert len(la[la.video_id == "dup"]) == 1                   # same-label dup collapsed
    j = join_experts_n({"vjepa": la, "dinov3": load_expert_scores(b)})
    ff = j[j.dataset == "FFIW"]
    assert sorted(ff[ff.video_id == "v0"]["label"]) == [0, 1]   # both classes survive the join
    assert ff["label"].nunique() == 2                           # dataset is evaluable
    # real aligns to real, fake to fake (no cross-label cartesian product)
    real = ff[(ff.video_id == "v0") & (ff.label == 0)].iloc[0]
    assert float(real["p_vjepa"]) == 0.2 and float(real["p_dinov3"]) == 0.3
    assert len(ff) == 3                                         # v0/0, v0/1, dup/0


def test_coverage_report_counts_scored_by_each_and_both():
    vj = pd.DataFrame({"dataset": ["A", "A", "B"], "video_id": ["v0", "v1", "v2"]})
    dn = pd.DataFrame({"dataset": ["A", "B"], "video_id": ["v0", "v2"]})
    joined = pd.DataFrame({"dataset": ["A"], "video_id": ["v0"]})   # only A intersected
    rep = coverage_report(vj, dn, joined).set_index("dataset")
    assert rep.loc["A", "n_vjepa"] == 2 and rep.loc["A", "n_dinov3"] == 1
    assert rep.loc["A", "n_both"] == 1
    assert rep.loc["B", "n_vjepa"] == 1 and rep.loc["B", "n_dinov3"] == 1
    assert rep.loc["B", "n_both"] == 0          # B absent from joined -> filled 0, int dtype


# ---- the source-video-id-reused-across-methods fix --------------------------
def _df(rows):
    return pd.DataFrame(rows)


def test_task_key_keeps_distinct_methods_sharing_a_video_id():
    # CDFv3-style: source id "00011" reused across two fake methods (distinct videos)
    rows = lambda pa, pb, pc: [
        {"dataset": "CDFv3", "video_id": "00011", "label": 1, "task": "FS_BLEND", "prediction": pa},
        {"dataset": "CDFv3", "video_id": "00011", "label": 1, "task": "TF_SAD", "prediction": pb},
        {"dataset": "CDFv3", "video_id": "00011", "label": 0, "task": "CR", "prediction": pc},
    ]
    j = join_experts_n({"x": _df(rows(0.8, 0.3, 0.2)), "y": _df(rows(0.7, 0.4, 0.1))})
    assert len(j) == 3                                    # both fakes + the real survive (not collapsed)
    assert set(j["task"]) == {"FS_BLEND", "TF_SAD", "CR"}
    fb = j[j.task == "FS_BLEND"].iloc[0]                  # right method's scores paired, not mismatched
    assert fb["p_x"] == 0.8 and fb["p_y"] == 0.7


def test_legacy_key_used_when_task_absent():
    a = _df([{"dataset": "D", "video_id": "v", "label": 1, "prediction": 0.6}])
    assert _key_cols(a) == ["dataset", "video_id", "label"]
    j = join_experts_n({"x": a, "y": _df([{"dataset": "D", "video_id": "v", "label": 1, "prediction": 0.5}])})
    assert len(j) == 1 and j.iloc[0]["p_x"] == 0.6


def test_missing_method_drops_cannot_silently_mispair():
    # if an expert lacks a method, that method drops (inner join) -- never pairs a
    # FS_BLEND score with a TF_SAD one
    a = _df([{"dataset": "C", "video_id": "1", "label": 1, "task": "FS_BLEND", "prediction": 0.9},
             {"dataset": "C", "video_id": "1", "label": 1, "task": "TF_SAD", "prediction": 0.1}])
    b = _df([{"dataset": "C", "video_id": "1", "label": 1, "task": "FS_BLEND", "prediction": 0.8}])
    j = join_experts_n({"x": a, "y": b})
    assert len(j) == 1 and j.iloc[0]["task"] == "FS_BLEND"
