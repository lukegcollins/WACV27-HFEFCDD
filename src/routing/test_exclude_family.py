"""Tests for the --exclude-family option shared by run_operating_points,
run_leakage_table and run_tail_robustness.

Rows whose family_of(dataset) is excluded are dropped from the joined per-video
table before any fold is built; the default (no exclusion) must not change output.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from routing import run_operating_points as op
from routing import run_leakage_table as lk
from routing import run_tail_robustness as tr


def _frame(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for ds, n in [("FF-DF-C23", 12), ("FF-NT-C23", 12), ("FF-ORIGINAL-C23", 12),
                  ("CDFv1", 16), ("CDFv3", 16), ("DFDC", 20), ("KoDF-BM", 20), ("DeFo", 20)]:
        for i in range(n):
            lab = i % 2
            rows.append({"dataset": ds, "task": "t", "video_id": f"{ds}_{i}", "label": lab,
                         **{f"p_{k}": float(np.clip(0.5 + (lab - 0.5) * 0.4 + rng.normal(0, 0.25), 0, 1))
                            for k in op.CANON}})
    return pd.DataFrame(rows)


def test_drop_families_removes_every_member_and_resets_index():
    df = _frame()
    out = op.drop_families(df, ["FFpp"])
    assert not (out["dataset"].map(op.family_of) == "FFpp").any()
    assert len(out) == len(df) - 36
    assert out.index.tolist() == list(range(len(out)))


def test_drop_families_default_is_identity():
    df = _frame()
    assert op.drop_families(df, None) is df
    assert op.drop_families(df, []) is df


def test_drop_families_unknown_family_raises():
    with pytest.raises(ValueError):
        op.drop_families(_frame(), ["NoSuchFamily"])


@pytest.mark.parametrize("proto", ["crossfit", "lodo", "lofo"])
def test_excluded_rows_absent_from_every_fold(proto):
    df = op.drop_families(_frame(), ["FFpp"])
    ffpp_ids = set(_frame().loc[_frame()["dataset"].str.startswith("FF-"), "video_id"])
    kept_ids = set(df["video_id"])
    assert not (ffpp_ids & kept_ids)
    for tr_idx, te_idx in op.folds_for(df, proto, 42):
        assert max(tr_idx.max(), te_idx.max()) < len(df)
        assert not (ffpp_ids & set(df["video_id"].iloc[np.r_[tr_idx, te_idx]]))


def test_lofo_has_one_fold_fewer():
    df = _frame()
    full = op.folds_for(df, "lofo", 42)
    ex = op.folds_for(op.drop_families(df, ["FFpp"]), "lofo", 42)
    assert len(ex) == len(full) - 1


def _write_scores(monkeypatch, df):
    monkeypatch.setattr(op, "load_expert_scores", lambda d: d)
    monkeypatch.setattr(op, "join_experts_n", lambda dct: df.copy())


def _run_main(monkeypatch, tmp_path, name, extra):
    df = _frame()
    monkeypatch.setattr(op, "load_expert_scores", lambda d: d)
    monkeypatch.setattr(op, "join_experts_n", lambda dct: df.copy())
    out = tmp_path / name
    argv = ["run_operating_points", "--seeds", "42", "--n-boot", "20", "--out", str(out),
            "--scores-root", str(tmp_path), *extra]
    monkeypatch.setattr("sys.argv", argv)
    assert op.main() == 0
    return (out / "operating_points.json").read_text()


def test_default_output_byte_identical_with_empty_flag(monkeypatch, tmp_path, capsys):
    a = _run_main(monkeypatch, tmp_path, "a", [])
    b = _run_main(monkeypatch, tmp_path, "b", [])
    assert a == b
    assert "excluded_families" not in json.loads(a)


def test_operating_points_with_exclusion_records_it_and_drops_family(monkeypatch, tmp_path, capsys):
    full = json.loads(_run_main(monkeypatch, tmp_path, "full", []))
    ex = json.loads(_run_main(monkeypatch, tmp_path, "ex", ["--exclude-family", "FFpp"]))
    assert ex["excluded_families"] == ["FFpp"]
    assert ex["by_protocol"]["lofo"]["robustness"]["micro"] != full["by_protocol"]["lofo"]["robustness"]["micro"]


def test_leakage_table_checks_recorded_exclusion(tmp_path):
    d = {"seeds": [42], "excluded_families": ["FFpp"], "by_protocol": {}}
    inp = tmp_path / "in.json"; inp.write_text(json.dumps(d))
    assert lk.check_exclusions(d, ["FFpp"]) == ["FFpp"]
    with pytest.raises(ValueError):
        lk.check_exclusions(d, [])
    with pytest.raises(ValueError):
        lk.check_exclusions({"seeds": [42], "by_protocol": {}}, ["FFpp"])
    assert lk.check_exclusions({"seeds": [42], "by_protocol": {}}, None) == []


def test_tail_load_seed_drops_family(monkeypatch):
    df = _frame()
    monkeypatch.setattr(tr, "load_expert_scores", lambda d: d)
    monkeypatch.setattr(tr, "join_experts_n", lambda dct: df.copy())
    kept = tr.load_seed("x", 42, 42, exclude_families=["FFpp"])
    assert not (kept["dataset"].map(op.family_of) == "FFpp").any()
    assert len(tr.load_seed("x", 42, 42)) == len(df)
