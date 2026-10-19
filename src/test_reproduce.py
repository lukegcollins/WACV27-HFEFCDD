"""Tier A: the released analysis code, run on the shipped per-video scores, gives back the shipped analysis outputs."""

import json
import math
import os

import pytest

import reproduce
from conftest import REPO

SHIPPED_OP = REPO / "results" / "analysis" / "operating_points_dfdm_alias" / "operating_points.json"
# per-seed cells of one LOFO block: rank 3 metrics x 5 combiners, calibration 14, video-weighted rank 15, AURC 5,
# plus the best-single name
LOFO_SEED_CELLS = 15 + 14 + 15 + 5 + 1
RUN_SLOW = os.environ.get("TIER_A") == "1"


def test_canary_recompute(tmp_path):
    """Seed 42 under LOFO, recomputed from the shipped scores, equals the seed-42 cells of the shipped output."""
    out = tmp_path / "canary"
    # the pooled bootstrap CIs need all three seeds, so they cannot match here; 20 resamples keep the run short
    reproduce.run_module("routing.run_operating_points", "--seeds", "42", "--protocols", "lofo",
                         "--n-boot", "20", "--out", str(out))
    got = reproduce.seed_cells(json.loads((out / "operating_points.json").read_text()), 42)
    want = reproduce.seed_cells(json.loads(SHIPPED_OP.read_text()), 42, protocols=("lofo",))
    assert len(want) == LOFO_SEED_CELLS
    assert sorted(got) == sorted(want)
    assert reproduce.diff_json(want, got) == []


def test_diff_json_tolerance():
    """Numbers agree at abs <= 1e-9 and NaN equals NaN; anything else must be equal; every difference is named."""
    want = {"a": 0.5, "b": [1, 2.0], "c": "x", "d": True, "e": math.nan}
    assert reproduce.diff_json(want, {"a": 0.5 + 5e-10, "b": [1, 2.0], "c": "x", "d": True, "e": math.nan}) == []
    keys = [k for k, _, _ in reproduce.diff_json(want, {"a": 0.5 + 2e-9, "b": [1], "c": "y", "d": 1, "f": 0})]
    assert keys == ["a", "b", "c", "d", "e", "f"]


def test_every_shipped_output_is_accounted_for():
    """Each shipped analysis or probe directory is either recomputed by an entry or listed with what it needs."""
    shipped = {p.name for root in ("analysis", "probe") for p in (REPO / "results" / root).iterdir() if p.is_dir()}
    recomputed = {e.name for e in reproduce.ENTRIES}
    listed = set(reproduce.NOT_RECOMPUTED)
    assert recomputed <= shipped
    assert shipped <= recomputed | listed, sorted(shipped - recomputed - listed)
    # an entry that compares only part of its output says which part and why
    for e in reproduce.ENTRIES:
        for name in e.partial:
            assert e.partial[name][1], (e.name, name)


def test_ignore_list_is_volatile_only():
    """The ignore list holds only fields that record where or when a run happened, each with a reason."""
    for (entry, name, key), reason in reproduce.IGNORE.items():
        assert entry in {e.name for e in reproduce.ENTRIES}
        assert reason and any(w in reason for w in ("path", "time", "host")), (entry, name, key)


@pytest.mark.slow
@pytest.mark.skipif(not RUN_SLOW, reason="full Tier A recompute (about an hour of CPU); run with TIER_A=1 uv run "
                    "pytest -m slow src/test_reproduce.py")
def test_reproduce_equals_shipped(tmp_path):
    """Every entry, recomputed from the shipped scores, equals its shipped output."""
    for entry in reproduce.ENTRIES:
        diffs = reproduce.reproduce(entry.name, tmp_path)
        assert diffs and all(not keys for keys in diffs.values()), (entry.name, diffs)
