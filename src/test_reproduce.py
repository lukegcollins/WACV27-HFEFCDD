"""Tier A: the released analysis code, run on the shipped per-video scores, gives back the shipped analysis outputs."""

import json
import math
import shutil
import sys

import pytest

import reproduce
from conftest import REPO, RUN_TIER_A, TIER_A_REASON

sys.path.insert(0, str(REPO / "src" / "tables"))
import aurc_ties  # noqa: E402

SHIPPED_OP = REPO / "results" / "analysis" / "operating_points_dfdm_alias" / "operating_points.json"
# per-seed cells of one LOFO block: rank 3 metrics x 5 combiners, calibration 14, video-weighted rank 15, AURC 5,
# plus the best-single name
LOFO_SEED_CELLS = 15 + 14 + 15 + 5 + 1


def test_canary_recompute(tmp_path):
    """Seed 42 under LOFO, recomputed from the shipped scores, equals the seed-42 cells of the shipped output.

    Every cell is compared exactly except the five AURC cells. AURC orders videos by confidence, and the released
    code orders tied confidences with NumPy's default sort, whose order for ties follows the CPU's SIMD dispatch; the
    best single expert's scores are saturated, so its AURC moves with the machine. For those five cells the shipped
    value and the value recomputed here must lie in the range over all tie orders of the same inputs.
    """
    # the pooled bootstrap CIs need all three seeds, so they cannot match here; 20 resamples keep the run short
    captured = aurc_ties.seed42_captured(tmp_path / "canary")
    got = reproduce.seed_cells(json.loads((tmp_path / "canary" / "operating_points.json").read_text()), 42)
    want = reproduce.seed_cells(json.loads(SHIPPED_OP.read_text()), 42, protocols=("lofo",))
    assert len(want) == LOFO_SEED_CELLS
    assert sorted(got) == sorted(want)
    aurc_keys = {f"lofo.robustness.aurc.{c}" for c in captured}
    assert aurc_keys == {k for k in want if ".aurc." in k}
    assert reproduce.diff_json({k: v for k, v in want.items() if k not in aurc_keys},
                               {k: v for k, v in got.items() if k not in aurc_keys}) == []
    for name, (conf, correct) in captured.items():
        lo, hi = aurc_ties.aurc_tie_bounds(conf, correct)
        key = f"lofo.robustness.aurc.{name}"
        for label, value in (("shipped", want[key]), ("recomputed", got[key])):
            assert lo - 1e-12 <= value <= hi + 1e-12, f"{key} {label} {value} outside [{lo}, {hi}]"


def test_diff_json_tolerance():
    """Numbers agree at abs <= 1e-9 and NaN equals NaN; ints and floats, and bools and numbers, never agree."""
    want = {"a": 0.5, "b": [1, 2.0], "c": "x", "d": True, "e": math.nan}
    assert reproduce.diff_json(want, {"a": 0.5 + 5e-10, "b": [1, 2.0], "c": "x", "d": True, "e": math.nan}) == []
    keys = [k for k, _, _ in reproduce.diff_json(want, {"a": 0.5 + 2e-9, "b": [1], "c": "y", "d": 1, "f": 0})]
    assert keys == ["a", "b", "c", "d", "e", "f"]
    assert [k for k, _, _ in reproduce.diff_json({"n": 1}, {"n": 1.0})] == ["n"]
    assert [k for k, _, _ in reproduce.diff_json({"n": 1.0}, {"n": 1})] == ["n"]
    assert [k for k, _, _ in reproduce.diff_json({"n": 0}, {"n": False})] == ["n"]


def test_diff_text_line_endings():
    """Text is equal only when it is identical: line endings and the final newline count."""
    assert reproduce.diff_text("a\nb\n", "a\nb\n") == []
    assert [k for k, _, _ in reproduce.diff_text("a\nb\n", "a\nc\n")] == ["line 2"]
    assert [k for k, _, _ in reproduce.diff_text("a\nb\n", "a\r\nb\r\n")] == ["line endings"]
    assert [k for k, _, _ in reproduce.diff_text("a\nb\n", "a\nb")] == ["line endings"]


def test_compare_guards(tmp_path):
    """An unexpected recomputed subdirectory is a difference, and a missing partial marker is a ValueError."""
    entry = reproduce.BY_NAME["winner_ceiling_k4_dfdm_alias"]
    got = tmp_path / entry.name
    shutil.copytree(entry.shipped_dir(), got)
    assert all(not r.diffs for r in reproduce.compare(entry, tmp_path).values())
    (got / "stray").mkdir()
    assert reproduce.compare(entry, tmp_path)["stray/"].diffs
    entry = reproduce.Entry(entry.name, entry.module, entry.args, entry.source,
                            partial={"winner_ceiling.md": ("## not there", "test")})
    (got / "stray").rmdir()
    with pytest.raises(ValueError, match="winner_ceiling.md"):
        reproduce.compare(entry, tmp_path)


def test_every_shipped_output_is_accounted_for():
    """Each shipped analysis or probe directory is either recomputed by an entry or listed with what it needs."""
    results = REPO / "results"
    shipped = {p.name for root in ("analysis", "probe") for p in (results / root).iterdir() if p.is_dir()}
    recomputed = {e.shipped_dir().relative_to(results).parts[1] for e in reproduce.ENTRIES}
    listed = reproduce.NOT_RECOMPUTED_DIRS
    assert all(any(k.startswith(d) for k in reproduce.NOT_RECOMPUTED) for d in listed)
    assert recomputed <= shipped
    assert shipped <= recomputed | listed, sorted(shipped - recomputed - listed)
    for e in reproduce.ENTRIES:
        assert e.shipped_dir().is_dir(), e.name
        # an entry that compares only part of its output says which part and why
        for name in e.partial:
            assert e.partial[name][1], (e.name, name)


def test_ignore_list_is_volatile_only():
    """The ignore list holds only fields that record where or when a run happened, each with a reason."""
    for (entry, name, key), reason in reproduce.IGNORE.items():
        assert entry in reproduce.BY_NAME
        assert reason and any(w in reason for w in ("path", "time", "host")), (entry, name, key)


@pytest.mark.slow
@pytest.mark.skipif(not RUN_TIER_A, reason=TIER_A_REASON)
def test_reproduce_equals_shipped(tmp_path):
    """Every entry, recomputed from the shipped scores, equals its shipped output."""
    for entry in reproduce.ENTRIES:
        diffs = reproduce.reproduce(entry.name, tmp_path)
        assert diffs and all(not keys for keys in diffs.values()), (entry.name, diffs)
