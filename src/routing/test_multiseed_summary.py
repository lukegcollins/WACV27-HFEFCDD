"""Tests for the cross-seed routing summary (run_multiseed_summary).

The aggregator answers the reviewers' "stats rigor" demand: seed-variance error
bars on the headline routing metrics. Two pieces carry real correctness risk and
are unit-tested here:

  * ``expert_dirs_for_seed`` -- the retrained experts (dinov3, vjepa, freq) vary by
    training seed, but FSFM is FROZEN so its single scoring is reused for EVERY
    seed. Getting this wrong silently averages the wrong scores.
  * ``aggregate`` -- mean / sample-std / value-collection across seeds, NaN/None safe.
"""
from __future__ import annotations

from routing import run_multiseed_summary as ms


def test_expert_dirs_for_seed_freezes_fsfm():
    """For a non-42 seed: the three retrained experts use that seed's scores, but
    FSFM (frozen) always reuses its fsfm_seed scoring -- never s137."""
    dirs = ms.expert_dirs_for_seed("ROOT", seed=137, fsfm_seed=42)
    assert dirs["dinov3"].name == "dinov3--32FA_s137"
    assert dirs["vjepa"].name == "vjepa--32FC_s137"
    assert dirs["freq"].name == "freq--32FA_s137"
    # the decisive guard: FSFM stays at its frozen scoring regardless of `seed`
    assert dirs["fsfm"].name == "fsfm--32FA_s42"
    assert str(dirs["dinov3"].parent) == "ROOT"


def test_ks_for_derives_k_range_from_expert_count():
    # default 4-expert run is unchanged; the 5th expert (xclip) extends K to 5
    assert ms.ks_for(["vjepa", "dinov3", "fsfm", "freq"]) == (2, 3, 4)
    assert ms.ks_for(["vjepa", "dinov3", "fsfm", "freq", "xclip"]) == (2, 3, 4, 5)


def test_expert_dirs_for_seed_includes_xclip_unfrozen():
    """The opt-in 5th expert (xclip @ 32XC) is retrained per-seed (NOT frozen like
    FSFM), so a non-42 seed must point at that seed's xclip scoring."""
    dirs = ms.expert_dirs_for_seed(
        "ROOT", seed=137, fsfm_seed=42,
        experts=["vjepa", "dinov3", "fsfm", "freq", "xclip"])
    assert dirs["xclip"].name == "xclip--32XC_s137"
    assert dirs["fsfm"].name == "fsfm--32FA_s42"      # frozen unchanged


def test_aggregate_mean_std_over_seeds():
    """mean + sample std (ddof=1) + n + preserved per-seed values."""
    a = ms.aggregate([0.90, 1.00, 1.10])
    assert abs(a["mean"] - 1.00) < 1e-9
    assert abs(a["std"] - 0.10) < 1e-9          # sample std of {.9,1,1.1}
    assert a["n"] == 3
    assert a["values"] == [0.90, 1.00, 1.10]


def test_aggregate_drops_none_and_single_value_std_zero():
    """None entries are dropped; a single surviving value has std 0.0 (not NaN)."""
    a = ms.aggregate([0.5, None])
    assert a["n"] == 1
    assert a["std"] == 0.0
    assert a["mean"] == 0.5
