"""Tests for Tier-0 statistical-rigor helpers (cluster-bootstrap CIs, paired
deltas, micro-AUC). Cluster = dataset: macro-AUC is a mean over per-dataset AUCs,
so the dataset is the resampling unit reviewers care about.
"""
import numpy as np
import pytest

from routing.tier0_stats import (
    macro_auc,
    micro_auc,
    cluster_bootstrap_ci,
    paired_delta_ci,
    all_wrong_rate,
    tost_equivalence,
    mde_from_boot,
    se_from_ci,
    tost_normal,
)


# --------------------------- all-wrong rate (BlindSpotGain) --------------------------- #
def test_all_wrong_rate_every_expert_wrong_on_both_videos():
    labels = np.array([1, 0])
    e1 = np.array([0.2, 0.8])  # both wrong (pred 0 for label1, pred 1 for label0)
    e2 = np.array([0.1, 0.9])  # both wrong
    e3 = np.array([0.3, 0.7])  # both wrong
    assert all_wrong_rate([e1, e2, e3], labels) == pytest.approx(1.0)


def test_all_wrong_rate_drops_when_one_expert_rescues_a_video():
    labels = np.array([1, 0])
    e1 = np.array([0.9, 0.8])  # video0 now CORRECT (>=.5 == label1)
    e2 = np.array([0.1, 0.9])  # both wrong
    e3 = np.array([0.3, 0.7])  # both wrong
    # video0 rescued by e1 -> only video1 is all-wrong -> rate 0.5
    assert all_wrong_rate([e1, e2, e3], labels) == pytest.approx(0.5)


def test_all_wrong_rate_monotonically_non_increasing_when_adding_expert():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=200)
    preds = [rng.uniform(size=200) for _ in range(4)]
    rates = [all_wrong_rate(preds[:k], labels) for k in range(1, 5)]
    # adding an expert can only rescue (never un-rescue) a video
    assert all(rates[i + 1] <= rates[i] + 1e-12 for i in range(len(rates) - 1))


def _toy(n_ds=5, per=40, seed=0):
    """Build a toy frame: n_ds datasets, `per` videos each, balanced labels."""
    rng = np.random.default_rng(seed)
    datasets, labels = [], []
    for d in range(n_ds):
        datasets += [f"ds{d}"] * per
        labels += [0] * (per // 2) + [1] * (per // 2)
    return np.array(datasets), np.array(labels)


# --------------------------- micro / macro --------------------------- #
def test_micro_auc_perfect_separation_is_one():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert micro_auc(scores, labels) == pytest.approx(1.0)


def test_macro_auc_is_mean_of_per_dataset_auc():
    # ds0 perfectly separated (AUC 1.0); ds1 reversed (AUC 0.0) -> macro 0.5.
    datasets = np.array(["ds0", "ds0", "ds1", "ds1"])
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.9, 0.9, 0.1])
    assert macro_auc(scores, labels, datasets) == pytest.approx(0.5)


def test_macro_and_micro_differ_under_imbalanced_dataset_sizes():
    # A huge easy dataset + a small hard one: micro (pooled) is dominated by the
    # big one; macro weights both equally -> they must differ.
    datasets = np.array(["big"] * 100 + ["small"] * 4)
    labels = np.array([0, 1] * 50 + [0, 1, 0, 1])
    big = np.where(labels[:100] == 1, 0.9, 0.1)          # AUC 1.0
    small = np.array([0.6, 0.4, 0.55, 0.45])             # AUC 0.0 (reversed)
    scores = np.concatenate([big, small])
    assert macro_auc(scores, labels, datasets) != pytest.approx(
        micro_auc(scores, labels), abs=1e-6)


# --------------------------- cluster bootstrap CI --------------------------- #
def test_cluster_bootstrap_point_equals_macro_auc():
    datasets, labels = _toy(seed=1)
    rng = np.random.default_rng(1)
    scores = np.where(labels == 1, 0.5, 0.0) + rng.uniform(0, 0.5, size=len(labels))
    res = cluster_bootstrap_ci(scores, labels, datasets, n_boot=200, seed=7)
    assert res["point"] == pytest.approx(macro_auc(scores, labels, datasets))
    assert res["lo"] <= res["point"] <= res["hi"]


def test_cluster_bootstrap_single_dataset_ci_is_degenerate():
    # One cluster -> every resample is that cluster -> CI collapses to the point.
    datasets = np.array(["only"] * 8)
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    res = cluster_bootstrap_ci(scores, labels, datasets, n_boot=100, seed=3)
    assert res["lo"] == pytest.approx(res["point"])
    assert res["hi"] == pytest.approx(res["point"])


def test_cluster_bootstrap_deterministic_under_seed():
    datasets, labels = _toy(seed=2)
    rng = np.random.default_rng(2)
    scores = rng.uniform(size=len(labels))
    a = cluster_bootstrap_ci(scores, labels, datasets, n_boot=200, seed=11)
    b = cluster_bootstrap_ci(scores, labels, datasets, n_boot=200, seed=11)
    assert a == b


# --------------------------- paired delta CI --------------------------- #
def test_paired_delta_identical_scores_is_zero_not_significant():
    datasets, labels = _toy(seed=4)
    rng = np.random.default_rng(4)
    s = rng.uniform(size=len(labels))
    res = paired_delta_ci(s, s, labels, datasets, n_boot=200, seed=5)
    assert res["delta"] == pytest.approx(0.0)
    assert res["lo"] == pytest.approx(0.0)
    assert res["hi"] == pytest.approx(0.0)
    assert res["significant"] is False


def test_paired_delta_a_dominates_b_excludes_zero():
    # a ~ near-perfect on every dataset, b ~ near-random on every dataset.
    datasets, labels = _toy(n_ds=6, per=60, seed=6)
    rng = np.random.default_rng(6)
    a = np.where(labels == 1, 0.8, 0.2) + rng.uniform(-0.05, 0.05, size=len(labels))
    b = 0.5 + rng.uniform(-0.02, 0.02, size=len(labels))
    res = paired_delta_ci(a, b, labels, datasets, n_boot=500, seed=9)
    assert res["delta"] == pytest.approx(
        macro_auc(a, labels, datasets) - macro_auc(b, labels, datasets))
    assert res["delta"] > 0
    assert res["lo"] > 0           # CI excludes zero
    assert res["significant"] is True


def test_paired_delta_deterministic_under_seed():
    datasets, labels = _toy(seed=8)
    rng = np.random.default_rng(8)
    a = rng.uniform(size=len(labels))
    b = rng.uniform(size=len(labels))
    r1 = paired_delta_ci(a, b, labels, datasets, n_boot=300, seed=13)
    r2 = paired_delta_ci(a, b, labels, datasets, n_boot=300, seed=13)
    assert r1 == r2


# --------------------------- return_boot flag (non-breaking) --------------------------- #
def test_paired_delta_return_boot_is_non_breaking_and_has_length_n_boot():
    """`return_boot=True` must add the per-replicate `boot` array WITHOUT changing any
    of the existing summary stats, and `boot` must hold exactly n_boot replicates."""
    datasets, labels = _toy(n_ds=6, per=60, seed=21)
    rng = np.random.default_rng(21)
    a = np.where(labels == 1, 0.7, 0.3) + rng.uniform(-0.1, 0.1, size=len(labels))
    b = 0.5 + rng.uniform(-0.05, 0.05, size=len(labels))
    base = paired_delta_ci(a, b, labels, datasets, n_boot=500, seed=99)
    with_boot = paired_delta_ci(a, b, labels, datasets, n_boot=500, seed=99, return_boot=True)
    # boot present, correct length and type
    assert "boot" in with_boot
    assert isinstance(with_boot["boot"], np.ndarray)
    assert len(with_boot["boot"]) == 500
    # every pre-existing summary key is byte-for-byte identical
    for k in ("delta", "lo", "hi", "p_two_sided", "significant", "alpha", "n_boot"):
        assert with_boot[k] == base[k], f"summary key {k} changed under return_boot"
    # default (no flag) must NOT carry the boot array
    assert "boot" not in base
    # the returned boot mean should sit at the reported delta (paired-bootstrap mean)
    assert float(with_boot["boot"].mean()) == pytest.approx(base["delta"], abs=2e-3)


def test_paired_delta_return_boot_percentiles_match_returned_ci():
    """The summary lo/hi are the percentiles of exactly this boot array."""
    datasets, labels = _toy(n_ds=8, per=50, seed=31)
    rng = np.random.default_rng(31)
    a = rng.uniform(size=len(labels))
    b = rng.uniform(size=len(labels))
    r = paired_delta_ci(a, b, labels, datasets, n_boot=400, seed=7, return_boot=True)
    assert r["lo"] == pytest.approx(float(np.percentile(r["boot"], 2.5)))
    assert r["hi"] == pytest.approx(float(np.percentile(r["boot"], 97.5)))


# --------------------------- TOST equivalence --------------------------- #
def test_tost_equivalent_when_boot_concentrated_at_zero():
    """A bootstrap tightly concentrated at 0 with a generous margin => equivalent."""
    rng = np.random.default_rng(0)
    boot = rng.normal(0.0, 0.0005, size=20000)   # SE 0.0005, |effect| tiny
    res = tost_equivalence(boot, margin=0.005, alpha=0.05)
    assert res["equivalent"] is True
    assert res["tost_p"] < 0.05
    # 90% CI (1-2*alpha) must lie strictly inside (-margin, margin)
    assert res["ci_within"] is True
    assert -0.005 < res["lo2"] and res["hi2"] < 0.005


def test_tost_not_equivalent_when_boot_centered_at_two_margins():
    """A bootstrap centered at 2*margin is clearly NOT within +/- margin."""
    rng = np.random.default_rng(1)
    margin = 0.005
    boot = rng.normal(2 * margin, 0.0005, size=20000)
    res = tost_equivalence(boot, margin=margin, alpha=0.05)
    assert res["equivalent"] is False
    assert res["tost_p"] >= 0.05
    assert res["ci_within"] is False


def test_tost_p_is_max_of_the_two_one_sided_tails():
    rng = np.random.default_rng(2)
    margin = 0.01
    boot = rng.normal(0.002, 0.003, size=20000)   # slightly positive
    res = tost_equivalence(boot, margin=margin, alpha=0.05)
    p_upper = float(np.mean(boot >= margin))
    p_lower = float(np.mean(boot <= -margin))
    assert res["p_upper"] == pytest.approx(p_upper)
    assert res["p_lower"] == pytest.approx(p_lower)
    assert res["tost_p"] == pytest.approx(max(p_upper, p_lower))


def test_tost_ci_within_agrees_with_pvalue_on_clear_cases():
    """On unambiguous cases ci_within and (tost_p<alpha) must give the same verdict."""
    rng = np.random.default_rng(3)
    tight = rng.normal(0.0, 0.0003, size=20000)
    wide = rng.normal(0.0, 0.02, size=20000)
    r_tight = tost_equivalence(tight, margin=0.005, alpha=0.05)
    r_wide = tost_equivalence(wide, margin=0.005, alpha=0.05)
    assert r_tight["ci_within"] == (r_tight["tost_p"] < 0.05) == True
    assert r_wide["ci_within"] == (r_wide["tost_p"] < 0.05) == False


# --------------------------- MDE from boot --------------------------- #
def test_mde_from_known_se_matches_closed_form():
    """se is std(boot, ddof=1); mde = (z_{1-a/2}+z_{power}) * se."""
    # construct a boot with an (almost) exact std by standardizing a sample
    rng = np.random.default_rng(5)
    raw = rng.normal(0, 1, size=50000)
    raw = (raw - raw.mean()) / raw.std(ddof=1)     # std==1 exactly (ddof=1)
    target_se = 0.0012
    boot = raw * target_se
    res = mde_from_boot(boot, alpha=0.05, power=0.80)
    assert res["se"] == pytest.approx(target_se, rel=1e-6)
    z_sum = 1.959963984540054 + 0.8416212335729143
    assert res["mde"] == pytest.approx(z_sum * target_se, rel=1e-6)
    # advertised z-values present and correct
    assert res["z_alpha"] == pytest.approx(1.959963984540054, rel=1e-6)
    assert res["z_power"] == pytest.approx(0.8416212335729143, rel=1e-6)


def test_mde_scales_linearly_with_se():
    rng = np.random.default_rng(6)
    raw = rng.normal(0, 1, size=40000)
    raw = (raw - raw.mean()) / raw.std(ddof=1)
    r1 = mde_from_boot(raw * 0.001, alpha=0.05, power=0.80)
    r2 = mde_from_boot(raw * 0.002, alpha=0.05, power=0.80)
    assert r2["mde"] == pytest.approx(2 * r1["mde"], rel=1e-6)


# --------------------------- SE from a percentile CI --------------------------- #
def test_se_from_symmetric_95_ci_inverts_the_half_width():
    """For a symmetric 95% CI, SE = half-width / z_{0.975}."""
    z = 1.959963984540054
    se_true = 0.0042
    lo, hi = -1.0 * z * se_true + 0.01, 1.0 * z * se_true + 0.01  # centered at 0.01
    res = se_from_ci(lo, hi, alpha=0.05)
    assert res["se"] == pytest.approx(se_true, rel=1e-9)
    assert res["half_width"] == pytest.approx(z * se_true, rel=1e-9)


def test_se_from_ci_recovers_boot_se_on_a_real_bootstrap():
    """SE recovered from paired_delta_ci's saved lo/hi ~ the boot std (normal-ish)."""
    datasets, labels = _toy(n_ds=10, per=60, seed=41)
    rng = np.random.default_rng(41)
    a = np.where(labels == 1, 0.6, 0.4) + rng.uniform(-0.2, 0.2, size=len(labels))
    b = 0.5 + rng.uniform(-0.1, 0.1, size=len(labels))
    r = paired_delta_ci(a, b, labels, datasets, n_boot=3000, seed=2, return_boot=True)
    se_boot = float(np.std(r["boot"], ddof=1))
    se_ci = se_from_ci(r["lo"], r["hi"], alpha=0.05)["se"]
    assert se_ci == pytest.approx(se_boot, rel=0.15)   # CI->SE inversion is ~SE


# --------------------------- normal-approx TOST + MDE --------------------------- #
def test_tost_normal_equivalent_when_delta_small_se_tiny():
    res = tost_normal(delta=0.0001, se=0.0005, margin=0.005, alpha=0.05, power=0.80)
    assert res["equivalent"] is True
    assert res["tost_p"] < 0.05
    # 90% CI inside the margin
    assert res["ci_within"] is True


def test_tost_normal_not_equivalent_when_delta_at_two_margins():
    res = tost_normal(delta=0.010, se=0.0005, margin=0.005, alpha=0.05, power=0.80)
    assert res["equivalent"] is False
    assert res["tost_p"] >= 0.05


def test_tost_normal_underpowered_wide_se_is_not_equivalent():
    """Delta ~0 but a huge SE => cannot conclude equivalence (underpowered)."""
    res = tost_normal(delta=0.0, se=0.02, margin=0.005, alpha=0.05, power=0.80)
    assert res["equivalent"] is False
    assert res["mde"] == pytest.approx((1.959963984540054 + 0.8416212335729143) * 0.02, rel=1e-9)


def test_tost_normal_pvalues_match_closed_form_normal_cdf():
    from scipy.stats import norm
    delta, se, margin = 0.002, 0.0015, 0.005
    res = tost_normal(delta=delta, se=se, margin=margin, alpha=0.05)
    # H0_upper: true>=+margin -> reject if delta well below margin: p_upper=Phi((delta-margin)/se)
    p_upper = float(norm.cdf((delta - margin) / se))
    p_lower = float(norm.sf((delta + margin) / se))   # 1-Phi((delta+margin)/se)
    assert res["p_upper"] == pytest.approx(p_upper, rel=1e-9)
    assert res["p_lower"] == pytest.approx(p_lower, rel=1e-9)
    assert res["tost_p"] == pytest.approx(max(p_upper, p_lower), rel=1e-9)
