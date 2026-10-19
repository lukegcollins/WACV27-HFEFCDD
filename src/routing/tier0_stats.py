"""Tier-0 statistical-rigor helpers for the routing analysis.

The headline metric is **macro video-AUC** = the mean over datasets of each
dataset's video-AUC. The dominant source of variance in that mean is *between
datasets*, so confidence intervals use a **cluster bootstrap** that resamples
whole datasets (clusters) with replacement. Paired deltas (e.g. soft-gate minus
calibrated mean-fusion) reuse the same resampled clusters so the per-dataset
correlation between the two strategies cancels -- a far tighter, fairer CI on the
difference than two independent intervals.

All functions are deterministic under `seed`.
"""
from __future__ import annotations

import numpy as np

from routing.metrics import auc


def micro_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Pooled (micro) video-AUC over all videos, ignoring dataset membership."""
    return auc(np.asarray(scores), np.asarray(labels))


def all_wrong_rate(preds: list[np.ndarray], labels: np.ndarray,
                   thresh: float = 0.5) -> float:
    """Fraction of videos that EVERY expert classifies wrong (at `thresh`).

    The per-video oracle's blind spot: no expert in the pool can rescue these.
    Adding an expert can only rescue videos, so this is non-increasing in K -- the
    drop when adding the K-th expert is its **BlindSpotGain**.
    """
    labels = np.asarray(labels)
    if not preds:
        return float("nan")
    wrong = np.ones(len(labels), dtype=bool)
    for p in preds:
        correct = (np.asarray(p) >= thresh).astype(int) == labels
        wrong &= ~correct
    return float(np.mean(wrong))


def _per_dataset_auc(scores: np.ndarray, labels: np.ndarray,
                     datasets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (unique_datasets, per-dataset AUC) in sorted dataset order."""
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    datasets = np.asarray(datasets)
    uniq = np.unique(datasets)
    aucs = np.array([auc(scores[datasets == d], labels[datasets == d]) for d in uniq])
    return uniq, aucs


def macro_auc(scores: np.ndarray, labels: np.ndarray, datasets: np.ndarray) -> float:
    """Mean over datasets of per-dataset video-AUC (the headline macro metric)."""
    _, aucs = _per_dataset_auc(scores, labels, datasets)
    return float(np.mean(aucs)) if len(aucs) else 0.5


def _percentile_ci(samples: np.ndarray, alpha: float) -> tuple[float, float]:
    lo = float(np.percentile(samples, 100.0 * alpha / 2.0))
    hi = float(np.percentile(samples, 100.0 * (1.0 - alpha / 2.0)))
    return lo, hi


def cluster_bootstrap_ci(scores: np.ndarray, labels: np.ndarray, datasets: np.ndarray,
                         *, n_boot: int = 1000, seed: int = 42,
                         alpha: float = 0.05) -> dict:
    """Cluster-bootstrap CI for macro-AUC (resample datasets with replacement).

    Per-dataset AUCs are computed once, then averaged over a resampled set of
    datasets each iteration. Returns {point, lo, hi, alpha, n_boot}.
    """
    _, aucs = _per_dataset_auc(scores, labels, datasets)
    point = float(np.mean(aucs)) if len(aucs) else 0.5
    n = len(aucs)
    rng = np.random.default_rng(seed)
    if n == 0:
        return {"point": point, "lo": point, "hi": point, "alpha": alpha, "n_boot": n_boot}
    boot = np.array([aucs[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = _percentile_ci(boot, alpha)
    return {"point": point, "lo": lo, "hi": hi, "alpha": alpha, "n_boot": n_boot}


def paired_delta_ci(scores_a: np.ndarray, scores_b: np.ndarray, labels: np.ndarray,
                    datasets: np.ndarray, *, n_boot: int = 1000, seed: int = 42,
                    alpha: float = 0.05, return_boot: bool = False) -> dict:
    """Paired cluster-bootstrap CI for macro-AUC(a) - macro-AUC(b).

    Per-dataset deltas (auc_a_d - auc_b_d) are averaged over a resampled set of
    datasets each iteration (same resample applied to both strategies => paired).
    Returns {delta, lo, hi, p_two_sided, significant, alpha, n_boot}; `significant`
    is True iff the CI excludes zero.

    `return_boot=True` ALSO returns key ``"boot"`` = the length-`n_boot` np.ndarray of
    per-replicate paired deltas (for downstream TOST / MDE). This is purely additive:
    every summary stat is computed exactly as before, so the default outputs are
    byte-for-byte unchanged.
    """
    _, a_aucs = _per_dataset_auc(scores_a, labels, datasets)
    _, b_aucs = _per_dataset_auc(scores_b, labels, datasets)
    deltas = a_aucs - b_aucs
    delta = float(np.mean(deltas)) if len(deltas) else 0.0
    n = len(deltas)
    rng = np.random.default_rng(seed)
    if n == 0:
        out = {"delta": delta, "lo": 0.0, "hi": 0.0, "p_two_sided": 1.0,
               "significant": False, "alpha": alpha, "n_boot": n_boot}
        if return_boot:
            out["boot"] = np.zeros(n_boot)
        return out
    boot = np.array([deltas[rng.integers(0, n, size=n)].mean() for _ in range(n_boot)])
    lo, hi = _percentile_ci(boot, alpha)
    p = 2.0 * min(float(np.mean(boot >= 0.0)), float(np.mean(boot <= 0.0)))
    p = min(1.0, p)
    out = {"delta": delta, "lo": lo, "hi": hi, "p_two_sided": p,
           "significant": bool(lo > 0.0 or hi < 0.0), "alpha": alpha, "n_boot": n_boot}
    if return_boot:
        out["boot"] = boot
    return out


def tost_equivalence(boot: np.ndarray, margin: float, alpha: float = 0.05) -> dict:
    """Percentile-bootstrap TWO ONE-SIDED TESTS (TOST) of equivalence within +/- margin.

    Given the per-replicate paired-delta array `boot` (e.g. from
    ``paired_delta_ci(..., return_boot=True)["boot"]``), tests the equivalence null
    H0: |true delta| >= margin against the alternative |true delta| < margin.

      * p_upper = P_boot(delta >= +margin)   (one-sided test of the upper bound)
      * p_lower = P_boot(delta <= -margin)   (one-sided test of the lower bound)
      * tost_p  = max(p_upper, p_lower)       (both must be small to declare equivalence)
      * equivalent = tost_p < alpha

    Also returns the central (1 - 2*alpha) percentile CI [lo2, hi2] (the interval whose
    "both ends inside the margin" criterion is the CI form of the same TOST), and
    ``ci_within`` = (lo2 > -margin and hi2 < margin). On unambiguous cases ``ci_within``
    and ``tost_p < alpha`` agree.
    """
    boot = np.asarray(boot, float)
    margin = float(margin)
    p_upper = float(np.mean(boot >= margin))
    p_lower = float(np.mean(boot <= -margin))
    tost_p = max(p_upper, p_lower)
    lo2 = float(np.percentile(boot, 100.0 * alpha))           # lower (1-2a) bound
    hi2 = float(np.percentile(boot, 100.0 * (1.0 - alpha)))   # upper (1-2a) bound
    return {
        "margin": margin,
        "alpha": alpha,
        "p_upper": p_upper,
        "p_lower": p_lower,
        "tost_p": tost_p,
        "equivalent": bool(tost_p < alpha),
        "ci_level": 1.0 - 2.0 * alpha,
        "lo2": lo2,
        "hi2": hi2,
        "ci_within": bool(lo2 > -margin and hi2 < margin),
    }


def mde_from_boot(boot: np.ndarray, alpha: float = 0.05, power: float = 0.80) -> dict:
    """Minimum detectable effect from the bootstrap standard error of a paired delta.

    Using the normal-approximation power formula for a two-sided test at level `alpha`
    and the given `power`, the smallest true effect this design would reject the null
    for (with prob >= power) is ``mde = (z_{1-alpha/2} + z_{power}) * se`` where
    ``se = std(boot, ddof=1)`` is the bootstrap SE of the delta. z-values come from
    ``scipy.stats.norm.ppf`` (1.959964 and 0.841621 at the default alpha/power).
    Returns se, mde and the z-values/assumptions used.
    """
    boot = np.asarray(boot, float)
    se = float(np.std(boot, ddof=1))
    try:
        from scipy.stats import norm
        z_alpha = float(norm.ppf(1.0 - alpha / 2.0))
        z_power = float(norm.ppf(power))
    except Exception:  # pragma: no cover - scipy is a hard dep here; safety fallback
        z_alpha = 1.959963984540054 if abs(alpha - 0.05) < 1e-12 else float("nan")
        z_power = 0.8416212335729143 if abs(power - 0.80) < 1e-12 else float("nan")
    mde = (z_alpha + z_power) * se
    return {
        "se": se,
        "mde": float(mde),
        "alpha": alpha,
        "power": power,
        "z_alpha": z_alpha,
        "z_power": z_power,
        "assumptions": "two-sided normal-approx power: mde=(z_{1-a/2}+z_power)*se, se=std(boot,ddof=1)",
    }


def _z_ppf(q: float) -> float:
    try:
        from scipy.stats import norm
        return float(norm.ppf(q))
    except Exception:  # pragma: no cover
        table = {0.975: 1.959963984540054, 0.80: 0.8416212335729143}
        return table.get(round(q, 3), float("nan"))


def se_from_ci(lo: float, hi: float, alpha: float = 0.05) -> dict:
    """Recover the (normal-approx) standard error from a saved two-sided percentile CI.

    When only the summary CI [lo, hi] is on record (e.g. the per-replicate boot array
    was not retained), the SE of a roughly-normal bootstrap is
    ``SE = (hi - lo) / (2 * z_{1-alpha/2})``. Returns se, half_width and z used.
    """
    z = _z_ppf(1.0 - alpha / 2.0)
    half = (float(hi) - float(lo)) / 2.0
    return {"se": float(half / z), "half_width": float(half), "z_alpha": z, "alpha": alpha}


def tost_normal(delta: float, se: float, margin: float,
                alpha: float = 0.05, power: float = 0.80) -> dict:
    """Normal-approximation TOST equivalence + MDE from a point estimate and its SE.

    The percentile-bootstrap ``tost_equivalence`` needs the per-replicate boot array.
    When that array is unavailable but the delta and its SE are known (the SE may come
    from ``se_from_ci``), the two one-sided z-tests of H0:|true|>=margin are:

      * p_upper = Phi((delta - margin) / se)      (reject upper bound: true < +margin)
      * p_lower = 1 - Phi((delta + margin) / se)  (reject lower bound: true > -margin)
      * tost_p  = max(p_upper, p_lower);  equivalent = tost_p < alpha

    Also returns the central (1-2*alpha) Wald CI [lo2, hi2] = delta +/- z_{1-alpha}*se,
    ``ci_within`` (both ends inside +/-margin), and the MDE (z_{1-a/2}+z_power)*se.
    This is an APPROXIMATION (assumes the sampling distribution is normal); prefer the
    percentile-bootstrap form when the boot array exists.
    """
    delta = float(delta); se = float(se); margin = float(margin)
    try:
        from scipy.stats import norm
        cdf, sf = norm.cdf, norm.sf
    except Exception:  # pragma: no cover
        import math
        cdf = lambda x: 0.5 * (1.0 + math.erf(x / np.sqrt(2)))
        sf = lambda x: 1.0 - cdf(x)
    if se <= 0:
        # degenerate: point estimate with no uncertainty -> equivalent iff |delta|<margin
        equiv = abs(delta) < margin
        return {"margin": margin, "alpha": alpha, "se": se, "delta": delta,
                "p_upper": 0.0 if delta < margin else 1.0,
                "p_lower": 0.0 if delta > -margin else 1.0,
                "tost_p": 0.0 if equiv else 1.0, "equivalent": bool(equiv),
                "ci_level": 1.0 - 2.0 * alpha, "lo2": delta, "hi2": delta,
                "ci_within": bool(equiv), "mde": 0.0, "approx": "normal", "z_power": _z_ppf(power),
                "z_alpha": _z_ppf(1.0 - alpha / 2.0)}
    p_upper = float(cdf((delta - margin) / se))
    p_lower = float(sf((delta + margin) / se))
    tost_p = max(p_upper, p_lower)
    z_inner = _z_ppf(1.0 - alpha)              # (1-2a) CI uses z_{1-alpha}
    z_alpha = _z_ppf(1.0 - alpha / 2.0)
    z_power = _z_ppf(power)
    lo2 = delta - z_inner * se
    hi2 = delta + z_inner * se
    return {
        "margin": margin, "alpha": alpha, "power": power, "se": se, "delta": delta,
        "p_upper": p_upper, "p_lower": p_lower, "tost_p": tost_p,
        "equivalent": bool(tost_p < alpha),
        "ci_level": 1.0 - 2.0 * alpha, "lo2": lo2, "hi2": hi2,
        "ci_within": bool(lo2 > -margin and hi2 < margin),
        "mde": float((z_alpha + z_power) * se),
        "z_alpha": z_alpha, "z_power": z_power, "approx": "normal",
    }
