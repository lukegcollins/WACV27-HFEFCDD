"""Corrected Tier-1 soft-vs-hard oracle theorem (G1 fix) + winner-predictability ceiling.

Routing family (constrained convex-mixture): the routed score for a video is a
convex combination of the experts' OWN scores, so it lives in the convex hull
[min_k c_k, max_k c_k]. It is NOT free in [0,1] -- that was the prior bug (a
label-reading perfect classifier, AUC=1 trivially).

Claim A (AUC). AUC is non-decreasing in each positive's score and non-increasing
in each negative's, so the AUC-optimal within-hull oracle assigns the maximum
expert score to positives and the minimum to negatives -- both are CORNERS of the
hull, i.e. a HARD per-video router. Hence soft routing gives no AUC headroom over
hard routing at the oracle. (`corner_oracle_scores` is that assignment; it equals
the existing BCE-argmin oracle, because for y=1 min-BCE<=>max-score and for y=0
min-BCE<=>min-score.) The same corner assignment also minimises within-hull Brier,
so the oracle is hard under proper scoring rules too.

Claim B (realizability). The value of *soft* routing is purely about the
label-blind realized gate hedging under winner-uncertainty. The
`winner_predictability_curve` makes the headroom realizable-as-a-function-of-q
explicit: with a winner-predictor of accuracy q, routed macro-AUC interpolates
random-route (q=1/K) -> hard oracle (q=1). The realized gate sits low on this
curve, which is why the soft gate ~ calibrated mean-fusion in practice.
"""
from __future__ import annotations

import numpy as np

from routing.metrics import auc, bce
from routing.oracle import oracle_labels_n
from routing.tier0_stats import macro_auc


def brier(z: np.ndarray, y: np.ndarray) -> float:
    """Mean Brier score (z-y)^2 -- a strictly proper scoring rule."""
    z = np.asarray(z, float); y = np.asarray(y, float)
    return float(np.mean((z - y) ** 2))


def log_loss(z: np.ndarray, y: np.ndarray) -> float:
    """Mean log loss (a strictly proper scoring rule)."""
    return float(np.mean(bce(np.asarray(z), np.asarray(y))))


def _stack(preds: list[np.ndarray]) -> np.ndarray:
    return np.column_stack([np.asarray(p, float) for p in preds])  # (N, K)


def corner_oracle_scores(preds: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Within-hull AUC/Brier-optimal oracle: positives -> max expert, negatives -> min."""
    P = _stack(preds)
    y = np.asarray(y)
    return np.where(y == 1, P.max(axis=1), P.min(axis=1))


def _macro_from_ds_auc(cur: dict) -> float:
    return float(np.mean(list(cur.values()))) if cur else 0.5


def coordinate_ascent_auc(preds: list[np.ndarray], y: np.ndarray, datasets: np.ndarray,
                          *, levels: int = 9, max_iter: int = 8, init: str = "mean") -> float:
    """Genuine supremum search: greedily set each video's z to whichever point on a
    `levels`-point grid over its hull [min,max] maximises macro-AUC (holding others
    fixed), iterating to convergence. Metric-driven (not the corner formula), so its
    convergence to the corner macro-AUC is real evidence the corner is the optimum --
    unlike random Dirichlet mixing, which is generically far below the optimum.
    """
    P = _stack(preds); y = np.asarray(y); ds = np.asarray(datasets)
    N, _ = P.shape
    lo, hi = P.min(axis=1), P.max(axis=1)
    grids = [np.linspace(lo[i], hi[i], levels) if hi[i] > lo[i] else np.array([lo[i]])
             for i in range(N)]
    z = P.mean(axis=1) if init == "mean" else lo.copy()
    uniq = np.unique(ds)
    idx_by_ds = {d: np.where(ds == d)[0] for d in uniq}
    cur = {d: auc(z[ii], y[ii]) for d, ii in idx_by_ds.items()}
    best_macro = _macro_from_ds_auc(cur)
    # AUC is coordinate-wise monotone, so each video's best grid value (argmax,
    # ties broken toward the LAST max so positives reach hi / negatives reach lo)
    # weakly improves its dataset's AUC; reassign to it (accept flat moves -- they
    # enable later improvements) and iterate. Track the best macro-AUC seen.
    for _ in range(max_iter):
        changed = False
        for d, ii in idx_by_ds.items():
            yy = y[ii]
            for local, i in enumerate(ii):
                zz = z[ii]
                vals = grids[i]
                aucs = np.array([auc(np.where(np.arange(len(zz)) == local, v, zz), yy) for v in vals])
                k = int(len(aucs) - 1 - np.argmax(aucs[::-1]))   # last argmax
                if vals[k] != z[i]:
                    z[i] = vals[k]; cur[d] = float(aucs[k]); changed = True
        best_macro = max(best_macro, _macro_from_ds_auc(cur))
        if not changed:
            break
    return best_macro


def _stratified_subsample(ds: np.ndarray, cap: int, seed: int) -> np.ndarray:
    """Indices keeping <=cap videos per dataset (random, seeded) for a tractable search."""
    rng = np.random.default_rng(seed)
    keep = []
    for d in np.unique(ds):
        ii = np.where(ds == d)[0]
        keep.append(ii if len(ii) <= cap else rng.choice(ii, size=cap, replace=False))
    return np.sort(np.concatenate(keep))


def verify_auc_soft_equals_hard(preds: list[np.ndarray], y: np.ndarray,
                                datasets: np.ndarray, *, n_random: int = 500,
                                seed: int = 42, coord_levels: int = 9,
                                coord_max_iter: int = 8, coord_cap_per_dataset: int = 200) -> dict:
    """Verify the corner (hard) assignment is the AUC optimum within the convex hull.

    The GUARANTEE is the proof (coordinate-wise AUC monotonicity). This corroborates it
    numerically TWO ways: (1) a genuine **coordinate-ascent supremum search** over a
    per-video hull grid -- on a stratified subsample for tractability -- which must reach
    but never exceed the corner; (2) a weak **random-Dirichlet sanity check** (kept only
    to show random mixing is far below the corner -- NOT evidence of optimality). `verified`
    is based on the coordinate-ascent optimum, not the random draw.
    """
    P = _stack(preds)
    y = np.asarray(y); ds = np.asarray(datasets)
    N, K = P.shape
    rng = np.random.default_rng(seed)
    corner = macro_auc(corner_oracle_scores(preds, y), y, ds)

    # (1) genuine supremum search on a stratified subsample
    sub = _stratified_subsample(ds, coord_cap_per_dataset, seed)
    preds_sub = [p[sub] for p in (np.asarray(q) for q in preds)]
    corner_sub = macro_auc(corner_oracle_scores(preds_sub, y[sub]), y[sub], ds[sub])
    ca = coordinate_ascent_auc(preds_sub, y[sub], ds[sub], levels=coord_levels, max_iter=coord_max_iter)

    # (2) random-Dirichlet sanity check (weak -- random mixes are far from optimal)
    max_soft = -np.inf
    for _ in range(n_random):
        W = rng.gamma(1.0, size=(N, K)); W /= W.sum(axis=1, keepdims=True)
        max_soft = max(max_soft, macro_auc((W * P).sum(axis=1), y, ds))

    return {
        "corner_macro_auc": float(corner),
        "coord_ascent_macro_auc": float(ca),
        "corner_subsample_macro_auc": float(corner_sub),
        "coord_ascent_gap_vs_corner": float(corner_sub - ca),
        "max_soft_macro_auc": float(max_soft),
        "gap": float(corner - max_soft),
        "n_subsample": int(len(sub)),
        "verified": bool(ca <= corner_sub + 1e-9 and abs(ca - corner_sub) < 1e-6),
        "note": "verified via coordinate-ascent supremum search (== corner); random-mix gap is a "
                "sanity check only, not proof. Guarantee = AUC coordinate-wise monotonicity proof.",
    }


def winner_predictability_curve(preds: list[np.ndarray], y: np.ndarray,
                                datasets: np.ndarray, *, q_grid=None,
                                n_trials: int = 50, seed: int = 42) -> dict:
    """Routed macro-AUC as a function of winner-predictor accuracy q.

    The per-video oracle winner is the BCE-argmin expert (= the corner choice).
    With probability q route to it, else to a uniformly-random non-winner. Draws
    are COUPLED across q (common random numbers) so the curve is monotone. q=1
    is deterministic (= hard oracle). Returns {q: mean macro-AUC}.
    """
    if q_grid is None:
        q_grid = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    P = _stack(preds)
    y = np.asarray(y); ds = np.asarray(datasets)
    N, K = P.shape
    idx = np.arange(N)
    o = oracle_labels_n(preds, y)                      # winner index per video
    rng = np.random.default_rng(seed)
    # common random numbers across q: threshold u and a fixed random non-winner
    U = rng.uniform(size=(n_trials, N))
    off = rng.integers(1, K, size=(n_trials, N))       # 1..K-1 -> never equals winner
    NW = (o[None, :] + off) % K

    curve = {}
    for q in q_grid:
        if q >= 1.0:
            curve[float(q)] = float(macro_auc(P[idx, o], y, ds))
            continue
        aucs = []
        for t in range(n_trials):
            choose = np.where(U[t] < q, o, NW[t])
            aucs.append(macro_auc(P[idx, choose], y, ds))
        curve[float(q)] = float(np.mean(aucs))
    return curve


def realized_winner_accuracy(gate_choice: np.ndarray, preds: list[np.ndarray],
                             y: np.ndarray) -> float:
    """Accuracy of a realized hard routing decision vs the per-video oracle winner."""
    o = oracle_labels_n(preds, y)
    return float(np.mean(np.asarray(gate_choice).astype(int) == o))
