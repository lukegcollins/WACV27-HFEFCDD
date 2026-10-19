"""Tail-robustness analysis -- the constructive positive the corner theorem PERMITS.

The corner theorem caps the family-MACRO AUC (a global combiner already attains it; soft
routing cannot beat it). But the TAIL is a different functional, and fusion/diversity can
help there. Tested HONESTLY (leave-one-dataset-FAMILY-out folds, seeds pooled, family-
cluster-bootstrap CIs) -- and, skeptically, contrasted against the leaky protocols to show
(unlike the routing/feature-fusion AUC "wins") the tail positive HOLDS under honest folds.

Two legs:
  1. DIVERSITY LAW (expert-SET property; combiner-independent): the all-wrong rate
     P(every expert misclassifies @0.5 on OOF-calibrated scores) falls as the expert
     count K grows (top-K by individual AUC). The combiner cannot rescue a video all
     experts get wrong -- only a more diverse expert SET can. -> the success metric for
     adding an expert is the TAIL, not macro AUC.
  2. FUSION ROBUSTNESS (combiner property): the calibrated global fusion (invb) beats the
     best single expert on worst-family AUC, AURC (selective risk), and TPR@1%FPR -- none
     of which the corner theorem caps.

Usage:
  python -m routing.run_tail_robustness --protocols lofo crossfit lodo --out .../analysis/tail
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from routing.io_join import load_expert_scores, join_experts_n
from routing.run_operating_points import (
    CANON, VARIANT, FROZEN, family_of, drop_families, folds_for, combiners_oof, aurc, tpr_at_fpr,
)


# ----------------------------------------------------------------- loading
def load_seed(scores_root: str, seed: int, fsfm_seed: int = 42, experts=CANON, exclude_families=None):
    dirs = {n: Path(scores_root) / f"{n}--{VARIANT[n]}_s{fsfm_seed if n in FROZEN else seed}"
            for n in experts}
    df = join_experts_n({n: load_expert_scores(dirs[n]) for n in experts})
    return drop_families(df, exclude_families)


# ------------------------------------------------------ diversity-law delta keys
def diversity_pairs(k_max: int):
    """All-wrong (name, k_a, k_b) deltas to report for an expert set of size `k_max`.

    For k_max=4 this reproduces the historical key set EXACTLY -- {K1−K2, K1−K4,
    K2−K4} -- so the 4-expert artefacts are byte-identical. For k_max>=5 it adds the
    *marginal* value of the last (least-AUC) expert, K(k_max−1)−K(k_max)."""
    pairs = [("K1_minus_K2", 1, 2),
             (f"K1_minus_K{k_max}", 1, k_max),
             (f"K2_minus_K{k_max}", 2, k_max)]
    if k_max >= 5:
        pairs.append((f"K{k_max - 1}_minus_K{k_max}", k_max - 1, k_max))
    return pairs


# ----------------------------------------------------------------- metrics
def all_wrong(C: np.ndarray, y: np.ndarray, cols) -> np.ndarray:
    """Boolean [N]: every expert in `cols` misclassifies at 0.5 (real>0.5 or fake<0.5)."""
    pred = (C[:, list(cols)] > 0.5).astype(int)
    mis = pred != y[:, None]
    return mis.all(axis=1)


_REPO = Path(__file__).resolve().parents[2]

def worst_family_auc(y: np.ndarray, s: np.ndarray, grp: np.ndarray) -> float:
    aucs = []
    for g in np.unique(grp):
        m = grp == g
        if (y[m] == 0).any() and (y[m] == 1).any():
            aucs.append(roc_auc_score(y[m], s[m]))
    return float(min(aucs)) if aucs else float("nan")


def aurc_of(y: np.ndarray, s: np.ndarray) -> float:
    conf = np.abs(np.asarray(s, float) - 0.5)
    correct = ((np.asarray(s, float) > 0.5).astype(int) == np.asarray(y)).astype(float)
    return aurc(conf, correct)


# ----------------------------------------------------------------- cluster bootstrap
def cluster_boot(delta_fn, grp: np.ndarray, *, n_boot: int = 2000, seed: int = 0):
    """Resample FAMILIES with replacement, recompute `delta_fn(idx)` on the pooled videos.
    Returns point estimate (full data) + 95% CI + significance (CI excludes 0)."""
    g = np.asarray(grp).astype(str)
    fams = np.array(sorted(set(g)))
    by = {f: np.where(g == f)[0] for f in fams}
    rng = np.random.default_rng(seed)
    full = delta_fn(np.arange(len(g)))
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(fams), len(fams))
        idx = np.concatenate([by[fams[j]] for j in pick])
        d = delta_fn(idx)
        if d is not None and np.isfinite(d):
            bs.append(d)
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if bs else (float("nan"), float("nan")))
    return {"delta": float(full) if np.isfinite(full) else None,
            "lo": float(lo), "hi": float(hi),
            "significant": bool(np.isfinite(lo) and (lo > 0 or hi < 0))}


# ----------------------------------------------------------------- per-protocol run
def run_protocol(scores_root, seeds, protocol, *, fsfm_seed=42, n_boot=2000, ci_seed=0, experts=CANON,
                 exclude_families=None):
    """Pool OOF scores over seeds under `protocol`; compute the diversity-law all-wrong
    curve and the invb-vs-best_single tail deltas with family-cluster CIs."""
    Cs, sc, ys, gs = [], [], [], []
    pred_cols = [f"p_{n}" for n in experts]
    for seed in seeds:
        df = load_seed(scores_root, seed, fsfm_seed, experts, exclude_families)
        y = df["label"].astype(int).to_numpy()
        grp = df["dataset"].map(family_of).to_numpy()
        Z, C, _ = combiners_oof(df, pred_cols, folds_for(df, protocol, seed), seed)
        Cs.append(C); ys.append(y); gs.append(grp)
        # best single by family-macro AUC this seed
        bk = int(np.argmax([worst_family_auc(y, C[:, k], grp) if False else
                            np.mean([roc_auc_score(y[grp == g], C[grp == g, k])
                                     for g in np.unique(grp)
                                     if (y[grp == g] == 0).any() and (y[grp == g] == 1).any()])
                            for k in range(len(experts))]))
        sc.append({"best_single": C[:, bk], "mean": Z["mean"], "invb": Z["invb"], "gate": Z["gate"]})
    CA = np.concatenate(Cs); yA = np.concatenate(ys); gA = np.concatenate(gs)
    invb = np.concatenate([s["invb"] for s in sc]); best = np.concatenate([s["best_single"] for s in sc])

    # expert order by pooled individual macro AUC (best -> worst)
    def emacro(k):
        return np.mean([roc_auc_score(yA[gA == g], CA[gA == g, k])
                        for g in np.unique(gA)
                        if (yA[gA == g] == 0).any() and (yA[gA == g] == 1).any()])
    order = list(np.argsort([-emacro(k) for k in range(len(experts))]))

    # ---- leg 1: diversity law (all-wrong curve + deltas) ----
    aw = {k: all_wrong(CA, yA, order[:k]) for k in range(1, len(experts) + 1)}
    curve = {f"K{k}": float(aw[k].mean()) for k in aw}
    div = {}
    for name, ka, kb in diversity_pairs(len(experts)):
        div[name] = cluster_boot(lambda idx, a=aw[ka], b=aw[kb]: a[idx].mean() - b[idx].mean(),
                                 gA, n_boot=n_boot, seed=ci_seed)

    # ---- leg 2: fusion robustness (invb vs best_single) ----
    fr = {
        "worst_family_auc": cluster_boot(
            lambda idx: worst_family_auc(yA[idx], invb[idx], gA[idx]) - worst_family_auc(yA[idx], best[idx], gA[idx]),
            gA, n_boot=n_boot, seed=ci_seed),
        "aurc_lower": cluster_boot(            # best - invb: positive => invb lower risk
            lambda idx: aurc_of(yA[idx], best[idx]) - aurc_of(yA[idx], invb[idx]),
            gA, n_boot=n_boot, seed=ci_seed),
        "tpr_at_1pct": cluster_boot(
            lambda idx: tpr_at_fpr(yA[idx], invb[idx], 0.01) - tpr_at_fpr(yA[idx], best[idx], 0.01),
            gA, n_boot=n_boot, seed=ci_seed),
    }
    points = {
        "worst_family_auc": {"best_single": worst_family_auc(yA, best, gA), "invb": worst_family_auc(yA, invb, gA)},
        "aurc": {"best_single": aurc_of(yA, best), "invb": aurc_of(yA, invb)},
        "tpr_at_1pct": {"best_single": tpr_at_fpr(yA, best, 0.01), "invb": tpr_at_fpr(yA, invb, 0.01)},
    }
    return {"expert_order": [experts[k] for k in order], "allwrong_curve": curve,
            "diversity_law": div, "fusion_robustness": fr, "points": points,
            "n_videos": int(len(yA)), "n_families": int(len(set(map(str, gA))))}


def _verdict(lofo):
    km = len(lofo["expert_order"]); f = lofo["fusion_robustness"]
    d = lofo["diversity_law"][f"K2_minus_K{km}"]
    legs = []
    if d.get("significant") and (d.get("delta") or 0) > 0:
        legs.append(f"diversity law (all-wrong K2->K{km} −{d['delta']*100:.1f}pp, sig)")
    sigfr = [k for k, v in f.items() if v.get("significant") and (v.get("delta") or 0) > 0]
    if sigfr:
        legs.append("fusion robustness: " + ", ".join(sigfr))
    return ("TAIL POSITIVE under honest LOFO -- " + "; ".join(legs)) if legs else \
        "NO honest tail positive (all legs n.s. under LOFO)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root", default=str(_REPO / "results" / "scores"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 1729])
    ap.add_argument("--fsfm-seed", type=int, default=42)
    ap.add_argument("--protocols", nargs="+", default=["lofo", "crossfit", "lodo"],
                    help="lofo = the honest headline; others are the leakage contrast")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--ci-seed", type=int, default=0)
    ap.add_argument("--experts", nargs="+", default=list(CANON),
                    help="expert set, AUC-order agnostic (default: the 4 canonical experts). "
                         "Pass e.g. 'vjepa dinov3 fsfm freq xclip' for the K=5 diversity-law extension.")
    ap.add_argument("--exclude-family", action="append", default=None, metavar="FAMILY",
                    help="drop every video of this family (as given by family_of) from the pool "
                         "before any fold is built; repeatable; default none")
    ap.add_argument("--out", type=Path,
                    default=_REPO / "results" / "analysis" / "tail_dfdm_alias")
    a = ap.parse_args()
    res = {"by_protocol": {}, "seeds": a.seeds}
    for proto in a.protocols:
        res["by_protocol"][proto] = run_protocol(a.scores_root, a.seeds, proto,
                                                  fsfm_seed=a.fsfm_seed, n_boot=a.n_boot, ci_seed=a.ci_seed,
                                                  experts=list(a.experts),
                                                  exclude_families=a.exclude_family)
        print(f"[{proto}] done")
    if a.exclude_family:
        res["excluded_families"] = list(a.exclude_family)
    res["verdict"] = _verdict(res["by_protocol"].get("lofo", next(iter(res["by_protocol"].values()))))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "tail_robustness.json").write_text(json.dumps(res, indent=2))
    print(_render_md(res))
    (a.out / "tail_robustness.md").write_text(_render_md(res))
    return 0


def _render_md(res) -> str:
    L = ["# Tail robustness -- the constructive positive the corner theorem permits", ""]
    L.append(f"**Verdict:** {res.get('verdict','')}", )
    L.append("")
    for proto, r in res["by_protocol"].items():
        honest = " (HONEST)" if proto == "lofo" else " (leaky contrast)"
        L.append(f"## {proto}{honest}  -- experts by AUC: {', '.join(r['expert_order'])}")
        c = r["allwrong_curve"]
        L.append("- all-wrong curve: " + ", ".join(f"{k}={v*100:.1f}%" for k, v in c.items()))
        km = len(r["expert_order"])
        d = r["diversity_law"][f"K2_minus_K{km}"]
        L.append(f"- **diversity law** all-wrong K2−K{km}: {(_g(d))}")
        marg = r["diversity_law"].get(f"K{km-1}_minus_K{km}")
        if marg is not None:
            L.append(f"- **marginal** all-wrong K{km-1}−K{km} (value of expert #{km}): {_g(marg)}")
        for k, v in r["fusion_robustness"].items():
            L.append(f"- fusion {k} (invb − best_single): {_g(v)}")
        L.append("")
    return "\n".join(L) + "\n"


def _g(v):
    if v.get("delta") is None:
        return "n/a"
    return f"{v['delta']*100:+.2f}pp [{v['lo']*100:+.2f},{v['hi']*100:+.2f}] {'SIG' if v['significant'] else 'n.s.'}"


if __name__ == "__main__":
    raise SystemExit(main())
