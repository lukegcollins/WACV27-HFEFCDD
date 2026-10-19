"""Winner-predictability ceiling (WACV plan E4) -- hardens the corner theorem's
empirical leg.

The per-video routing gate can only help if the per-video oracle winner is
PREDICTABLE from what a router sees. We upper-bound that predictability: train the
strongest classifier we can (HistGBM over the calibrated expert scores + their
confidences + pairwise disagreements -- `router_n._expert_feats_n`) to predict the
oracle winner (`oracle.oracle_labels_n`), under leave-one-FAMILY-out, and report its
accuracy `q_ceiling`. If `q_ceiling` is barely above the majority-class baseline,
the winner is near-unpredictable ⇒ routing is unrealizable not for lack of a better
gate, but because the target is noise. Compare to the realized gate's q≈0.54-0.69.

Self-contained over the per-expert score dirs (same loader as run_operating_points).

Usage:
  python -m routing.run_winner_ceiling \
    --scores-root results/scores \
    --protocol lofo --out .../analysis/winner_ceiling
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_score

from routing.io_join import load_expert_scores, join_experts_n
from routing.oracle import oracle_labels_n
from routing import router_n
from routing.run_operating_points import (
    CANON, VARIANT, FROZEN, combiners_oof, family_of, folds_for,
)


_REPO = Path(__file__).resolve().parents[2]

def winner_ceiling(C: np.ndarray, y: np.ndarray, grp: np.ndarray, *,
                   seed: int = 0, cv: int = 5) -> dict:
    """C: [N,K] calibrated expert scores; grp: [N] family labels. Returns the CV
    accuracy ceiling for predicting the per-video oracle winner from router
    features, vs the majority-class baseline.

    The HEADLINE `q_ceiling` is measured **out-of-family** (LeaveOneGroupOut over
    families) -- the honest match to the realized gate, which is trained per LOFO
    fold and must predict the winner for an UNSEEN family. `q_ceiling_iid` (random
    StratifiedKFold) is reported alongside for contrast: if it is much higher than
    q_ceiling, winner structure exists but does NOT transfer across families."""
    C = np.asarray(C, float); y = np.asarray(y, int); grp = np.asarray(grp)
    K = C.shape[1]
    winner = oracle_labels_n([C[:, k] for k in range(K)], y)
    F = router_n._expert_feats_n(C)
    counts = np.bincount(winner, minlength=K)
    q_majority = float(counts.max() / counts.sum())
    base = {"q_majority": q_majority, "n": int(len(y)), "k": K,
            "winner_counts": counts.tolist()}
    if len(np.unique(winner)) < 2:
        # one expert is always best -- winner is trivially predictable
        return {**base, "q_ceiling": 1.0, "q_ceiling_std": 0.0,
                "q_ceiling_iid": 1.0, "n_folds": 0, "degenerate": True}
    clf = router_n._make_gate("gbm", seed)
    logo = LeaveOneGroupOut()
    s_lofo = cross_val_score(clf, F, winner, groups=grp, cv=logo, scoring="accuracy")
    skf = StratifiedKFold(cv, shuffle=True, random_state=seed)
    s_iid = cross_val_score(clf, F, winner, cv=skf, scoring="accuracy")
    return {**base, "degenerate": False,
            "q_ceiling": float(s_lofo.mean()), "q_ceiling_std": float(s_lofo.std()),
            "n_folds": int(len(s_lofo)),
            "q_ceiling_iid": float(s_iid.mean()), "q_ceiling_iid_std": float(s_iid.std())}


def render_md(res: dict, experts) -> str:
    L = ["# Winner-predictability ceiling (LOFO)", ""]
    L.append(f"- videos: **{res['n']}**  | experts ({res['k']}): {', '.join(experts)}")
    L.append(f"- oracle-winner counts per expert: {dict(zip(experts, res['winner_counts']))}")
    L.append("")
    qc = res["q_ceiling"]; qm = res["q_majority"]
    std = res.get("q_ceiling_std", 0.0)
    qc_iid = res.get("q_ceiling_iid", qc)
    head = qc - qm
    L.append(f"- **q_ceiling (out-of-family, LeaveOneGroupOut)**: **{qc:.4f} ± {std:.4f}** "
             f"over {res.get('n_folds', 0)} family folds")
    L.append(f"- q_ceiling_iid (random 5-fold, in-distribution): {qc_iid:.4f}")
    L.append(f"- q_majority (always pick the most-often-best expert): {qm:.4f}")
    L.append(f"- out-of-family headroom over majority: **{head:+.4f}**")
    L.append("")
    if head < 0.05:
        L.append("**Reading:** out-of-family, the winner is near-unpredictable (headroom ≈ 0): a "
                 "per-video router is unrealizable by construction -- not for lack of a better gate. "
                 "This is the compute-side echo of the corner theorem.")
    else:
        L.append("**Reading:** the per-video winner is predictable out-of-family (q_ceiling "
                 f"+{head:.3f} over majority). So routing's failure is NOT an unpredictability "
                 "artifact -- even a near-optimal gate (q up to q_ceiling) still cannot beat global "
                 "fusion on AUC, because the corner theorem caps any within-hull soft router. "
                 "Compare q_ceiling to the realized gate's q (operating-points) to quantify the "
                 "remaining gate headroom that AUC nonetheless forbids.")
    if qc_iid - qc > 0.05:
        L.append("")
        L.append(f"_Note: in-distribution predictability ({qc_iid:.3f}) exceeds out-of-family "
                 f"({qc:.3f}) by {qc_iid - qc:+.3f} -- winner structure is partly family-specific "
                 "and does not fully transfer (a routing-generalization gap in its own right)._")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root", default=str(_REPO / "results" / "scores"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fsfm-seed", type=int, default=42)
    ap.add_argument("--experts", nargs="+", default=CANON)
    ap.add_argument("--protocol", default="lofo")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    experts = list(a.experts)
    dirs = {n: Path(a.scores_root) / f"{n}--{VARIANT[n]}_s{a.fsfm_seed if n in FROZEN else a.seed}"
            for n in experts}
    df = join_experts_n({n: load_expert_scores(dirs[n]) for n in experts})
    y = df["label"].astype(int).to_numpy()
    grp = df["dataset"].map(family_of).to_numpy()
    pred_cols = [f"p_{n}" for n in experts]
    _, C, _ = combiners_oof(df, pred_cols, folds_for(df, a.protocol, a.seed), a.seed)
    res = winner_ceiling(C, y, grp, seed=a.seed)
    res["protocol"] = a.protocol
    res["experts"] = experts
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "winner_ceiling.json").write_text(json.dumps(res, indent=2))
    md = render_md(res, experts)
    (a.out / "winner_ceiling.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
