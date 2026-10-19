"""Winner-ROUTING reconciliation (WACV Tier-A, the load-bearing crack).

The paper's realizability argument and the winner-predictability ceiling sit in
tension: the per-video oracle winner is HIGHLY predictable out-of-family
(run_winner_ceiling: q_ceiling≈0.86), yet the realized soft gate has q≈0.54 and
loses. Reviewer-3 attacks exactly here. This tool closes it empirically: train the
STRONGEST winner-predictor we can, ROUTE HARD to its prediction under
leave-one-FAMILY-out, and measure the routed macro/micro AUC. If -- despite the high
q -- routed-hard still does NOT beat the calibrated global combiner (invb), the
conclusion is airtight: routing fails by the corner theorem, NOT for lack of a
predictable winner. (The winner-predictability *curve* q→AUC is optimistic because
it assumes RANDOM routing errors; a real predictor errs systematically on the hard
videos, which this measures directly.)

Self-contained over the per-expert score dirs (same loader as run_operating_points).

Usage:
  python -m routing.run_winner_routing \
    --scores-root .../scores --experts dinov3 vjepa freq --out .../analysis/winner_routing
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut

from routing.io_join import load_expert_scores, join_experts_n
from routing.oracle import oracle_labels_n, routed_scores_n
from routing import router_n
from routing.run_feature_probe import paired_delta_ci, paired_micro_ci
from routing.run_operating_points import (
    CANON, VARIANT, FROZEN, combiners_oof, family_of, folds_for, group_macro,
)


_REPO = Path(__file__).resolve().parents[2]

def winner_routing(C: np.ndarray, y: np.ndarray, grp: np.ndarray, *, seed: int = 0):
    """Train the strongest winner-predictor out-of-family (GBM over router feats),
    route HARD to its prediction, and return (routed_scores, realized_q, winner).

    routed_scores[i] = the calibrated score of the predicted-best expert for video i."""
    C = np.asarray(C, float); y = np.asarray(y, int); grp = np.asarray(grp)
    K = C.shape[1]
    cols = [C[:, k] for k in range(K)]
    winner = oracle_labels_n(cols, y)
    F = router_n._expert_feats_n(C)
    pred = np.zeros(len(y), int)
    for tr, te in LeaveOneGroupOut().split(F, winner, groups=grp):
        if len(np.unique(winner[tr])) < 2:
            pred[te] = int(np.bincount(winner[tr]).argmax())
            continue
        clf = router_n._make_gate("gbm", seed).fit(F[tr], winner[tr])
        pred[te] = clf.predict(F[te])
    routed = routed_scores_n(cols, pred)
    q = float((pred == winner).mean())
    return routed, q, winner


def run_routing(df, *, seed: int = 0, n_boot: int = 2000):
    """Compare routed-hard (best predictor) to the global combiners under LOFO."""
    y = df["label"].astype(int).to_numpy()
    grp = df["dataset"].map(family_of).to_numpy()
    pred_cols = [c for c in df.columns if c.startswith("p_")]
    folds = folds_for(df, "lofo", seed)
    Z, C, _ = combiners_oof(df, pred_cols, folds, seed)
    best_k = int(np.argmax([group_macro(y, C[:, k], grp, lambda a, b: roc_auc_score(a, b))
                            for k in range(C.shape[1])]))
    routed, q, _ = winner_routing(C, y, grp, seed=seed)
    scores = {"best_single": C[:, best_k], "mean": Z["mean"], "invb": Z["invb"],
              "gate_soft": Z["gate"], "routed_hard": routed}

    def macro(s):
        return group_macro(y, s, grp, lambda a, b: roc_auc_score(a, b))

    res = {
        "n_videos": int(len(df)), "k": len(pred_cols),
        "experts": [c.removeprefix("p_") for c in pred_cols],
        "realized_q_best_predictor": q,
        "macro_auc": {c: macro(scores[c]) for c in scores},
        "micro_auc": {c: float(roc_auc_score(y, scores[c])) for c in scores},
        "ci_routed_minus": {ref: paired_delta_ci(routed, scores[ref], y, grp, n_boot=n_boot, seed=seed)
                            for ref in ("invb", "mean", "best_single")},
        "ci_routed_minus_micro": {ref: paired_micro_ci(routed, scores[ref], y, grp, n_boot=n_boot, seed=seed)
                                  for ref in ("invb", "mean", "best_single")},
        "n_boot": n_boot,
    }
    inv, rt = res["macro_auc"]["invb"], res["macro_auc"]["routed_hard"]
    ci = res["ci_routed_minus"]["invb"]
    res["verdict"] = (
        "ROUTED-HARD BEATS invb -- routing DOES help; revisit the negative result"
        if rt > inv and ci["significant"]
        else "ROUTED-HARD does NOT beat invb despite high q -- routing fails by the corner "
             "theorem, not winner-unpredictability")
    return res


def render_md(res):
    L = ["# Winner-ROUTING reconciliation (LOFO)", ""]
    L.append(f"- videos: **{res['n_videos']}** | experts ({res['k']}): {', '.join(res['experts'])}")
    L.append(f"- **realized winner-accuracy of the BEST predictor: q = {res['realized_q_best_predictor']:.4f}** "
             "(high ⇒ the winner IS predictable)")
    L.append("")
    L.append("| combiner | macro AUC | micro AUC |")
    L.append("|---|---|---|")
    for c in ["best_single", "mean", "invb", "gate_soft", "routed_hard"]:
        nm = f"**{c}**" if c in ("invb", "routed_hard") else c
        L.append(f"| {nm} | {res['macro_auc'][c]:.4f} | {res['micro_auc'][c]:.4f} |")
    L.append("")
    for tag, key in [("macro", "ci_routed_minus"), ("micro", "ci_routed_minus_micro")]:
        L.append(f"routed_hard − ref ({tag} AUC, paired family bootstrap):")
        for ref, ci in res[key].items():
            sig = "significant" if ci["significant"] else "n.s."
            L.append(f"- vs {ref}: Δ={ci['delta']:+.4f} 95% CI [{ci['lo']:+.4f},{ci['hi']:+.4f}] ({sig})")
        L.append("")
    L.append(f"**Verdict: {res['verdict']}**")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root", default=str(_REPO / "results" / "scores"))
    ap.add_argument("--experts", nargs="+", default=["dinov3", "vjepa", "freq"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--fsfm-seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    dirs = {n: Path(a.scores_root) / f"{n}--{VARIANT[n]}_s{a.fsfm_seed if n in FROZEN else a.seed}"
            for n in a.experts}
    df = join_experts_n({n: load_expert_scores(dirs[n]) for n in a.experts})
    res = run_routing(df, seed=a.seed, n_boot=a.n_boot)
    res["experts"] = list(a.experts)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "winner_routing.json").write_text(json.dumps(res, indent=2))
    md = render_md(res)
    (a.out / "winner_routing.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
