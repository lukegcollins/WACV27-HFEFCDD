"""Content-aware routing network (WACV'27 round-2, Reviewer Mb3k W1).

The paper's negative routing result uses a SCORE-derived per-video gate; the
reviewer objects that a router conditioned on video CONTENT might escape it.
The corner theorem says it cannot: any router whose OUTPUT is a convex mixture
of the calibrated expert scores is capped by the best corner ON EACH FAMILY,
REGARDLESS of what the gate reads. This tool instantiates that router and
measures it:

  * gate INPUT  = the frozen X-CLIP per-video embedding (L2-normed, clip rows
    mean-pooled) -- a video-language CONTENT representation from a model that
    is NOT one of the K=4 experts, so gate input (content encoding) and router
    output (convex mixture of the 4 calibrated scores) are cleanly separated,
    exactly the theorem's setting. (The per-frame dinov3/vjepa/freq/fsfm
    features.npz were purged in the 2026-07 disk cleanup; X-CLIP's are the
    only retained per-video features. They exist at s42 only and are FROZEN
    across router seeds -- the same convention as the FSFM expert scores.)
  * gate TARGET = the per-video oracle-winner expert (same definition as the
    score gate / run_winner_routing: argmin per-video BCE over the in-fold
    isotonic-calibrated expert scores);
  * gate MODELS = (a) strongly-regularized multinomial logistic with
    inner-GroupKFold C selection over TRAIN families (the repo learned C=1.0
    overfits OOD, see run_feature_probe._select_C) and (b) HistGBM, matching
    the score gate's model class (router_n._make_gate);
  * gate OUTPUT = soft class-probabilities as routing weights over the K=4
    calibrated scores (plus hard argmax routing).

Everything else reuses the paper's honest machinery verbatim: io_join scores
keyed (dataset, task, video_id, label), in-fold isotonic calibration and the
score combiners from run_operating_points.combiners_oof, leave-one-FAMILY-out
folds from the CURRENT family map (DFDM aliased into CDF -- guarded at
startup), family-macro AUC, and the paired family-cluster bootstrap. Feature
coverage after the join is reported and ALL combiners are evaluated on the
SAME covered videos, so every delta is paired.

Also reports the content-based winner-predictability q (out-of-family accuracy
of the winner predictor) next to the score-based q (the run_winner_ceiling
analogue, recomputed on the same covered videos/folds), so the verdict
separates "content does not raise q" from "higher q still cannot beat
calibrated global fusion".

Usage:
  python -m routing.run_content_router \
    --scores-root results/scores \
    --gate-features results/scores/xclip--32XC_s42 \
    --out results/analysis/content_router
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from routing import router_n
from routing.io_join import load_expert_scores, join_experts_n
from routing.oracle import oracle_labels_n, routed_scores_n
from routing.run_feature_probe import load_expert_features, build_blocks  # noqa: F401 (build_blocks: legacy entry)
from routing.run_operating_points import (
    CANON, FROZEN, VARIANT, combiners_oof, family_folds, family_of, group_macro,
    _recal_brier,
)
from routing.tier0_stats import paired_delta_ci
from routing.tier1_oracle_theorem import brier

CGRID = [1e-3, 3e-3, 1e-2]        # strong-reg regime (matches run_feature_probe)
COMBINERS = ["best_single", "mean", "stack", "invb", "gate"]
ROUTERS = ["logit_soft", "logit_hard", "gbm_soft", "gbm_hard"]


# ---------------------------------------------------------------- guards
def check_family_alias() -> None:
    """Refuse to run unless the CURRENT family map aliases DFDM into CDF.

    The 2026-07-10 audit showed DFDM's pristine reals are verbatim Celeb-DF
    reals; LOFO is only honest if they are held out together. Evaluated at call
    time so a stale/patched map is caught."""
    from routing import run_operating_points as op
    for k in ("DFDM", "DFDM-C23"):
        if op.FAMILY.get(k) != "CDF":
            raise RuntimeError(
                f"family map does not alias {k} -> CDF (got {op.FAMILY.get(k)!r}); "
                "the LOFO protocol would leak CDF reals -- refusing to run")


# ---------------------------------------------------------------- pairing
def attach_features(df: pd.DataFrame, expert_feats: dict[str, dict]):
    """Pair the SCORE join (io_join schema) with per-expert feature dicts.

    A row is covered iff EVERY expert has a feature at (dataset, task, video_id)
    AND the feature label agrees with the score label (guards the paired-id
    datasets, where a video_id exists with both labels). Returns
    (df_covered, X, coverage): X is the per-expert-block L2-normed concatenation
    aligned row-for-row with df_covered; coverage reports how many scored
    videos survive (all combiner comparisons then run on this SAME set)."""
    names = list(expert_feats)
    keys = list(zip(df["dataset"].astype(str), df["task"].astype(str),
                    df["video_id"].astype(str), df["label"].astype(int)))
    keep, acc = [], {n: [] for n in names}
    for i, (ds, task, vid, lab) in enumerate(keys):
        k = (ds, task, vid)
        entries = [expert_feats[n].get(k) for n in names]
        if any(e is None or int(e["label"]) != lab for e in entries):
            continue
        keep.append(i)
        for n, e in zip(names, entries):
            acc[n].append(e["feat"])
    out = df.iloc[keep].reset_index(drop=True)
    blocks = []
    for n in names:
        B = (np.stack(acc[n]).astype(np.float32) if acc[n]
             else np.zeros((0, 1), np.float32))
        B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
        blocks.append(B)
    X = (np.concatenate(blocks, axis=1) if len(out)
         else np.zeros((0, sum(b.shape[1] for b in blocks)), np.float32))
    per_ds = (df.assign(_c=False).assign(_c=df.index.isin(keep))
                .groupby("dataset")["_c"].agg(["size", "sum"]))
    coverage = {
        "n_scored": int(len(df)), "n_covered": int(len(out)),
        "coverage": float(len(out) / len(df)) if len(df) else 0.0,
        "per_dataset": {d: {"scored": int(r["size"]), "covered": int(r["sum"])}
                        for d, r in per_ds.iterrows()},
    }
    return out, X, coverage


# ---------------------------------------------------------------- router core
def _select_c_router(X, winner, grp, *, seed: int, cap: int = 8000) -> float:
    """Inner GroupKFold (over TRAIN families) C selection for the multiclass
    winner predictor; picks the grid C with best inner winner-accuracy. Mirrors
    run_feature_probe._select_C (strong-reg grid; no test peeking)."""
    rng = np.random.default_rng(seed)
    fams = np.unique(grp)
    k = min(3, len(fams))
    if k < 2 or len(np.unique(winner)) < 2:
        return 3e-3
    gkf = GroupKFold(n_splits=k)
    best_c, best_acc = 3e-3, -1.0
    for C in CGRID:
        accs = []
        for itr, ite in gkf.split(X, winner, groups=grp):
            if len(np.unique(winner[itr])) < 2:
                continue
            if len(itr) > cap:
                itr = rng.choice(itr, cap, replace=False)
            sc = StandardScaler().fit(X[itr])
            clf = LogisticRegression(max_iter=800, C=C).fit(sc.transform(X[itr]), winner[itr])
            accs.append(float((clf.predict(sc.transform(X[ite])) == winner[ite]).mean()))
        m = float(np.mean(accs)) if accs else -1.0
        if m > best_acc:
            best_acc, best_c = m, C
    return best_c


_REPO = Path(__file__).resolve().parents[2]

def router_oof(X, C, y, folds, *, model: str, seed: int = 0, grp=None,
               gbm_cap: int = 12000) -> dict:
    """Feature-conditioned router, trained in-fold on the oracle-winner target.

    X: [N,D] router input features; C: [N,K] OOF-calibrated expert scores (from
    combiners_oof, so C[te] was calibrated inside each fold's train half).
    Returns W (soft weights), soft/hard routed OOF scores, the oracle winner,
    and q = out-of-family accuracy of the hard prediction (the router's realized
    winner-predictability). `model` in {"logit", "gbm"}; GBM subsamples train
    rows to `gbm_cap` (uniform, seeded) for tractability."""
    X = np.asarray(X, float); C = np.asarray(C, float); y = np.asarray(y, int)
    N, K = C.shape
    winner = oracle_labels_n([C[:, k] for k in range(K)], y)
    W = np.zeros((N, K))
    pred = np.zeros(N, int)
    rng = np.random.default_rng(seed)
    chosen_c: list[float] = []
    for tr, te in folds:
        if len(np.unique(winner[tr])) < 2:            # degenerate: one expert always wins
            maj = int(np.bincount(winner[tr]).argmax())
            W[te, maj] = 1.0
            pred[te] = maj
            continue
        if model == "gbm":
            itr = rng.choice(tr, gbm_cap, replace=False) if len(tr) > gbm_cap else tr
            clf = router_n._make_gate("gbm", seed).fit(X[itr], winner[itr])
            W[te] = router_n._proba_to_weights(clf, X[te], K)
        else:
            Cf = (_select_c_router(X[tr], winner[tr], np.asarray(grp)[tr], seed=seed)
                  if grp is not None else 3e-3)
            chosen_c.append(Cf)
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=1000, C=Cf).fit(sc.transform(X[tr]), winner[tr])
            Wte = np.zeros((len(te), K))
            proba = clf.predict_proba(sc.transform(X[te]))
            for j, cls in enumerate(clf.classes_):
                Wte[:, int(cls)] = proba[:, j]
            W[te] = Wte
        pred[te] = np.argmax(W[te], axis=1)
    soft = (W * C).sum(axis=1)
    hard = routed_scores_n([C[:, k] for k in range(K)], pred)
    return {"W": W, "soft": soft, "hard": hard, "pred": pred, "winner": winner,
            "q": float((pred == winner).mean()), "chosen_c": chosen_c}


# ---------------------------------------------------------------- per-seed gate
def run_content_gate(df: pd.DataFrame, X: np.ndarray, *, n_boot: int = 2000,
                     seed: int = 0, gbm_cap: int = 12000) -> dict:
    """All combiners + both content routers on the SAME covered videos/folds."""
    y = df["label"].astype(int).to_numpy()
    grp = df["dataset"].map(family_of).to_numpy()
    pred_cols = [c for c in df.columns if c.startswith("p_")]
    folds = family_folds(df)
    Z, C, _ = combiners_oof(df, pred_cols, folds, seed)
    best_k = int(np.argmax([group_macro(y, C[:, k], grp, lambda a, b: roc_auc_score(a, b))
                            for k in range(C.shape[1])]))

    r_logit = router_oof(X, C, y, folds, model="logit", seed=seed, grp=grp)
    r_gbm = router_oof(X, C, y, folds, model="gbm", seed=seed, grp=grp, gbm_cap=gbm_cap)
    # score-based q on the SAME folds/videos (the run_winner_ceiling analogue),
    # so the q comparison is apples-to-apples with the feature-based routers.
    r_score = router_oof(router_n._expert_feats_n(C), C, y, folds, model="gbm",
                         seed=seed, grp=grp, gbm_cap=gbm_cap)

    scores = {"best_single": C[:, best_k],
              **{c: Z[c] for c in ("mean", "stack", "invb", "gate")},
              "logit_soft": r_logit["soft"], "logit_hard": r_logit["hard"],
              "gbm_soft": r_gbm["soft"], "gbm_hard": r_gbm["hard"]}

    def macro(s):
        return group_macro(y, s, grp, lambda a, b: roc_auc_score(a, b))

    counts = np.bincount(r_gbm["winner"], minlength=C.shape[1])
    res = {
        "n_videos": int(len(df)), "n_families": int(len(set(grp))),
        "n_folds": len(folds), "feature_dim": int(X.shape[1]),
        "experts": [c.removeprefix("p_") for c in pred_cols],
        "best_single": pred_cols[best_k].removeprefix("p_"),
        "winner_counts": counts.tolist(),
        "macro_auc": {c: macro(s) for c, s in scores.items()},
        "micro_auc": {c: float(roc_auc_score(y, s)) for c, s in scores.items()},
        "brier": {c: brier(s, y) for c, s in scores.items()},
        "recal_brier": {c: _recal_brier(s, y, seed=seed) for c, s in scores.items()},
        "q": {"q_feature_logit": r_logit["q"], "q_feature_gbm": r_gbm["q"],
              "q_score_gbm": r_score["q"],
              "q_majority": float(counts.max() / counts.sum()),
              "logit_chosen_C": r_logit["chosen_c"]},
        "ci_router_minus": {
            r: {ref: paired_delta_ci(scores[r], scores[ref], y, grp,
                                     n_boot=n_boot, seed=seed)
                for ref in ("invb", "mean", "gate")}
            for r in ROUTERS},
        "n_boot": n_boot,
    }
    # per-family breakdown for the best content router vs invb (where would it win?)
    best_router = max(ROUTERS, key=lambda r: res["macro_auc"][r])
    res["best_router"] = best_router
    per_family = []
    for g in sorted(set(grp)):
        m = grp == g
        if len(np.unique(y[m])) < 2:
            continue
        per_family.append({
            "family": str(g), "n": int(m.sum()),
            "router_auc": float(roc_auc_score(y[m], scores[best_router][m])),
            "invb_auc": float(roc_auc_score(y[m], scores["invb"][m]))})
    res["per_family"] = per_family
    # raw OOF arrays for the pooled 3-seed CI (stripped from the JSON by main)
    res["_scores"] = {c: np.asarray(scores[c], float) for c in ("invb", "mean", "gate") + tuple(ROUTERS)}
    ci = res["ci_router_minus"][best_router]["invb"]
    beats = res["macro_auc"][best_router] > res["macro_auc"]["invb"] and ci["significant"]
    res["verdict"] = (
        "CONTENT ROUTER BEATS invb -- revisit the negative routing result"
        if beats else
        "CONTENT ROUTER does NOT beat invb -- the corner theorem caps feature-"
        "conditioned routing too (gate input does not matter; the output is "
        "still a within-hull mixture)")
    return res


# ---------------------------------------------------------------- multi-seed
def _agg(vals):
    a = np.asarray([v for v in vals if v is not None and not np.isnan(v)], float)
    if not len(a):
        return {"mean": None, "std": None, "values": []}
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "values": [float(v) for v in a]}


def load_seed_inputs(scores_root: Path, gate_feats: dict[str, dict], seed: int,
                     fsfm_seed: int, experts=CANON):
    """Score join (io_join, the paper's loader) + paired gate-feature matrix.

    FSFM is frozen across seeds (FROZEN/{fsfm_seed}), matching the whole
    pipeline (run_operating_points / run_family_robustness --fsfm-seed).
    `gate_feats` is the (seed-independent) content-feature dict, e.g.
    {"xclip": load_expert_features(<xclip dir>)}."""
    tags = {n: f"{n}--{VARIANT[n]}_s{fsfm_seed if n in FROZEN else seed}" for n in experts}
    df = join_experts_n({n: load_expert_scores(scores_root / tags[n]) for n in experts})
    dfc, X, coverage = attach_features(df, gate_feats)
    coverage["tags"] = tags
    return dfc, X, coverage


def _f(a):
    return "--" if a is None or a.get("mean") is None else f"{a['mean']:.4f}±{a['std']:.4f}"


def _render_md(res: dict) -> str:
    seeds = res["seeds"]
    L = ["# Content-aware routing network (LOFO) -- WACV'27 R2, Reviewer Mb3k W1", ""]
    L.append("Router INPUT = frozen X-CLIP per-video content embedding (L2-normed, "
             f"dim {res['per_seed'][str(seeds[0])]['feature_dim']}; a model NOT among the K=4 "
             "experts, frozen at s42 across router seeds like the FSFM expert); "
             "TARGET = per-video oracle winner; OUTPUT = soft weights over the K=4 "
             "in-fold-calibrated expert scores. Same joined videos, LOFO folds "
             "(DFDM aliased into CDF), family-macro AUC and paired family-cluster "
             "bootstrap as the paper's Table 1 machinery.")
    L.append("")
    cov = res["coverage"][str(seeds[0])]
    L.append(f"- experts: {', '.join(res['per_seed'][str(seeds[0])]['experts'])} "
             f"(fsfm frozen at s{res['fsfm_seed']}); gate features: {res['args']['gate_features']}")
    L.append(f"- coverage (s{seeds[0]}): {cov['n_covered']}/{cov['n_scored']} scored videos "
             f"({100 * cov['coverage']:.2f}%) have a gate feature; ALL combiners "
             "are compared on this same covered set (paired)")
    L.append(f"- families (held-out units): {res['per_seed'][str(seeds[0])]['n_families']}")
    L.append("- reference: operating_points_dfdm_alias LOFO invb macro = 0.9492 (3-seed mean, "
             "full join); the invb column below is the same combiner restricted to the covered set")
    L.append("")
    L.append("## Family-macro AUC (mean±std over seeds " + str(seeds) + ")")
    L.append("")
    cols = COMBINERS + ROUTERS
    L.append("| metric | " + " | ".join(f"**{c}**" if c in ("invb", "gbm_soft") else c for c in cols) + " |")
    L.append("|---" * (len(cols) + 1) + "|")
    for key, lab in [("macro_auc", "macro AUC"), ("micro_auc", "micro AUC"),
                     ("brier", "Brier (raw OOF)"), ("recal_brier", "Brier (recal)")]:
        L.append(f"| {lab} | " + " | ".join(_f(res["pooled"][key][c]) for c in cols) + " |")
    L.append("")
    L.append("## Winner-predictability q (out-of-family accuracy of the winner predictor)")
    L.append("")
    L.append("| q | " + " | ".join(f"s{s}" for s in seeds) + " | mean±std |")
    L.append("|---" * (len(seeds) + 2) + "|")
    for qk in ("q_feature_logit", "q_feature_gbm", "q_score_gbm", "q_majority"):
        vals = [res["per_seed"][str(s)]["q"][qk] for s in seeds]
        L.append(f"| {qk} | " + " | ".join(f"{v:.4f}" for v in vals) + f" | {_f(_agg(vals))} |")
    L.append("")
    L.append("## Paired family-cluster bootstrap (router − reference, macro AUC, per seed)")
    for s in seeds:
        ps = res["per_seed"][str(s)]
        L.append("")
        L.append(f"**seed {s}**")
        for r in ROUTERS:
            parts = []
            for ref in ("invb", "mean", "gate"):
                ci = ps["ci_router_minus"][r][ref]
                sig = "sig" if ci["significant"] else "n.s."
                parts.append(f"vs {ref}: {100 * ci['delta']:+.2f}pp "
                             f"[{100 * ci['lo']:+.2f}, {100 * ci['hi']:+.2f}] ({sig})")
            L.append(f"- {r}: " + "; ".join(parts))
    L.append("")
    L.append("## Pooled (3-seed concatenated) paired CI vs invb")
    for r in ROUTERS:
        ci = res["pooled_ci_vs_invb"][r]
        sig = "significant" if ci["significant"] else "n.s."
        L.append(f"- {r} − invb: {100 * ci['delta']:+.2f}pp "
                 f"[{100 * ci['lo']:+.2f}, {100 * ci['hi']:+.2f}] p={ci['p_two_sided']:.3f} ({sig})")
    L.append("")
    L.append(f"**Verdict: {res['verdict']}**")
    L.append("")
    L.append("Repro: `PYTHONPATH=. python -m tools.routing.run_content_router "
             f"--scores-root {res['args']['scores_root']} "
             f"--gate-features {res['args']['gate_features']} "
             f"--seeds {' '.join(str(s) for s in seeds)} --fsfm-seed {res['fsfm_seed']} "
             f"--n-boot {res['args']['n_boot']} --out {res['args']['out']}`")
    return "\n".join(L) + "\n"


def main() -> int:
    base = _REPO / "results"
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root", type=Path, default=base / "scores")
    ap.add_argument("--gate-features", type=Path, default=base / "scores" / "xclip--32XC_s42",
                    help="content-feature dir (per_dataset/*/features.npz); frozen across seeds")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 1729])
    ap.add_argument("--fsfm-seed", type=int, default=42, help="FSFM is frozen; one tag serves all seeds")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--gbm-cap", type=int, default=12000,
                    help="max train rows per fold for the GBM router (uniform subsample, seeded)")
    ap.add_argument("--out", type=Path, default=base / "analysis" / "content_router")
    a = ap.parse_args()

    check_family_alias()
    gate_feats = {"xclip": load_expert_features(a.gate_features)}
    print(f"[gate] {a.gate_features}: {len(gate_feats['xclip'])} per-video content features")
    per_seed, coverage, acc = {}, {}, {"scores": [], "y": [], "grp": []}
    for seed in a.seeds:
        df, X, cov = load_seed_inputs(a.scores_root, gate_feats, seed, a.fsfm_seed)
        print(f"[s{seed}] covered {cov['n_covered']}/{cov['n_scored']} "
              f"({100 * cov['coverage']:.2f}%), feature dim {X.shape[1]}")
        res = run_content_gate(df, X, n_boot=a.n_boot, seed=seed, gbm_cap=a.gbm_cap)
        per_seed[str(seed)] = res
        coverage[str(seed)] = cov
        y = df["label"].astype(int).to_numpy()
        grp = df["dataset"].map(family_of).to_numpy()
        acc["scores"].append(res.pop("_scores"))   # raw OOF arrays for the pooled CI
        acc["y"].append(y)
        acc["grp"].append(grp)
        print(f"[s{seed}] macro invb={res['macro_auc']['invb']:.4f} "
              + " ".join(f"{r}={res['macro_auc'][r]:.4f}" for r in ROUTERS)
              + f"  q_feat(gbm)={res['q']['q_feature_gbm']:.3f} q_score={res['q']['q_score_gbm']:.3f}")

    pooled = {key: {c: _agg([per_seed[str(s)][key][c] for s in a.seeds])
                    for c in COMBINERS + ROUTERS}
              for key in ("macro_auc", "micro_auc", "brier", "recal_brier")}
    yA = np.concatenate(acc["y"]); gA = np.concatenate(acc["grp"])

    def _cat(c):
        return np.concatenate([s[c] for s in acc["scores"]])

    pooled_ci = {r: paired_delta_ci(_cat(r), _cat("invb"), yA, gA,
                                    n_boot=a.n_boot, seed=0) for r in ROUTERS}

    best_router = max(ROUTERS, key=lambda r: pooled["macro_auc"][r]["mean"])
    ci = pooled_ci[best_router]
    beats = ci["delta"] > 0 and ci["significant"]
    verdict = (
        "CONTENT ROUTER BEATS invb (pooled) -- revisit the negative routing result"
        if beats else
        "CONTENT-AWARE ROUTING does NOT beat calibrated global fusion (invb) under "
        "LOFO -- consistent with the corner theorem: conditioning the gate on frozen "
        "video features (not just scores) changes the weights, not the reachable hull")

    res = {"seeds": list(a.seeds), "fsfm_seed": a.fsfm_seed,
           "args": {"scores_root": str(a.scores_root), "gate_features": str(a.gate_features),
                    "n_boot": a.n_boot, "gbm_cap": a.gbm_cap, "out": str(a.out)},
           "per_seed": per_seed, "coverage": coverage, "pooled": pooled,
           "pooled_ci_vs_invb": pooled_ci, "best_router_pooled": best_router,
           "verdict": verdict}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(res, indent=2))
    md = _render_md(res)
    (a.out / "CONTENT_ROUTER_VERDICT.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
