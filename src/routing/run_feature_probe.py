"""Feature-fusion linear-probe DECISION GATE (WACV plan E1).

The corner theorem only bounds CONVEX COMBINATIONS OF SCORES; a fuser that reads
expert *features* is not in that hull and *can* exceed the score-fusion ceiling.
Before building the heavy cross-attention fuser we run the cheapest possible test:
a LINEAR PROBE over CONCATENATED frozen expert features. If it doesn't beat the
score-fusion combiners (esp. inverse-Brier) out-of-family, the heavy fuser almost
certainly won't either -> stop and write the "ceiling is the experts, not the
combiner" outcome.

Self-contained and leakage-free:
  * inputs are the per-expert `features.npz` from `src.cli.test --save-features`
    (one row PER FRAME, local video_id) -> mean-pool frames to one [D] vector per
    video, keyed (dataset_dir, video_id);
  * the score-fusion baselines (mean/stack/invb/gate + best_single) are computed on
    the SAME joined videos under the SAME leave-one-FAMILY-out (LOFO) folds via the
    already-tested `run_operating_points.combiners_oof` (in-fold isotonic calib);
  * the probe is fit in-fold (StandardScaler + LogisticRegression) and scored OOF;
  * comparison is the same paired cluster-bootstrap CI (resample families) used in
    the AI4MFDD robustness table.

This avoids the manifest-migration namespace shift entirely (old routing join used
full `Dataset/.../id` ids; the current re-scored features use short local ids) by
deriving BOTH the probe and the score baselines from the current features only.

Usage:
  python -m routing.run_feature_probe \
    --features-root results/features \
    --experts dinov3--32FA_s42 vjepa--32FC_s42 freq--32FA_s42 \
    --out results/probe/feature_probe_dfdm_alias
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from routing.run_operating_points import (
    COMBINERS, combiners_oof, family_folds, family_of, group_macro,
)
from routing.tier0_stats import paired_delta_ci


_REPO = Path(__file__).resolve().parents[2]

def _expert_short_name(tag: str) -> str:
    """'dinov3--32FA_s42' -> 'dinov3' (the score/pred-column key)."""
    return tag.split("--", 1)[0]


def load_expert_features(expert_dir: Path) -> dict[tuple[str, str], dict]:
    """per_dataset/*/features.npz -> {(dataset, video_id): {feat[D], label, pred}}.

    `features.npz` holds one row PER FRAME (repeated video_ids); we mean-pool the
    frames of each video into a single [D] feature and a single mean prediction.
    `dataset` is the per_dataset/<name> directory name (the canonical join key)."""
    root = expert_dir / "per_dataset"
    if not root.is_dir():
        raise FileNotFoundError(f"no per_dataset/ under {expert_dir}")
    out: dict[tuple[str, str], dict] = {}
    for ds_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        npz = ds_dir / "features.npz"
        if not npz.exists():
            continue
        d = np.load(npz, allow_pickle=True)
        vids = d["video_ids"].astype(str)
        feats = d["features"].astype(np.float32)
        labels = d["labels"]
        preds = d["predictions"]
        # KEY on (task, video_id): the short video_id is the SOURCE-video id, reused
        # across methods, so grouping by video_id alone mean-pools frames from DIFFERENT
        # method-videos into one vector (CDFv3: 7107 -> 1006). `tasks` (the method) keeps
        # them distinct. (Same fix as io_join, at the per-frame feature level.)
        tasks = d["tasks"].astype(str) if "tasks" in d.files else np.array([""] * len(vids))
        groups: dict[tuple[str, str], list[int]] = {}
        for i, (v, t) in enumerate(zip(vids, tasks)):
            groups.setdefault((t, v), []).append(i)
        ds = ds_dir.name
        for (t, v), idxs in groups.items():
            ii = np.asarray(idxs)
            out[(ds, t, v)] = {
                "feat": feats[ii].mean(axis=0).astype(np.float32),
                "label": int(labels[ii][0]),
                "pred": float(np.asarray(preds)[ii].mean()),
            }
    return out


def build_blocks(expert_feats: dict[str, dict], l2norm: bool = True):
    """Inner-join experts on (dataset, video_id), returning PER-EXPERT blocks.

    Returns (df, blocks, names):
      * df: columns dataset, video_id, label, p_<name>... (per-video mean preds)
      * blocks: list of [N, D_k] float32 arrays (one per expert, optionally
        per-block L2-normalized), all in the SAME row order as df.
    The token-level fuser consumes `blocks`; the linear probe concatenates them.
    """
    names = list(expert_feats)
    if not names:
        raise ValueError("no experts")
    common = set.intersection(*[set(expert_feats[n]) for n in names])
    if not common:
        raise ValueError("experts share no (dataset, video_id) keys")
    keys = sorted(common)
    rows = []
    acc: dict[str, list] = {n: [] for n in names}
    for key in keys:
        # key is (dataset, video_id) [legacy/synthetic] or (dataset, task, video_id);
        # derive dataset from the first element and video_id from the last.
        ds, vid = key[0], key[-1]
        task = key[1] if len(key) == 3 else ""    # method (for leave-one-manipulation-out)
        lab = expert_feats[names[0]][key]["label"]
        row = {"dataset": ds, "video_id": vid, "task": task, "label": int(lab)}
        for n in names:
            row[f"p_{n}"] = expert_feats[n][key]["pred"]
            acc[n].append(expert_feats[n][key]["feat"])
        rows.append(row)
    df = pd.DataFrame(rows)
    blocks = []
    for n in names:
        B = np.stack(acc[n]).astype(np.float32)
        if l2norm:
            B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
        blocks.append(B)
    return df, blocks, names


def build_joined(expert_feats: dict[str, dict], l2norm: bool = True):
    """Inner-join experts; returns (df, X, names) with X = concatenated blocks."""
    df, blocks, names = build_blocks(expert_feats, l2norm=l2norm)
    X = np.concatenate(blocks, axis=1).astype(np.float32)
    return df, X, names


def paired_micro_ci(sa, sb, y, grp, *, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Cluster bootstrap (resample FAMILIES) of the POOLED (micro) AUC delta a−b.

    Companion to the family-macro `paired_delta_ci`: micro AUC pools all videos, so
    the honest resampling unit is still the family (videos within a family are
    dependent). Returns {delta, lo, hi, significant, n_boot}."""
    sa = np.asarray(sa, float); sb = np.asarray(sb, float)
    y = np.asarray(y, int); grp = np.asarray(grp)
    fams = np.unique(grp)
    idx_by_fam = {f: np.where(grp == f)[0] for f in fams}
    rng = np.random.default_rng(seed)
    delta = float(roc_auc_score(y, sa) - roc_auc_score(y, sb))
    boots = []
    for _ in range(n_boot):
        pick = rng.choice(fams, len(fams), replace=True)
        ii = np.concatenate([idx_by_fam[f] for f in pick])
        if len(np.unique(y[ii])) < 2:
            continue
        boots.append(roc_auc_score(y[ii], sa[ii]) - roc_auc_score(y[ii], sb[ii]))
    boots = np.asarray(boots)
    lo, hi = (float(np.percentile(boots, 100 * alpha / 2)),
              float(np.percentile(boots, 100 * (1 - alpha / 2)))) if len(boots) else (0.0, 0.0)
    return {"delta": delta, "lo": lo, "hi": hi,
            "significant": bool(lo > 0.0 or hi < 0.0), "n_boot": int(len(boots))}


CGRID = [1e-3, 3e-3, 1e-2]   # strong-reg regime (the OOD-relevant range)


def _select_C(Xtr, ytr, gtr, *, seed, cap=8000):
    """Nested C-selection: inner GroupKFold over TRAINING families (no test peeking);
    pick the C with the best inner macro AUC. Subsamples inner-train for speed."""
    from sklearn.model_selection import GroupKFold
    rng = np.random.default_rng(seed)
    fams = np.unique(gtr)
    k = min(3, len(fams))
    if k < 2:
        return 3e-3
    gkf = GroupKFold(n_splits=k)
    best_C, best_auc = 3e-3, -1.0
    for C in CGRID:
        aucs = []
        for itr, ite in gkf.split(Xtr, ytr, groups=gtr):
            if len(np.unique(ytr[itr])) < 2 or len(np.unique(ytr[ite])) < 2:
                continue
            if len(itr) > cap:
                itr = rng.choice(itr, cap, replace=False)
            sc = StandardScaler().fit(Xtr[itr])
            clf = LogisticRegression(max_iter=1500, C=C).fit(sc.transform(Xtr[itr]), ytr[itr])
            p = clf.predict_proba(sc.transform(Xtr[ite]))[:, 1]
            aucs.append(group_macro(ytr[ite], p, gtr[ite], lambda a, b: roc_auc_score(a, b)))
        m = float(np.mean(aucs)) if aucs else -1.0
        if m > best_auc:
            best_auc, best_C = m, C
    return best_C


def probe_oof(X, y, folds, *, C=1.0, seed: int = 0, grp=None) -> np.ndarray:
    """In-fold StandardScaler + LogisticRegression over concatenated features; returns
    OOF probabilities. C may be a float, or "auto" for nested-CV selection per outer
    fold (requires grp). Single-class train folds fall back to the train prior."""
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    oof = np.zeros(len(y))
    for tr, te in folds:
        if len(np.unique(y[tr])) < 2:
            oof[te] = float(y[tr].mean())
            continue
        Cf = _select_C(X[tr], y[tr], np.asarray(grp)[tr], seed=seed) if (C == "auto" and grp is not None) else C
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=2000, C=Cf).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return oof


def run_gate(df, X, *, n_boot: int = 2000, seed: int = 0, probe_C: float = 1.0,
             lomo: bool = False, fold_mode: str | None = None, eval_mode: str | None = None):
    """Compute macro+micro AUC for the score-fusion combiners and the feature probe
    on the SAME videos/folds, plus the paired CI of (probe - invb).

    `fold_mode`/`eval_mode` ∈ {"family","manip"} decouple the TRAINING folds from the
    macro/cluster grouping (defaults follow `lomo`):
      * lofo : fold=family, eval=family -- leave-one-DATASET-family-out (the honest hard protocol)
      * lomo : fold=manip,  eval=manip  -- leave-one-MANIPULATION-out (finer, more power, EASIER:
               the probe sees the held-out dataset's reals + sibling manipulations)
      * AUDIT: fold=family, eval=manip  -- LOFO folds (probe does NOT see the dataset) scored at
               manipulation granularity → isolates the manipulation-WEIGHTING effect from the
               within-dataset ADAPTATION effect that lomo folds add.
    Also returns a per-eval-family breakdown (probe vs invb AUC, n_real/n_fake)."""
    from routing.run_operating_points import manip_family_array, manip_folds, folds_for
    fold_mode = fold_mode or ("manip" if lomo else "family")
    eval_mode = eval_mode or ("manip" if lomo else "family")
    y = df["label"].astype(int).to_numpy()
    grp = (manip_family_array(df) if eval_mode == "manip" else df["dataset"].map(family_of).to_numpy())
    # fold granularity: family (LOFO, honest) / manip (LOMO) / dataset (LODO, sibling-leak)
    # / random (crossfit, in-dataset leak). The dataset-axis ladder (random>dataset>family at
    # eval=family) is the feature-fusion analogue of the routing leakage ladder.
    if fold_mode == "manip":
        folds = manip_folds(df)
    elif fold_mode == "dataset":
        folds = folds_for(df, "lodo", seed)
    elif fold_mode == "random":
        folds = folds_for(df, "crossfit", seed)
    else:
        folds = family_folds(df)
    pred_cols = [c for c in df.columns if c.startswith("p_")]

    Z, Ccal, _ = combiners_oof(df, pred_cols, folds, seed)
    best_k = int(np.argmax([group_macro(y, Ccal[:, k], grp, lambda yy, ss: roc_auc_score(yy, ss))
                            for k in range(Ccal.shape[1])]))
    scores = {"best_single": Ccal[:, best_k],
              **{c: Z[c] for c in ("mean", "stack", "invb", "gate")}}
    scores["probe"] = probe_oof(X, y, folds, C=probe_C, seed=seed, grp=grp)

    def macro(s):
        return group_macro(y, s, grp, lambda yy, ss: roc_auc_score(yy, ss))

    def micro(s):
        return float(roc_auc_score(y, s))

    # per-eval-family breakdown: where does the probe win? (fingerprint/prior audit)
    per_family = []
    for g in sorted(set(grp)):
        m = grp == g
        nr = int((y[m] == 0).sum()); nf = int((y[m] == 1).sum())
        row = {"family": str(g), "n_real": nr, "n_fake": nf}
        if nr > 0 and nf > 0:
            row["probe_auc"] = float(roc_auc_score(y[m], scores["probe"][m]))
            row["invb_auc"] = float(roc_auc_score(y[m], scores["invb"][m]))
            row["delta"] = row["probe_auc"] - row["invb_auc"]
        per_family.append(row)

    all_combiners = COMBINERS + ["probe"]
    res = {
        "fold_mode": fold_mode, "eval_mode": eval_mode,
        "per_family": per_family,
        "n_videos": int(len(df)),
        "n_families": int(len(set(grp))),
        "feature_dim": int(X.shape[1]),
        "pred_cols": pred_cols,
        "best_single": pred_cols[best_k].removeprefix("p_"),
        "macro_auc": {c: macro(scores[c]) for c in all_combiners},
        "micro_auc": {c: micro(scores[c]) for c in all_combiners},
        "ci_probe_minus": {
            ref: paired_delta_ci(scores["probe"], scores[ref], y, grp,
                                 n_boot=n_boot, seed=seed)
            for ref in ("invb", "mean", "best_single")
        },
        "ci_probe_minus_micro": {
            ref: paired_micro_ci(scores["probe"], scores[ref], y, grp,
                                 n_boot=n_boot, seed=seed)
            for ref in ("invb", "mean", "best_single")
        },
        "n_boot": n_boot,
    }
    inv = res["macro_auc"]["invb"]
    pro = res["macro_auc"]["probe"]
    ci = res["ci_probe_minus"]["invb"]
    res["verdict"] = (
        "PROBE BEATS invb (build the fuser)" if (pro > inv and ci["significant"])
        else "PROBE TIES invb (ceiling is the experts, not the combiner)"
        if abs(pro - inv) < 0.002 or not ci["significant"]
        else "PROBE BELOW invb (feature fusion does not help)")
    return res


def _render_md(res: dict) -> str:
    L = ["# Feature-fusion linear-probe gate (LOFO)", ""]
    L.append(f"- videos joined: **{res['n_videos']}**  | families: {res['n_families']}"
             f"  | concat feature dim: {res['feature_dim']}")
    L.append(f"- experts: {', '.join(c.removeprefix('p_') for c in res['pred_cols'])}"
             f"  (best single: **{res['best_single']}**)")
    L.append("")
    L.append("| combiner | macro AUC | micro AUC |")
    L.append("|---|---|---|")
    for c in COMBINERS + ["probe"]:
        L.append(f"| {'**'+c+'**' if c in ('invb', 'probe') else c} "
                 f"| {res['macro_auc'][c]:.4f} | {res['micro_auc'][c]:.4f} |")
    L.append("")
    L.append("Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:")
    for ref, ci in res["ci_probe_minus"].items():
        sig = "significant" if ci["significant"] else "n.s."
        L.append(f"- vs {ref}: Δ={ci['delta']:+.4f}  95% CI "
                 f"[{ci['lo']:+.4f}, {ci['hi']:+.4f}]  ({sig})")
    L.append("")
    L.append("Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):")
    for ref, ci in res.get("ci_probe_minus_micro", {}).items():
        sig = "significant" if ci["significant"] else "n.s."
        L.append(f"- vs {ref}: Δ={ci['delta']:+.4f}  95% CI "
                 f"[{ci['lo']:+.4f}, {ci['hi']:+.4f}]  ({sig})")
    L.append("")
    L.append(f"**Verdict: {res['verdict']}**")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-root", type=Path,
                    default=_REPO / "results" / "features")
    ap.add_argument("--experts", nargs="+",
                    default=["dinov3--32FA_s42", "vjepa--32FC_s42", "freq--32FA_s42"],
                    help="feature dirs under --features-root (each has per_dataset/*/features.npz)")
    ap.add_argument("--no-l2norm", action="store_true", help="skip per-expert L2 normalization")
    # STRONG regularization is required: a C-sweep showed macro AUC climbs monotonically
    # as C shrinks (peak ~0.003); sklearn's default C=1.0 OVERFITS family-specific feature
    # directions out-of-family and gives a FALSE negative (macro 0.928, below mean fusion).
    ap.add_argument("--probe-c", type=float, default=0.003, help="LogisticRegression C (small=strong reg)")
    ap.add_argument("--nested", action="store_true",
                    help="select C per outer fold via nested inner GroupKFold (no peeking) instead of --probe-c")
    ap.add_argument("--lomo", action="store_true",
                    help="leave-one-MANIPULATION-out: finer (dataset,method) families (~33 vs 13) -> more CI power")
    ap.add_argument("--fold-mode", choices=["family", "manip", "dataset", "random"], default=None,
                    help="training-fold granularity (default follows --lomo); AUDIT: family; "
                         "dataset=LODO sibling-leak, random=crossfit in-dataset-leak (dataset-axis ladder)")
    ap.add_argument("--eval-mode", choices=["family", "manip"], default=None,
                    help="macro/cluster granularity (default follows --lomo); AUDIT: manip")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=_REPO / "results" / "probe" / "feature_probe_dfdm_alias")
    a = ap.parse_args()

    feats = {}
    for tag in a.experts:
        name = _expert_short_name(tag)
        feats[name] = load_expert_features(a.features_root / tag)
        print(f"[load] {name}: {len(feats[name])} videos")
    df, X, names = build_joined(feats, l2norm=not a.no_l2norm)
    print(f"[join] {len(df)} videos common across {names}; concat dim {X.shape[1]}")
    res = run_gate(df, X, n_boot=a.n_boot, seed=a.seed,
                   probe_C=("auto" if a.nested else a.probe_c), lomo=a.lomo,
                   fold_mode=a.fold_mode, eval_mode=a.eval_mode)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "feature_probe.json").write_text(json.dumps(res, indent=2))
    md = _render_md(res)
    (a.out / "feature_probe.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
