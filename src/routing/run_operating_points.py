"""Operating-point & combiner analysis for the AI4MFDD routing study (honest tables).

For the 4-expert set (vjepa, dinov3, fsfm, freq) over 3 seeds, under THREE protocols --
crossfit, LODO (leave-one-dataset-out), and **LOFO (leave-one-FAMILY-out)** -- compare the
combiners {best-single, mean-fusion, logistic-stack, inverse-Brier, per-video gate} on:
  - ranking / low-FPR: macro AUC, pAUC@5%FPR, TPR@FPR=1%  (rank metrics, recal-invariant)
  - calibration:        Brier, log-loss, ECE for mean-fusion {raw, +isotonic, +temperature} and gate
Reports per-seed values, mean +/- std, and #seeds each combiner beats each baseline -- so the
positive headline (fusion > best single; stack > mean) and the negative one (gate not > mean
under LOFO) are both locked with per-seed robustness. CPU-only.

Reuses router_n (calibration + gate), tier1 proper-scoring rules, tier0 macro_auc.
Writes operating_points.{json,md}.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.optimize import minimize_scalar

from routing.io_join import load_expert_scores, join_experts_n
from routing.calibration import IsotonicCalibrator
from routing.oracle import oracle_labels_n
from routing import router_n
from routing.splits import lodo_indices, kfold_indices
from routing.tier0_stats import paired_delta_ci
from routing.tier1_oracle_theorem import brier, log_loss

CANON = ["vjepa", "dinov3", "fsfm", "freq"]
# VARIANT also carries the opt-in 5th expert (xclip @ 32XC) for the K=5 diversity-law
# extension; CANON stays 4-wide so default analyses are unchanged.
VARIANT = {"vjepa": "32FC", "dinov3": "32FA", "fsfm": "32FA", "freq": "32FA", "xclip": "32XC"}
FROZEN = {"fsfm"}
FAMILY = {**{f"FF-{m}-C23": "FFpp" for m in ("ORIGINAL", "DF", "F2F", "FS", "FSH", "NT")},
          # Hive (HolyGrail) dataset dir names: the FF++ manip subsets carry no -C23
          # suffix and DFDC-P is hyphenated; additive aliases so LOFO groups them with
          # their WACV-named siblings (PLAN_V2 §A.4). WACV keys above are unchanged.
          **{f"FF-{m}": "FFpp" for m in ("DF", "F2F", "FS", "FSH", "NT")},
          "DFDC-P": "DFDC",
          **{f"CDFv{i}": "CDF" for i in (1, 2, 3)},
          "DFDC": "DFDC", "DFDCP": "DFDC", "DSv1": "DS", "DSv2": "DS",
          # audit 2026-07-10: DFDM's pristine reals are verbatim Celeb-DF reals
          # (48/178 shared with CDFv2 AND CDFv3, 2 with CDFv1, by video_id) — it was
          # NOT a leak-free singleton. Alias into CDF so LOFO holds them out together.
          # Artifacts generated before this date used the old grouping (DFDM singleton).
          "DFDM-C23": "CDF", "DFDM": "CDF",
          # AV-Deepfake1M++ (Talklip lip-sync panel). DECLARED, not defaulted:
          # `family_of` falls back to `FAMILY.get(dataset, dataset)`, which
          # silently promotes an unmapped dataset to its own independent
          # singleton family. That silence is what produced the DFDM defect
          # above, so this dataset gets an explicit entry and
          # tests/datasets/test_avdf1mpp_family_declaration.py fails if it is
          # ever removed.
          #
          # It maps to its OWN family, and here is the disclosure that entitles
          # it to: after the pre-registered exclusion of the 93 VoxCeleb2
          # speakers it shares with FakeAVCeleb (6.23% of 1,492 — see
          # configs/datasets/manifests/rgb/AV-Deepfake1M++/
          # excluded_identities_favc_overlap.json) the panel is IDENTITY-disjoint
          # from the studied suite. It is NOT corpus-disjoint: VoxCeleb2 and its
          # pre-cropping pipeline are still shared with FakeAVCeleb-v1_2 and
          # LAV-DF, so a LOFO fold that holds out only this dataset does not hold
          # out the source corpus. Report that limitation alongside any
          # cross-family claim; if a result turns on corpus independence, hold
          # out FAVC and LAV-DF together with it.
          #
          # The generator roster is also not fully novel: LS_D2L is diff2lip,
          # already studied as DSv2-LS_D2L, so a novel-generator claim must be
          # restricted to the Talklip tasks (LS_TALKLIP, LS_TALKLIP_TTS).
          "AV-Deepfake1M++": "AVDF1MPP", "AVDF1MPP": "AVDF1MPP",
          # A7-FreshReenact (Direction A fresh-generation set; prereg
          # PREREG_2026-09-23_a7_fresh_generation.md). DECLARED singleton "A7",
          # not defaulted (tests/datasets/test_a7freshreenact_onboarding.py).
          # Disclosure: its REAL tasks are re-encoded AV-Deepfake1M++ val RVRA
          # clips of 300 drawn speakers (excluded from any AV-1M++ T panel); if
          # A7 and AV-1M++ ever share a leave-one-family-out analysis, hold them
          # out together. Scored only, never trained on.
          "A7-FreshReenact": "A7", "A7": "A7"}
EPS = 1e-6


# ---------------------------------------------------------------- families / folds
def family_of(dataset: str) -> str:
    """Map a dataset to its manipulation family; siblings share identities/reals.
    Datasets with no sibling map to themselves (singleton)."""
    return FAMILY.get(dataset, dataset)


_REPO = Path(__file__).resolve().parents[2]

def drop_families(df: pd.DataFrame, exclude) -> pd.DataFrame:
    """Drop every row whose `family_of(dataset)` is in `exclude` (before any fold is built).

    No exclusion returns `df` unchanged. The index is reset because folds are positional."""
    if not exclude:
        return df
    fam = df["dataset"].map(family_of)
    unknown = sorted(set(exclude) - set(fam.unique()))
    if unknown:
        raise ValueError(f"--exclude-family: no rows in family {unknown}; present: {sorted(fam.unique())}")
    return df[~fam.isin(set(exclude))].reset_index(drop=True)


def family_folds(df: pd.DataFrame):
    """Leave-one-FAMILY-out folds: each (tr, te) holds out a whole family/singleton."""
    fam = df["dataset"].map(family_of).to_numpy()
    out = []
    for g in pd.unique(fam):
        te = np.where(fam == g)[0]
        tr = np.where(fam != g)[0]
        out.append((tr, te))
    return out


def manip_family_array(df: pd.DataFrame) -> np.ndarray:
    """Finer leave-one-MANIPULATION-out grouping: each fake -> (dataset, method-prefix)
    from its `task` (FS/FR/TF/LS/...); the prefix is dataset-LOCAL (PGF `FR`=French,
    not reenactment), so we never pool across datasets. Each dataset's reals are
    round-robined across that dataset's manipulation families so EVERY family is
    two-class (AUC-eligible). ~30-40 families vs 13 -> tighter cluster-bootstrap CIs.
    Requires a `task` column (present after the (dataset,task,video_id) join fix)."""
    ds = df["dataset"].astype(str).to_numpy()
    task = (df["task"].astype(str).to_numpy() if "task" in df.columns
            else np.array([""] * len(df)))
    label = df["label"].astype(int).to_numpy()
    prefix = np.array([t.split("_")[0] if t else "?" for t in task])
    fam = np.array([f"{ds[i]}::{prefix[i]}" if label[i] == 1 else None for i in range(len(df))],
                   dtype=object)
    for d in np.unique(ds):
        dmask = ds == d
        fake_fams = sorted({fam[i] for i in np.where(dmask & (label == 1))[0]})
        if not fake_fams:
            fake_fams = [f"{d}::REAL"]
        for j, ri in enumerate(np.where(dmask & (label == 0))[0]):
            fam[ri] = fake_fams[j % len(fake_fams)]
    return fam.astype(str)


def manip_folds(df: pd.DataFrame):
    """Leave-one-(dataset, manipulation)-out folds (the finer, higher-power protocol)."""
    fam = manip_family_array(df)
    return [(np.where(fam != g)[0], np.where(fam == g)[0]) for g in pd.unique(fam)]


def folds_for(df: pd.DataFrame, protocol: str, seed: int):
    if protocol == "crossfit":
        return list(kfold_indices(df, k=5, seed=seed))
    if protocol == "lodo":
        return [(tr, te) for tr, te, _ in lodo_indices(df)]
    if protocol == "lofo":
        return family_folds(df)
    if protocol == "lomo":          # leave-one-manipulation-out (finer)
        return manip_folds(df)
    raise ValueError(protocol)


# ---------------------------------------------------------------- metric helpers
def tpr_at_fpr(y, s, fpr) -> float:
    f, t, _ = roc_curve(y, s)
    return float(np.interp(fpr, f, t))


def pauc(y, s, max_fpr=0.05) -> float:
    return float(roc_auc_score(y, s, max_fpr=max_fpr))


def ece(p, y, n_bins=15) -> float:
    p = np.asarray(p, float); y = np.asarray(y, float)
    e = 0.0
    for i in range(n_bins):
        lo, hi = i / n_bins, (i + 1) / n_bins
        m = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def aurc(conf, correct) -> float:
    """Area under the risk-coverage curve (lower=better). conf high=confident."""
    o = np.argsort(-np.asarray(conf))
    c = np.asarray(correct, float)[o]
    risks = np.cumsum(1 - c) / np.arange(1, len(c) + 1)
    return float(np.mean(risks))


def group_macro(y, s, groups, fn) -> float:
    """Mean of fn(y_g, s_g) over groups that have BOTH classes."""
    y = np.asarray(y); s = np.asarray(s); groups = np.asarray(groups)
    vals = [fn(y[groups == g], s[groups == g]) for g in pd.unique(groups)
            if len(np.unique(y[groups == g])) > 1]
    return float(np.mean(vals)) if vals else float("nan")


# ---------------------------------------------------------------- recalibration
def _recal(s, y, k, seed, method):
    s = np.asarray(s, float); y = np.asarray(y); out = np.zeros_like(s)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(s.reshape(-1, 1), y):
        if method == "isotonic":
            ir = IsotonicRegression(out_of_bounds="clip").fit(s[tr], y[tr])
            out[te] = ir.predict(s[te])
        else:  # temperature on the logit
            z = np.log(np.clip(s, EPS, 1 - EPS) / (1 - np.clip(s, EPS, 1 - EPS)))
            def nll(T):
                p = np.clip(1 / (1 + np.exp(-z[tr] / T)), EPS, 1 - EPS)
                return -np.mean(y[tr] * np.log(p) + (1 - y[tr]) * np.log(1 - p))
            T = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
            out[te] = 1 / (1 + np.exp(-z[te] / T))
    return out


def _recal_brier(s, y, *, k: int = 5, seed: int = 0) -> float:
    """Brier of the DEPLOYED recipe: recalibrate the combined OOF score in-fold
    (5-fold isotonic -- the same recal used for `mean_iso`) then score. This is the
    per-combiner Brier reported in Table 1; for `mean` it reproduces `mean_iso`."""
    return brier(_recal(s, y, k, seed, "isotonic"), y)


def calib_block(Z, C, best_k, y, seed):
    """Calibration metrics for the OOF combiner scores.

    Pre-existing keys (`mean_raw`/`mean_iso`/`mean_temp`/`gate`, `best_single`) are
    unchanged; `recal_brier` ADDS the deployed-recipe (in-fold isotonic recal) Brier
    for EVERY combiner so Table 1's per-combiner Brier column is traceable to this
    artifact. `recal_brier["mean"]` equals `mean_iso["brier"]` by construction."""
    mf = Z["mean"]
    iso = _recal(mf, y, 5, seed, "isotonic")
    combiner_scores = {"best_single": C[:, best_k], "mean": mf,
                       "stack": Z["stack"], "invb": Z["invb"], "gate": Z["gate"]}
    return {
        "mean_raw": {"brier": brier(mf, y), "logloss": log_loss(mf, y), "ece": ece(mf, y)},
        "mean_iso": {"brier": brier(iso, y), "ece": ece(iso, y)},
        "mean_temp": {"brier": brier(_recal(mf, y, 5, seed, "temperature"), y)},
        "gate": {"brier": brier(Z["gate"], y), "logloss": log_loss(Z["gate"], y), "ece": ece(Z["gate"], y)},
        "recal_brier": {c: _recal_brier(s, y, seed=seed) for c, s in combiner_scores.items()},
        "best_single": best_k_name(best_k),
    }


# ---------------------------------------------------------------- combiners (OOF)
def combiners_oof(df, pred_cols, folds, seed):
    """OOF scores for every combiner under the given folds. Returns dict of [N] arrays
    plus the calibrated single-expert columns C [N,K]."""
    N, K = len(df), len(pred_cols)
    P = df[pred_cols].to_numpy(float); y = df["label"].astype(int).to_numpy()
    C = np.zeros((N, K))
    Z = {k: np.zeros(N) for k in ("gate", "mean", "stack", "invb")}
    for tr, te in folds:
        cals = [IsotonicCalibrator().fit(P[tr, k], y[tr]) for k in range(K)]
        Ctr = np.column_stack([cals[k].apply(P[tr, k]) for k in range(K)])
        Cte = np.column_stack([cals[k].apply(P[te, k]) for k in range(K)])
        C[te] = Cte
        # per-video gate (router_n machinery)
        tgt = oracle_labels_n([Ctr[:, k] for k in range(K)], y[tr])
        if len(np.unique(tgt)) < 2:
            W = np.zeros((len(te), K)); W[:, int(tgt[0])] = 1.0
        else:
            clf = router_n._make_gate("gbm", seed).fit(router_n._expert_feats_n(Ctr), tgt)
            W = router_n._proba_to_weights(clf, router_n._expert_feats_n(Cte), K)
        Z["gate"][te] = (W * Cte).sum(1)
        Z["mean"][te] = Cte.mean(1)
        Z["stack"][te] = LogisticRegression(max_iter=2000).fit(Ctr, y[tr]).predict_proba(Cte)[:, 1]
        w = 1.0 / np.array([brier(Ctr[:, k], y[tr]) for k in range(K)]); w /= w.sum()
        Z["invb"][te] = (Cte * w).sum(1)
    return Z, C, y


COMBINERS = ["best_single", "mean", "stack", "invb", "gate"]
RANK_METRICS = [("auc", lambda y, s: roc_auc_score(y, s)),
                ("pauc5", lambda y, s: pauc(y, s, 0.05)),
                ("tpr1", lambda y, s: tpr_at_fpr(y, s, 0.01))]


def _agg(vals):
    a = np.asarray([v for v in vals if v is not None and not np.isnan(v)], float)
    if not len(a):
        return {"mean": None, "std": None, "values": []}
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "values": [float(v) for v in a]}


# robustness companion to the family-macro `rank` block -- addresses the reviewer asks
# for (i) a video-weighted (micro) average, (ii) paired significance instead of "k/3
# seeds", and (iii) tabulated AURC. Pure: operates on already-computed OOF scores.
CI_PAIRS = [("stack_minus_mean", "stack", "mean"),
            ("invb_minus_mean", "invb", "mean"),
            ("gate_minus_mean", "gate", "mean")]


def _aurc_of(y, s):
    """AURC for a combiner score: confidence = |s-0.5|, correct = (s>0.5)==y."""
    conf = np.abs(np.asarray(s, float) - 0.5)
    correct = ((np.asarray(s, float) > 0.5).astype(int) == np.asarray(y)).astype(float)
    return aurc(conf, correct)


def robustness_block(scores_per_seed, y_per_seed, grp_per_seed, *, n_boot=2000, ci_seed=0):
    """Video-weighted (micro) rank metrics, AURC, and paired AUC CIs.

    The reported `rank` block is a family-group MACRO (equal weight per family);
    this companion weights by video. `scores_per_seed` is a list (over seeds) of
    {combiner: [N] array}; `grp_per_seed` are the family labels the macro averages
    over, and the paired CI resamples those same clusters on the seed-pooled scores.
    Conclusions that hold under both averages (and a paired CI) are the robust ones.
    """
    ns = len(y_per_seed)
    micro = {m: {c: _agg([fn(y_per_seed[i], scores_per_seed[i][c]) for i in range(ns)])
                 for c in COMBINERS} for m, fn in RANK_METRICS}
    aurc_block = {c: _agg([_aurc_of(y_per_seed[i], scores_per_seed[i][c]) for i in range(ns)])
                  for c in COMBINERS}
    yA = np.concatenate(y_per_seed); gA = np.concatenate(grp_per_seed)

    def _cat(c):
        return np.concatenate([scores_per_seed[i][c] for i in range(ns)])

    ci = {tag: paired_delta_ci(_cat(a), _cat(b), yA, gA, n_boot=n_boot, seed=ci_seed)
          for tag, a, b in CI_PAIRS}
    return {"micro": micro, "aurc": aurc_block, "ci_auc": ci, "n_boot": n_boot}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root", default=str(_REPO / "results" / "scores"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 1729])
    ap.add_argument("--fsfm-seed", type=int, default=42)
    ap.add_argument("--protocols", nargs="+", default=["crossfit", "lodo", "lofo"])
    ap.add_argument("--n-boot", type=int, default=2000, help="paired cluster-bootstrap iters")
    ap.add_argument("--ci-seed", type=int, default=0, help="bootstrap RNG seed (determinism)")
    ap.add_argument("--exclude-family", action="append", default=None, metavar="FAMILY",
                    help="drop every video of this family (as given by family_of) from the pool "
                         "before any fold is built; repeatable; default none")
    ap.add_argument("--out", type=Path,
                    default=_REPO / "results" / "analysis" / "operating_points_dfdm_alias")
    a = ap.parse_args()
    pred_cols = [f"p_{n}" for n in CANON]

    # per_seed[protocol][seed] = {rank: {metric: {combiner: val}}, calib: {...}}
    per = {p: {} for p in a.protocols}
    # accumulate per-video OOF scores across seeds for the robustness block (micro / CIs / AURC)
    acc = {p: {"scores": [], "y": [], "grp": []} for p in a.protocols}
    for seed in a.seeds:
        dirs = {n: Path(a.scores_root) / f"{n}--{VARIANT[n]}_s{a.fsfm_seed if n in FROZEN else seed}"
                for n in CANON}
        df = join_experts_n({n: load_expert_scores(dirs[n]) for n in CANON})
        df = drop_families(df, a.exclude_family)
        grp = df["dataset"].map(family_of).to_numpy()
        y = df["label"].astype(int).to_numpy()
        for proto in a.protocols:
            Z, C, _ = combiners_oof(df, pred_cols, folds_for(df, proto, seed), seed)
            best_k = int(np.argmax([group_macro(y, C[:, k], grp, lambda yy, ss: roc_auc_score(yy, ss))
                                    for k in range(len(CANON))]))
            scores = {"best_single": C[:, best_k], **{c: Z[c] for c in ("mean", "stack", "invb", "gate")}}
            rank = {m: {c: group_macro(y, scores[c], grp, fn) for c in COMBINERS} for m, fn in RANK_METRICS}
            calib = calib_block(Z, C, best_k, y, seed)
            per[proto][seed] = {"rank": rank, "calib": calib, "best_single_name": best_k_name(best_k)}
            acc[proto]["scores"].append(scores); acc[proto]["y"].append(y); acc[proto]["grp"].append(grp)

    summary = _summarize(per, a.seeds, a.protocols)
    for proto in a.protocols:
        summary["by_protocol"][proto]["robustness"] = robustness_block(
            acc[proto]["scores"], acc[proto]["y"], acc[proto]["grp"],
            n_boot=a.n_boot, ci_seed=a.ci_seed)
    if a.exclude_family:
        summary["excluded_families"] = list(a.exclude_family)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "operating_points.json").write_text(json.dumps(summary, indent=2))
    (a.out / "operating_points.md").write_text(_render_md(summary, a.seeds))
    print(_render_md(summary, a.seeds))
    return 0


def best_k_name(k):  # tiny helper kept module-level for json friendliness
    return CANON[k]


def _summarize(per, seeds, protocols):
    out = {"seeds": list(seeds), "protocols": list(protocols), "by_protocol": {}}
    for proto in protocols:
        sd = [s for s in seeds if s in per[proto]]
        rank = {}
        for m, _ in RANK_METRICS:
            rank[m] = {c: _agg([per[proto][s]["rank"][m][c] for s in sd]) for c in COMBINERS}
            # per-seed win counts that lock the headline
            def wins(a_, b_):
                return sum(1 for s in sd if per[proto][s]["rank"][m][a_] > per[proto][s]["rank"][m][b_])
            rank[m]["_wins"] = {
                "fusion>best_single": {c: f"{wins(c,'best_single')}/{len(sd)}" for c in ("mean", "stack", "gate")},
                "stack>mean": f"{wins('stack','mean')}/{len(sd)}",
                "gate>mean": f"{wins('gate','mean')}/{len(sd)}",
            }
        calib = {key: {mk: _agg([per[proto][s]["calib"][key].get(mk) for s in sd])
                       for mk in ("brier", "logloss", "ece")}
                 for key in ("mean_raw", "mean_iso", "mean_temp", "gate")}
        # per-combiner recalibrated Brier (Table 1 Brier column); aggregated across seeds
        calib["recal_brier"] = {c: _agg([per[proto][s]["calib"]["recal_brier"][c] for s in sd])
                                for c in COMBINERS}
        out["by_protocol"][proto] = {"n_seeds": len(sd), "rank": rank, "calib": calib,
                                     "best_single_name": per[proto][sd[0]]["best_single_name"] if sd else None}
    return out


def _f(a):
    return "--" if a is None or a["mean"] is None else f"{a['mean']:.4f}±{a['std']:.4f}"


def _render_md(summary, seeds):
    L = [f"# Operating-point & combiner analysis -- seeds {summary['seeds']} (FSFM frozen)\n",
         "Group-macro over manipulation families. Rank metrics (AUC/pAUC/TPR) are recalibration-invariant. "
         "mean±std across seeds.\n"]
    for proto in summary["protocols"]:
        b = summary["by_protocol"][proto]
        L += [f"\n## {proto}  (best single = {b['best_single_name']}, n_seeds={b['n_seeds']})\n",
              "| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |",
              "|---|---|---|---|---|---|"]
        for m, label in [("auc", "macro AUC"), ("pauc5", "pAUC@5%"), ("tpr1", "TPR@FPR=1%")]:
            r = b["rank"][m]
            L.append(f"| {label} | {_f(r['best_single'])} | {_f(r['mean'])} | {_f(r['stack'])} | "
                     f"{_f(r['invb'])} | {_f(r['gate'])} |")
        w = b["rank"]["auc"]["_wins"]
        L.append(f"\n_seeds won (AUC): stack>mean {w['stack>mean']}, gate>mean {w['gate>mean']}, "
                 f"mean>best {w['fusion>best_single']['mean']}, stack>best {w['fusion>best_single']['stack']}_")
        wp = b["rank"]["pauc5"]["_wins"]; wt = b["rank"]["tpr1"]["_wins"]
        L.append(f"_seeds won -- stack>mean: pAUC {wp['stack>mean']}, TPR {wt['stack>mean']}; "
                 f"gate>mean: pAUC {wp['gate>mean']}, TPR {wt['gate>mean']}_")
        c = b["calib"]
        L += ["\n_calibration (mean±std):_",
              f"- mean-fusion raw: Brier {_f(c['mean_raw']['brier'])}, ECE {_f(c['mean_raw']['ece'])}",
              f"- mean-fusion +isotonic: Brier {_f(c['mean_iso']['brier'])}, ECE {_f(c['mean_iso']['ece'])}",
              f"- mean-fusion +temperature: Brier {_f(c['mean_temp']['brier'])}",
              f"- gate: Brier {_f(c['gate']['brier'])}, ECE {_f(c['gate']['ece'])}"]
        if "recal_brier" in c:
            rb = c["recal_brier"]
            L.append("- recalibrated Brier (deployed recipe: calibrate in-fold, combine, "
                     "recalibrate) -- " + ", ".join(f"{cc} {_f(rb[cc])}" for cc in COMBINERS))
        rb = b.get("robustness")
        if rb:
            L += ["\n_video-weighted (micro) rank -- pooled over all videos (companion to the family-macro above):_",
                  "| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |",
                  "|---|---|---|---|---|---|"]
            for m, label in [("auc", "micro AUC"), ("pauc5", "micro pAUC@5%"), ("tpr1", "micro TPR@FPR=1%")]:
                r = rb["micro"][m]
                L.append(f"| {label} | {_f(r['best_single'])} | {_f(r['mean'])} | {_f(r['stack'])} | "
                         f"{_f(r['invb'])} | {_f(r['gate'])} |")
            au = rb["aurc"]
            L.append(f"\n_AURC (selective risk, lower=better): mean {_f(au['mean'])}, stack {_f(au['stack'])}, "
                     f"invb {_f(au['invb'])}, gate {_f(au['gate'])}_")
            L.append(f"_paired macro-AUC Δ vs mean-fusion ({rb['n_boot']}-boot, family clusters, 95% CI):_")
            for tag, lab in [("stack_minus_mean", "stack−mean"), ("invb_minus_mean", "invb−mean"),
                             ("gate_minus_mean", "gate−mean")]:
                d = rb["ci_auc"][tag]
                sig = "significant" if d["significant"] else "n.s."
                L.append(f"- {lab}: {100 * d['delta']:+.3f}pp [{100 * d['lo']:+.3f}, {100 * d['hi']:+.3f}] "
                         f"p={d['p_two_sided']:.3f} ({sig})")
    return "\n".join(L)


if __name__ == "__main__":
    raise SystemExit(main())
