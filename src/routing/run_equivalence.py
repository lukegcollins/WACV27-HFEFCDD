"""TOST equivalence + minimum-detectable-effect (MDE) for the two LOFO "tie" claims.

The WACV paper makes two equivalence-flavoured claims under the honest LOFO
(leave-one-dataset-FAMILY-out) protocol on macro video-AUC:

  1. **gate - mean**  (per-video routing vs naive mean fusion): "a tie" (~-0.05pp, n.s.).
  2. **probe - invb** (concatenated-feature linear probe vs inverse-Brier score fusion):
     "a tie under honest folds" (+0.59pp 3-seed; significant only at seed 42).

"n.s." (a CI that includes 0) is NOT evidence of equivalence. This script runs the
proper test: percentile-bootstrap TOST (two one-sided tests) at several equivalence
margins, plus an MDE (the smallest true effect the design could have detected at
alpha=.05, power=.80).

Everything is REUSED from the audited entry points so nothing is re-implemented:

  * CLAIM 1 (gate - mean) is rebuilt END-TO-END from the cached per-video scores
    (videos.csv) via ``run_operating_points.combiners_oof`` under
    ``folds_for(df, "lofo", seed)`` -- the EXACT `robustness_block` construction
    (family clusters, 3-seed POOLED scores, ci-seed 0, n_boot configurable). The
    per-replicate paired-bootstrap deltas drive a PERCENTILE-bootstrap TOST + MDE, so
    the reproduced point delta matches the saved operating_points anchor exactly.

  * CLAIM 2 (probe - invb): the per-FRAME ``features.npz`` files that the linear probe
    consumes are NOT retained in the results archive (only videos.csv scores are), so a
    fresh bootstrap of the probe is not reproducible from disk. We instead read the
    SAVED per-seed ``feature_probe.json`` (its `ci_probe_minus.invb` block IS the
    paper's number), recover the bootstrap SE from the saved percentile CI via
    ``se_from_ci``, and run a NORMAL-APPROX TOST + MDE via ``tost_normal``. This is an
    approximation (clearly flagged) forced by the missing feature files; if the
    ``features.npz`` are restored, pass ``--features-root`` with ``--probe-mode features``
    to get the exact percentile-bootstrap version instead.

CPU-only; reads cached scores (+ saved analysis JSONs). No GPU, no re-scoring.

Usage:
  PYTHONPATH=src python -m routing.run_equivalence \
    --scores-root   results/scores \
    --analysis-root results/analysis \
    --out           results/analysis/equivalence_dfdm_alias_featprobe
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from routing.io_join import load_expert_scores, join_experts_n
from routing.run_operating_points import (
    CANON, VARIANT, FROZEN, family_of, folds_for, combiners_oof, group_macro,
)
from routing.tier0_stats import (
    paired_delta_ci, tost_equivalence, mde_from_boot, se_from_ci, tost_normal,
)

# margins for TOST (in raw AUC units). 0.0024 = the paper's invb-mean effect (0.24pp),
# i.e. "is the tie tighter than the smallest combiner effect the paper itself reports".
DEFAULT_MARGINS = [0.0024, 0.005, 0.010]
DEFAULT_NBOOT = 2000
DEFAULT_CI_SEED = 0           # the ci-seed both entry points use (operating_points
                              # --ci-seed default 0; run_feature_probe --seed default 0)
DEFAULT_PROBE_C = 0.003       # run_feature_probe --probe-c default (strong reg)

# saved anchors (the deltas the reproduced run must match)
ANCHOR_GATE_MINUS_MEAN = -0.0007017563916365843
ANCHOR_PROBE_MINUS_INVB_S42 = 0.009638101868016698
ANCHOR_PROBE_MINUS_INVB_3SEED = 0.005902016011997539


def _macro(y, s, grp):
    return group_macro(y, s, grp, lambda yy, ss: roc_auc_score(yy, ss))


# ----------------------------------------------------------------- gate - mean (pooled)
def gate_minus_mean_pooled(scores_root: Path, seeds, fsfm_seed: int,
                           *, n_boot: int, ci_seed: int):
    """Reproduce operating_points' LOFO robustness CI for (gate - mean) macro-AUC.

    Mirrors ``run_operating_points.main`` + ``robustness_block`` EXACTLY: build OOF
    gate/mean per seed under LOFO folds, accumulate over seeds, then call
    ``paired_delta_ci`` on the seed-POOLED scores with family clusters and ci_seed.
    Returns (result_dict, boot_array).
    """
    pred_cols = [f"p_{n}" for n in CANON]
    pooled_scores = {"gate": [], "mean": []}
    pooled_y, pooled_grp = [], []
    per_seed_delta = {}
    for seed in seeds:
        dirs = {n: scores_root / f"{n}--{VARIANT[n]}_s{fsfm_seed if n in FROZEN else seed}"
                for n in CANON}
        df = join_experts_n({n: load_expert_scores(dirs[n]) for n in CANON})
        grp = df["dataset"].map(family_of).to_numpy()
        y = df["label"].astype(int).to_numpy()
        Z, _C, _ = combiners_oof(df, pred_cols, folds_for(df, "lofo", seed), seed)
        gate, mean = Z["gate"], Z["mean"]
        per_seed_delta[int(seed)] = float(_macro(y, gate, grp) - _macro(y, mean, grp))
        pooled_scores["gate"].append(gate)
        pooled_scores["mean"].append(mean)
        pooled_y.append(y)
        pooled_grp.append(grp)
    gA = np.concatenate(pooled_scores["gate"])
    mA = np.concatenate(pooled_scores["mean"])
    yA = np.concatenate(pooled_y)
    grpA = np.concatenate(pooled_grp)
    res = paired_delta_ci(gA, mA, yA, grpA, n_boot=n_boot, seed=ci_seed, return_boot=True)
    boot = res.pop("boot")
    res["per_seed_macro_delta"] = per_seed_delta
    res["pooled"] = True
    res["n_videos_pooled"] = int(len(yA))
    res["n_clusters"] = int(len(np.unique(grpA)))
    return res, boot


# ------------------------------------------------- probe - invb (features path, if present)
def _features_available(features_root: Path, seeds, fsfm_seed: int) -> bool:
    """True iff at least one expert dir for every seed has a features.npz to load."""
    if features_root is None or not Path(features_root).is_dir():
        return False
    for seed in seeds:
        tags = [f"dinov3--32FA_s{seed}", f"vjepa--32FC_s{seed}",
                f"freq--32FA_s{seed}", f"fsfm--32FA_s{fsfm_seed}"]
        for tag in tags:
            pd_root = Path(features_root) / tag / "per_dataset"
            if not pd_root.is_dir():
                return False
            if not any((d / "features.npz").exists() for d in pd_root.iterdir() if d.is_dir()):
                return False
    return True


def _probe_invb_one_seed_features(features_root: Path, seed: int, fsfm_seed: int,
                                  *, n_boot: int, ci_seed: int, probe_c: float):
    """EXACT percentile-bootstrap (probe - invb) for one seed, when features.npz exist.

    Mirrors ``run_feature_probe.run_gate`` (default LOFO: fold=family, eval=family)."""
    from routing.run_feature_probe import load_expert_features, build_joined, probe_oof
    experts = [f"dinov3--32FA_s{seed}", f"vjepa--32FC_s{seed}",
               f"freq--32FA_s{seed}", f"fsfm--32FA_s{fsfm_seed}"]
    feats = {tag.split("--", 1)[0]: load_expert_features(Path(features_root) / tag)
             for tag in experts}
    df, X, _names = build_joined(feats, l2norm=True)
    y = df["label"].astype(int).to_numpy()
    grp = df["dataset"].map(family_of).to_numpy()
    folds = folds_for(df, "lofo", seed)
    pred_cols = [c for c in df.columns if c.startswith("p_")]
    Z, _C, _ = combiners_oof(df, pred_cols, folds, seed)
    probe = probe_oof(X, y, folds, C=probe_c, seed=seed, grp=grp)
    res = paired_delta_ci(probe, Z["invb"], y, grp, n_boot=n_boot, seed=ci_seed, return_boot=True)
    boot = res.pop("boot")
    res["source"] = "features (exact percentile bootstrap)"
    res["experts"] = experts
    res["n_videos"] = int(len(df))
    return res, boot


def probe_minus_invb_from_features(features_root, seeds, fsfm_seed, *, n_boot, ci_seed, probe_c, margins):
    per_seed = {}
    for seed in seeds:
        ci, boot = _probe_invb_one_seed_features(
            features_root, seed, fsfm_seed, n_boot=n_boot, ci_seed=ci_seed, probe_c=probe_c)
        per_seed[int(seed)] = {"ci": ci, "equivalence": _eq_from_boot(boot, margins)}
    return per_seed, "features"


# --------------------------------------------- probe - invb (saved-CI path; features absent)
def _read_saved_probe_ci(analysis_root: Path, seed: int) -> dict:
    """Load the saved per-seed feature_probe.json ci_probe_minus.invb block (macro)."""
    p = Path(analysis_root) / f"feature_probe_s{seed}" / "feature_probe.json"
    if not p.exists():
        raise FileNotFoundError(f"saved probe CI not found: {p}")
    j = json.loads(p.read_text())
    return j["ci_probe_minus"]["invb"]


def probe_minus_invb_from_saved(analysis_root: Path, seeds, *, margins, alpha=0.05, power=0.80):
    """Normal-approx TOST + MDE for (probe - invb) from the SAVED per-seed CIs.

    The features.npz are not in the archive, so we cannot regenerate the boot array.
    We recover SE = (hi-lo)/(2 z_{0.975}) from the saved percentile CI and run the
    normal-approx TOST. The saved per-seed deltas ARE the paper's numbers (seed-42
    delta is the headline). Clearly flagged as an approximation.
    """
    per_seed = {}
    for seed in seeds:
        ci = _read_saved_probe_ci(analysis_root, seed)
        se = se_from_ci(ci["lo"], ci["hi"], alpha=alpha)["se"]
        tost = {f"{m:.4f}": tost_normal(ci["delta"], se, m, alpha=alpha, power=power) for m in margins}
        any_t = next(iter(tost.values()))
        per_seed[int(seed)] = {
            "ci": {"delta": ci["delta"], "lo": ci["lo"], "hi": ci["hi"],
                   "p_two_sided": ci.get("p_two_sided"), "significant": ci.get("significant"),
                   "n_boot": ci.get("n_boot"), "source": "saved feature_probe.json (CI on record)"},
            "equivalence": {
                "approx": "normal (SE recovered from saved CI; features.npz absent)",
                "se": se,
                "mde": any_t["mde"],
                "z_alpha": any_t["z_alpha"], "z_power": any_t["z_power"],
                "tost": tost,
            },
        }
    return per_seed, "saved-CI-normal-approx"


def _summarize_probe(per_seed, seeds):
    deltas = [per_seed[int(s)]["ci"]["delta"] for s in seeds]
    sigs = [per_seed[int(s)]["ci"].get("significant") for s in seeds]
    return {
        "per_seed_delta": {int(s): per_seed[int(s)]["ci"]["delta"] for s in seeds},
        "mean_delta": float(np.mean(deltas)),
        "std_delta": float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0,
        "n_sig_seeds": int(sum(1 for x in sigs if x)),
        "note": ("Per-seed deltas; the paper's headline +0.0096 is the seed-42 delta; the "
                 "3-seed mean ~+0.0059 is the multiseed effect. Significant at seed 42 only."),
    }


# ----------------------------------------------------------------- TOST + MDE wrappers
def _eq_from_boot(boot: np.ndarray, margins, *, alpha=0.05, power=0.80):
    """Percentile-bootstrap TOST at each margin + a single MDE for one boot array."""
    return {
        "approx": "percentile-bootstrap (exact)",
        "mde": mde_from_boot(boot, alpha=alpha, power=power)["mde"],
        "se": float(np.std(boot, ddof=1)),
        "z_alpha": 1.959963984540054, "z_power": 0.8416212335729143,
        "tost": {f"{m:.4f}": tost_equivalence(boot, m, alpha=alpha) for m in margins},
    }


def _pp(x):
    return f"{100.0 * x:+.4f}pp" if x is not None else "n/a"


def _tost_table(eq, margins):
    L = ["| margin delta | TOST p | equivalent? | (1-2a) CI within margin? | (1-2a) CI |",
         "|---|---|---|---|---|"]
    for m in margins:
        t = eq["tost"][f"{m:.4f}"]
        L.append(f"| {100*m:.2f}pp | {t['tost_p']:.3f} | "
                 f"{'YES' if t['equivalent'] else 'no'} | "
                 f"{'YES' if t['ci_within'] else 'no'} | "
                 f"[{_pp(t['lo2'])}, {_pp(t['hi2'])}] |")
    return L


def _render_md(out: dict) -> str:
    margins = out["margins"]
    L = ["# Statistical-equivalence (TOST) + MDE for the two LOFO tie claims", ""]
    L.append("- protocol: **LOFO** (leave-one-dataset-family-out); metric: macro video-AUC")
    L.append(f"- paired cluster bootstrap: n_boot={out['n_boot']}, ci_seed={out['ci_seed']} "
             "(replicates the saved CIs)")
    L.append(f"- TOST margins (AUC units): {', '.join(f'{m:.4f} ({100*m:.2f}pp)' for m in margins)}")
    L.append(f"- MDE: two-sided normal-approx power, alpha=0.05, power=0.80, "
             f"z=({out['z_alpha']:.6f}, {out['z_power']:.6f})")
    L.append("")

    # ---- claim 1 ----
    g = out["gate_minus_mean"]; ci = g["ci"]; eq = g["equivalence"]
    L.append("## Claim 1 - gate - mean (routing vs mean fusion), 3-seed POOLED")
    L.append(f"_source: {g['source']}_")
    L.append("")
    L.append(f"- delta = **{_pp(ci['delta'])}**  (saved anchor {_pp(ANCHOR_GATE_MINUS_MEAN)}); "
             f"95% CI [{_pp(ci['lo'])}, {_pp(ci['hi'])}], p2={ci['p_two_sided']:.3f} "
             f"({'significant' if ci['significant'] else 'n.s.'})")
    L.append("- per-seed macro deltas: " +
             ", ".join(f"s{s}={_pp(v)}" for s, v in ci['per_seed_macro_delta'].items()))
    L.append(f"- bootstrap SE = {eq['se']:.6f} ({100*eq['se']:.4f}pp); **MDE = {_pp(eq['mde'])}**")
    L.append("")
    L += _tost_table(eq, margins)
    L.append("")

    # ---- claim 2 ----
    p = out["probe_minus_invb"]
    L.append("## Claim 2 - probe - invb (feature-fusion probe vs inverse-Brier), per seed")
    L.append(f"_source: {p['source']}_")
    if p["source"].startswith("saved"):
        L.append("> NOTE: the per-frame `features.npz` are NOT in the results archive, so a "
                 "fresh percentile bootstrap is not reproducible from disk. The per-seed delta "
                 "and CI below are the SAVED `feature_probe.json` values (the paper's numbers); "
                 "the TOST/MDE use a NORMAL approximation with SE recovered from that saved CI "
                 "(`SE = (hi-lo)/(2*1.959964)`). Restore `features.npz` + `--probe-mode features` "
                 "for the exact percentile-bootstrap TOST.")
    L.append("")
    s = p["summary"]
    L.append("- per-seed deltas: " +
             ", ".join(f"s{k}={_pp(v)}" for k, v in s['per_seed_delta'].items()) +
             f";  3-seed mean = **{_pp(s['mean_delta'])}** (anchor {_pp(ANCHOR_PROBE_MINUS_INVB_3SEED)}), "
             f"std={100*s['std_delta']:.4f}pp; significant in {s['n_sig_seeds']}/3 seeds")
    L.append("")
    for seed in out["seeds"]:
        sd = p["per_seed"][str(seed)]
        ci = sd["ci"]; eq = sd["equivalence"]
        L.append(f"### seed {seed}  _({eq['approx']})_")
        p2 = ci.get("p_two_sided")
        L.append(f"- delta = **{_pp(ci['delta'])}**; 95% CI [{_pp(ci['lo'])}, {_pp(ci['hi'])}]"
                 + (f", p2={p2:.3f}" if p2 is not None else "")
                 + f" ({'significant' if ci.get('significant') else 'n.s.'})")
        L.append(f"- SE = {eq['se']:.6f} ({100*eq['se']:.4f}pp); **MDE = {_pp(eq['mde'])}**")
        L.append("")
        L += _tost_table(eq, margins)
        L.append("")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root", type=Path, required=True)
    ap.add_argument("--analysis-root", type=Path, required=True,
                    help="dir holding feature_probe_s{seed}/feature_probe.json (saved CIs)")
    ap.add_argument("--features-root", type=Path, default=None,
                    help="optional; if features.npz exist, enables exact probe bootstrap")
    ap.add_argument("--probe-mode", choices=["auto", "features", "saved"], default="auto")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 1729])
    ap.add_argument("--fsfm-seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=DEFAULT_NBOOT)
    ap.add_argument("--ci-seed", type=int, default=DEFAULT_CI_SEED)
    ap.add_argument("--probe-c", type=float, default=DEFAULT_PROBE_C)
    ap.add_argument("--margins", nargs="+", type=float, default=DEFAULT_MARGINS)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    # ---- claim 1: gate - mean (pooled over seeds, exactly like robustness_block) ----
    g_ci, g_boot = gate_minus_mean_pooled(
        a.scores_root, a.seeds, a.fsfm_seed, n_boot=a.n_boot, ci_seed=a.ci_seed)
    g_eq = _eq_from_boot(g_boot, a.margins)
    g_block = {"ci": g_ci, "equivalence": g_eq,
               "source": "scores rebuilt (exact percentile bootstrap)"}

    # ---- claim 2: probe - invb (features if present, else saved-CI normal-approx) ----
    use_features = (a.probe_mode == "features") or (
        a.probe_mode == "auto" and _features_available(a.features_root, a.seeds, a.fsfm_seed))
    if use_features:
        per_seed, src = probe_minus_invb_from_features(
            a.features_root, a.seeds, a.fsfm_seed,
            n_boot=a.n_boot, ci_seed=a.ci_seed, probe_c=a.probe_c, margins=a.margins)
    else:
        per_seed, src = probe_minus_invb_from_saved(a.analysis_root, a.seeds, margins=a.margins)
    probe_block = {
        "source": ("features (exact percentile bootstrap)" if use_features
                   else "saved feature_probe.json CIs (normal-approx TOST/MDE; features.npz absent)"),
        "summary": _summarize_probe(per_seed, a.seeds),
        "per_seed": {str(s): per_seed[int(s)] for s in a.seeds},
    }

    out = {
        "protocol": "lofo",
        "metric": "macro_auc",
        "seeds": list(a.seeds),
        "fsfm_seed": a.fsfm_seed,
        "n_boot": a.n_boot,
        "ci_seed": a.ci_seed,
        "probe_C": a.probe_c,
        "margins": list(a.margins),
        "z_alpha": 1.959963984540054,
        "z_power": 0.8416212335729143,
        "anchors": {
            "gate_minus_mean_lofo_saved_delta": ANCHOR_GATE_MINUS_MEAN,
            "probe_minus_invb_lofo_s42_saved_delta": ANCHOR_PROBE_MINUS_INVB_S42,
            "probe_minus_invb_lofo_3seed_mean_saved": ANCHOR_PROBE_MINUS_INVB_3SEED,
        },
        "gate_minus_mean": g_block,
        "probe_minus_invb": probe_block,
    }

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "equivalence.json").write_text(json.dumps(out, indent=2))
    md = _render_md(out)
    (a.out / "equivalence.md").write_text(md)
    print(md)

    print("=== ANCHOR CHECK ===")
    print(f"gate-mean delta reproduced:      {g_ci['delta']:.10f}  (anchor {ANCHOR_GATE_MINUS_MEAN:.10f})")
    print(f"probe-invb s42 delta:            {probe_block['per_seed']['42']['ci']['delta']:.10f}  "
          f"(anchor {ANCHOR_PROBE_MINUS_INVB_S42:.10f})")
    print(f"probe-invb 3-seed mean:          {probe_block['summary']['mean_delta']:.10f}  "
          f"(anchor {ANCHOR_PROBE_MINUS_INVB_3SEED:.10f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
