"""Tail-robustness under alternative family definitions (WACV'27 R2, Reviewer qf9B W2).

The supplementary already shows the macro-AUC verdict is stable to the dataset->family
map (``run_family_robustness``, Table S-supp:familyrobust). The reviewer asks whether
the TAIL-robustness conclusions (Sec. tail) also survive the grouping choice. This
script re-runs the exact honest-LOFO tail pipeline of ``run_tail_robustness`` -- the
all-wrong diversity curve K=1..K and the invb-vs-best-single fusion legs (worst-family
AUC, AURC, TPR@1%FPR) with paired family-cluster bootstrap CIs -- while varying ONLY
the dataset->family map, resampling the families OF THAT MAP:

  * ``paper``            -- the corrected paper grouping (12 units; DFDM->CDF alias,
                            the FAMILY default in ``run_operating_points``).
  * ``dfdm_singleton``   -- the original 13-unit submission grouping (DFDM its own
                            unit); the committed ``analysis/tail`` artifacts used this,
                            so it doubles as the baseline-reproduction guard.
  * ``merge_defo_ffpp``  -- COARSER (11 units): DeeperForensics-1.0 folded into FFpp
                            (shared FF++ reals); same override as run_family_robustness.
  * ``split_dfdc_ds``    -- FINER (14 units): DFDC/DFDCP and DSv1/DSv2 split into
                            singletons; same override as run_family_robustness.

Guard: under ``dfdm_singleton`` this must reproduce the committed tail headline
(all-wrong 15.3%->2.3% K1->K4; invb tail deltas) to <=1e-3pp before any new cell is
trusted; ``--no-check`` skips. CPU-only.

Usage:
  python -m routing.run_tail_family_robustness \
    --scores-root results/scores \
    --out results/analysis/family_robustness_tail
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from routing.run_operating_points import (
    CANON, FAMILY, combiners_oof, tpr_at_fpr)
from routing.run_family_robustness import GROUPINGS as AUC_GROUPINGS, lofo_folds
from routing.run_tail_robustness import (
    load_seed, all_wrong, worst_family_auc, aurc_of, cluster_boot, diversity_pairs)

# named dataset->family OVERRIDES merged onto the paper's FAMILY map. The two shared
# variants are taken verbatim from run_family_robustness so the supp tables perturb
# the identical boundaries; dfdm_singleton restores the original submission map
# (pre-2026-07-11 audit) -- the family LABEL is the dataset's own name so the
# cluster-bootstrap family set matches the committed tail run exactly.
GROUPINGS = {
    "paper":           {},                                           # 12 units (corrected)
    "dfdm_singleton":  {"DFDM-C23": "DFDM-C23", "DFDM": "DFDM"},     # 13 units (original)
    "merge_defo_ffpp": AUC_GROUPINGS["merge_defo_ffpp"],             # 11 units (coarser)
    "split_dfdc_ds":   AUC_GROUPINGS["split_dfdc_ds"],               # 14 units (finer)
}
# the committed analysis/tail artifacts (n_families=13) predate the DFDM->CDF alias
CHECK_GROUPING = "dfdm_singleton"
FUSION_METRICS = ["worst_family_auc", "aurc_lower", "tpr_at_1pct"]
FUSION_LABELS = {"worst_family_auc": "worst-family AUC", "aurc_lower": "AURC (lower risk)",
                 "tpr_at_1pct": "TPR@1%FPR"}


# ------------------------------------------------------------------- per-grouping run
def analyze(dfs, fam: dict, *, seeds, n_boot: int = 2000, ci_seed: int = 0, experts=CANON):
    """Honest-LOFO tail block under family map `fam` (dataset->family; identity for
    unlisted datasets). Mirrors run_tail_robustness.run_protocol(protocol='lofo')
    exactly -- same combiners, best-single selection, pooled expert order, and
    cluster bootstrap -- but with folds, macro grouping, AND the bootstrap clusters
    all taken from `fam`."""
    pred_cols = [f"p_{n}" for n in experts]
    Cs, sc, ys, gs = [], [], [], []
    n_units = None
    for df, seed in zip(dfs, seeds):
        y = df["label"].astype(int).to_numpy()
        folds, grp = lofo_folds(df, fam)
        n_units = int(len(pd.unique(grp)))
        Z, C, _ = combiners_oof(df, pred_cols, folds, seed)
        # best single by family-macro AUC this seed (families of THIS grouping)
        bk = int(np.argmax([np.mean([roc_auc_score(y[grp == g], C[grp == g, k])
                                     for g in np.unique(grp)
                                     if (y[grp == g] == 0).any() and (y[grp == g] == 1).any()])
                            for k in range(len(experts))]))
        Cs.append(C); ys.append(y); gs.append(grp)
        sc.append({"best_single": C[:, bk], "invb": Z["invb"]})
    CA = np.concatenate(Cs); yA = np.concatenate(ys); gA = np.concatenate(gs)
    invb = np.concatenate([s["invb"] for s in sc])
    best = np.concatenate([s["best_single"] for s in sc])

    # expert order by pooled individual macro AUC (best -> worst)
    def emacro(k):
        return np.mean([roc_auc_score(yA[gA == g], CA[gA == g, k])
                        for g in np.unique(gA)
                        if (yA[gA == g] == 0).any() and (yA[gA == g] == 1).any()])
    order = list(np.argsort([-emacro(k) for k in range(len(experts))]))

    # leg 1: diversity law (all-wrong curve + deltas)
    aw = {k: all_wrong(CA, yA, order[:k]) for k in range(1, len(experts) + 1)}
    curve = {f"K{k}": float(aw[k].mean()) for k in aw}
    div = {}
    for name, ka, kb in diversity_pairs(len(experts)):
        div[name] = cluster_boot(lambda idx, a=aw[ka], b=aw[kb]: a[idx].mean() - b[idx].mean(),
                                 gA, n_boot=n_boot, seed=ci_seed)

    # leg 2: fusion robustness (invb vs best_single), clusters = families of THIS map
    fr_block = {
        "worst_family_auc": cluster_boot(
            lambda idx: worst_family_auc(yA[idx], invb[idx], gA[idx])
            - worst_family_auc(yA[idx], best[idx], gA[idx]),
            gA, n_boot=n_boot, seed=ci_seed),
        "aurc_lower": cluster_boot(            # best - invb: positive => invb lower risk
            lambda idx: aurc_of(yA[idx], best[idx]) - aurc_of(yA[idx], invb[idx]),
            gA, n_boot=n_boot, seed=ci_seed),
        "tpr_at_1pct": cluster_boot(
            lambda idx: tpr_at_fpr(yA[idx], invb[idx], 0.01) - tpr_at_fpr(yA[idx], best[idx], 0.01),
            gA, n_boot=n_boot, seed=ci_seed),
    }
    points = {
        "worst_family_auc": {"best_single": worst_family_auc(yA, best, gA),
                             "invb": worst_family_auc(yA, invb, gA)},
        "aurc": {"best_single": aurc_of(yA, best), "invb": aurc_of(yA, invb)},
        "tpr_at_1pct": {"best_single": tpr_at_fpr(yA, best, 0.01),
                        "invb": tpr_at_fpr(yA, invb, 0.01)},
    }
    return {"n_units": n_units, "expert_order": [experts[k] for k in order],
            "allwrong_curve": curve, "diversity_law": div, "fusion_robustness": fr_block,
            "points": points, "n_videos": int(len(yA)),
            "n_families": int(len(set(map(str, gA))))}


# ---------------------------------------------------------------- baseline guard
def _check_tail_baseline(result: dict, tail_json: Path, tol_pp: float = 1e-3) -> None:
    """Abort unless `result` (the CHECK_GROUPING run) reproduces the committed
    honest-LOFO tail artifact: all-wrong curve, diversity/fusion point deltas, and
    every significance flag. Point estimates are deterministic given the pipeline,
    so any drift means the numbers cannot be compared against the paper."""
    ref = json.loads(Path(tail_json).read_text())["by_protocol"]["lofo"]
    bad = []
    if "expert_order" in ref and result.get("expert_order") != ref["expert_order"]:
        bad.append(f"expert_order: got {result.get('expert_order')} vs {ref['expert_order']}")
    for k, want in ref["allwrong_curve"].items():
        got = result["allwrong_curve"].get(k)
        if got is None or abs((got - want) * 100) > tol_pp:
            bad.append(f"allwrong {k}: got {100 * (got or float('nan')):.4f}% "
                       f"vs published {100 * want:.4f}%")
    for block in ("diversity_law", "fusion_robustness"):
        for tag, want in ref[block].items():
            got = result[block].get(tag)
            if got is None:
                bad.append(f"{block}.{tag}: missing")
                continue
            if abs((got["delta"] - want["delta"]) * 100) > tol_pp:
                bad.append(f"{block}.{tag}: got {100 * got['delta']:+.4f}pp "
                           f"vs published {100 * want['delta']:+.4f}pp")
            if bool(got["significant"]) != bool(want["significant"]):
                bad.append(f"{block}.{tag}: significance flip "
                           f"(got {got['significant']} vs published {want['significant']})")
    if bad:
        raise SystemExit("TAIL BASELINE MISMATCH (pipeline drifted; not writing):\n  "
                         + "\n  ".join(bad))
    print(f"[check] '{CHECK_GROUPING}' grouping reproduces the committed tail headline "
          f"(curve + deltas <= {tol_pp}pp, all significance flags) from {tail_json}.\n")


# ------------------------------------------------------------------------ verdicts
def _div_key(r: dict) -> str:
    """The headline diversity delta of a result block: K2-Kmax (K1-Kmax if K=2)."""
    km = len(r["expert_order"])
    return f"K2_minus_K{km}" if f"K2_minus_K{km}" in r["diversity_law"] else f"K1_minus_K{km}"


_REPO = Path(__file__).resolve().parents[2]

def _metric_verdicts(out: dict) -> dict:
    """One sentence per tail claim: SURVIVES iff significant-positive (and, for the
    curve, monotone falling) under EVERY grouping; otherwise name the offenders."""
    gs = out["groupings"]
    v = {}
    fails = []
    for name, r in gs.items():
        c = [r["allwrong_curve"][f"K{k}"] for k in range(1, len(r["allwrong_curve"]) + 1)]
        d = r["diversity_law"][_div_key(r)]
        if not (all(a >= b for a, b in zip(c, c[1:]))
                and d["significant"] and (d["delta"] or 0) > 0):
            fails.append(name)
    v["allwrong_curve"] = (
        f"SURVIVES every grouping ({len(gs)}/{len(gs)}): the all-wrong curve falls "
        "monotonically K1->Kmax and the K2->Kmax drop is significant-positive under "
        "each family definition." if not fails else
        f"DOES NOT survive: monotone-fall/significance fails under {', '.join(fails)}.")
    for m in FUSION_METRICS:
        fails = [n for n, r in gs.items()
                 if not (r["fusion_robustness"][m]["significant"]
                         and (r["fusion_robustness"][m]["delta"] or 0) > 0)]
        v[m] = (f"SURVIVES every grouping ({len(gs)}/{len(gs)}): invb - best_single on "
                f"{FUSION_LABELS[m]} stays significant-positive under each family definition."
                if not fails else
                f"DOES NOT survive: invb - best_single on {FUSION_LABELS[m]} loses "
                f"significance/positivity under {', '.join(fails)}.")
    return v


# -------------------------------------------------------------------------- report
def _fmt(v: dict) -> str:
    if v.get("delta") is None:
        return "n/a"
    return (f"{v['delta'] * 100:+.2f}pp [{v['lo'] * 100:+.2f},{v['hi'] * 100:+.2f}]"
            f"{'*' if v['significant'] else ''}")


def _tex(v: dict) -> str:
    if v.get("delta") is None:
        return "--"
    star = "^{*}" if v["significant"] else ""
    return (f"${v['delta'] * 100:+.2f}$ $[{v['lo'] * 100:+.2f},{v['hi'] * 100:+.2f}]{star}$")


TEX_NAMES = {
    "paper": r"paper (corrected; DFDM$\to$CDF)",
    "dfdm_singleton": r"\;DFDM singleton (original submission)",
    "merge_defo_ffpp": r"\;$+$ DeeperForensics$\to$FFpp (coarser)",
    "split_dfdc_ds": r"\;split DFDC, DS (finer)",
}


def _render_md(out: dict) -> str:
    gs = out["groupings"]
    verdicts = out.get("verdicts") or _metric_verdicts(out)
    check = out.get("check", {})
    check_line = ("baseline check SKIPPED (--no-check)." if check.get("skipped") else
                  f"baseline check PASSED: grouping `{check.get('grouping')}` reproduces "
                  "the committed `analysis/tail` headline before any new cell is trusted.")
    L = ["# Tail robustness under alternative family definitions (Reviewer qf9B W2)",
         "",
         f"Honest LOFO; seeds {out['seeds']} (FSFM frozen seed {out['fsfm_seed']}); "
         f"experts {out['experts']}; paired family-cluster bootstrap, {out['n_boot']} iters "
         f"(resampling the families OF EACH grouping), RNG seed {out['ci_seed']}. Same "
         "pipeline as `run_tail_robustness` (in-fold isotonic calibration, invb vs "
         "best-single); only the dataset->family map changes. `*` = 95% CI excludes 0; "
         "fusion deltas are invb $-$ best_single (AURC as best $-$ invb: positive = "
         f"invb lower selective risk). {check_line}",
         "",
         "| family definition | units | all-wrong curve K1..Kmax (%) | all-wrong "
         "K2$-$Kmax | worst-family AUC | AURC (lower) | TPR@1%FPR |",
         "|---|---|---|---|---|---|---|"]
    for name, r in gs.items():
        curve = " -> ".join(f"{r['allwrong_curve'][f'K{k}'] * 100:.1f}"
                            for k in range(1, len(r["allwrong_curve"]) + 1))
        fr_ = r["fusion_robustness"]
        L.append(f"| {name} | {r['n_units']} | {curve} | {_fmt(r['diversity_law'][_div_key(r)])} | "
                 f"{_fmt(fr_['worst_family_auc'])} | {_fmt(fr_['aurc_lower'])} | "
                 f"{_fmt(fr_['tpr_at_1pct'])} |")
    L += ["", "## Verdicts", ""]
    for m in ["allwrong_curve", *FUSION_METRICS]:
        L.append(f"- **{m}**: {verdicts[m]}")
    L += ["", "## LaTeX rows (style of Table S-supp:familyrobust, "
          "02_overleaf_repo/sections/08_supplementary.tex)", "", "```latex"]
    for name, r in gs.items():
        fr_ = r["fusion_robustness"]
        awc = r["allwrong_curve"]
        span = (f"${awc['K1'] * 100:.1f}{{\\to}}"
                f"{awc[f'K{len(awc)}'] * 100:.1f}\\%$")
        L.append(f"{TEX_NAMES.get(name, name):<42s} & ${r['n_units']}$ & {span} & "
                 f"{_tex(r['diversity_law'][_div_key(r)])} & "
                 f"{_tex(fr_['worst_family_auc'])} & {_tex(fr_['aurc_lower'])} & "
                 f"{_tex(fr_['tpr_at_1pct'])} \\\\")
    L += ["```", "",
          "## Repro", "", "```",
          "python -m tools.routing.run_tail_family_robustness \\",
          "  --scores-root publication/WACV2027_FuseDontRoute/04_results/routing_archive/"
          "wacv_retrain/scores \\",
          "  --tail-json publication/WACV2027_FuseDontRoute/04_results/routing_archive/"
          "wacv_retrain/analysis/tail/tail_robustness.json \\",
          "  --out publication/WACV2027_FuseDontRoute/04_results/routing_archive/"
          "wacv_retrain/analysis/family_robustness_tail",
          "```", ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root",
                    default=str(_REPO / "results" / "scores"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 1729])
    ap.add_argument("--fsfm-seed", type=int, default=42)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--ci-seed", type=int, default=0)
    ap.add_argument("--experts", nargs="+", default=list(CANON),
                    help="expert set; the baseline check only applies to a --tail-json "
                         "generated with the same set")
    ap.add_argument("--tail-json", type=Path,
                    default=_REPO / "results" / "analysis" / "tail_dfdm_alias" / "tail_robustness.json",
                    help="committed tail artifact the guard reproduces (13-unit grouping)")
    ap.add_argument("--no-check", action="store_true", help="skip the baseline-reproduction guard")
    ap.add_argument("--out", type=Path,
                    default=_REPO / "results" / "analysis" / "family_robustness_tail")
    a = ap.parse_args()

    dfs = [load_seed(a.scores_root, s, a.fsfm_seed, list(a.experts)) for s in a.seeds]
    kw = dict(seeds=a.seeds, n_boot=a.n_boot, ci_seed=a.ci_seed, experts=list(a.experts))

    groupings = {}
    # the guard grouping first: fail fast before spending time on the other cells
    groupings[CHECK_GROUPING] = analyze(dfs, {**FAMILY, **GROUPINGS[CHECK_GROUPING]}, **kw)
    print(f"[{CHECK_GROUPING}] done (n_units={groupings[CHECK_GROUPING]['n_units']})")
    if not a.no_check:
        _check_tail_baseline(groupings[CHECK_GROUPING], a.tail_json)
    for name, overrides in GROUPINGS.items():
        if name in groupings:
            continue
        groupings[name] = analyze(dfs, {**FAMILY, **overrides}, **kw)
        print(f"[{name}] done (n_units={groupings[name]['n_units']})")

    out = {"seeds": list(a.seeds), "fsfm_seed": a.fsfm_seed, "n_boot": a.n_boot,
           "ci_seed": a.ci_seed, "experts": list(a.experts), "overrides": GROUPINGS,
           "check": ({"skipped": True} if a.no_check else
                     {"grouping": CHECK_GROUPING, "against": str(a.tail_json), "passed": True}),
           "groupings": {n: groupings[n] for n in GROUPINGS}}
    out["verdicts"] = _metric_verdicts(out)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(out, indent=2))
    md = _render_md(out)
    (a.out / "TAIL_FAMILY_ROBUSTNESS.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
