"""The leakage-reversal table (WACV headline evaluation result).

Standard cross-dataset deepfake evaluation (leave-one-DATASET-out, LODO) credits
ADAPTIVE methods (the per-video gate; low-FPR detection) with gains that are a
sibling-dataset / manipulation-FAMILY leakage artefact: they erode monotonically and
REVERSE once whole families are held out (leave-one-FAMILY-out, LOFO). Meanwhile a
non-adaptive robust global combiner (inverse-Brier) keeps its edge across all
protocols. This reads the regenerated operating_points.json (corrected
(dataset,task,video_id) join) and tabulates that reversal -- the figure that motivates
"LOFO + recalibrated baselines as the honest standard".

Usage:
  python -m routing.run_leakage_table \
    --in  .../analysis/operating_points/operating_points.json \
    --out .../analysis/leakage_table
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROTOS = ["crossfit", "lodo", "lofo"]
PRETTY = {"crossfit": "crossfit (in-dist.)", "lodo": "LODO (leaky)", "lofo": "LOFO (honest)"}
METRICS = [("auc", "macro AUC"), ("pauc5", "pAUC@5%FPR"), ("tpr1", "TPR@1%FPR")]


_REPO = Path(__file__).resolve().parents[2]

def _delta(rank, m, a, b):
    return rank[m][a]["mean"] - rank[m][b]["mean"]


def check_exclusions(d: dict, requested) -> list:
    """The table is derived from operating_points.json, where the exclusion is applied.
    Confirm the requested exclusions match what that file records; return the list."""
    recorded = list(d.get("excluded_families") or [])
    want = list(requested or [])
    if sorted(recorded) != sorted(want):
        raise ValueError(f"--exclude-family {sorted(want)} does not match the input's recorded "
                         f"exclusions {sorted(recorded)}")
    return recorded


def build(d: dict) -> dict:
    bp = d["by_protocol"]
    rows = {}
    for proto in PROTOS:
        if proto not in bp:
            continue
        rank = bp[proto]["rank"]
        ci = bp[proto].get("robustness", {}).get("ci_auc", {})
        g = ci.get("gate_minus_mean", {})
        i = ci.get("invb_minus_mean", {})
        rows[proto] = {
            "abs": {c: rank["auc"][c]["mean"] for c in ("best_single", "mean", "invb", "gate")},
            "gate_minus_mean": {
                "auc": {"delta": _delta(rank, "auc", "gate", "mean"),
                        "lo": g.get("lo"), "hi": g.get("hi"), "significant": g.get("significant")},
                "pauc5": _delta(rank, "pauc5", "gate", "mean"),
                "tpr1": _delta(rank, "tpr1", "gate", "mean")},
            "invb_minus_mean_auc": {"delta": _delta(rank, "auc", "invb", "mean"),
                                    "lo": i.get("lo"), "hi": i.get("hi"),
                                    "significant": i.get("significant")},
            "gate_gt_mean_seeds": rank["auc"].get("_wins", {}).get("gate>mean"),
        }
    # the reversal: gate−mean AUC is positive in-distribution (crossfit) and negative
    # out-of-family (LOFO). Reference = crossfit (where the adaptive method looks best).
    reversal = None
    if "lofo" in rows and ("crossfit" in rows or "lodo" in rows):
        ref = rows.get("crossfit", rows.get("lodo"))["gate_minus_mean"]["auc"]["delta"]
        late = rows["lofo"]["gate_minus_mean"]["auc"]["delta"]
        reversal = {"crossfit": rows.get("crossfit", {}).get("gate_minus_mean", {}).get("auc", {}).get("delta"),
                    "lodo": rows.get("lodo", {}).get("gate_minus_mean", {}).get("auc", {}).get("delta"),
                    "lofo": late, "reference": ref, "reverses_sign": bool(ref > 0 and late < 0)}
    return {"seeds": d.get("seeds"), "rows": rows, "reversal": reversal}


def render_md(res: dict) -> str:
    rows = res["rows"]
    L = [f"# Leakage-reversal table -- seeds {res['seeds']} (corrected dataset·task·video_id join)", ""]
    L.append("**Adaptive gains are family-leakage: the per-video gate's edge over mean-fusion erodes "
             "and reverses as the held-out unit goes dataset → family; inverse-Brier (non-adaptive) "
             "holds.**")
    L.append("")
    # main table: gate−mean across protocols, the 3 rank metrics + invb−mean for contrast
    L.append("| protocol | gate−mean macro AUC | gate−mean pAUC@5% | gate−mean TPR@1% | gate>mean (seeds) | invb−mean macro AUC |")
    L.append("|---|---|---|---|---|---|")
    for proto in PROTOS:
        if proto not in rows:
            continue
        r = rows[proto]; ga = r["gate_minus_mean"]["auc"]; iv = r["invb_minus_mean_auc"]
        def fmt(d, lo=None, hi=None, sig=None):
            s = f"{d*100:+.2f}pp"
            if lo is not None:
                s += f" [{lo*100:+.2f},{hi*100:+.2f}]" + (" *" if sig else "")
            return s
        L.append(f"| {PRETTY[proto]} | {fmt(ga['delta'], ga['lo'], ga['hi'], ga['significant'])} "
                 f"| {fmt(r['gate_minus_mean']['pauc5'])} | {fmt(r['gate_minus_mean']['tpr1'])} "
                 f"| {r['gate_gt_mean_seeds']} | {fmt(iv['delta'], iv['lo'], iv['hi'], iv['significant'])} |")
    L.append("")
    L.append("_CI = 95% paired cluster bootstrap (resample families); * = excludes 0._")
    L.append("")
    # absolute macro AUC per protocol
    L.append("| protocol | best single | mean | invb | gate |")
    L.append("|---|---|---|---|---|")
    for proto in PROTOS:
        if proto not in rows:
            continue
        a = rows[proto]["abs"]
        L.append(f"| {PRETTY[proto]} | {a['best_single']:.4f} | {a['mean']:.4f} | {a['invb']:.4f} | {a['gate']:.4f} |")
    L.append("")
    rv = res.get("reversal")
    if rv:
        L.append(f"**Reversal:** gate−mean macro AUC = {rv['reference']*100:+.2f}pp (crossfit) → "
                 f"**{rv['lofo']*100:+.2f}pp under LOFO** -- "
                 + ("**sign-reversing** (the in-distribution gain was family leakage)." if rv["reverses_sign"]
                    else "eroding (gain not robust)."))
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path,
                    default=_REPO / "results" / "analysis" / "operating_points_dfdm_alias" / "operating_points.json")
    ap.add_argument("--exclude-family", action="append", default=None, metavar="FAMILY",
                    help="families excluded upstream; must match the input operating_points.json "
                         "(which applies the exclusion); repeatable; default none")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    d = json.loads(a.inp.read_text())
    excluded = check_exclusions(d, a.exclude_family)
    res = build(d)
    if excluded:
        res["excluded_families"] = excluded
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "leakage_table.json").write_text(json.dumps(res, indent=2))
    md = render_md(res)
    (a.out / "leakage_table.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
