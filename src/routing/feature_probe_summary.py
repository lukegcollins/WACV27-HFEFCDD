"""Aggregate per-seed feature-probe gate outputs into a multi-seed summary.

Reads each `<probe-dir>/feature_probe.json` (written by run_feature_probe) and
reports mean±std across seeds of macro/micro AUC for every combiner, the probe−invb
deltas, and how many seeds the probe's edge is significant in -- the multi-seed
companion to the single-seed gate, matching the 3-seed rigor of the score-fusion
robustness table.

Usage:
  python -m routing.feature_probe_summary \
    --probe-dirs results/probe/feature_probe_dfdm_alias/s42 results/probe/feature_probe_dfdm_alias/s137 \
                 results/probe/feature_probe_dfdm_alias/s1729 \
    --out results/probe/feature_probe_dfdm_alias/multiseed
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

COMBINERS = ["best_single", "mean", "stack", "invb", "gate", "probe"]


def _agg(vals):
    a = np.asarray([v for v in vals if v is not None and not np.isnan(v)], float)
    if not len(a):
        return {"mean": None, "std": None, "values": []}
    return {"mean": float(a.mean()),
            "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "values": [float(v) for v in a]}


def summarize(per_seed: list[dict]) -> dict:
    """per_seed: list of feature_probe.json dicts (one per seed)."""
    macro = {c: _agg([d["macro_auc"].get(c) for d in per_seed]) for c in COMBINERS}
    micro = {c: _agg([d["micro_auc"].get(c) for d in per_seed]) for c in COMBINERS}
    deltas = {}
    for ref in ("invb", "mean", "best_single"):
        m_macro = [d["ci_probe_minus"][ref]["delta"] for d in per_seed if ref in d.get("ci_probe_minus", {})]
        m_micro = [d["ci_probe_minus_micro"][ref]["delta"] for d in per_seed if ref in d.get("ci_probe_minus_micro", {})]
        sig_macro = sum(d["ci_probe_minus"][ref]["significant"] for d in per_seed if ref in d.get("ci_probe_minus", {}))
        sig_micro = sum(d["ci_probe_minus_micro"][ref]["significant"] for d in per_seed if ref in d.get("ci_probe_minus_micro", {}))
        deltas[ref] = {"macro": _agg(m_macro), "micro": _agg(m_micro),
                       "n_sig_macro": int(sig_macro), "n_sig_micro": int(sig_micro)}
    return {"n_seeds": len(per_seed), "macro_auc": macro, "micro_auc": micro,
            "probe_minus": deltas}


def _f(a):
    return "  n/a" if a["mean"] is None else f"{a['mean']:.4f}±{a['std']:.4f}"


def render_md(summary: dict) -> str:
    L = [f"# Feature-fusion gate -- multi-seed summary ({summary['n_seeds']} seeds)", ""]
    L.append("| combiner | macro AUC | micro AUC |")
    L.append("|---|---|---|")
    for c in COMBINERS:
        nm = f"**{c}**" if c in ("invb", "probe") else c
        L.append(f"| {nm} | {_f(summary['macro_auc'][c])} | {_f(summary['micro_auc'][c])} |")
    L.append("")
    L.append("Probe − reference (mean±std over seeds; significant-seed count):")
    for ref, d in summary["probe_minus"].items():
        L.append(f"- vs {ref}: macro Δ={_f(d['macro'])} ({d['n_sig_macro']}/{summary['n_seeds']} sig)"
                 f"  |  micro Δ={_f(d['micro'])} ({d['n_sig_micro']}/{summary['n_seeds']} sig)")
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--probe-dirs", nargs="+", required=True,
                    help="per-seed dirs each holding feature_probe.json")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    per_seed = []
    for d in a.probe_dirs:
        p = Path(d) / "feature_probe.json"
        if not p.exists():
            raise FileNotFoundError(f"missing {p}")
        per_seed.append(json.loads(p.read_text()))
    summary = summarize(per_seed)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "feature_probe_multiseed.json").write_text(json.dumps(summary, indent=2))
    md = render_md(summary)
    (a.out / "feature_probe_multiseed.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
