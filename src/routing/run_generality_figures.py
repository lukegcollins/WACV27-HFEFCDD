"""Paper figures for the WACV generality result (reads the generality sweep jsons).

Fig 1 (centerpiece): the fold x eval granularity 2x2 heatmap of probe-invb (pp),
annotated with #sig cells -- the artifact is a pure main-effect of FOLD granularity.
Fig 2: per-subset grouped bars (lofo/audit/mfe/lomo) -- the pattern is general.

Usage:
  python -m routing.run_generality_figures --root .../analysis/generality --out .../analysis/generality/figs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MAIN = ["k2_vd", "k3_vdf", "k3_vdq", "k4_all"]
PROTOS = ["lofo", "audit", "mfe", "lomo"]
PROTO_FE = {"lofo": ("family", "family"), "audit": ("family", "manip"),
            "mfe": ("manip", "family"), "lomo": ("manip", "manip")}
LABEL = {"lofo": "lofo\n(honest)", "audit": "audit", "mfe": "mfe", "lomo": "lomo\n(leaky)"}


def _cells(root: Path):
    out = {}  # (subset, proto) -> list of (delta_pp, sig)
    for d in sorted(root.glob("probe_*_s*")):
        parts = d.name.split("_")
        sub, proto = "_".join(parts[1:-2]), parts[-2]
        j = d / "feature_probe.json"
        if proto not in PROTOS or not j.exists():
            continue
        a = json.loads(j.read_text())["ci_probe_minus"]["invb"]
        out.setdefault((sub, proto), []).append((a["delta"] * 100, bool(a["significant"])))
    return out


def _agg(cells, sub, proto):
    rows = cells.get((sub, proto), [])
    if not rows:
        return None, 0, 0
    return float(np.mean([r[0] for r in rows])), sum(r[1] for r in rows), len(rows)


def fig_2x2(cells, out: Path):
    grid = np.zeros((2, 2)); ann = [["", ""], ["", ""]]
    folds, evals = ["family", "manip"], ["family", "manip"]
    for i, fold in enumerate(folds):
        for k, ev in enumerate(evals):
            proto = next(p for p, fe in PROTO_FE.items() if fe == (fold, ev))
            vals, sig, n = [], 0, 0
            for sub in MAIN:
                m, s, c = _agg(cells, sub, proto)
                if m is not None:
                    vals.append(m); sig += s; n += c
            grid[i, k] = np.mean(vals) if vals else np.nan
            ann[i][k] = f"{proto}\n{grid[i,k]:+.2f}pp\n({sig}/{n} sig)"
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(grid, cmap="Reds", vmin=0, vmax=2.8, aspect="auto")
    for i in range(2):
        for k in range(2):
            ax.text(k, i, ann[i][k], ha="center", va="center", fontsize=11,
                    color="white" if grid[i, k] > 1.6 else "black", fontweight="bold")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["eval = family", "eval = manipulation"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["fold = family", "fold = manip"])
    ax.set_title("Feature fusion − score fusion (probe−invb)\nartifact is a main-effect of FOLD granularity",
                 fontsize=11)
    fig.colorbar(im, ax=ax, label="Δ macro AUC (pp)", shrink=0.8)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"generality_2x2.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_bars(cells, out: Path):
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    w = 0.2; x = np.arange(len(MAIN))
    colors = {"lofo": "#2c7fb8", "audit": "#7fcdbb", "mfe": "#fdae6b", "lomo": "#d7301f"}
    for j, proto in enumerate(PROTOS):
        ys, hatch = [], []
        for sub in MAIN:
            m, s, n = _agg(cells, sub, proto); ys.append(m if m is not None else 0)
            hatch.append("///" if s == n and n else "")
        bars = ax.bar(x + (j - 1.5) * w, ys, w, label=LABEL[proto].replace("\n", " "),
                      color=colors[proto])
        for b, h in zip(bars, hatch):
            if h:
                b.set_hatch(h)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(MAIN)
    ax.set_ylabel("probe − invb, macro AUC (pp)")
    ax.set_title("General across expert subsets: lomo/mfe inflated (hatched = 3/3 sig); lofo/audit ~0")
    ax.legend(ncol=4, fontsize=8, loc="upper left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"generality_bars.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    cells = _cells(a.root)
    fig_2x2(cells, a.out)
    fig_bars(cells, a.out)
    print(f"wrote generality_2x2.{{pdf,png}} and generality_bars.{{pdf,png}} to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
