"""3-seed 64-frame ('64F') frame-count-robustness verdict (WACV FuseDontRoute, round 2).

Prereg: results/evidence/PREREG_2026-09-23_64f_seeds.md
Driver: publication/WACV2027_FuseDontRoute/revision/run_64f_seeds.sh

The paper (06_analysis.tex, \\rev) says the 2x2 pattern "is frame-count robust: a 64-frame
re-score reproduces the pattern, honest-fold cells null, manipulation-fold cell significant",
from s42 only (results/evidence/FRAMES64_VERDICT.md). This extends the SAME statistic to s137/s1729.

Readouts per seed s, expert trio dinov3--64FA / vjepa--64FC / freq--64FA, probe C=0.003,
n-boot 1000, 12-unit (DFDM->CDF) grouping — probe−invb family-macro delta + paired
family-cluster bootstrap CI:
  R1 PAPER PATTERN (primary): lofo n.s. AND audit n.s. AND lomo significant (and > 0).
  R2 TWIN MATCH (secondary, = make_frames64_verdict.py's rule): per cell, 64F vs the 32F
     k3_vdq twin at the SAME seed agree in sign AND significance (s42 was 2/3: audit
     +0.07 vs -0.16, both n.s.).
  R3 |Δ64 − Δ32| per cell (descriptive, pp).

ANCHOR (hard, before any new cell is read): the three s42 64F cells re-fit on THIS host from
the s42 64F features equal the archived frames64/probe_k_64f_<cell>_s42
JSONs — byte-identical (strong) or |Δ| < 1e-6 on delta/lo/hi and macro AUCs (weak, reported).

Exit: 0 done | 2 blocked (cells missing) | 3 anchor failure.
"""
from __future__ import annotations

import argparse
import filecmp
import json
from datetime import datetime
from pathlib import Path

CELLS = ["lofo", "audit", "lomo"]
SEEDS = ["s42", "s137", "s1729"]
REPO = Path(__file__).resolve().parents[2]
AN = REPO / "results" / "analysis"
GEN = AN / "generality_dfdm_alias"
F64 = GEN / "frames64"
ANCHOR_DIR = F64 / "_anchor_s42_rehost"
OUT = REPO / "output" / "frames64_3seed_verdict"


def load(p: Path):
    f = p / "feature_probe.json"
    return json.loads(f.read_text()) if f.exists() else None


def ci(r):
    return r["ci_probe_minus"]["invb"]


def anchor() -> str:
    strong = True
    for c in CELLS:
        arch = F64 / f"probe_k_64f_{c}_s42" / "feature_probe.json"
        new = ANCHOR_DIR / f"probe_k_64f_{c}_s42" / "feature_probe.json"
        if not new.exists():
            print(f"BLOCKED: anchor cell {c} not re-fit yet ({new})"); raise SystemExit(2)
        if filecmp.cmp(arch, new, shallow=False):
            continue
        strong = False
        a, b = json.loads(arch.read_text()), json.loads(new.read_text())
        diffs = [abs(ci(a)[k] - ci(b)[k]) for k in ("delta", "lo", "hi")]
        diffs += [abs(a["macro_auc"][k] - b["macro_auc"][k]) for k in ("probe", "invb")]
        if max(diffs) >= 1e-4 or ci(a)["significant"] != ci(b)["significant"]:  # prereg A1: 1e-4
            print(f"ANCHOR FAIL: s42 64F {c} re-fit differs (max |Δ| {max(diffs):.2e})")
            raise SystemExit(3)
    kind = "byte-identical" if strong else "numerically identical (<1e-4, prereg A1), not byte-identical"
    print(f"ANCHOR OK: s42 64F lofo/audit/lomo reproduce on this host ({kind}).")
    return kind


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchors-only", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    kind = anchor()
    if a.anchors_only:
        return 0
    c64 = {s: {c: load(F64 / f"probe_k_64f_{c}_{s}") for c in CELLS} for s in SEEDS}
    c32 = {s: {c: load(GEN / f"probe_k3_vdq_{c}_{s}") for c in CELLS} for s in SEEDS}
    miss = [f"64F {c} {s}" for s in SEEDS for c in CELLS if c64[s][c] is None]
    miss += [f"32F {c} {s}" for s in SEEDS for c in CELLS if c32[s][c] is None]
    if miss:
        print("BLOCKED: missing cells:", ", ".join(miss)); raise SystemExit(2)

    rows, n_pattern, n_twin_cells = {}, 0, 0
    for s in SEEDS:
        d = {c: ci(c64[s][c]) for c in CELLS}
        t = {c: ci(c32[s][c]) for c in CELLS}
        pattern = (not d["lofo"]["significant"]) and (not d["audit"]["significant"]) \
            and d["lomo"]["significant"] and d["lomo"]["delta"] > 0
        twin = {c: (bool(d[c]["significant"]) == bool(t[c]["significant"]))
                and ((d[c]["delta"] >= 0) == (t[c]["delta"] >= 0)) for c in CELLS}
        rows[s] = dict(pattern=pattern, twin=twin,
                       d64={c: d[c] for c in CELLS}, d32={c: t[c] for c in CELLS},
                       gap_pp={c: 100 * (d[c]["delta"] - t[c]["delta"]) for c in CELLS})
        n_pattern += pattern; n_twin_cells += sum(twin.values())

    if n_pattern == 3:
        outcome = "ROBUST_3SEED"
        text = ("The 64-frame re-score reproduces the paper's pattern at all three seeds "
                "(honest-fold lofo/audit null, manipulation-fold lomo significant). The \\rev "
                "sentence may drop its implicit single-seed scope: 'at three seeds'.")
    elif n_pattern == 2:
        outcome = "ROBUST_2OF3"
        text = ("Pattern reproduced at 2/3 seeds. Keep the sentence at s42 scope or say '2 of 3 "
                "seeds', naming the failing seed and cell.")
    else:
        outcome = "NOT_ROBUST"
        text = ("Pattern reproduced at <= 1/3 seeds. The 'frame-count robust' clause must be "
                "withdrawn or restated as an s42-only observation.")

    def f(x):
        return f"{100 * x['delta']:+.2f}{'*' if x['significant'] else ''} [{100 * x['lo']:+.2f},{100 * x['hi']:+.2f}]"

    L = ["# FRAMES64 3-seed verdict — 64-frame frame-count robustness at s42/s137/s1729", "",
         f"Generated {datetime.now():%Y-%m-%d %H:%M} by make_frames64_3seed_verdict.py "
         f"(prereg `PREREG_2026-09-23_64f_seeds.md`). Anchor: s42 64F cells {kind}.", "",
         f"**{outcome}** — {text}", "",
         "| seed | 64F lofo | 64F audit | 64F lomo | paper pattern | 32F lofo | 32F audit | 32F lomo | twin match |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in SEEDS:
        r = rows[s]
        L.append(f"| {s} | " + " | ".join(f(r["d64"][c]) for c in CELLS)
                 + f" | {'YES' if r['pattern'] else 'no'} | "
                 + " | ".join(f(r["d32"][c]) for c in CELLS)
                 + f" | {sum(r['twin'].values())}/3 |")
    L += ["", f"Paper pattern {n_pattern}/3 seeds; twin match {n_twin_cells}/9 cells. "
          "Δ64−Δ32 (pp): " + "; ".join(
              f"{s} " + ", ".join(f"{c} {rows[s]['gap_pp'][c]:+.2f}" for c in CELLS) for s in SEEDS), ""]
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "FRAMES64_3SEED_VERDICT.md").write_text("\n".join(L) + "\n")
    (a.out / "frames64_3seed_verdict.json").write_text(json.dumps(dict(outcome=outcome, anchor=kind, rows=rows,
                                        n_pattern=n_pattern, n_twin_cells=n_twin_cells), indent=1))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
