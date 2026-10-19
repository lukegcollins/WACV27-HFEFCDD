# FRAMES64 3-seed verdict — 64-frame frame-count robustness at s42/s137/s1729

Generated 2026-09-24 09:28 by make_frames64_3seed_verdict.py (prereg `PREREG_2026-09-23_64f_seeds.md`). Anchor: s42 64F cells numerically identical (<1e-4, prereg A1), not byte-identical.

**ROBUST_3SEED** — The 64-frame re-score reproduces the paper's pattern at all three seeds (honest-fold lofo/audit null, manipulation-fold lomo significant). The \rev sentence may drop its implicit single-seed scope: 'at three seeds'.

| seed | 64F lofo | 64F audit | 64F lomo | paper pattern | 32F lofo | 32F audit | 32F lomo | twin match |
|---|---|---|---|---|---|---|---|---|
| s42 | +0.79 [-0.76,+1.95] | +0.07 [-1.24,+1.01] | +2.58* [+1.55,+3.65] | YES | +0.67 [-1.01,+1.87] | -0.16 [-1.46,+0.86] | +2.62* [+1.61,+3.70] | 2/3 |
| s137 | -0.06 [-2.17,+1.26] | -0.59 [-2.32,+0.52] | +2.38* [+1.47,+3.35] | YES | -0.07 [-2.23,+1.28] | -0.76 [-2.45,+0.47] | +2.55* [+1.61,+3.57] | 3/3 |
| s1729 | +0.20 [-1.87,+1.58] | -0.38 [-2.09,+0.77] | +2.43* [+1.51,+3.39] | YES | +0.11 [-2.11,+1.53] | -0.55 [-2.29,+0.78] | +2.56* [+1.63,+3.59] | 3/3 |

Paper pattern 3/3 seeds; twin match 8/9 cells. Δ64−Δ32 (pp): s42 lofo +0.12, audit +0.22, lomo -0.04; s137 lofo +0.01, audit +0.17, lomo -0.16; s1729 lofo +0.09, audit +0.16, lomo -0.13

