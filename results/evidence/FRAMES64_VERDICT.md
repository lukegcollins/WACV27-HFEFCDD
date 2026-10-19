# FRAMES64 verdict — 64-frame cell regenerated under the 12-unit grouping

Generated 2026-08-15 08:09 by make_frames64_verdict.py. Experts dinov3--64FA / vjepa--64FC / freq--64FA at s42 (64F re-scores the trained 32F checkpoints); probe C=0.003, n-boot 1000; probe−invb is the family-macro AUC delta with the paired family-cluster bootstrap CI (* = significant at 0.05).

| source | n_fam | lofo | audit | lomo |
|---|---|---|---|---|
| old 13-unit 64F | 13 | +0.91* [+0.05,+1.77] | +0.42 [-0.37,+1.07] | +2.54* [+1.53,+3.59] |
| NEW 12-unit 64F | 12 | +0.79 [-0.76,+1.95] | +0.07 [-1.24,+1.01] | +2.58* [+1.55,+3.65] |
| 32F 12-unit twin (k3_vdq) | 12 | +0.67 [-1.01,+1.87] | -0.16 [-1.46,+0.86] | +2.62* [+1.61,+3.70] |

Probe / invb macro-AUC levels:

| source | lofo | audit | lomo |
|---|---|---|---|
| old 13-unit 64F | 0.9593 / 0.9502 | 0.9558 / 0.9517 | 0.9772 / 0.9518 |
| NEW 12-unit 64F | 0.9557 / 0.9478 | 0.9527 / 0.9521 | 0.9782 / 0.9524 |
| 32F 12-unit twin (k3_vdq) | 0.9501 / 0.9434 | 0.9473 / 0.9489 | 0.9754 / 0.9492 |

## Frame-count-invariance check (NEW 64F vs 32F twin, 12-unit)

- lofo: 64F +0.79pp (n.s.) vs 32F +0.67pp (n.s.) — MATCH
- audit: 64F +0.07pp (n.s.) vs 32F -0.16pp (n.s.) — MISMATCH
- lomo: 64F +2.58pp (sig) vs 32F +2.62pp (sig) — MATCH

**Verdict: PARTIAL (2/3 cells match): the 64-frame pattern does not fully mirror the 32-frame twins under the 12-unit grouping — soften or drop the frame-count-invariance sentence accordingly.**
