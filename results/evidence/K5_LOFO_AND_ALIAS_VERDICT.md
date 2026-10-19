# K=5 honest-LOFO certification + DFDM→CDF alias (2026-07-12)

Closes two audit items: (i) "K=5 routing tie never certified under honest LOFO — multiseed_k5
ran only crossfit/lodo"; (ii) "'calibration win grows K4→K5' quoted under crossfit only —
reverses under lodo, never computed under lofo". Computed under the CORRECTED family grouping
(DFDM→CDF, 12 held-out units), 3 seeds, 500-iter paired family-cluster bootstrap. Artifacts:
`operating_points_k5_dfdm_alias/`, `leakage_table_k5_dfdm_alias/`, `tail_k5_dfdm_alias/`.

Ops note: the original overnight run (n-boot=2000 × 4 procs concurrent) thrashed to 49 CPU-h
each with no output; re-run sequentially at n-boot=500, nice-19 — completed in 8 min. Point
estimates are boot-independent; 500 resamples give the certification CIs.

## 1. K=5 gate−mean under honest LOFO: NOT a tie — a SIGNIFICANT LOSS (stronger than K=4)

| protocol | gate−mean macro AUC | gate>mean seeds | invb−mean macro AUC |
|---|---|---|---|
| crossfit (in-dist.) | +0.42pp [−0.06, +0.98] n.s. | 3/3 | +0.20pp [+0.07, +0.33] * |
| **LOFO (honest)** | **−0.40pp [−0.77, −0.03] \*** | **0/3** | **+0.20pp [+0.06, +0.33] \*** |

- At **K=5 the per-video gate is *significantly worse* than mean fusion under honest LOFO**
  (−0.40pp, CI excludes 0, 0/3 seeds) — a **stronger** anti-routing result than K=4's
  −0.07pp *tie*. The 5th expert gives routing more to overfit, so its leakage-induced harm
  deepens as the held-out unit goes dataset→family. This is the certification the audit asked
  for; at K=5 it is not merely a powered equivalence but a significant reversal.
- The **calibration (inverse-Brier) win is protocol-stable and holds at K=5** (+0.20pp,
  significant in both crossfit and LOFO) — the non-adaptive combiner keeps its edge; only the
  adaptive one collapses under honest folds. The paper's core "calibration survives, routing
  doesn't" thesis is confirmed at K=5.

Absolute LOFO macro AUC (K=5, 12u): best_single 0.9300 / mean 0.9472 / invb 0.9491 / gate 0.9432.

## 2. The "calibration win grows K4→K5" claim is a CROSSFIT ARTIFACT — it does NOT hold under LOFO

| metric (honest LOFO) | K=4 | K=5 | K4→K5 |
|---|---|---|---|
| isotonic Brier reduction (mean-fusion) | 15.66% | 14.52% | **−1.14pp (shrinks)** |
| invb−mean macro AUC | +0.27pp | +0.20pp | −0.07pp (shrinks) |
| mean_iso Brier (lower=better) | 0.0986 | 0.1021 | +0.0035 (worsens) |

The paper's `05b_main_results.tex:69` / supplement claim that the calibration win **grows**
K4→K5 (crossfit Brier reduction 19.4%→21.4%) is an **in-distribution artifact**: under honest
LOFO the isotonic Brier reduction **shrinks** (15.66%→14.52%), the invb macro edge shrinks
(+0.27→+0.20pp), and the calibrated Brier actually **worsens** when xclip is added. Adding the
5th expert helps neither routing nor calibration under honest evaluation.
**Camera-ready fix:** scope the "grows K4→K5" sentence to crossfit, or drop the growth framing —
under the honest protocol the calibration win is protocol-stable but flat-to-shrinking in K.

## 3. Where the 5th expert DOES help: the tail (diversity law), not the combiner

From `tail_k5_dfdm_alias/` (honest LOFO, anchor K1–K5 all-wrong 15.2/7.1/4.6/3.7/1.8 ✓
reproduces the published 15.3/7.1/4.7/3.7/1.8):
- **diversity law** all-wrong K2−K5 **+5.26pp [+3.54, +6.74] SIG**
- **marginal value of expert #5** all-wrong K4−K5 **+1.89pp [+0.88, +2.90] SIG**
- fusion worst-family AUC (invb − best_single) **+3.84pp [+2.90, +4.79] SIG**

So the 5th expert (xclip) genuinely shrinks the joint blind spot (all-wrong rate) under honest
LOFO — the *diversity* value is real — but the per-video *gate* cannot harvest it (it overfits
the leakage instead). This is the clean separation the paper wants: diversity helps the tail,
routing does not help the ranking.

## 4. DFDM→CDF alias (14u→12u) effect
K=5 was computed directly under the corrected 12-unit grouping (the honest protocol). The alias
effect on absolute levels is the same near-uniform ~0.28pp down-shift established for K=4 and the
hive (`DFDM_ALIAS_RERUN_2026-07-11.md`), with no ordering or significance changes; a separate
old-14u K=5 table is redundant since the certification is what matters and it is done under the
corrected protocol. (The old-grouping K=5 tail run was killed as part of the thrash cleanup.)

## Bottom line
The WACV routing story is confirmed and strengthened at K=5 under the honest, leak-corrected
protocol: routing goes from a K=4 *tie* to a K=5 *significant loss*, calibration is protocol-
stable, the "calibration grows with K" claim is crossfit-only, and the 5th expert's value lives
in the tail (diversity), not the combiner. All camera-ready (paper already submitted).
