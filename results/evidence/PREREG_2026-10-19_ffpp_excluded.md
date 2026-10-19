# Pre-registration: FF++-excluded check (eleven families)

Written and committed before any FF++-excluded number exists (2026-10-19).

## Motivation

Every expert is trained on FF++ c23, and FF++ is also one of the twelve evaluation families. The authors
committed to acknowledging this, to adding a check with FF++ left out of the evaluation, and to reporting
whatever it shows.

## Definition

- Every FF++ video (family key `FFpp`, i.e. all `FF-*-C23` datasets) is removed from the joined per-video
  pool before any fold is built. It is therefore absent from combiner fitting and from evaluation. Eleven
  families remain.
- Everything else is as in the paper: the 12-unit DFDM-to-CDF alias grouping in
  `tools/routing/run_operating_points.py` (`FAMILY`), seeds 42, 137, 1729, the same expert trio and metrics,
  the same bootstrap settings (2000 paired cluster-bootstrap draws, `--ci-seed 0`).
- The experts are not retrained. The analysis is the existing evaluation rerun on the shipped per-video scores.
- Outputs are those behind:
  - Table 1: macro AUC, micro AUC, pAUC@5%, TPR@1%FPR and Brier for best single, mean, inverse-Brier and gate.
  - Table 3: the leakage ladder, gate-minus-mean under crossfit, LODO and LOFO, plus invb-minus-mean.
  - Table 4: tail robustness (all-wrong K2-K4, worst-family AUC, TPR@1%FPR).

## Readout rule

SURVIVES if all three hold:

1. Under LOFO, invb-minus-mean (macro AUC) is positive with a 95% CI that excludes 0.
2. Under LOFO, gate-minus-mean (macro AUC) is not significantly positive.
3. In the ladder, the crossfit gate-minus-mean point estimate is above the LOFO point estimate.

CHANGES if any of the three fails; the report names which one(s).

Tail metrics are descriptive. Each is reported with its CI, together with a statement of whether the tail claim
keeps its sign relative to the twelve-family result.

## Reporting rule

The paper reports the result whatever it shows.
