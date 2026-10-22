# Corrections and additions made after the first submission

The camera-ready paper discloses the first two items below. The third lists text corrections that this repository's checks found in the camera-ready before release. Only corrected numbers are shipped in `results/`.

## DFDM grouped with Celeb-DF (before acceptance)

- **Found.** An audit on 2026-07-10 showed that the pristine real videos of DFDM are verbatim Celeb-DF reals (48 of Celeb-DF-v2's 178 reals, matched by video id). DFDM was therefore not a singleton family: leave-one-family-out held Celeb-DF out while identical reals stayed in training through DFDM, and the family-macro counted those reals twice.
- **Fixed.** DFDM is grouped with Celeb-DF, giving twelve held-out units instead of thirteen. The full pipeline was rerun for three seeds under crossfit, leave-one-dataset-out and leave-one-family-out, with the same paired family-cluster bootstrap.
- **Effect.** Every combiner's level drops by a near-uniform amount (macro AUC about 0.4 pp). No ordering and no significance flag changes, and both headline effects stay: the routing delta reverses from crossfit (+0.36 pp) to leave-one-family-out (-0.07 pp), and the calibration gain is positive and significant under all three protocols (+0.26 to +0.29 pp).
- **Where.** The record is `results/evidence/DFDM_ALIAS_RERUN_2026-07-11.md`, and the five-expert counterpart is `results/evidence/K5_LOFO_AND_ALIAS_VERDICT.md`. The original DFDM-singleton grouping remains as a row of the supplementary tail-robustness table (`results/analysis/family_robustness_tail`). The pre-correction outputs are not shipped.

## Camera-ready additions

- **FF++-excluded check.** Every expert is trained on FF++ c23, and FF++ is also one of the evaluation families. The camera-ready adds a check with every FF++ video removed from the pool before any fold is built (eleven families, no retraining). The readout rule was written and committed before the run (`results/evidence/PREREG_2026-10-19_ffpp_excluded.md`); the result is `results/evidence/FFPP_EXCLUDED_VERDICT.md` (readout: survives), with outputs in the `*_dfdm_alias_noffpp` directories of `results/analysis/`.
- **`--exclude-family` option.** The released analysis scripts gained an `--exclude-family` option for this check (`run_operating_points`, `run_leakage_table`, `run_tail_robustness`). Run without it, they reproduce the earlier outputs byte for byte.
- **Frame count.** The 64-frame check is reported at three seeds (`results/evidence/PREREG_2026-09-23_64f_seeds.md`, `results/evidence/FRAMES64_3SEED_VERDICT.md`).
- **Pipeline schematic.** Supplementary Figure S3 traces a video from frame-level predictions to the fused score, and marks what each fold fits on its training families only. The expert-subset bars, Figure S3 before, are now Figure S4 (`figures/figS4_bars`).

## Camera-ready text corrections found by this repository's checks

Comparing every printed number with the shipped outputs, and the method text with the released code, found four slips in the camera-ready text, corrected before release. None changes a number in `results/` or any conclusion.

- **Table S6, suite parameter counts.** The K=4 and K=5 rows read 943.3 and 1522.1 M; they are now 943.4 and 1522.2 M, the exact sums of the per-expert counts in `results/efficiency/results.json` rather than sums of the rounded rows.
- **FF++-excluded check, fall in macro AUC.** "0.3–0.5pp" is now "0.4–0.5pp" for best-single, mean, INV-B and gate, as the `_noffpp` operating points give.
- **Gate against mean fusion at LOFO (main Sec. 5.1).** "n.s., 0/3 seeds" is now "n.s.; gate ahead at 0/3 seeds", which says what the count counts.
- **How best-single is chosen (main Sec. 4).** "the strongest expert chosen in-fold" is now "the expert with the best out-of-fold macro AUC, picked per seed", which is what `run_operating_points` and `run_tail_robustness` do: each expert is calibrated in-fold, and the best one is then picked on the pooled out-of-fold scores. Picking with hindsight can only favour the baseline.

## Outputs deliberately not shipped

`oracle_k4` (an earlier join of 34,088 videos) and `equivalence_dfdm_alias` (the earlier probe cell) are not shipped; the camera-ready numbers come from `tier1_theorem_k4`, `winner_ceiling_k4_dfdm_alias` and `operating_points_dfdm_alias` for the first, and `equivalence_dfdm_alias_featprobe` for the second.
