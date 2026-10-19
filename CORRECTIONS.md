# Corrections and additions made after the first submission

The camera-ready paper discloses both items below. Only corrected numbers are shipped in `results/`.

## DFDM grouped with Celeb-DF (before acceptance)

- **Found.** An audit on 2026-07-10 showed that the pristine real videos of DFDM are verbatim Celeb-DF reals (48 of 178 shared with Celeb-DF v2 and v3, by video id). DFDM was therefore not a singleton family: leave-one-family-out held Celeb-DF out while identical reals stayed in training through DFDM, and the family-macro counted those reals twice.
- **Fixed.** DFDM is grouped with Celeb-DF, giving twelve held-out units instead of thirteen. The full pipeline was rerun for three seeds under crossfit, leave-one-dataset-out and leave-one-family-out, with the same paired family-cluster bootstrap.
- **Effect.** Every combiner's level drops by a near-uniform amount (macro AUC about 0.4 pp). No ordering and no significance flag changes, and both headline effects stay: the routing delta reverses from crossfit (+0.36 pp) to leave-one-family-out (-0.07 pp), and the calibration gain is positive and significant under all three protocols (+0.26 to +0.29 pp).
- **Where.** The record is `results/evidence/DFDM_ALIAS_RERUN_2026-07-11.md`, and the five-expert counterpart is `results/evidence/K5_LOFO_AND_ALIAS_VERDICT.md`. The original DFDM-singleton grouping remains as a row of the supplementary tail-robustness table (`results/analysis/family_robustness_tail`). The pre-correction outputs are not shipped.

## Camera-ready additions

- **FF++-excluded check.** Every expert is trained on FF++ c23, and FF++ is also one of the evaluation families. The camera-ready adds a check with every FF++ video removed from the pool before any fold is built (eleven families, no retraining). The readout rule was written and committed before the run (`results/evidence/PREREG_2026-10-19_ffpp_excluded.md`); the result is `results/evidence/FFPP_EXCLUDED_VERDICT.md` (readout: survives), with outputs in the `*_dfdm_alias_noffpp` directories of `results/analysis/`.
- **`--exclude-family` option.** The released analysis scripts gained an `--exclude-family` option for this check (`run_operating_points`, `run_leakage_table`, `run_tail_robustness`). Run without it, they reproduce the earlier outputs byte for byte.
- **Frame count.** The 64-frame check is reported at three seeds (`results/evidence/PREREG_2026-09-23_64f_seeds.md`, `results/evidence/FRAMES64_3SEED_VERDICT.md`).

## Outputs deliberately not shipped

`oracle_k4` (an earlier join of 34,088 videos) and `equivalence_dfdm_alias` (the earlier probe cell) are not shipped; the camera-ready numbers come from `tier1_theorem_k4`, `winner_ceiling_k4_dfdm_alias` and `operating_points_dfdm_alias` for the first, and `equivalence_dfdm_alias_featprobe` for the second.
