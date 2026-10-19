# LOFO robustness to alternative family definitions

Seeds [42, 137, 1729] (FSFM frozen seed 42); paired family-cluster bootstrap, 2000 iters, RNG seed 0. Same pipeline as `run_operating_points` (in-fold isotonic calibration, five combiners); only the dataset->family map changes. `*` = 95% CI excludes 0.

| family definition | held-out units | macro AUC (mean / invB / gate) | gate$-$mean | invB$-$mean |
|---|---|---|---|---|
| paper | 12 | 0.9466 / 0.9492 / 0.9459 | -0.09pp [-0.37,+0.17] | +0.27pp [+0.12,+0.41]* |
| merge_defo_ffpp | 11 | 0.9441 / 0.9466 / 0.9435 | -0.09pp [-0.37,+0.19] | +0.24pp [+0.10,+0.38]* |
| split_dfdc_ds | 14 | 0.9412 / 0.9436 / 0.9398 | -0.16pp [-0.44,+0.11] | +0.23pp [+0.05,+0.40]* |

Reading: across every alternative definition the routing delta (gate$-$mean) stays non-significant and near zero, while the calibration gain (invB$-$mean) stays positive and significant. The honest verdict does not depend on the exact family boundaries; the apparent routing gain returns only as the folds are made finer/leakier (LODO, crossfit), as reported in the main paper.