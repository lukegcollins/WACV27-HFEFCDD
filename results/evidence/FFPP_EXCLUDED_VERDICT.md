# FF++-excluded check (eleven families): verdict

Pre-registration: `revision/PREREG_2026-10-19_ffpp_excluded.md` (committed before any number existed).

All FF++ videos were removed from the joined per-video pool before any fold was built, so FF++ is absent from
both combiner fitting and evaluation. Grouping (12-unit DFDM-to-CDF alias, minus FFpp), seeds 42/137/1729,
expert trio, metrics and bootstrap settings are as in the paper. No retraining.

Outputs (next to the shipped ones, suffix `_dfdm_alias_noffpp`):
`04_results/routing_archive/wacv_retrain/analysis/{operating_points,leakage_table,tail}_dfdm_alias_noffpp/`.

Pipeline check: the unchanged default configuration rerun without the flag reproduces the shipped
`operating_points_dfdm_alias`, `leakage_table_dfdm_alias` and `tail_dfdm_alias` JSON byte-for-byte.

## Readout: SURVIVES

| criterion | 12 families | 11 families (no FF++) | holds |
|---|---|---|---|
| LOFO invb-minus-mean, CI excludes 0 and positive | +0.27pp [+0.12, +0.41] | +0.27pp [+0.12, +0.43] | yes |
| LOFO gate-minus-mean not significantly positive | -0.07pp [-0.37, +0.17] | -0.11pp [-0.43, +0.18] | yes |
| ladder: crossfit gate-minus-mean point above LOFO point | +0.36 vs -0.07 | +0.34 vs -0.11 | yes |

## Table 1 (LOFO), with and without FF++

| metric (LOFO) | set | best single | mean | inv-Brier | gate |
|---|---|---|---|---|---|
| macro AUC | 12 families | 0.9300 | 0.9466 | 0.9492 | 0.9459 |
| macro AUC | 11 (no FF++) | 0.9253 | 0.9430 | 0.9457 | 0.9418 |
| micro AUC | 12 families | 0.9081 | 0.9326 | 0.9342 | 0.9278 |
| micro AUC | 11 (no FF++) | 0.9032 | 0.9285 | 0.9302 | 0.9238 |
| pAUC@5% (macro) | 12 families | 0.8129 | 0.8405 | 0.8494 | 0.8459 |
| pAUC@5% (macro) | 11 (no FF++) | 0.7993 | 0.8286 | 0.8377 | 0.8342 |
| TPR@1%FPR (macro) | 12 families | 0.5674 | 0.6211 | 0.6484 | 0.6313 |
| TPR@1%FPR (macro) | 11 (no FF++) | 0.5355 | 0.5916 | 0.6192 | 0.6058 |
| recalibrated Brier | 12 families | 0.1107 | 0.0986 | 0.0971 | 0.1000 |
| recalibrated Brier | 11 (no FF++) | 0.1140 | 0.1019 | 0.1004 | 0.1032 |

Every level is lower without FF++ (the held-in-training family is the easiest to score), by 0.3 to 0.5pp macro AUC
and 2.55 to 2.95pp TPR@1%FPR for the combiners; Brier is higher by about 0.003. The ordering of the four
methods is unchanged on every metric (inverse-Brier best, gate between mean and inverse-Brier on pAUC/TPR,
gate below mean on AUC and Brier).

## Table 3 (leakage ladder, macro AUC, pp, 95% paired cluster-bootstrap CI, * excludes 0)

| contrast | set | crossfit | LODO | LOFO |
|---|---|---|---|---|
| gate-minus-mean | 12 families | +0.36 [+0.07, +0.66]* | +0.16 [-0.26, +0.58] | -0.07 [-0.37, +0.17] |
| gate-minus-mean | 11 (no FF++) | +0.34 [+0.03, +0.68]* | +0.12 [-0.30, +0.56] | -0.11 [-0.43, +0.18] |
| invb-minus-mean | 12 families | +0.26 [+0.13, +0.40]* | +0.29 [+0.16, +0.43]* | +0.27 [+0.12, +0.41]* |
| invb-minus-mean | 11 (no FF++) | +0.27 [+0.13, +0.41]* | +0.31 [+0.17, +0.45]* | +0.27 [+0.12, +0.43]* |

The reversal (gate positive and significant under crossfit, negative under LOFO) and the stable inverse-Brier
edge both persist. The crossfit gate CI lower bound is +0.03pp, close to zero, as it is with FF++ (+0.07).

Descriptive, outside the readout: under LOFO the gate beats mean-fusion on pAUC@5% and TPR@1%FPR in 3/3 seeds
without FF++ (pAUC 3/3 and TPR 1/3 with FF++), with gate-minus-mean AUC still 0/3 seeds.

## Table 4 (tail robustness, LOFO, pp, 95% CI)

| quantity | 12 families | 11 (no FF++) | sign kept |
|---|---|---|---|
| all-wrong K2-K4 | +4.74 [+2.97, +6.18] SIG | +4.88 [+3.09, +6.20] SIG | yes |
| worst-family AUC, invb-minus-best single | +4.15 [+2.88, +6.86] SIG | +4.12 [+2.90, +5.27] SIG | yes |
| AURC, best single-minus-invb (lower risk) | +2.01 [+0.85, +2.95] SIG | +2.13 [+0.88, +2.95] SIG | yes |
| TPR@1%FPR, invb-minus-best single | +21.16 [+3.28, +26.25] SIG | +22.48 [+4.22, +27.10] SIG | yes |

All-wrong curve (K1/K2/K3/K4): 15.2/7.1/4.6/2.3% with FF++, 15.7/7.3/4.9/2.5% without.
Every tail claim keeps its sign and remains significant; the crossfit and LODO contrasts move by at most 0.2pp
(all-wrong, worst-family, AURC) or 1.2pp (TPR@1%FPR).

## Notes

- Worst-family AUC points (LOFO): best single 0.8541 -> 0.8545, inverse-Brier 0.8957 -> 0.8957, so the minimum is
  essentially unchanged by dropping FF++.
- Pool size (LOFO tail run): 130,356 videos in 12 units with FF++, 124,056 videos in 11 units without
  (6,300 FF++ videos removed).
