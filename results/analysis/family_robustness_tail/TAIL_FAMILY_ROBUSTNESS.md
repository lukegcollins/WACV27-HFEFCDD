# Tail robustness under alternative family definitions (Reviewer qf9B W2)

Honest LOFO; seeds [42, 137, 1729] (FSFM frozen seed 42); experts ['vjepa', 'dinov3', 'fsfm', 'freq']; paired family-cluster bootstrap, 2000 iters (resampling the families OF EACH grouping), RNG seed 0. Same pipeline as `run_tail_robustness` (in-fold isotonic calibration, invb vs best-single); only the dataset->family map changes. `*` = 95% CI excludes 0; fusion deltas are invb $-$ best_single (AURC as best $-$ invb: positive = invb lower selective risk). baseline check PASSED: grouping `dfdm_singleton` reproduces the committed `analysis/tail` headline before any new cell is trusted.

| family definition | units | all-wrong curve K1..Kmax (%) | all-wrong K2$-$Kmax | worst-family AUC | AURC (lower) | TPR@1%FPR |
|---|---|---|---|---|---|---|
| paper | 12 | 15.2 -> 7.1 -> 4.6 -> 2.3 | +4.74pp [+2.97,+6.18]* | +4.15pp [+2.88,+6.86]* | +2.01pp [+0.85,+2.95]* | +21.16pp [+3.28,+26.25]* |
| dfdm_singleton | 13 | 15.3 -> 7.1 -> 4.7 -> 2.3 | +4.79pp [+2.92,+6.24]* | +4.55pp [+2.27,+7.26]* | +2.02pp [+0.81,+2.90]* | +20.80pp [+3.66,+26.17]* |
| merge_defo_ffpp | 11 | 15.2 -> 7.1 -> 4.6 -> 2.3 | +4.74pp [+2.84,+6.21]* | +4.15pp [+2.90,+5.32]* | +2.02pp [+0.83,+2.94]* | +21.17pp [+4.06,+26.69]* |
| split_dfdc_ds | 14 | 15.1 -> 7.0 -> 4.6 -> 2.2 | +4.81pp [+3.10,+6.30]* | +5.19pp [+2.27,+6.86]* | +2.00pp [+0.94,+2.89]* | +21.55pp [+3.58,+28.97]* |

## Verdicts

- **allwrong_curve**: SURVIVES every grouping (4/4): the all-wrong curve falls monotonically K1->Kmax and the K2->Kmax drop is significant-positive under each family definition.
- **worst_family_auc**: SURVIVES every grouping (4/4): invb - best_single on worst-family AUC stays significant-positive under each family definition.
- **aurc_lower**: SURVIVES every grouping (4/4): invb - best_single on AURC (lower risk) stays significant-positive under each family definition.
- **tpr_at_1pct**: SURVIVES every grouping (4/4): invb - best_single on TPR@1%FPR stays significant-positive under each family definition.

## LaTeX rows (style of Table S-supp:familyrobust, 02_overleaf_repo/sections/08_supplementary.tex)

```latex
paper (corrected; DFDM$\to$CDF)            & $12$ & $15.2{\to}2.3\%$ & $+4.74$ $[+2.97,+6.18]^{*}$ & $+4.15$ $[+2.88,+6.86]^{*}$ & $+2.01$ $[+0.85,+2.95]^{*}$ & $+21.16$ $[+3.28,+26.25]^{*}$ \\
\;DFDM singleton (original submission)     & $13$ & $15.3{\to}2.3\%$ & $+4.79$ $[+2.92,+6.24]^{*}$ & $+4.55$ $[+2.27,+7.26]^{*}$ & $+2.02$ $[+0.81,+2.90]^{*}$ & $+20.80$ $[+3.66,+26.17]^{*}$ \\
\;$+$ DeeperForensics$\to$FFpp (coarser)   & $11$ & $15.2{\to}2.3\%$ & $+4.74$ $[+2.84,+6.21]^{*}$ & $+4.15$ $[+2.90,+5.32]^{*}$ & $+2.02$ $[+0.83,+2.94]^{*}$ & $+21.17$ $[+4.06,+26.69]^{*}$ \\
\;split DFDC, DS (finer)                   & $14$ & $15.1{\to}2.2\%$ & $+4.81$ $[+3.10,+6.30]^{*}$ & $+5.19$ $[+2.27,+6.86]^{*}$ & $+2.00$ $[+0.94,+2.89]^{*}$ & $+21.55$ $[+3.58,+28.97]^{*}$ \\
```

## Repro

```
python -m tools.routing.run_tail_family_robustness \
  --scores-root publication/WACV2027_FuseDontRoute/04_results/routing_archive/wacv_retrain/scores \
  --tail-json publication/WACV2027_FuseDontRoute/04_results/routing_archive/wacv_retrain/analysis/tail/tail_robustness.json \
  --out publication/WACV2027_FuseDontRoute/04_results/routing_archive/wacv_retrain/analysis/family_robustness_tail
```
