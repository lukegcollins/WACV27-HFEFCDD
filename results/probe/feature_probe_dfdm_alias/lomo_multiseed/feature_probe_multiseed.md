# Feature-fusion gate -- multi-seed summary (3 seeds)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9298±0.0017 | 0.9033±0.0065 |
| mean | 0.9513±0.0007 | 0.9374±0.0008 |
| stack | 0.9540±0.0009 | 0.9381±0.0012 |
| **invb** | 0.9533±0.0008 | 0.9384±0.0009 |
| gate | 0.9558±0.0002 | 0.9350±0.0010 |
| **probe** | 0.9800±0.0003 | 0.9712±0.0003 |

Probe − reference (mean±std over seeds; significant-seed count):
- vs invb: macro Δ=0.0267±0.0007 (3/3 sig)  |  micro Δ=0.0327±0.0013 (3/3 sig)
- vs mean: macro Δ=0.0287±0.0007 (3/3 sig)  |  micro Δ=0.0338±0.0012 (3/3 sig)
- vs best_single: macro Δ=0.0502±0.0015 (3/3 sig)  |  micro Δ=0.0679±0.0067 (3/3 sig)
