# Feature-fusion gate -- multi-seed summary (3 seeds)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9300±0.0026 | 0.9081±0.0018 |
| mean | 0.9466±0.0011 | 0.9326±0.0008 |
| stack | 0.9492±0.0013 | 0.9347±0.0014 |
| **invb** | 0.9492±0.0012 | 0.9342±0.0010 |
| gate | 0.9457±0.0012 | 0.9279±0.0011 |
| **probe** | 0.9528±0.0030 | 0.9455±0.0034 |

Probe − reference (mean±std over seeds; significant-seed count):
- vs invb: macro Δ=0.0035±0.0042 (0/3 sig)  |  micro Δ=0.0113±0.0042 (1/3 sig)
- vs mean: macro Δ=0.0062±0.0042 (0/3 sig)  |  micro Δ=0.0129±0.0040 (1/3 sig)
- vs best_single: macro Δ=0.0227±0.0054 (3/3 sig)  |  micro Δ=0.0374±0.0048 (3/3 sig)
