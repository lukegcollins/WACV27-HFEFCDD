# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9232 | 0.9098 |
| mean | 0.9436 | 0.9364 |
| stack | 0.9456 | 0.9367 |
| **invb** | 0.9461 | 0.9374 |
| gate | 0.9437 | 0.9340 |
| **probe** | 0.9710 | 0.9715 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0250  95% CI [+0.0155, +0.0367]  (significant)
- vs mean: Δ=+0.0274  95% CI [+0.0173, +0.0389]  (significant)
- vs best_single: Δ=+0.0478  95% CI [+0.0261, +0.0761]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0342  95% CI [+0.0183, +0.0477]  (significant)
- vs mean: Δ=+0.0351  95% CI [+0.0211, +0.0490]  (significant)
- vs best_single: Δ=+0.0618  95% CI [+0.0341, +0.0880]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
