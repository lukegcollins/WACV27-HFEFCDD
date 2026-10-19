# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9318 | 0.9183 |
| mean | 0.9482 | 0.9419 |
| stack | 0.9513 | 0.9436 |
| **invb** | 0.9509 | 0.9432 |
| gate | 0.9510 | 0.9447 |
| **probe** | 0.9874 | 0.9913 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0365  95% CI [+0.0212, +0.0544]  (significant)
- vs mean: Δ=+0.0393  95% CI [+0.0239, +0.0572]  (significant)
- vs best_single: Δ=+0.0556  95% CI [+0.0324, +0.0830]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0481  95% CI [+0.0284, +0.0662]  (significant)
- vs mean: Δ=+0.0493  95% CI [+0.0301, +0.0679]  (significant)
- vs best_single: Δ=+0.0730  95% CI [+0.0426, +0.0986]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
