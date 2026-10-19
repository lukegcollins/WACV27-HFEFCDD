# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9263 | 0.9103 |
| mean | 0.9460 | 0.9379 |
| stack | 0.9486 | 0.9389 |
| **invb** | 0.9487 | 0.9390 |
| gate | 0.9454 | 0.9359 |
| **probe** | 0.9699 | 0.9710 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0212  95% CI [+0.0109, +0.0332]  (significant)
- vs mean: Δ=+0.0239  95% CI [+0.0135, +0.0359]  (significant)
- vs best_single: Δ=+0.0436  95% CI [+0.0246, +0.0670]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0320  95% CI [+0.0174, +0.0456]  (significant)
- vs mean: Δ=+0.0331  95% CI [+0.0199, +0.0471]  (significant)
- vs best_single: Δ=+0.0607  95% CI [+0.0349, +0.0834]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
