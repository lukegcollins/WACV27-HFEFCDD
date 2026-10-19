# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9318 | 0.9103 |
| mean | 0.9542 | 0.9388 |
| stack | 0.9550 | 0.9384 |
| **invb** | 0.9545 | 0.9389 |
| gate | 0.9573 | 0.9375 |
| **probe** | 0.9799 | 0.9710 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0254  95% CI [+0.0159, +0.0365]  (significant)
- vs mean: Δ=+0.0257  95% CI [+0.0162, +0.0368]  (significant)
- vs best_single: Δ=+0.0481  95% CI [+0.0307, +0.0675]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0321  95% CI [+0.0179, +0.0495]  (significant)
- vs mean: Δ=+0.0322  95% CI [+0.0181, +0.0494]  (significant)
- vs best_single: Δ=+0.0607  95% CI [+0.0381, +0.0864]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
