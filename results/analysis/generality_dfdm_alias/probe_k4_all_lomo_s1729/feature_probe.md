# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9318 | 0.9103 |
| mean | 0.9518 | 0.9379 |
| stack | 0.9546 | 0.9389 |
| **invb** | 0.9539 | 0.9390 |
| gate | 0.9560 | 0.9359 |
| **probe** | 0.9803 | 0.9710 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0263  95% CI [+0.0165, +0.0377]  (significant)
- vs mean: Δ=+0.0285  95% CI [+0.0187, +0.0403]  (significant)
- vs best_single: Δ=+0.0485  95% CI [+0.0311, +0.0680]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0320  95% CI [+0.0187, +0.0490]  (significant)
- vs mean: Δ=+0.0331  95% CI [+0.0211, +0.0498]  (significant)
- vs best_single: Δ=+0.0607  95% CI [+0.0380, +0.0879]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
