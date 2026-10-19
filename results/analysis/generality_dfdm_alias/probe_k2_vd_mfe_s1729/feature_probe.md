# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9263 | 0.9103 |
| mean | 0.9459 | 0.9348 |
| stack | 0.9456 | 0.9337 |
| **invb** | 0.9460 | 0.9346 |
| gate | 0.9461 | 0.9338 |
| **probe** | 0.9642 | 0.9680 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0182  95% CI [+0.0083, +0.0302]  (significant)
- vs mean: Δ=+0.0183  95% CI [+0.0086, +0.0300]  (significant)
- vs best_single: Δ=+0.0379  95% CI [+0.0202, +0.0598]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0334  95% CI [+0.0176, +0.0454]  (significant)
- vs mean: Δ=+0.0332  95% CI [+0.0175, +0.0449]  (significant)
- vs best_single: Δ=+0.0576  95% CI [+0.0332, +0.0783]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
