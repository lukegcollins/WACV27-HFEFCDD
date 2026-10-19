# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9232 | 0.9098 |
| mean | 0.9427 | 0.9313 |
| stack | 0.9420 | 0.9296 |
| **invb** | 0.9427 | 0.9312 |
| gate | 0.9430 | 0.9309 |
| **probe** | 0.9651 | 0.9682 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0225  95% CI [+0.0121, +0.0358]  (significant)
- vs mean: Δ=+0.0225  95% CI [+0.0123, +0.0355]  (significant)
- vs best_single: Δ=+0.0419  95% CI [+0.0213, +0.0701]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0370  95% CI [+0.0182, +0.0502]  (significant)
- vs mean: Δ=+0.0369  95% CI [+0.0183, +0.0498]  (significant)
- vs best_single: Δ=+0.0584  95% CI [+0.0319, +0.0831]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
