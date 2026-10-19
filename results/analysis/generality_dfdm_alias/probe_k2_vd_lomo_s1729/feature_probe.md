# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9318 | 0.9103 |
| mean | 0.9523 | 0.9348 |
| stack | 0.9523 | 0.9337 |
| **invb** | 0.9523 | 0.9346 |
| gate | 0.9543 | 0.9338 |
| **probe** | 0.9761 | 0.9680 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0237  95% CI [+0.0142, +0.0343]  (significant)
- vs mean: Δ=+0.0238  95% CI [+0.0145, +0.0341]  (significant)
- vs best_single: Δ=+0.0443  95% CI [+0.0276, +0.0632]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0334  95% CI [+0.0204, +0.0477]  (significant)
- vs mean: Δ=+0.0332  95% CI [+0.0203, +0.0472]  (significant)
- vs best_single: Δ=+0.0576  95% CI [+0.0361, +0.0821]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
