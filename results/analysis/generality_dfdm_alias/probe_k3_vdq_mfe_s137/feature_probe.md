# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9228 | 0.9113 |
| mean | 0.9411 | 0.9343 |
| stack | 0.9441 | 0.9353 |
| **invb** | 0.9442 | 0.9357 |
| gate | 0.9412 | 0.9319 |
| **probe** | 0.9656 | 0.9680 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0214  95% CI [+0.0117, +0.0325]  (significant)
- vs mean: Δ=+0.0244  95% CI [+0.0147, +0.0355]  (significant)
- vs best_single: Δ=+0.0428  95% CI [+0.0236, +0.0667]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0323  95% CI [+0.0170, +0.0444]  (significant)
- vs mean: Δ=+0.0337  95% CI [+0.0194, +0.0452]  (significant)
- vs best_single: Δ=+0.0567  95% CI [+0.0310, +0.0792]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
