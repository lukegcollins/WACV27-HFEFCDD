# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9228 | 0.9113 |
| mean | 0.9481 | 0.9390 |
| stack | 0.9479 | 0.9385 |
| **invb** | 0.9483 | 0.9391 |
| gate | 0.9473 | 0.9376 |
| **probe** | 0.9700 | 0.9712 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0217  95% CI [+0.0126, +0.0322]  (significant)
- vs mean: Δ=+0.0219  95% CI [+0.0128, +0.0322]  (significant)
- vs best_single: Δ=+0.0472  95% CI [+0.0268, +0.0720]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0321  95% CI [+0.0154, +0.0460]  (significant)
- vs mean: Δ=+0.0322  95% CI [+0.0164, +0.0458]  (significant)
- vs best_single: Δ=+0.0600  95% CI [+0.0328, +0.0835]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
