# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9263 | 0.9103 |
| mean | 0.9496 | 0.9388 |
| stack | 0.9494 | 0.9384 |
| **invb** | 0.9499 | 0.9389 |
| gate | 0.9482 | 0.9375 |
| **probe** | 0.9693 | 0.9710 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0194  95% CI [+0.0094, +0.0314]  (significant)
- vs mean: Δ=+0.0196  95% CI [+0.0097, +0.0315]  (significant)
- vs best_single: Δ=+0.0429  95% CI [+0.0237, +0.0657]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0321  95% CI [+0.0159, +0.0457]  (significant)
- vs mean: Δ=+0.0322  95% CI [+0.0163, +0.0457]  (significant)
- vs best_single: Δ=+0.0607  95% CI [+0.0351, +0.0827]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
