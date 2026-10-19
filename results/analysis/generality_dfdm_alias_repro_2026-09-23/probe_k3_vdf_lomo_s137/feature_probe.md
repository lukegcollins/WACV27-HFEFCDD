# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9289 | 0.9018 |
| mean | 0.9534 | 0.9390 |
| stack | 0.9543 | 0.9385 |
| **invb** | 0.9537 | 0.9391 |
| gate | 0.9567 | 0.9376 |
| **probe** | 0.9795 | 0.9712 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0257  95% CI [+0.0164, +0.0361]  (significant)
- vs mean: Δ=+0.0261  95% CI [+0.0169, +0.0367]  (significant)
- vs best_single: Δ=+0.0505  95% CI [+0.0363, +0.0648]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0321  95% CI [+0.0179, +0.0504]  (significant)
- vs mean: Δ=+0.0322  95% CI [+0.0180, +0.0503]  (significant)
- vs best_single: Δ=+0.0695  95% CI [+0.0484, +0.0898]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
