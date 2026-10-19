# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9232 | 0.9098 |
| mean | 0.9375 | 0.9318 |
| stack | 0.9412 | 0.9326 |
| **invb** | 0.9412 | 0.9331 |
| gate | 0.9388 | 0.9295 |
| **probe** | 0.9655 | 0.9683 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0243  95% CI [+0.0139, +0.0367]  (significant)
- vs mean: Δ=+0.0280  95% CI [+0.0170, +0.0410]  (significant)
- vs best_single: Δ=+0.0423  95% CI [+0.0220, +0.0698]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0352  95% CI [+0.0188, +0.0474]  (significant)
- vs mean: Δ=+0.0365  95% CI [+0.0219, +0.0488]  (significant)
- vs best_single: Δ=+0.0586  95% CI [+0.0319, +0.0834]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
