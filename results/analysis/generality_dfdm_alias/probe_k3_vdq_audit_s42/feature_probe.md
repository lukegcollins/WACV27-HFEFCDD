# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9283 | 0.8931 |
| mean | 0.9464 | 0.9269 |
| stack | 0.9487 | 0.9288 |
| **invb** | 0.9489 | 0.9286 |
| gate | 0.9471 | 0.9230 |
| **probe** | 0.9473 | 0.9475 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0016  95% CI [-0.0146, +0.0086]  (n.s.)
- vs mean: Δ=+0.0009  95% CI [-0.0128, +0.0115]  (n.s.)
- vs best_single: Δ=+0.0189  95% CI [+0.0013, +0.0350]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0189  95% CI [+0.0092, +0.0288]  (significant)
- vs mean: Δ=+0.0206  95% CI [+0.0111, +0.0300]  (significant)
- vs best_single: Δ=+0.0544  95% CI [+0.0334, +0.0742]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
