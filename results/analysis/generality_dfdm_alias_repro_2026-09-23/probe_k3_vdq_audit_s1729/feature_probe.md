# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9319 | 0.9080 |
| mean | 0.9480 | 0.9281 |
| stack | 0.9510 | 0.9312 |
| **invb** | 0.9510 | 0.9303 |
| gate | 0.9493 | 0.9258 |
| **probe** | 0.9455 | 0.9425 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0055  95% CI [-0.0229, +0.0078]  (n.s.)
- vs mean: Δ=-0.0025  95% CI [-0.0207, +0.0109]  (n.s.)
- vs best_single: Δ=+0.0136  95% CI [-0.0008, +0.0267]  (n.s.)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0121  95% CI [-0.0008, +0.0223]  (n.s.)
- vs mean: Δ=+0.0144  95% CI [+0.0011, +0.0244]  (significant)
- vs best_single: Δ=+0.0344  95% CI [+0.0184, +0.0523]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
