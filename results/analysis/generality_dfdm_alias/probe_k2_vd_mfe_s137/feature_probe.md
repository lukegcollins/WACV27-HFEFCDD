# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9228 | 0.9113 |
| mean | 0.9447 | 0.9354 |
| stack | 0.9441 | 0.9340 |
| **invb** | 0.9447 | 0.9352 |
| gate | 0.9447 | 0.9344 |
| **probe** | 0.9652 | 0.9681 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0205  95% CI [+0.0111, +0.0316]  (significant)
- vs mean: Δ=+0.0205  95% CI [+0.0111, +0.0313]  (significant)
- vs best_single: Δ=+0.0424  95% CI [+0.0234, +0.0655]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0328  95% CI [+0.0158, +0.0452]  (significant)
- vs mean: Δ=+0.0327  95% CI [+0.0160, +0.0449]  (significant)
- vs best_single: Δ=+0.0568  95% CI [+0.0309, +0.0784]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
