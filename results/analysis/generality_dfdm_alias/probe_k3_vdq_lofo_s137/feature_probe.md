# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9302 | 0.9098 |
| mean | 0.9427 | 0.9293 |
| stack | 0.9464 | 0.9323 |
| **invb** | 0.9463 | 0.9317 |
| gate | 0.9444 | 0.9265 |
| **probe** | 0.9456 | 0.9427 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0007  95% CI [-0.0223, +0.0128]  (n.s.)
- vs mean: Δ=+0.0029  95% CI [-0.0207, +0.0177]  (n.s.)
- vs best_single: Δ=+0.0154  95% CI [+0.0007, +0.0307]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0110  95% CI [-0.0073, +0.0234]  (n.s.)
- vs mean: Δ=+0.0134  95% CI [-0.0062, +0.0255]  (n.s.)
- vs best_single: Δ=+0.0329  95% CI [+0.0121, +0.0508]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
