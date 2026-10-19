# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9302 | 0.9094 |
| mean | 0.9451 | 0.9335 |
| stack | 0.9489 | 0.9365 |
| **invb** | 0.9487 | 0.9362 |
| gate | 0.9457 | 0.9306 |
| **probe** | 0.9481 | 0.9448 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0006  95% CI [-0.0217, +0.0126]  (n.s.)
- vs mean: Δ=+0.0030  95% CI [-0.0198, +0.0175]  (n.s.)
- vs best_single: Δ=+0.0179  95% CI [+0.0036, +0.0336]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0086  95% CI [-0.0088, +0.0206]  (n.s.)
- vs mean: Δ=+0.0113  95% CI [-0.0076, +0.0234]  (n.s.)
- vs best_single: Δ=+0.0354  95% CI [+0.0141, +0.0558]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
