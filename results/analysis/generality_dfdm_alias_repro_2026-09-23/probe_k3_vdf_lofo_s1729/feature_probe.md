# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9326 | 0.9080 |
| mean | 0.9512 | 0.9350 |
| stack | 0.9514 | 0.9351 |
| **invb** | 0.9515 | 0.9350 |
| gate | 0.9500 | 0.9320 |
| **probe** | 0.9518 | 0.9441 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0003  95% CI [-0.0179, +0.0127]  (n.s.)
- vs mean: Δ=+0.0006  95% CI [-0.0180, +0.0132]  (n.s.)
- vs best_single: Δ=+0.0192  95% CI [+0.0064, +0.0329]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0091  95% CI [-0.0055, +0.0186]  (n.s.)
- vs mean: Δ=+0.0091  95% CI [-0.0053, +0.0185]  (n.s.)
- vs best_single: Δ=+0.0361  95% CI [+0.0168, +0.0511]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
