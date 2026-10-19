# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9319 | 0.9080 |
| mean | 0.9539 | 0.9350 |
| stack | 0.9547 | 0.9351 |
| **invb** | 0.9542 | 0.9350 |
| gate | 0.9540 | 0.9320 |
| **probe** | 0.9492 | 0.9441 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0050  95% CI [-0.0207, +0.0065]  (n.s.)
- vs mean: Δ=-0.0047  95% CI [-0.0203, +0.0067]  (n.s.)
- vs best_single: Δ=+0.0172  95% CI [+0.0044, +0.0306]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0091  95% CI [-0.0034, +0.0195]  (n.s.)
- vs mean: Δ=+0.0091  95% CI [-0.0037, +0.0194]  (n.s.)
- vs best_single: Δ=+0.0361  95% CI [+0.0205, +0.0521]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
