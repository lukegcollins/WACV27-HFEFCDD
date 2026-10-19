# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9302 | 0.9098 |
| mean | 0.9499 | 0.9360 |
| stack | 0.9502 | 0.9359 |
| **invb** | 0.9501 | 0.9360 |
| gate | 0.9494 | 0.9324 |
| **probe** | 0.9499 | 0.9454 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0002  95% CI [-0.0192, +0.0122]  (n.s.)
- vs mean: Δ=+0.0001  95% CI [-0.0194, +0.0127]  (n.s.)
- vs best_single: Δ=+0.0197  95% CI [+0.0060, +0.0342]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0094  95% CI [-0.0055, +0.0217]  (n.s.)
- vs mean: Δ=+0.0094  95% CI [-0.0050, +0.0216]  (n.s.)
- vs best_single: Δ=+0.0355  95% CI [+0.0159, +0.0537]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
