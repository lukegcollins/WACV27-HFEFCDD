# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9319 | 0.9080 |
| mean | 0.9525 | 0.9311 |
| stack | 0.9522 | 0.9302 |
| **invb** | 0.9523 | 0.9309 |
| gate | 0.9528 | 0.9292 |
| **probe** | 0.9470 | 0.9427 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0053  95% CI [-0.0204, +0.0063]  (n.s.)
- vs mean: Δ=-0.0055  95% CI [-0.0205, +0.0060]  (n.s.)
- vs best_single: Δ=+0.0150  95% CI [+0.0024, +0.0276]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0119  95% CI [+0.0001, +0.0217]  (significant)
- vs mean: Δ=+0.0116  95% CI [+0.0001, +0.0212]  (significant)
- vs best_single: Δ=+0.0347  95% CI [+0.0194, +0.0516]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
