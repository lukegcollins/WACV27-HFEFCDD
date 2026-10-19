# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9302 | 0.9098 |
| mean | 0.9474 | 0.9327 |
| stack | 0.9474 | 0.9315 |
| **invb** | 0.9475 | 0.9325 |
| gate | 0.9484 | 0.9312 |
| **probe** | 0.9458 | 0.9430 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0017  95% CI [-0.0216, +0.0108]  (n.s.)
- vs mean: Δ=-0.0017  95% CI [-0.0214, +0.0110]  (n.s.)
- vs best_single: Δ=+0.0156  95% CI [+0.0012, +0.0296]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0105  95% CI [-0.0071, +0.0248]  (n.s.)
- vs mean: Δ=+0.0103  95% CI [-0.0071, +0.0247]  (n.s.)
- vs best_single: Δ=+0.0331  95% CI [+0.0118, +0.0505]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
