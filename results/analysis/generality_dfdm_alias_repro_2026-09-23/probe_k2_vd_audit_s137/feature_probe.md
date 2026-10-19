# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9299 | 0.9098 |
| mean | 0.9518 | 0.9327 |
| stack | 0.9515 | 0.9315 |
| **invb** | 0.9516 | 0.9325 |
| gate | 0.9523 | 0.9312 |
| **probe** | 0.9433 | 0.9430 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0083  95% CI [-0.0236, +0.0036]  (n.s.)
- vs mean: Δ=-0.0085  95% CI [-0.0238, +0.0033]  (n.s.)
- vs best_single: Δ=+0.0134  95% CI [+0.0006, +0.0255]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0105  95% CI [-0.0038, +0.0241]  (n.s.)
- vs mean: Δ=+0.0103  95% CI [-0.0039, +0.0235]  (n.s.)
- vs best_single: Δ=+0.0331  95% CI [+0.0155, +0.0544]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
