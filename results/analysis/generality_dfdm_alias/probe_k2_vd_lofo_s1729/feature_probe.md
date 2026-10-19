# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9326 | 0.9080 |
| mean | 0.9480 | 0.9311 |
| stack | 0.9481 | 0.9302 |
| **invb** | 0.9482 | 0.9309 |
| gate | 0.9490 | 0.9292 |
| **probe** | 0.9477 | 0.9427 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0005  95% CI [-0.0197, +0.0120]  (n.s.)
- vs mean: Δ=-0.0004  95% CI [-0.0194, +0.0122]  (n.s.)
- vs best_single: Δ=+0.0151  95% CI [+0.0023, +0.0289]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0119  95% CI [-0.0039, +0.0205]  (n.s.)
- vs mean: Δ=+0.0116  95% CI [-0.0039, +0.0200]  (n.s.)
- vs best_single: Δ=+0.0347  95% CI [+0.0152, +0.0488]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
