# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9283 | 0.8931 |
| mean | 0.9505 | 0.9281 |
| stack | 0.9499 | 0.9264 |
| **invb** | 0.9502 | 0.9278 |
| gate | 0.9499 | 0.9265 |
| **probe** | 0.9496 | 0.9470 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0005  95% CI [-0.0100, +0.0084]  (n.s.)
- vs mean: Δ=-0.0008  95% CI [-0.0104, +0.0080]  (n.s.)
- vs best_single: Δ=+0.0213  95% CI [+0.0062, +0.0361]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0192  95% CI [+0.0092, +0.0288]  (significant)
- vs mean: Δ=+0.0190  95% CI [+0.0089, +0.0288]  (significant)
- vs best_single: Δ=+0.0540  95% CI [+0.0329, +0.0740]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
