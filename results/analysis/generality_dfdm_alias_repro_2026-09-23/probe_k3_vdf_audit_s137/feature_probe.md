# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9299 | 0.9098 |
| mean | 0.9531 | 0.9360 |
| stack | 0.9539 | 0.9359 |
| **invb** | 0.9534 | 0.9360 |
| gate | 0.9529 | 0.9324 |
| **probe** | 0.9464 | 0.9454 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0070  95% CI [-0.0232, +0.0047]  (n.s.)
- vs mean: Δ=-0.0067  95% CI [-0.0229, +0.0050]  (n.s.)
- vs best_single: Δ=+0.0165  95% CI [+0.0041, +0.0289]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0094  95% CI [-0.0033, +0.0210]  (n.s.)
- vs mean: Δ=+0.0094  95% CI [-0.0032, +0.0206]  (n.s.)
- vs best_single: Δ=+0.0355  95% CI [+0.0184, +0.0547]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
