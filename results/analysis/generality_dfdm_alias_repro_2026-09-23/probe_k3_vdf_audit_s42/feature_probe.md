# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9283 | 0.8931 |
| mean | 0.9521 | 0.9336 |
| stack | 0.9524 | 0.9329 |
| **invb** | 0.9522 | 0.9335 |
| gate | 0.9520 | 0.9305 |
| **probe** | 0.9529 | 0.9483 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0006  95% CI [-0.0094, +0.0098]  (n.s.)
- vs mean: Δ=+0.0008  95% CI [-0.0095, +0.0099]  (n.s.)
- vs best_single: Δ=+0.0245  95% CI [+0.0090, +0.0403]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0148  95% CI [+0.0071, +0.0224]  (significant)
- vs mean: Δ=+0.0147  95% CI [+0.0068, +0.0225]  (significant)
- vs best_single: Δ=+0.0552  95% CI [+0.0345, +0.0755]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
