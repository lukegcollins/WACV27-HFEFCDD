# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9274 | 0.9063 |
| mean | 0.9488 | 0.9336 |
| stack | 0.9487 | 0.9329 |
| **invb** | 0.9490 | 0.9335 |
| gate | 0.9484 | 0.9305 |
| **probe** | 0.9555 | 0.9483 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0065  95% CI [-0.0051, +0.0154]  (n.s.)
- vs mean: Δ=+0.0068  95% CI [-0.0051, +0.0155]  (n.s.)
- vs best_single: Δ=+0.0282  95% CI [+0.0139, +0.0438]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0148  95% CI [+0.0060, +0.0210]  (significant)
- vs mean: Δ=+0.0147  95% CI [+0.0063, +0.0209]  (significant)
- vs best_single: Δ=+0.0420  95% CI [+0.0206, +0.0608]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
