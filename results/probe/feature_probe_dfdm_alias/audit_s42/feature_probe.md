# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9283 | 0.8931 |
| mean | 0.9501 | 0.9318 |
| stack | 0.9522 | 0.9331 |
| **invb** | 0.9519 | 0.9331 |
| gate | 0.9493 | 0.9266 |
| **probe** | 0.9513 | 0.9486 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0006  95% CI [-0.0132, +0.0094]  (n.s.)
- vs mean: Δ=+0.0012  95% CI [-0.0123, +0.0116]  (n.s.)
- vs best_single: Δ=+0.0230  95% CI [+0.0054, +0.0398]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0155  95% CI [+0.0073, +0.0237]  (significant)
- vs mean: Δ=+0.0168  95% CI [+0.0084, +0.0251]  (significant)
- vs best_single: Δ=+0.0555  95% CI [+0.0343, +0.0756]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
