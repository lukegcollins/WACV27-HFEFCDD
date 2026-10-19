# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9384 | 0.9144 |
| mean | 0.9519 | 0.9378 |
| stack | 0.9547 | 0.9393 |
| **invb** | 0.9545 | 0.9397 |
| gate | 0.9547 | 0.9361 |
| **probe** | 0.9783 | 0.9694 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0238  95% CI [+0.0147, +0.0335]  (significant)
- vs mean: Δ=+0.0264  95% CI [+0.0165, +0.0368]  (significant)
- vs best_single: Δ=+0.0399  95% CI [+0.0282, +0.0514]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0297  95% CI [+0.0184, +0.0430]  (significant)
- vs mean: Δ=+0.0316  95% CI [+0.0207, +0.0447]  (significant)
- vs best_single: Δ=+0.0550  95% CI [+0.0387, +0.0711]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
