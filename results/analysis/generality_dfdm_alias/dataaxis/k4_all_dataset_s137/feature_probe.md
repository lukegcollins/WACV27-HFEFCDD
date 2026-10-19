# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9281 | 0.9092 |
| mean | 0.9452 | 0.9334 |
| stack | 0.9488 | 0.9360 |
| **invb** | 0.9478 | 0.9352 |
| gate | 0.9464 | 0.9305 |
| **probe** | 0.9578 | 0.9483 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0100  95% CI [+0.0031, +0.0164]  (significant)
- vs mean: Δ=+0.0126  95% CI [+0.0051, +0.0198]  (significant)
- vs best_single: Δ=+0.0297  95% CI [+0.0158, +0.0468]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0132  95% CI [+0.0023, +0.0246]  (significant)
- vs mean: Δ=+0.0150  95% CI [+0.0034, +0.0261]  (significant)
- vs best_single: Δ=+0.0391  95% CI [+0.0211, +0.0583]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
