# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9271 | 0.9174 |
| mean | 0.9465 | 0.9407 |
| stack | 0.9498 | 0.9422 |
| **invb** | 0.9492 | 0.9419 |
| gate | 0.9519 | 0.9449 |
| **probe** | 0.9876 | 0.9908 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0383  95% CI [+0.0235, +0.0558]  (significant)
- vs mean: Δ=+0.0411  95% CI [+0.0260, +0.0591]  (significant)
- vs best_single: Δ=+0.0605  95% CI [+0.0351, +0.0911]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0489  95% CI [+0.0279, +0.0693]  (significant)
- vs mean: Δ=+0.0501  95% CI [+0.0297, +0.0710]  (significant)
- vs best_single: Δ=+0.0733  95% CI [+0.0391, +0.1037]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
