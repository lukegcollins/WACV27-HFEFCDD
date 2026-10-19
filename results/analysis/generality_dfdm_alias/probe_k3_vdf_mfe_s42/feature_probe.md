# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9232 | 0.9098 |
| mean | 0.9470 | 0.9372 |
| stack | 0.9464 | 0.9361 |
| **invb** | 0.9472 | 0.9371 |
| gate | 0.9473 | 0.9359 |
| **probe** | 0.9706 | 0.9712 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0234  95% CI [+0.0142, +0.0355]  (significant)
- vs mean: Δ=+0.0237  95% CI [+0.0147, +0.0353]  (significant)
- vs best_single: Δ=+0.0474  95% CI [+0.0256, +0.0765]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0341  95% CI [+0.0159, +0.0488]  (significant)
- vs mean: Δ=+0.0341  95% CI [+0.0161, +0.0485]  (significant)
- vs best_single: Δ=+0.0615  95% CI [+0.0335, +0.0884]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
