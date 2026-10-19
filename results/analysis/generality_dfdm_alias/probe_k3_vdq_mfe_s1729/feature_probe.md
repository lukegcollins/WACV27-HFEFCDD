# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9263 | 0.9103 |
| mean | 0.9406 | 0.9338 |
| stack | 0.9444 | 0.9352 |
| **invb** | 0.9445 | 0.9353 |
| gate | 0.9419 | 0.9320 |
| **probe** | 0.9651 | 0.9682 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0206  95% CI [+0.0102, +0.0330]  (significant)
- vs mean: Δ=+0.0244  95% CI [+0.0132, +0.0367]  (significant)
- vs best_single: Δ=+0.0387  95% CI [+0.0207, +0.0615]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0328  95% CI [+0.0188, +0.0451]  (significant)
- vs mean: Δ=+0.0344  95% CI [+0.0208, +0.0461]  (significant)
- vs best_single: Δ=+0.0578  95% CI [+0.0329, +0.0791]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
