# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9318 | 0.9103 |
| mean | 0.9483 | 0.9338 |
| stack | 0.9514 | 0.9352 |
| **invb** | 0.9513 | 0.9353 |
| gate | 0.9523 | 0.9320 |
| **probe** | 0.9769 | 0.9682 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0256  95% CI [+0.0163, +0.0359]  (significant)
- vs mean: Δ=+0.0285  95% CI [+0.0187, +0.0390]  (significant)
- vs best_single: Δ=+0.0451  95% CI [+0.0283, +0.0642]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0328  95% CI [+0.0209, +0.0467]  (significant)
- vs mean: Δ=+0.0344  95% CI [+0.0234, +0.0472]  (significant)
- vs best_single: Δ=+0.0578  95% CI [+0.0360, +0.0828]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
