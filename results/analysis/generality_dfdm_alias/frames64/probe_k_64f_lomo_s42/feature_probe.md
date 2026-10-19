# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43448**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9388 | 0.9144 |
| mean | 0.9498 | 0.9372 |
| stack | 0.9526 | 0.9380 |
| **invb** | 0.9524 | 0.9387 |
| gate | 0.9526 | 0.9338 |
| **probe** | 0.9782 | 0.9717 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0258  95% CI [+0.0155, +0.0365]  (significant)
- vs mean: Δ=+0.0284  95% CI [+0.0173, +0.0401]  (significant)
- vs best_single: Δ=+0.0394  95% CI [+0.0275, +0.0512]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0330  95% CI [+0.0210, +0.0470]  (significant)
- vs mean: Δ=+0.0346  95% CI [+0.0228, +0.0484]  (significant)
- vs best_single: Δ=+0.0574  95% CI [+0.0399, +0.0738]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
