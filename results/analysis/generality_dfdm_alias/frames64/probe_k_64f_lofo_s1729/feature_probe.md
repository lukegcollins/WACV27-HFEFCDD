# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9331 | 0.9085 |
| mean | 0.9449 | 0.9321 |
| stack | 0.9488 | 0.9353 |
| **invb** | 0.9491 | 0.9346 |
| gate | 0.9470 | 0.9302 |
| **probe** | 0.9511 | 0.9449 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0020  95% CI [-0.0187, +0.0158]  (n.s.)
- vs mean: Δ=+0.0062  95% CI [-0.0164, +0.0211]  (n.s.)
- vs best_single: Δ=+0.0180  95% CI [+0.0054, +0.0319]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0103  95% CI [-0.0064, +0.0205]  (n.s.)
- vs mean: Δ=+0.0129  95% CI [-0.0053, +0.0243]  (n.s.)
- vs best_single: Δ=+0.0365  95% CI [+0.0164, +0.0548]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
