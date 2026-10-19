# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9393 | 0.9119 |
| mean | 0.9517 | 0.9321 |
| stack | 0.9546 | 0.9353 |
| **invb** | 0.9547 | 0.9346 |
| gate | 0.9525 | 0.9302 |
| **probe** | 0.9509 | 0.9449 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0038  95% CI [-0.0209, +0.0077]  (n.s.)
- vs mean: Δ=-0.0008  95% CI [-0.0183, +0.0112]  (n.s.)
- vs best_single: Δ=+0.0116  95% CI [-0.0078, +0.0281]  (n.s.)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0103  95% CI [-0.0032, +0.0201]  (n.s.)
- vs mean: Δ=+0.0129  95% CI [-0.0007, +0.0230]  (n.s.)
- vs best_single: Δ=+0.0330  95% CI [+0.0151, +0.0516]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
