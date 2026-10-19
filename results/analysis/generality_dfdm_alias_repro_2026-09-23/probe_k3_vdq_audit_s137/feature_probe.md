# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9299 | 0.9098 |
| mean | 0.9482 | 0.9293 |
| stack | 0.9509 | 0.9323 |
| **invb** | 0.9507 | 0.9317 |
| gate | 0.9488 | 0.9265 |
| **probe** | 0.9432 | 0.9427 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0076  95% CI [-0.0245, +0.0047]  (n.s.)
- vs mean: Δ=-0.0051  95% CI [-0.0229, +0.0076]  (n.s.)
- vs best_single: Δ=+0.0132  95% CI [-0.0002, +0.0257]  (n.s.)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0110  95% CI [-0.0029, +0.0231]  (n.s.)
- vs mean: Δ=+0.0134  95% CI [-0.0004, +0.0250]  (n.s.)
- vs best_single: Δ=+0.0329  95% CI [+0.0156, +0.0538]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
