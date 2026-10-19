# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43448**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9390 | 0.9111 |
| mean | 0.9496 | 0.9330 |
| stack | 0.9521 | 0.9344 |
| **invb** | 0.9521 | 0.9348 |
| gate | 0.9488 | 0.9271 |
| **probe** | 0.9527 | 0.9510 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0007  95% CI [-0.0123, +0.0101]  (n.s.)
- vs mean: Δ=+0.0031  95% CI [-0.0106, +0.0131]  (n.s.)
- vs best_single: Δ=+0.0138  95% CI [-0.0030, +0.0277]  (n.s.)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0162  95% CI [+0.0072, +0.0249]  (significant)
- vs mean: Δ=+0.0180  95% CI [+0.0083, +0.0265]  (significant)
- vs best_single: Δ=+0.0399  95% CI [+0.0230, +0.0563]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
