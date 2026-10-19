# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9299 | 0.9098 |
| mean | 0.9512 | 0.9333 |
| stack | 0.9539 | 0.9359 |
| **invb** | 0.9531 | 0.9351 |
| gate | 0.9500 | 0.9285 |
| **probe** | 0.9460 | 0.9444 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0071  95% CI [-0.0240, +0.0047]  (n.s.)
- vs mean: Δ=-0.0051  95% CI [-0.0224, +0.0070]  (n.s.)
- vs best_single: Δ=+0.0161  95% CI [+0.0037, +0.0282]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0093  95% CI [-0.0032, +0.0206]  (n.s.)
- vs mean: Δ=+0.0112  95% CI [-0.0014, +0.0219]  (n.s.)
- vs best_single: Δ=+0.0346  95% CI [+0.0178, +0.0538]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
