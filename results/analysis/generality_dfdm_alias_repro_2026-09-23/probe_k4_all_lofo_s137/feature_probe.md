# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9302 | 0.9098 |
| mean | 0.9472 | 0.9333 |
| stack | 0.9497 | 0.9359 |
| **invb** | 0.9495 | 0.9351 |
| gate | 0.9456 | 0.9285 |
| **probe** | 0.9498 | 0.9444 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0003  95% CI [-0.0201, +0.0134]  (n.s.)
- vs mean: Δ=+0.0027  95% CI [-0.0188, +0.0166]  (n.s.)
- vs best_single: Δ=+0.0196  95% CI [+0.0060, +0.0347]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0093  95% CI [-0.0058, +0.0212]  (n.s.)
- vs mean: Δ=+0.0112  95% CI [-0.0049, +0.0226]  (n.s.)
- vs best_single: Δ=+0.0346  95% CI [+0.0155, +0.0528]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
