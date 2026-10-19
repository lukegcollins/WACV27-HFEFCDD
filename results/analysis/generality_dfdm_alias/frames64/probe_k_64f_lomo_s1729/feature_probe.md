# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9394 | 0.9156 |
| mean | 0.9518 | 0.9372 |
| stack | 0.9551 | 0.9390 |
| **invb** | 0.9550 | 0.9391 |
| gate | 0.9556 | 0.9365 |
| **probe** | 0.9793 | 0.9700 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0243  95% CI [+0.0151, +0.0339]  (significant)
- vs mean: Δ=+0.0275  95% CI [+0.0177, +0.0377]  (significant)
- vs best_single: Δ=+0.0399  95% CI [+0.0275, +0.0522]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0309  95% CI [+0.0201, +0.0431]  (significant)
- vs mean: Δ=+0.0328  95% CI [+0.0229, +0.0443]  (significant)
- vs best_single: Δ=+0.0544  95% CI [+0.0375, +0.0699]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
