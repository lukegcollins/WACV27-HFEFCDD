# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9289 | 0.9018 |
| mean | 0.9518 | 0.9354 |
| stack | 0.9516 | 0.9340 |
| **invb** | 0.9517 | 0.9352 |
| gate | 0.9534 | 0.9344 |
| **probe** | 0.9760 | 0.9681 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0244  95% CI [+0.0155, +0.0338]  (significant)
- vs mean: Δ=+0.0243  95% CI [+0.0156, +0.0335]  (significant)
- vs best_single: Δ=+0.0471  95% CI [+0.0339, +0.0607]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0328  95% CI [+0.0188, +0.0491]  (significant)
- vs mean: Δ=+0.0327  95% CI [+0.0187, +0.0489]  (significant)
- vs best_single: Δ=+0.0663  95% CI [+0.0460, +0.0855]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
