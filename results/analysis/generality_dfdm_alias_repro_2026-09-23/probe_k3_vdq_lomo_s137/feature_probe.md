# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9289 | 0.9018 |
| mean | 0.9487 | 0.9343 |
| stack | 0.9513 | 0.9353 |
| **invb** | 0.9510 | 0.9357 |
| gate | 0.9522 | 0.9319 |
| **probe** | 0.9765 | 0.9680 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0255  95% CI [+0.0161, +0.0357]  (significant)
- vs mean: Δ=+0.0278  95% CI [+0.0175, +0.0384]  (significant)
- vs best_single: Δ=+0.0476  95% CI [+0.0341, +0.0613]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0323  95% CI [+0.0191, +0.0482]  (significant)
- vs mean: Δ=+0.0337  95% CI [+0.0211, +0.0489]  (significant)
- vs best_single: Δ=+0.0662  95% CI [+0.0460, +0.0856]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
