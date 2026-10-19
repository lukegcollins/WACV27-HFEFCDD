# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9288 | 0.8977 |
| mean | 0.9505 | 0.9313 |
| stack | 0.9503 | 0.9296 |
| **invb** | 0.9504 | 0.9312 |
| gate | 0.9513 | 0.9309 |
| **probe** | 0.9754 | 0.9682 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0250  95% CI [+0.0147, +0.0361]  (significant)
- vs mean: Δ=+0.0249  95% CI [+0.0149, +0.0357]  (significant)
- vs best_single: Δ=+0.0467  95% CI [+0.0330, +0.0615]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0370  95% CI [+0.0214, +0.0532]  (significant)
- vs mean: Δ=+0.0369  95% CI [+0.0214, +0.0530]  (significant)
- vs best_single: Δ=+0.0705  95% CI [+0.0480, +0.0920]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
