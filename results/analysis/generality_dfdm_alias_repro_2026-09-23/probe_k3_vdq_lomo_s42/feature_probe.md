# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9288 | 0.8977 |
| mean | 0.9467 | 0.9318 |
| stack | 0.9493 | 0.9326 |
| **invb** | 0.9492 | 0.9331 |
| gate | 0.9502 | 0.9295 |
| **probe** | 0.9754 | 0.9683 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0262  95% CI [+0.0161, +0.0370]  (significant)
- vs mean: Δ=+0.0287  95% CI [+0.0177, +0.0404]  (significant)
- vs best_single: Δ=+0.0466  95% CI [+0.0329, +0.0611]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0352  95% CI [+0.0217, +0.0510]  (significant)
- vs mean: Δ=+0.0365  95% CI [+0.0237, +0.0518]  (significant)
- vs best_single: Δ=+0.0707  95% CI [+0.0483, +0.0920]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
