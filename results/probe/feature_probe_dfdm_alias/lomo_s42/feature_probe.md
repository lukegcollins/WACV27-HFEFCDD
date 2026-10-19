# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9288 | 0.8977 |
| mean | 0.9505 | 0.9364 |
| stack | 0.9530 | 0.9367 |
| **invb** | 0.9525 | 0.9374 |
| gate | 0.9556 | 0.9340 |
| **probe** | 0.9799 | 0.9715 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0275  95% CI [+0.0177, +0.0390]  (significant)
- vs mean: Δ=+0.0295  95% CI [+0.0189, +0.0419]  (significant)
- vs best_single: Δ=+0.0512  95% CI [+0.0363, +0.0669]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0342  95% CI [+0.0199, +0.0535]  (significant)
- vs mean: Δ=+0.0351  95% CI [+0.0217, +0.0541]  (significant)
- vs best_single: Δ=+0.0739  95% CI [+0.0491, +0.0974]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
