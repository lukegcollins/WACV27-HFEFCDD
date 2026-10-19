# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9301 | 0.9080 |
| mean | 0.9454 | 0.9329 |
| stack | 0.9492 | 0.9355 |
| **invb** | 0.9486 | 0.9345 |
| gate | 0.9472 | 0.9306 |
| **probe** | 0.9588 | 0.9477 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0102  95% CI [+0.0017, +0.0181]  (significant)
- vs mean: Δ=+0.0134  95% CI [+0.0041, +0.0220]  (significant)
- vs best_single: Δ=+0.0287  95% CI [+0.0160, +0.0440]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0132  95% CI [+0.0002, +0.0241]  (significant)
- vs mean: Δ=+0.0148  95% CI [+0.0014, +0.0260]  (significant)
- vs best_single: Δ=+0.0397  95% CI [+0.0220, +0.0578]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
