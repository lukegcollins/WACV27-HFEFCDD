# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9241 | 0.9063 |
| mean | 0.9430 | 0.9317 |
| stack | 0.9466 | 0.9335 |
| **invb** | 0.9460 | 0.9331 |
| gate | 0.9450 | 0.9284 |
| **probe** | 0.9614 | 0.9520 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0155  95% CI [+0.0087, +0.0221]  (significant)
- vs mean: Δ=+0.0184  95% CI [+0.0108, +0.0259]  (significant)
- vs best_single: Δ=+0.0373  95% CI [+0.0179, +0.0603]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0189  95% CI [+0.0098, +0.0277]  (significant)
- vs mean: Δ=+0.0203  95% CI [+0.0113, +0.0297]  (significant)
- vs best_single: Δ=+0.0457  95% CI [+0.0240, +0.0665]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
