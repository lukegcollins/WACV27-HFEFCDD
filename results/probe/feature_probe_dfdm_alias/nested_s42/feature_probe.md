# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9274 | 0.9063 |
| mean | 0.9453 | 0.9318 |
| stack | 0.9477 | 0.9331 |
| **invb** | 0.9479 | 0.9331 |
| gate | 0.9446 | 0.9266 |
| **probe** | 0.9563 | 0.9493 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0083  95% CI [-0.0050, +0.0185]  (n.s.)
- vs mean: Δ=+0.0110  95% CI [-0.0036, +0.0222]  (n.s.)
- vs best_single: Δ=+0.0289  95% CI [+0.0146, +0.0450]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0162  95% CI [+0.0061, +0.0223]  (significant)
- vs mean: Δ=+0.0175  95% CI [+0.0068, +0.0241]  (significant)
- vs best_single: Δ=+0.0429  95% CI [+0.0204, +0.0626]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
