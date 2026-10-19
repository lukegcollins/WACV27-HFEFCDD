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
| **probe** | 0.9549 | 0.9486 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0070  95% CI [-0.0080, +0.0179]  (n.s.)
- vs mean: Δ=+0.0097  95% CI [-0.0069, +0.0218]  (n.s.)
- vs best_single: Δ=+0.0276  95% CI [+0.0140, +0.0437]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0155  95% CI [+0.0044, +0.0232]  (significant)
- vs mean: Δ=+0.0168  95% CI [+0.0047, +0.0250]  (significant)
- vs best_single: Δ=+0.0422  95% CI [+0.0202, +0.0609]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
