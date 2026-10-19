# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9326 | 0.9080 |
| mean | 0.9473 | 0.9327 |
| stack | 0.9502 | 0.9352 |
| **invb** | 0.9503 | 0.9343 |
| gate | 0.9470 | 0.9285 |
| **probe** | 0.9513 | 0.9427 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0010  95% CI [-0.0197, +0.0149]  (n.s.)
- vs mean: Δ=+0.0040  95% CI [-0.0178, +0.0186]  (n.s.)
- vs best_single: Δ=+0.0188  95% CI [+0.0049, +0.0331]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0084  95% CI [-0.0078, +0.0179]  (n.s.)
- vs mean: Δ=+0.0100  95% CI [-0.0076, +0.0202]  (n.s.)
- vs best_single: Δ=+0.0347  95% CI [+0.0140, +0.0502]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
