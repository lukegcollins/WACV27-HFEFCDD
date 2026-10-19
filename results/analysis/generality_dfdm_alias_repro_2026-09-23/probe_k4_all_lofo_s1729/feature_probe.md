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
| **probe** | 0.9514 | 0.9437 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0011  95% CI [-0.0196, +0.0147]  (n.s.)
- vs mean: Δ=+0.0041  95% CI [-0.0177, +0.0186]  (n.s.)
- vs best_single: Δ=+0.0189  95% CI [+0.0056, +0.0328]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0094  95% CI [-0.0070, +0.0200]  (n.s.)
- vs mean: Δ=+0.0110  95% CI [-0.0064, +0.0219]  (n.s.)
- vs best_single: Δ=+0.0357  95% CI [+0.0164, +0.0515]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
