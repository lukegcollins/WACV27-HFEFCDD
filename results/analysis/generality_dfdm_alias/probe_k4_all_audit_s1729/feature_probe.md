# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9319 | 0.9080 |
| mean | 0.9512 | 0.9327 |
| stack | 0.9541 | 0.9352 |
| **invb** | 0.9535 | 0.9343 |
| gate | 0.9512 | 0.9285 |
| **probe** | 0.9475 | 0.9437 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0060  95% CI [-0.0233, +0.0065]  (n.s.)
- vs mean: Δ=-0.0037  95% CI [-0.0213, +0.0092]  (n.s.)
- vs best_single: Δ=+0.0155  95% CI [+0.0017, +0.0287]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0094  95% CI [-0.0040, +0.0203]  (n.s.)
- vs mean: Δ=+0.0110  95% CI [-0.0029, +0.0217]  (n.s.)
- vs best_single: Δ=+0.0357  95% CI [+0.0196, +0.0532]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
