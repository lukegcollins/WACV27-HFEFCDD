# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9274 | 0.9063 |
| mean | 0.9393 | 0.9269 |
| stack | 0.9434 | 0.9288 |
| **invb** | 0.9434 | 0.9286 |
| gate | 0.9411 | 0.9230 |
| **probe** | 0.9501 | 0.9475 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0067  95% CI [-0.0101, +0.0187]  (n.s.)
- vs mean: Δ=+0.0108  95% CI [-0.0074, +0.0246]  (n.s.)
- vs best_single: Δ=+0.0228  95% CI [+0.0117, +0.0364]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0189  95% CI [+0.0060, +0.0270]  (significant)
- vs mean: Δ=+0.0206  95% CI [+0.0068, +0.0297]  (significant)
- vs best_single: Δ=+0.0412  95% CI [+0.0196, +0.0578]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
