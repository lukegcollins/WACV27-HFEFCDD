# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9326 | 0.9080 |
| mean | 0.9422 | 0.9281 |
| stack | 0.9461 | 0.9312 |
| **invb** | 0.9463 | 0.9303 |
| gate | 0.9445 | 0.9258 |
| **probe** | 0.9474 | 0.9425 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0011  95% CI [-0.0211, +0.0153]  (n.s.)
- vs mean: Δ=+0.0052  95% CI [-0.0188, +0.0209]  (n.s.)
- vs best_single: Δ=+0.0149  95% CI [+0.0004, +0.0296]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0121  95% CI [-0.0054, +0.0217]  (n.s.)
- vs mean: Δ=+0.0144  95% CI [-0.0050, +0.0251]  (n.s.)
- vs best_single: Δ=+0.0344  95% CI [+0.0142, +0.0501]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
