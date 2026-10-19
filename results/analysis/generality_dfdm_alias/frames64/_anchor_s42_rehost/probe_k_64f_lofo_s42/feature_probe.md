# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43448**  | families: 12  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9303 | 0.9080 |
| mean | 0.9438 | 0.9330 |
| stack | 0.9478 | 0.9344 |
| **invb** | 0.9478 | 0.9348 |
| gate | 0.9445 | 0.9271 |
| **probe** | 0.9557 | 0.9510 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0079  95% CI [-0.0076, +0.0195]  (n.s.)
- vs mean: Δ=+0.0119  95% CI [-0.0053, +0.0252]  (n.s.)
- vs best_single: Δ=+0.0254  95% CI [+0.0138, +0.0400]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0162  95% CI [+0.0046, +0.0251]  (significant)
- vs mean: Δ=+0.0180  95% CI [+0.0050, +0.0281]  (significant)
- vs best_single: Δ=+0.0429  95% CI [+0.0205, +0.0600]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
