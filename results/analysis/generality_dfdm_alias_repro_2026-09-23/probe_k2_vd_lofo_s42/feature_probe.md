# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 2048
- experts: dinov3, vjepa  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9274 | 0.9063 |
| mean | 0.9458 | 0.9281 |
| stack | 0.9456 | 0.9264 |
| **invb** | 0.9457 | 0.9278 |
| gate | 0.9458 | 0.9265 |
| **probe** | 0.9511 | 0.9470 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0054  95% CI [-0.0067, +0.0147]  (n.s.)
- vs mean: Δ=+0.0053  95% CI [-0.0067, +0.0147]  (n.s.)
- vs best_single: Δ=+0.0237  95% CI [+0.0128, +0.0366]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0192  95% CI [+0.0078, +0.0259]  (significant)
- vs mean: Δ=+0.0190  95% CI [+0.0079, +0.0260]  (significant)
- vs best_single: Δ=+0.0407  95% CI [+0.0206, +0.0563]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
