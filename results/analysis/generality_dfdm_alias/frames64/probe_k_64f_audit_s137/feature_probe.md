# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 2560
- experts: dinov3, vjepa, freq  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9383 | 0.9113 |
| mean | 0.9516 | 0.9335 |
| stack | 0.9543 | 0.9365 |
| **invb** | 0.9541 | 0.9362 |
| gate | 0.9507 | 0.9306 |
| **probe** | 0.9482 | 0.9448 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=-0.0059  95% CI [-0.0232, +0.0052]  (n.s.)
- vs mean: Δ=-0.0034  95% CI [-0.0210, +0.0084]  (n.s.)
- vs best_single: Δ=+0.0099  95% CI [-0.0099, +0.0263]  (n.s.)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0086  95% CI [-0.0047, +0.0195]  (n.s.)
- vs mean: Δ=+0.0113  95% CI [-0.0024, +0.0220]  (n.s.)
- vs best_single: Δ=+0.0335  95% CI [+0.0153, +0.0514]  (significant)

**Verdict: PROBE TIES invb (ceiling is the experts, not the combiner)**
