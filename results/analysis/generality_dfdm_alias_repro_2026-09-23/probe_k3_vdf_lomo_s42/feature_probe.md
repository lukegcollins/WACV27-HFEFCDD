# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3072
- experts: dinov3, vjepa, fsfm  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9288 | 0.8977 |
| mean | 0.9524 | 0.9372 |
| stack | 0.9531 | 0.9361 |
| **invb** | 0.9527 | 0.9371 |
| gate | 0.9568 | 0.9359 |
| **probe** | 0.9798 | 0.9712 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0271  95% CI [+0.0172, +0.0385]  (significant)
- vs mean: Δ=+0.0274  95% CI [+0.0176, +0.0390]  (significant)
- vs best_single: Δ=+0.0510  95% CI [+0.0363, +0.0668]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0341  95% CI [+0.0188, +0.0527]  (significant)
- vs mean: Δ=+0.0341  95% CI [+0.0187, +0.0531]  (significant)
- vs best_single: Δ=+0.0736  95% CI [+0.0491, +0.0970]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
