# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9296 | 0.9189 |
| mean | 0.9482 | 0.9421 |
| stack | 0.9511 | 0.9439 |
| **invb** | 0.9505 | 0.9434 |
| gate | 0.9518 | 0.9452 |
| **probe** | 0.9870 | 0.9905 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0365  95% CI [+0.0215, +0.0536]  (significant)
- vs mean: Δ=+0.0388  95% CI [+0.0233, +0.0563]  (significant)
- vs best_single: Δ=+0.0573  95% CI [+0.0333, +0.0850]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0472  95% CI [+0.0266, +0.0671]  (significant)
- vs mean: Δ=+0.0484  95% CI [+0.0281, +0.0689]  (significant)
- vs best_single: Δ=+0.0716  95% CI [+0.0412, +0.0987]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
