# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 33  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **vjepa**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9289 | 0.9018 |
| mean | 0.9517 | 0.9378 |
| stack | 0.9544 | 0.9388 |
| **invb** | 0.9536 | 0.9389 |
| gate | 0.9558 | 0.9352 |
| **probe** | 0.9798 | 0.9709 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0262  95% CI [+0.0169, +0.0370]  (significant)
- vs mean: Δ=+0.0281  95% CI [+0.0181, +0.0397]  (significant)
- vs best_single: Δ=+0.0508  95% CI [+0.0365, +0.0655]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0320  95% CI [+0.0182, +0.0508]  (significant)
- vs mean: Δ=+0.0330  95% CI [+0.0200, +0.0514]  (significant)
- vs best_single: Δ=+0.0691  95% CI [+0.0479, +0.0896]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
