# Feature-fusion linear-probe gate (LOFO)

- videos joined: **43452**  | families: 12  | concat feature dim: 3584
- experts: dinov3, vjepa, freq, fsfm  (best single: **dinov3**)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9228 | 0.9113 |
| mean | 0.9457 | 0.9378 |
| stack | 0.9475 | 0.9388 |
| **invb** | 0.9476 | 0.9389 |
| gate | 0.9440 | 0.9352 |
| **probe** | 0.9704 | 0.9709 |

Paired cluster-bootstrap (resample families), probe − reference -- **macro AUC**:
- vs invb: Δ=+0.0228  95% CI [+0.0134, +0.0334]  (significant)
- vs mean: Δ=+0.0247  95% CI [+0.0150, +0.0353]  (significant)
- vs best_single: Δ=+0.0476  95% CI [+0.0266, +0.0722]  (significant)

Paired cluster-bootstrap (resample families), probe − reference -- **micro AUC** (pooled):
- vs invb: Δ=+0.0320  95% CI [+0.0162, +0.0462]  (significant)
- vs mean: Δ=+0.0330  95% CI [+0.0182, +0.0473]  (significant)
- vs best_single: Δ=+0.0596  95% CI [+0.0324, +0.0837]  (significant)

**Verdict: PROBE BEATS invb (build the fuser)**
