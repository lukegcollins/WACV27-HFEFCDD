# Winner-ROUTING reconciliation (LOFO)

- videos: **43452** | experts (4): vjepa, dinov3, fsfm, freq
- **realized winner-accuracy of the BEST predictor: q = 0.8310** (high ⇒ the winner IS predictable)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9274 | 0.9063 |
| mean | 0.9453 | 0.9318 |
| **invb** | 0.9479 | 0.9331 |
| gate_soft | 0.9447 | 0.9264 |
| **routed_hard** | 0.9400 | 0.9176 |

routed_hard − ref (macro AUC, paired family bootstrap):
- vs invb: Δ=-0.0079 95% CI [-0.0114,-0.0040] (significant)
- vs mean: Δ=-0.0053 95% CI [-0.0098,-0.0004] (significant)
- vs best_single: Δ=+0.0126 95% CI [-0.0010,+0.0294] (n.s.)

routed_hard − ref (micro AUC, paired family bootstrap):
- vs invb: Δ=-0.0155 95% CI [-0.0199,-0.0086] (significant)
- vs mean: Δ=-0.0142 95% CI [-0.0198,-0.0054] (significant)
- vs best_single: Δ=+0.0112 95% CI [-0.0038,+0.0265] (n.s.)

**Verdict: ROUTED-HARD does NOT beat invb despite high q -- routing fails by the corner theorem, not winner-unpredictability**
