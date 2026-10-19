# Tier-1 -- soft-vs-hard oracle theorem (real join)

43452 videos. Routing constrained to the convex hull of expert scores.


## K=2 (vjepa+dinov3)

- **corner (hard) oracle macro-AUC = 0.9874**
- soft==hard under AUC -- GUARANTEE is the proof (AUC coordinate-wise monotonicity). Numeric corroboration: a coordinate-ascent **supremum search** reaches 0.9881 == corner 0.9881 on a 4198-video subsample (gap +0.000pp) → **VERIFIED=True**. (Random-Dirichlet best 0.9484 is only a weak sanity check -- random mixes are far from optimal, NOT proof.)
- realized soft gate: macro-AUC 0.9548, winner-accuracy **q=0.693**; ceiling curve at that q ≈ 0.9539 (vs hard oracle 0.9874)
- **gate_soft vs mean_fusion under AUC:** 0.9548 vs 0.9541 → Δ +0.08pp [-0.06,+0.22] **n.s.** (≈ tie under AUC)
- but under PROPER scoring the gate wins: Brier 0.0945 vs 0.0987; log-loss 0.3070 vs 0.3226
- winner curve floor = random-route anchor q=1/K=0.5

| q (winner acc) | routed macro-AUC |
|---|---|
| 0.50 | 0.9257 |
| 0.55 | 0.9335 |
| 0.60 | 0.9409 |
| 0.65 | 0.9481 |
| 0.70 | 0.9548 |
| 0.75 | 0.9610 |
| 0.80 | 0.9671 |
| 0.85 | 0.9728 |
| 0.90 | 0.9781 |
| 0.95 | 0.9828 |
| 1.00 | 0.9874 |

## K=4 (vjepa+dinov3+fsfm+freq)

- **corner (hard) oracle macro-AUC = 0.9997**
- soft==hard under AUC -- GUARANTEE is the proof (AUC coordinate-wise monotonicity). Numeric corroboration: a coordinate-ascent **supremum search** reaches 0.9998 == corner 0.9998 on a 4198-video subsample (gap +0.000pp) → **VERIFIED=True**. (Random-Dirichlet best 0.9290 is only a weak sanity check -- random mixes are far from optimal, NOT proof.)
- realized soft gate: macro-AUC 0.9617, winner-accuracy **q=0.517**; ceiling curve at that q ≈ 0.9327 (vs hard oracle 0.9997)
- **gate_soft vs mean_fusion under AUC:** 0.9617 vs 0.9565 → Δ +0.53pp [+0.23,+0.79] **significant** (≈ tie under AUC)
- but under PROPER scoring the gate wins: Brier 0.0898 vs 0.1112; log-loss 0.2912 vs 0.3724
- winner curve floor = random-route anchor q=1/K=0.25

| q (winner acc) | routed macro-AUC |
|---|---|
| 0.25 | 0.8618 |
| 0.50 | 0.9291 |
| 0.55 | 0.9401 |
| 0.60 | 0.9499 |
| 0.65 | 0.9593 |
| 0.70 | 0.9675 |
| 0.75 | 0.9750 |
| 0.80 | 0.9817 |
| 0.85 | 0.9876 |
| 0.90 | 0.9925 |
| 0.95 | 0.9965 |
| 1.00 | 0.9997 |