# Leakage-reversal table -- seeds [42, 137, 1729] (corrected dataset·task·video_id join)

**Adaptive gains are family-leakage: the per-video gate's edge over mean-fusion erodes and reverses as the held-out unit goes dataset → family; inverse-Brier (non-adaptive) holds.**

| protocol | gate−mean macro AUC | gate−mean pAUC@5% | gate−mean TPR@1% | gate>mean (seeds) | invb−mean macro AUC |
|---|---|---|---|---|---|
| crossfit (in-dist.) | +0.34pp [+0.03,+0.68] * | +1.81pp | +4.92pp | 3/3 | +0.27pp [+0.13,+0.41] * |
| LODO (leaky) | +0.12pp [-0.30,+0.56] | +1.33pp | +4.14pp | 3/3 | +0.31pp [+0.17,+0.45] * |
| LOFO (honest) | -0.11pp [-0.43,+0.18] | +0.56pp | +1.42pp | 0/3 | +0.27pp [+0.12,+0.43] * |

_CI = 95% paired cluster bootstrap (resample families); * = excludes 0._

| protocol | best single | mean | invb | gate |
|---|---|---|---|---|
| crossfit (in-dist.) | 0.9247 | 0.9441 | 0.9468 | 0.9475 |
| LODO (leaky) | 0.9225 | 0.9406 | 0.9437 | 0.9418 |
| LOFO (honest) | 0.9253 | 0.9430 | 0.9457 | 0.9418 |

**Reversal:** gate−mean macro AUC = +0.34pp (crossfit) → **-0.11pp under LOFO** -- **sign-reversing** (the in-distribution gain was family leakage).
