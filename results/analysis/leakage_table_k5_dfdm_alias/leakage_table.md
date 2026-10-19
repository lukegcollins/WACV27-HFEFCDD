# Leakage-reversal table -- seeds [42, 137, 1729] (corrected dataset·task·video_id join)

**Adaptive gains are family-leakage: the per-video gate's edge over mean-fusion erodes and reverses as the held-out unit goes dataset → family; inverse-Brier (non-adaptive) holds.**

| protocol | gate−mean macro AUC | gate−mean pAUC@5% | gate−mean TPR@1% | gate>mean (seeds) | invb−mean macro AUC |
|---|---|---|---|---|---|
| crossfit (in-dist.) | +0.42pp [-0.06,+0.98] | +0.78pp | +1.31pp | 3/3 | +0.20pp [+0.07,+0.33] * |
| LOFO (honest) | -0.40pp [-0.77,-0.03] * | -1.18pp | -2.50pp | 0/3 | +0.20pp [+0.06,+0.33] * |

_CI = 95% paired cluster bootstrap (resample families); * = excludes 0._

| protocol | best single | mean | invb | gate |
|---|---|---|---|---|
| crossfit (in-dist.) | 0.9297 | 0.9482 | 0.9502 | 0.9524 |
| LOFO (honest) | 0.9300 | 0.9472 | 0.9491 | 0.9432 |

**Reversal:** gate−mean macro AUC = +0.42pp (crossfit) → **-0.40pp under LOFO** -- **sign-reversing** (the in-distribution gain was family leakage).
