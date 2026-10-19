# Leakage-reversal table -- seeds [42, 137, 1729] (corrected dataset·task·video_id join)

**Adaptive gains are family-leakage: the per-video gate's edge over mean-fusion erodes and reverses as the held-out unit goes dataset → family; inverse-Brier (non-adaptive) holds.**

| protocol | gate−mean macro AUC | gate−mean pAUC@5% | gate−mean TPR@1% | gate>mean (seeds) | invb−mean macro AUC |
|---|---|---|---|---|---|
| crossfit (in-dist.) | +0.36pp [+0.07,+0.66] * | +1.56pp | +4.06pp | 3/3 | +0.26pp [+0.13,+0.40] * |
| LODO (leaky) | +0.16pp [-0.26,+0.58] | +1.41pp | +3.78pp | 3/3 | +0.29pp [+0.16,+0.43] * |
| LOFO (honest) | -0.07pp [-0.37,+0.17] | +0.54pp | +1.02pp | 0/3 | +0.27pp [+0.12,+0.41] * |

_CI = 95% paired cluster bootstrap (resample families); * = excludes 0._

| protocol | best single | mean | invb | gate |
|---|---|---|---|---|
| crossfit (in-dist.) | 0.9297 | 0.9476 | 0.9502 | 0.9512 |
| LODO (leaky) | 0.9275 | 0.9445 | 0.9475 | 0.9461 |
| LOFO (honest) | 0.9300 | 0.9466 | 0.9492 | 0.9459 |

**Reversal:** gate−mean macro AUC = +0.36pp (crossfit) → **-0.07pp under LOFO** -- **sign-reversing** (the in-distribution gain was family leakage).
