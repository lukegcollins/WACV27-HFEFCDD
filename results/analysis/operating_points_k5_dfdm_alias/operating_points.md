# Operating-point & combiner analysis -- seeds [42, 137, 1729] (FSFM frozen)

Group-macro over manipulation families. Rank metrics (AUC/pAUC/TPR) are recalibration-invariant. mean±std across seeds.


## lofo  (best single = dinov3, n_seeds=3)

| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| macro AUC | 0.9300±0.0026 | 0.9472±0.0010 | 0.9488±0.0012 | 0.9491±0.0010 | 0.9432±0.0009 |
| pAUC@5% | 0.8129±0.0069 | 0.8512±0.0036 | 0.8514±0.0012 | 0.8566±0.0026 | 0.8393±0.0059 |
| TPR@FPR=1% | 0.5674±0.0220 | 0.6460±0.0134 | 0.6541±0.0074 | 0.6633±0.0073 | 0.6210±0.0130 |

_seeds won (AUC): stack>mean 3/3, gate>mean 0/3, mean>best 3/3, stack>best 3/3_
_seeds won -- stack>mean: pAUC 2/3, TPR 3/3; gate>mean: pAUC 0/3, TPR 0/3_

_calibration (mean±std):_
- mean-fusion raw: Brier 0.1194±0.0015, ECE 0.1222±0.0012
- mean-fusion +isotonic: Brier 0.1021±0.0015, ECE 0.0036±0.0011
- mean-fusion +temperature: Brier 0.1031±0.0013
- gate: Brier 0.1063±0.0014, ECE 0.0352±0.0011
- recalibrated Brier (deployed recipe: calibrate in-fold, combine, recalibrate) -- best_single 0.1107±0.0010, mean 0.1021±0.0015, stack 0.0976±0.0014, invb 0.1003±0.0013, gate 0.1046±0.0016

_video-weighted (micro) rank -- pooled over all videos (companion to the family-macro above):_
| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| micro AUC | 0.9081±0.0017 | 0.9287±0.0019 | 0.9328±0.0015 | 0.9306±0.0014 | 0.9214±0.0018 |
| micro pAUC@5% | 0.7313±0.0284 | 0.7932±0.0083 | 0.7998±0.0043 | 0.7979±0.0072 | 0.7721±0.0088 |
| micro TPR@FPR=1% | 0.3311±0.1242 | 0.5132±0.0195 | 0.5318±0.0079 | 0.5274±0.0169 | 0.4540±0.0297 |

_AURC (selective risk, lower=better): mean 0.0447±0.0014, stack 0.0426±0.0011, invb 0.0430±0.0011, gate 0.0506±0.0017_
_paired macro-AUC Δ vs mean-fusion (500-boot, family clusters, 95% CI):_
- stack−mean: +0.168pp [-0.195, +0.493] p=0.352 (n.s.)
- invb−mean: +0.198pp [+0.063, +0.326] p=0.004 (significant)
- gate−mean: -0.412pp [-0.767, -0.030] p=0.036 (significant)

## crossfit  (best single = dinov3, n_seeds=3)

| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| macro AUC | 0.9297±0.0022 | 0.9482±0.0009 | 0.9510±0.0007 | 0.9502±0.0008 | 0.9524±0.0002 |
| pAUC@5% | 0.8141±0.0044 | 0.8533±0.0035 | 0.8554±0.0017 | 0.8587±0.0026 | 0.8610±0.0046 |
| TPR@FPR=1% | 0.5697±0.0149 | 0.6527±0.0123 | 0.6637±0.0070 | 0.6699±0.0078 | 0.6658±0.0150 |

_seeds won (AUC): stack>mean 3/3, gate>mean 3/3, mean>best 3/3, stack>best 3/3_
_seeds won -- stack>mean: pAUC 2/3, TPR 3/3; gate>mean: pAUC 3/3, TPR 2/3_

_calibration (mean±std):_
- mean-fusion raw: Brier 0.1131±0.0011, ECE 0.1282±0.0013
- mean-fusion +isotonic: Brier 0.0938±0.0008, ECE 0.0031±0.0003
- mean-fusion +temperature: Brier 0.0951±0.0006
- gate: Brier 0.0888±0.0005, ECE 0.0261±0.0007
- recalibrated Brier (deployed recipe: calibrate in-fold, combine, recalibrate) -- best_single 0.1083±0.0006, mean 0.0938±0.0008, stack 0.0901±0.0008, invb 0.0925±0.0006, gate 0.0876±0.0006

_video-weighted (micro) rank -- pooled over all videos (companion to the family-macro above):_
| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| micro AUC | 0.9182±0.0007 | 0.9397±0.0007 | 0.9434±0.0007 | 0.9411±0.0004 | 0.9460±0.0002 |
| micro pAUC@5% | 0.7637±0.0168 | 0.8222±0.0071 | 0.8284±0.0026 | 0.8253±0.0060 | 0.8428±0.0013 |
| micro TPR@FPR=1% | 0.4164±0.0709 | 0.5824±0.0186 | 0.6000±0.0074 | 0.5899±0.0179 | 0.6272±0.0060 |

_AURC (selective risk, lower=better): mean 0.0369±0.0007, stack 0.0339±0.0004, invb 0.0354±0.0005, gate 0.0323±0.0003_
_paired macro-AUC Δ vs mean-fusion (500-boot, family clusters, 95% CI):_
- stack−mean: +0.287pp [-0.048, +0.629] p=0.108 (n.s.)
- invb−mean: +0.205pp [+0.074, +0.330] p=0.000 (significant)
- gate−mean: +0.441pp [-0.056, +0.981] p=0.092 (n.s.)