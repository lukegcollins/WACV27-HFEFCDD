# Operating-point & combiner analysis -- seeds [42, 137, 1729] (FSFM frozen)

Group-macro over manipulation families. Rank metrics (AUC/pAUC/TPR) are recalibration-invariant. mean±std across seeds.


## crossfit  (best single = dinov3, n_seeds=3)

| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| macro AUC | 0.9297±0.0022 | 0.9476±0.0010 | 0.9508±0.0009 | 0.9502±0.0009 | 0.9512±0.0003 |
| pAUC@5% | 0.8141±0.0044 | 0.8427±0.0026 | 0.8540±0.0012 | 0.8514±0.0010 | 0.8583±0.0033 |
| TPR@FPR=1% | 0.5697±0.0149 | 0.6230±0.0105 | 0.6633±0.0041 | 0.6522±0.0033 | 0.6636±0.0099 |

_seeds won (AUC): stack>mean 3/3, gate>mean 3/3, mean>best 3/3, stack>best 3/3_
_seeds won -- stack>mean: pAUC 3/3, TPR 3/3; gate>mean: pAUC 3/3, TPR 3/3_

_calibration (mean±std):_
- mean-fusion raw: Brier 0.1113±0.0003, ECE 0.1292±0.0026
- mean-fusion +isotonic: Brier 0.0918±0.0005, ECE 0.0031±0.0004
- mean-fusion +temperature: Brier 0.0934±0.0006
- gate: Brier 0.0897±0.0004, ECE 0.0272±0.0010
- recalibrated Brier (deployed recipe: calibrate in-fold, combine, recalibrate) -- best_single 0.1083±0.0006, mean 0.0918±0.0005, stack 0.0902±0.0008, invb 0.0908±0.0007, gate 0.0883±0.0007

_video-weighted (micro) rank -- pooled over all videos (companion to the family-macro above):_
| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| micro AUC | 0.9182±0.0007 | 0.9416±0.0008 | 0.9433±0.0009 | 0.9428±0.0008 | 0.9449±0.0003 |
| micro pAUC@5% | 0.7637±0.0168 | 0.8239±0.0025 | 0.8273±0.0024 | 0.8273±0.0025 | 0.8401±0.0007 |
| micro TPR@FPR=1% | 0.4164±0.0709 | 0.5852±0.0084 | 0.5965±0.0038 | 0.5950±0.0072 | 0.6214±0.0046 |

_AURC (selective risk, lower=better): mean 0.0359±0.0005, stack 0.0340±0.0006, invb 0.0344±0.0005, gate 0.0330±0.0002_
_paired macro-AUC Δ vs mean-fusion (2000-boot, family clusters, 95% CI):_
- stack−mean: +0.313pp [+0.072, +0.525] p=0.010 (significant)
- invb−mean: +0.260pp [+0.126, +0.396] p=0.000 (significant)
- gate−mean: +0.367pp [+0.072, +0.658] p=0.012 (significant)

## lodo  (best single = dinov3, n_seeds=3)

| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| macro AUC | 0.9275±0.0030 | 0.9445±0.0013 | 0.9482±0.0014 | 0.9475±0.0014 | 0.9461±0.0010 |
| pAUC@5% | 0.8095±0.0076 | 0.8365±0.0026 | 0.8493±0.0020 | 0.8461±0.0014 | 0.8506±0.0057 |
| TPR@FPR=1% | 0.5595±0.0274 | 0.6080±0.0119 | 0.6517±0.0063 | 0.6390±0.0043 | 0.6458±0.0165 |

_seeds won (AUC): stack>mean 3/3, gate>mean 3/3, mean>best 3/3, stack>best 3/3_
_seeds won -- stack>mean: pAUC 3/3, TPR 3/3; gate>mean: pAUC 3/3, TPR 3/3_

_calibration (mean±std):_
- mean-fusion raw: Brier 0.1170±0.0002, ECE 0.1254±0.0034
- mean-fusion +isotonic: Brier 0.0988±0.0007, ECE 0.0029±0.0005
- mean-fusion +temperature: Brier 0.0999±0.0008
- gate: Brier 0.1000±0.0008, ECE 0.0272±0.0009
- recalibrated Brier (deployed recipe: calibrate in-fold, combine, recalibrate) -- best_single 0.1111±0.0011, mean 0.0988±0.0007, stack 0.0959±0.0011, invb 0.0973±0.0009, gate 0.0985±0.0009

_video-weighted (micro) rank -- pooled over all videos (companion to the family-macro above):_
| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| micro AUC | 0.9078±0.0015 | 0.9327±0.0009 | 0.9350±0.0014 | 0.9343±0.0011 | 0.9296±0.0010 |
| micro pAUC@5% | 0.7370±0.0251 | 0.8005±0.0031 | 0.8081±0.0029 | 0.8061±0.0032 | 0.8051±0.0083 |
| micro TPR@FPR=1% | 0.3363±0.1301 | 0.5334±0.0093 | 0.5502±0.0085 | 0.5463±0.0106 | 0.5258±0.0484 |

_AURC (selective risk, lower=better): mean 0.0421±0.0006, stack 0.0410±0.0012, invb 0.0405±0.0007, gate 0.0437±0.0010_
_paired macro-AUC Δ vs mean-fusion (2000-boot, family clusters, 95% CI):_
- stack−mean: +0.364pp [+0.058, +0.635] p=0.023 (significant)
- invb−mean: +0.293pp [+0.160, +0.429] p=0.000 (significant)
- gate−mean: +0.137pp [-0.258, +0.576] p=0.508 (n.s.)

## lofo  (best single = dinov3, n_seeds=3)

| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| macro AUC | 0.9300±0.0026 | 0.9466±0.0011 | 0.9492±0.0013 | 0.9492±0.0012 | 0.9459±0.0010 |
| pAUC@5% | 0.8129±0.0069 | 0.8405±0.0027 | 0.8513±0.0017 | 0.8494±0.0010 | 0.8459±0.0053 |
| TPR@FPR=1% | 0.5674±0.0220 | 0.6211±0.0122 | 0.6565±0.0058 | 0.6484±0.0039 | 0.6313±0.0127 |

_seeds won (AUC): stack>mean 3/3, gate>mean 0/3, mean>best 3/3, stack>best 3/3_
_seeds won -- stack>mean: pAUC 3/3, TPR 3/3; gate>mean: pAUC 3/3, TPR 1/3_

_calibration (mean±std):_
- mean-fusion raw: Brier 0.1169±0.0002, ECE 0.1260±0.0034
- mean-fusion +isotonic: Brier 0.0986±0.0006, ECE 0.0030±0.0011
- mean-fusion +temperature: Brier 0.0999±0.0007
- gate: Brier 0.1016±0.0011, ECE 0.0305±0.0010
- recalibrated Brier (deployed recipe: calibrate in-fold, combine, recalibrate) -- best_single 0.1107±0.0010, mean 0.0986±0.0006, stack 0.0960±0.0012, invb 0.0971±0.0009, gate 0.1000±0.0012

_video-weighted (micro) rank -- pooled over all videos (companion to the family-macro above):_
| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| micro AUC | 0.9081±0.0017 | 0.9326±0.0008 | 0.9347±0.0014 | 0.9342±0.0010 | 0.9278±0.0012 |
| micro pAUC@5% | 0.7313±0.0284 | 0.7975±0.0035 | 0.8047±0.0033 | 0.8033±0.0035 | 0.7973±0.0071 |
| micro TPR@FPR=1% | 0.3311±0.1242 | 0.5171±0.0081 | 0.5406±0.0071 | 0.5383±0.0062 | 0.5111±0.0385 |

_AURC (selective risk, lower=better): mean 0.0424±0.0005, stack 0.0413±0.0012, invb 0.0408±0.0007, gate 0.0456±0.0012_
_paired macro-AUC Δ vs mean-fusion (2000-boot, family clusters, 95% CI):_
- stack−mean: +0.260pp [-0.044, +0.503] p=0.082 (n.s.)
- invb−mean: +0.266pp [+0.116, +0.415] p=0.000 (significant)
- gate−mean: -0.091pp [-0.374, +0.174] p=0.531 (n.s.)