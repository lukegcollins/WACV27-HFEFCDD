# Operating-point & combiner analysis -- seeds [42, 137, 1729] (FSFM frozen)

Group-macro over manipulation families. Rank metrics (AUC/pAUC/TPR) are recalibration-invariant. mean±std across seeds.


## crossfit  (best single = dinov3, n_seeds=3)

| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| macro AUC | 0.9247±0.0026 | 0.9441±0.0011 | 0.9474±0.0011 | 0.9468±0.0010 | 0.9475±0.0005 |
| pAUC@5% | 0.7982±0.0084 | 0.8308±0.0022 | 0.8432±0.0015 | 0.8400±0.0013 | 0.8489±0.0040 |
| TPR@FPR=1% | 0.5276±0.0326 | 0.5923±0.0104 | 0.6385±0.0054 | 0.6238±0.0009 | 0.6415±0.0095 |

_seeds won (AUC): stack>mean 3/3, gate>mean 3/3, mean>best 3/3, stack>best 3/3_
_seeds won -- stack>mean: pAUC 3/3, TPR 3/3; gate>mean: pAUC 3/3, TPR 3/3_

_calibration (mean±std):_
- mean-fusion raw: Brier 0.1138±0.0004, ECE 0.1288±0.0026
- mean-fusion +isotonic: Brier 0.0945±0.0006, ECE 0.0028±0.0007
- mean-fusion +temperature: Brier 0.0962±0.0007
- gate: Brier 0.0931±0.0004, ECE 0.0277±0.0011
- recalibrated Brier (deployed recipe: calibrate in-fold, combine, recalibrate) -- best_single 0.1114±0.0008, mean 0.0945±0.0006, stack 0.0929±0.0008, invb 0.0935±0.0007, gate 0.0917±0.0005

_video-weighted (micro) rank -- pooled over all videos (companion to the family-macro above):_
| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| micro AUC | 0.9140±0.0011 | 0.9385±0.0009 | 0.9402±0.0010 | 0.9397±0.0009 | 0.9412±0.0004 |
| micro pAUC@5% | 0.7515±0.0181 | 0.8156±0.0021 | 0.8190±0.0022 | 0.8189±0.0022 | 0.8310±0.0015 |
| micro TPR@FPR=1% | 0.3842±0.0757 | 0.5648±0.0116 | 0.5777±0.0069 | 0.5765±0.0078 | 0.6010±0.0088 |

_AURC (selective risk, lower=better): mean 0.0381±0.0005, stack 0.0361±0.0007, invb 0.0366±0.0006, gate 0.0356±0.0004_
_paired macro-AUC Δ vs mean-fusion (2000-boot, family clusters, 95% CI):_
- stack−mean: +0.333pp [+0.095, +0.561] p=0.004 (significant)
- invb−mean: +0.269pp [+0.129, +0.410] p=0.000 (significant)
- gate−mean: +0.351pp [+0.035, +0.678] p=0.032 (significant)

## lodo  (best single = dinov3, n_seeds=3)

| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| macro AUC | 0.9225±0.0033 | 0.9406±0.0015 | 0.9445±0.0015 | 0.9437±0.0015 | 0.9418±0.0013 |
| pAUC@5% | 0.7951±0.0089 | 0.8239±0.0024 | 0.8375±0.0022 | 0.8338±0.0014 | 0.8372±0.0067 |
| TPR@FPR=1% | 0.5265±0.0318 | 0.5765±0.0117 | 0.6231±0.0052 | 0.6082±0.0037 | 0.6178±0.0189 |

_seeds won (AUC): stack>mean 3/3, gate>mean 3/3, mean>best 3/3, stack>best 3/3_
_seeds won -- stack>mean: pAUC 3/3, TPR 3/3; gate>mean: pAUC 3/3, TPR 3/3_

_calibration (mean±std):_
- mean-fusion raw: Brier 0.1200±0.0003, ECE 0.1248±0.0037
- mean-fusion +isotonic: Brier 0.1020±0.0008, ECE 0.0032±0.0004
- mean-fusion +temperature: Brier 0.1033±0.0008
- gate: Brier 0.1039±0.0011, ECE 0.0298±0.0004
- recalibrated Brier (deployed recipe: calibrate in-fold, combine, recalibrate) -- best_single 0.1145±0.0011, mean 0.1020±0.0008, stack 0.0991±0.0011, invb 0.1005±0.0009, gate 0.1024±0.0011

_video-weighted (micro) rank -- pooled over all videos (companion to the family-macro above):_
| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| micro AUC | 0.9029±0.0019 | 0.9285±0.0009 | 0.9312±0.0015 | 0.9302±0.0011 | 0.9249±0.0014 |
| micro pAUC@5% | 0.7230±0.0267 | 0.7899±0.0027 | 0.7982±0.0029 | 0.7956±0.0029 | 0.7924±0.0093 |
| micro TPR@FPR=1% | 0.3120±0.1340 | 0.5085±0.0101 | 0.5297±0.0082 | 0.5222±0.0097 | 0.4909±0.0472 |

_AURC (selective risk, lower=better): mean 0.0451±0.0006, stack 0.0438±0.0013, invb 0.0434±0.0008, gate 0.0473±0.0013_
_paired macro-AUC Δ vs mean-fusion (2000-boot, family clusters, 95% CI):_
- stack−mean: +0.394pp [+0.077, +0.685] p=0.014 (significant)
- invb−mean: +0.307pp [+0.173, +0.445] p=0.000 (significant)
- gate−mean: +0.106pp [-0.298, +0.564] p=0.644 (n.s.)

## lofo  (best single = dinov3, n_seeds=3)

| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| macro AUC | 0.9253±0.0027 | 0.9430±0.0013 | 0.9457±0.0015 | 0.9457±0.0013 | 0.9418±0.0012 |
| pAUC@5% | 0.7993±0.0075 | 0.8286±0.0023 | 0.8399±0.0019 | 0.8377±0.0011 | 0.8342±0.0050 |
| TPR@FPR=1% | 0.5355±0.0251 | 0.5916±0.0117 | 0.6286±0.0047 | 0.6192±0.0031 | 0.6058±0.0143 |

_seeds won (AUC): stack>mean 3/3, gate>mean 0/3, mean>best 3/3, stack>best 3/3_
_seeds won -- stack>mean: pAUC 3/3, TPR 3/3; gate>mean: pAUC 3/3, TPR 3/3_

_calibration (mean±std):_
- mean-fusion raw: Brier 0.1200±0.0003, ECE 0.1253±0.0033
- mean-fusion +isotonic: Brier 0.1019±0.0006, ECE 0.0028±0.0004
- mean-fusion +temperature: Brier 0.1033±0.0007
- gate: Brier 0.1048±0.0013, ECE 0.0315±0.0002
- recalibrated Brier (deployed recipe: calibrate in-fold, combine, recalibrate) -- best_single 0.1140±0.0012, mean 0.1019±0.0006, stack 0.0991±0.0012, invb 0.1004±0.0009, gate 0.1032±0.0014

_video-weighted (micro) rank -- pooled over all videos (companion to the family-macro above):_
| metric | best_single | mean-fusion | logistic-stack | inv-Brier | gate |
|---|---|---|---|---|---|
| micro AUC | 0.9032±0.0022 | 0.9285±0.0008 | 0.9309±0.0015 | 0.9302±0.0011 | 0.9238±0.0015 |
| micro pAUC@5% | 0.7163±0.0304 | 0.7866±0.0031 | 0.7945±0.0033 | 0.7926±0.0033 | 0.7859±0.0087 |
| micro TPR@FPR=1% | 0.3044±0.1253 | 0.4928±0.0071 | 0.5201±0.0084 | 0.5124±0.0097 | 0.4702±0.0519 |

_AURC (selective risk, lower=better): mean 0.0454±0.0005, stack 0.0441±0.0013, invb 0.0437±0.0007, gate 0.0485±0.0015_
_paired macro-AUC Δ vs mean-fusion (2000-boot, family clusters, 95% CI):_
- stack−mean: +0.274pp [-0.019, +0.539] p=0.066 (n.s.)
- invb−mean: +0.275pp [+0.121, +0.430] p=0.000 (significant)
- gate−mean: -0.131pp [-0.433, +0.184] p=0.411 (n.s.)