# Cross-seed routing summary -- seeds [42, 137, 1729] (FSFM frozen @ s42; 2000-boot cluster CI per seed)

Videos/seed: {42: 43452, 137: 43452, 1729: 43452}. Mean ± std (sample, ddof=1) across 3 seeds. K: 2=vjepa+dinov3, 3=+fsfm, 4=+freq.


## crossfit

| metric | K=2 | K=3 | K=4 |
|---|---|---|---|
| gate_soft macro-AUC | 0.9569 ± 0.0018 | 0.9618 ± 0.0007 | 0.9625 ± 0.0006 |
| mean_fusion macro-AUC | 0.9555 ± 0.0013 | 0.9588 ± 0.0009 | 0.9573 ± 0.0007 |
| Δ gate−mf (pp) | +0.135 ± 0.055 | +0.298 ± 0.041 | +0.519 ± 0.036 |
| gate_soft Brier | 0.0930 ± 0.0014 | 0.0899 ± 0.0004 | 0.0897 ± 0.0004 |
| mean_fusion Brier | 0.0976 ± 0.0011 | 0.0988 ± 0.0005 | 0.1113 ± 0.0003 |
| Brier reduction (%) | +4.69 ± 0.42 | +9.05 ± 0.33 | +19.42 ± 0.58 |
| gate_soft log-loss | 0.3024 ± 0.0043 | 0.2915 ± 0.0007 | 0.2910 ± 0.0007 |
| mean_fusion log-loss | 0.3192 ± 0.0032 | 0.3249 ± 0.0015 | 0.3733 ± 0.0013 |
| oracle headroom (pp) | +4.92 ± 0.25 | +5.86 ± 0.35 | +6.05 ± 0.33 |
| all-experts-wrong rate | 0.1098 ± 0.0267 | 0.0914 ± 0.0204 | 0.0410 ± 0.0086 |
| BlindSpotGain (Δall-wrong) | -- | +0.0184 ± 0.0063 | +0.0503 ± 0.0289 |
| gate>mf sig (seeds) | 2/3 | 3/3 | 3/3 |

## lodo

| metric | K=2 | K=3 | K=4 |
|---|---|---|---|
| gate_soft macro-AUC | 0.9565 ± 0.0020 | 0.9609 ± 0.0008 | 0.9600 ± 0.0009 |
| mean_fusion macro-AUC | 0.9553 ± 0.0014 | 0.9586 ± 0.0011 | 0.9568 ± 0.0008 |
| Δ gate−mf (pp) | +0.112 ± 0.058 | +0.229 ± 0.026 | +0.326 ± 0.010 |
| gate_soft Brier | 0.0995 ± 0.0019 | 0.0971 ± 0.0008 | 0.1000 ± 0.0008 |
| mean_fusion Brier | 0.1026 ± 0.0015 | 0.1035 ± 0.0008 | 0.1170 ± 0.0002 |
| Brier reduction (%) | +3.03 ± 0.47 | +6.18 ± 0.25 | +14.54 ± 0.76 |
| gate_soft log-loss | 0.3265 ± 0.0071 | 0.3191 ± 0.0037 | 0.3264 ± 0.0038 |
| mean_fusion log-loss | 0.3341 ± 0.0047 | 0.3377 ± 0.0021 | 0.3879 ± 0.0010 |
| oracle headroom (pp) | +4.92 ± 0.25 | +5.86 ± 0.35 | +6.05 ± 0.33 |
| all-experts-wrong rate | 0.1098 ± 0.0267 | 0.0914 ± 0.0204 | 0.0410 ± 0.0086 |
| BlindSpotGain (Δall-wrong) | -- | +0.0184 ± 0.0063 | +0.0503 ± 0.0289 |
| gate>mf sig (seeds) | 1/3 | 0/3 | 1/3 |