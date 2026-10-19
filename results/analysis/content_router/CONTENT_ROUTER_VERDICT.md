# Content-aware routing network (LOFO) -- WACV'27 R2, Reviewer Mb3k W1

Router INPUT = frozen X-CLIP per-video content embedding (L2-normed, dim 1024; a model NOT among the K=4 experts, frozen at s42 across router seeds like the FSFM expert); TARGET = per-video oracle winner; OUTPUT = soft weights over the K=4 in-fold-calibrated expert scores. Same joined videos, LOFO folds (DFDM aliased into CDF), family-macro AUC and paired family-cluster bootstrap as the paper's Table 1 machinery.

- experts: vjepa, dinov3, fsfm, freq (fsfm frozen at s42); gate features: publication/WACV2027_FuseDontRoute/04_results/routing_archive/wacv_retrain/scores/xclip--32XC_s42
- coverage (s42): 43452/43452 scored videos (100.00%) have a gate feature; ALL combiners are compared on this same covered set (paired)
- families (held-out units): 12
- reference: operating_points_dfdm_alias LOFO invb macro = 0.9492 (3-seed mean, full join); the invb column below is the same combiner restricted to the covered set

## Family-macro AUC (mean±std over seeds [42, 137, 1729])

| metric | best_single | mean | stack | **invb** | gate | logit_soft | logit_hard | **gbm_soft** | gbm_hard |
|---|---|---|---|---|---|---|---|---|---|
| macro AUC | 0.9300±0.0026 | 0.9466±0.0011 | 0.9492±0.0013 | 0.9492±0.0012 | 0.9459±0.0010 | 0.9496±0.0011 | 0.9276±0.0004 | 0.9505±0.0014 | 0.9276±0.0018 |
| micro AUC | 0.9081±0.0017 | 0.9326±0.0008 | 0.9347±0.0014 | 0.9342±0.0010 | 0.9278±0.0012 | 0.9337±0.0023 | 0.9060±0.0026 | 0.9329±0.0018 | 0.9069±0.0020 |
| Brier (raw OOF) | 0.1137±0.0008 | 0.1169±0.0002 | 0.0965±0.0012 | 0.1101±0.0005 | 0.1016±0.0011 | 0.1037±0.0014 | 0.1181±0.0021 | 0.1029±0.0013 | 0.1171±0.0017 |
| Brier (recal) | 0.1107±0.0010 | 0.0986±0.0006 | 0.0960±0.0012 | 0.0971±0.0009 | 0.1000±0.0012 | 0.0983±0.0018 | 0.1158±0.0019 | 0.0983±0.0015 | 0.1149±0.0016 |

## Winner-predictability q (out-of-family accuracy of the winner predictor)

| q | s42 | s137 | s1729 | mean±std |
|---|---|---|---|---|
| q_feature_logit | 0.4392 | 0.4155 | 0.4259 | 0.4269±0.0119 |
| q_feature_gbm | 0.4368 | 0.4220 | 0.4241 | 0.4276±0.0080 |
| q_score_gbm | 0.8197 | 0.8192 | 0.8195 | 0.8195±0.0003 |
| q_majority | 0.3900 | 0.4139 | 0.4074 | 0.4038±0.0123 |

## Paired family-cluster bootstrap (router − reference, macro AUC, per seed)

**seed 42**
- logit_soft: vs invb: +0.08pp [-0.22, +0.40] (n.s.); vs mean: +0.35pp [-0.10, +0.84] (n.s.); vs gate: +0.40pp [-0.05, +0.95] (n.s.)
- logit_hard: vs invb: -2.02pp [-2.98, -1.15] (sig); vs mean: -1.76pp [-2.86, -0.75] (sig); vs gate: -1.70pp [-2.63, -0.82] (sig)
- gbm_soft: vs invb: +0.15pp [-0.22, +0.52] (n.s.); vs mean: +0.42pp [-0.10, +0.94] (n.s.); vs gate: +0.47pp [+0.09, +0.99] (sig)
- gbm_hard: vs invb: -2.12pp [-3.22, -1.09] (sig); vs mean: -1.86pp [-3.08, -0.70] (sig); vs gate: -1.80pp [-2.83, -0.81] (sig)

**seed 137**
- logit_soft: vs invb: -0.02pp [-0.32, +0.28] (n.s.); vs mean: +0.21pp [-0.15, +0.61] (n.s.); vs gate: +0.30pp [-0.06, +0.75] (n.s.)
- logit_hard: vs invb: -2.23pp [-3.14, -1.43] (sig); vs mean: -2.00pp [-3.01, -1.13] (sig); vs gate: -1.91pp [-2.78, -1.10] (sig)
- gbm_soft: vs invb: +0.05pp [-0.27, +0.31] (n.s.); vs mean: +0.28pp [-0.17, +0.67] (n.s.); vs gate: +0.37pp [+0.07, +0.71] (sig)
- gbm_hard: vs invb: -2.29pp [-3.32, -1.46] (sig); vs mean: -2.06pp [-3.19, -1.14] (sig); vs gate: -1.97pp [-2.93, -1.18] (sig)

**seed 1729**
- logit_soft: vs invb: +0.05pp [-0.19, +0.31] (n.s.); vs mean: +0.35pp [+0.02, +0.71] (sig); vs gate: +0.41pp [+0.10, +0.78] (sig)
- logit_hard: vs invb: -2.25pp [-2.92, -1.59] (sig); vs mean: -1.95pp [-2.71, -1.20] (sig); vs gate: -1.89pp [-2.57, -1.18] (sig)
- gbm_soft: vs invb: +0.18pp [-0.08, +0.43] (n.s.); vs mean: +0.48pp [+0.10, +0.85] (sig); vs gate: +0.54pp [+0.25, +0.88] (sig)
- gbm_hard: vs invb: -2.06pp [-2.79, -1.38] (sig); vs mean: -1.76pp [-2.58, -0.99] (sig); vs gate: -1.70pp [-2.41, -0.98] (sig)

## Pooled (3-seed concatenated) paired CI vs invb
- logit_soft − invb: +0.03pp [-0.23, +0.32] p=0.876 (n.s.)
- logit_hard − invb: -2.19pp [-3.01, -1.43] p=0.000 (significant)
- gbm_soft − invb: +0.12pp [-0.18, +0.42] p=0.409 (n.s.)
- gbm_hard − invb: -2.17pp [-3.08, -1.36] p=0.000 (significant)

**Verdict: CONTENT-AWARE ROUTING does NOT beat calibrated global fusion (invb) under LOFO -- consistent with the corner theorem: conditioning the gate on frozen video features (not just scores) changes the weights, not the reachable hull**

Repro: `PYTHONPATH=. python -m tools.routing.run_content_router --scores-root publication/WACV2027_FuseDontRoute/04_results/routing_archive/wacv_retrain/scores --gate-features publication/WACV2027_FuseDontRoute/04_results/routing_archive/wacv_retrain/scores/xclip--32XC_s42 --seeds 42 137 1729 --fsfm-seed 42 --n-boot 2000 --out publication/WACV2027_FuseDontRoute/04_results/routing_archive/wacv_retrain/analysis/content_router`
