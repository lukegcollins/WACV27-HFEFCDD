# WACV generality sweep -- feature fusion (linear probe) vs score fusion (invb)

probe-invb macro AUC (pp), cluster-bootstrap paired CI. Across expert subsets {k2_vd, k3_vdf, k3_vdq, k4_all} x seeds {42,137,1729}. Two conclusions:
1. **No capability positive** -- under honest folds (lofo/audit) feature fusion ~ score fusion.
2. **The +2.6pp leave-one-manipulation-out 'win' is within-dataset ADAPTATION** -- a pure main-effect of FOLD granularity, not capability (the methodology contribution).

## The fold x eval granularity 2x2 (grand mean over subsets+seeds; #sig/total cells)

| fold \ eval | eval = family | eval = manipulation |
|---|---|---|
| **fold = family** | +0.21pp (0/12) _lofo_ | -0.45pp (0/12) _audit_ |
| **fold = manip** | +2.17pp (12/12) _mfe_ | +2.57pp (12/12) _lomo_ |

**Read the 2x2:** switching the *fold* family->manip flips ~0 -> +2pp and 0/12 -> 12/12 sig at BOTH eval granularities; switching the *eval* family->manip barely moves it. The artifact is FOLD-driven adaptation, not an evaluation-granularity effect.

## Per-subset detail (mean macro probe-invb over seeds, #sig/3)

| expert subset | lofo (honest) | audit | mfe | lomo (leaky) | micro@lofo |
|---|---|---|---|---|---|
| k2_vd | +0.10 (0/3) | -0.47 (0/3) | +2.04 (3/3) | +2.44 (3/3) | +1.39 (1/3) |
| k3_vdf | +0.22 (0/3) | -0.38 (0/3) | +2.15 (3/3) | +2.61 (3/3) | +1.11 (1/3) |
| k3_vdq | +0.24 (0/3) | -0.49 (0/3) | +2.21 (3/3) | +2.57 (3/3) | +1.40 (1/3) |
| k4_all | +0.28 (0/3) | -0.46 (0/3) | +2.30 (3/3) | +2.67 (3/3) | +1.14 (1/3) |

**Bottom line:** the dual-leakage methodology generalizes across expert sets, seeds, and eval granularities. lomo is 12/12 sig (+2.6pp); the honest audit is 0/12; the honest LOFO edge is 4/12 (all seed 42 -- the single-seed pitfall). Feature fusion does not beat score fusion under honest cross-domain evaluation.
