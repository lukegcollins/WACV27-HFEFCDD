# Statistical-equivalence (TOST) + MDE for the two LOFO tie claims

- protocol: **LOFO** (leave-one-dataset-family-out); metric: macro video-AUC
- paired cluster bootstrap: n_boot=2000, ci_seed=0 (replicates the saved CIs)
- TOST margins (AUC units): 0.0024 (0.24pp), 0.0050 (0.50pp), 0.0100 (1.00pp)
- MDE: two-sided normal-approx power, alpha=0.05, power=0.80, z=(1.959964, 0.841621)

## Claim 1 - gate - mean (routing vs mean fusion), 3-seed POOLED
_source: scores rebuilt (exact percentile bootstrap)_

- delta = **-0.0910pp**  (saved anchor -0.0702pp); 95% CI [-0.3736pp, +0.1744pp], p2=0.531 (n.s.)
- per-seed macro deltas: s42=-0.0560pp, s137=-0.0906pp, s1729=-0.0645pp
- bootstrap SE = 0.001403 (0.1403pp); **MDE = +0.3931pp**

| margin delta | TOST p | equivalent? | (1-2a) CI within margin? | (1-2a) CI |
|---|---|---|---|---|
| 0.24pp | 0.149 | no | no | [-0.3320pp, +0.1294pp] |
| 0.50pp | 0.002 | YES | YES | [-0.3320pp, +0.1294pp] |
| 1.00pp | 0.000 | YES | YES | [-0.3320pp, +0.1294pp] |

## Claim 2 - probe - invb (feature-fusion probe vs inverse-Brier), per seed
_source: features (exact percentile bootstrap)_

- per-seed deltas: s42=+0.7008pp, s137=+0.0331pp, s1729=+0.1084pp;  3-seed mean = **+0.2807pp** (anchor +0.5902pp), std=0.3657pp; significant in 0/3 seeds

### seed 42  _(percentile-bootstrap (exact))_
- delta = **+0.7008pp**; 95% CI [-0.8160pp, +1.7949pp], p2=0.324 (n.s.)
- SE = 0.006711 (0.6711pp); **MDE = +1.8800pp**

| margin delta | TOST p | equivalent? | (1-2a) CI within margin? | (1-2a) CI |
|---|---|---|---|---|
| 0.24pp | 0.753 | no | no | [-0.5420pp, +1.6669pp] |
| 0.50pp | 0.640 | no | no | [-0.5420pp, +1.6669pp] |
| 1.00pp | 0.348 | no | no | [-0.5420pp, +1.6669pp] |

### seed 137  _(percentile-bootstrap (exact))_
- delta = **+0.0331pp**; 95% CI [-1.9998pp, +1.3622pp], p2=0.884 (n.s.)
- SE = 0.008950 (0.8950pp); **MDE = +2.5075pp**

| margin delta | TOST p | equivalent? | (1-2a) CI within margin? | (1-2a) CI |
|---|---|---|---|---|
| 0.24pp | 0.434 | no | no | [-1.6801pp, +1.2138pp] |
| 0.50pp | 0.318 | no | no | [-1.6801pp, +1.2138pp] |
| 1.00pp | 0.137 | no | no | [-1.6801pp, +1.2138pp] |

### seed 1729  _(percentile-bootstrap (exact))_
- delta = **+0.1084pp**; 95% CI [-1.9642pp, +1.5017pp], p2=0.817 (n.s.)
- SE = 0.008900 (0.8900pp); **MDE = +2.4933pp**

| margin delta | TOST p | equivalent? | (1-2a) CI within margin? | (1-2a) CI |
|---|---|---|---|---|
| 0.24pp | 0.473 | no | no | [-1.5235pp, +1.3320pp] |
| 0.50pp | 0.346 | no | no | [-1.5235pp, +1.3320pp] |
| 1.00pp | 0.150 | no | no | [-1.5235pp, +1.3320pp] |

