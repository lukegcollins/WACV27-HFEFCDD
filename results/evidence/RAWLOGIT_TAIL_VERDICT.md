# Raw-logit tail recompute — the WACV low-FPR tail rides isotonic ties (audit 2026-07-10)

**Audit item (audit_fixes_2026-07-10.md §E):** *"WACV low-FPR tail rides isotonic-calibrated
scores; run_operating_points.py:6 claims rank metrics are 'recal-invariant' — false under isotonic
ties, and the hive's own 3-seed analysis showed isotonic corrupts TPR@1% rankings. Recompute tail
table on raw logits."*

**Verdict: CONFIRMED, and stronger than stated.** The published low-FPR tail cells (Table 1
TPR@1% / TPR@0.1% / pAUC@5%) are systematically **depressed** by the per-expert isotonic
calibration they ride on (every combiner, every seed), and the *ordering* of the three fusion
combiners at the tail is an **isotonic artifact**: it is `stack > invb > mean` at all three seeds
only because isotonic manufactures it. On raw logits the three combiners converge (TPR@1% within
±0.01 of one another), mean-fusion actually leads on the 3-seed mean, and the winner rotates by
seed. The docstring/`_render_md` claim *"rank metrics are recal-invariant"* is **false** for these
metrics and should be corrected (exact wording in §7). The AUC-level headlines (fusion > best
single; the calibration/reversal story in tab:ladder) are **unaffected and, on raw logits, slightly
stronger** — so this is a *tail-table correction and a caveat*, not a headline reversal.

Deliverables:
- script `publication/WACV2027_FuseDontRoute/03_source_code/routing/run_rawlogit_tail.py`
- data `…/analysis/rawlogit_tail/{rawlogit_tail.json,rawlogit_tail.md,cells.csv,per_family.csv}`

---

## 1. Anchor reproduced (campaign anchor rule)

`run_rawlogit_tail.py` reproduces the stored **aliased** LOFO cells of
`analysis/operating_points_dfdm_alias/operating_points.json` **exactly** before emitting any new
number (hard gate, `raise SystemExit` on failure):

```
[anchor] stored lofo cells: PASS
  tpr1/{best_single,mean,invb,stack}: max|diff| = 0.00e+00
  pauc5/{best_single,mean,invb,stack}: max|diff| = 0.00e+00
```

i.e. TPR@1% mean **0.6211**, invb **0.6484**, stack **0.6565** and the pAUC@5% row match to
< 1e-6, per seed. The micro (video-weighted) companion also reproduces the tool's stored micro
block exactly (mean 0.5171 / invb 0.5383 / stack 0.5406). Corrected (aliased) DFDM→CDF family map
is used throughout (12 held-out LOFO units × 3 seeds; best single = dinov3 all seeds). The iso arm
in this script is `combiners_oof` re-implemented line-for-line, so the anchor certifies the whole
pipeline, path, seeds, and family grouping.

---

## 2. Where isotonic enters each combiner (`combiners_oof`, tools/routing/run_operating_points.py)

Per fold, one `IsotonicCalibrator` is fit **per expert** on that fold's TRAIN rows and applied to
give the calibrated columns `Ctr`, `Cte`. **Every** published rank cell is then built from those
calibrated columns — isotonic sits **upstream of all of them**, and there is no combiner whose
rank cell is computed on raw scores:

| combiner | published OOF score | isotonic touch-point |
|---|---|---|
| best_single | `C[:, argmax_k macroAUC]` | the column **is** the isotonic map of expert k |
| mean | `Cte.mean(1)` | mean of **calibrated** probs |
| invb | `(Cte * w).sum(1)`, `w = norm(1/Brier(Ctr))` | weighted mean of **calibrated** probs; weights from **calibrated**-train Brier |
| stack | `LogReg(Ctr,y).predict_proba(Cte)` | logistic over **calibrated** columns |
| gate | `(W * Cte).sum(1)` | router mixes **calibrated** probs (iso-only by construction; out of scope) |

Isotonic regression is **piecewise-constant** — a step function. It is only *weakly* monotone, so
it (i) is applied **per-expert before fusion** (so it changes the *fused* ranking outright, not by a
post-hoc monotone map of the final score), and (ii) **ties** many raw-distinct scores onto each
plateau. Fixed-low-FPR TPR is exactly the metric that ties break: the ROC curve gains a
vertical/horizontal jump across each tie block, and `TPR@FPR=τ` (via `np.interp`) becomes a **chord
interpolation across the block** — a value no deterministic threshold attains.

---

## 3. Tail metrics — isotonic (published) vs raw logits (LOFO, family-macro, 3-seed mean±std)

Raw arms: `lg(p)=logit(clip(p,1e-6,1-1e-6))`, **no calibration**. `raw_mean` = mean of raw logits
(deliverable b). `raw_invb` = the **same per-fold OOF inverse-Brier weights** `w` (fit, as
published, on the calibrated train columns) applied to **raw logits** (deliverable c). Columns are
in data order best_single / mean / **stack / invb**.

| metric | best_single iso→raw | mean iso→raw | stack iso→raw | invb iso→raw |
|---|---|---|---|---|
| macro AUC   | 0.9300 → 0.9306 | 0.9466 → 0.9508 | 0.9492 → 0.9513 | 0.9492 → 0.9509 |
| pAUC@5%     | 0.8129 → 0.8152 | 0.8405 → 0.8571 | 0.8513 → 0.8591 | 0.8494 → 0.8571 |
| **TPR@1%**  | 0.5674 → 0.5775 | **0.6211 → 0.6780** | 0.6565 → 0.6772 | 0.6484 → 0.6779 |
| **TPR@0.1%**| 0.3966 → 0.4085 | **0.4152 → 0.5033** | 0.4585 → 0.4839 | 0.4494 → 0.5053 |

**iso − raw (per-seed paired, mean±std) — isotonic depresses the tail for every combiner:**

| metric | best_single | mean | stack | invb |
|---|---|---|---|---|
| pAUC@5%  | −0.22±0.22 | −1.66±0.54 | −0.78±0.12 | −0.77±0.38 |
| TPR@1%   | −1.01±1.46 | **−5.69±2.00** | −2.08±0.94 | −2.95±1.46 |
| TPR@0.1% | −1.18±1.85 | **−8.81±2.73** | −2.54±1.84 | −5.59±1.55 |

Every delta is negative: isotonic **understates** the true low-FPR tail. Mean-fusion is hit
hardest (−5.7pp TPR@1%, −8.8pp TPR@0.1%) because mean-of-calibrated-probs inherits the coarsest
plateau structure at the top of the distribution. The micro (video-weighted) companion tells the
same story only louder (mean TPR@0.1% −14.4pp). Full micro table in `rawlogit_tail.md`.

---

## 4. The ranking corruption (the headline the audit flagged)

The published tail ordering `stack > invb > mean` is **stable at all three seeds under isotonic**
and **has no basis in the raw scores**:

| metric | iso order (3/3 seeds) | raw order (3-seed mean) | per-seed flips |
|---|---|---|---|
| pAUC@5%  | stack > invb > mean | stack > invb > mean *(mean-of-means only)* | **3/3** |
| TPR@1%   | stack > invb > mean | **mean > invb > stack** | **3/3** |
| TPR@0.1% | stack > invb > mean | **invb > mean > stack** | **3/3** |

- **TPR@1%:** on raw logits the three fusion combiners converge to
  mean 0.6780 / invb 0.6779 / stack 0.6772 — a 0.08pp spread, i.e. **statistically indistinguishable**
  — and the per-seed winner **rotates**: s42 = stack, s137 = mean, s1729 = invb. Isotonic replaces
  this seed-noise tie with a spurious *stable* `stack > invb > mean` ladder (0.6565 / 0.6484 / 0.6211,
  a 3.5pp spread). The paper's tail table therefore reports a combiner ranking that is an artifact
  of the calibrator, not of the fusion rule.
- **pAUC@5%:** even where the 3-seed-*mean* order survives (stack > invb > mean in both arms), **no
  single seed's order agrees between arms** (3/3 flips: e.g. s42 raw = stack > mean > invb) — the
  apparent stability is an averaging coincidence.
- **best_single** stays last in every arm (fusion > best single is robust; see §6).

Per-family, the damage is concentrated in the hard, low-base-rate families where the mean-fusion
operating point lands inside an isotonic plateau (TPR@1%, iso mean − raw_mean, 3-seed):
**PGF −26.7pp, IDFv1 −16.1pp, FFIW10K −9.5pp, DFD −9.3pp, DS −8.6pp**; it is ≈0 or positive on the
easy families (FFpp +0.0, CDF +2.4, DFDC +6.6, DeFo +6.9). The −5.7pp macro figure is a real,
structured effect, not noise.

---

## 5. Tie / plateau diagnostics (mechanism, seed 42, N = 43 452 videos)

| score | unique values | videos in ties | largest plateau |
|---|---|---|---|
| iso best_single | **734** / 43 452 | **99.8%** | **8.52%** of all videos |
| iso mean / stack / invb | 37 745 | 20.1% | 0.08% |
| raw best_single | 36 484 | 26.9% | 0.02% |
| raw mean / stack / invb | 41 548 | 7.2% *(EPS saturation only)* | 0.01% |

Isotonic maps 43 452 raw scores of the single best expert onto just **734 plateau levels**, with a
single plateau holding **8.5% of all videos**. Fused iso scores are less tied (the four experts'
plateaus rarely coincide) but still ~20% tied vs ~7% for raw.

**Plateau at the operating point** — fraction of family-cells whose ROC bracket at the target FPR
is *wider than the target itself* (so the reported TPR is chord-interpolated, not threshold-achievable):

| combiner | @1%FPR | @0.1%FPR |
|---|---|---|
| iso best_single | 22% | **78%** |
| iso mean | 8% | 50% (18/36 cells) |
| iso invb | 8% | 53% |
| raw (all) | 8% | 50% |

At 0.1%FPR, half the mean-fusion tail cells and **78% of best-single cells** sit strictly inside a
plateau — direct evidence the published deep-tail numbers are interpolations across tie blocks.

---

## 6. Scope: what this does and does not touch

- **Untouched / strengthened:** *fusion > best single* holds on raw logits and is stronger
  (raw mean AUC 0.9508 > raw best 0.9306; raw mean TPR@1% 0.6780 > raw best 0.5775). The
  tab:ladder AUC story (gate−mean, invb−mean paired CIs) is a separate AUC analysis and is not a
  low-FPR-tail claim — unaffected. The corrected-family DFDM→CDF re-run conclusions are unaffected.
- **Affected (correct or caveat):** (i) the **absolute** Table 1 TPR@1% / TPR@0.1% / pAUC@5% cells
  (isotonic understates them by ~2–9pp); (ii) any prose reading a **combiner ordering off the
  low-FPR tail** ("stack/invb beat mean at 1%/0.1% FPR") — that ordering does not survive removing
  isotonic. Single-expert **best_single** is itself not recal-invariant (AUC 0.9300→0.9306,
  TPR@1% −1.01pp) — the cleanest possible proof, since a lone monotone recalibration changes its
  own rank metrics purely through ties.

---

## 7. Recommended camera-ready fix for the "recal-invariant" claim (REPORT ONLY — tool not edited)

The claim appears twice in `tools/routing/run_operating_points.py`. It conflates two different
recalibrations: a *post-hoc strictly-monotone map of the FINAL fused score* (for which AUC/pAUC
are invariant, and TPR@fixed-FPR is invariant only absent new ties) with the *per-expert,
pre-fusion, weakly-monotone isotonic* the pipeline actually uses (rank-changing and tie-creating).
Suggested replacements:

**(a) module docstring, line 6** — replace
```
  - ranking / low-FPR: macro AUC, pAUC@5%FPR, TPR@FPR=1%  (rank metrics, recal-invariant)
```
with
```
  - ranking / low-FPR: macro AUC, pAUC@5%FPR, TPR@FPR=1%  (computed on the per-expert
    isotonically-calibrated OOF columns C; NOT invariant to that calibration -- see NOTE)
```
and add a NOTE:
```
NOTE: these rank cells ride the per-expert isotonic calibration, which is applied BEFORE fusion and
is only weakly monotone (piecewise-constant). It therefore (i) changes the fused ranking relative to
raw-logit fusion and (ii) ties scores, so fixed-low-FPR TPR is chord-interpolated across tie blocks.
A post-hoc monotone recal of the FINAL fused score leaves AUC/pAUC unchanged, but the pre-fusion
per-expert isotonic used here does not. Raw-logit tail: analysis/rawlogit_tail/ (mean-fusion TPR@1%
+5.7pp, TPR@0.1% +8.8pp, and the stack>invb>mean tail ordering flips / becomes seed-unstable).
```

**(b) `_render_md` header, line ~362** — replace
```
Rank metrics (AUC/pAUC/TPR) are recalibration-invariant.
```
with
```
Rank cells are computed on per-expert isotonically-calibrated OOF scores and are NOT invariant to
that calibration (isotonic ties depress the low-FPR tail and reorder the fusion combiners; raw-logit
tail in analysis/rawlogit_tail/).
```

**Paper-facing:** either recompute the WACV Table 1 low-FPR rows on raw logits (raw_mean is the
natural, calibration-free operating table), or keep the isotonic table and add a one-line caveat
that the low-FPR tail *levels* and the intra-fusion *ordering* are calibration-dependent while the
AUC/pAUC headlines are not. Do **not** state a combiner ranking read off TPR@1%/TPR@0.1% without
that caveat.

---

## 8. Caveats

- **Family-macro at 0.1%FPR is intrinsically coarse** (most of the 12 LOFO families have < 1000
  negatives, so 50% of cells interpolate the [0, 1/n_neg] segment) — for **both** arms equally, so
  the iso−raw *delta* is still meaningful, but the absolute TPR@0.1% macro numbers should be read as
  order-of-magnitude. The micro (pooled) tail has enough negatives to resolve 0.1% and shows the
  same signs. pAUC@5% and TPR@1% are well-resolved.
- `raw_invb` deliberately keeps the **published** per-fold inverse-Brier weights (fit on calibrated
  train columns) and only swaps the calibrated columns for raw logits, isolating the tie effect;
  it is not a re-optimized raw-space weighting. `raw_stack` (LR refit on raw logits) is reported as
  a supplementary column, not a deliverable.
- Determinism verified: two independent runs give the anchor at max|diff| = 0.00e+00 and identical
  outputs (isotonic/LogReg/argmax are deterministic; no bootstrap in this script). CPU-only.

## 9. Reproduce

```
CUDA_VISIBLE_DEVICES="" PYTHONPATH=. python \
  publication/WACV2027_FuseDontRoute/03_source_code/routing/run_rawlogit_tail.py
```
Optional: `--protocol {lofo,lodo,crossfit}` (default lofo — the honest protocol),
`--seeds 42 137 1729`, `--out <dir>`. Anchor gate fails hard if the stored LOFO cells are not
reproduced to 1e-6.
