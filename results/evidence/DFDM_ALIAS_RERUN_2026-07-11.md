# DFDM→CDF corrected-grouping re-run (2026-07-11) — camera-ready correction record

**Why:** a 2026-07-10 audit found DFDM's pristine reals are verbatim Celeb-DF reals
(48/178 shared with CDFv2 AND CDFv3, 2 with CDFv1, by video_id) — DFDM was NOT a leak-free
singleton, so LOFO held CDF out while identical reals sat in training via DFDM, and the
family-macro double-counted the CDF reals via an extra (easy, ~0.998) DFDM unit.
**Fix:** `tools/routing/run_operating_points.py` FAMILY now aliases DFDM(-C23)→CDF
(12 held-out units instead of 13). Full pipeline re-run (3 seeds, crossfit/lodo/lofo,
2000-iter paired cluster bootstrap): `operating_points_dfdm_alias/` +
`leakage_table_dfdm_alias/` alongside the originals.

**The paper was submitted 2026-07-10 under the original grouping; this re-run is the
camera-ready correction + reviewer-response record.**

## Verdict: every qualitative conclusion SURVIVES; both headline effects strengthen

### tab:ladder cells (old 13-unit → corrected 12-unit)
| protocol | gate−mean | invb−mean |
|---|---|---|
| crossfit | +0.35* → **+0.36*** | +0.24* → **+0.26*** |
| LODO | +0.16 → +0.16 | +0.26* → **+0.29*** |
| LOFO (honest) | −0.05 → **−0.07** | +0.24* → **+0.27*** |

- **The reversal (headline) is intact and marginally stronger**: +0.36* crossfit →
  −0.07 LOFO (sign-reversing; was −0.05).
- **The calibration win is intact, significant in all three protocols, and larger**:
  +0.26/+0.29/+0.27, all starred (was +0.24/+0.26/+0.24). Camera-ready prose
  "+0.24–0.26pp" → "+0.26–0.29pp".

### Table 1 LOFO levels (mean±std across seeds)
All combiners shift down by a near-uniform amount — the corrected protocol is strictly
harder (the easy DFDM unit no longer pads the macro, and the CDF hold-out no longer leaks
its reals) — with **zero ordering changes** (stack≈invb > mean > gate > best-single):

| metric | uniform shift | corrected values (best_single / mean / stack / invb / gate) |
|---|---|---|
| macro AUC | ≈ −0.4pp | 0.9300 / 0.9466 / 0.9492 / 0.9492 / 0.9459 |
| pAUC@5% | ≈ −1.1–1.3pp | 0.8129 / 0.8405 / 0.8513 / 0.8494 / 0.8459 |
| TPR@1%FPR | ≈ −2.5–2.9pp | 0.5674 / 0.6211 / 0.6565 / 0.6484 / 0.6313 |

The uniformity is the point: the DFDM leak inflated the *level* of every method equally;
it never favored one combiner, so no comparison, significance flag, or conclusion in the
paper flips. (Consistent with the hive-side quantification: −0.25 to −0.28pp uniform.)

## Camera-ready actions (if accepted)
1. Regenerate Table 1 + tab:ladder from `operating_points_dfdm_alias` /
   `leakage_table_dfdm_alias`; update prose deltas (+0.26–0.29pp; reversal −0.07).
2. 05a family definition: twelve held-out units, eight leak-free singletons + DFDM→CDF
   (disclosure sentence already in the tex, 2026-07-10).
3. Re-run the remaining LOFO-dependent artifacts under the alias before regenerating
   their tables: equivalence TOST, tail_k5, generality sweep (same one-line map change).
4. Reviewer-response ammunition: if the DFDM↔CDF sharing is raised, point here — found
   by our own audit, quantified, conclusions unchanged, protocol corrected.
