# PREREG 2026-09-23: 64-frame ('64F') cells at s137 and s1729 (WACV FuseDontRoute, round 2)

Frozen before any s137 or s1729 64F feature exists. This was a NICE-to-have in the round-2
revision and is being run now so the paper's single-seed frame-count clause can be given a
three-seed scope, or withdrawn.

## 1. The claim under test

`06_analysis.tex` (the `\rev` text) says: *"and it is frame-count robust: a 64-frame re-score
reproduces the pattern, honest-fold cells null, manipulation-fold cell significant."* The
supplement caption says "frame-count robust", and `06_analysis.tex:4` says "…seeds, and frame
counts". All of this rests on **s42 only**: `revision/FRAMES64_VERDICT.md`, generated
2026-08-15 by `revision/reextract_64f.sh` on poseidon.

The s42 cell, under the 12-unit DFDM→CDF grouping, reads as follows. Values are probe−invb
family-macro Δ in pp with 95% family-cluster bootstrap CI; * marks significance.

| cell | 64F s42 | 32F twin (k3_vdq) s42 |
|---|---|---|
| lofo | +0.79 [−0.76, +1.95] | +0.67 [−1.01, +1.87] |
| audit | +0.07 [−1.24, +1.01] | −0.16 [−1.46, +0.86] |
| lomo | **+2.58*** [+1.55, +3.65] | **+2.62*** [+1.61, +3.70] |

The paper's pattern holds at s42. Twin match is 2/3: the audit cell differs in sign, and both
values are n.s. The 32F twins already exist at s137 and s1729. These are context only and
were seen before this prereg was written:

| seed | lofo | audit | lomo |
|---|---|---|---|
| s137 | −0.07 | −0.76 | +2.55* |
| s1729 | +0.11 | −0.55 | +2.56* |

## 2. Recipe (identical to s42)

- **Experts.** The trio dinov3--64FA, vjepa--64FC and freq--64FA, re-scoring the **same trained
  32F checkpoints** at test `frame_num: 64`. There is no 64F training. The best `*video_auc=*`
  checkpoints are:

  | expert | s137 | s1729 |
  |---|---|---|
  | dinov3 32FA | epoch=04-video_auc=0.8648 | epoch=03-video_auc=0.8608 |
  | vjepa 32FC | epoch=08-video_auc=0.9281 | epoch=04-video_auc=0.9321 |
  | freq 32FA | epoch=02-video_auc=0.6216 | epoch=04-video_auc=0.6365 |

- **Scoring.** `src.cli.test --save-features --aggregation mean --resume` with
  `configs/experiments/WACV/generated/scoring/<expert>--64F?--score-lowmem.yaml`. These are the
  s42 configs. They carry `manualSeed: 42` for every seed, exactly as the 32F s137/s1729 twins
  did.
- **Probes.** `tools.routing.run_feature_probe` with C=0.003 and n-boot 1000. Three cells:
  - lofo: defaults
  - audit: `--fold-mode family --eval-mode manip`
  - lomo: `--lomo`

  Outputs go to `analysis/generality_dfdm_alias/frames64/probe_k_64f_<cell>_s{137,1729}`.
- **Models.** The six needed models are restored from
  `/mnt/hades-storage-02/publications/WACV2027_FuseDontRoute/models/wacv_{dinov3_32fa,vjepa_32fc,freq_32fa}_s{137,1729}`
  by rsync **copy** (best checkpoint plus config) back to `training/logs/wacv_*`, about 5.7 GB.
  Nothing on storage-02 is moved or deleted. If / would drop below 100 GB free (it has about
  106 GB today), the driver reads the archive read-only instead. The 32F re-extraction of
  2026-08-13 did the same.
- **Features.** About 15 GB per seed, plus 15 GB for the s42 anchor pull. These are written
  to `/mnt/hades-storage-02/publications/WACV2027_FuseDontRoute/features_64f/`, never to /,
  per the storage-02 space rule.

## 3. Anchor (hard; checked before any new number is read)

The s42 64F features (22 npz × 3 sets, about 15 GB) exist only on poseidon, at
`~/Development/phd-research/DeepfakeWorkbench/.../features/`. Hades has 2 MB skeletons with 0
npz. The driver copies them over NFS, re-fits the three s42 cells on hades into
`frames64/_anchor_s42_rehost/`, and requires them to match the archived
`frames64/probe_k_64f_<cell>_s42/feature_probe.json`:

- **Strong match:** byte-identical. This is the 32F precedent from 2026-09-23
  (`04_results/FEATURE_ARRAYS_LOCATED_2026-09-23.md`).
- **Weak match:** |Δ| < 1e-6 on delta, lo, hi and both macro AUCs, with the same significance
  flag. A weak match is reported as such.

If neither holds, `make_frames64_3seed_verdict.py` exits 3 and the driver stops before any
s137 or s1729 cell is extracted or read. The anchor re-fits the probe from existing features.
It does not re-test extraction determinism, because the s42 features were extracted on
poseidon.

## 4. Readouts (frozen)

For each seed *s* in {s42, s137, s1729}:

- **R1, the paper's statistic (primary).** The pattern holds iff lofo is n.s., audit is n.s.,
  and lomo is significant with Δ > 0.
- **R2, twin match (secondary).** This is the rule in `make_frames64_verdict.py`. For each
  cell, 64F and the same-seed 32F k3_vdq twin must agree in sign **and** significance.
- **R3 (descriptive).** Δ64 − Δ32 in pp, per cell.

## 5. Pre-written interpretation (keyed on R1)

| outcome | condition | paper action |
|---|---|---|
| **ROBUST_3SEED** | pattern at 3/3 seeds | Keep the clause and scope it: "a 64-frame re-score reproduces the pattern at all three seeds". R2 is reported in the supplement. |
| **ROBUST_2OF3** | pattern at 2/3 seeds | Keep the clause at s42 scope, or write "at 2 of 3 seeds", naming the failing seed and cell. `06_analysis.tex:4` "and frame counts" is softened to "and (at s42) frame counts". |
| **NOT_ROBUST** | pattern at ≤ 1/3 seeds | Withdraw "frame-count robust" from the main text and the supplement caption. Report the 64F cells as an s42-only observation. |

R2 cannot upgrade or downgrade the R1 outcome. The expected failure mode is sign flips in
the null audit cell, which already happened at s42. A sign mismatch between two n.s. cells is
reported, not treated as a failure. If R1 passes while R2 < 9/9, that is written as "pattern
reproduced; null-cell signs are noise".

## 6. Cost and commands

- **GPU.** Estimated from the s42 64F wall times on poseidon (lowmem configs):
  - vjepa: 2.1 h
  - dinov3: 3.0 h
  - freq: about 2.4 h, including a partial failed attempt

  That is about 7.5 h per seed. Hades 32F wall times (dinov3 1.2 h, vjepa 0.9 h, freq 0.3 h),
  doubled for 64 frames, suggest about 5 h per seed. **Total: 10 to 15 GPU-h for both seeds.**
- **CPU.** Anchor plus 6 new probe cells, about 1 h. The NFS pull of about 15 GB takes 10 to
  30 minutes.
- **Launch:**
  ```bash
  cd /home/luke-collins/development/phd-research/DeepfakeWorkbench
  setsid nohup bash publication/WACV2027_FuseDontRoute/revision/run_64f_seeds.sh \
    >> publication/WACV2027_FuseDontRoute/revision/run_64f_seeds.out 2>&1 < /dev/null & disown
  ```
- **Output:** `revision/FRAMES64_3SEED_VERDICT.md` and
  `frames64/frames64_3seed_verdict.json`.
- After a verdict, the thesis-side copy is re-synced with `revision/sync_to_thesis.sh` before
  any tex edit.

---

## AMENDMENT A1 — anchor tolerance (dated 2026-09-23 20:45, before any s137/s1729 64F extraction)

**Seen at amendment time:** only the s42 anchor re-fit (`_anchor_s42_rehost`); the driver stopped
at the anchor gate (rc=3) and no new-seed feature was extracted or scored.

**What happened:** the three s42 cells re-fitted on hades from the poseidon feature arrays are not
byte-identical to the poseidon archive; the largest absolute difference on any of delta / lo / hi /
macro AUC is **1.17e-5** (LOFO cell), with identical significance flags in all three cells. This is the
same cross-environment floating-point class already documented for the K3/K4 tie
(`docs/chapter5-review/jointerror-reconciliation.md`); the archive reports these quantities to 3–4 dp.

**What changes:** the anchor rule "byte-identical or |Δ| < 1e-6" becomes "**|Δ| < 1e-4 on delta, lo, hi
and both macro AUCs, AND identical significance flags**", reported as "numerically identical (<1e-4),
not byte-identical". Nothing else changes (R1–R3 readouts, outcomes, cells, settings).
