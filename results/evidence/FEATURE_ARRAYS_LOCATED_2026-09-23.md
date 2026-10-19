# Feature-fusion raw feature arrays: located and reproduced (2026-09-23)

**Verdict: the arrays are present and complete. Three archived probe cells were re-fit from
them on CPU, and each output matches its archived JSON and markdown byte for byte (`cmp`).
No regeneration is needed and no GPU job was launched.**

## 1. What exists

Canonical location (workbench only; git-ignored by `.gitignore:197 publication/**/*.npz`):
`publication/WACV2027_FuseDontRoute/04_results/routing_archive/wacv_retrain/features/<tag>/per_dataset/<DATASET>/features.npz`
(28 GB total)

| tag | npz / dirs | per-frame rows | videos (dataset, task, video_id) | dim | size | npz mtime |
|---|---|---|---|---|---|---|
| dinov3--32FA_s42   | 22/22 | 1,390,133 | 43,501 | 1024 | 5.0G | 2026-08-12 |
| dinov3--32FA_s137  | 22/22 | 1,390,133 | 43,501 | 1024 | 5.0G | 2026-08-12/13 |
| dinov3--32FA_s1729 | 22/22 | 1,390,133 | 43,501 | 1024 | 5.0G | 2026-08-13 |
| vjepa--32FC_s42    | 22/22 | 86,816    | 43,452 | 1024 | 318M | 2026-08-13 |
| vjepa--32FC_s137   | 22/22 | 86,816    | 43,452 | 1024 | 318M | 2026-08-13 |
| vjepa--32FC_s1729  | 22/22 | 86,816    | 43,452 | 1024 | 318M | 2026-08-13 |
| freq--32FA_s42     | 22/22 | 1,390,133 | 43,501 | 512  | 2.4G | 2026-08-13 |
| freq--32FA_s137    | 22/22 | 1,390,133 | 43,501 | 512  | 2.4G | 2026-08-13 |
| freq--32FA_s1729   | 22/22 | 1,390,133 | 43,501 | 512  | 2.4G | 2026-08-13 |
| fsfm--32FA_s42     | 22/22 | 1,390,133 | 43,501 | 1024 | 5.0G | 2026-08-13 |
| {dinov3,freq}--64FA_s42, vjepa--64FC_s42 | 0/22 | — | — | — | 2 MB each (videos.csv/metrics.json only) | — |
| `_stale_pre_reextract_dfdm_rerun/` | 0 npz | moved-aside skeleton dirs from before re-extraction | | | 20 MB | |

Each npz has the keys `video_ids, tasks, features, predictions, labels` (float32 features, one
row per frame for the 32FA experts and one row per clip for V-JEPA 32FC). The four-expert
inner join is **43,452 videos**, which matches the claims-register denominator.

**Provenance.** The arrays come from `revision/reextract_features.sh` (the 2026-08-12/13
"feature-cache re-extraction + 12-unit re-probe" chain; status log `revision/reextract.status`,
per-set logs `training/logs/reextract_<tag>.log`). The chain ran `src.cli.test --save-features
--aggregation mean` with the historical scoring configs
`configs/experiments/WACV/generated/scoring/<expert>--<var>--score.yaml`. It used the
best-macro checkpoints from storage-02 (`/mnt/hades-storage-02/publications/WACV2027_FuseDontRoute/models/`):

| expert | s42 | s137 | s1729 |
|---|---|---|---|
| dinov3 32FA | epoch=03-video_auc=0.8409 | epoch=04-video_auc=0.8648 | epoch=03-video_auc=0.8608 |
| vjepa 32FC  | epoch=07-video_auc=0.9205 | epoch=08-video_auc=0.9281 | epoch=04-video_auc=0.9321 |
| freq 32FA   | epoch=04-video_auc=0.6363 | epoch=02-video_auc=0.6216 | epoch=04-video_auc=0.6365 |
| fsfm 32FA   | frozen pretrained + `pretrained/fsfm/fsfm_framework_head.ckpt` (s42 only) | | |

The chain then fed Phase 2, the CPU probes. Phase 2 wrote every `*_dfdm_alias` output behind the
thesis claims: `analysis/feature_probe_dfdm_alias/{s*,nested_*,audit_*,lomo_*,*multiseed}`,
`analysis/generality_dfdm_alias/probe_<subset>_<proto>_s<seed>` (4 subsets × {lofo, audit,
lomo, mfe} × 3 seeds) and `generality_summary.json`. **So these are exactly the arrays the
TC2-E2 audit needed.** They are the direct input of the 12-unit (DFDM→CDF) outputs that the
register cites.

**Thesis-side copy.** `~/Documents/Thesis/deakin-phd-official-thesis/publication/WACV27-HFEFCDDDLAATR/04_results/routing_archive/wacv_retrain/features`
is a 48 MB skeleton: the same 14 tag dirs with `videos.csv`, `metrics.json`, `status.json` and
`test.log`, but **zero `features.npz`**. The npz files were excluded when the thesis repo was
populated. This is why the TC2 review, working from the thesis repo, found them "unavailable".

**Out of scope / not present:** the 64-frame sets have no npz locally. The
`generality_dfdm_alias/frames64/` probes (s42 only) were produced elsewhere; per the
2026-08-18 notes, the 64F results were harvested from poseidon. They are not part of TC2-E2.

## 2. What reproduced (CPU, `nice -19`, current `main`, 2026-09-23)

Command form (identical to the Phase-2 invocations):
`PYTHONPATH=. .venv-deepfakeworkbench/bin/python -m tools.routing.run_feature_probe --features-root <features> --experts <tags> [--lomo] --probe-c 0.003 --n-boot 1000 --out <scratch>`
(`tools/routing/run_feature_probe.py` is byte-identical to `03_source_code/routing/run_feature_probe.py`.)

| cell | archived file | key number | result |
|---|---|---|---|
| E2 honest arm: k2_vd **lofo** s42 | `generality_dfdm_alias/probe_k2_vd_lofo_s42/feature_probe.json` | probe−invb macro Δ = +0.0053601771754515455 (CI [−0.00673, +0.01469], n.s.), probe 0.951052133851273, invb 0.9456919566758213, n=43,452, 12 families | **JSON + MD byte-identical** |
| E2 permissive arm: k2_vd **lomo** s42 | `generality_dfdm_alias/probe_k2_vd_lomo_s42/feature_probe.json` | Δ = +0.02500194437610281, significant, 33 manipulation groups | **JSON byte-identical** |
| 4-expert LOFO s42 (feeds `feature_probe_dfdm_alias/multiseed/feature_probe_multiseed.json`, probe values[0]) | `feature_probe_dfdm_alias/s42/feature_probe.json` (also seeded as `generality_dfdm_alias/probe_k4_all_lofo_s42`) | probe 0.9549265929995086, invb 0.947919072992489, Δ +0.007007520007019717 (n.s.) | **JSON byte-identical** |

The re-fit bit-reproduces both sides of the 2×2: an honest-fold cell that is not significant
(about +0.5 pp) and a permissive-fold cell that is significant (+2.5 pp). The bootstrap CIs and
significance flags reproduce too, because `seed=0` is deterministic. Wall time is about 2.5 min
(k2 lofo), 10 min (lomo) and 5 min (k4 lofo). The full 48-cell grid is about 4–5 CPU-hours
sequential, per `revision/reextract.status`.

## 3. What the thesis review should now say (proposed wording, thesis not edited)

- **TC2-E2 caveat** now reads: "Feature NPZ not available for fresh probe fit/bootstraps;
  aggregate-level verification, not raw-feature reproduction."
  Proposed: "Raw per-frame feature NPZ located (workbench-only, git-ignored, 28 GB, produced
  2026-08-12/13 by `revision/reextract_features.sh` from the best-macro checkpoints; 10/10
  32-frame sets, 22/22 datasets, 43,452 joined videos). Three cells re-fit from raw features
  on 2026-09-23 reproduce the archived probe JSON byte for byte: k2_vd lofo s42, k2_vd lomo s42
  and k4_all lofo s42. Together they cover the honest and permissive arms and include the
  bootstrap CIs and significance flags. The grand means are verified from the JSON; the
  remaining 45 cells are traceable to the same deterministic pipeline but were not
  individually re-fit."
- **Limitations list item** "No per-frame feature NPZ for raw feature-probe refit" should be
  withdrawn or downgraded to "NPZ not mirrored into the thesis repo (size); raw refit
  demonstrated in the workbench (see this file)."
- **Related item** "Exact original expert checkpoint epochs not in reviewed setup": the epochs
  used for the features are now recorded in the table above. They are the best-macro
  `*video_auc=*.ckpt` files on storage-02, chosen by `best_ckpt()` in
  `reextract_features.sh`.
- `tc1-review-tc2.md` line 17 ("Original features unavailable; no fresh probe fitting or
  significance test claimed") and line 26 ("absent original feature NPZ") should be updated
  to match.

## 4. Risk note

This is the **only** copy of the arrays. They sit on the root disk, which is at 94% with about
106 GB free, and they are git-ignored. A 28 GB mirror to
`/mnt/hades-storage-02/publications/WACV2027_FuseDontRoute/features/` (900 GB free) would make
them durable. That mirror was not done here. If they are ever lost, the regeneration recipe is
`revision/reextract_features.sh` Phase 1: 10 sets, about 1 GPU-hour for V-JEPA per seed, with
the checkpoints above still on storage-02.
