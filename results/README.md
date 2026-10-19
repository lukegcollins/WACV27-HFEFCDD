# results

Evidence behind the paper's tables, figures and inline numbers. Everything in `scores/`, `analysis/`, `probe/`, `evidence/` and `efficiency/` is copied byte for byte from the Workbench archive of the camera-ready paper (`publication/WACV2027_FuseDontRoute`, Workbench commit 5c3c71f6), except the `SOURCE.txt` files of the score trees, which were written for this repository. The two other files were made here: `provenance/experts.csv` and `REPRODUCE_REPORT.md` (below).

- `scores/`: per-video scores, one tree per expert, frame setting and seed (`<expert>--<frames><variant>_s<seed>`); each holds `per_dataset/<dataset>/{videos.csv,metrics.json}` and a `SOURCE.txt` naming the checkpoint that produced it.
  - 22 trees: dinov3 32FA, vjepa 32FC and freq 32FA at seeds 42, 137 and 1729; fsfm 32FA at seed 42 (the FSFM expert is frozen, so one scoring serves all seeds); xclip 32XC at seeds 42, 137 and 1729 (the five-expert extension and the content router); dinov3 64FA, vjepa 64FC and freq 64FA at the three seeds (the 64-frame check).
  - Excluded: the stale FSFM scoring, `scores_fftrain`, test logs, status files and the X-CLIP seed-42 feature arrays.
- `analysis/`: the camera-ready (twelve-unit, DFDM grouped with Celeb-DF) outputs of the released analysis scripts, with run logs dropped.
  - `operating_points_dfdm_alias`, `leakage_table_dfdm_alias`, `tail_dfdm_alias`, `perfamily_dfdm_alias`: the main-paper tables and the supplementary operating-point numbers.
  - `*_dfdm_alias_noffpp`: the same three with every FF++ video removed (the FF++-excluded table of the supplementary).
  - `*_k5_dfdm_alias`: the five-expert extension.
  - `family_robustness_dfdm_alias`, `family_robustness_tail`: the alternative family definitions (the tail one keeps the original DFDM-singleton grouping as a row).
  - `equivalence_dfdm_alias_featprobe`: the equivalence tests, with the feature-fusion probe re-fitted from per-frame features.
  - `winner_ceiling_k4_dfdm_alias`, `winner_routing_k4_dfdm_alias`: the winner-predictability and hard-routing numbers of the corner-theorem evidence.
  - `tier1_theorem_k4`: the pooled rows of the corner-theorem evidence (hard-corner oracle macro AUC 0.9997 and the K=4 Brier gap, 43,452 videos). The other rows of that table come from `winner_ceiling_k4_dfdm_alias`, `winner_routing_k4_dfdm_alias` and `operating_points_dfdm_alias`.
  - `content_router`: the X-CLIP content-router check.
  - `multiseed`, `multiseed_k5`: the cross-seed crossfit and leave-one-dataset-out summaries (calibration win and Brier reduction by number of experts).
  - `generality_dfdm_alias`: the generality sweep and the 64-frame probes; `generality_dfdm_alias_repro_2026-09-23`: the CPU re-fit that reproduced it.
- `probe/feature_probe_dfdm_alias/`: the feature-fusion probe outputs (JSON and Markdown) for the camera-ready cells. Re-fitting the probe needs per-frame features, which are not shipped.
- `evidence/`: pre-registrations, verdicts and correction records, verbatim.
- `efficiency/results.json`: the measurements behind the supplementary computational-cost table, typed into the paper (a GPU is needed to re-measure).
- `provenance/experts.csv`: written for this repository by `src/checkpoints/extract_trained_parts.py provenance` from the sidecars in `checkpoints/` and the score trees' `SOURCE.txt` files. One row per score tree: the checkpoint it was scored from, its epoch, validation AUC and sha256, the training commit, the release file and the base weights. `src/checkpoints/test_evaluated_checkpoints.py` rebuilds it and compares.
- `REPRODUCE_REPORT.md`: written for this repository by `src/reproduce.py`, the record of the Tier A run that recomputes the analysis outputs from the shipped scores and compares them with the shipped files.
