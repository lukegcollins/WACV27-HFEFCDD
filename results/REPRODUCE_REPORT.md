# Tier A reproduction report

Written by `uv run python src/reproduce.py` on 2026-10-20. Each entry runs a released entry point in `src/routing` with the camera-ready arguments on the shipped per-video scores (`results/scores`), or on the shipped feature-probe cells where it says so, and compares every file of the shipped output with the recomputed one: JSON leaf by leaf (numbers at abs <= 1e-9 and of the same kind, everything else equal); Markdown and LaTeX byte for byte, with differing lines named. Shipped outputs are only read.

Environment: Python 3.12.14, numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.7.2 (the pins in `uv.lock`); 24 CPU threads, thread variables not set.

## Result

**50 of 50 files equal; 46 of them byte for byte.** No differences.
Total wall-clock time of the entries: 73:29 (m:ss).

## Entries

| entry | shipped output | released entry point and arguments | arguments from | wall time (m:ss) |
|---|---|---|---|---|
| `operating_points_dfdm_alias` | `results/analysis/operating_points_dfdm_alias` | `python -m routing.run_operating_points --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --protocols crossfit lodo lofo --n-boot 2000 --ci-seed 0 --out OUT/operating_points_dfdm_alias` | operating_points.json records seeds, protocols and n_boot; ci-seed 0 is the default, and FFPP_EXCLUDED_VERDICT.md records that this default run reproduced the shipped JSON byte for byte | 1:56 |
| `operating_points_dfdm_alias_noffpp` | `results/analysis/operating_points_dfdm_alias_noffpp` | `python -m routing.run_operating_points --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --protocols crossfit lodo lofo --n-boot 2000 --ci-seed 0 --exclude-family FFpp --out OUT/operating_points_dfdm_alias_noffpp` | operating_points.json records excluded_families [FFpp]; the rest as the twelve-family run (FFPP_EXCLUDED_VERDICT.md: grouping, seeds, metrics and bootstrap as in the paper) | 1:39 |
| `operating_points_k5_dfdm_alias` | `results/analysis/operating_points_k5_dfdm_alias` | `python -m routing.run_operating_points_k5 --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --protocols lofo crossfit --n-boot 500 --ci-seed 0 --out OUT/operating_points_k5_dfdm_alias` | operating_points.json records seeds, protocols [lofo, crossfit] and n_boot 500 (K5_LOFO_AND_ALIAS_VERDICT.md: sequential re-run at n-boot 500); the wrapper's usage line gives --protocols lofo crossfit | 1:10 |
| `leakage_table_dfdm_alias` | `results/analysis/leakage_table_dfdm_alias` | `python -m routing.run_leakage_table --in OUT/operating_points_dfdm_alias/operating_points.json --out OUT/leakage_table_dfdm_alias` | module usage line (--in the regenerated operating_points.json); reads the recomputed twelve-family run | 0:00 |
| `leakage_table_dfdm_alias_noffpp` | `results/analysis/leakage_table_dfdm_alias_noffpp` | `python -m routing.run_leakage_table --in OUT/operating_points_dfdm_alias_noffpp/operating_points.json --exclude-family FFpp --out OUT/leakage_table_dfdm_alias_noffpp` | leakage_table.json records excluded_families [FFpp]; reads the recomputed FF++-excluded run | 0:00 |
| `leakage_table_k5_dfdm_alias` | `results/analysis/leakage_table_k5_dfdm_alias` | `python -m routing.run_leakage_table --in OUT/operating_points_k5_dfdm_alias/operating_points.json --out OUT/leakage_table_k5_dfdm_alias` | K5_LOFO_AND_ALIAS_VERDICT.md (artefacts made from the K=5 operating points); reads the recomputed K=5 run | 0:00 |
| `tail_dfdm_alias` | `results/analysis/tail_dfdm_alias` | `python -m routing.run_tail_robustness --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --protocols lofo crossfit lodo --ci-seed 0 --n-boot 2000 --out OUT/tail_dfdm_alias` | tail_robustness.json records seeds and protocol order; n-boot 2000 and ci-seed 0 are the defaults, as recorded for the same pipeline in family_robustness_tail/results.json | 14:23 |
| `tail_dfdm_alias_noffpp` | `results/analysis/tail_dfdm_alias_noffpp` | `python -m routing.run_tail_robustness --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --protocols lofo crossfit lodo --ci-seed 0 --n-boot 2000 --exclude-family FFpp --out OUT/tail_dfdm_alias_noffpp` | tail_robustness.json records excluded_families [FFpp]; the rest as the twelve-family run | 13:47 |
| `tail_k5_dfdm_alias` | `results/analysis/tail_k5_dfdm_alias` | `python -m routing.run_tail_robustness --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --protocols lofo crossfit lodo --ci-seed 0 --n-boot 500 --experts vjepa dinov3 fsfm freq xclip --out OUT/tail_k5_dfdm_alias` | tail_robustness.json records seeds and protocols; K5_LOFO_AND_ALIAS_VERDICT.md: five experts, 500-iter paired family-cluster bootstrap | 5:58 |
| `perfamily_dfdm_alias` | `results/analysis/perfamily_dfdm_alias` | `python -m routing.make_perfamily_table --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --out OUT/perfamily_dfdm_alias` | perfamily.json records seeds; fsfm seed 42 as recorded by every other analysis | 0:38 |
| `family_robustness_dfdm_alias` | `results/analysis/family_robustness_dfdm_alias` | `python -m routing.run_family_robustness --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --n-boot 2000 --ci-seed 0 --baseline-json results/analysis/operating_points_dfdm_alias/operating_points.json --out OUT/family_robustness_dfdm_alias` | family_robustness.json records seeds, fsfm_seed, n_boot and ci_seed; the guard reads the shipped operating points (the committed file it was written against) | 2:00 |
| `family_robustness_tail` | `results/analysis/family_robustness_tail` | `python -m routing.run_tail_family_robustness --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --n-boot 2000 --ci-seed 0 --experts vjepa dinov3 fsfm freq --tail-json OUT/_inputs/tail_guard_dfdm_singleton.json --out OUT/family_robustness_tail` | results.json records seeds, fsfm_seed, n_boot, ci_seed and experts; the Repro block of TAIL_FAMILY_ROBUSTNESS.md (python -m tools.routing.run_tail_family_robustness with Workbench paths) translated to routing.run_tail_family_robustness and results/scores; --tail-json is the stand-in guard reference (see the module notes) | 19:49 |
| `tier1_theorem_k4` | `results/analysis/tier1_theorem_k4` | `python -m routing.run_tier1_theorem --scores-root results/scores --seed 42 --out OUT/tier1_theorem_k4` | tier1_theorem.json records n_videos (43,452, the seed-42 join); seed 42 is the default | 2:55 |
| `winner_ceiling_k4_dfdm_alias` | `results/analysis/winner_ceiling_k4_dfdm_alias` | `python -m routing.run_winner_ceiling --scores-root results/scores --seed 42 --fsfm-seed 42 --experts vjepa dinov3 fsfm freq --protocol lofo --out OUT/winner_ceiling_k4_dfdm_alias` | winner_ceiling.json records protocol and experts; seed 42 is the default (REGEN_ALIAS log: 43,452 videos) | 0:28 |
| `winner_routing_k4_dfdm_alias` | `results/analysis/winner_routing_k4_dfdm_alias` | `python -m routing.run_winner_routing --scores-root results/scores --experts vjepa dinov3 fsfm freq --seed 42 --fsfm-seed 42 --n-boot 2000 --out OUT/winner_routing_k4_dfdm_alias` | winner_routing.json records experts (order kept) and n_boot; seed 42 is the default | 1:05 |
| `multiseed` | `results/analysis/multiseed` | `python -m routing.run_multiseed_summary --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --n-boot 2000 --out OUT/multiseed` | multiseed_summary.json records seeds and experts_by_k; the Markdown header records FSFM s42 and 2000-boot | 2:37 |
| `multiseed_k5` | `results/analysis/multiseed_k5` | `python -m routing.run_multiseed_summary --scores-root results/scores --seeds 42 137 1729 --fsfm-seed 42 --n-boot 2000 --experts vjepa dinov3 fsfm freq xclip --out OUT/multiseed_k5` | multiseed_summary.json records seeds and experts_by_k up to K=5; the Markdown header records 2000-boot | 4:22 |
| `equivalence_dfdm_alias_featprobe` | `results/analysis/equivalence_dfdm_alias_featprobe` | `python -m routing.run_equivalence --scores-root results/scores --analysis-root OUT/_inputs/saved_probe --probe-mode saved --seeds 42 137 1729 --fsfm-seed 42 --n-boot 2000 --ci-seed 0 --probe-c 0.003 --margins 0.0024 0.005 0.01 --out OUT/equivalence_dfdm_alias_featprobe` | equivalence.json records seeds, fsfm_seed, n_boot, ci_seed, probe_C and margins; --probe-mode saved because the features mode needs per-frame features | 0:42 |
| `generality_dfdm_alias` | `results/analysis/generality_dfdm_alias` | `python -m routing.run_generality_summary --root results/analysis/generality_dfdm_alias --out OUT/generality_dfdm_alias` | module usage line (--root the generality directory); reads the shipped feature-probe cells, not scores | 0:00 |
| `generality_dfdm_alias_repro_2026-09-23` | `results/analysis/generality_dfdm_alias_repro_2026-09-23` | `python -m routing.run_generality_summary --root results/analysis/generality_dfdm_alias_repro_2026-09-23 --out OUT/generality_dfdm_alias_repro_2026-09-23` | as generality_dfdm_alias, on the cells of the 2026-09-23 CPU re-fit (the second reference) | 0:00 |
| `feature_probe_multiseed` | `results/probe/feature_probe_dfdm_alias/multiseed` | `python -m routing.feature_probe_summary --probe-dirs results/probe/feature_probe_dfdm_alias/s42 results/probe/feature_probe_dfdm_alias/s137 results/probe/feature_probe_dfdm_alias/s1729 --out OUT/feature_probe_multiseed` | module usage line (--probe-dirs the s42, s137, s1729 cells, in that order: the order of every values list in the shipped JSON); reads the shipped probe cells, not scores | 0:00 |
| `feature_probe_audit_multiseed` | `results/probe/feature_probe_dfdm_alias/audit_multiseed` | `python -m routing.feature_probe_summary --probe-dirs results/probe/feature_probe_dfdm_alias/audit_s42 results/probe/feature_probe_dfdm_alias/audit_s137 results/probe/feature_probe_dfdm_alias/audit_s1729 --out OUT/feature_probe_audit_multiseed` | module usage line (--probe-dirs the s42, s137, s1729 cells, in that order: the order of every values list in the shipped JSON); reads the shipped probe cells, not scores | 0:00 |
| `feature_probe_lomo_multiseed` | `results/probe/feature_probe_dfdm_alias/lomo_multiseed` | `python -m routing.feature_probe_summary --probe-dirs results/probe/feature_probe_dfdm_alias/lomo_s42 results/probe/feature_probe_dfdm_alias/lomo_s137 results/probe/feature_probe_dfdm_alias/lomo_s1729 --out OUT/feature_probe_lomo_multiseed` | module usage line (--probe-dirs the s42, s137, s1729 cells, in that order: the order of every values list in the shipped JSON); reads the shipped probe cells, not scores | 0:00 |
| `feature_probe_nested_multiseed` | `results/probe/feature_probe_dfdm_alias/nested_multiseed` | `python -m routing.feature_probe_summary --probe-dirs results/probe/feature_probe_dfdm_alias/nested_s42 results/probe/feature_probe_dfdm_alias/nested_s137 results/probe/feature_probe_dfdm_alias/nested_s1729 --out OUT/feature_probe_nested_multiseed` | module usage line (--probe-dirs the s42, s137, s1729 cells, in that order: the order of every values list in the shipped JSON); reads the shipped probe cells, not scores | 0:00 |
| `frames64_3seed_verdict` | `results/analysis/generality_dfdm_alias/frames64` | `python -m routing.make_frames64_3seed_verdict --out OUT/frames64_3seed_verdict` | FRAMES64_3SEED_VERDICT.md records the script (make_frames64_3seed_verdict.py); it takes no inputs on the command line and reads the shipped frames64, _anchor_s42_rehost and probe_k3_vdq cells | 0:00 |

## Per file

| shipped file | compared | result |
|---|---|---|
| `results/analysis/operating_points_dfdm_alias/operating_points.json` | 876 leaves | byte-identical |
| `results/analysis/operating_points_dfdm_alias/operating_points.md` | 97 lines | byte-identical |
| `results/analysis/operating_points_dfdm_alias_noffpp/operating_points.json` | 877 leaves | byte-identical |
| `results/analysis/operating_points_dfdm_alias_noffpp/operating_points.md` | 97 lines | byte-identical |
| `results/analysis/operating_points_k5_dfdm_alias/operating_points.json` | 585 leaves | byte-identical |
| `results/analysis/operating_points_k5_dfdm_alias/operating_points.md` | 66 lines | byte-identical |
| `results/analysis/leakage_table_dfdm_alias/leakage_table.json` | 53 leaves | byte-identical |
| `results/analysis/leakage_table_dfdm_alias/leakage_table.md` | 19 lines | byte-identical |
| `results/analysis/leakage_table_dfdm_alias_noffpp/leakage_table.json` | 54 leaves | byte-identical |
| `results/analysis/leakage_table_dfdm_alias_noffpp/leakage_table.md` | 19 lines | byte-identical |
| `results/analysis/leakage_table_k5_dfdm_alias/leakage_table.json` | 38 leaves | byte-identical |
| `results/analysis/leakage_table_k5_dfdm_alias/leakage_table.md` | 17 lines | byte-identical |
| `results/analysis/tail_dfdm_alias/tail_robustness.json` | 124 leaves | byte-identical |
| `results/analysis/tail_dfdm_alias/tail_robustness.md` | 25 lines | byte-identical |
| `results/analysis/tail_dfdm_alias_noffpp/tail_robustness.json` | 125 leaves | byte-identical |
| `results/analysis/tail_dfdm_alias_noffpp/tail_robustness.md` | 25 lines | byte-identical |
| `results/analysis/tail_k5_dfdm_alias/tail_robustness.json` | 142 leaves | byte-identical |
| `results/analysis/tail_k5_dfdm_alias/tail_robustness.md` | 28 lines | byte-identical |
| `results/analysis/perfamily_dfdm_alias/perfamily.json` | 365 leaves | byte-identical |
| `results/analysis/perfamily_dfdm_alias/perfamily_body.tex` | 10 lines | byte-identical |
| `results/analysis/family_robustness_dfdm_alias/family_robustness.json` | 152 leaves | byte-identical |
| `results/analysis/family_robustness_dfdm_alias/family_robustness.md` | 11 lines | byte-identical |
| `results/analysis/family_robustness_tail/TAIL_FAMILY_ROBUSTNESS.md` | 35 lines | byte-identical |
| `results/analysis/family_robustness_tail/results.json` | 188 leaves | equal at 1e-9 apart from ignored fields |
| `results/analysis/tier1_theorem_k4/tier1_theorem.json` | 76 leaves | byte-identical |
| `results/analysis/tier1_theorem_k4/tier1_theorem.md` | 51 lines | byte-identical |
| `results/analysis/winner_ceiling_k4_dfdm_alias/winner_ceiling.json` | 18 leaves | byte-identical |
| `results/analysis/winner_ceiling_k4_dfdm_alias/winner_ceiling.md` | 11 lines | byte-identical |
| `results/analysis/winner_routing_k4_dfdm_alias/winner_routing.json` | 55 leaves | byte-identical |
| `results/analysis/winner_routing_k4_dfdm_alias/winner_routing.md` | 24 lines | byte-identical |
| `results/analysis/multiseed/multiseed_summary.json` | 417 leaves | byte-identical |
| `results/analysis/multiseed/multiseed_summary.md` | 38 lines | byte-identical |
| `results/analysis/multiseed_k5/multiseed_summary.json` | 558 leaves | byte-identical |
| `results/analysis/multiseed_k5/multiseed_summary.md` | 38 lines | byte-identical |
| `results/analysis/equivalence_dfdm_alias_featprobe/equivalence.json` | 66 leaves (in part, see below) | equal at 1e-9 in the compared part |
| `results/analysis/equivalence_dfdm_alias_featprobe/equivalence.md` | 19 lines (in part, see below) | identical in the compared part |
| `results/analysis/generality_dfdm_alias/generality_summary.json` | 240 leaves | byte-identical |
| `results/analysis/generality_dfdm_alias/generality_summary.md` | 25 lines | byte-identical |
| `results/analysis/generality_dfdm_alias_repro_2026-09-23/generality_summary.json` | 240 leaves | byte-identical |
| `results/analysis/generality_dfdm_alias_repro_2026-09-23/generality_summary.md` | 25 lines | byte-identical |
| `results/probe/feature_probe_dfdm_alias/multiseed/feature_probe_multiseed.json` | 97 leaves | byte-identical |
| `results/probe/feature_probe_dfdm_alias/multiseed/feature_probe_multiseed.md` | 15 lines | byte-identical |
| `results/probe/feature_probe_dfdm_alias/audit_multiseed/feature_probe_multiseed.json` | 97 leaves | byte-identical |
| `results/probe/feature_probe_dfdm_alias/audit_multiseed/feature_probe_multiseed.md` | 15 lines | byte-identical |
| `results/probe/feature_probe_dfdm_alias/lomo_multiseed/feature_probe_multiseed.json` | 97 leaves | byte-identical |
| `results/probe/feature_probe_dfdm_alias/lomo_multiseed/feature_probe_multiseed.md` | 15 lines | byte-identical |
| `results/probe/feature_probe_dfdm_alias/nested_multiseed/feature_probe_multiseed.json` | 97 leaves | byte-identical |
| `results/probe/feature_probe_dfdm_alias/nested_multiseed/feature_probe_multiseed.md` | 15 lines | byte-identical |
| `results/evidence/FRAMES64_3SEED_VERDICT.md` | 14 lines | identical apart from ignored lines |
| `results/analysis/generality_dfdm_alias/frames64/frames64_3seed_verdict.json` | 151 leaves | byte-identical |

## Ignored fields

Only fields that record where or when a run happened.

| entry / file | key | reason | shipped | recomputed |
|---|---|---|---|---|
| `family_robustness_tail/results.json` | `check.against` | path of the guard reference file: the shipped run read the pre-correction analysis/tail output in the Workbench, this run reads the stand-in under its output directory | `publication/WACV2027_FuseDontRoute/04_results/routing_archive/wacv_retrain/an...` | `OUT/_inputs/tail_guard_dfdm_singleton.json` |
| `frames64_3seed_verdict/FRAMES64_3SEED_VERDICT.md` | `line 3` | time: the line opens with the generation timestamp (datetime.now()); the anchor kind it also carries is compared in frames64_3seed_verdict.json | Generated 2026-09-24 09:28 by make_frames64_3seed_verdict.py (prereg `PREREG_... | Generated 2026-10-19 23:31 by make_frames64_3seed_verdict.py (prereg `PREREG_... |

## Compared in part

- `equivalence_dfdm_alias_featprobe/equivalence.json`: every key except `probe_minus_invb`; the rest needs features (not shipped): the shipped block was re-fitted from per-frame features of the four experts (source: features, exact percentile bootstrap).
- `equivalence_dfdm_alias_featprobe/equivalence.md`: every line before `## Claim 2`; the rest needs features (not shipped): the shipped block was re-fitted from per-frame features of the four experts (source: features, exact percentile bootstrap).

## Not recomputed

| output | needs | what a recompute would take |
|---|---|---|
| `feature_probe_dfdm_alias (per-seed cells)` | needs features (not shipped) | results/probe: per-frame features.npz of the four experts per seed; python -m routing.run_feature_probe --features-root FEATURES --experts dinov3--32FA_s<seed> vjepa--32FC_s<seed> freq--32FA_s<seed> fsfm--32FA_s42 --n-boot 1000 --seed 0, with --nested (nested_*), --fold-mode family --eval-mode manip (audit_*) or --lomo (lomo_*) as each JSON records. The four *multiseed summaries over these cells are recomputed (entries above). |
| `content_router` | needs features (not shipped) | per-video X-CLIP features (per_dataset/*/features.npz of xclip--32XC_s42). Recorded Repro line, translated: python -m routing.run_content_router --scores-root results/scores --gate-features <xclip--32XC_s42 with features> --seeds 42 137 1729 --fsfm-seed 42 --n-boot 2000 --out OUT/content_router |
| `equivalence_dfdm_alias_featprobe (probe_minus_invb)` | needs features (not shipped) | the same features as feature_probe_dfdm_alias; with them, run_equivalence --probe-mode features --features-root FEATURES recomputes the block. The gate-minus-mean block is recomputed (entry above). |
| `generality_dfdm_alias (probe cells, dataaxis, frames64 cells)` | needs features (not shipped) | each probe_<subset>_<protocol>_s<seed>, dataaxis and frames64 cell is a run_feature_probe output (python -m routing.run_feature_probe --features-root FEATURES --experts dinov3--32FA_s<seed> vjepa--32FC_s<seed> freq--32FA_s<seed> fsfm--32FA_s42 --n-boot 1000 --seed 0, subset and modes as each JSON records; frames64 on the 64-frame features). The summaries over the shipped cells and frames64_3seed_verdict.json are recomputed (entries above). |
| `generality_dfdm_alias_repro_2026-09-23 (probe cells)` | needs features (not shipped) | as generality_dfdm_alias; see the second-reference section. |
| `efficiency` | needs GPU timing | results/efficiency/results.json: python -m routing.run_efficiency on a GPU with the expert checkpoints and the Workbench model code (src.configs, src.lightning); wall-clock timings are not reproducible to 1e-9. |

`run_generality_figures` writes figures only, and none ship under `results/`; `src/figures/make_figures.py` redraws them from `results/analysis/generality_dfdm_alias`.

## Second reference: `generality_dfdm_alias_repro_2026-09-23`

This directory is the 2026-09-23 CPU re-fit of the generality grid from the per-frame features (`results/evidence/generality_repro_verdict_2026-09-23.md`). It holds the same probe cells as the archive; against the archive's: 48 of 48 equal at 1e-9, 48 of 48 byte-identical in both JSON and Markdown. Its summary is recomputed from its own cells by the entry above, as the archive's is from the archive's cells.

So the probe cells, which Tier A cannot re-fit without features, were re-fitted once from the features and came back exactly; the summaries over them are recomputed here from both trees.

