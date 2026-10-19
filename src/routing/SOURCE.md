# Provenance of the vendored analysis code

Copied from the Deepfake Workbench, directory `tools/routing/` (live tree, not the paper folder's `03_source_code`
snapshot), at Workbench commit `5c3c71f6e92979a7545a4fda3aa1d3f3aa5b0409` (the camera-ready commit; it contains the
DFDM-to-CDF alias and `--exclude-family`, added in `ebc73a92`).

## Files (25 modules, 1 test-only helper, 18 test files)

Entry points named by the paper: `run_operating_points`, `run_leakage_table`, `run_tail_robustness`,
`make_perfamily_table`, `run_family_robustness`, `run_tail_family_robustness`, `run_equivalence`,
`run_content_router`, `run_multiseed_summary`, `run_generality_summary`, `run_generality_figures`, `run_efficiency`,
`run_tier1_theorem`, `run_feature_probe`, plus `run_winner_ceiling` and `run_winner_routing` (they write
`winner_ceiling_k4_dfdm_alias` and `winner_routing_k4_dfdm_alias`).

Import closure (found by an AST import walk): `calibration`, `io_join`, `metrics`, `oracle`, `router_n`, `splits`,
`tier0_stats`, `tier1_oracle_theorem`, and `__init__`. `router.py` is not imported by any entry point; it is copied
only because `test_router_n.py` pins `router_n` (K=2) to it.

Tests copied beside the code: `test_calibration`, `test_content_router`, `test_exclude_family`, `test_feature_probe`,
`test_io_join`, `test_leakage_table`, `test_make_perfamily_table`, `test_metrics`, `test_multiseed_summary`,
`test_operating_points`, `test_oracle`, `test_router_n`, `test_run_efficiency`, `test_splits`,
`test_tail_family_robustness`, `test_tail_robustness`, `test_tier0_stats`, `test_tier1_oracle_theorem`.
`test_repo_wiring.py` is new.

## Edits (no logic changes)

1. Imports: `from tools.routing[.x] import ...` became `from routing[.x] import ...` (mechanical; the package is
   imported from `src/`).
2. Module-docstring usage lines: `tools.routing` became `routing`, and the Workbench paths became `results/scores`,
   `results/analysis/...`, `results/probe/...`.
3. Default paths resolve from `Path(__file__).resolve().parents[2]` (the repository root).
   Inputs (read-only) point at shipped files: scores at `results/scores`; `--baseline-json`/`--in` at
   `results/analysis/operating_points_dfdm_alias/operating_points.json`; `--tail-json` at
   `results/analysis/tail_dfdm_alias/tail_robustness.json`. Features default to `results/features` (not shipped).
   Default outputs go to `output/<directory name>` (git-ignored), never into `results/`, so a run without `--out`
   cannot overwrite archived evidence: `output/operating_points_dfdm_alias`, `output/tail_dfdm_alias`,
   `output/multiseed`, `output/perfamily_dfdm_alias`, `output/family_robustness_dfdm_alias`,
   `output/family_robustness_tail`, `output/tier1_theorem_k4`, `output/content_router`,
   `output/feature_probe_dfdm_alias`, `output/efficiency`. `test_repo_wiring.py` pins this.
4. `run_efficiency.py`: the self-relaunch module name `tools.routing.run_efficiency` became `routing.run_efficiency`.
5. `test_run_efficiency.py::test_expert_config_paths_exist` skips when the Workbench `configs/` directory is absent.
6. Note for README/MANIFEST: two strings written into regenerated markdown still name Workbench paths and the
   `tools.routing` module: the `Repro:` line of `run_content_router` and the command block of
   `run_tail_family_robustness`. They are kept verbatim so regenerated files equal the archived ones; they are not
   commands to run from this repository. In detail, these two strings (the `Repro:` line of `run_content_router` and the command block
   of `run_tail_family_robustness`) keep their Workbench text, so regenerated markdown equals the archived markdown.
   `test_tail_family_robustness` asserts the latter.
7. `run_efficiency` imports `src.configs` and `src.lightning` (Workbench model code) inside GPU-only functions. They are
   not vendored; that path needs the Workbench.

## Commits behind the archived outputs

- DFDM alias rerun (2026-07-11): the `*_dfdm_alias` analysis directories; record in `results/evidence/DFDM_ALIAS_RERUN_2026-07-11.md`.
- `ebc73a92` (2026-10-19): `--exclude-family`; with `b4e4903c` (FF++-excluded results and verdict; pre-registration `3f582e75`)
  it produced the `*_noffpp` outputs.
- `4a487d79` (2026-08-12): content router and tail grouping robustness; `32b0838b`: 12-unit tail, winner and family
  robustness numbers.
- 64-frame three-seed verdict: `a8555d9a` (2026-09-24); pre-registration `7e326a7d`/`8f4d26b1`.
- Camera-ready text: `5c3c71f6`.
