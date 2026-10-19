# Provenance of the vendored analysis code

Copied from the Deepfake Workbench, directory `tools/routing/` (live tree, not the paper folder's `03_source_code`
snapshot), at Workbench commit `5c3c71f6e92979a7545a4fda3aa1d3f3aa5b0409` (the camera-ready commit; it contains the
DFDM-to-CDF alias and `--exclude-family`, added in `ebc73a92`).

## Files (25 modules, 1 test-only helper, 18 test files; three more scripts below)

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
   `results/analysis/...`, `results/probe/...` for inputs and `output/<name>` for outputs (see the last section).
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
5. `test_run_efficiency.py::test_expert_config_paths_exist` skips when the Workbench `configs/` directory is absent,
   with the reason that it needs that directory, which this repository does not include.
6. Two strings written into regenerated markdown still name Workbench paths and the
   `tools.routing` module: the `Repro:` line of `run_content_router` and the command block of
   `run_tail_family_robustness`. They are kept verbatim so regenerated files equal the archived ones; they are not
   commands to run from this repository.
   `test_tail_family_robustness` asserts the latter.
7. `run_efficiency` imports `src.configs` and `src.lightning` (Workbench model code) inside GPU-only functions. They are
   not vendored; that path needs the Workbench.

## Three scripts from outside `tools/routing/`

Added later so that every shipped output has a released producer. Each is the Workbench file as it stands at the
camera-ready commit `5c3c71f6` (unchanged since the commit named here), with the same kind of edits as above.

| file | Workbench path | last commit touching it | writes |
|---|---|---|---|
| `run_operating_points_k5.py` | `publication/WACV2027_FuseDontRoute/03_source_code/routing/run_operating_points_k5.py` | `cb21ead49b722a51c33947d016ce1439850bf092` | `operating_points_k5_dfdm_alias` |
| `feature_probe_summary.py` | `tools/routing/feature_probe_summary.py` | `e73b3c3699edd99b229732c23c9ff9acb47c4f1d` | the four `results/probe/feature_probe_dfdm_alias/*multiseed/feature_probe_multiseed.{json,md}` |
| `make_frames64_3seed_verdict.py` | `publication/WACV2027_FuseDontRoute/revision/make_frames64_3seed_verdict.py` | `8f4d26b1fdc3474b2f8a60893c4c74a8d5a38ff8` | `generality_dfdm_alias/frames64/frames64_3seed_verdict.json` and `results/evidence/FRAMES64_3SEED_VERDICT.md` |

Edits:

- `run_operating_points_k5.py`: the import `tools.routing` became `routing`; the usage block uses `results/` paths;
  when no `--out` is given it passes `--out output/operating_points_k5_dfdm_alias` to `run_operating_points.main()`
  (whose own default is the four-expert directory). Its five-expert override of `CANON` is unchanged.
- `feature_probe_summary.py`: usage block only (`routing.feature_probe_summary`, `results/probe/...` paths). `--out`
  stays required.
- `make_frames64_3seed_verdict.py`: the repository root is `parents[2]` and the analysis root `results/analysis`; the
  two hard-coded output paths (the Workbench `revision/FRAMES64_3SEED_VERDICT.md` and the JSON inside the archive's
  `frames64/`) became one `--out` directory, default `output/frames64_3seed_verdict`; docstring paths point at
  `results/evidence/`, and a host name was dropped from a docstring line. The `Driver:` line still names the Workbench
  driver, which is not shipped. Its Markdown carries the run time (`Generated ...`).
- `test_repo_wiring.py` checks the default output of the first and third.

## Commits behind the archived outputs

- DFDM alias rerun (2026-07-11): the `*_dfdm_alias` analysis directories; record in `results/evidence/DFDM_ALIAS_RERUN_2026-07-11.md`.
- `ebc73a92` (2026-10-19): `--exclude-family`; with `b4e4903c` (FF++-excluded results and verdict; pre-registration `3f582e75`)
  it produced the `*_noffpp` outputs.
- `4a487d79` (2026-08-12): content router and tail grouping robustness; `32b0838b`: 12-unit tail, winner and family
  robustness numbers.
- 64-frame three-seed verdict: `a8555d9a` (2026-09-24); pre-registration `7e326a7d`/`8f4d26b1`.
- Camera-ready text: `5c3c71f6`.

## Comment and docstring edits

None of these edits changes a code line or a string literal; each touches a comment or a docstring only.

- Em dashes. U+2014 was replaced by ASCII punctuation in comments and docstrings of `run_operating_points.py` (two
  comment lines), `run_operating_points_k5.py` (the module docstring) and `make_frames64_3seed_verdict.py` (the module
  docstring). The two string literals of `make_frames64_3seed_verdict.py` that write U+2014 into
  `FRAMES64_3SEED_VERDICT.md` are kept, so the shipped evidence still matches byte for byte; `uv run python
  src/reproduce.py --only frames64_3seed_verdict` confirms it.
- Usage lines that wrote into `results/`. The `--out` of the module-docstring usage block now names `output/<name>`
  instead of the shipped directory, so that a command copied from a docstring cannot overwrite archived evidence:
  `feature_probe_summary.py` (`output/feature_probe_dfdm_alias/multiseed`), `run_family_robustness.py`
  (`output/family_robustness_dfdm_alias`), `run_operating_points_k5.py` (`output/operating_points_k5_dfdm_alias`),
  `run_equivalence.py` (`output/equivalence_dfdm_alias_featprobe`), `run_feature_probe.py`
  (`output/feature_probe_dfdm_alias`), `run_efficiency.py` (`output/efficiency`), `run_content_router.py`
  (`output/content_router`) and `run_tail_family_robustness.py` (`output/family_robustness_tail`).
- Notes on the paper's revision history. Identifiers of the comments the paper received, and paraphrases of what they
  asked, were removed from docstrings and comments, and the technical description kept: the module docstrings of `run_content_router.py` (first line and
  the sentence after it), `run_tail_family_robustness.py` (first line and the sentence on the question it answers),
  `run_winner_routing.py` (one sentence), `run_family_robustness.py` (the opening question and the finer-grouping
  bullet), `run_multiseed_summary.py` (the list of metrics), `run_efficiency.py` and `make_frames64_3seed_verdict.py`
  (first lines), the comment above `CI_PAIRS` in `run_operating_points.py`, and the module docstrings of
  `test_content_router.py`, `test_multiseed_summary.py` and `test_tier0_stats.py`. The string literals that write the
  same identifiers into regenerated Markdown (the title lines of `run_content_router.py` and
  `run_tail_family_robustness.py`) are unchanged, so regenerated outputs still equal the shipped ones; `uv run python
  src/reproduce.py --only family_robustness_tail` confirms it for the second (the first needs features).
