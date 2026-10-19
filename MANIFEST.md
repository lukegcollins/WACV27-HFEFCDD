# MANIFEST

This file maps every table and figure of the paper, and its inline numbers, to the command that produces it, the artefact it reads or writes, and whether it can be regenerated from what this repository ships. Paths are relative to the repository root, and every command is run from there. Each label is followed by the number printed in the paper (Table 3, Figure 2) or in the supplementary (Table S3, Figure S3).

Status values:

| Status | Meaning |
|---|---|
| regenerates from shipped outputs | Run the command from the root; it prints the element from the analysis outputs shipped in `results/`. Where the status goes on to say that recomputation needs features, the shipped output itself rests on per-frame feature cells that are not shipped. |
| recomputes from shipped scores (Tier A) | The analysis output is recomputed from `results/scores` with the released code and compared with the shipped file (`src/reproduce.py`). Used only for outputs that `results/REPRODUCE_REPORT.md` lists as recomputed. |
| needs features (not shipped) | A recompute needs per-frame features, which are not shipped. The output ships as recorded. |
| typed from `<file>` | The paper's table is typed from the named shipped file, and the command prints it from there. |
| static (TikZ in the paper source) | The figure is a TikZ drawing with no data behind it. It ships cropped from the camera-ready PDF. |
| needs a GPU | A re-measurement needs a GPU. The output ships as recorded. |

`src/test_manifest.py` runs every command below from the repository root with `MPLBACKEND=Agg` and `SOURCE_DATE_EPOCH=0` and checks that the tracked files are unchanged afterwards. It skips, with a reason, the commands that need features or release files, the commands that need `poppler-utils` and `ghostscript` when those are missing, and every Tier A command that recomputes (the full run takes about 70 minutes of CPU).

## 1. Main text

Rows are in the order of the paper.

| Label | What it shows | Script | Artefact | Status |
| --- | --- | --- | --- | --- |
| fig:protocols (Figure 1) | Protocols and their leakage | `uv run python src/figures/make_figures.py` | `figures/fig1_protocols.pdf`, `.png`, cropped from `pdfs/paper.pdf` page 5 | static (TikZ in the paper source) |
| tab:main (Table 1) | Combiner comparison under honest LOFO: single experts and fusion rules, macro and micro AUC, pAUC, TPR at 1% FPR and Brier | `uv run python src/tables/main_tables.py table1` | `results/analysis/operating_points_dfdm_alias/operating_points.json` (LOFO block), `results/analysis/perfamily_dfdm_alias/perfamily.json`, `results/probe/feature_probe_dfdm_alias/multiseed/feature_probe_multiseed.json` (feature-fusion row) | regenerates from shipped outputs; the feature-fusion row rests on probe cells that need features (not shipped) |
| tab:perfamily (Table 2) | Per-family cross-dataset video AUC under LOFO, three-seed mean | `uv run python src/tables/main_tables.py table2` | `results/analysis/perfamily_dfdm_alias/perfamily.json` | regenerates from shipped outputs |
| tab:ladder (Table 3) | The leakage ladder: gate minus mean fusion (routing) and INV-B minus mean fusion (calibration), by protocol | `uv run python src/tables/main_tables.py table3` | `results/analysis/leakage_table_dfdm_alias/leakage_table.json` | regenerates from shipped outputs |
| tab:tail (Table 4) | The tail: all-wrong rate, worst-family AUC, AURC and TPR at 1% FPR, INV-B against the best single expert | `uv run python src/tables/main_tables.py table4` | `results/analysis/tail_dfdm_alias/tail_robustness.json` | regenerates from shipped outputs |
| fig:2x2 (Figure 2) | The feature-fusion artefact is a main effect of fold granularity: the 2x2 over fold and evaluation | `uv run python src/figures/make_figures.py` | `figures/fig2_generality.pdf`, `.png`; reads `results/analysis/generality_dfdm_alias` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |

## 2. Supplementary

Rows are in the order of the supplementary.

| Label | What it shows | Script | Artefact | Status |
| --- | --- | --- | --- | --- |
| fig:supp_pipelines (Figure S1) | The three combiner families | `uv run python src/figures/make_figures.py` | `figures/figS1_pipelines.pdf`, `.png`, cropped from `pdfs/supplementary.pdf` page 2 | static (TikZ in the paper source) |
| fig:supp_leakage (Figure S2) | Two evaluation-leakage mechanisms and how LOFO removes both | `uv run python src/figures/make_figures.py` | `figures/figS2_leakage.pdf`, `.png`, cropped from `pdfs/supplementary.pdf` page 2 | static (TikZ in the paper source) |
| tab:supp_theorem (Table S1) | Corner-theorem evidence, K=4 | `uv run python src/tables/supp_tables.py S1` | `results/analysis/tier1_theorem_k4/tier1_theorem.json`, `results/analysis/winner_ceiling_k4_dfdm_alias/winner_ceiling.json`, `results/analysis/winner_routing_k4_dfdm_alias/winner_routing.json`, `results/analysis/operating_points_dfdm_alias/operating_points.json` | regenerates from shipped outputs |
| tab:supp_2x2 (Table S2) | Feature-fusion leakage decompositions, probe minus INV-B, grand mean over expert subsets and seeds | `uv run python src/tables/supp_tables.py S2` | `results/analysis/generality_dfdm_alias/generality_summary.json`, `results/probe/feature_probe_dfdm_alias/multiseed/` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| fig:supp_bars (Figure S3) | Probe minus INV-B by expert subset and protocol | `uv run python src/figures/make_figures.py` | `figures/figS3_bars.pdf`, `.png`; reads `results/analysis/generality_dfdm_alias` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| tab:supp_familyrobust (Table S3) | LOFO robustness to alternative family definitions: macro-AUC deltas against mean fusion | `uv run python src/tables/supp_tables.py S3` | `results/analysis/family_robustness_dfdm_alias/family_robustness.json` | regenerates from shipped outputs |
| tab:supp_tailfamilyrobust (Table S4) | Tail behaviour under alternative family definitions | `uv run python src/tables/supp_tables.py S4` | `results/analysis/family_robustness_tail/results.json` | regenerates from shipped outputs |
| tab:supp_ffppexcluded (Table S5) | FF++ excluded from evaluation (eleven families) | `uv run python src/tables/supp_tables.py S5` | the `_noffpp` outputs of `leakage_table`, `tail` and `operating_points` under `results/analysis/`, beside the twelve-family ones; verdict in `results/evidence/FFPP_EXCLUDED_VERDICT.md` | regenerates from shipped outputs |
| tab:supp_efficiency (Table S6) | Per-video inference cost as scored (32 frames, one GPU) | `uv run python src/tables/supp_tables.py S6` | `results/efficiency/results.json` | typed from `results/efficiency/results.json` |

## 3. Inline numbers

The numbers quoted in the paper's text. `src/fixtures/paper/inline.csv` holds the printed values, and `src/fixtures/paper/inline_sources.csv` names, for each, the shipped file and the expression that evaluates it. One command prints them all: each line gives the section, the claim and the evaluated values.

| Label | What it shows | Script | Artefact | Status |
| --- | --- | --- | --- | --- |
| inline: `abstract` | Abstract (6 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/generality_dfdm_alias`, `results/analysis/tail_dfdm_alias` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| inline: `main:setup` | Setup (4 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/family_robustness_dfdm_alias`, `results/scores`, `results/analysis/operating_points_dfdm_alias` | regenerates from shipped outputs |
| inline: `main:method` | Method (10 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/tier1_theorem_k4`, `results/analysis/winner_ceiling_k4_dfdm_alias`, `results/analysis/winner_routing_k4_dfdm_alias`, `results/analysis/operating_points_dfdm_alias`, `results/efficiency/results.json` | regenerates from shipped outputs |
| inline: `main:results` | Results (3 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/perfamily_dfdm_alias`, `results/analysis/operating_points_dfdm_alias` | regenerates from shipped outputs |
| inline: `main:noauc` | Sec. 5 text: gate and feature-fusion equivalence checks (12 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/leakage_table_dfdm_alias`, `results/analysis/equivalence_dfdm_alias_featprobe`, `results/analysis/content_router`, `results/probe/feature_probe_dfdm_alias` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| inline: `main:2x2` | Analysis: the 2x2 (3 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/generality_dfdm_alias`, `results/probe/feature_probe_dfdm_alias` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| inline: `main:ladder` | Analysis: the ladder (3 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/generality_dfdm_alias`, `results/probe/feature_probe_dfdm_alias` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| inline: `main:generality` | Generality sweep (7 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/generality_dfdm_alias`, `results/analysis/equivalence_dfdm_alias_featprobe` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| inline: `main:ffpp` | FF++ excluded (1 number) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/leakage_table_dfdm_alias_noffpp` | regenerates from shipped outputs |
| inline: `main:tail` | Tail (12 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/tail_dfdm_alias`, `results/analysis/tail_k5_dfdm_alias`, `results/analysis/leakage_table_k5_dfdm_alias` | regenerates from shipped outputs |
| inline: `supp:theorem` | Supplementary: corner theorem (12 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/tier1_theorem_k4`, `src/fixtures/paper/tableS1.csv`, `results/analysis/winner_routing_k4_dfdm_alias`, `results/analysis/multiseed_k5`, `results/analysis/operating_points_dfdm_alias` | regenerates from shipped outputs |
| inline: `supp:proof` | Supplementary: proof numbers (3 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/operating_points_dfdm_alias`, `results/analysis/tier1_theorem_k4` | regenerates from shipped outputs |
| inline: `supp:equivalence` | Supplementary: equivalence tests (13 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/equivalence_dfdm_alias_featprobe`, `results/analysis/leakage_table_dfdm_alias` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| inline: `supp:2x2` | Supplementary: leakage decompositions (9 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/probe/feature_probe_dfdm_alias`, `results/analysis/generality_dfdm_alias`, `results/analysis/leakage_table_dfdm_alias`, `results/analysis/family_robustness_tail` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| inline: `supp:contentrouter` | Supplementary: content router (10 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/content_router`, `results/analysis/winner_ceiling_k4_dfdm_alias` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| inline: `supp:familyrobust` | Supplementary: family robustness (4 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/family_robustness_dfdm_alias` | regenerates from shipped outputs |
| inline: `supp:tailfamilyrobust` | Supplementary: tail family robustness (2 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/family_robustness_tail` | regenerates from shipped outputs |
| inline: `supp:ffppexcluded` | Supplementary: FF++-excluded check (15 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/tail_dfdm_alias_noffpp`, `results/analysis/leakage_table_dfdm_alias_noffpp`, `results/analysis/leakage_table_dfdm_alias`, `results/analysis/operating_points_dfdm_alias` | regenerates from shipped outputs |
| inline: `supp:tailk5` | Supplementary: fifth expert (20 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/tail_k5_dfdm_alias`, `results/analysis/tail_dfdm_alias`, `results/analysis/leakage_table_k5_dfdm_alias`, `results/analysis/multiseed_k5`, `results/analysis/operating_points_dfdm_alias`, `results/analysis/operating_points_k5_dfdm_alias` | regenerates from shipped outputs |
| inline: `supp:generalityscope` | Supplementary: generality scope (3 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/analysis/generality_dfdm_alias` | regenerates from shipped outputs; recomputation of the probe-derived values needs features (not shipped) |
| inline: `supp:efficiency` | Supplementary: efficiency (11 numbers) | `uv run python src/tables/supp_tables.py inline` | `results/efficiency/results.json` | typed from `results/efficiency/results.json` |

Rows that carry no file in the Artefact column state a configuration fact of the testbed, typed in the paper. One value is a recorded constant, not a recomputed one: the pre-audit seed-42 probe figure of the generality section, read from the `anchors` block of `equivalence.json` (see the notes below).

## 4. Shipped outputs and Tier A

`src/reproduce.py` runs a released entry point on `results/scores` (or on the shipped feature-probe cells where the status says so) and compares every file of the shipped output with the recomputed one. In the recorded run (`results/REPRODUCE_REPORT.md`), 50 files across 25 entries were equal at absolute tolerance 1e-9, 46 of them byte for byte. Run one entry with `--only <entry>`; the full run takes about 70 minutes of CPU. Rows below are in the order of the report.

| Label | What it shows | Script | Artefact | Status |
| --- | --- | --- | --- | --- |
| `operating_points_dfdm_alias` | Operating points, twelve families: the combiners under crossfit, LODO and LOFO; feeds Tables 1 and S1 | `uv run python src/reproduce.py --only operating_points_dfdm_alias` | `results/analysis/operating_points_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `operating_points_dfdm_alias_noffpp` | Operating points without FF++; feeds Table S5 | `uv run python src/reproduce.py --only operating_points_dfdm_alias_noffpp` | `results/analysis/operating_points_dfdm_alias_noffpp` | recomputes from shipped scores (Tier A) |
| `operating_points_k5_dfdm_alias` | Operating points with the fifth expert (K=5); feeds supplementary fifth-expert numbers | `uv run python src/reproduce.py --only operating_points_k5_dfdm_alias` | `results/analysis/operating_points_k5_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `leakage_table_dfdm_alias` | Leakage table, twelve families; feeds Table 3 | `uv run python src/reproduce.py --only leakage_table_dfdm_alias` | `results/analysis/leakage_table_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `leakage_table_dfdm_alias_noffpp` | Leakage table without FF++; feeds Table S5 | `uv run python src/reproduce.py --only leakage_table_dfdm_alias_noffpp` | `results/analysis/leakage_table_dfdm_alias_noffpp` | recomputes from shipped scores (Tier A) |
| `leakage_table_k5_dfdm_alias` | Leakage table, K=5; feeds fifth-expert numbers | `uv run python src/reproduce.py --only leakage_table_k5_dfdm_alias` | `results/analysis/leakage_table_k5_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `tail_dfdm_alias` | Tail robustness, twelve families; feeds Table 4 | `uv run python src/reproduce.py --only tail_dfdm_alias` | `results/analysis/tail_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `tail_dfdm_alias_noffpp` | Tail robustness without FF++; feeds Table S5 | `uv run python src/reproduce.py --only tail_dfdm_alias_noffpp` | `results/analysis/tail_dfdm_alias_noffpp` | recomputes from shipped scores (Tier A) |
| `tail_k5_dfdm_alias` | Tail robustness, K=5; feeds fifth-expert numbers | `uv run python src/reproduce.py --only tail_k5_dfdm_alias` | `results/analysis/tail_k5_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `perfamily_dfdm_alias` | Per-family AUC; feeds Table 2 and the single-expert rows of Table 1 | `uv run python src/reproduce.py --only perfamily_dfdm_alias` | `results/analysis/perfamily_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `family_robustness_dfdm_alias` | LOFO under alternative family definitions; feeds Table S3 | `uv run python src/reproduce.py --only family_robustness_dfdm_alias` | `results/analysis/family_robustness_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `family_robustness_tail` | Tail under alternative family definitions; feeds Table S4 | `uv run python src/reproduce.py --only family_robustness_tail` | `results/analysis/family_robustness_tail` | recomputes from shipped scores (Tier A) |
| `tier1_theorem_k4` | Pooled corner-theorem rows, K=4; feeds Table S1 | `uv run python src/reproduce.py --only tier1_theorem_k4` | `results/analysis/tier1_theorem_k4` | recomputes from shipped scores (Tier A) |
| `winner_ceiling_k4_dfdm_alias` | Winner predictability; feeds Table S1 | `uv run python src/reproduce.py --only winner_ceiling_k4_dfdm_alias` | `results/analysis/winner_ceiling_k4_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `winner_routing_k4_dfdm_alias` | Hard routing of the predicted winner; feeds Table S1 | `uv run python src/reproduce.py --only winner_routing_k4_dfdm_alias` | `results/analysis/winner_routing_k4_dfdm_alias` | recomputes from shipped scores (Tier A) |
| `multiseed` | Cross-seed crossfit and LODO summaries; feeds calibration win and Brier by number of experts | `uv run python src/reproduce.py --only multiseed` | `results/analysis/multiseed` | recomputes from shipped scores (Tier A) |
| `multiseed_k5` | Cross-seed summaries up to K=5; feeds fifth-expert numbers | `uv run python src/reproduce.py --only multiseed_k5` | `results/analysis/multiseed_k5` | recomputes from shipped scores (Tier A) |
| `equivalence_dfdm_alias_featprobe` | Equivalence tests (TOST) and minimum detectable effects; feeds TOST numbers of Sec. 5 | `uv run python src/reproduce.py --only equivalence_dfdm_alias_featprobe` | `results/analysis/equivalence_dfdm_alias_featprobe` | recomputes from shipped scores (Tier A) for the gate-minus-mean block; the probe-minus-INV-B block needs features (not shipped) |
| `generality_dfdm_alias` | Generality summary; feeds Table S2, Figure 2 and Figure S3 | `uv run python src/reproduce.py --only generality_dfdm_alias` | `results/analysis/generality_dfdm_alias` | recomputes from shipped scores (Tier A): the summary, recomputed from the shipped probe cells (the cells need features, not shipped) |
| `generality_dfdm_alias_repro_2026-09-23` | Generality summary, CPU re-fit (second reference); feeds a cross-check of Figure 2 | `uv run python src/reproduce.py --only generality_dfdm_alias_repro_2026-09-23` | `results/analysis/generality_dfdm_alias_repro_2026-09-23` | recomputes from shipped scores (Tier A): the summary, recomputed from the shipped probe cells (the cells need features, not shipped) |
| `feature_probe_multiseed` | Feature-probe multi-seed summary; feeds the feature-fusion row of Table 1 and the LOFO fold of Table S2 | `uv run python src/reproduce.py --only feature_probe_multiseed` | `results/probe/feature_probe_dfdm_alias/multiseed` | recomputes from shipped scores (Tier A): the summary, recomputed from the shipped probe cells (the cells need features, not shipped) |
| `feature_probe_audit_multiseed` | Feature-probe summary, audit cells; feeds generality sweep | `uv run python src/reproduce.py --only feature_probe_audit_multiseed` | `results/probe/feature_probe_dfdm_alias/audit_multiseed` | recomputes from shipped scores (Tier A): the summary, recomputed from the shipped probe cells (the cells need features, not shipped) |
| `feature_probe_lomo_multiseed` | Feature-probe summary, LOMO cells; feeds generality sweep | `uv run python src/reproduce.py --only feature_probe_lomo_multiseed` | `results/probe/feature_probe_dfdm_alias/lomo_multiseed` | recomputes from shipped scores (Tier A): the summary, recomputed from the shipped probe cells (the cells need features, not shipped) |
| `feature_probe_nested_multiseed` | Feature-probe summary, nested-C cells; feeds tuned-probe check | `uv run python src/reproduce.py --only feature_probe_nested_multiseed` | `results/probe/feature_probe_dfdm_alias/nested_multiseed` | recomputes from shipped scores (Tier A): the summary, recomputed from the shipped probe cells (the cells need features, not shipped) |
| `frames64_3seed_verdict` | Three-seed 64-frame verdict; feeds frame-count check | `uv run python src/reproduce.py --only frames64_3seed_verdict` | `results/analysis/generality_dfdm_alias/frames64` | recomputes from shipped scores (Tier A): the summary, recomputed from the shipped probe cells (the cells need features, not shipped) |

Not recomputed by Tier A (the report gives what a recompute would take):

| Label | What it shows | Script | Artefact | Status |
| --- | --- | --- | --- | --- |
| `feature_probe_dfdm_alias` per-seed cells | Feature-probe cells for every seed and variant | none; recipe in `results/REPRODUCE_REPORT.md` | `results/probe/feature_probe_dfdm_alias/` | needs features (not shipped) |
| `content_router` | The X-CLIP content-router check | none; recipe in `results/REPRODUCE_REPORT.md` | `results/analysis/content_router/` | needs features (not shipped) |
| `equivalence_dfdm_alias_featprobe` probe-minus-INV-B block | Feature fusion against INV-B in the equivalence output | none; recipe in `results/REPRODUCE_REPORT.md` | `results/analysis/equivalence_dfdm_alias_featprobe/` | needs features (not shipped) |
| `generality_dfdm_alias` cells | Probe, data-axis and 64-frame cells of the generality sweep and its CPU re-fit | none; recipe in `results/REPRODUCE_REPORT.md` | `results/analysis/generality_dfdm_alias/`, `results/analysis/generality_dfdm_alias_repro_2026-09-23/` | needs features (not shipped) |
| `efficiency` | GPU timing behind Table S6 | none; `routing.run_efficiency` on a GPU with the Workbench model code | `results/efficiency/results.json` | needs a GPU; typed into Table S6 |

## 5. Notes on what regenerates

- **What the tables print.** `main_tables.py` and `supp_tables.py` do formatting only: every cell is read from a shipped JSON file and rounded to the paper's precision. The arithmetic is limited to the change from an AUC-scale difference to percentage points, a sign flip where the paper prints the opposite difference (AURC), and the means and sums the table rows state. `src/tables/test_main_tables.py` and `src/tables/test_supp_tables.py` compare every printed cell with the fixtures in `src/fixtures/paper/`, which are typed from the camera-ready.
- **Camera-ready outputs only.** Only the `*_dfdm_alias` and `*_dfdm_alias_noffpp` analysis outputs ship (DFDM grouped with Celeb-DF, twelve held-out units). The undecorated pre-correction directories are not shipped; `CORRECTIONS.md` says why.
- **Two readings of equivalence.** Gate against mean fusion at LOFO is a certified equivalence: the two one-sided tests (TOST) pass at a 0.5 pp margin (p 0.002), and the minimum detectable effect is 0.39 pp. Feature fusion is never called a tie: its difference from INV-B at honest folds is not significant in any seed, and the per-seed minimum detectable effect (1.9 to 2.5 pp) is larger than the difference.
- **`equivalence.json` note.** The shipped `results/analysis/equivalence_dfdm_alias_featprobe/equivalence.json` has, under `probe_minus_invb.summary.note`, a sentence ending "Significant at seed 42 only". That sentence is fixed text in `run_equivalence.py` and refers to the pre-audit grouping (seed-42 delta +0.96 pp). The computed `n_sig_seeds` beside it is 0 under the camera-ready grouping (seed-42 delta +0.70 pp, interval spanning zero), which is what the paper reports. Read `n_sig_seeds`, not the note. The output is shipped as recorded.
- **Strings that name the Workbench.** Two strings written into regenerated Markdown still name Workbench paths and the old module name: the `Repro:` line of the content-router output and the command block of `TAIL_FAMILY_ROBUSTNESS.md`. They are kept so that the regenerated files equal the archived ones, and they are not commands to run from this repository (`src/routing/SOURCE.md`, item 6).
- **Stand-in guard reference.** `run_tail_family_robustness` first checks its DFDM-singleton row against a committed tail output. That reference was the pre-correction tail output, which does not ship, so Tier A uses the shipped DFDM-singleton row as the stand-in; the one field that records the path of the reference is the only ignored field of that entry (`results/REPRODUCE_REPORT.md`).
- **Not recomputed.** The feature-probe cells, the content router, the probe block of the equivalence output and the cells of the generality sweep need per-frame features that are not shipped; the 64-frame verdict and every `*multiseed` summary are recomputed from the shipped cells. Table S6 is a GPU timing, typed from `results/efficiency/results.json`.
- **Figure tools.** `src/figures/make_figures.py` needs `poppler-utils` and `ghostscript`. The two redrawn figures are regenerated from `results/analysis/generality_dfdm_alias`; the three TikZ figures are cropped from the camera-ready PDFs with fixed boxes.

### Figures against the camera-ready

Each regenerated figure was rendered with `pdftoppm -r 100` and compared with the camera-ready asset or page (`figures/COMPARISON.md`).

- `fig2_generality` (main Figure 2, paper p. 7): regenerated by `routing.run_generality_figures` from `results/analysis/generality_dfdm_alias`. Pixel-identical at 100 dpi to `assets/figures/generality_2x2.pdf` of the camera-ready; extracted text identical (lofo +0.21pp 0/12, audit -0.45pp 0/12, mfe +2.17pp 12/12, lomo +2.57pp 12/12), matching the paper text.
- `figS3_bars` (supplementary Figure S3, supplementary p. 4): same root. Pixel-identical at 100 dpi to `assets/figures/generality_bars.pdf`; extracted text identical.
- `fig1_protocols` (main Figure 1, paper p. 5): TikZ schematic, cropped from `pdfs/paper.pdf` (page 5). It is the camera-ready drawing itself, so it matches by construction; the crop was checked visually (no caption or body text).
- `figS1_pipelines` (supplementary Figure S1, supplementary p. 2): cropped from `pdfs/supplementary.pdf`, same check.
- `figS2_leakage` (supplementary Figure S2, supplementary p. 2): cropped from `pdfs/supplementary.pdf`, same check.

The root `generality_dfdm_alias_repro_2026-09-23` yields byte-identical figure PDFs and PNGs, so the choice of root does not change the output. The PDF crops are cut by ghostscript (pdfTeX, which pdfcrop uses, writes an unpinnable random `/ID`); the volatile `/ID` and XMP uuid are overwritten, so a second run is byte-identical.
