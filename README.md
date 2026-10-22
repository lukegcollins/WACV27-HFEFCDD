> **Status:** Accepted at WACV 2027.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img alt="Honest fusion evaluation: under leave-one-family-out evaluation, neither the routers tested nor feature fusion beats global score fusion on family-macro AUC. The leakage ladder takes the routing gain from +0.36 to +0.16 to -0.07 pp, INV-B calibration beats mean fusion by +0.26 to +0.29 pp, and the all-wrong rate falls from 15.2% to 2.3% as experts are added." src="docs/assets/hero-light.svg">
</picture>

This repository holds the tables, figures, evidence and released model parts behind *Honest Fusion Evaluation for Cross-Domain Deepfake Detection: Leakage Audits and Tail Robustness*, by Luke Collins, Chang-Tsun Li and Duc Thanh Nguyen (Deakin University).

The paper asks how to combine frozen foundation-model experts for cross-domain video deepfake detection: calibrated score averaging, a per-video router that picks one expert, or a learned head over concatenated features. On a 22-dataset testbed with four experts (DINOv3, V-JEPA 2.1, FREQ-DCT and FSFM) and three seeds, it finds that the reported gains of routing and feature fusion over global score fusion are largely artefacts of how cross-domain performance is measured. Holding out one dataset leaks sibling datasets that share identities and reals, which over-credits routing. Holding out one manipulation keeps that dataset's reals in training, which over-credits feature fusion. Under honest leave-one-family-out (LOFO) evaluation, neither the routers tested nor feature fusion beats global score fusion on family-macro AUC. What survives is calibration, and a gain in the tail: fusion lowers the rate at which every expert is wrong, and lifts worst-family AUC and TPR at 1% FPR.

## What is here

| Path | What it holds | Paper section |
|---|---|---|
| `src/routing/` | The analysis code behind every shipped output, vendored from the Deepfake Workbench with its tests. `src/routing/SOURCE.md` records the commits and every edit. | 4, 5, supplementary |
| `src/tables/` | `main_tables.py` prints Tables 1 to 4 and `supp_tables.py` prints Tables S1 to S6 and the numbers quoted in the text, each from the shipped outputs, with tests against fixtures typed from the paper. | 5, supplementary |
| `src/figures/` | `make_figures.py` regenerates the two data figures and crops the four schematics. | 1, 5, supplementary |
| `src/reproduce.py` | Tier A: recomputes the shipped analysis outputs from the shipped per-video scores and compares them with the shipped files. | 5, supplementary |
| `src/checkpoints/` | Extraction of the released model parts, the bitwise check that they rebuild the evaluated models, their reassembly from a release file and its base weights, and the FSFM head rebuild. | 4 |
| `results/` | Per-video scores, analysis outputs, feature-probe outputs, pre-registrations and verdicts, and the efficiency measurements. `results/README.md` describes each folder. | 5, supplementary |
| `checkpoints/` | One JSON sidecar per expert and seed: source file, base-weight revision, key layout, tensor counts, resolved configuration, sha256, and the ordered keys and digest of the evaluated `state_dict`. | 4 |
| `data/` | Download target for the release files (and, to reassemble a model, the base weights). Nothing in it is tracked except its README. | supplementary |
| `figures/` | The five figures as PDF and PNG, with `figures/COMPARISON.md` recording how each matches the camera-ready. | 1, 5, supplementary |
| `pdfs/` | The camera-ready paper and supplementary. | all |
| `MANIFEST.md` | Every table, figure and inline number mapped to its command, artefact and reproduction status. | all |
| `CHECKPOINTS.md` | The model card: files, sizes, hashes, base licences and how to reassemble a model. | 4 |
| `CORRECTIONS.md` | What changed between submission and camera-ready, and what is deliberately not shipped. | 4, 5 |

## Quick start

```bash
git clone https://github.com/lukegcollins/WACV27-HFEFCDD && cd WACV27-HFEFCDD
uv sync
uv run pytest
uv run python src/tables/main_tables.py table3
```

The last command prints Table 3, the leakage ladder, from `results/analysis/leakage_table_dfdm_alias/leakage_table.json` and needs no other input. Every command in `MANIFEST.md` is run from the repository root.

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). The four cropped schematics also need the `poppler-utils` and `ghostscript` packages (`pdftocairo`, `pdftoppm`, `pdfinfo` and `gs` on the path). Without them, `uv run python src/figures/make_figures.py --only generated` still redraws the two data figures, the tests of those two figures run, and the crop tests skip with a reason. The tests write figures into a temporary directory, never into `figures/`.

## Headline results

All values are percentage points over twelve held-out units and three seeds, as in the paper, and are honest LOFO unless a protocol is named. A star in the paper marks a paired family-cluster bootstrap interval that excludes zero.

| Claim | Value | Where |
|---|---|---|
| Routing gain, the leakage ladder (gate minus mean fusion) | crossfit +0.36 (significant), then LODO +0.16, then LOFO -0.07 (neither significant) | Table 3; `uv run python src/tables/main_tables.py table3` |
| Calibration (INV-B minus mean fusion) | +0.26 crossfit, +0.29 LODO, +0.27 LOFO; significant under all three protocols | Table 3 |
| Gate against mean fusion at LOFO | statistically equivalent within a 0.5 pp margin (TOST p 0.002); the minimum detectable effect is 0.39 pp | Section 5 (inline numbers); `uv run python src/tables/supp_tables.py inline` |
| All-wrong rate by number of experts | 15.2%, 7.1%, 4.6%, 2.3% for K=1 to 4 | Section 5 (inline numbers); `uv run python src/tables/supp_tables.py inline` |
| Tail, INV-B minus best single expert (LOFO) | worst-family AUC +4.2, TPR at 1% FPR +21.2, AURC -2.0 (lower is better); all significant and stable across protocols | Table 4; `uv run python src/tables/main_tables.py table4` |
| Feature fusion, the 2x2 over fold and evaluation granularity | probe minus INV-B +2.57 under the leaky manipulation fold, significant in 12 of 12 cells; honest folds 0 of 12 | Figure 2, Table S2; `uv run python src/tables/supp_tables.py S2` |
| FF++ removed from evaluation (eleven families) | the findings stand: INV-B minus mean +0.27, gate minus mean -0.11 | Table S5; `uv run python src/tables/supp_tables.py S5` |

The statements are scoped as the paper scopes them. The corner theorem locates the gap routing aims to close but does not order real routers against a calibrated global average; the case against routing is empirical, for the routers tested. Feature fusion lies outside the theorem and is audited empirically; at honest folds its measured difference from INV-B is not significant in any seed, and the paper does not call that a tie.

## Reproducing

Listed per paper element in `MANIFEST.md`, in three groups.

- **From shipped outputs.** Tables 1 to 4, S1 to S5 and the inline numbers print from the analysis outputs in `results/`; the three numbers of the supplementary's empirical check of step (v) of the proof are instead recomputed from the shipped scores by `uv run python src/tables/interval_check.py` (under a minute of CPU). Figures 2 and S4 are redrawn from `results/analysis/generality_dfdm_alias`. Figures 1, S1, S2 and S3 are TikZ drawings; `src/figures/make_figures.py` crops them from the camera-ready PDFs, and `figures/COMPARISON.md` records the check against the paper.
- **Tier A, from shipped scores.** `src/reproduce.py` runs the released analysis entry points on `results/scores` and compares every file of the shipped outputs with the recomputed one: JSON leaf by leaf at absolute tolerance 1e-9, Markdown and LaTeX byte for byte. In the recorded run, 50 files across 25 entries were equal, 46 of them byte for byte. The full run takes about 70 minutes of CPU; `--only <entry>` runs one entry. `results/REPRODUCE_REPORT.md` is the record and lists what is not recomputed and why.
- **Not regenerated.** Elements that rest on per-frame features (the feature-probe cells, the content router and the probe block of the equivalence output) need features that are not shipped; their outputs ship, and the report states what a recompute would take. The supplementary describes these features as "too large to ship in the evaluation-only snapshot, whose extraction recipe regenerates them". That extraction is not in this repository. It runs in the Deepfake Workbench, the evaluation framework the paper uses, and a dfwb-research adapter for it is planned. Table S6 is typed from `results/efficiency/results.json`, which is a GPU timing.

The camera-ready's own wording applies to the tables: the snapshot regenerates every number, table and figure from precomputed per-expert scores, and no GPU or model weights are required, since all analysis is post-processing on per-video predictions.

Training is not repeated here. The experts were trained in the Deepfake Workbench; `checkpoints/*.json` record the training commit and the resolved configuration of each.

A note on one shipped file. `results/analysis/equivalence_dfdm_alias_featprobe/equivalence.json` carries, under `probe_minus_invb.summary.note`, a sentence ending "Significant at seed 42 only". That sentence is fixed text in `run_equivalence.py` and describes the pre-audit grouping, where the seed-42 delta was +0.96 pp. The paper quotes that +0.96 pp in its generality analysis; here it is a recorded constant (the `anchors` block of the same file) from the pre-audit thirteen-unit run, which is not released. Under the camera-ready twelve-family grouping the computed `n_sig_seeds` beside it is 0 and the seed-42 delta is +0.70 pp with an interval that spans zero, which is what the paper reports. Read `n_sig_seeds`, not the note. The file is shipped as recorded.

### Tied scores and AURC

The best single expert's scores are saturated: at seed 42 under LOFO, 42,727 of its 43,452 videos share a confidence value with another video (5,707 for each combiner). AURC ranks videos by confidence, so its value depends on how tied videos are ordered. The released analysis code orders them with NumPy's default sort, which is not stable, and NumPy dispatches that sort to SIMD code chosen by the CPU. The shipped AURC values, and the Tier A byte equality of the files that print them, therefore hold on x86-64 with AVX2 and without AVX-512 under NumPy 2.2.6, the machine that produced the paper's numbers. On other CPUs these values move within their range over tie orders; every other value is exact.

The printed AURC numbers do not depend on this. Each equals, at printed precision, the tie-averaged AURC: the expectation over all tie orders, which is the same on every machine. A separate run with the paper's bootstrap sizes and the tie-averaged AURC gave the same significance flag for every AURC cell, and no interval end moved by more than 0.01 pp. `uv run python src/tables/aurc_ties.py --printed` prints the range and the tie-averaged value of every printed AURC cell; without the flag it does the same for the seed-42 LOFO combiners.

## Models

The experts are released as the parts that training changed, not as whole checkpoints: 12 files (DINOv3, V-JEPA 2.1, FREQ-DCT and X-CLIP, each at seeds 42, 137 and 1729). URL pending (Google Drive). `CHECKPOINTS.md` lists each file with its epoch, validation AUC, size and sha256, what was removed, and how to reassemble each model from its files and the base weights.

FSFM is not a release file. Its head is the authors' own head with the two output rows swapped to this repository's label order, so it is rebuilt from the upstream checkpoint with `rebuild_fsfm_head`; no FSFM weights or tensors derived from them are redistributed. The FSFM per-video scores do ship, in `results/scores`. `CHECKPOINTS.md` gives the upstream pointer.

The base weights are not redistributed here, and each carries its own licence:

- DINOv3: the DINOv3 License (`LICENSE-DINOv3.md`). The released DINOv3 parts are derivatives and follow it.
- V-JEPA 2.1: MIT (`LICENSE-VJEPA2.1.md`).
- X-CLIP: MIT (`LICENSE-XCLIP.md`, the licence of the `microsoft/VideoX` repository, copied verbatim).
- FSFM: Creative Commons Attribution-NonCommercial 4.0 (`LICENSE-FSFM.md`), the licence of the upstream checkpoint; no FSFM weights ship.
- FREQ-DCT has no third-party base. Its weights are released under this repository's MIT licence.

Tables and figures need no GPU and no weights.

## Data

The per-video scores ship, in `results/scores`: one tree per expert, frame setting and seed, each holding the score of every video of every evaluation dataset. They are enough to recompute every analysis in this repository. No images or video are distributed. The media come from each dataset's provider under its licence, and the paper's setup section (Datasets paragraph) lists the 22 test sets. Per-frame features, needed only to refit the feature probe, are not shipped.

## Cite

`CITATION.cff` carries the metadata.

```bibtex
@inproceedings{collins2027honest,
  title     = {Honest Fusion Evaluation for Cross-Domain Deepfake Detection: Leakage Audits and Tail Robustness},
  author    = {Collins, Luke and Li, Chang-Tsun and Nguyen, Duc Thanh},
  booktitle = {IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)},
  year      = {2027},
}
```

## Principles

- Numbers are recomputed from the shipped scores wherever the scores exist, and a regenerated value that disagrees with the paper is reported, not edited away.
- Only the camera-ready outputs ship (DFDM grouped with Celeb-DF, twelve units). The pre-correction outputs do not; `CORRECTIONS.md` says why.
- The analysis code is shown as it ran; no edit changes a computation. The edits are path changes (default paths and usage lines), the rewrite of the `tools.routing` imports to `routing`, the `--out` handling of two scripts (`run_operating_points_k5` and `make_frames64_3seed_verdict`), and comment and docstring edits; each is logged in `src/routing/SOURCE.md`.
- Seeds and dependency pins are fixed, and the lock file ships.

## Licence

- Code and text: MIT (`LICENSE`).
- The per-video scores and analysis outputs in `results/` are released with the code under the MIT licence. They contain no images or video; the datasets they were computed on remain under their providers' licences.
- The paper PDFs in `pdfs/` are not covered by the MIT licence. Copyright of the paper follows the WACV 2027 publication agreement; the PDFs are the authors' camera-ready versions, included for reference.
- The released model files: DINOv3 parts under the DINOv3 License; V-JEPA 2.1 and X-CLIP parts under the MIT licences of their bases; FREQ-DCT under this repository's MIT licence. See `CHECKPOINTS.md`.
