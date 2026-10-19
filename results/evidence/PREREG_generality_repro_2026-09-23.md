# Pre-registration: full 48-cell generality grid re-fit from raw features (2026-09-23)

Written before the run was launched.

**Question.** Does the whole archived fold-granularity grid
(`04_results/routing_archive/wacv_retrain/analysis/generality_dfdm_alias/`, 4 subsets × {lofo, audit, lomo, mfe} × 3 seeds = 48 cells,
plus `generality_summary.json`) reproduce from the located raw feature arrays? Three cells were already shown byte-identical today
(FEATURE_ARRAYS_LOCATED_2026-09-23.md); this extends the check to all 48.

**Procedure.** `revision/generality_repro_2026-09-23.sh` replays `reextract_features.sh` Phase 2 (c2) exactly: same
`tools.routing.run_feature_probe` invocation per cell (`--probe-c 0.003 --n-boot 1000`, default `--seed 0`, same protocol flags,
fsfm pinned to s42), all 48 cells re-fit (the archive seeded the 9 k4_all lofo/audit/lomo cells by copy from
`feature_probe_dfdm_alias/`, which were identical invocations; here they are re-fit), strictly sequential, `nice -n 19`, CPU only
(`CUDA_VISIBLE_DEVICES=`), into the NEW directory `…/analysis/generality_dfdm_alias_repro_2026-09-23/`. Then
`tools.routing.run_generality_summary` on the new root. The archive is read-only.

**Readouts.** (1) per cell: byte-identity of `feature_probe.json` (cmp) and, independently, every numeric leaf compared
(exact-match count, max |Δ|); (2) `generality_summary.json`: every leaf (macro_d, micro_d, sig flags, n_fam) exact-match count
and max |Δ|; (3) any sig-flag flip.

**Anchors.** The three cells already reproduced today (k2_vd lofo s42 Δ=+0.0053601771754515455; k2_vd lomo s42 Δ=+0.02500194437610281;
k4_all lofo s42 Δ=+0.007007520007019717) must again be byte-identical; if not, the run environment differs from this morning's and the
rest is uninterpretable.

**Pre-written interpretation.** (a) 48/48 byte-identical and summary exact → the whole grid is a deterministic function of the
located arrays; the TC2-E2 caveat can say "all 48 cells re-fit". (b) Numeric leaves equal to ~1e-12 but not byte-identical (e.g.
float formatting / BLAS thread-count order) → reproduced to numerical tolerance; report max |Δ| and state that no sig flag flipped.
(c) Any sig-flag flip or |Δ| > 1e-6 in a headline Δ → report the cell(s) honestly; the grid's conclusions are then stated only for the
cells that reproduce. No pass bar beyond these descriptions.
