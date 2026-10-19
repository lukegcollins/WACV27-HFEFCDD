"""Recompute the empirical check of step (v) of the corner-theorem proof (supplementary Sec. B) from the scores.

The paper: on all 43,452 videos (LOFO, seed 42) mean fusion, INV-B and the per-video gate lie within
[min_k s_k(x), max_k s_k(x)] on every video, and the logistic stack leaves that interval on 34% of videos.

This script joins the four experts' seed-42 score trees in results/scores (FSFM is frozen, so its one tree is the
seed-42 tree), runs the released routing.run_operating_points.combiners_oof under leave-one-family-out with seed 42,
and counts, for each combiner, the videos whose out-of-fold score lies outside the interval spanned by that video's
calibrated expert scores s_k(x) (the columns C that combiners_oof returns). A score counts as outside only when it
passes an end of the interval by more than TOL, so that rounding in the last bit of a convex combination is not
counted; with the shipped scores the counts are the same at TOL = 0.

Output: one line per field, the field name and the value separated by a tab. n_videos is the size of the join, and
outside_pct_<combiner> the percentage of those videos outside the interval.

Usage: uv run python src/tables/interval_check.py
"""

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from routing.io_join import join_experts_n, load_expert_scores
from routing.run_operating_points import CANON, FROZEN, VARIANT, combiners_oof, folds_for

SCORES = REPO / "results" / "scores"
SEED = 42
FSFM_SEED = 42
PROTOCOL = "lofo"
TOL = 1e-12
COMBINERS = ("mean", "invb", "gate", "stack")


def outside_shares():
    """{field: value}: the join size and, per combiner, the percentage of videos outside [min_k s_k, max_k s_k]."""
    dirs = {n: SCORES / f"{n}--{VARIANT[n]}_s{FSFM_SEED if n in FROZEN else SEED}" for n in CANON}
    df = join_experts_n({n: load_expert_scores(dirs[n]) for n in CANON})
    Z, C, _ = combiners_oof(df, [f"p_{n}" for n in CANON], folds_for(df, PROTOCOL, SEED), SEED)
    low, high = C.min(axis=1), C.max(axis=1)
    out = {"n_videos": len(df)}
    for name in COMBINERS:
        outside = (Z[name] < low - TOL) | (Z[name] > high + TOL)
        out[f"outside_pct_{name}"] = 100.0 * float(outside.mean())
    return out


def main() -> int:
    for field, value in outside_shares().items():
        print(f"{field}\t{value!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
