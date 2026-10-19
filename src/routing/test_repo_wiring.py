"""Wiring checks for the vendored analysis code: join count, family map, flags."""
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCORES = REPO / "results" / "scores"
FOUR = {
    "dinov3": "dinov3--32FA_s42",
    "vjepa": "vjepa--32FC_s42",
    "freq": "freq--32FA_s42",
    "fsfm": "fsfm--32FA_s42",
}


def test_join_count():
    from routing.io_join import join_experts_n, load_expert_scores

    if not all((SCORES / t / "per_dataset").is_dir() for t in FOUR.values()):
        pytest.skip("per-video score trees are not present")
    experts = {n: load_expert_scores(SCORES / t) for n, t in FOUR.items()}
    joined = join_experts_n(experts)
    assert {"dataset", "task", "video_id", "label"} <= set(joined.columns)
    assert len(joined) == 43452


def test_family_map_has_dfdm_alias():
    from routing.run_operating_points import family_of

    assert family_of("DFDM-C23") == "CDF"
    assert family_of("FF-DF-C23") == "FFpp"


@pytest.mark.parametrize("module", ["run_operating_points", "run_leakage_table", "run_tail_robustness"])
def test_exclude_family_flag_present(module):
    src = (Path(__file__).resolve().parent / f"{module}.py").read_text()
    assert '"--exclude-family"' in src
