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


class _Captured(Exception):
    pass


@pytest.mark.parametrize(
    "module",
    [
        "run_operating_points", "run_tail_robustness", "run_multiseed_summary", "make_perfamily_table",
        "run_family_robustness", "run_tail_family_robustness", "run_tier1_theorem", "run_content_router",
        "run_feature_probe", "run_operating_points_k5", "make_frames64_3seed_verdict",
    ],
)
def test_default_output_is_not_the_shipped_tree(module, monkeypatch):
    import argparse
    import importlib
    import sys

    import routing.run_operating_points as rop

    seen = {}

    def grab(self, *a, **k):
        # a wrapper may pass its own default --out on the command line (run_operating_points_k5 does)
        argv = sys.argv[1:]
        default = next(x.default for x in self._actions if "--out" in x.option_strings)
        seen["out"] = argv[argv.index("--out") + 1] if "--out" in argv else default
        raise _Captured

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", grab)
    monkeypatch.setattr(sys, "argv", [module])
    # run_operating_points_k5 sets run_operating_points.CANON to five experts; restore it after the test
    monkeypatch.setattr(rop, "CANON", list(rop.CANON))
    mod = importlib.import_module(f"routing.{module}")
    with pytest.raises(_Captured):
        mod.main()
    out = Path(seen["out"]).resolve()
    assert out.is_relative_to(REPO / "output"), out
    assert not out.is_relative_to(REPO / "results"), out


def test_efficiency_fallback_output_is_not_the_shipped_tree():
    src = (Path(__file__).resolve().parent / "run_efficiency.py").read_text()
    assert 'args.out or (REPO_ROOT / "output" / "efficiency")' in src
