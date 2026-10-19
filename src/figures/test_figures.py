import pytest

from conftest import REPO, run_script

STEMS = ["fig1_protocols", "fig2_generality", "figS1_pipelines", "figS2_leakage", "figS3_bars"]
MAGIC = {"pdf": b"%PDF", "png": b"\x89PNG"}


def _assert_valid(path):
    suffix = path.suffix.lstrip(".")
    assert path.exists(), f"{path.name} was not written"
    assert path.stat().st_size > 10_000
    assert path.read_bytes()[: len(MAGIC[suffix])] == MAGIC[suffix]


@pytest.fixture(scope="module")
def committed_run():
    """Run make_figures once into figures/ and record which targets existed and their mtimes."""
    targets = [REPO / "figures" / f"{s}.{x}" for s in STEMS for x in ("pdf", "png")]
    before = {p: (p.stat().st_mtime_ns if p.exists() else None) for p in targets}
    run_script("src/figures/make_figures.py")
    return before


@pytest.fixture(scope="module")
def scratch_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("figs")
    run_script("src/figures/make_figures.py", "--out", str(out))
    return out


@pytest.mark.parametrize("stem", STEMS)
def test_figure_written_to_scratch(stem, scratch_run):
    for suffix in ("pdf", "png"):
        _assert_valid(scratch_run / f"{stem}.{suffix}")


@pytest.mark.parametrize("stem", STEMS)
def test_committed_figure_freshly_written(stem, committed_run):
    for suffix in ("pdf", "png"):
        path = REPO / "figures" / f"{stem}.{suffix}"
        _assert_valid(path)
        assert path.stat().st_mtime_ns != committed_run[path], f"{path.name} was not rewritten"
