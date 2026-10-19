"""The figures regenerate into a scratch directory: the two matplotlib figures always, the three crops when the PDF
tools are on the path.

No test writes into figures/. No test compares bytes with the committed figures either: those bytes depend on the
toolchain (figures/COMPARISON.md records the one that made them). The tests check that each file is rewritten and is
a valid figure: present, over 10 KB, with the right file signature, and for the crops the page size of the crop box.
"""

import os
import shutil
import struct
import subprocess
import sys

import pytest

from conftest import REPO, run_script

sys.path.insert(0, str(REPO / "src" / "figures"))
import make_figures

SCRIPT = "src/figures/make_figures.py"
MAGIC = {"pdf": b"%PDF", "png": b"\x89PNG"}
STALE = b"stale placeholder: a test run must overwrite this file\n"
GENERATED = [stem for _, stem in make_figures.GENERATED]
CROPS = {c[0]: c for c in make_figures.CROPS}
MISSING = [t for t in make_figures.TOOLS if shutil.which(t) is None]
NO_TOOLS = f"the crops need poppler-utils and ghostscript; missing from the path: {', '.join(MISSING)}"


def _seed(out, stems):
    """Put a stale placeholder at every target, so a passing test proves the script wrote the file."""
    for stem in stems:
        for suffix in MAGIC:
            (out / f"{stem}.{suffix}").write_bytes(STALE)


def _assert_rewritten(path):
    suffix = path.suffix.lstrip(".")
    assert path.exists(), f"{path.name} was not written"
    data = path.read_bytes()
    assert data != STALE, f"{path.name} was not rewritten"
    assert len(data) > 10_000, f"{path.name} is {len(data)} bytes"
    assert data[: len(MAGIC[suffix])] == MAGIC[suffix], f"{path.name} is not a {suffix}"


def _png_size(path):
    """(width, height) in pixels, from the IHDR chunk."""
    return struct.unpack(">II", path.read_bytes()[16:24])


def _pdf_page_size(path):
    info = subprocess.run(["pdfinfo", str(path)], check=True, capture_output=True, text=True).stdout
    line = next(x for x in info.splitlines() if x.startswith("Page size:"))
    width, _, height = line.split(":", 1)[1].split()[:3]
    return float(width), float(height)


def _bare_env():
    """The environment with a PATH that holds only the directory of this interpreter (no PDF tools)."""
    return dict(os.environ, PATH=os.path.dirname(sys.executable), MPLBACKEND="Agg", SOURCE_DATE_EPOCH="0")


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    out = tmp_path_factory.mktemp("generated")
    _seed(out, GENERATED)
    run_script(SCRIPT, "--only", "generated", "--out", str(out))
    return out


@pytest.fixture(scope="module")
def crops(tmp_path_factory):
    if MISSING:
        pytest.skip(NO_TOOLS)
    out = tmp_path_factory.mktemp("crops")
    _seed(out, CROPS)
    run_script(SCRIPT, "--only", "crops", "--out", str(out))
    return out


@pytest.mark.parametrize("stem", GENERATED)
def test_generated_figure_is_rewritten(stem, generated):
    for suffix in MAGIC:
        _assert_rewritten(generated / f"{stem}.{suffix}")


def test_generated_run_writes_no_crop(generated):
    assert sorted(p.stem for p in generated.iterdir()) == sorted(GENERATED * len(MAGIC))


def test_generated_figures_need_no_pdf_tools(tmp_path):
    """With no PDF tool on the path, --only generated still writes both figures."""
    done = subprocess.run([sys.executable, SCRIPT, "--only", "generated", "--out", str(tmp_path)], cwd=REPO,
                          env=_bare_env(), capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    for stem in GENERATED:
        for suffix in MAGIC:
            _assert_rewritten(tmp_path / f"{stem}.{suffix}")


def test_crops_without_pdf_tools_stop_with_a_message(tmp_path):
    done = subprocess.run([sys.executable, SCRIPT, "--only", "crops", "--out", str(tmp_path)], cwd=REPO,
                          env=_bare_env(), capture_output=True, text=True, check=False)
    assert done.returncode != 0
    assert "poppler-utils" in done.stderr and "ghostscript" in done.stderr
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("stem", list(CROPS))
def test_crop_is_rewritten_at_the_size_of_its_box(stem, crops):
    _, _, _, x0, top, x1, bottom = CROPS[stem]
    for suffix in MAGIC:
        _assert_rewritten(crops / f"{stem}.{suffix}")
    width, height = _pdf_page_size(crops / f"{stem}.pdf")
    assert (round(width), round(height)) == (x1 - x0, bottom - top), (width, height)
    px = _png_size(crops / f"{stem}.png")
    want = tuple(round(points * make_figures.PNG_DPI / 72) for points in (x1 - x0, bottom - top))
    assert all(abs(a - b) <= 1 for a, b in zip(px, want)), (px, want)
