"""Regenerate the figures of the paper into figures/ (or --out DIR).

  Fig. 2  (fig2_generality)  and Fig. S4 (figS4_bars) are re-drawn from the analysis outputs by
  routing.run_generality_figures (root: results/analysis/generality_dfdm_alias). They need matplotlib only.
  Fig. 1 (fig1_protocols), Fig. S1 (figS1_pipelines), Fig. S2 (figS2_leakage) and Fig. S3 (figS3_flow) are TikZ
  schematics
  with no data behind them; they are cropped from the shipped camera-ready PDFs in pdfs/
  (pdftocairo, ghostscript, pdftoppm, pdfinfo). Only the crops need those tools.

Usage:  uv run python src/figures/make_figures.py [--only generated|crops|all] [--out DIR]
        --only generated   the two matplotlib figures
        --only crops       the four cropped schematics (needs poppler-utils and ghostscript)
        --only all         both (the default)
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src"
GENERALITY_ROOT = REPO / "results" / "analysis" / "generality_dfdm_alias"
PNG_DPI = 300

# The boxes below were picked by hand from the camera-ready pages (pdfs/paper.pdf, pdfs/supplementary.pdf).
# (output stem, source pdf, 1-based page, x0, y_top, x1, y_bottom) in points, y measured from the page top.
CROPS = [
    ("fig1_protocols", "paper.pdf", 5, 50, 55, 300, 158),
    ("figS1_pipelines", "supplementary.pdf", 2, 50, 40, 562, 283),
    ("figS2_leakage", "supplementary.pdf", 2, 50, 366, 562, 482),
    ("figS3_flow", "supplementary.pdf", 3, 50, 66, 562, 258),
]
PAGE_WIDTH, PAGE_HEIGHT = 612, 792  # US letter, both PDFs
TOOLS = {"pdftocairo": "poppler-utils", "pdftoppm": "poppler-utils", "pdfinfo": "poppler-utils", "gs": "ghostscript"}
# the two redrawn figures: (name written by routing.run_generality_figures, output stem)
GENERATED = [("generality_2x2", "fig2_generality"), ("generality_bars", "figS4_bars")]


def check_tools() -> None:
    missing = [t for t in TOOLS if shutil.which(t) is None]
    if missing:
        pkgs = sorted({TOOLS[t] for t in missing})
        sys.exit(f"make_figures.py needs {', '.join(missing)} on PATH (Debian/Ubuntu: apt install {' '.join(pkgs)})")


def check_page_size(pdf: Path, page: int) -> None:
    info = subprocess.run(
        ["pdfinfo", "-f", str(page), "-l", str(page), str(pdf)], check=True, capture_output=True, text=True
    ).stdout
    m = re.search(rf"Page\s+{page} size:\s+([\d.]+) x ([\d.]+) pts", info)
    got = (round(float(m.group(1))), round(float(m.group(2)))) if m else None
    if got != (PAGE_WIDTH, PAGE_HEIGHT):
        sys.exit(f"{pdf.name} page {page} is {got} pts, the crop boxes assume {(PAGE_WIDTH, PAGE_HEIGHT)}")


def _env() -> dict:
    return dict(os.environ, MPLBACKEND="Agg", SOURCE_DATE_EPOCH="0", FORCE_SOURCE_DATE="1")


def _run(cmd: list, **kw) -> None:
    subprocess.run(cmd, check=True, env=_env(), **kw)


def _strip_volatile(pdf: Path) -> None:
    """Overwrite the trailer /ID and the XMP document uuid with fixed same-length values, so a re-run is byte-stable."""
    data = pdf.read_bytes()
    zero_hex = lambda m: b"/ID" + re.sub(rb"[0-9A-Fa-f]", b"0", m.group(0)[3:])
    data = re.sub(rb"/ID \[<[0-9A-Fa-f]+><[0-9A-Fa-f]+>\]", zero_hex, data)
    data = re.sub(rb"uuid:[0-9a-fA-F-]{36}", b"uuid:00000000-0000-0000-0000-000000000000", data)
    pdf.write_bytes(data)


def crop(out: Path, tmp: Path) -> None:
    for stem, src_pdf, page, x0, top, x1, bottom in CROPS:
        # Tools run inside tmp on relative names, so no machine path reaches the output. Ghostscript does the
        # crop (pdfTeX, used by pdfcrop, writes a non-deterministic /ID that cannot be pinned).
        check_page_size(REPO / "pdfs" / src_pdf, page)
        page_pdf = f"{stem}_page.pdf"
        cropped = tmp / f"{stem}.pdf"
        width, height = x1 - x0, bottom - top
        offset = f"<</PageOffset [{-x0} {-(PAGE_HEIGHT - bottom)}]>> setpagedevice"
        _run(["pdftocairo", "-pdf", "-f", str(page), "-l", str(page), str(REPO / "pdfs" / src_pdf), page_pdf], cwd=tmp)
        _run(
            [
                "gs",
                "-q",
                "-dNOPAUSE",
                "-dBATCH",
                "-sDEVICE=pdfwrite",
                f"-dDEVICEWIDTHPOINTS={width}",
                f"-dDEVICEHEIGHTPOINTS={height}",
                "-dFIXEDMEDIA",
                f"-sOutputFile={cropped.name}",
                "-c",
                offset,
                "-f",
                page_pdf,
            ],
            cwd=tmp,
        )
        _strip_volatile(cropped)
        _run(["pdftoppm", "-r", str(PNG_DPI), "-png", "-singlefile", cropped.name, stem], cwd=tmp)
        for suffix in ("pdf", "png"):
            shutil.copyfile(tmp / f"{stem}.{suffix}", out / f"{stem}.{suffix}")


def regenerate(out: Path, tmp: Path) -> None:
    gen = tmp / "generality"
    gen.mkdir()
    _run(
        [sys.executable, "-m", "routing.run_generality_figures", "--root", str(GENERALITY_ROOT), "--out", str(gen)],
        cwd=SRC,
        stdout=subprocess.DEVNULL,
    )
    for name, stem in GENERATED:
        for suffix in ("pdf", "png"):
            shutil.copyfile(gen / f"{name}.{suffix}", out / f"{stem}.{suffix}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=REPO / "figures")
    ap.add_argument("--only", choices=("generated", "crops", "all"), default="all",
                    help="generated: the two matplotlib figures; crops: the four schematics cut from the PDFs "
                         "(needs poppler-utils and ghostscript); all: both (default)")
    a = ap.parse_args()
    do_generated, do_crops = a.only in ("generated", "all"), a.only in ("crops", "all")
    if do_crops:
        check_tools()
    a.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        if do_generated:
            regenerate(a.out, tmp)
        if do_crops:
            crop(a.out, tmp)
    n = len(GENERATED) * do_generated + len(CROPS) * do_crops
    print(f"wrote {n} figures (pdf + png) to {a.out}")


if __name__ == "__main__":
    main()
