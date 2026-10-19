"""AURC under tied confidences: the range over tie orders, the tie-averaged value, and the printed cells under each.

The released routing.run_operating_points.aurc() orders videos by confidence with NumPy's default sort, which is
not stable: the order of videos with equal confidence |s - 0.5| follows the sort the CPU dispatches to, so AURC
moves, below printed precision, from one machine to another. The shipped values come from x86-64 with AVX2 and
without AVX-512 under NumPy 2.2.6. The best single expert's scores are saturated (most videos share a confidence
with another video), so its AURC spans a visible range over tie orders; the combiners' scores have few ties and
span under 1e-8.

This script leaves the released code as it ran and computes, from the same (confidence, correct) inputs:
  lo    the lowest AURC over all orders of tied confidences (correct videos first within each tied block),
  hi    the highest (wrong videos first),
  mean  the expected AURC over uniformly random orders within tied blocks, which does not depend on the machine.

Default mode runs the released seed-42 LOFO analysis in-process and prints, for each combiner, the AURC that the
released sort gives on this machine next to lo, hi and mean, and the number of tied values.

With --printed it re-runs the four tail analyses of src/reproduce.py (twelve families, FF++ excluded, K=5, and the
family-grouping robustness run without its guard) once per tie rule and prints every printed AURC cell in pp with
the paper's sign. The point estimates use the full data, so --n-boot (default 20) only changes the intervals.

Output: one line per field, the field name and the value separated by a tab.

Usage: uv run python src/tables/aurc_ties.py [--printed [--n-boot N]]
"""

import contextlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from routing import run_operating_points as rop
from routing import run_tail_family_robustness as rtf
from routing import run_tail_robustness as rtr

SCORES = REPO / "results" / "scores"
SEEDS = ("42", "137", "1729")
K4 = ("vjepa", "dinov3", "fsfm", "freq")
K5 = (*K4, "xclip")
TIE_RULES = ("lo", "hi", "mean")


def conf_correct(y, s):
    """(confidence, correct) as the released _aurc_of builds them: |s - 0.5| and ((s > 0.5) == y) as float."""
    s = np.asarray(s, float)
    return np.abs(s - 0.5), ((s > 0.5).astype(int) == np.asarray(y)).astype(float)


def _aurc_sorted(correct_in_order):
    c = np.asarray(correct_in_order, float)
    return float(np.mean(np.cumsum(1 - c) / np.arange(1, len(c) + 1)))


def aurc_tie_bounds(conf, correct):
    """(lo, hi): the lowest and highest AURC over all orders of videos with equal confidence."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    lo = correct[np.lexsort((-correct, -conf))]  # primary key -conf, then correct first
    hi = correct[np.lexsort((correct, -conf))]   # primary key -conf, then wrong first
    return _aurc_sorted(lo), _aurc_sorted(hi)


def aurc_tie_mean(conf, correct):
    """Expected AURC over uniformly random orders within tied blocks (each block's correct values become its mean)."""
    conf = np.asarray(conf, float)
    correct = np.asarray(correct, float)
    order = np.argsort(-conf, kind="stable")
    _, inverse = np.unique(conf, return_inverse=True)
    inverse = inverse.reshape(-1)
    block_mean = np.bincount(inverse, weights=correct) / np.bincount(inverse)
    return _aurc_sorted(block_mean[inverse][order])


def _n_tied(conf):
    return len(conf) - len(np.unique(conf))


def seed42_captured(out_dir):
    """Run the released seed-42 LOFO analysis in-process into out_dir; return {combiner: (conf, correct)}.

    routing.run_operating_points.aurc is replaced by a recorder for the duration of the run; the recorder returns the
    released value, so the output files are unchanged. With one seed and one protocol the only callers of aurc are
    the five _aurc_of calls of robustness_block, made in COMBINERS order (the dict comprehension), so every call is
    recorded and the assertion checks that nothing else called it.
    """
    original = rop.aurc
    calls = []

    def recorder(conf, correct):
        calls.append((np.array(conf, float), np.array(correct, float)))
        return original(conf, correct)

    argv = sys.argv
    sys.argv = ["run_operating_points", "--seeds", "42", "--protocols", "lofo", "--n-boot", "20",
                "--out", str(out_dir)]
    rop.aurc = recorder
    try:
        with contextlib.redirect_stdout(sys.stderr):
            rop.main()
    finally:
        rop.aurc = original
        sys.argv = argv
    assert len(calls) == len(rop.COMBINERS) == 5, f"{len(calls)} aurc calls captured"
    return dict(zip(rop.COMBINERS, calls))


def _run(module, *args):
    argv = sys.argv
    sys.argv = [module.__name__, *args]
    try:
        with contextlib.redirect_stdout(sys.stderr):
            module.main()
    finally:
        sys.argv = argv


def _scores(*args):
    return ("--scores-root", str(SCORES), "--seeds", *SEEDS, "--fsfm-seed", "42", *args)


def printed_cells(rule, n_boot):
    """{field: pp value with the paper's sign} for every printed AURC cell, under one tie rule.

    routing.run_tail_robustness.aurc is set to the rule's function; run_tail_family_robustness takes aurc_of from
    run_tail_robustness, whose body looks up that module global, so the patch covers both.
    """
    def under_rule(conf, correct):
        if rule == "mean":
            return aurc_tie_mean(conf, correct)
        return aurc_tie_bounds(conf, correct)[0 if rule == "lo" else 1]

    tail = _scores("--protocols", "lofo", "crossfit", "lodo", "--ci-seed", "0")
    nb = str(n_boot)
    original = rtr.aurc
    rtr.aurc = under_rule
    cells = {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _run(rtr, *tail, "--n-boot", nb, "--out", str(tmp / "t4"))
            _run(rtr, *tail, "--n-boot", nb, "--exclude-family", "FFpp", "--out", str(tmp / "s5"))
            _run(rtr, *tail, "--n-boot", nb, "--experts", *K5, "--out", str(tmp / "k5"))
            _run(rtf, *_scores("--n-boot", nb, "--ci-seed", "0", "--experts", *K4, "--no-check",
                               "--out", str(tmp / "s4")))
            t4 = json.loads((tmp / "t4" / "tail_robustness.json").read_text())["by_protocol"]
            s5 = json.loads((tmp / "s5" / "tail_robustness.json").read_text())["by_protocol"]
            k5 = json.loads((tmp / "k5" / "tail_robustness.json").read_text())["by_protocol"]
            s4 = json.loads((tmp / "s4" / "results.json").read_text())["groupings"]
    finally:
        rtr.aurc = original
    for proto in ("lofo", "crossfit", "lodo"):
        cells[f"t4_{proto}"] = -100 * t4[proto]["fusion_robustness"]["aurc_lower"]["delta"]
    cells["s5_12_families"] = -100 * t4["lofo"]["fusion_robustness"]["aurc_lower"]["delta"]
    cells["s5_11_families"] = -100 * s5["lofo"]["fusion_robustness"]["aurc_lower"]["delta"]
    cells["inline_main_tail"] = cells["t4_lofo"]
    cells["inline_supp_tailk5"] = -100 * k5["lofo"]["fusion_robustness"]["aurc_lower"]["delta"]
    for name in ("paper", "dfdm_singleton", "merge_defo_ffpp", "split_dfdc_ds"):
        cells[f"s4_{name}"] = 100 * s4[name]["fusion_robustness"]["aurc_lower"]["delta"]
    return cells


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--printed" in args:
        n_boot = int(args[args.index("--n-boot") + 1]) if "--n-boot" in args else 20
        for rule in TIE_RULES:
            for field, value in printed_cells(rule, n_boot).items():
                print(f"{field}_{rule}\t{value!r}")
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        captured = seed42_captured(Path(tmp) / "run")
    for name, (conf, correct) in captured.items():
        lo, hi = aurc_tie_bounds(conf, correct)
        print(f"aurc_shipped_order_{name}\t{rop.aurc(conf, correct)!r}")
        print(f"aurc_lo_{name}\t{lo!r}")
        print(f"aurc_hi_{name}\t{hi!r}")
        print(f"aurc_tie_mean_{name}\t{aurc_tie_mean(conf, correct)!r}")
        print(f"n_tied_{name}\t{_n_tied(conf)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
