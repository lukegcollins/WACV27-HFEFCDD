"""AURC under tied confidences: bounds and tie-average against brute force, and the printed cells against the paper."""

import itertools
import json

import numpy as np
import pytest

import aurc_ties
from conftest import REPO, RUN_TIER_A
from paperfix import agrees, load
from routing import run_operating_points as rop

# TIER_A=1 runs --printed at n-boot 20: three tie rules x four tail analyses, about 80 minutes of CPU
PRINTED_REASON = "AURC cells under three tie rules (about 80 minutes of CPU); set TIER_A=1 to run it"
ANALYSIS = REPO / "results" / "analysis"


def brute_force(conf, correct):
    """min, max and mean of the released aurc over every order of the entries within each tied block."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    blocks = [np.flatnonzero(conf == v) for v in sorted(set(conf), reverse=True)]
    values = []
    for perms in itertools.product(*(itertools.permutations(b) for b in blocks)):
        idx = np.array([i for p in perms for i in p])
        # the confidences are descending in this order, so the released argsort keeps it
        values.append(rop.aurc(conf[idx], correct[idx]))
    return min(values), max(values), float(np.mean(values))


@pytest.mark.parametrize("conf, correct", [
    ([0.4, 0.4, 0.4, 0.2, 0.2, 0.1], [1, 0, 1, 0, 1, 0]),   # two tied blocks of mixed correctness
    ([0.5, 0.5, 0.3, 0.3, 0.3, 0.1, 0.1], [0, 1, 1, 0, 0, 1, 0]),
    ([0.4, 0.3, 0.2, 0.1], [1, 0, 1, 0]),                   # no ties
])
def test_bounds_and_mean_match_brute_force(conf, correct):
    lo, hi, mean = brute_force(conf, correct)
    got_lo, got_hi = aurc_ties.aurc_tie_bounds(conf, correct)
    assert got_lo == pytest.approx(lo, abs=1e-12)
    assert got_hi == pytest.approx(hi, abs=1e-12)
    assert aurc_ties.aurc_tie_mean(conf, correct) == pytest.approx(mean, abs=1e-12)


def test_no_ties_all_three_equal_the_released_value():
    conf, correct = [0.4, 0.3, 0.2, 0.1], [1, 0, 1, 0]
    lo, hi = aurc_ties.aurc_tie_bounds(conf, correct)
    assert lo == hi == pytest.approx(aurc_ties.aurc_tie_mean(conf, correct), abs=1e-15)
    assert lo == pytest.approx(rop.aurc(np.array(conf), np.array(correct)), abs=1e-15)


def test_conf_correct_matches_released_mapping():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.random(500), 1)  # rounded, so there are ties
    conf, correct = aurc_ties.conf_correct(y, s)
    assert rop.aurc(conf, correct) == rop._aurc_of(y, s)


# printed cell -> (fixture table, row, column) of the paper; the sign is the fixture's
FIXTURE_CELLS = {
    "t4_lofo": ("table4", 'AURC, selective risk (−, better)', "LOFO (honest)"),
    "t4_crossfit": ("table4", 'AURC, selective risk (−, better)', "crossfit (leaky)"),
    "t4_lodo": ("table4", 'AURC, selective risk (−, better)', "LODO (leaky)"),
    "s5_12_families": ("tableS5", "AURC (INV-B−best; ↓)", "12 families (paper)"),
    "s5_11_families": ("tableS5", "AURC (INV-B−best; ↓)", "11 families (no FF++)"),
    "s4_paper": ("tableS4", "paper (DFDM→CDF)", "AURC"),
    "s4_dfdm_singleton": ("tableS4", "DFDM singleton (original)", "AURC"),
    "s4_merge_defo_ffpp": ("tableS4", "+ DeFo→FFpp (coarser)", "AURC"),
    "s4_split_dfdc_ds": ("tableS4", "split DFDC, DS (finer)", "AURC"),
}
INLINE_CELLS = {"inline_main_tail": ("main:tail", "AURC INV-B minus best (pp)"),
                "inline_supp_tailk5": ("supp:tailk5", "AURC (pp)")}


def printed_values():
    import csv
    inline = {}
    with open(REPO / "src" / "fixtures" / "paper" / "inline.csv", newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            inline[(r["section"], r["claim"])] = r["value"]
    out = {name: load(t)[(row, col)] for name, (t, row, col) in FIXTURE_CELLS.items()}
    out.update({name: inline[key] for name, key in INLINE_CELLS.items()})
    return out


def shipped_cells():
    """The same cells, in pp with the paper's sign, from the shipped analysis outputs."""
    def tail(name, proto="lofo"):
        d = json.loads((ANALYSIS / name / "tail_robustness.json").read_text())["by_protocol"]
        return d[proto]["fusion_robustness"]["aurc_lower"]["delta"]

    groupings = json.loads((ANALYSIS / "family_robustness_tail" / "results.json").read_text())["groupings"]
    cells = {f"t4_{p}": -100 * tail("tail_dfdm_alias", p) for p in ("lofo", "crossfit", "lodo")}
    cells["s5_12_families"] = cells["t4_lofo"]
    cells["s5_11_families"] = -100 * tail("tail_dfdm_alias_noffpp")
    cells["inline_main_tail"] = cells["t4_lofo"]
    cells["inline_supp_tailk5"] = -100 * tail("tail_k5_dfdm_alias")
    for g in ("paper", "dfdm_singleton", "merge_defo_ffpp", "split_dfdc_ds"):
        cells[f"s4_{g}"] = 100 * groupings[g]["fusion_robustness"]["aurc_lower"]["delta"]
    return cells


@pytest.mark.skipif(not RUN_TIER_A, reason=PRINTED_REASON)
def test_printed_cells_equal_tie_mean_and_lie_in_range(capsys):
    got = {rule: aurc_ties.printed_cells(rule, 20) for rule in aurc_ties.TIE_RULES}
    printed, shipped = printed_values(), shipped_cells()
    assert set(got["mean"]) == set(printed) == set(shipped)
    for name, text in printed.items():
        assert agrees(text, got["mean"][name]), (name, text, got["mean"][name])
        lo, hi = sorted((got["lo"][name], got["hi"][name]))
        assert lo - 1e-9 <= shipped[name] <= hi + 1e-9, (name, lo, shipped[name], hi)
