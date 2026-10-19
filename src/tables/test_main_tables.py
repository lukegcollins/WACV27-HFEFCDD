"""Tables 1-4 regenerate from the shipped analysis outputs and agree with every printed cell of the camera-ready."""

import json

import pytest

from conftest import REPO, run_script
from paperfix import agrees, load, rows
from table_fixtures import fixture_columns, fixture_sig

SCRIPT = "src/tables/main_tables.py"
# fixture cell counts: the printed table's cells, counted once
COUNTS = {"table1": 68, "table2": 65, "table3": 6, "table4": 12}
# Table 1 prints mean ± std; the 33 std cells are fixture cells "<column> std" beside their means
TABLE1_STD_CELLS = 33
PROBE_MULTISEED = REPO / "results/probe/feature_probe_dfdm_alias/multiseed/feature_probe_multiseed.json"


def printed_values(text, row):
    """The numbers printed after a row label; the label is cut at its text, as rows() would cut "V-JEPA 2.1" at "2.1"."""
    for line in text.splitlines():
        if line.startswith(row + " "):
            return rows("label " + line[len(row):])["label"]
    raise AssertionError(f"row {row!r} not printed")


def check_table(table_id):
    """Run the reader for one table and compare every fixture cell with the printed value."""
    fixture = load(table_id)
    assert len(fixture) == COUNTS[table_id]
    text = run_script(SCRIPT, table_id)
    for row, cols in fixture_columns(table_id).items():
        values = printed_values(text, row)
        # the significance stars on a Table 3 / Table 4 line are not numbers, so rows() ignores them
        assert len(values) == len(cols), f"{row}: printed {values} for columns {cols}"
        for col, value in zip(cols, values):
            assert agrees(fixture[(row, col)], value), f"{table_id} {row} / {col}: paper {fixture[(row, col)]}, printed {value}"
    return fixture, text


def check_stars(table_id, text):
    """The significance stars printed on each row agree with the paper's marks."""
    marks = fixture_sig(table_id)
    for row, cols in fixture_columns(table_id).items():
        line = next(l for l in text.splitlines() if l.startswith(row))
        # split the line after the label into one chunk per column: a number, then an optional star
        body = line[len(row):].replace("*", "* ").split()
        flags = []
        for token in body:
            if token == "*":
                flags[-1] = True
            else:
                flags.append(False)
        assert flags == [marks[(row, c)] for c in cols], f"{table_id} {row}: stars {flags}"


def test_table1():
    fixture, text = check_table("table1")
    assert "\u2014" not in text
    std = [key for key in fixture if key[1].endswith(" std")]
    assert len(std) == TABLE1_STD_CELLS
    # every std cell sits beside its mean, and FSFM (scored once) has none
    assert all((row, col.removesuffix(" std")) in fixture for row, col in std)
    assert not [key for key in std if key[0] == "FSFM"]


def test_table1_std_cells_come_from_the_shipped_std_fields():
    """Each printed spread is the "std" beside the "mean" in the same shipped entry, not a recomputation."""
    ops = json.loads((REPO / "results/analysis/operating_points_dfdm_alias/operating_points.json").read_text())
    ops = ops["by_protocol"]["lofo"]
    perfamily = json.loads((REPO / "results/analysis/perfamily_dfdm_alias/perfamily.json").read_text())["rows"]
    probe = json.loads(PROBE_MULTISEED.read_text())
    fixture = load("table1")
    entries = {}
    for label, key in (("DINOv3", "dinov3"), ("V-JEPA 2.1", "vjepa"), ("FREQ-DCT", "freq")):
        entries[label] = {"macro AUC": perfamily[key]["macro"], "micro AUC": perfamily[key]["micro"]}
    for label, key in (("best-single (DINOv3)", "best_single"), ("mean", "mean"), ("stack", "stack"),
                       ("INV-B (recipe)", "invb"), ("gate (per-video)", "gate")):
        entries[label] = {"macro AUC": ops["rank"]["auc"][key], "micro AUC": ops["robustness"]["micro"]["auc"][key],
                          "pAUC@5%": ops["rank"]["pauc5"][key], "TPR@1%FPR": ops["rank"]["tpr1"][key],
                          "Brier↓": ops["calib"]["recal_brier"][key]}
    entries["feature-fusion"] = {"macro AUC": probe["macro_auc"]["probe"], "micro AUC": probe["micro_auc"]["probe"]}
    checked = 0
    for (row, col), value in fixture.items():
        if col.endswith(" std"):
            assert agrees(value, entries[row][col.removesuffix(" std")]["std"]), (row, col, value)
            checked += 1
    assert checked == TABLE1_STD_CELLS


def test_table1_probe_row_from_probe_outputs():
    probe = json.loads((REPO / "results/probe/feature_probe_dfdm_alias/multiseed/feature_probe_multiseed.json").read_text())
    fixture = load("table1")
    assert agrees(fixture[("feature-fusion", "macro AUC")], probe["macro_auc"]["probe"]["mean"])
    assert agrees(fixture[("feature-fusion", "micro AUC")], probe["micro_auc"]["probe"]["mean"])


def test_table2():
    check_table("table2")


def test_table3():
    _, text = check_table("table3")
    check_stars("table3", text)


def test_table4():
    _, text = check_table("table4")
    check_stars("table4", text)


def test_all_prints_every_table():
    text = run_script(SCRIPT, "all")
    for n in range(1, 5):
        assert f"Table {n}:" in text


def test_unknown_table_is_refused():
    with pytest.raises(AssertionError):
        run_script(SCRIPT, "table9")
