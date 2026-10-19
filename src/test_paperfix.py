from conftest import REPO, run_script
from paperfix import FIXTURES, agrees, load, rows


def test_agrees_formats():
    assert agrees("0.949", 0.9491) and agrees("+0.16", 0.1612) and agrees("0.015", 0.01507)
    assert not agrees("0.949", 0.9496)


def test_agrees_accepts_exact_ties():
    assert agrees("97.24", 97.235) and agrees("-1.27", -1.275) and agrees("97.23", 97.235)
    assert not agrees("92.82", 92.8251)


def test_rows_parses_fixed_width():
    t = "Configuration   n   DSv2  CDFv3  MEAN-17\n  + OPA          3  81.67  83.88    92.36\n"
    assert rows(t)["+ OPA"] == [3, 81.67, 83.88, 92.36]


def test_agrees_handles_signs_and_separators():
    assert agrees("−0.07", -0.0699) and not agrees("−0.07", 0.07)
    assert agrees("-0.0", -0.001) and agrees("43,452", 43452.2)


def test_run_script_runs_from_repo_root(tmp_path):
    script = tmp_path / "s.py"
    script.write_text("import os, matplotlib; print(os.getcwd()); print(matplotlib.get_backend())")
    out = run_script(str(script)).split()
    assert out[0] == str(REPO) and out[1].lower() == "agg"


def test_ladder_fixture_holds_printed_deltas():
    t = load("table3")
    assert t[("gate − mean (routing)", "LODO")] == "+0.16"
    assert t[("gate − mean (routing)", "LOFO")] == "−0.07"
    assert t[("INV-B − mean (calibration)", "crossfit")] == "+0.26"


def test_supplementary_ffpp_table_has_the_eleven_family_column():
    t = load("tableS5")
    assert {col for _, col in t} >= {"12 families (paper)", "11 families (no FF++)"}
    assert t[("LOFO gate−mean", "11 families (no FF++)")] == "−0.11"


def test_main_headline_cells():
    assert load("table1")[("INV-B (recipe)", "macro AUC")] == "0.949"
    assert load("table4")[("TPR@1% FPR (INV-B−best)", "LOFO (honest)")] == "+21.2"


def test_every_fixture_loads_and_numbering_is_complete():
    ids = [f"table{i}" for i in range(1, 5)] + [f"tableS{i}" for i in range(1, 7)]
    for table_id in ids:
        assert load(table_id), table_id
    assert not (FIXTURES / "tableS7.csv").exists() and not (FIXTURES / "table5.csv").exists()


def test_inline_fixture_has_unique_claims():
    import csv

    with open(FIXTURES / "inline.csv", newline="", encoding="utf-8") as handle:
        recs = list(csv.DictReader(handle))
    assert recs and list(recs[0]) == ["section", "claim", "value"]
    keys = [(r["section"], r["claim"]) for r in recs]
    assert len(keys) == len(set(keys))
    assert all(r["value"].strip() for r in recs)
