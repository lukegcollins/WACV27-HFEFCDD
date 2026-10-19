"""Tables S1-S6 and the numbers quoted in the text regenerate from the shipped analysis outputs.

They agree with the camera-ready.
"""

import csv
import json
import re

import pytest

from conftest import REPO, run_script
from paperfix import FIXTURES, _to_float as to_float, agrees, load
from table_fixtures import fixture_columns, fixture_sig

SCRIPT = "src/tables/supp_tables.py"
# fixture cell counts: the printed table's cells, counted once
COUNTS = {"tableS1": 8, "tableS2": 14, "tableS3": 15, "tableS4": 20, "tableS5": 20, "tableS6": 30}
SCRIPT_ARG = {"tableS1": "S1", "tableS2": "S2", "tableS3": "S3", "tableS4": "S4", "tableS5": "S5", "tableS6": "S6"}
INLINE_COUNT = 167
# inline claims by kind:
#   output       evaluated from a shipped file by the expression in `key`
#   recorded     a constant that ships only as a record of runs that are not released
#   descriptive  a configuration fact of the testbed, with the reason in `key`
#   table        repeats a fixture cell (`source` is the table, `key` is "row|column")
#   computed     recomputed at test time from the shipped scores by a named repository script (`source` is the
#                script, `key` the printed field or fields, separated by ";")
INLINE_KINDS = ("output", "recorded", "descriptive", "table", "computed")
RECORDED = {("main:generality", "seed-42 pre-audit grouping (pp)")}

NUMBER = re.compile(r"[+−-]?\d+(?:,\d{3})*(?:\.\d+)?")


def numbers(text):
    """The numeric tokens of a cell, as printed (a leading + or the Unicode minus kept)."""
    return NUMBER.findall(text)


def printed_cells(text):
    """{row label: [cell, ...]} for the lines of a script table (the cells are separated by ' | ')."""
    cells = {}
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(" | ")]
        cells[parts[0]] = parts[1:]
    return cells


def cell_agrees(printed, cell):
    """Every number in the printed cell lies within half a unit of the paper's last decimal."""
    want, got = numbers(printed), numbers(cell.replace("*", ""))
    return len(want) == len(got) and all(agrees(w, to_float(g)) for w, g in zip(want, got))


def check_table(table_id, columns=None):
    """Run the reader for one table and compare every fixture cell with the printed cell."""
    fixture = load(table_id)
    assert len(fixture) == COUNTS[table_id]
    text = run_script(SCRIPT, SCRIPT_ARG[table_id])
    printed = printed_cells(text)
    marks = fixture_sig(table_id)
    # the printed layout of a row: one cell per fixture column
    for row, cols in fixture_columns(table_id).items():
        cells = printed[row]
        assert len(cells) == len(cols), f"{row}: printed {cells} for columns {cols}"
        for col, cell in zip(cols, cells):
            where = f"{table_id} {row} / {col}"
            assert cell_agrees(fixture[(row, col)], cell), f"{where}: paper {fixture[(row, col)]}, printed {cell}"
            assert ("*" in cell) == marks[(row, col)], f"{table_id} {row} / {col}: star {cell}"
    assert "\u2014" not in text
    return fixture, text


def test_table_s1():
    check_table("tableS1")


def test_s1_isotonic_brier_is_the_seed_42_value():
    ops = json.loads((REPO / "results/analysis/operating_points_dfdm_alias/operating_points.json").read_text())
    raw = ops["by_protocol"]["crossfit"]["calib"]["mean_raw"]["brier"]["values"][0]
    tier1 = json.loads((REPO / "results/analysis/tier1_theorem_k4/tier1_theorem.json").read_text())
    assert ops["seeds"][0] == 42
    assert raw == tier1["by_k"]["4"]["mean_fusion_brier"]  # index 0 is seed 42, the pooled tier-1 join


def test_table_s2():
    check_table("tableS2")


def test_table_s3():
    check_table("tableS3")


def test_table_s4():
    check_table("tableS4")


def test_table_s5():
    check_table("tableS5")


def test_table_s6():
    check_table("tableS6")


def test_s6_json_matches_the_typed_cells():
    experts = json.loads((REPO / "results/efficiency/results.json").read_text())["experts"]
    fixture = load("tableS6")
    row_of = {"dinov3": "DINOv3 ViT-L/16 (LoRA)", "vjepa": "V-JEPA 2.1 ViT-L (LoRA)", "freq": "FREQ-DCT CNN",
              "fsfm": "FSFM ViT-L/16 (frozen)"}
    for key, row in row_of.items():
        e = experts[key]
        assert agrees(fixture[(row, "params (M)")], e["params"]["total"] / 1e6)
        assert agrees(fixture[(row, "train. (M)")], e["params"]["trainable"] / 1e6)
        assert agrees(fixture[(row, "GMACs /video")], e["flops"]["gmacs_per_video"])
        assert agrees(fixture[(row, "ms/video @4090")], e["throughput"]["ms_per_video"])
        assert agrees(fixture[(row, "peak (GB)")], e["throughput"]["peak_mem_alloc_gb"])


def test_s6_suite_params_are_exact_sums():
    experts = json.loads((REPO / "results/efficiency/results.json").read_text())["experts"]
    fixture = load("tableS6")
    exact4 = sum(experts[k]["params"]["total"] for k in ("dinov3", "vjepa", "freq", "fsfm")) / 1e6
    exact5 = exact4 + experts["xclip"]["params"]["total"] / 1e6
    # the suite rows are the exact sums, not sums of the rounded per-expert rows (those give 943.3 and 1522.1)
    assert agrees(fixture[("K=4 (fusion or routing)", "params (M)")], exact4)
    assert agrees(fixture[("+ X-CLIP ViT-L/14 (K=5)", "params (M)")], exact5)


def test_all_prints_every_table():
    text = run_script(SCRIPT, "all")
    for n in range(1, 7):
        assert f"Table S{n}:" in text


def test_unknown_table_is_refused():
    with pytest.raises(AssertionError):
        run_script(SCRIPT, "S9")


# ---- inline numbers -------------------------------------------------------------------------------------------------
def read_csv(name):
    with open(FIXTURES / name, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def claim_agrees(claim, values):
    """Each printed number of the claim agrees with its evaluated value.

    A '<' claim is a bound; one printed number may cover several fields.
    """
    want = numbers(claim)
    if claim.startswith("<"):
        return len(values) == 1 and values[0] < to_float(want[0])
    if len(want) == 1 and len(values) > 1:
        return all(agrees(want[0], v) for v in values)
    return len(want) == len(values) and all(agrees(w, v) for w, v in zip(want, values))


def test_sources_cover_every_inline_claim_exactly_once():
    inline = [(r["section"], r["claim"]) for r in read_csv("inline.csv")]
    sources = [(r["section"], r["claim"]) for r in read_csv("inline_sources.csv")]
    assert len(inline) == INLINE_COUNT
    assert len(set(inline)) == len(inline)
    assert sorted(sources) == sorted(inline)
    assert len(set(sources)) == len(sources)


def test_inline_kinds_are_known_and_fields_filled():
    kinds = {}
    for r in read_csv("inline_sources.csv"):
        assert r["kind"] in INLINE_KINDS, r
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
        assert r["key"].strip(), f"{r['section']} / {r['claim']}: empty key"
        if r["kind"] == "output":
            assert r["source"] and not r["source"].startswith("/"), r
        if r["kind"] == "table":
            assert "|" in r["key"] and re.fullmatch(r"table(?:[1-4]|S[1-6])", r["source"]), r
        if r["kind"] == "computed":
            assert r["source"].startswith("src/") and (REPO / r["source"]).is_file(), r
            assert all(re.fullmatch(r"[a-z0-9_]+", k) for k in r["key"].split(";")), r
    # output claims dominate; descriptive claims are configuration facts only
    assert kinds == {"output": 147, "recorded": 1, "descriptive": 7, "table": 9, "computed": 3}, kinds
    recorded = {(r["section"], r["claim"]) for r in read_csv("inline_sources.csv") if r["kind"] == "recorded"}
    assert recorded == RECORDED  # the list of recorded rows cannot grow silently
    for r in read_csv("inline_sources.csv"):
        if r["kind"] == "recorded":
            expression, _, reason = r["key"].partition("; ")
            assert expression and len(reason) > 20, r


def test_descriptive_claims_have_a_nonempty_value_and_reason():
    values = {(r["section"], r["claim"]): r["value"] for r in read_csv("inline.csv")}
    for r in read_csv("inline_sources.csv"):
        if r["kind"] == "descriptive":
            assert values[(r["section"], r["claim"])].strip()
            assert len(r["key"]) > 20  # a reason, not a placeholder


def test_table_claims_repeat_a_fixture_cell():
    """A table claim prints the cell as the table does, or, marked "~", the cell rounded to fewer decimals."""
    values = {(r["section"], r["claim"]): r["value"] for r in read_csv("inline.csv")}
    for r in read_csv("inline_sources.csv"):
        if r["kind"] == "table":
            row, col = r["key"].rsplit("|", 1)
            cell = load(r["source"])[(row, col)]
            value = values[(r["section"], r["claim"])]
            if value.startswith("~"):
                assert agrees(value[1:], to_float(cell)), f"{r['claim']}: {cell}"
            else:
                assert cell == value, f"{r['claim']}: {cell}"


def run_computed(script):
    """{field: value} printed by a computed-claim script (one 'field<TAB>value' line each)."""
    fields = {}
    for line in run_script(script).splitlines():
        name, _, value = line.partition("\t")
        if value:
            fields[name] = float(value)
    return fields


def test_computed_claims_agree_with_their_scripts():
    """Each computed claim is recomputed from the shipped scores by its script and agrees with the paper."""
    printed = {(r["section"], r["claim"]): r["value"] for r in read_csv("inline.csv")}
    rows = [r for r in read_csv("inline_sources.csv") if r["kind"] == "computed"]
    assert rows
    fields = {script: run_computed(script) for script in sorted({r["source"] for r in rows})}
    failures = []
    for r in rows:
        key = (r["section"], r["claim"])
        values = [fields[r["source"]][k] for k in r["key"].split(";")]
        if not claim_agrees(printed[key], values):
            failures.append((key, printed[key], values))
    assert not failures, failures


def test_output_claims_agree_with_the_shipped_outputs():
    text = run_script(SCRIPT, "inline")
    evaluated = {}
    for line in filter(None, text.splitlines()):
        section, claim, *values = line.split("\t")
        evaluated[(section, claim)] = [float(v) for v in values]
    printed = {(r["section"], r["claim"]): r["value"] for r in read_csv("inline.csv")}
    outputs = [(r["section"], r["claim"]) for r in read_csv("inline_sources.csv")
               if r["kind"] in ("output", "recorded")]
    assert sorted(evaluated) == sorted(outputs)
    failures = []
    for key in outputs:
        if not claim_agrees(printed[key], evaluated[key]):
            failures.append((key, printed[key], evaluated[key]))
    assert not failures, failures


def test_values_taken_as_seed_42_come_from_runs_listed_first_for_seed_42():
    """A value read as '/0' (the first entry of a per-seed list) must come from a file whose seeds start with 42."""
    checked = 0
    for r in read_csv("inline_sources.csv"):
        if r["kind"] in ("output", "recorded") and "values/0" in r["key"]:
            for path in r["source"].split("+"):
                seeds = json.loads((REPO / "results" / path).read_text()).get("seeds")
                if seeds is not None:
                    assert seeds[0] == 42, (r["claim"], path)
                    checked += 1
    assert checked >= 3


# rows about the with-FF++ comparison; every other FF++-excluded row must read a *_noffpp output
WITH_FFPP = {"INV-B minus mean LOFO with FF++ (pp)", "INV-B minus mean LOFO with FF++ CI (pp)"}


def test_ffpp_excluded_rows_read_the_noffpp_outputs():
    rows = [r for r in read_csv("inline_sources.csv") if r["section"] == "supp:ffppexcluded"]
    assert rows
    for r in rows:
        if r["claim"] in WITH_FFPP:
            assert "noffpp" not in r["source"], r["claim"]
        else:
            assert r["kind"] == "output" and "noffpp" in r["source"], r["claim"]
