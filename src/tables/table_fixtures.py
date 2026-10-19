"""Helpers shared by the table tests: read the paper fixtures' row and column order and significance marks."""

import csv

from paperfix import FIXTURES, load


def fixture_columns(table_id):
    """Each row's columns in the order the fixture (the paper) lists them."""
    order: dict[str, list[str]] = {}
    for (row, col) in load(table_id):
        order.setdefault(row, []).append(col)
    return order


def fixture_sig(table_id):
    """{(row, col): True when the paper marks the cell significant}."""
    with open(FIXTURES / f"{table_id}.csv", newline="", encoding="utf-8") as handle:
        return {(r["row"], r["col"]): r["sig"] == "*" for r in csv.DictReader(handle)}
