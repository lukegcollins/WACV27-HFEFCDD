#!/usr/bin/env python3
"""Print the main paper's Tables 1-4 from the shipped camera-ready analysis outputs (twelve families, DFDM with Celeb-DF).

Format only: every cell is read from a shipped JSON file, rounded to the paper's precision and printed.
The only arithmetic is the unit change from an AUC-scale difference to percentage points (x100), and in
Table 4 the sign of the AURC difference: the shipped delta is best-single minus INV-B, the paper prints
INV-B minus best-single (negative is better, as selective risk is lower-is-better), so the sign flips.

Usage: python src/tables/main_tables.py {table1|table2|table3|table4|all}

Sources, all under results/:
  Table 1 baselines, fusion rows  analysis/operating_points_dfdm_alias/operating_points.json (LOFO block)
  Table 1 per-expert rows         analysis/perfamily_dfdm_alias/perfamily.json (macro / micro)
  Table 1 feature-fusion row      probe/feature_probe_dfdm_alias/multiseed/feature_probe_multiseed.json
  Table 2                         analysis/perfamily_dfdm_alias/perfamily.json
  Table 3                         analysis/leakage_table_dfdm_alias/leakage_table.json
  Table 4                         analysis/tail_dfdm_alias/tail_robustness.json
"""

import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "results"
OPERATING = RESULTS / "analysis" / "operating_points_dfdm_alias" / "operating_points.json"
PERFAMILY = RESULTS / "analysis" / "perfamily_dfdm_alias" / "perfamily.json"
LEAKAGE = RESULTS / "analysis" / "leakage_table_dfdm_alias" / "leakage_table.json"
TAIL = RESULTS / "analysis" / "tail_dfdm_alias" / "tail_robustness.json"
PROBE = RESULTS / "probe" / "feature_probe_dfdm_alias" / "multiseed" / "feature_probe_multiseed.json"

MINUS = "−"
# the paper's row order and labels -> the experts' keys in perfamily.json
EXPERTS = [("DINOv3", "dinov3"), ("V-JEPA 2.1", "vjepa"), ("FREQ-DCT", "freq"), ("FSFM", "fsfm")]
# the paper's family column labels -> the keys in perfamily.json
FAMILIES = [("CDF", "CDF"), ("DFDC", "DFDC"), ("DS", "DS"), ("FFpp", "FFpp"), ("DFD", "DFD-C23"), ("DeFo", "DeFo"),
            ("FAVC", "FAVC"), ("FFIW", "FFIW10K"), ("IDFv1", "IDFv1"), ("KoDF", "KoDF-BM"), ("PGF", "PGF"),
            ("UADFV", "UADFV")]
# the paper's fusion rows -> the combiner keys in operating_points.json
FUSION = [("best-single (DINOv3)", "best_single"), ("mean", "mean"), ("stack", "stack"),
          ("INV-B (recipe)", "invb"), ("gate (per-video)", "gate")]
PROTOCOLS = [("crossfit", "crossfit"), ("LODO", "lodo"), ("LOFO", "lofo")]


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def signed(value, decimals):
    """Format with an explicit sign and the paper's Unicode minus."""
    text = f"{abs(value):.{decimals}f}"
    if float(text) == 0:
        return text
    return ("+" if value > 0 else MINUS) + text


def line(label, cells, width):
    return f"{label:<{width}}" + " ".join(f"{c:>8}" for c in cells)


def table1():
    ops = _load(OPERATING)["by_protocol"]["lofo"]
    perfamily = _load(PERFAMILY)["rows"]
    probe = _load(PROBE)
    out = ["Table 1: single experts and fusion rules, honest LOFO, macro / micro AUC, pAUC, TPR and Brier",
           line("", ["macro AUC", "micro AUC", "pAUC@5%", "TPR@1%FPR", "Brier↓"], 26)]
    for label, key in EXPERTS:
        cells = [f"{perfamily[key]['macro']['mean']:.3f}", f"{perfamily[key]['micro']['mean']:.3f}", "--", "--", "--"]
        out.append(line(label, cells, 26))
    for label, key in FUSION:
        cells = [ops["rank"]["auc"][key]["mean"], ops["robustness"]["micro"]["auc"][key]["mean"],
                 ops["rank"]["pauc5"][key]["mean"], ops["rank"]["tpr1"][key]["mean"],
                 ops["calib"]["recal_brier"][key]["mean"]]
        out.append(line(label, [f"{c:.3f}" for c in cells], 26))
    cells = [probe["macro_auc"]["probe"]["mean"], probe["micro_auc"]["probe"]["mean"]]
    out.append(line("feature-fusion", [f"{c:.3f}" for c in cells] + ["--", "--", "--"], 26))
    return "\n".join(out)


def table2():
    perfamily = _load(PERFAMILY)["rows"]
    out = ["Table 2: per-family AUC, three-seed mean",
           line("", [name for name, _ in FAMILIES] + ["Macro"], 18)]
    for label, key in EXPERTS + [("INV-B (recipe)", "invb")]:
        cells = [perfamily[key]["cells"][fam]["mean"] for _, fam in FAMILIES] + [perfamily[key]["macro"]["mean"]]
        out.append(line(label, [f"{c:.3f}" for c in cells], 18))
    return "\n".join(out)


def table3():
    rows = _load(LEAKAGE)["rows"]
    out = ["Table 3: macro-AUC difference (pp) by held-out unit; * = paired cluster-bootstrap CI excludes 0",
           line("", [name for name, _ in PROTOCOLS], 28)]
    for label, pick in (("gate − mean (routing)", lambda r: r["gate_minus_mean"]["auc"]),
                        ("INV-B − mean (calibration)", lambda r: r["invb_minus_mean_auc"])):
        cells = []
        for _, key in PROTOCOLS:
            entry = pick(rows[key])
            cells.append(signed(100 * entry["delta"], 2) + (" *" if entry["significant"] else ""))
        out.append(f"{label:<28}" + "  ".join(f"{c:>9}" for c in cells))
    return "\n".join(out)


def table4():
    tail = _load(TAIL)["by_protocol"]
    columns = [("LOFO (honest)", "lofo"), ("crossfit (leaky)", "crossfit"), ("LODO (leaky)", "lodo")]
    # (paper label, entry, sign): the shipped AURC delta is best minus INV-B, the paper prints INV-B minus best
    rows = [("ALL-WRONG K2-K4 (↓tail)", lambda t: t["diversity_law"]["K2_minus_K4"], 1),
            ("worst-family AUC (INV-B−best)", lambda t: t["fusion_robustness"]["worst_family_auc"], 1),
            ("AURC, selective risk (−, better)", lambda t: t["fusion_robustness"]["aurc_lower"], -1),
            ("TPR@1% FPR (INV-B−best)", lambda t: t["fusion_robustness"]["tpr_at_1pct"], 1)]
    out = ["Table 4: tail metrics (pp); * = bootstrap CI excludes 0",
           line("", [name for name, _ in columns], 34)]
    for label, pick, sign in rows:
        cells = []
        for _, key in columns:
            entry = pick(tail[key])
            cells.append(signed(sign * 100 * entry["delta"], 1) + (" *" if entry["significant"] else ""))
        out.append(f"{label:<34}" + "  ".join(f"{c:>18}" for c in cells))
    return "\n".join(out)


TABLES = {"table1": table1, "table2": table2, "table3": table3, "table4": table4}


def main(argv):
    which = argv[1] if len(argv) > 1 else "all"
    if which != "all" and which not in TABLES:
        sys.exit(f"usage: main_tables.py {{{'|'.join(TABLES)}|all}}")
    for name in TABLES if which == "all" else [which]:
        print(TABLES[name]())
        print()


if __name__ == "__main__":
    main(sys.argv)
