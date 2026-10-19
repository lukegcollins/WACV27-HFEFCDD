#!/usr/bin/env python3
"""Print the supplementary Tables S1-S6, and the numbers quoted in the paper's text, from the shipped analysis outputs.

Format only: every cell is read from a shipped JSON file, rounded to the paper's precision and printed. The
arithmetic is limited to x100 (an AUC-scale difference to percentage points), a sign flip where the paper prints the
opposite difference, in S2 the mean over expert subsets, cells and seeds with a count of significant cells, and in S6
the sums over experts that the suite rows state. The inline evaluator adds only mean, min and max, sums, ratios,
differences of two shipped values, abs and counts of true or positive values.

Usage: python src/tables/supp_tables.py {S1|S2|S3|S4|S5|S6|inline|all}

Sources, all under results/:
  S1  analysis/tier1_theorem_k4/tier1_theorem.json                  pooled oracle ceiling and Brier
      analysis/operating_points_dfdm_alias/operating_points.json    seed-42 isotonic Brier of mean fusion
      analysis/winner_ceiling_k4_dfdm_alias/winner_ceiling.json     winner predictability q
      analysis/winner_routing_k4_dfdm_alias/winner_routing.json     hard-routed predicted winner
  S2  analysis/generality_dfdm_alias/generality_summary.json        fold x eval grand means
      analysis/generality_dfdm_alias/dataaxis/*                     crossfit and LODO folds
      probe/feature_probe_dfdm_alias/multiseed/...                  LOFO fold
  S3  analysis/family_robustness_dfdm_alias/family_robustness.json
  S4  analysis/family_robustness_tail/results.json
  S5  analysis/{leakage_table,tail,operating_points}_dfdm_alias and the same with _noffpp
  S6  efficiency/results.json
  inline  src/fixtures/paper/inline_sources.csv names, for every output or recorded claim, the file and the
          expression to evaluate; the 48-of-178 shared reals are counted from the shipped score files
"""

import ast
import csv
import glob
import json
import re
import sys
from pathlib import Path

from main_tables import signed

REPO = Path(__file__).resolve().parents[2]
RESULTS = REPO / "results"
INLINE_SOURCES = REPO / "src" / "fixtures" / "paper" / "inline_sources.csv"
A = RESULTS / "analysis"

TIER1 = A / "tier1_theorem_k4" / "tier1_theorem.json"
OPERATING = A / "operating_points_dfdm_alias" / "operating_points.json"
OPERATING_NOFFPP = A / "operating_points_dfdm_alias_noffpp" / "operating_points.json"
CEILING = A / "winner_ceiling_k4_dfdm_alias" / "winner_ceiling.json"
ROUTING = A / "winner_routing_k4_dfdm_alias" / "winner_routing.json"
GENERALITY = A / "generality_dfdm_alias" / "generality_summary.json"
DATAAXIS = A / "generality_dfdm_alias" / "dataaxis"
PROBE_MULTISEED = RESULTS / "probe" / "feature_probe_dfdm_alias" / "multiseed" / "feature_probe_multiseed.json"
FAMILY = A / "family_robustness_dfdm_alias" / "family_robustness.json"
FAMILY_TAIL = A / "family_robustness_tail" / "results.json"
LEAKAGE = A / "leakage_table_dfdm_alias" / "leakage_table.json"
LEAKAGE_NOFFPP = A / "leakage_table_dfdm_alias_noffpp" / "leakage_table.json"
TAIL = A / "tail_dfdm_alias" / "tail_robustness.json"
TAIL_NOFFPP = A / "tail_dfdm_alias_noffpp" / "tail_robustness.json"
EFFICIENCY = RESULTS / "efficiency" / "results.json"



def _load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def star(entry):
    return " *" if entry["significant"] else ""


def block(title, header, rows):
    """A title line, a header line of column names, then one line per row: label, then ' | ' between the cells."""
    out = [title, header]
    out += [f"{label} | " + " | ".join(cells) for label, cells in rows]
    return "\n".join(out)


# ---------------------------------------------------------------------------------------------------------------
# S1: corner-theorem evidence
# ---------------------------------------------------------------------------------------------------------------
def tableS1():
    tier1 = _load(TIER1)["by_k"]["4"]
    operating = _load(OPERATING)
    assert operating["seeds"][0] == 42  # values[0] below is the seed-42 run
    iso = operating["by_protocol"]["crossfit"]["calib"]["mean_iso"]["brier"]["values"][0]
    ceiling = _load(CEILING)
    routing = _load(ROUTING)
    delta = routing["ci_routed_minus"]["invb"]
    rows = [
        ("hard-corner oracle, macro AUC (ceiling)", [f"{tier1['corner_oracle_macro_auc']:.4f}"]),
        ("soft gate, Brier (↓)", [f"{tier1['gate_soft_brier']:.3f}"]),
        ("mean fusion, Brier: raw → +1 isotonic", [f"{tier1['mean_fusion_brier']:.3f}", f"{iso:.3f}"]),
        ("winner-predictability q (out-of-family)", [f"{ceiling['q_ceiling']:.2f}"]),
        ("four-way majority baseline", [f"{ceiling['q_majority']:.2f}"]),
        ("hard-route predicted winner, macro AUC", [f"{routing['macro_auc']['routed_hard']:.3f}"]),
        ("vs INV-B, paired Δ", [signed(100 * delta["delta"], 2) + star(delta)]),
    ]
    return block("Table S1: corner-theorem evidence, K=4 (hard-route delta in pp; * = paired CI excludes 0)",
                 "quantity | value (raw, +1 isotonic)", rows)


# ---------------------------------------------------------------------------------------------------------------
# S2: feature-fusion leakage decompositions
# ---------------------------------------------------------------------------------------------------------------
def _grand(summary, fold):
    """Grand mean (pp) of probe minus INV-B over every subset and seed, and the count of significant cells."""
    cells = [c for subset in summary.values() for c in subset[fold]]
    return 100 * sum(c["macro_d"] for c in cells) / len(cells), sum(bool(c["macro_sig"]) for c in cells), len(cells)


def _ladder(pattern):
    """Mean (pp) of probe minus INV-B over seeds, and significant seeds, from per-seed feature_probe.json files."""
    entries = [_load(p)["ci_probe_minus"]["invb"] for p in sorted(glob.glob(str(DATAAXIS / pattern)))]
    mean = 100 * sum(e["delta"] for e in entries) / len(entries)
    return mean, sum(bool(e["significant"]) for e in entries), len(entries)


def tableS2():
    summary = _load(GENERALITY)
    rows = []
    for label, fold in (("honest fold, family eval", "lofo"), ("honest fold, manip. eval", "audit"),
                        ("manip. fold, family eval", "mfe"), ("manip. fold, manip. eval", "lomo")):
        mean, sig, total = _grand(summary, fold)
        rows.append((label, [signed(mean, 2), f"{sig}/{total}"]))
    probe = _load(PROBE_MULTISEED)["probe_minus"]["invb"]
    ladder = [("crossfit fold", _ladder("k4_all_random_s*/feature_probe.json")),
              ("LODO fold", _ladder("k4_all_dataset_s*/feature_probe.json")),
              ("LOFO fold", (100 * probe["macro"]["mean"], probe["n_sig_macro"], len(probe["macro"]["values"])))]
    for label, (mean, sig, total) in ladder:
        rows.append((label, [signed(mean, 2), f"{sig}/{total}"]))
    return block("Table S2: feature-fusion leakage decompositions, probe minus INV-B macro AUC (pp), grand mean",
                 "fold (eval) | probe − INV-B macro AUC (pp) | #sig cells", rows)


# ---------------------------------------------------------------------------------------------------------------
# S3: LOFO robustness to alternative family definitions
# ---------------------------------------------------------------------------------------------------------------
def _ci(entry):
    return f"[{signed(100 * entry['lo'], 2)},{signed(100 * entry['hi'], 2)}]"


def tableS3():
    groupings = _load(FAMILY)["groupings"]
    labels = [("paper (honest LOFO)", "paper"), ("+ DeeperForensics→FFpp (coarser)", "merge_defo_ffpp"),
              ("split DFDC, DS (finer)", "split_dfdc_ds")]
    rows = []
    for label, key in labels:
        g = groupings[key]
        gate, invb = g["ci_auc"]["gate_minus_mean"], g["ci_auc"]["invb_minus_mean"]
        rows.append((label, [str(g["n_units"]), signed(100 * gate["delta"], 2) + star(gate), _ci(gate),
                             signed(100 * invb["delta"], 2) + star(invb), _ci(invb)]))
    return block("Table S3: LOFO robustness to family definitions, macro-AUC deltas vs mean fusion (pp, 95% CI)",
                 "family definition | units | gate−mean | gate−mean CI | INV-B−mean | INV-B−mean CI", rows)


# ---------------------------------------------------------------------------------------------------------------
# S4: tail robustness to alternative family definitions
# ---------------------------------------------------------------------------------------------------------------
def tableS4():
    groupings = _load(FAMILY_TAIL)["groupings"]
    labels = [("paper (DFDM→CDF)", "paper"), ("DFDM singleton (original)", "dfdm_singleton"),
              ("+ DeFo→FFpp (coarser)", "merge_defo_ffpp"), ("split DFDC, DS (finer)", "split_dfdc_ds")]
    rows = []
    for label, key in labels:
        g = groupings[key]
        cells = [g["diversity_law"]["K2_minus_K4"], g["fusion_robustness"]["worst_family_auc"],
                 g["fusion_robustness"]["aurc_lower"], g["fusion_robustness"]["tpr_at_1pct"]]
        # the shipped AURC delta is best minus INV-B, which is the paper's table-S4 sign (positive is better)
        rows.append((label, [str(g["n_units"])] + [signed(100 * c["delta"], 1) + star(c) for c in cells]))
    return block("Table S4: tail robustness to family definitions (honest LOFO, pp; * = bootstrap CI excludes 0)",
                 "family definition | units | ALL-WRONG K2-K4 | worst-family | AURC | TPR@1%", rows)


# ---------------------------------------------------------------------------------------------------------------
# S5: FF++ excluded from evaluation
# ---------------------------------------------------------------------------------------------------------------
def _s5_column(leakage, tail, operating):
    lk, tl, op = _load(leakage)["rows"], _load(tail)["by_protocol"]["lofo"], _load(operating)["by_protocol"]["lofo"]
    fr = tl["fusion_robustness"]
    delta = lambda entry, sign=1, d=2: signed(sign * 100 * entry["delta"], d) + star(entry)
    return {
        "LOFO INV-B−mean": delta(lk["lofo"]["invb_minus_mean_auc"]),
        "LOFO gate−mean": delta(lk["lofo"]["gate_minus_mean"]["auc"]),
        "LODO gate−mean": delta(lk["lodo"]["gate_minus_mean"]["auc"]),
        "crossfit gate−mean": delta(lk["crossfit"]["gate_minus_mean"]["auc"]),
        "ALL-WRONG K2-K4": delta(tl["diversity_law"]["K2_minus_K4"], d=1),
        "worst-family AUC (INV-B−best)": delta(fr["worst_family_auc"], d=1),
        # the paper prints INV-B minus best-single here (negative is better); the shipped delta is best minus INV-B
        "AURC (INV-B−best; ↓)": delta(fr["aurc_lower"], sign=-1, d=1),
        "TPR@1%FPR (INV-B−best)": delta(fr["tpr_at_1pct"], d=1),
        "macro AUC": f"{op['rank']['auc']['invb']['mean']:.3f}",
        "TPR@1%FPR": f"{op['rank']['tpr1']['invb']['mean']:.3f}",
    }


def tableS5():
    twelve = _s5_column(LEAKAGE, TAIL, OPERATING)
    eleven = _s5_column(LEAKAGE_NOFFPP, TAIL_NOFFPP, OPERATING_NOFFPP)
    rows = [(label, [twelve[label], eleven[label]]) for label in twelve]
    return block("Table S5: FF++ excluded from evaluation (deltas in pp; levels are LOFO INV-B; * = CI excludes 0)",
                 "quantity | 12 families (paper) | 11 families (no FF++)", rows)


# ---------------------------------------------------------------------------------------------------------------
# S6: per-video inference cost
# ---------------------------------------------------------------------------------------------------------------
def _cost(expert):
    p, f, t = expert["params"], expert["flops"], expert["throughput"]
    return {"params": p["total"] / 1e6, "train": p["trainable"] / 1e6, "gmacs": f["gmacs_per_video"],
            "ms": t["ms_per_video"], "peak": t["peak_mem_alloc_gb"]}


def _suite(costs):
    """Sum over experts, except the peak, which is the maximum (the experts run one after another)."""
    out = {k: sum(c[k] for c in costs) for k in ("params", "train", "gmacs", "ms")}
    out["peak"] = max(c["peak"] for c in costs)
    return out


def tableS6():
    experts = _load(EFFICIENCY)["experts"]
    four = [_cost(experts[k]) for k in ("dinov3", "vjepa", "freq", "fsfm")]
    five = four + [_cost(experts["xclip"])]
    labelled = [("DINOv3 ViT-L/16 (LoRA)", four[0]), ("V-JEPA 2.1 ViT-L (LoRA)", four[1]), ("FREQ-DCT CNN", four[2]),
                ("FSFM ViT-L/16 (frozen)", four[3]), ("K=4 (fusion or routing)", _suite(four)),
                ("+ X-CLIP ViT-L/14 (K=5)", _suite(five))]
    rows = []
    for label, c in labelled:
        # FSFM's trainable parameters are the 2,050-parameter head, which the paper prints as 0.002 M
        train = f"{c['train']:.3f}" if c["train"] < 0.01 else f"{c['train']:.1f}"
        rows.append((label, [f"{c['params']:.1f}", train, f"{c['gmacs']:.0f}", f"{c['ms']:.1f}", f"{c['peak']:.1f}"]))
    return block("Table S6: per-video inference cost as scored (32 frames per video, one RTX 4090)",
                 "expert | params (M) | train. (M) | GMACs /video | ms/video @4090 | peak (GB)", rows)


# ---------------------------------------------------------------------------------------------------------------
# Inline numbers: evaluate the expression that inline_sources.csv names for each output claim
# ---------------------------------------------------------------------------------------------------------------
def _walk(node, parts):
    """Follow a '/'-separated path through dicts and lists; '*' fans out over every child (dicts in key order)."""
    if not parts:
        return [node]
    head, rest = parts[0], parts[1:]
    if head == "*":
        children = node.values() if isinstance(node, dict) else node
        return [leaf for child in children for leaf in _walk(child, rest)]
    key = int(head) if isinstance(node, list) else head
    return _walk(node[key], rest)


class _Source:
    """One or more result files (a glob may match several); P(path) reads the same path from each.

    A score file (videos.csv) is not read as JSON; reals(i) and shared_reals(i, j) count its real videos.
    """

    def __init__(self, spec):
        self.documents, self.scores = [], []
        for pattern in spec.split("+"):
            paths = sorted(glob.glob(str(RESULTS / pattern)))
            assert paths, f"no file matches {pattern}"
            if pattern.endswith(".csv"):
                self.scores += paths
            else:
                self.documents.append([_load(p) for p in paths])

    def real_ids(self, index):
        """The video ids of the real (label 0) videos in the index-th score file."""
        with open(self.scores[index], newline="", encoding="utf-8") as handle:
            return {r["video_id"] for r in csv.DictReader(handle) if r["label"] == "0"}

    def read(self, which, path):
        found = [leaf for document in self.documents[which] for leaf in _walk(document, path.split("/"))]
        many = "*" in path or len(self.documents[which]) > 1
        return found if many else found[0]


def _flat(args):
    out = []
    for a in args:
        out += _flat(a) if isinstance(a, (list, tuple)) else [a]
    return out


_FUNCTIONS = {
    "mean": lambda *a: sum(_flat(a)) / len(_flat(a)),
    "sum": lambda *a: sum(_flat(a)),
    "min": lambda *a: min(_flat(a)),
    "max": lambda *a: max(_flat(a)),
    "len": lambda x: len(x),
    "count": lambda x: sum(1 for v in x if (v is True or (v is not False and v > 0))),
    "abs": lambda x: [abs(v) for v in x] if isinstance(x, list) else abs(x),
}
_OPERATORS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
              ast.Div: lambda a, b: a / b}


def _evaluate(node, source):
    """A small whitelist evaluator: numbers, + - * /, unary minus, the functions above, and P/Q/R path reads."""
    if isinstance(node, ast.Expression):
        return _evaluate(node.body, source)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_evaluate(node.operand, source)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left, source), _evaluate(node.right, source))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name in ("P", "Q", "R"):
            (arg,) = node.args
            assert isinstance(arg, ast.Constant) and isinstance(arg.value, str), "a path is a string literal"
            return source.read("PQR".index(name), arg.value)
        if name == "reals":
            return len(source.real_ids(_evaluate(node.args[0], source)))
        if name == "shared_reals":
            first, second = (source.real_ids(_evaluate(a, source)) for a in node.args)
            return len(first & second)
        return _FUNCTIONS[name](*[_evaluate(a, source) for a in node.args])
    raise ValueError(f"expression not allowed: {ast.dump(node)}")


def evaluate(spec, key):
    """Values for one output or recorded claim: a list of numbers. Strings such as '3/3' count as their numbers."""
    source = _Source(spec)
    values = []
    for term in key.split(";"):
        value = _evaluate(ast.parse(term.strip(), mode="eval"), source)
        if isinstance(value, str):
            values += [float(t) for t in re.findall(r"\d+(?:\.\d+)?", value)]
        else:
            values.append(value)
    return values


def inline():
    """One line per output or recorded claim: section, claim, then the evaluated values, separated by tabs.

    A recorded key is the expression, then "; " and the reason it is recorded rather than recomputed.
    """
    out = []
    with open(INLINE_SOURCES, newline="", encoding="utf-8") as handle:
        for r in csv.DictReader(handle):
            if r["kind"] in ("output", "recorded"):
                expression = r["key"].split("; ", 1)[0] if r["kind"] == "recorded" else r["key"]
                values = evaluate(r["source"], expression)
                out.append("\t".join([r["section"], r["claim"]] + [repr(float(v)) for v in values]))
    return "\n".join(out)


TABLES = {"S1": tableS1, "S2": tableS2, "S3": tableS3, "S4": tableS4, "S5": tableS5, "S6": tableS6, "inline": inline}


def main(argv):
    which = argv[1] if len(argv) > 1 else "all"
    if which != "all" and which not in TABLES:
        sys.exit(f"usage: supp_tables.py {{{'|'.join(TABLES)}|all}}")
    for name in TABLES if which == "all" else [which]:
        print(TABLES[name]())
        print()


if __name__ == "__main__":
    main(sys.argv)
