#!/usr/bin/env python3
"""Tier A: recompute every shipped analysis output from the shipped per-video scores with the released code
(src/routing), and compare each result with the shipped file.

Each entry below runs one released entry point with the camera-ready arguments into a fresh directory, then
compares every file of the shipped output directory with its recomputed twin: JSON leaf by leaf (numbers at
abs <= 1e-9 and of the same kind, int or float; everything else equal), Markdown and LaTeX byte for byte, with
differing lines named. The arguments come from what each output records (its JSON config, its Markdown header)
and from the records in results/evidence; where a record names a Workbench path or `tools.routing`, the entry uses
the equivalent in this repository (results/scores, routing.*).

Usage:
    uv run python src/reproduce.py                      # every entry, in a temporary directory; writes
                                                        # results/REPRODUCE_REPORT.md
    uv run python src/reproduce.py --only tail_dfdm_alias --out DIR   # one entry (and what it reads), kept in DIR
    uv run python src/reproduce.py --out DIR --compare-only           # compare what DIR holds, run nothing
    uv run python src/reproduce.py --list               # entries, arguments, and what is not recomputed

    A run of every entry, or --compare-only without --only, rewrites the tracked results/REPRODUCE_REPORT.md,
    including the run date, the CPU count and the wall times it records; commit the new report or restore it.

Notes on the entries:
    run_tail_family_robustness first checks its DFDM-singleton row against a committed tail output. That reference
    was the pre-correction analysis/tail output, which does not ship; the shipped DFDM-singleton row (which passed
    that check when the output was made) stands in for it.
    run_equivalence is compared for its gate-minus-mean block only: its probe-minus-invb block was re-fitted from
    per-frame features, which do not ship.
    The generality summaries, the feature-probe multi-seed summaries and the 64-frame verdict are recomputed from
    the shipped feature-probe cells (the cells themselves need features).
    Outputs that need features or a GPU are listed in NOT_RECOMPUTED with what a recompute would take.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from importlib.metadata import version
from pathlib import Path

SRC = Path(__file__).resolve().parent
REPO = SRC.parent
RESULTS = REPO / "results"
ANALYSIS = RESULTS / "analysis"
PROBE = RESULTS / "probe"
REPORT = RESULTS / "REPRODUCE_REPORT.md"
TOL = 1e-9
SEEDS = ("42", "137", "1729")
K4 = ("vjepa", "dinov3", "fsfm", "freq")
K5 = (*K4, "xclip")
TIMINGS = "_timings.json"


# ---------------------------------------------------------------------------------------------- entry inputs
def _guard_reference(out_dir: Path) -> None:
    """The tail-family guard's reference: the shipped dfdm_singleton row, in the shape of a tail_robustness.json."""
    shipped = json.loads((ANALYSIS / "family_robustness_tail" / "results.json").read_text())
    path = out_dir / "_inputs" / "tail_guard_dfdm_singleton.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"by_protocol": {"lofo": shipped["groupings"]["dfdm_singleton"]}}, indent=2))


def _saved_probe_root(out_dir: Path) -> None:
    """run_equivalence's saved-CI mode reads <root>/feature_probe_s<seed>/feature_probe.json: the shipped LOFO cells.

    They feed only the probe-minus-invb block, which is not compared."""
    for seed in SEEDS:
        dst = out_dir / "_inputs" / "saved_probe" / f"feature_probe_s{seed}" / "feature_probe.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(PROBE / "feature_probe_dfdm_alias" / f"s{seed}" / "feature_probe.json", dst)


# ---------------------------------------------------------------------------------------------- entries
@dataclass
class Entry:
    name: str                    # the entry, and the directory its recomputed output goes to under the output root
    module: str                  # the released entry point
    args: tuple[str, ...]        # camera-ready arguments; {scores}, {results}, {out} are filled in at run time
    source: str                  # where the arguments come from
    shipped: str = ""            # the shipped output directory, relative to results/ (default analysis/<name>)
    needs: tuple[str, ...] = ()  # entries whose recomputed output this one reads
    prepare: Callable[[Path], None] | None = None
    # file -> (where the part that cannot be recomputed starts: a JSON top-level key or a Markdown line, reason)
    partial: dict[str, tuple[str, str]] = field(default_factory=dict)
    # recomputed file -> its shipped twin outside the shipped directory, relative to results/
    elsewhere: dict[str, str] = field(default_factory=dict)
    # subdirectories of the recomputed output that are inputs, not outputs; any other subdirectory is an error
    input_subdirs: tuple[str, ...] = ()

    def shipped_dir(self) -> Path:
        return RESULTS / (self.shipped or f"analysis/{self.name}")


SCORES_SEEDS = ("--scores-root", "{scores}", "--seeds", *SEEDS, "--fsfm-seed", "42")
OP_ARGS = (*SCORES_SEEDS, "--protocols", "crossfit", "lodo", "lofo", "--n-boot", "2000", "--ci-seed", "0")
TAIL_ARGS = (*SCORES_SEEDS, "--protocols", "lofo", "crossfit", "lodo", "--ci-seed", "0")
OP_SOURCE = ("operating_points.json records seeds, protocols and n_boot; ci-seed 0 is the default, and "
             "FFPP_EXCLUDED_VERDICT.md records that this default run reproduced the shipped JSON byte for byte")
TAIL_SOURCE = ("tail_robustness.json records seeds and protocol order; n-boot 2000 and ci-seed 0 are the defaults, "
               "as recorded for the same pipeline in family_robustness_tail/results.json")
NEEDS_FEATURES = "needs features (not shipped)"
EQUIVALENCE_REASON = (f"{NEEDS_FEATURES}: the shipped block was re-fitted from per-frame features of the four "
                      "experts (source: features, exact percentile bootstrap)")


def _probe_summary(kind: str) -> Entry:
    """One of the four feature-probe multi-seed summaries, from the shipped per-seed cells s42, s137, s1729."""
    prefix = f"{kind}_" if kind else ""
    cells = tuple(f"{{results}}/probe/feature_probe_dfdm_alias/{prefix}s{s}" for s in SEEDS)
    return Entry(f"feature_probe_{prefix}multiseed", "routing.feature_probe_summary", ("--probe-dirs", *cells),
                 "module usage line (--probe-dirs the s42, s137, s1729 cells, in that order: the order of every "
                 "values list in the shipped JSON); reads the shipped probe cells, not scores",
                 shipped=f"probe/feature_probe_dfdm_alias/{prefix}multiseed")


ENTRIES = [
    Entry("operating_points_dfdm_alias", "routing.run_operating_points", OP_ARGS, OP_SOURCE),
    Entry("operating_points_dfdm_alias_noffpp", "routing.run_operating_points", (*OP_ARGS, "--exclude-family", "FFpp"),
          "operating_points.json records excluded_families [FFpp]; the rest as the twelve-family run "
          "(FFPP_EXCLUDED_VERDICT.md: grouping, seeds, metrics and bootstrap as in the paper)"),
    Entry("operating_points_k5_dfdm_alias", "routing.run_operating_points_k5",
          (*SCORES_SEEDS, "--protocols", "lofo", "crossfit", "--n-boot", "500", "--ci-seed", "0"),
          "operating_points.json records seeds, protocols [lofo, crossfit] and n_boot 500 (K5_LOFO_AND_ALIAS_VERDICT.md:"
          " sequential re-run at n-boot 500); the wrapper's usage line gives --protocols lofo crossfit"),
    Entry("leakage_table_dfdm_alias", "routing.run_leakage_table",
          ("--in", "{out}/operating_points_dfdm_alias/operating_points.json"),
          "module usage line (--in the regenerated operating_points.json); reads the recomputed twelve-family run",
          needs=("operating_points_dfdm_alias",)),
    Entry("leakage_table_dfdm_alias_noffpp", "routing.run_leakage_table",
          ("--in", "{out}/operating_points_dfdm_alias_noffpp/operating_points.json", "--exclude-family", "FFpp"),
          "leakage_table.json records excluded_families [FFpp]; reads the recomputed FF++-excluded run",
          needs=("operating_points_dfdm_alias_noffpp",)),
    Entry("leakage_table_k5_dfdm_alias", "routing.run_leakage_table",
          ("--in", "{out}/operating_points_k5_dfdm_alias/operating_points.json"),
          "K5_LOFO_AND_ALIAS_VERDICT.md (artefacts made from the K=5 operating points); reads the recomputed K=5 run",
          needs=("operating_points_k5_dfdm_alias",)),
    Entry("tail_dfdm_alias", "routing.run_tail_robustness", (*TAIL_ARGS, "--n-boot", "2000"), TAIL_SOURCE),
    Entry("tail_dfdm_alias_noffpp", "routing.run_tail_robustness",
          (*TAIL_ARGS, "--n-boot", "2000", "--exclude-family", "FFpp"),
          "tail_robustness.json records excluded_families [FFpp]; the rest as the twelve-family run"),
    Entry("tail_k5_dfdm_alias", "routing.run_tail_robustness", (*TAIL_ARGS, "--n-boot", "500", "--experts", *K5),
          "tail_robustness.json records seeds and protocols; K5_LOFO_AND_ALIAS_VERDICT.md: five experts, 500-iter "
          "paired family-cluster bootstrap"),
    Entry("perfamily_dfdm_alias", "routing.make_perfamily_table", SCORES_SEEDS,
          "perfamily.json records seeds; fsfm seed 42 as recorded by every other analysis"),
    Entry("family_robustness_dfdm_alias", "routing.run_family_robustness",
          (*SCORES_SEEDS, "--n-boot", "2000", "--ci-seed", "0",
           "--baseline-json", "{results}/analysis/operating_points_dfdm_alias/operating_points.json"),
          "family_robustness.json records seeds, fsfm_seed, n_boot and ci_seed; the guard reads the shipped "
          "operating points (the committed file it was written against)"),
    Entry("family_robustness_tail", "routing.run_tail_family_robustness",
          (*SCORES_SEEDS, "--n-boot", "2000", "--ci-seed", "0", "--experts", *K4,
           "--tail-json", "{out}/_inputs/tail_guard_dfdm_singleton.json"),
          "results.json records seeds, fsfm_seed, n_boot, ci_seed and experts; the Repro block of "
          "TAIL_FAMILY_ROBUSTNESS.md (python -m tools.routing.run_tail_family_robustness with Workbench paths) "
          "translated to routing.run_tail_family_robustness and results/scores; --tail-json is the stand-in "
          "guard reference (see the module notes)",
          prepare=_guard_reference),
    Entry("tier1_theorem_k4", "routing.run_tier1_theorem", ("--scores-root", "{scores}", "--seed", "42"),
          "tier1_theorem.json records n_videos (43,452, the seed-42 join); seed 42 is the default"),
    Entry("winner_ceiling_k4_dfdm_alias", "routing.run_winner_ceiling",
          ("--scores-root", "{scores}", "--seed", "42", "--fsfm-seed", "42", "--experts", *K4, "--protocol", "lofo"),
          "winner_ceiling.json records protocol and experts; seed 42 is the default (REGEN_ALIAS log: 43,452 videos)"),
    Entry("winner_routing_k4_dfdm_alias", "routing.run_winner_routing",
          ("--scores-root", "{scores}", "--experts", *K4, "--seed", "42", "--fsfm-seed", "42", "--n-boot", "2000"),
          "winner_routing.json records experts (order kept) and n_boot; seed 42 is the default"),
    Entry("multiseed", "routing.run_multiseed_summary", (*SCORES_SEEDS, "--n-boot", "2000"),
          "multiseed_summary.json records seeds and experts_by_k; the Markdown header records FSFM s42 and 2000-boot"),
    Entry("multiseed_k5", "routing.run_multiseed_summary", (*SCORES_SEEDS, "--n-boot", "2000", "--experts", *K5),
          "multiseed_summary.json records seeds and experts_by_k up to K=5; the Markdown header records 2000-boot"),
    Entry("equivalence_dfdm_alias_featprobe", "routing.run_equivalence",
          ("--scores-root", "{scores}", "--analysis-root", "{out}/_inputs/saved_probe", "--probe-mode", "saved",
           "--seeds", *SEEDS, "--fsfm-seed", "42", "--n-boot", "2000", "--ci-seed", "0", "--probe-c", "0.003",
           "--margins", "0.0024", "0.005", "0.01"),
          "equivalence.json records seeds, fsfm_seed, n_boot, ci_seed, probe_C and margins; --probe-mode saved "
          "because the features mode needs per-frame features",
          prepare=_saved_probe_root,
          partial={"equivalence.json": ("probe_minus_invb", EQUIVALENCE_REASON),
                   "equivalence.md": ("## Claim 2", EQUIVALENCE_REASON)}),
    Entry("generality_dfdm_alias", "routing.run_generality_summary",
          ("--root", "{results}/analysis/generality_dfdm_alias"),
          "module usage line (--root the generality directory); reads the shipped feature-probe cells, not scores"),
    Entry("generality_dfdm_alias_repro_2026-09-23", "routing.run_generality_summary",
          ("--root", "{results}/analysis/generality_dfdm_alias_repro_2026-09-23"),
          "as generality_dfdm_alias, on the cells of the 2026-09-23 CPU re-fit (the second reference)"),
    _probe_summary(""),
    _probe_summary("audit"),
    _probe_summary("lomo"),
    _probe_summary("nested"),
    Entry("frames64_3seed_verdict", "routing.make_frames64_3seed_verdict", (),
          "FRAMES64_3SEED_VERDICT.md records the script (make_frames64_3seed_verdict.py); it takes no inputs on the "
          "command line and reads the shipped frames64, _anchor_s42_rehost and probe_k3_vdq cells",
          shipped="analysis/generality_dfdm_alias/frames64",
          elsewhere={"FRAMES64_3SEED_VERDICT.md": "evidence/FRAMES64_3SEED_VERDICT.md"}),
]
BY_NAME = {e.name: e for e in ENTRIES}

# shipped outputs that Tier A does not recompute: name -> (what it needs, what a recompute would take)
FEATURE_PROBE = ("python -m routing.run_feature_probe --features-root FEATURES --experts dinov3--32FA_s<seed> "
                 "vjepa--32FC_s<seed> freq--32FA_s<seed> fsfm--32FA_s42 --n-boot 1000 --seed 0")
NOT_RECOMPUTED = {
    "feature_probe_dfdm_alias (per-seed cells)": (
        NEEDS_FEATURES,
        (f"results/probe: per-frame features.npz of the four experts per seed; {FEATURE_PROBE}, with --nested "
         "(nested_*), --fold-mode family --eval-mode manip (audit_*) or --lomo (lomo_*) as each JSON records. The "
         "four *multiseed summaries over these cells are recomputed (entries above).")),
    "content_router": (
        NEEDS_FEATURES,
        ("per-video X-CLIP features (per_dataset/*/features.npz of xclip--32XC_s42). Recorded Repro line, "
         "translated: python -m routing.run_content_router --scores-root results/scores --gate-features "
         "<xclip--32XC_s42 with features> --seeds 42 137 1729 --fsfm-seed 42 --n-boot 2000 --out OUT/content_router")),
    "equivalence_dfdm_alias_featprobe (probe_minus_invb)": (
        NEEDS_FEATURES,
        ("the same features as feature_probe_dfdm_alias; with them, run_equivalence --probe-mode features "
         "--features-root FEATURES recomputes the block. The gate-minus-mean block is recomputed (entry above).")),
    "generality_dfdm_alias (probe cells, dataaxis, frames64 cells)": (
        NEEDS_FEATURES,
        (f"each probe_<subset>_<protocol>_s<seed>, dataaxis and frames64 cell is a run_feature_probe output "
         f"({FEATURE_PROBE}, subset and modes as each JSON records; frames64 on the 64-frame features). The "
         "summaries over the shipped cells and frames64_3seed_verdict.json are recomputed (entries above).")),
    "generality_dfdm_alias_repro_2026-09-23 (probe cells)": (
        NEEDS_FEATURES, "as generality_dfdm_alias; see the second-reference section."),
    "efficiency": (
        "needs GPU timing",
        ("results/efficiency/results.json: python -m routing.run_efficiency on a GPU with the expert checkpoints and "
         "the Workbench model code (src.configs, src.lightning); wall-clock timings are not reproducible to 1e-9.")),
}
# the shipped top-level directories under results/analysis and results/probe that NOT_RECOMPUTED covers
NOT_RECOMPUTED_DIRS = {"content_router", "feature_probe_dfdm_alias"}

# genuinely volatile fields: (entry, file, key) -> reason
IGNORE = {
    ("family_robustness_tail", "results.json", "check.against"): (
        "path of the guard reference file: the shipped run read the pre-correction analysis/tail output in the "
        "Workbench, this run reads the stand-in under its output directory"),
    ("frames64_3seed_verdict", "FRAMES64_3SEED_VERDICT.md", "line 3"): (
        "time: the line opens with the generation timestamp (datetime.now()); the anchor kind it also carries is "
        "compared in frames64_3seed_verdict.json"),
}


# ---------------------------------------------------------------------------------------------- running
def run_module(module: str, *args: str) -> str:
    """Run one released entry point from src/ with the current interpreter and return its stdout."""
    env = dict(os.environ, MPLBACKEND="Agg")
    done = subprocess.run([sys.executable, "-m", module, *args], cwd=SRC, env=env, capture_output=True, text=True,
                          check=False)
    if done.returncode:
        raise RuntimeError(f"{module} exited {done.returncode}\n{done.stderr[-4000:]}")
    return done.stdout


def _fill(arg: str, out_dir: Path) -> str:
    return arg.format(scores=RESULTS / "scores", results=RESULTS, out=out_dir)


def shown_args(entry: Entry) -> str:
    """The entry's command line as the report prints it (repository-relative, OUT for the output root)."""
    args = [a.format(scores="results/scores", results="results", out="OUT") for a in entry.args]
    return " ".join(["python", "-m", entry.module, *args, "--out", f"OUT/{entry.name}"])


def run(entry: Entry, out_dir: Path) -> float:
    """Recompute one entry into out_dir/<name> (after anything it reads); return its wall-clock seconds."""
    for need in entry.needs:
        if not (out_dir / need).is_dir():
            run(BY_NAME[need], out_dir)
    if entry.prepare:
        entry.prepare(out_dir)
    target = out_dir / entry.name
    if target.exists():
        shutil.rmtree(target)
    start = time.perf_counter()
    run_module(entry.module, *(_fill(a, out_dir) for a in entry.args), "--out", str(target))
    seconds = time.perf_counter() - start
    timings = out_dir / TIMINGS
    record = json.loads(timings.read_text()) if timings.exists() else {}
    record[entry.name] = seconds
    timings.write_text(json.dumps(record, indent=2))
    return seconds


# ---------------------------------------------------------------------------------------------- comparing
def _is_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def diff_json(want, got, key: str = "") -> list[tuple[str, object, object]]:
    """Every leaf where `got` differs from `want`: (key, shipped, recomputed). Numbers agree at abs <= TOL and must
    be of the same kind (an int is not equal to a float); bools compare as bools, never as numbers."""
    if isinstance(want, dict) and isinstance(got, dict):
        out = []
        for k in sorted(set(want) | set(got), key=str):
            sub = f"{key}.{k}" if key else str(k)
            if k not in want or k not in got:
                out.append((sub, want.get(k, "(absent)"), got.get(k, "(absent)")))
            else:
                out.extend(diff_json(want[k], got[k], sub))
        return out
    if isinstance(want, list) and isinstance(got, list):
        if len(want) != len(got):
            return [(key, f"{len(want)} items", f"{len(got)} items")]
        return [d for i, (w, g) in enumerate(zip(want, got)) for d in diff_json(w, g, f"{key}[{i}]")]
    if _is_number(want) and _is_number(got):
        if isinstance(want, int) != isinstance(got, int):
            return [(key, want, got)]
        if math.isnan(want) and math.isnan(got):
            return []
        same = want == got or abs(want - got) <= TOL
        return [] if same else [(key, want, got)]
    if type(want) is not type(got) or want != got:
        return [(key, want, got)]
    return []


def _endings(text: str) -> str:
    crlf = text.count("\r\n")
    return f"{crlf} CRLF line endings, {'ends' if text.endswith(chr(10)) else 'does not end'} with a newline"


def diff_text(want: str, got: str) -> list[tuple[str, str, str]]:
    """Every line where `got` differs from `want`: ("line N", shipped line, recomputed line). Texts that differ only
    in line endings or the final newline give one ("line endings", shipped, recomputed) difference."""
    if want == got:
        return []
    w, g = want.splitlines(), got.splitlines()
    out = [(f"line {i + 1}", a, b) for i, (a, b) in enumerate(zip(w, g)) if a != b]
    longer = w if len(w) > len(g) else g
    for i in range(min(len(w), len(g)), len(longer)):
        out.append((f"line {i + 1}", w[i] if i < len(w) else "(absent)", g[i] if i < len(g) else "(absent)"))
    if not out:
        out.append(("line endings", _endings(want), _endings(got)))
    return out


def count_leaves(x) -> int:
    if isinstance(x, dict):
        return sum(count_leaves(v) for v in x.values())
    if isinstance(x, list):
        return sum(count_leaves(v) for v in x)
    return 1


def _cut(text: str, marker: str, where: str) -> str:
    """The text before the first line that starts with `marker`; ValueError naming `where` if there is none."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(marker):
            return "\n".join(lines[:i])
    raise ValueError(f"{where}: partial marker {marker!r} not found")


@dataclass
class FileResult:
    diffs: list[tuple[str, object, object]]
    ignored: list[tuple[str, object, object]]
    byte_identical: bool
    compared: str
    kind: str              # json, text, missing (one side absent) or subdir
    partial: bool = False

    def verdict(self) -> str:
        if self.diffs:
            return f"**{len(self.diffs)} differences**"
        if self.kind == "subdir":
            return "input, not compared"
        if self.byte_identical:
            return "byte-identical"
        text = "equal at 1e-9" if self.kind == "json" else "identical"
        if self.partial:
            text += " in the compared part"
        if self.ignored:
            text += " apart from ignored " + ("fields" if self.kind == "json" else "lines")
        return text


def compare(entry: Entry, out_dir: Path) -> dict[str, FileResult]:
    """Compare every file of the shipped output directory (and any shipped twin kept elsewhere) with the recomputed
    file. A recomputed subdirectory is listed; unless it is one of the entry's input subdirectories it is an error."""
    shipped_dir, got_dir = entry.shipped_dir(), out_dir / entry.name
    shipped = {p.name: p for p in shipped_dir.iterdir() if p.is_file()}
    shipped.update({name: RESULTS / rel for name, rel in entry.elsewhere.items()})
    written = {p.name: p for p in got_dir.iterdir() if p.is_file()} if got_dir.is_dir() else {}
    results = {}
    for name in sorted(set(shipped) | set(written)):
        if name not in written or name not in shipped:
            what = "(not written)" if name not in written else "(not shipped)"
            results[name] = FileResult([("(file)", name if name in shipped else "(absent)", what)], [], False, "-",
                                       "missing")
            continue
        where = f"{entry.name}/{name}"
        a, b = shipped[name].read_text(encoding="utf-8"), written[name].read_text(encoding="utf-8")
        cut = entry.partial.get(name, (None, ""))[0]
        if name.endswith(".json"):
            want, got = json.loads(a), json.loads(b)
            if cut:
                if not (isinstance(want, dict) and isinstance(got, dict) and cut in want and cut in got):
                    raise ValueError(f"{where}: partial key {cut!r} not found in both the shipped and recomputed file")
                want, got = ({k: v for k, v in d.items() if k != cut} for d in (want, got))
            diffs, compared, kind = diff_json(want, got), f"{count_leaves(want)} leaves", "json"
        else:
            if cut:
                a, b = _cut(a, cut, f"{where} (shipped)"), _cut(b, cut, f"{where} (recomputed)")
            diffs, compared, kind = diff_text(a, b), f"{len(a.splitlines())} lines", "text"
        keep = [d for d in diffs if (entry.name, name, d[0]) not in IGNORE]
        # a recomputed path is shown relative to the output root, so the report names no local directory
        ignored = [(k, x, y.replace(str(out_dir), "OUT") if isinstance(y, str) else y)
                   for k, x, y in diffs if (entry.name, name, k) in IGNORE]
        same_bytes = shipped[name].read_bytes() == written[name].read_bytes()
        results[name] = FileResult(keep, ignored, same_bytes, compared, kind, partial=bool(cut))
    subdirs = sorted(p.name for p in got_dir.iterdir() if p.is_dir()) if got_dir.is_dir() else []
    for sub in subdirs:
        if sub in entry.input_subdirs:
            results[f"{sub}/"] = FileResult([], [], False, "input subdirectory, not compared", "subdir")
        else:
            results[f"{sub}/"] = FileResult([("(subdirectory)", "(not expected)", sub)], [], False,
                                            "recomputed subdirectory, not compared", "subdir")
    return results


def compared_files(results: dict[str, FileResult]) -> int:
    """How many files were compared with a shipped twin (both sides present)."""
    return sum(r.kind in ("json", "text") for r in results.values())


def reproduce(entry: str, out_dir: Path) -> dict[str, list[str]]:
    """Recompute one entry into out_dir and return {output file: differing keys} (empty lists when it matches)."""
    e = BY_NAME[entry]
    run(e, Path(out_dir))
    return {name: [d[0] for d in r.diffs] for name, r in compare(e, Path(out_dir)).items()}


def seed_cells(doc: dict, seed: int, protocols=None) -> dict[str, object]:
    """The cells of an operating_points.json that belong to one seed: each mean/std/values block's value for that
    seed, plus the best-single name (recorded for the first seed only)."""
    i, n = doc["seeds"].index(seed), len(doc["seeds"])
    cells = {}

    def walk(node, key):
        if not isinstance(node, dict):
            return
        if set(node) == {"mean", "std", "values"}:
            if node["values"]:  # a metric a block does not have is an empty aggregate
                if len(node["values"]) != n:
                    raise ValueError(f"{key}: {len(node['values'])} values for {n} seeds")
                cells[key] = node["values"][i]
            return
        for k, v in node.items():
            walk(v, f"{key}.{k}")

    for proto in protocols or doc["protocols"]:
        block = doc["by_protocol"][proto]
        if i == 0:
            cells[f"{proto}.best_single_name"] = block["best_single_name"]
        walk(block, proto)
    return cells


# ---------------------------------------------------------------------------------------------- second reference
def second_reference() -> tuple[int, int, int]:
    """Compare the 2026-09-23 re-fit's probe cells with the archive's: (cells, cells equal at TOL, byte-identical).

    The two trees must hold the same set of probe cells."""
    a, b = ANALYSIS / "generality_dfdm_alias", ANALYSIS / "generality_dfdm_alias_repro_2026-09-23"
    cells_a = sorted(p.name for p in a.glob("probe_*") if p.is_dir())
    cells = sorted(p.name for p in b.glob("probe_*") if p.is_dir())
    if cells != cells_a:
        raise ValueError(f"probe cells differ: only in the archive {sorted(set(cells_a) - set(cells))}, "
                         f"only in the re-fit {sorted(set(cells) - set(cells_a))}")
    equal = same = 0
    for c in cells:
        x, y = a / c / "feature_probe.json", b / c / "feature_probe.json"
        equal += not diff_json(json.loads(x.read_text()), json.loads(y.read_text()))
        same += x.read_bytes() == y.read_bytes() and (a / c / "feature_probe.md").read_bytes() == (
            b / c / "feature_probe.md").read_bytes()
    return len(cells), equal, same


# ---------------------------------------------------------------------------------------------- report
def _minutes(seconds: float | None) -> str:
    return "-" if seconds is None else f"{int(seconds // 60)}:{round(seconds % 60):02d}"


def _short(x) -> str:
    text = json.dumps(x) if not isinstance(x, str) else x
    return text if len(text) <= 80 else text[:77] + "..."


def _cell(x) -> str:
    """A value for a Markdown table cell: shortened, pipes escaped, in a code span unless it holds a backtick."""
    text = _short(x).replace("|", "\\|")
    return text if "`" in text else f"`{text}`"


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def render_report(results: dict[str, dict[str, FileResult]], timings: dict[str, float]) -> str:
    """The Markdown report: environment, per-entry arguments and wall time, per-file result, and what is left out."""
    files = [r for res in results.values() for r in res.values() if r.kind != "subdir"]
    n_files, n_equal = len(files), sum(not r.diffs for r in files)
    n_bytes = sum(r.byte_identical for r in files)
    total = sum(timings.get(e, 0.0) for e in results)
    threads = ", ".join(f"{v}={os.environ[v]}" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
                        if v in os.environ) or "not set"
    L = ["# Tier A reproduction report", "",
         (f"Written by `uv run python src/reproduce.py` on {date.today().isoformat()}. Each entry runs a released "
          "entry point in `src/routing` with the camera-ready arguments on the shipped per-video scores "
          "(`results/scores`), or on the shipped feature-probe cells where it says so, and compares every file of "
          "the shipped output with the recomputed one: JSON leaf by leaf (numbers at abs <= 1e-9 and of the same "
          "kind, everything else equal); Markdown and LaTeX byte for byte, with differing lines named. Shipped "
          "outputs are only read."), "",
         (f"Environment: Python {platform.python_version()}, numpy {version('numpy')}, pandas {version('pandas')}, "
          f"scipy {version('scipy')}, scikit-learn {version('scikit-learn')} (the pins in `uv.lock`); "
          f"{os.cpu_count()} CPU threads, thread variables {threads}."), "",
         "## Result", "",
         (f"**{n_equal} of {n_files} files equal; {n_bytes} of them byte for byte.** "
          + ("No differences." if n_equal == n_files else "See the differences below.")),
         f"Total wall-clock time of the entries: {_minutes(total)} (m:ss).", "",
         "## Entries", "",
         "| entry | shipped output | released entry point and arguments | arguments from | wall time (m:ss) |",
         "|---|---|---|---|---|"]
    for name in results:
        e = BY_NAME[name]
        L.append(f"| `{name}` | `{_rel(e.shipped_dir())}` | `{shown_args(e)}` | {e.source} | "
                 f"{_minutes(timings.get(name))} |")
    L += ["", "## Per file", "", "| shipped file | compared | result |", "|---|---|---|"]
    for name, res in results.items():
        e = BY_NAME[name]
        for f, r in res.items():
            path = _rel(RESULTS / e.elsewhere[f]) if f in e.elsewhere else _rel(e.shipped_dir() / f)
            part = " (in part, see below)" if r.partial else ""
            L.append(f"| `{path}` | {r.compared}{part} | {r.verdict()} |")
    diffs = [(n, f, d) for n, res in results.items() for f, r in res.items() for d in r.diffs]
    if diffs:
        L += ["", "## Differences", "", "| entry / file | key | shipped | recomputed |", "|---|---|---|---|"]
        L += [f"| `{n}/{f}` | `{k}` | {_cell(a)} | {_cell(b)} |" for n, f, (k, a, b) in diffs]
    L += ["", "## Ignored fields", "", "Only fields that record where or when a run happened.", "",
          "| entry / file | key | reason | shipped | recomputed |", "|---|---|---|---|---|"]
    for (name, f, key), reason in IGNORE.items():
        hits = [d for d in results.get(name, {}).get(f, FileResult([], [], True, "", "json")).ignored if d[0] == key]
        a, b = (hits[0][1], hits[0][2]) if hits else ("(equal)", "(equal)")
        L.append(f"| `{name}/{f}` | `{key}` | {reason} | {_cell(a)} | {_cell(b)} |")
    L += ["", "## Compared in part", ""]
    for e in ENTRIES:
        for f, (cut, reason) in e.partial.items():
            where = f"every key except `{cut}`" if f.endswith(".json") else f"every line before `{cut}`"
            L.append(f"- `{e.name}/{f}`: {where}; the rest {reason}.")
    L += ["", "## Not recomputed", "", "| output | needs | what a recompute would take |", "|---|---|---|"]
    L += [f"| `{name}` | {need} | {detail} |" for name, (need, detail) in NOT_RECOMPUTED.items()]
    L += ["", ("`run_generality_figures` writes figures only, and none ship under `results/`; "
               "`src/figures/make_figures.py` redraws them from `results/analysis/generality_dfdm_alias`.")]
    cells, equal, same = second_reference()
    L += ["", "## Second reference: `generality_dfdm_alias_repro_2026-09-23`", "",
          ("This directory is the 2026-09-23 CPU re-fit of the generality grid from the per-frame features "
           "(`results/evidence/generality_repro_verdict_2026-09-23.md`). It holds the same probe cells as the archive; "
           f"against the archive's: {equal} of {cells} equal at 1e-9, {same} of {cells} byte-identical in both JSON "
           "and Markdown. Its summary is recomputed from its own cells by the entry above, as the archive's is from "
           "the archive's cells."), ""]
    if equal == cells:
        L += [("So the probe cells, which Tier A cannot re-fit without features, were re-fitted once from the "
               "features and came back exactly; the summaries over them are recomputed here from both trees."), ""]
    return "\n".join(L)


# ---------------------------------------------------------------------------------------------- CLI
def _print_list() -> None:
    for e in ENTRIES:
        print(f"{e.name} -> {_rel(e.shipped_dir())}\n    {shown_args(e)}\n    from: {e.source}")
    print("\nnot recomputed:")
    for name, (need, detail) in NOT_RECOMPUTED.items():
        print(f"{name}: {need}\n    {detail}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", action="append", choices=list(BY_NAME), metavar="ENTRY",
                    help="run just this entry (repeatable); what it reads is run first unless --out holds it")
    ap.add_argument("--out", type=Path, help="keep the recomputed outputs here (default: a temporary directory)")
    ap.add_argument("--compare-only", action="store_true", help="compare what --out holds, run nothing")
    ap.add_argument("--report", type=Path,
                    help=f"write the report here (default for all entries: {REPORT}, which is tracked)")
    ap.add_argument("--list", action="store_true", help="print the entries and what is not recomputed")
    a = ap.parse_args(argv)
    if a.list:
        _print_list()
        return 0
    if a.compare_only and a.out is None:
        ap.error("--compare-only needs --out")
    names = a.only or list(BY_NAME)
    report = a.report or (None if a.only else REPORT)
    failed = False
    with tempfile.TemporaryDirectory(prefix="tier-a-") as tmp:
        out_dir = a.out or Path(tmp)
        out_dir.mkdir(parents=True, exist_ok=True)
        results = {}
        for name in names:
            if not a.compare_only:
                run(BY_NAME[name], out_dir)
            results[name] = compare(BY_NAME[name], out_dir)
            seconds = json.loads((out_dir / TIMINGS).read_text()).get(name) if (out_dir / TIMINGS).exists() else None
            line = ", ".join(f"{f} {'equal' if not r.diffs else f'{len(r.diffs)} DIFFERENCES'}"
                             for f, r in results[name].items())
            print(f"{name} [{_minutes(seconds)}]: {line}", flush=True)
            for f, r in results[name].items():
                for key, want, got in r.diffs[:20]:
                    print(f"    {f} {key}: shipped {_short(want)}, recomputed {_short(got)}")
            if not compared_files(results[name]):
                print(f"    {name}: compared no files", flush=True)
                failed = True
            failed = failed or any(r.diffs for r in results[name].values())
        timings = json.loads((out_dir / TIMINGS).read_text()) if (out_dir / TIMINGS).exists() else {}
        if report:
            report.write_text(render_report(results, timings) + "\n", encoding="utf-8")
            print(f"wrote {report}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
