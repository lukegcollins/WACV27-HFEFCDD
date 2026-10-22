"""MANIFEST.md covers every paper element and every command in it runs from the repository root; the reader-facing
documents (README, MANIFEST, CHECKPOINTS) agree with the sidecars and the tree, and the repository text is clean."""

import ast
import csv
import fnmatch
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tokenize
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

import paperfix
import reproduce
from conftest import RUN_TIER_A, TIER_A_REASON

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "MANIFEST.md"
README = ROOT / "README.md"
CHECKPOINTS = ROOT / "CHECKPOINTS.md"
REPORT = ROOT / "results" / "REPRODUCE_REPORT.md"

# every \label{tab:...} and \label{fig:...} of the camera-ready, main text (sections/, WACV_final) and supplementary
# (sections/08_supplementary); the template-only labels of the journal class are not part of the paper
EXPECTED = {
    "fig:protocols", "tab:main", "tab:perfamily", "tab:ladder", "tab:tail", "fig:2x2",
    "fig:supp_pipelines", "fig:supp_leakage", "fig:supp_flow", "tab:supp_theorem", "tab:supp_2x2", "fig:supp_bars",
    "tab:supp_familyrobust", "tab:supp_tailfamilyrobust", "tab:supp_ffppexcluded", "tab:supp_efficiency",
}

STATUSES = (
    "regenerates from shipped outputs",
    "recomputes from shipped scores (Tier A)",
    "recomputes from shipped probe cells (Tier A)",
    "recomputed at test time from shipped scores",
    "needs features (not shipped)",
    "typed from ",
    "static (TikZ in the paper source)",
    "needs a GPU",
)
TIER_A_SCORES = "recomputes from shipped scores (Tier A)"
TIER_A_PROBE_CELLS = "recomputes from shipped probe cells (Tier A)"
TIER_A = (TIER_A_SCORES, TIER_A_PROBE_CELLS)
SKIP_STATUS = ("needs features (not shipped)", "needs a GPU")
COMMAND = re.compile(r"`uv run python ([^`]+)`")
FIGURE_TOOLS = ("pdftocairo", "pdftoppm", "pdfinfo", "gs")

# the documents written for readers, and the other prose files that carry the repository's wording rules
READER_DOCS = [README, MANIFEST, CHECKPOINTS]
PROSE = READER_DOCS + [
    ROOT / "CORRECTIONS.md", ROOT / "results" / "README.md", ROOT / "data" / "README.md",
    ROOT / "src" / "routing" / "SOURCE.md",
]


def manifest_rows(path: Path) -> list[list[str]]:
    """Cells of every table row that has five columns (Label | What it shows | Script | Artefact | Status)."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and not set(cells[0]) <= {"-", ":", " "} and cells[0] != "Label":
            rows.append(cells)
    return rows


def manifest_labels(path: Path) -> set[str]:
    labels = set()
    for cells in manifest_rows(path):
        labels.update(re.findall(r"\b(?:tab|fig):[A-Za-z0-9_]+", cells[0]))
    return labels


def manifest_commands(path: Path) -> list[tuple[str, str]]:
    """(command arguments, status) for every `uv run python ...` in the Script column."""
    found = []
    for cells in manifest_rows(path):
        for args in COMMAND.findall(cells[2]):
            if (args, cells[4]) not in found:
                found.append((args, cells[4]))
    return found


def readme_commands(path: Path) -> list[tuple[str, str]]:
    """(command arguments, "README") for every `uv run python ...` in the README, inline or in a code block."""
    text = path.read_text(encoding="utf-8")
    found = [(a, "README") for a in COMMAND.findall(text)]
    found += [(m.group(1).strip(), "README") for m in re.finditer(r"^uv run python (.+)$", text, re.MULTILINE)]
    return list(dict.fromkeys(found))


def _git(*args: str) -> subprocess.CompletedProcess | None:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)
    except OSError:
        return None


def _tracked_state() -> str | None:
    status, diff = _git("status", "--porcelain"), _git("diff", "HEAD")
    if status is None or status.returncode or diff is None or diff.returncode:
        return None
    return status.stdout + hashlib.sha256(diff.stdout.encode("utf-8")).hexdigest()


def _tracked_files() -> list[Path]:
    listed = _git("ls-files")
    if listed is not None and listed.returncode == 0:
        return [ROOT / name for name in listed.stdout.splitlines()]
    skip = {".git", ".venv", "data", "output", "__pycache__", ".pytest_cache", ".ruff_cache"}
    return [p for p in ROOT.rglob("*") if p.is_file() and not skip & set(p.relative_to(ROOT).parts)]


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


# ------------------------------------------------------------------------------------------ the MANIFEST
def test_manifest_covers_every_paper_element():
    labels = manifest_labels(MANIFEST)
    assert EXPECTED <= labels, sorted(EXPECTED - labels)
    assert labels <= EXPECTED, sorted(labels - EXPECTED)


def test_manifest_has_one_row_per_element_and_inline_rows():
    rows = manifest_rows(MANIFEST)
    element_rows = [c for c in rows if re.search(r"\b(?:tab|fig):", c[0])]
    assert len(element_rows) == len(EXPECTED)
    assert len({c[0] for c in element_rows}) == len(EXPECTED)
    inline = {c[0].split("`")[1] for c in rows if c[0].startswith("inline:")}
    wanted = {line.split(",")[0] for line in (ROOT / "src/fixtures/paper/inline.csv").read_text(encoding="utf-8")
              .splitlines()[1:]}
    assert wanted <= inline, sorted(wanted - inline)


def test_every_status_is_in_the_vocabulary():
    for cells in manifest_rows(MANIFEST):
        assert cells[4].startswith(STATUSES), (cells[0], cells[4])


def test_tier_a_rows_are_exactly_the_recomputed_entries():
    """Every Tier A entry has a row, and the Tier A status appears only on entries the report lists as recomputed."""
    rows = [c for c in manifest_rows(MANIFEST) if c[4].startswith(TIER_A)]
    named = []
    for cells in rows:
        found = re.findall(r"reproduce\.py --only (\S+)`", cells[2])
        assert len(found) == 1, cells
        named.append(found[0])
    assert sorted(named) == sorted(reproduce.BY_NAME), set(named) ^ set(reproduce.BY_NAME)
    report = REPORT.read_text(encoding="utf-8")
    listed = set(re.findall(r"^\| `([a-z0-9_\-]+)` \| `results/", report, re.MULTILINE))
    assert listed == set(named)


def _reads_scores(name: str) -> bool:
    """True when a Tier A entry, or an entry whose output it reads, runs on results/scores."""
    entry = reproduce.BY_NAME[name]
    return any("{scores}" in a for a in entry.args) or any(_reads_scores(n) for n in entry.needs)


def test_tier_a_status_names_what_each_entry_reads():
    """Entries that recompute from the shipped probe cells, not the scores, carry the probe-cell status."""
    status = {}
    for cells in manifest_rows(MANIFEST):
        found = re.findall(r"reproduce\.py --only (\S+)`", cells[2])
        if found and cells[4].startswith(TIER_A):
            status[found[0]] = TIER_A_SCORES if cells[4].startswith(TIER_A_SCORES) else TIER_A_PROBE_CELLS
    want = {name: TIER_A_SCORES if _reads_scores(name) else TIER_A_PROBE_CELLS for name in reproduce.BY_NAME}
    assert status == want
    assert sum(s == TIER_A_PROBE_CELLS for s in want.values()) == 7


def test_manifest_inline_counts_match_the_fixture():
    """The '(N numbers)' of the inline rows add up, per section, to the claims of inline.csv."""
    with open(paperfix.FIXTURES / "inline.csv", newline="", encoding="utf-8") as handle:
        sections = [r["section"] for r in csv.DictReader(handle)]
    stated: dict[str, int] = {}
    for cells in manifest_rows(MANIFEST):
        if cells[0].startswith("inline:"):
            section = cells[0].split("`")[1]
            stated[section] = stated.get(section, 0) + int(re.search(r"\((\d+) numbers?\)", cells[1]).group(1))
    assert stated == {s: sections.count(s) for s in dict.fromkeys(sections)}


def test_features_and_gpu_rows_match_the_report():
    """The report lists outputs that need features and one that needs a GPU, and the MANIFEST says so."""
    report = REPORT.read_text(encoding="utf-8")
    assert report.count("needs features (not shipped)") >= 4
    assert any(c[4].startswith("needs a GPU") for c in manifest_rows(MANIFEST))


def test_figure_rows_carry_the_comparison_lines():
    text = MANIFEST.read_text(encoding="utf-8")
    comparison = (ROOT / "figures" / "COMPARISON.md").read_text(encoding="utf-8")
    for stem in ("fig1_protocols", "fig2_generality", "figS1_pipelines", "figS2_leakage", "figS3_flow", "figS4_bars"):
        assert f"`{stem}`" in comparison and f"`{stem}`" in text, stem
    assert "Pixel-identical at 100 dpi" in text


def test_manifest_has_commands():
    assert len(manifest_commands(MANIFEST)) >= 40


def _all_commands() -> list[tuple[str, tuple[str, ...]]]:
    """Each distinct command once, with every status it is listed under."""
    merged: dict[str, list[str]] = {}
    for args, status in manifest_commands(MANIFEST) + readme_commands(README):
        merged.setdefault(args, []).append(status)
    return [(a, tuple(s)) for a, s in merged.items()]


COMMANDS = _all_commands()


def test_the_readme_commands_are_among_the_runnable_ones():
    assert readme_commands(README), "the README lists no command"
    for args, _ in readme_commands(README):
        assert (ROOT / shlex.split(args)[0]).is_file(), args


# commands that print paper values, and the fixture each prints: every fixture cell must appear in the output
PRINTS = {
    **{f"src/tables/main_tables.py table{i}": f"table{i}" for i in range(1, 5)},
    **{f"src/tables/supp_tables.py S{i}": f"tableS{i}" for i in range(1, 7)},
}
INLINE_COMMAND = "src/tables/supp_tables.py inline"


def computed_claims() -> list[tuple[str, list[str], str]]:
    """(script, printed fields, value in the paper) for every inline claim of kind computed."""
    with open(paperfix.FIXTURES / "inline.csv", newline="", encoding="utf-8") as handle:
        printed = {(r["section"], r["claim"]): r["value"] for r in csv.DictReader(handle)}
    with open(paperfix.FIXTURES / "inline_sources.csv", newline="", encoding="utf-8") as handle:
        return [(r["source"], r["key"].split(";"), printed[(r["section"], r["claim"])])
                for r in csv.DictReader(handle) if r["kind"] == "computed"]


def check_printed_values(words: list[str], stdout: str) -> None:
    """A command that prints paper values must print the fixture's values (read from the CSVs, not typed here)."""
    command = " ".join(words)
    text = stdout.replace("\u2212", "-")
    if command in PRINTS:
        tokens = set(re.split(r"[\s|]+", text))
        for (row, col), value in paperfix.load(PRINTS[command]).items():
            plain = value.replace("\u2212", "-")
            assert plain in tokens or plain.lstrip("+") in tokens, f"{command}: {row} / {col}: paper {value}"
    elif command == INLINE_COMMAND:
        printed = {}
        for line in text.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                printed[(parts[0], parts[1])] = [float(x) for x in parts[2:]]
        checked = 0
        with open(paperfix.FIXTURES / "inline.csv", newline="", encoding="utf-8") as handle:
            for r in csv.DictReader(handle):
                key, value = (r["section"], r["claim"]), r["value"].replace("%", "").replace("\u2212", "-")
                if key in printed and re.fullmatch(r"[+-]?\d+(\.\d+)?", value):
                    checked += 1
                    assert any(paperfix.agrees(value, x) for x in printed[key]), f"inline {key}: paper {value}"
        assert checked > 100, checked
    elif command in {script for script, _, _ in computed_claims()}:
        fields = {}
        for line in text.splitlines():
            name, _, value = line.partition("\t")
            if value:
                fields[name] = float(value)
        checked = 0
        for script, keys, value in computed_claims():
            if script == command:
                want = re.findall(r"\d[\d,]*(?:\.\d+)?", value)
                assert len(want) == 1 and all(paperfix.agrees(want[0], fields[k]) for k in keys), (keys, value)
                checked += 1
        assert checked


@pytest.mark.parametrize("args,statuses", COMMANDS, ids=[a for a, _ in COMMANDS])
def test_manifest_commands_run_from_root(args, statuses, tmp_path):
    """Run one command from the repository root with the figure-test environment; tracked files stay unchanged."""
    words = shlex.split(args)
    assert (ROOT / words[0]).is_file(), f"{words[0]} is not a file under the repository root"
    if all(s.startswith(SKIP_STATUS) for s in statuses):
        pytest.skip("needs features (per-frame features are not shipped) or a GPU")
    if words[0] == "src/reproduce.py" and "--list" not in words and not RUN_TIER_A:
        pytest.skip(TIER_A_REASON)
    if words[0] == "src/tables/aurc_ties.py" and "--printed" in words and not RUN_TIER_A:
        pytest.skip("AURC cells under three tie rules (about 80 minutes of CPU); set TIER_A=1 to run it")
    run = list(words)
    if words[0] == "src/figures/make_figures.py":
        only = words[words.index("--only") + 1] if "--only" in words else "all"
        if only != "generated" and any(shutil.which(t) is None for t in FIGURE_TOOLS):
            pytest.skip("the crops need poppler-utils and ghostscript on the path; src/figures/test_figures.py "
                        "checks the two matplotlib figures without them")
        run += ["--out", str(tmp_path)]  # never into the tracked figures/
    env = dict(os.environ, MPLBACKEND="Agg", SOURCE_DATE_EPOCH="0")
    before = _tracked_state()
    done = subprocess.run([sys.executable, *run], cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 0, f"{args}\n{done.stderr}"
    check_printed_values(words, done.stdout)
    if before is not None:
        assert _tracked_state() == before, f"{args} changed tracked files"


# ------------------------------------------------------------------------------------------ CHECKPOINTS
def _release_rows() -> list[list[str]]:
    rows = []
    for line in CHECKPOINTS.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 8 and cells[-1] == "URL pending (Google Drive)":
            rows.append(cells)
    return rows


def _sidecars() -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted((ROOT / "checkpoints").glob("*.json"))}


def test_checkpoints_has_one_row_per_release_file_from_the_sidecars():
    sidecars = _sidecars()
    released = {k: v for k, v in sidecars.items() if v["expert"] != "fsfm"}
    assert len(released) == 12 and len(sidecars) == 13
    rows = _release_rows()
    assert len(rows) == 12
    by_file = {c[4].strip("`"): c for c in rows}
    for stem, side in released.items():
        cells = by_file[side["parts_file"]]
        assert stem == side["parts_file"].removesuffix(".safetensors")
        assert cells[1] == str(side["seed"]) and cells[2] == str(side["epoch"])
        assert cells[3] == f"{side['val_video_auc']:.4f}"
        assert cells[6].strip("`") == side["parts_sha256"]


def test_checkpoints_sizes_match_the_release_files_when_present():
    present = [(c[4].strip("`"), c[5]) for c in _release_rows() if (ROOT / "data" / "release" / c[4].strip("`")).exists()]
    if not present:
        pytest.skip("the release files are not downloaded into data/release")
    for name, size in present:
        assert size == f"{(ROOT / 'data' / 'release' / name).stat().st_size:,} B", name


def test_checkpoints_fsfm_is_an_upstream_pointer_from_the_sidecar():
    side = _sidecars()["fsfm_32fa_s42"]
    text = CHECKPOINTS.read_text(encoding="utf-8")
    for value in (side["base_id"], side["base_revision"], side["base_sha256"], side["base_url"], side["base_file"]):
        assert value in text, value
    assert "rebuild_fsfm_head" in text and "FSFM is not a release file" in text
    assert "recorded after the download" in text
    assert not any("fsfm" in c[4] for c in _release_rows())


def test_checkpoints_states_licences_removal_and_reassembly():
    text = CHECKPOINTS.read_text(encoding="utf-8")
    for needle in ("LICENSE-DINOv3.md", "LICENSE-VJEPA2.1.md", "LICENSE-XCLIP.md", "LICENSE-FSFM.md", "2D-TAN",
                   "FREQ-DCT", "MIT", "ETag", "strict=False", "loss_fn.*", "bit for bit", "`verify`"):
        assert needle in text, needle
    for stem in ("dinov3", "vjepa", "xclip", "freq"):
        base = next(v for k, v in _sidecars().items() if k.startswith(stem))
        if base["base_id"]:
            assert base["base_revision"].removeprefix("ETag ") in text and base["base_sha256"] in text, stem
    for name in ("LICENSE-DINOv3.md", "LICENSE-VJEPA2.1.md", "LICENSE-XCLIP.md", "LICENSE-FSFM.md", "LICENSE"):
        assert (ROOT / name).is_file(), name


def test_readme_models_and_data_and_status():
    text = README.read_text(encoding="utf-8")
    assert text.startswith("> **Status:** Accepted at WACV 2027.")
    for needle in ("URL pending (Google Drive)", "no GPU and no weights", "poppler-utils", "ghostscript",
                   "no GPU or model weights are required", "The per-video scores ship", "under its licence",
                   "rebuild_fsfm_head", "docs/assets/hero-dark.svg", "docs/assets/hero-light.svg"):
        assert needle in text, needle


# README headline number -> (fixture, row, col) of a table, or (fixture "inline", section, claim)
HEADLINE = {
    "+0.36": ("table3", "gate \u2212 mean (routing)", "crossfit"),
    "+0.16": ("table3", "gate \u2212 mean (routing)", "LODO"),
    "-0.07": ("table3", "gate \u2212 mean (routing)", "LOFO"),
    "+0.26": ("table3", "INV-B \u2212 mean (calibration)", "crossfit"),
    "+0.29": ("table3", "INV-B \u2212 mean (calibration)", "LODO"),
    "+0.27": ("table3", "INV-B \u2212 mean (calibration)", "LOFO"),
    "0.5": ("inline", "main:noauc", "TOST equivalence margin (pp)"),
    "0.002": ("inline", "main:noauc", "TOST p-value at margin 0.5"),
    "0.39": ("inline", "main:noauc", "minimum detectable effect (pp)"),
    "15.2%": ("inline", "main:tail", "all-wrong curve K=1"),
    "7.1%": ("inline", "main:tail", "all-wrong curve K=2"),
    "4.6%": ("inline", "main:tail", "all-wrong curve K=3"),
    "2.3%": ("inline", "main:tail", "all-wrong curve K=4"),
    "+4.2": ("table4", "worst-family AUC (INV-B\u2212best)", "LOFO (honest)"),
    "+21.2": ("table4", "TPR@1% FPR (INV-B\u2212best)", "LOFO (honest)"),
    "-2.0": ("table4", "AURC, selective risk (\u2212, better)", "LOFO (honest)"),
    "+2.57": ("inline", "main:2x2", "probe minus INV-B under LOMO (pp)"),
    "-0.11": ("tableS5", "LOFO gate\u2212mean", "11 families (no FF++)"),
}


def _fixture_value(fixture: str, row: str, col: str) -> str:
    if fixture == "inline":
        with open(paperfix.FIXTURES / "inline.csv", newline="", encoding="utf-8") as handle:
            found = [r["value"] for r in csv.DictReader(handle) if (r["section"], r["claim"]) == (row, col)]
        assert len(found) == 1, (row, col)
        return found[0]
    return paperfix.load(fixture)[(row, col)]


def test_readme_headline_numbers_each_match_their_own_fixture_row():
    section = README.read_text(encoding="utf-8").split("## Headline results")[1].split("## Reproducing")[0]
    numbers = set(re.findall(r"[+-]?\d+\.\d+%?", section))
    assert numbers <= set(HEADLINE), sorted(numbers - set(HEADLINE))
    for number in numbers:
        fixture, row, col = HEADLINE[number]
        value = _fixture_value(fixture, row, col)
        assert paperfix.agrees(value.replace("%", ""), float(number.replace("%", ""))) and \
            paperfix.agrees(number.replace("%", ""), paperfix._to_float(value.replace("%", ""))), (number, value)


TIE = re.compile(r"\b(ties?|tied|tying|equivalen\w*)\b", re.IGNORECASE)
FEATURE_FUSION = re.compile(r"feature[- ]fusion|\bprobe\b", re.IGNORECASE)


def tie_sentences(text: str) -> list[str]:
    """Sentences that mention feature fusion or the probe and use tie or equivalence wording."""
    flat = re.sub(r"\s+", " ", re.sub(r"<[^>]*>", " ", re.sub(r"`[^`]*`", " ", text)))
    return [s for s in re.split(r"(?<=[.;:!?])\s+|\|", flat) if FEATURE_FUSION.search(s) and TIE.search(s)]


def test_feature_fusion_is_never_described_as_a_tie_or_equivalent():
    assert tie_sentences("Feature fusion ties INV-B at honest folds.")
    assert tie_sentences("The probe is equivalent to INV-B.")
    assert not tie_sentences("Gate against mean fusion is statistically equivalent within a 0.5 pp margin.")
    docs = READER_DOCS + [ROOT / "docs" / "assets" / "hero-light.svg", ROOT / "docs" / "assets" / "hero-dark.svg"]
    for path in docs:
        for sentence in tie_sentences(path.read_text(encoding="utf-8")):
            # the documents may say what the paper does not do ("not called a tie", "never called a tie")
            assert re.search(r"\b(not|never|no)\b", sentence, re.IGNORECASE), (path.name, sentence)


def test_hero_images_carry_the_three_chips():
    for mode in ("light", "dark"):
        path = ROOT / "docs" / "assets" / f"hero-{mode}.svg"
        root = ET.parse(path).getroot()
        text = " ".join(root.itertext())
        for chip in ("LADDER", "CALIBRATE", "TAIL"):
            assert chip in text, (mode, chip)


# ------------------------------------------------------------------------------------------ tidy items
def test_pytest_collects_every_test_directory():
    """No norecursedirs pattern of pyproject.toml hides a directory under src/ that holds tests."""
    options = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    test_dirs = {p.parent for p in (ROOT / "src").rglob("test_*.py") if ".venv" not in p.parts}
    assert ROOT / "src" / "figures" in test_dirs
    for directory in test_dirs:
        for part in directory.relative_to(ROOT).parts:
            hidden = [pattern for pattern in options["norecursedirs"] if fnmatch.fnmatch(part, pattern)]
            assert not hidden, (directory.relative_to(ROOT).as_posix(), hidden)


def test_results_readme_counts_the_score_trees():
    trees = [p for p in (ROOT / "results" / "scores").iterdir() if p.is_dir()]
    text = (ROOT / "results" / "README.md").read_text(encoding="utf-8")
    assert f"- {len(trees)} trees:" in text
    assert "23 trees" not in text
    named = re.search(r"- (\d+) trees:", text)
    assert named and int(named.group(1)) == len(trees) == 22


def _docstring_lines(tree: ast.AST) -> set[int]:
    lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                lines.update(range(body[0].lineno, body[0].end_lineno + 1))
    return lines


def test_vendored_comments_and_docstrings_have_no_em_dash():
    """Only string literals that are written into an output may carry U+2014 in the three edited modules."""
    dash = chr(0x2014)
    for name in ("run_operating_points.py", "run_operating_points_k5.py", "make_frames64_3seed_verdict.py"):
        source = (ROOT / "src" / "routing" / name).read_text(encoding="utf-8")
        doc_lines = _docstring_lines(ast.parse(source))
        for tok in tokenize.generate_tokens(io.StringIO(source).readline):
            if tok.type == tokenize.COMMENT:
                assert dash not in tok.string, f"{name}:{tok.start[0]} comment"
        for number, line in enumerate(source.splitlines(), 1):
            if dash in line:
                assert name == "make_frames64_3seed_verdict.py", f"{name}:{number}"
                assert number not in doc_lines, f"{name}:{number} docstring"
    # the two literals that write U+2014 into the Markdown verdict stay, so the shipped evidence matches byte for byte
    written = (ROOT / "src" / "routing" / "make_frames64_3seed_verdict.py").read_text(encoding="utf-8")
    assert written.count(dash) == 2
    assert dash in (ROOT / "results" / "evidence" / "FRAMES64_3SEED_VERDICT.md").read_text(encoding="utf-8")


# prefixes and names whose text is verbatim evidence, a licence, or a string literal written into an output
EM_DASH_ALLOWED = {
    "results/": "verbatim outputs and evidence, shipped as recorded",
    "LICENSE": "licence files, verbatim",
    "pdfs/": "camera-ready PDFs",
    "src/routing/make_frames64_3seed_verdict.py": "two string literals written into FRAMES64_3SEED_VERDICT.md",
}


def test_no_em_dash_outside_the_allow_list():
    dash = chr(0x2014)
    bad = []
    for path in _tracked_files():
        rel = path.relative_to(ROOT).as_posix()
        if any(rel.startswith(prefix) for prefix in EM_DASH_ALLOWED):
            continue
        text = _read_text(path)
        if text is not None and dash in text:
            bad.append(rel)
    assert not bad, bad


BANNED = re.compile(
    r"\b(delve[sd]?|delving|leverag(?:e[sd]?|ing)|seamless(?:ly)?|robust|comprehensive|furthermore|moreover|notably)\b",
    re.IGNORECASE,
)
AMERICAN = re.compile(
    r"\b(analy[sz]e[sd]?|behaviors?|normali[sz]e[sd]?|optimi[sz]e[sd]?|colors?|artifacts?|centers?|favor(?:s|ed)?|"
    r"recogni[sz]e[sd]?|summari[sz]e[sd]?|organi[sz]ation|license[sd]?)\b"
)
AMERICAN_ISE = re.compile(r"\b(analyz\w*|behavior\w*|normaliz\w*|optimiz\w*|color\w*|artifact\w*|recogniz\w*|summariz\w*)\b")
HOST_PATHS = re.compile(r"/(?:home|mnt|media)/", re.IGNORECASE)
# machine and directory names that must not appear, held as sha256 digests of the lower-case name so that the list
# itself publishes none of them (extract_trained_parts.py takes such names at run time for the same reason)
HOST_NAME_DIGESTS = {
    "915320dfdd5b3b49a99bc9d67d33458b52cc7f59b4c33340ab3822d80e494a93",
    "f9f66427da5cc2c77c7c049005f56baf213fae6ebc9afb96c26822e80bf5d2cf",
    "bc1a23db1b49a9ab4751bd7773155684fd56264536f2f71ce38747988909889b",
}
# verbatim material: shipped outputs and evidence, the camera-ready PDFs and the lock file
VERBATIM = ("results/scores/", "results/analysis/", "results/probe/", "results/evidence/", "results/efficiency/",
            "pdfs/", "uv.lock")


def host_names(text: str) -> list[str]:
    """Words of ``text`` whose lower-case sha256 is a listed machine or directory name."""
    words = set(re.findall(r"[A-Za-z0-9_]+", text))
    return sorted(w for w in words if hashlib.sha256(w.lower().encode("utf-8")).hexdigest() in HOST_NAME_DIGESTS)


@pytest.mark.parametrize("path", PROSE, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_prose_has_no_ai_wording(path):
    text = path.read_text(encoding="utf-8")
    assert not BANNED.findall(text), BANNED.findall(text)


@pytest.mark.parametrize("path", READER_DOCS, ids=lambda p: p.name)
def test_reader_docs_use_british_english_and_no_host_paths(path):
    text = path.read_text(encoding="utf-8")
    # the DINOv3 License is a title; code identifiers and HTML attributes keep their spelling
    stripped = re.sub(r"<[^>]*>", "", re.sub(r"`[^`]*`", "", text)).replace("DINOv3 License", "").replace("CC BY", "")
    found = AMERICAN.findall(stripped) + AMERICAN_ISE.findall(stripped)
    assert not found, found
    assert not HOST_PATHS.findall(text), HOST_PATHS.findall(text)
    assert not host_names(text)


def test_no_host_paths_or_names_in_tracked_text():
    """No tracked text outside verbatim material names a machine, a home directory or a mount point."""
    bad = []
    for path in _tracked_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(VERBATIM):
            continue
        text = _read_text(path)
        if text is not None and (HOST_PATHS.search(text) or host_names(text)):
            bad.append(rel)
    assert not bad, bad


def test_the_equivalence_note_is_explained_and_the_output_is_untouched():
    path = ROOT / "results" / "analysis" / "equivalence_dfdm_alias_featprobe" / "equivalence.json"
    summary = json.loads(path.read_text(encoding="utf-8"))["probe_minus_invb"]["summary"]
    assert summary["note"].endswith("Significant at seed 42 only.") and summary["n_sig_seeds"] == 0
    for doc in (README, MANIFEST):
        text = doc.read_text(encoding="utf-8")
        assert "probe_minus_invb.summary.note" in text and "Significant at seed 42 only" in text
        assert "n_sig_seeds" in text and "pre-audit" in text
