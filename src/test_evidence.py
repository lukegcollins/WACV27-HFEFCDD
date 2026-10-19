"""Checks on the shipped evidence layout: score trees, analysis outputs and repository size."""
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCORES = ROOT / "results" / "scores"
ANALYSIS = ROOT / "results" / "analysis"
PROBE = ROOT / "results" / "probe"

TREE_RE = re.compile(r"\b(?:dinov3|vjepa|freq|fsfm|xclip)--\d+F[A-Z]{1,2}(?:_s\d+)?(?:_STALE[A-Za-z0-9_]*)?")


def is_git_checkout(root: Path) -> bool:
    """True when ``root`` is the top level of a git working tree (not, say, an unpacked "Download ZIP")."""
    try:
        out = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=root, capture_output=True, text=True,
                             check=False)
    except FileNotFoundError:
        return False
    return out.returncode == 0 and Path(out.stdout.strip()).resolve() == root.resolve()


def git_ls_files(root: Path):
    out = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True, check=True)
    return out.stdout.splitlines()


def shipped_trees():
    return sorted(p.name for p in SCORES.iterdir() if p.is_dir()) if SCORES.is_dir() else []


def referenced_trees():
    """Every score-tree name mentioned in a shipped analysis or probe JSON."""
    names = set()
    for base in (ANALYSIS, PROBE):
        for path in list(base.rglob("*.json")) + list(base.rglob("*.md")):
            names.update(TREE_RE.findall(path.read_text()))
    return names


def test_scores_present():
    assert len(shipped_trees()) >= 20, "results/scores/ is missing or incomplete"
    for tree in shipped_trees():
        datasets = [d for d in (SCORES / tree / "per_dataset").iterdir() if d.is_dir()]
        assert datasets, tree
        for d in datasets:
            assert (d / "videos.csv").is_file() and (d / "metrics.json").is_file(), (tree, d.name)


def test_every_referenced_tree_is_shipped():
    shipped = set(shipped_trees())
    assert shipped, "results/scores/ is missing"
    refs = referenced_trees()
    assert refs, "no tree reference found in the shipped outputs: results/analysis/ is missing"
    for ref in refs:
        if re.search(r"_s\d+$", ref):
            assert ref in shipped, f"{ref} is referenced by a shipped output but not shipped"
        else:
            assert any(t.startswith(ref + "_s") for t in shipped), f"no seed of {ref} is shipped"


def test_no_stale_trees():
    assert shipped_trees(), "results/scores/ is missing"
    paths = [str(p.relative_to(ROOT)) for p in (ROOT / "results").rglob("*")]
    assert not [t for t in paths if "_STALE_" in t]
    assert not [t for t in paths if "scores_fftrain" in t]


def test_trees_name_their_checkpoint():
    trees = shipped_trees()
    assert trees, "results/scores/ is missing"
    for tree in trees:
        source = SCORES / tree / "SOURCE.txt"
        assert source.is_file(), tree
        match = re.fullmatch(r"Testing checkpoint:\s*(\S+\.ckpt)", source.read_text().strip())
        assert match, f"{tree}/SOURCE.txt has no 'Testing checkpoint: ... .ckpt' line"


def test_only_camera_ready_analysis():
    """Shipped analysis directories are the alias (12-unit) ones; the undecorated 13-unit ones never ship."""
    assert ANALYSIS.is_dir(), "results/analysis/ is missing"
    for name in ("operating_points", "leakage_table", "tail", "perfamily", "family_robustness", "equivalence",
                 "oracle_k4", "feature_probe", "generality"):
        assert not (ANALYSIS / name).exists(), f"pre-correction directory {name} must not ship"
    assert (ANALYSIS / "operating_points_dfdm_alias" / "operating_points.json").is_file()


def test_no_bulk_in_tree():
    if not is_git_checkout(ROOT):
        pytest.skip("not a git checkout (for example a Download ZIP), so there is no list of tracked files to check")
    tracked = git_ls_files(ROOT)
    assert not [f for f in tracked if f.endswith((".npz", ".safetensors", ".ckpt", ".pth", ".pt"))]
    assert not [f for f in tracked if (ROOT / f).stat().st_size > 5 * 1024 * 1024]
    assert not [f for f in tracked if f.endswith(".log")]


def test_pooled_theorem_rows_cover_all_videos():
    data = json.loads((ANALYSIS / "tier1_theorem_k4" / "tier1_theorem.json").read_text())
    assert data["n_videos"] == 43452
