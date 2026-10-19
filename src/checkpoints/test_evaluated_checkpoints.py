"""Each released model is the checkpoint a shipped score tree was made from: the one its ``SOURCE.txt`` names.

Torch-free: these tests read only the tracked sidecars, the score trees' ``SOURCE.txt`` files and the provenance map.
"""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import extract_trained_parts as ETP  # imports without torch: torch is needed only to extract

REPO = Path(__file__).resolve().parents[2]
SIDECARS = sorted((REPO / "checkpoints").glob("*.json"))
SCORES = REPO / "results" / "scores"
PROVENANCE = REPO / "results" / "provenance" / "experts.csv"
RELEASE = REPO / "data" / "release"
TESTING = re.compile(r"^Testing checkpoint: (\S+\.ckpt)\s*$")
CKPT_NAME = re.compile(r"/checkpoints/epoch=(\d+)-video_auc=(\d+\.\d+)\.ckpt$")


EXPECTED = sorted(
    [f"{e}_{v}_s{s}" for e, v in (("dinov3", "32fa"), ("vjepa", "32fc"), ("freq", "32fa"), ("xclip", "32xc"))
     for s in (42, 137, 1729)] + ["fsfm_32fa_s42"]
)


def _sidecar(name: str) -> dict:
    return json.loads((REPO / "checkpoints" / f"{name}.json").read_text(encoding="utf-8"))


def _tested(tree: Path) -> str:
    first = (tree / "SOURCE.txt").read_text(encoding="utf-8").splitlines()[0]
    m = TESTING.match(first)
    assert m, f"{tree.name}: {first!r}"
    return m.group(1)


TREES = sorted(p for p in SCORES.iterdir() if (p / "SOURCE.txt").exists())


def test_there_are_thirteen_sidecars():
    assert [p.stem for p in SIDECARS] == EXPECTED


def test_every_score_tree_maps_to_a_sidecar_and_every_sidecar_to_a_tree():
    assert len(TREES) == 22
    named = {ETP.release_name_for_tree(t.name) for t in TREES}
    assert named == set(EXPECTED)


@pytest.mark.parametrize("tree", TREES, ids=lambda p: p.name)
def test_sidecar_is_the_checkpoint_its_score_tree_names(tree):
    side = _sidecar(ETP.release_name_for_tree(tree.name))
    tested = _tested(tree)
    source = side["source_file"]
    assert tested == source or tested.endswith("/" + source), (tree.name, tested, source)


def test_sixty_four_frame_trees_name_the_checkpoint_of_their_thirty_two_frame_twin():
    pairs = 0
    for tree in TREES:
        if "--64F" not in tree.name:
            continue
        twin = SCORES / tree.name.replace("--64F", "--32F")
        assert _tested(tree) == _tested(twin), tree.name
        pairs += 1
    assert pairs == 9


@pytest.mark.parametrize("sidecar", SIDECARS, ids=lambda p: p.stem)
def test_sidecar_fields(sidecar):
    side = json.loads(sidecar.read_text(encoding="utf-8"))
    expert = side["expert"]
    assert sidecar.stem == f"{expert}_{side['variant'].lower()}_s{side['seed']}"
    assert side["parts_file"] == f"{sidecar.stem}.safetensors"
    base_name = ETP.EXPERTS[expert].base
    if base_name is None:
        assert side["base_id"] is None and side["base_sha256"] is None
    else:
        base = ETP.BASES[base_name]
        assert (side["base_id"], side["base_revision"], side["base_file"], side["base_sha256"]) == (
            base.id, base.revision, base.file, base.sha256
        )
        assert side["base_licence"] == base.licence and (REPO / base.licence).is_file()
    if expert == "fsfm":
        assert side["run"] is None and side["epoch"] is None and side["val_video_auc"] is None
        assert side["head_from_base"]["identical"] is True
        return
    assert side["run"] == f"wacv_{sidecar.stem}"
    assert side["source_file"].startswith(side["run"] + "/checkpoints/")
    m = CKPT_NAME.search(side["source_file"])
    assert m and (side["epoch"], side["val_video_auc"]) == (int(m.group(1)), float(m.group(2)))


def test_provenance_map_is_built_from_the_sidecars_and_score_trees():
    with PROVENANCE.open(newline="", encoding="utf-8") as f:
        shipped = list(csv.DictReader(f))
    assert shipped == ETP.provenance_rows(REPO / "checkpoints", SCORES)
    assert [r["score_tree"] for r in shipped] == [t.name for t in TREES]
    fsfm = [r for r in shipped if r["expert"] == "fsfm"]
    assert len(fsfm) == 1 and fsfm[0]["config"] == "upstream" and fsfm[0]["commit"] == "upstream"


def test_downloaded_release_files_match_their_sidecars():
    present = [p for p in SIDECARS if (RELEASE / f"{p.stem}.safetensors").exists()]
    if not present:
        pytest.skip("no release files in data/release (download them as CHECKPOINTS.md describes)")
    for p in present:
        h = hashlib.sha256()
        with open(RELEASE / f"{p.stem}.safetensors", "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        assert h.hexdigest() == json.loads(p.read_text(encoding="utf-8"))["parts_sha256"], p.stem
