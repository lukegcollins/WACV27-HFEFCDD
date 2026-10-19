"""Each released model is the checkpoint a shipped score tree was made from: the one its ``SOURCE.txt`` names.

Torch-free. The tests read the tracked sidecars, the score trees' ``SOURCE.txt`` files and the provenance map. The
last test also reads the release files in ``data/release`` when they have been downloaded, and skips when there are
none. Twelve models are released; the FSFM head is not (it is rebuilt from the upstream checkpoint), but it keeps a
sidecar that pins the head the scoring loaded.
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

RELEASED = sorted(
    f"{e}_{v}_s{s}"
    for e, v in (("dinov3", "32fa"), ("vjepa", "32fc"), ("freq", "32fa"), ("xclip", "32xc"))
    for s in (42, 137, 1729)
)
REBUILT = ["fsfm_32fa_s42"]
EXPECTED = sorted(RELEASED + REBUILT)


def _sidecar(name: str) -> dict:
    return json.loads((REPO / "checkpoints" / f"{name}.json").read_text(encoding="utf-8"))


def _tested(tree: Path) -> str:
    first = (tree / "SOURCE.txt").read_text(encoding="utf-8").splitlines()[0]
    m = TESTING.match(first)
    assert m, f"{tree.name}: {first!r}"
    return m.group(1)


TREES = sorted(p for p in SCORES.iterdir() if (p / "SOURCE.txt").exists())


def test_there_are_thirteen_sidecars_and_twelve_release_files():
    assert [p.stem for p in SIDECARS] == EXPECTED
    assert len(RELEASED) == 12
    assert sorted(p.stem for p in SIDECARS if "parts_file" in _sidecar(p.stem)) == RELEASED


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


def _check_base(side: dict) -> None:
    base_name = ETP.EXPERTS[side["expert"]].base
    if base_name is None:
        assert side["base_id"] is None and side["base_sha256"] is None
        return
    base = ETP.BASES[base_name]
    assert (side["base_id"], side["base_revision"], side["base_file"], side["base_sha256"]) == (
        base.id, base.revision, base.file, base.sha256
    )
    assert side["base_licence"] == base.licence and (REPO / base.licence).is_file()


@pytest.mark.parametrize("name", RELEASED)
def test_released_sidecar_fields(name):
    side = _sidecar(name)
    assert tuple(side) == ETP.SIDECAR_KEYS + ("verify",)
    assert name == f"{side['expert']}_{side['variant'].lower()}_s{side['seed']}"
    assert side["parts_file"] == f"{name}.safetensors"
    _check_base(side)
    assert side["run"] == f"wacv_{name}"
    assert side["source_file"].startswith(side["run"] + "/checkpoints/")
    m = CKPT_NAME.search(side["source_file"])
    assert m and (side["epoch"], side["val_video_auc"]) == (int(m.group(1)), float(m.group(2)))
    v = side["verify"]
    assert v["n_mismatch"] == 0
    assert v["n_compared"] == sum(side["kept_keys"].values()) + side["dropped_groups"]["backbone_equal_to_base"]
    assert v["n_backbone_equal_base"] == side["dropped_groups"]["backbone_equal_to_base"]
    assert v["n_skipped_loss"] == side["dropped_groups"]["loss_fn"]


def test_fsfm_is_rebuilt_from_upstream_not_released():
    side = _sidecar("fsfm_32fa_s42")
    assert tuple(side) == ETP.FSFM_SIDECAR_KEYS
    assert "parts_file" not in side and "parts_sha256" not in side
    _check_base(side)
    assert side["run"] is None and side["epoch"] is None and side["val_video_auc"] is None
    assert side["source_file"] == "pretrained/fsfm/fsfm_framework_head.ckpt"
    assert side["head_from_base"] == {**ETP.FSFM_HEAD, "row_order": ETP.FSFM_ROW_ORDER}
    assert side["rebuild"] == ETP.FSFM_REBUILD
    assert re.fullmatch(r"[0-9a-f]{64}", side["rebuilt_head_sha256"])
    assert side["verify"] == {"n_compared": 2, "n_mismatch": 0, "n_skipped_loss": 0}
    assert not (RELEASE / "fsfm_32fa_s42.safetensors").exists()


def test_provenance_map_is_built_from_the_sidecars_and_score_trees():
    with PROVENANCE.open(newline="", encoding="utf-8") as f:
        shipped = list(csv.DictReader(f))
    assert shipped == ETP.provenance_rows(REPO / "checkpoints", SCORES)
    assert [r["score_tree"] for r in shipped] == [t.name for t in TREES]
    fsfm = [r for r in shipped if r["expert"] == "fsfm"]
    assert len(fsfm) == 1 and fsfm[0]["config"] == "upstream" and fsfm[0]["commit"] == "upstream"
    assert fsfm[0]["release_file"] == ETP.FSFM_RELEASE_FILE
    assert fsfm[0]["release_sha256"] == _sidecar("fsfm_32fa_s42")["rebuilt_head_sha256"]


def test_downloaded_release_files_match_their_sidecars():
    present = [name for name in RELEASED if (RELEASE / f"{name}.safetensors").exists()]
    if not present:
        pytest.skip("no release files in data/release (download them as CHECKPOINTS.md describes)")
    for name in present:
        h = hashlib.sha256()
        with open(RELEASE / f"{name}.safetensors", "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        assert h.hexdigest() == _sidecar(name)["parts_sha256"], name
