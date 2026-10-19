"""A released model reassembles from its release file and its base weights alone, bit for bit.

The test takes the first released model, in the order V-JEPA 2.1, X-CLIP, DINOv3 and seeds 42, 137, 1729, whose
release file is in ``data/release`` and whose base file is in ``data/base/<expert>/`` (CHECKPOINTS.md names each
file). It rebuilds the evaluated ``state_dict`` with ``reassemble(parts, base, sidecar["keys"], expert)`` and compares
its digest with the ``state_dict_sha256`` that the sidecar recorded from the evaluated checkpoint: equal digests mean
that no tensor differs in dtype, shape or bytes. It needs torch and safetensors, which the repository environment does
not install, and skips with a reason when they or the files are missing.
"""

import json
import sys
from pathlib import Path

import pytest

REASON = "{} is not in the repository environment; reassembling a model needs it"
torch = pytest.importorskip("torch", reason=REASON.format("torch"))
pytest.importorskip("safetensors", reason=REASON.format("safetensors"))
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import extract_trained_parts as etp

REPO = HERE.parents[1]
RELEASE = REPO / "data" / "release"
BASES = REPO / "data" / "base"


def _sidecar(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def base_path(side: dict) -> Path:
    """Where CHECKPOINTS.md puts the base file of a released model: data/base/<expert>/<file name>."""
    return BASES / side["expert"] / Path(side["base_file"]).name


ORDER = ("vjepa", "xclip", "dinov3")  # the experts with a base, smallest release file first
SEEDS = (42, 137, 1729)


def candidates() -> list[dict]:
    """The released models with a base, in the order the test tries them."""
    sides = [_sidecar(p) for p in sorted((REPO / "checkpoints").glob("*.json"))]
    sides = [s for s in sides if "parts_file" in s and etp.EXPERTS[s["expert"]].base is not None]
    assert sorted({s["expert"] for s in sides}) == sorted(ORDER)
    return sorted(sides, key=lambda s: (ORDER.index(s["expert"]), SEEDS.index(s["seed"])))


def test_one_model_reassembles_from_its_release_file_and_base():
    present = [s for s in candidates() if (RELEASE / s["parts_file"]).is_file() and base_path(s).is_file()]
    if not present:
        pytest.skip("no released model has both its release file in data/release and its base file in "
                    "data/base/<expert>/ (see CHECKPOINTS.md)")
    side = present[0]
    expert = side["expert"]
    parts_file = RELEASE / side["parts_file"]
    assert etp.sha256_file(parts_file) == side["parts_sha256"], side["parts_file"]
    etp.check_base(etp.EXPERTS[expert].base, base_path(side))
    parts = load_file(str(parts_file))
    with etp.open_base(etp.EXPERTS[expert].base, base_path(side)) as base:
        state_dict = etp.reassemble(parts, base, side["keys"], expert)
        assert list(state_dict) == side["keys"]
        assert etp.tensors_sha256(state_dict) == side["state_dict_sha256"], side["parts_file"]
