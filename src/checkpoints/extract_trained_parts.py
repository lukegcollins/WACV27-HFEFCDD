"""Extract the trained parts of each released expert and check that they rebuild the evaluated model exactly.

The paper's experts are Lightning checkpoints. Each holds the whole backbone, the classification head, the
training objective's own parameters (``loss_fn.*``), optimiser and scheduler state, and callback state. Most of a
backbone is bit-identical to public base weights that are not ours to redistribute. A released file keeps only

- every backbone tensor that differs from the base weights (none, for the released experts),
- the LoRA adapter tensors (``lora_A``, ``lora_B``),
- the classification head,
- any other ``state_dict`` entry the base cannot supply (the input normalisation buffers of V-JEPA 2.1),

under the key names of the original ``state_dict``. ``loss_fn.*`` is dropped: it parameterises the training
objective, and inference calls only the detector. Optimiser, scheduler, loop and callback state are dropped too;
the callback state records absolute paths of the training machine.

The experts and their bases (``EXPERTS``, ``BASES``):

- ``dinov3`` (32FA): Hugging Face ``facebook/dinov3-vitl16-pretrain-lvd1689m``. Backbone keys are
  ``model._orig_mod.backbone.model.base_model.model.<hf key>`` (``_orig_mod`` comes from ``torch.compile``,
  ``base_model.model.`` from PEFT); the head is ``model._orig_mod.head.*``.
- ``vjepa`` (32FC): V-JEPA 2.1 ViT-L/16, the ``ema_encoder`` entry of FAIR's ``vjepa2_1_vitl_dist_vitG_384.pt``,
  whose keys carry ``module.backbone.``. Backbone keys are ``model.backbone.model.base_model.model.<key>`` (no
  ``torch.compile``); the head is ``model.head.*``; ``model.backbone._norm_mean`` and ``_norm_std`` are buffers
  set from the config.
- ``xclip`` (32XC): Hugging Face ``microsoft/xclip-large-patch14``. Backbone keys are
  ``model.backbone.model.base_model.model.<hf key>``; the head is ``model.head.*``.
- ``freq`` (32FA): the FREQ-DCT network has no public base, so its whole ``state_dict`` ships (``loss_fn.*``
  apart, of which it has none).
- ``fsfm`` (32FA): the frozen FS-VFM ViT-L/16 of ``Wolowolo/fsfm-3c`` is the authors' release and is not shipped.
  Its scoring loaded the ViT from that file and a two-tensor head checkpoint over it; the head checkpoint ships.
  Its tensors are the release's own ``head.weight`` and ``head.bias`` with the two rows swapped, so that
  column 1 is the fake class, as the framework expects; ``extract_fsfm`` checks this and records it.

In a PEFT-wrapped backbone each adapted layer stores its base weight as ``<name>.base_layer.weight|bias``;
``base_key`` maps it back to ``<name>.weight|bias``. To rebuild a model, build the detector from the sidecar's
``config``, load the base weights and load the released tensors over them. ``reassemble`` does the same at the level
of ``state_dict`` entries, and ``verify`` compares its output with the original checkpoint tensor by tensor.

Usage (training environment, which provides torch, safetensors and PyYAML; run from the repository root)::

    python src/checkpoints/extract_trained_parts.py extract [--base <base file>] --out data/release \\
        --sidecars checkpoints [--forbid <name> ...] <run>/checkpoints/<file>.ckpt ...
    python src/checkpoints/extract_trained_parts.py fsfm --base <checkpoint-min_val_loss.pth> \\
        --config <fsfm--32FA--score.yaml> --out data/release --sidecars checkpoints \\
        pretrained/fsfm/fsfm_framework_head.ckpt
    python src/checkpoints/extract_trained_parts.py provenance --sidecars checkpoints --scores results/scores \\
        --out results/provenance/experts.csv

One ``extract`` call takes checkpoints of experts that share a base (or have none). ``--base`` must have the
sha256 recorded in ``BASES``. The sidecars are refused if any string in them is an absolute or home-relative path,
or contains a ``--forbid`` string. Machine and directory names to refuse are passed at run time rather than listed
here, since a list in this file would publish them. ``provenance`` needs neither torch nor the checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import re
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
except ImportError:  # the repository environment has no torch; main() says so
    torch = None

PEFT_PREFIX = "base_model.model."
LOSS_PREFIX = "loss_fn."


@dataclass(frozen=True)
class Base:
    """Public weights a released file is completed with."""

    id: str
    revision: str  # a Hugging Face commit, or the download's ETag where the source has no revisions
    file: str  # the file within the source
    sha256: str
    url: str
    entry: str | None  # the state_dict entry inside a torch file; None for safetensors
    key_prefix: str  # prefix of the base keys
    licence: str  # the licence file in this repository


@dataclass(frozen=True)
class Expert:
    variant: str  # as in the run name
    base: str | None  # a key of BASES
    backbone_prefix: str
    head_prefix: str
    peft: bool


BASES = {
    "dinov3": Base(
        id="facebook/dinov3-vitl16-pretrain-lvd1689m",
        revision="ea8dc2863c51be0a264bab82070e3e8836b02d51",
        file="model.safetensors",
        sha256="dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
        url="https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m",
        entry=None,
        key_prefix="",
        licence="LICENSE-DINOv3.md",
    ),
    "vjepa2_1": Base(
        id="V-JEPA 2.1 ViT-L/16 (facebookresearch/vjepa2)",
        revision="ETag 75aac8d267d11f285683714d390dc0ed-615",
        file="vjepa2_1_vitl_dist_vitG_384.pt",
        sha256="7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6",
        url="https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt",
        entry="ema_encoder",
        key_prefix="module.backbone.",
        licence="LICENSE-VJEPA2.1.md",
    ),
    "xclip": Base(
        id="microsoft/xclip-large-patch14",
        revision="a9dd1429a16cf305df2aaea232d5e8dceba1c675",
        file="model.safetensors",
        sha256="5dfd16f191d773419419419b3ed4f4b72c20923347b0265373bd733fd69f7332",
        url="https://huggingface.co/microsoft/xclip-large-patch14",
        entry=None,
        key_prefix="",
        licence="LICENSE-XCLIP.md",
    ),
    "fsfm": Base(
        id="Wolowolo/fsfm-3c",
        revision="59f7b50a1865d53b0cc1c80ec620022c39b11c9a",
        file=(
            "finetuned_models/FS-VFM_extensions/cross_dataset_DFD_and_DiFF/ViT-L_VF2_600e/FT_on_FF++_c23_32frames/"
            "checkpoint-min_val_loss.pth"
        ),
        sha256="6853808b4a4a719253fd3129335dc41b3667a423e1160c3147af2e5d275abcf7",
        url="https://huggingface.co/Wolowolo/fsfm-3c",
        entry="model",
        key_prefix="",
        licence="LICENSE-FSFM.md",
    ),
}

EXPERTS = {
    "dinov3": Expert("32fa", "dinov3", "model._orig_mod.backbone.model.", "model._orig_mod.head.", True),
    "vjepa": Expert("32fc", "vjepa2_1", "model.backbone.model.", "model.head.", True),
    "freq": Expert("32fa", None, "model._orig_mod.backbone.", "model._orig_mod.head.", False),
    "xclip": Expert("32xc", "xclip", "model.backbone.model.", "model.head.", True),
    "fsfm": Expert("32fa", "fsfm", "model.backbone.model.", "model.head.", False),
}

# The FSFM head checkpoint: framework key -> upstream key, and the upstream row order it holds
FSFM_HEAD = {"model.head.head.1.weight": "head.weight", "model.head.head.1.bias": "head.bias"}
FSFM_ROW_ORDER = [1, 0]
FSFM_SEED = 42  # the FSFM expert is frozen; its one score tree is labelled s42

# a path that starts at a filesystem root or a home directory, anywhere in a string (not the "//" of a URL)
ABSOLUTE_PATH = re.compile(r"""(?:^|[\s"'=,;:(\[])(?:/(?!/)|~/|[A-Za-z]:[\\/])""")

RUN_RE = re.compile(r"^wacv_([a-z0-9]+)_(\d+[a-z]{2})_s(\d+)$")
TREE_RE = re.compile(r"^([a-z0-9]+)--(\d+)([A-Z]{2})_s(\d+)$")
CKPT_RE = re.compile(r"^epoch=(\d+)-video_auc=(\d+\.\d+)\.ckpt$")
TESTING_RE = re.compile(r"^Testing checkpoint: (\S+\.ckpt)\s*$")
GROUPS = ("backbone", "lora", "head", "other")
SIDECAR_KEYS = (
    "run", "expert", "variant", "seed", "epoch", "val_video_auc", "source_file", "source_sha256", "train_commit",
    "base_id", "base_revision", "base_file", "base_sha256", "base_url", "base_licence", "key_prefix",
    "base_key_prefix", "peft_wrapped", "kept_keys", "dropped_groups", "config", "parts_file", "parts_sha256",
)
PROVENANCE_FIELDS = (
    "score_tree", "expert", "frames", "seed", "checkpoint", "epoch", "val_video_auc", "checkpoint_sha256", "config",
    "commit", "release_file", "release_sha256", "base_id", "base_revision", "base_file", "base_sha256",
)


def base_key(ckpt_key: str, expert: str) -> str | None:
    """The base-weight key a checkpoint key corresponds to, or None if it has no base-weight counterpart."""
    spec = EXPERTS[expert]
    if spec.base is None or not ckpt_key.startswith(spec.backbone_prefix):
        return None
    rest = ckpt_key.removeprefix(spec.backbone_prefix)
    if spec.peft:
        rest = rest.removeprefix(PEFT_PREFIX)
    if any(part.startswith("lora_") for part in rest.split(".")):
        return None
    for leaf in ("weight", "bias"):
        if rest.endswith(f".base_layer.{leaf}"):
            rest = rest[: -len(f".base_layer.{leaf}")] + f".{leaf}"
            break
    return BASES[spec.base].key_prefix + rest


def _identical(a, b) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and bool(torch.equal(a, b))


def _group(key: str, expert: str) -> str:
    spec = EXPERTS[expert]
    if key.startswith(LOSS_PREFIX):
        return "loss_fn"
    if key.startswith(spec.head_prefix):
        return "head"
    if key.startswith(spec.backbone_prefix):
        return "lora" if any(part.startswith("lora_") for part in key.split(".")) else "backbone"
    return "other"


def select_trained(sd: Mapping[str, Any], base: Mapping[str, Any], expert: str) -> dict[str, Any]:
    """Every tensor the base weights cannot supply: changed backbone tensors, LoRA, head, buffers; never
    ``loss_fn.*``. With no base, every tensor but ``loss_fn.*``."""
    kept = {}
    for key, tensor in sd.items():
        if key.startswith(LOSS_PREFIX):
            continue
        b = base_key(key, expert)
        if b is None or b not in base or not _identical(tensor, base[b]):
            kept[key] = tensor
    return kept


def _resolve(key: str, parts: Mapping[str, Any], base: Mapping[str, Any], expert: str):
    if key in parts:
        return parts[key]
    b = base_key(key, expert)
    if b is None or b not in base:
        raise KeyError(f"{key} is neither in the released parts nor in the base weights")
    return base[b]


def reassemble(parts: Mapping[str, Any], base: Mapping[str, Any], keys: list[str], expert: str) -> dict[str, Any]:
    """The full state_dict for ``keys``: released tensors where present, base weights everywhere else."""
    return {key: _resolve(key, parts, base, expert) for key in keys}


def _walk_clean(value: Any, where: str, forbid: tuple[str, ...]) -> Any:
    if isinstance(value, str):
        if ABSOLUTE_PATH.search(value):
            raise ValueError(f"config value at {where} holds an absolute path")
        if any(s in value for s in forbid):
            raise ValueError(f"config value at {where} contains a forbidden string")
        return value
    if isinstance(value, Mapping):
        out = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise TypeError(f"config key {k!r} at {where} is not a string")
            _walk_clean(k, f"{where} (key)", forbid)
            out[k] = _walk_clean(v, f"{where}.{k}", forbid)
        return out
    if isinstance(value, (list, tuple)):
        return [_walk_clean(v, f"{where}[{i}]", forbid) for i, v in enumerate(value)]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    raise TypeError(f"config value at {where} has type {type(value).__name__}")


def sanitise_config(cfg: dict, forbid: tuple[str, ...] = ()) -> dict:
    """A JSON-ready copy of ``cfg``; ValueError if any string is an absolute path or contains a ``forbid`` string."""
    return _walk_clean(cfg, "config", tuple(s for s in forbid if s))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=4)
def _sha256_cached(path: str, size: int, mtime_ns: int) -> str:
    return _sha256_file(Path(path))


def sha256_file(path: Path) -> str:
    st = Path(path).stat()
    return _sha256_cached(str(Path(path).resolve()), st.st_size, st.st_mtime_ns)


class _LazyTensors(Mapping):
    """Read-only mapping over an open safetensors file; each tensor is read when asked for."""

    def __init__(self, handle):
        self._h = handle
        self._keys = list(handle.keys())
        self._set = set(self._keys)

    def __getitem__(self, key: str):
        if key not in self._set:
            raise KeyError(key)
        return self._h.get_tensor(key)

    def __contains__(self, key: object) -> bool:
        return key in self._set

    def __iter__(self) -> Iterator[str]:
        return iter(self._keys)

    def __len__(self) -> int:
        return len(self._keys)


@contextmanager
def open_base(name: str | None, path: Path | None):
    """The base weights as a read-only mapping (memory-mapped), or an empty one when there is no base file."""
    if path is None:
        yield {}
        return
    base = BASES[name]
    if base.entry is None:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            yield _LazyTensors(handle)
        return
    # upstream torch files: tensors only, plus the argparse.Namespace of the FS-VFM training arguments
    with torch.serialization.safe_globals([argparse.Namespace]):
        blob = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    try:
        yield blob[base.entry]
    finally:
        del blob
        gc.collect()


def _load_checkpoint(ckpt: Path) -> dict:
    return torch.load(ckpt, map_location="cpu", mmap=True, weights_only=False)


def parse_run(run: str) -> tuple[str, str, int]:
    """(expert, variant, seed) of a run name ``wacv_<expert>_<variant>_s<seed>``."""
    m = RUN_RE.match(run)
    if not m or m.group(1) not in EXPERTS or m.group(1) == "fsfm" or EXPERTS[m.group(1)].variant != m.group(2):
        raise ValueError(f"run name {run!r} is not wacv_<expert>_<variant>_s<seed> for a released expert")
    return m.group(1), m.group(2), int(m.group(3))


def parse_checkpoint_name(name: str) -> tuple[int, float]:
    m = CKPT_RE.match(name)
    if not m:
        raise ValueError(f"checkpoint name {name!r} is not epoch=<n>-video_auc=<auc>.ckpt")
    return int(m.group(1)), float(m.group(2))


def release_name(expert: str, seed: int) -> str:
    return f"{expert}_{EXPERTS[expert].variant}_s{seed}"


def release_name_for_tree(tree: str) -> str:
    """The released model a score tree ``<expert>--<frames><code>_s<seed>`` was made from. The 64-frame trees were
    scored from the 32-frame checkpoints, so both map to the same release (``SOURCE.txt`` is the evidence)."""
    m = TREE_RE.match(tree)
    if not m or m.group(1) not in EXPERTS or not EXPERTS[m.group(1)].variant.endswith(m.group(3).lower()):
        raise ValueError(f"score tree {tree!r} does not name a released expert")
    return release_name(m.group(1), int(m.group(4)))


def _train_commit(run_dir: Path) -> str:
    path = run_dir / "reproducibility.json"
    if not path.is_file():
        return "not recorded"
    return json.loads(path.read_text(encoding="utf-8")).get("git_commit") or "not recorded"


def _base_fields(name: str | None, base_sha: str | None) -> dict:
    if name is None:
        return dict.fromkeys(("base_id", "base_revision", "base_file", "base_sha256", "base_url", "base_licence"))
    b = BASES[name]
    return {
        "base_id": b.id,
        "base_revision": b.revision,
        "base_file": b.file,
        "base_sha256": base_sha,
        "base_url": b.url,
        "base_licence": b.licence,
    }


def _save_parts(kept: dict, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    # one metadata entry only: safetensors writes several in an unstable order, which would change the file's sha256
    save_file(kept, str(path), metadata={"format": "pt"})
    return sha256_file(path)


def extract(ckpt: Path, base_file: Path | None, out_dir: Path, run: str, forbid: tuple[str, ...] = ()) -> dict:
    """Write ``<out_dir>/<expert>_<variant>_s<seed>.safetensors`` with the trained parts of ``ckpt``; return its
    sidecar."""
    ckpt, out_dir = Path(ckpt), Path(out_dir)
    expert, variant, seed = parse_run(run)
    spec = EXPERTS[expert]
    if (spec.base is None) != (base_file is None):
        raise ValueError(f"{expert} {'has no base' if spec.base is None else 'needs its base file'}")
    epoch, val_auc = parse_checkpoint_name(ckpt.name)
    if ckpt.parent.name != "checkpoints" or ckpt.parent.parent.name != run:
        raise ValueError(f"expected <run>/checkpoints/<file> for run {run!r}, got {ckpt.name!r} elsewhere")
    source_sha = sha256_file(ckpt)
    base_sha = sha256_file(base_file) if base_file is not None else None
    commit = _train_commit(ckpt.parent.parent)

    blob = _load_checkpoint(ckpt)
    try:
        if blob.get("epoch") != epoch:
            raise ValueError(f"checkpoint records epoch {blob.get('epoch')}, its file name says {epoch}")
        sd = blob["state_dict"]
        config = sanitise_config(blob["config"], forbid)
        peft = any(k.startswith(spec.backbone_prefix + PEFT_PREFIX) for k in sd)
        if peft != spec.peft:
            raise ValueError(f"{expert} run with peft_wrapped={peft}")
        with open_base(spec.base, base_file) as base:
            kept = select_trained(sd, base, expert)
            kept = {k: v.detach().clone().contiguous() for k, v in kept.items()}
        groups = {k: _group(k, expert) for k in sd}
        n_loss = sum(g == "loss_fn" for g in groups.values())
        n_from_base = sum(1 for k, g in groups.items() if g != "loss_fn" and k not in kept)
        entries = sorted(k for k in blob if k not in ("state_dict", "config", "epoch"))
    finally:
        del blob
        gc.collect()

    kept_counts = dict.fromkeys(GROUPS, 0)
    for k in kept:
        kept_counts[groups[k]] += 1
    name = release_name(expert, seed)
    parts = out_dir / f"{name}.safetensors"
    parts_sha = _save_parts(kept, parts)
    del kept
    gc.collect()

    sidecar = {
        "run": run,
        "expert": expert,
        "variant": variant.upper(),
        "seed": seed,
        "epoch": epoch,
        "val_video_auc": val_auc,
        "source_file": f"{run}/checkpoints/{ckpt.name}",
        "source_sha256": source_sha,
        "train_commit": commit,
        **_base_fields(spec.base, base_sha),
        "key_prefix": spec.backbone_prefix + (PEFT_PREFIX if peft else ""),
        "base_key_prefix": BASES[spec.base].key_prefix if spec.base else None,
        "peft_wrapped": peft,
        "kept_keys": kept_counts,
        "dropped_groups": {
            "backbone_equal_to_base": n_from_base,
            "loss_fn": n_loss,
            "checkpoint_entries": entries,
        },
        "config": config,
        "parts_file": parts.name,
        "parts_sha256": parts_sha,
    }
    assert tuple(sidecar) == SIDECAR_KEYS
    sanitise_config(sidecar, forbid)
    return sidecar


def fsfm_head_origin(parts: Mapping[str, Any], base: Mapping[str, Any]) -> dict:
    """Whether the released FSFM head is the upstream release's head with its rows in ``FSFM_ROW_ORDER``."""
    identical = set(parts) == set(FSFM_HEAD) and all(
        _identical(parts[k], base[b][FSFM_ROW_ORDER].contiguous()) for k, b in FSFM_HEAD.items()
    )
    return {**FSFM_HEAD, "row_order": list(FSFM_ROW_ORDER), "identical": identical}


def extract_fsfm(head: Path, base_file: Path, config: dict, out_dir: Path, forbid: tuple[str, ...] = ()) -> dict:
    """Write ``<out_dir>/fsfm_32fa_s42.safetensors`` with the FSFM head the scoring loaded; return its sidecar.
    ``config`` is the scoring configuration. ValueError unless the head is the upstream head, rows swapped."""
    head, out_dir = Path(head), Path(out_dir)
    if head.parent.name != "fsfm" or head.parent.parent.name != "pretrained":
        raise ValueError(f"expected pretrained/fsfm/<file>, got {head.name!r} elsewhere")
    source_sha = sha256_file(head)
    base_sha = sha256_file(base_file)
    config = sanitise_config(config, forbid)

    blob = _load_checkpoint(head)
    try:
        sd = blob["state_dict"]
        kept = {k: v.detach().clone().contiguous() for k, v in sd.items() if not k.startswith(LOSS_PREFIX)}
        groups = {k: _group(k, "fsfm") for k in sd}
        n_loss = sum(g == "loss_fn" for g in groups.values())
        entries = sorted(k for k in blob if k != "state_dict")
    finally:
        del blob
        gc.collect()
    if any(groups[k] != "head" for k in kept):
        raise ValueError("the FSFM head checkpoint holds tensors other than the head")
    with open_base("fsfm", base_file) as base:
        origin = fsfm_head_origin(kept, base)
    if not origin["identical"]:
        raise ValueError("the FSFM head is not the upstream head with its rows swapped")

    kept_counts = dict.fromkeys(GROUPS, 0)
    kept_counts["head"] = len(kept)
    name = release_name("fsfm", FSFM_SEED)
    parts = out_dir / f"{name}.safetensors"
    parts_sha = _save_parts(kept, parts)
    del kept
    gc.collect()

    spec = EXPERTS["fsfm"]
    sidecar = {
        "run": None,
        "expert": "fsfm",
        "variant": spec.variant.upper(),
        "seed": FSFM_SEED,
        "epoch": None,
        "val_video_auc": None,
        "source_file": f"pretrained/fsfm/{head.name}",
        "source_sha256": source_sha,
        "train_commit": "upstream",
        **_base_fields("fsfm", base_sha),
        "key_prefix": spec.backbone_prefix,
        "base_key_prefix": BASES["fsfm"].key_prefix,
        "peft_wrapped": False,
        "kept_keys": kept_counts,
        "dropped_groups": {"backbone_equal_to_base": 0, "loss_fn": n_loss, "checkpoint_entries": entries},
        "config": config,
        "parts_file": parts.name,
        "parts_sha256": parts_sha,
    }
    assert tuple(sidecar) == SIDECAR_KEYS
    sidecar["head_from_base"] = origin
    sanitise_config(sidecar, forbid)
    return sidecar


def verify(ckpt: Path, base_file: Path | None, parts: Path, expert: str) -> dict:
    """Rebuild every non-``loss_fn`` tensor of ``ckpt`` from ``parts`` and the base weights and compare."""
    released = load_file(str(parts))
    blob = _load_checkpoint(Path(ckpt))
    try:
        sd = blob["state_dict"]
        keys = [k for k in sd if not k.startswith(LOSS_PREFIX)]
        n_mismatch = sum(1 for k in released if k not in sd or k.startswith(LOSS_PREFIX))
        with open_base(EXPERTS[expert].base, base_file) as base:
            for key in keys:
                try:
                    rebuilt = _resolve(key, released, base, expert)
                except KeyError:
                    n_mismatch += 1
                    continue
                if not _identical(rebuilt, sd[key]):
                    n_mismatch += 1
                del rebuilt
        n_from_base = sum(1 for k in keys if k not in released)
    finally:
        del blob
        gc.collect()
    return {"n_compared": len(keys), "n_mismatch": n_mismatch, "n_backbone_equal_base": n_from_base}


def _tested_checkpoint(tree: Path) -> str:
    first = (tree / "SOURCE.txt").read_text(encoding="utf-8").splitlines()[0]
    m = TESTING_RE.match(first)
    if not m:
        raise ValueError(f"{tree.name}/SOURCE.txt does not start with 'Testing checkpoint: <file>'")
    return m.group(1)


def provenance_rows(sidecars: Path, scores: Path) -> list[dict[str, str]]:
    """One row per score tree: the released model it was made from and where that model came from."""
    rows = []
    for tree in sorted(p for p in Path(scores).iterdir() if (p / "SOURCE.txt").is_file()):
        name = release_name_for_tree(tree.name)
        side = json.loads((Path(sidecars) / f"{name}.json").read_text(encoding="utf-8"))
        tested = _tested_checkpoint(tree)
        source = side["source_file"]
        if tested != source and not tested.endswith("/" + source):
            raise ValueError(f"{tree.name} was scored from {tested}, but {name} was extracted from {source}")
        m = TREE_RE.match(tree.name)
        upstream = side["run"] is None
        auc = CKPT_RE.match(source.rsplit("/", 1)[1]) if not upstream else None
        rows.append(
            {
                "score_tree": tree.name,
                "expert": side["expert"],
                "frames": f"{m.group(2)}{m.group(3)}",
                "seed": str(side["seed"]),
                "checkpoint": source,
                "epoch": "not recorded" if side["epoch"] is None else str(side["epoch"]),
                "val_video_auc": auc.group(2) if auc else "not recorded",
                "checkpoint_sha256": side["source_sha256"],
                "config": "upstream" if upstream else f"checkpoints/{name}.json (config)",
                "commit": side["train_commit"],
                "release_file": side["parts_file"],
                "release_sha256": side["parts_sha256"],
                "base_id": side["base_id"] or "none",
                "base_revision": side["base_revision"] or "none",
                "base_file": side["base_file"] or "none",
                "base_sha256": side["base_sha256"] or "none",
            }
        )
    return rows


def write_provenance(rows: list[dict[str, str]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PROVENANCE_FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _write_sidecar(sidecar: dict, sidecars: Path) -> None:
    sidecars.mkdir(parents=True, exist_ok=True)
    name = Path(sidecar["parts_file"]).stem
    text = json.dumps(sidecar, indent=2, allow_nan=False) + "\n"
    (sidecars / f"{name}.json").write_text(text, encoding="utf-8")


def _check(sidecar: dict, result: dict) -> bool:
    expected = sum(sidecar["kept_keys"].values()) + sidecar["dropped_groups"]["backbone_equal_to_base"]
    return (
        result["n_mismatch"] == 0
        and result["n_compared"] == expected
        and result["n_backbone_equal_base"] == sidecar["dropped_groups"]["backbone_equal_to_base"]
    )


def _report(sidecar: dict, result: dict, ok: bool) -> None:
    dropped = {k: v for k, v in sidecar["dropped_groups"].items() if k != "checkpoint_entries"}
    print(json.dumps({"release": sidecar["parts_file"], "kept_keys": sidecar["kept_keys"], "dropped": dropped,
                      "verify": result, "parts_sha256": sidecar["parts_sha256"], "ok": ok}))


def _base_ok(name: str, path: Path) -> bool:
    digest = sha256_file(path)
    if digest != BASES[name].sha256:
        print(f"{path.name}: sha256 {digest}; {BASES[name].id} has {BASES[name].sha256}", file=sys.stderr)
        return False
    return True


def _main_extract(args) -> int:
    try:
        runs = [(ckpt, ckpt.parent.parent.name, parse_run(ckpt.parent.parent.name)[0]) for ckpt in args.ckpt]
    except ValueError as err:
        print(err, file=sys.stderr)
        return 1
    bases = {EXPERTS[expert].base for _, _, expert in runs}
    if len(bases) != 1:
        print("one call takes checkpoints of experts that share a base", file=sys.stderr)
        return 1
    (base_name,) = bases
    if (base_name is None) != (args.base is None):
        print(f"--base is {'not used' if base_name is None else 'required'} for these experts", file=sys.stderr)
        return 1
    if torch is None:
        print("This script needs torch and safetensors, which the repository environment does not provide.",
              file=sys.stderr)
        return 2
    if base_name is not None and not _base_ok(base_name, args.base):
        return 1
    for ckpt, run, expert in runs:
        sidecar = extract(ckpt, args.base, args.out, run, tuple(args.forbid))
        gc.collect()
        result = verify(ckpt, args.base, args.out / sidecar["parts_file"], expert)
        gc.collect()
        ok = _check(sidecar, result)
        _report(sidecar, result, ok)
        if not ok:
            print(f"{run}: verification failed; no sidecar written", file=sys.stderr)
            return 1
        _write_sidecar(sidecar, args.sidecars)
    return 0


def _main_fsfm(args) -> int:
    if torch is None:
        print("This script needs torch and safetensors, which the repository environment does not provide.",
              file=sys.stderr)
        return 2
    if not _base_ok("fsfm", args.base):
        return 1
    import yaml

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    sidecar = extract_fsfm(args.head, args.base, config, args.out, tuple(args.forbid))
    gc.collect()
    result = verify(args.head, None, args.out / sidecar["parts_file"], "fsfm")
    ok = _check(sidecar, result)
    _report(sidecar, result, ok)
    if not ok:
        print("fsfm: verification failed; no sidecar written", file=sys.stderr)
        return 1
    _write_sidecar(sidecar, args.sidecars)
    return 0


def _main_provenance(args) -> int:
    rows = provenance_rows(args.sidecars, args.scores)
    write_provenance(rows, args.out)
    print(f"{len(rows)} rows -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)

    ex = sub.add_parser("extract", help="extract and verify expert checkpoints that share a base")
    ex.add_argument("--base", type=Path, help="the base weights file (omit for freq, which has no base)")
    fs = sub.add_parser("fsfm", help="extract and verify the FSFM head")
    fs.add_argument("--base", type=Path, required=True, help="the upstream FS-VFM checkpoint-min_val_loss.pth")
    fs.add_argument("--config", type=Path, required=True, help="the FSFM scoring configuration (YAML)")
    for p in (ex, fs):
        p.add_argument("--out", type=Path, required=True, help="directory for the .safetensors files")
        p.add_argument("--sidecars", type=Path, required=True, help="directory for the .json sidecars")
        p.add_argument("--forbid", action="append", default=[], help="a string no sidecar may contain (repeatable)")
    ex.add_argument("ckpt", type=Path, nargs="+", help="<run>/checkpoints/epoch=<n>-video_auc=<auc>.ckpt")
    fs.add_argument("head", type=Path, help="pretrained/fsfm/fsfm_framework_head.ckpt")

    pv = sub.add_parser("provenance", help="write the provenance map from the sidecars and score trees")
    pv.add_argument("--sidecars", type=Path, required=True)
    pv.add_argument("--scores", type=Path, required=True)
    pv.add_argument("--out", type=Path, required=True)

    args = ap.parse_args(argv)
    return {"extract": _main_extract, "fsfm": _main_fsfm, "provenance": _main_provenance}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
