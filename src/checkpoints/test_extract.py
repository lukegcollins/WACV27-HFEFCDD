"""Released model parts: key mapping per base, selection of trained tensors, reassembly, the sidecar, the FSFM head
rebuild and the CLI."""

import argparse
import hashlib
import json
import sys
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import pytest

REASON = "{} is not in the repository environment; the extraction runs in the training environment"
torch = pytest.importorskip("torch", reason=REASON.format("torch"))
pytest.importorskip("safetensors", reason=REASON.format("safetensors"))
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import extract_trained_parts as etp
from extract_trained_parts import (
    BASES,
    base_key,
    extract,
    fsfm_sidecar,
    reassemble,
    rebuild_fsfm_head,
    sanitise_config,
    select_trained,
    tensors_sha256,
    verify,
)

PEFT = "base_model.model."
DINO_BB = "model._orig_mod.backbone.model."
DINO_HEAD = "model._orig_mod.head."
VJ_BB = "model.backbone.model."
XC_BB = "model.backbone.model."
HEAD = "model.head."
FREQ_BB = "model._orig_mod.backbone."
SIDECAR_KEYS = {
    "run", "expert", "variant", "seed", "epoch", "val_video_auc", "source_file", "source_sha256", "train_commit",
    "base_id", "base_revision", "base_file", "base_sha256", "base_url", "base_licence", "key_prefix",
    "base_key_prefix", "peft_wrapped", "kept_keys", "dropped_groups", "config", "parts_file", "parts_sha256", "keys",
    "state_dict_sha256",
}
FSFM_SIDECAR_KEYS = {
    "run", "expert", "variant", "seed", "epoch", "val_video_auc", "source_file", "source_sha256", "train_commit",
    "base_id", "base_revision", "base_file", "base_sha256", "base_url", "base_licence", "head_from_base", "rebuild",
    "rebuilt_head_sha256", "verify", "config",
}
VERIFY_KEYS = {"n_compared", "n_mismatch", "n_backbone_equal_base", "n_skipped_loss"}
MACHINE = ("buildhost", "LABDRIVE")  # stand-ins for the machine and directory names passed with --forbid
BASE_OF = {"dinov3": "dinov3", "vjepa": "vjepa2_1", "xclip": "xclip"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gen(seed: int = 0):
    return torch.Generator().manual_seed(seed)


# ---------------------------------------------------------------- synthetic bases, one per base kind


def _dino_base() -> dict:
    g = _gen(0)
    return {
        "embeddings.cls_token": torch.randn(1, 1, 4, generator=g),
        "layer.0.norm1.weight": torch.randn(4, generator=g),
        "layer.0.norm1.bias": torch.randn(4, generator=g),
        "layer.0.attention.q_proj.weight": torch.randn(4, 4, generator=g),
        "layer.0.attention.q_proj.bias": torch.randn(4, generator=g),
    }


def _dino_sd(base: dict) -> "OrderedDict[str, torch.Tensor]":
    sd = OrderedDict()
    for k, v in base.items():
        if k.startswith("layer.0.attention.q_proj."):
            leaf = k.rsplit(".", 1)[1]
            sd[DINO_BB + PEFT + f"layer.0.attention.q_proj.base_layer.{leaf}"] = v.clone()
        else:
            sd[DINO_BB + PEFT + k] = v.clone()
    sd[DINO_BB + PEFT + "layer.0.attention.q_proj.lora_A.default.weight"] = torch.full((2, 4), 0.1)
    sd[DINO_BB + PEFT + "layer.0.attention.q_proj.lora_B.default.weight"] = torch.full((4, 2), 0.2)
    sd[DINO_HEAD + "head.0.weight"] = torch.ones(3, 4)
    sd[DINO_HEAD + "head.0.bias"] = torch.zeros(3)
    sd[DINO_HEAD + "head.3.weight"] = torch.ones(2, 3)
    sd[DINO_HEAD + "head.3.bias"] = torch.zeros(2)
    sd["loss_fn.opa.core.strategy.weights"] = torch.ones(3)
    return sd


def _vjepa_encoder(seed: int) -> "OrderedDict[str, torch.Tensor]":
    g = _gen(seed)
    return OrderedDict(
        (f"module.backbone.{k}", torch.randn(*shape, generator=g))
        for k, shape in (
            ("video_mod_embed", (1, 1, 4)),
            ("patch_embed.proj.weight", (4, 3, 2, 2, 2)),
            ("patch_embed.proj.bias", (4,)),
            ("patch_embed_img.proj.weight", (4, 3, 1, 2, 2)),
            ("blocks.0.norm1.weight", (4,)),
            ("blocks.0.attn.qkv.weight", (12, 4)),
            ("blocks.0.attn.qkv.bias", (12,)),
        )
    )


def _vjepa_base_blob() -> dict:
    # ema_encoder is the base; encoder holds other values, so reading the wrong entry fails the tests
    return {"encoder": _vjepa_encoder(1), "ema_encoder": _vjepa_encoder(2), "predictor": OrderedDict(), "epoch": 40}


def _vjepa_base() -> dict:
    return dict(_vjepa_base_blob()["ema_encoder"])


def _vjepa_sd(base: dict) -> "OrderedDict[str, torch.Tensor]":
    sd = OrderedDict()
    sd["model.backbone._norm_mean"] = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    sd["model.backbone._norm_std"] = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    for k, v in base.items():
        rest = k.removeprefix("module.backbone.")
        if rest.startswith("patch_embed_img."):
            continue  # the image patch embedding is not part of the video model
        for layer in ("patch_embed.proj", "blocks.0.attn.qkv"):
            if rest.startswith(layer + "."):
                rest = f"{layer}.base_layer.{rest.rsplit('.', 1)[1]}"
        sd[VJ_BB + PEFT + rest] = v.clone()
    sd[VJ_BB + PEFT + "blocks.0.attn.qkv.lora_A.default.weight"] = torch.full((2, 4), 0.1)
    sd[VJ_BB + PEFT + "blocks.0.attn.qkv.lora_B.default.weight"] = torch.full((12, 2), 0.2)
    sd[HEAD + "head.1.weight"] = torch.ones(2, 4)
    sd[HEAD + "head.1.bias"] = torch.zeros(2)
    sd["loss_fn.core.strategy.weights"] = torch.ones(3)
    return sd


def _xclip_base() -> dict:
    g = _gen(3)
    return {
        "logit_scale": torch.tensor(4.6),
        "text_model.embeddings.position_ids": torch.arange(5).view(1, 5),
        "text_model.encoder.layers.0.self_attn.q_proj.weight": torch.randn(4, 4, generator=g),
        "vision_model.embeddings.position_ids": torch.arange(7).view(1, 7),
        "vision_model.encoder.layers.0.self_attn.q_proj.weight": torch.randn(4, 4, generator=g),
        "vision_model.encoder.layers.0.self_attn.q_proj.bias": torch.randn(4, generator=g),
        "vision_model.encoder.layers.0.message_attn.q_proj.weight": torch.randn(4, 4, generator=g),
        "vision_model.encoder.layers.0.message_attn.q_proj.bias": torch.randn(4, generator=g),
    }


def _xclip_sd(base: dict) -> "OrderedDict[str, torch.Tensor]":
    sd = OrderedDict()
    for k, v in base.items():
        if k.endswith("position_ids"):
            continue  # non-persistent buffers: in the base file, not in the state_dict
        if k.startswith("vision_model.") and ".q_proj." in k:
            k = k.replace(".q_proj.", ".q_proj.base_layer.")
        sd[XC_BB + PEFT + k] = v.clone()
    for attn in ("self_attn", "message_attn"):
        layer = XC_BB + PEFT + f"vision_model.encoder.layers.0.{attn}.q_proj"
        sd[layer + ".lora_A.default.weight"] = torch.full((2, 4), 0.1)
        sd[layer + ".lora_B.default.weight"] = torch.full((4, 2), 0.2)
    sd[HEAD + "head.1.weight"] = torch.ones(2, 4)
    sd[HEAD + "head.1.bias"] = torch.zeros(2)
    sd["loss_fn.core.strategy.weights"] = torch.ones(3)
    return sd


def _freq_sd() -> "OrderedDict[str, torch.Tensor]":
    g = _gen(4)
    return OrderedDict(
        [
            (FREQ_BB + "features_cnn.0.weight", torch.randn(4, 3, 3, 3, generator=g)),
            (FREQ_BB + "features_cnn.1.running_mean", torch.randn(4, generator=g)),
            (FREQ_BB + "features_cnn.1.num_batches_tracked", torch.tensor(17)),
            (FREQ_BB + "proj.weight", torch.randn(8, 4, generator=g)),
            (DINO_HEAD + "head.0.weight", torch.randn(6, 8, generator=g)),
            (DINO_HEAD + "head.3.bias", torch.zeros(2)),
        ]
    )


KINDS = {
    "dinov3": (_dino_base, _dino_sd),
    "vjepa": (_vjepa_base, _vjepa_sd),
    "xclip": (_xclip_base, _xclip_sd),
}


def _without_loss(sd):
    return [k for k in sd if not k.startswith("loss_fn.")]


# ---------------------------------------------------------------- key mapping


def test_base_key_mapping_dinov3():
    assert base_key(DINO_BB + PEFT + "layer.0.norm1.weight", "dinov3") == "layer.0.norm1.weight"
    assert base_key(DINO_BB + PEFT + "layer.0.attention.q_proj.base_layer.weight", "dinov3") == (
        "layer.0.attention.q_proj.weight"
    )
    assert base_key(DINO_BB + PEFT + "layer.0.attention.q_proj.base_layer.bias", "dinov3") == (
        "layer.0.attention.q_proj.bias"
    )
    assert base_key(DINO_BB + PEFT + "embeddings.cls_token", "dinov3") == "embeddings.cls_token"
    assert base_key(DINO_BB + PEFT + "layer.0.attention.q_proj.lora_A.default.weight", "dinov3") is None
    assert base_key(DINO_HEAD + "head.0.weight", "dinov3") is None
    assert base_key("loss_fn.opa.core.strategy.weights", "dinov3") is None


def test_base_key_mapping_vjepa():
    assert base_key(VJ_BB + PEFT + "blocks.0.norm1.weight", "vjepa") == "module.backbone.blocks.0.norm1.weight"
    assert base_key(VJ_BB + PEFT + "blocks.0.attn.qkv.base_layer.bias", "vjepa") == (
        "module.backbone.blocks.0.attn.qkv.bias"
    )
    assert base_key(VJ_BB + PEFT + "patch_embed.proj.base_layer.weight", "vjepa") == (
        "module.backbone.patch_embed.proj.weight"
    )
    assert base_key(VJ_BB + PEFT + "blocks.0.attn.qkv.lora_B.default.weight", "vjepa") is None
    assert base_key("model.backbone._norm_mean", "vjepa") is None
    assert base_key(HEAD + "head.1.weight", "vjepa") is None


def test_base_key_mapping_xclip():
    layers = XC_BB + PEFT + "vision_model.encoder.layers.0."
    assert base_key(XC_BB + PEFT + "logit_scale", "xclip") == "logit_scale"
    assert base_key(layers + "message_attn.q_proj.base_layer.weight", "xclip") == (
        "vision_model.encoder.layers.0.message_attn.q_proj.weight"
    )
    assert base_key(layers + "self_attn.q_proj.lora_A.default.weight", "xclip") is None
    assert base_key(HEAD + "head.1.bias", "xclip") is None


def test_base_key_mapping_without_a_base():
    for key in _freq_sd():
        assert base_key(key, "freq") is None
    assert base_key(HEAD + "head.1.weight", "fsfm") is None


def test_every_expert_has_its_base():
    assert {e: x.base for e, x in etp.EXPERTS.items()} == {
        "dinov3": "dinov3", "vjepa": "vjepa2_1", "freq": None, "xclip": "xclip", "fsfm": "fsfm"
    }
    assert BASES["dinov3"].id == "facebook/dinov3-vitl16-pretrain-lvd1689m"
    assert BASES["dinov3"].revision == "ea8dc2863c51be0a264bab82070e3e8836b02d51"
    assert BASES["dinov3"].sha256 == "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179"
    assert BASES["xclip"].id == "microsoft/xclip-large-patch14"
    assert BASES["xclip"].revision == "a9dd1429a16cf305df2aaea232d5e8dceba1c675"
    assert (BASES["vjepa2_1"].entry, BASES["vjepa2_1"].key_prefix) == ("ema_encoder", "module.backbone.")
    assert BASES["fsfm"].id == "Wolowolo/fsfm-3c"
    assert BASES["fsfm"].entry == "model"


# ---------------------------------------------------------------- bitwise equality, selection and reassembly


def test_identical_is_bitwise():
    assert etp._identical(torch.tensor([0.0, 1.0]), torch.tensor([0.0, 1.0]))
    assert not etp._identical(torch.tensor([-0.0, 1.0]), torch.tensor([0.0, 1.0]))
    assert not etp._identical(torch.tensor([1.0]), torch.tensor([1.0], dtype=torch.float64))
    assert not etp._identical(torch.ones(2, 2), torch.ones(4))
    nan = torch.tensor([float("nan")])
    assert etp._identical(nan, nan.clone())
    strided = torch.arange(8.0)[::2]
    assert etp._identical(strided, torch.tensor([0.0, 2.0, 4.0, 6.0]))
    assert etp._identical(torch.tensor(3), torch.tensor(3))


def test_select_trained_keeps_a_frozen_tensor_whose_zero_changed_sign(tmp_path, monkeypatch):
    base = _dino_base()
    base["layer.0.norm1.bias"] = torch.tensor([0.0, 1.0, 2.0, 3.0])
    sd = _dino_sd(base)
    sd[DINO_BB + PEFT + "layer.0.norm1.bias"] = torch.tensor([-0.0, 1.0, 2.0, 3.0])
    assert torch.equal(sd[DINO_BB + PEFT + "layer.0.norm1.bias"], base["layer.0.norm1.bias"])  # value-equal
    kept = select_trained(sd, base, "dinov3")
    assert DINO_BB + PEFT + "layer.0.norm1.bias" in kept

    # a release that drops it rebuilds +0.0 from the base, which verify does not count as equal
    base_file = tmp_path / "base" / "model.safetensors"
    base_file.parent.mkdir()
    save_file(base, str(base_file))
    _pin(monkeypatch, "dinov3", base_file)
    run = "wacv_dinov3_32fa_s42"
    ckpt = _synthetic_run(tmp_path, run, "epoch=03-video_auc=0.8409.ckpt", 3, sd)
    parts = tmp_path / "parts.safetensors"
    save_file({k: v for k, v in kept.items() if k != DINO_BB + PEFT + "layer.0.norm1.bias"}, str(parts))
    assert verify(ckpt, base_file, parts, "dinov3")["n_mismatch"] == 1


def test_select_trained_keeps_only_differences():
    expected = {
        "dinov3": {
            DINO_BB + PEFT + "layer.0.attention.q_proj.lora_A.default.weight",
            DINO_BB + PEFT + "layer.0.attention.q_proj.lora_B.default.weight",
            DINO_HEAD + "head.0.weight", DINO_HEAD + "head.0.bias", DINO_HEAD + "head.3.weight",
            DINO_HEAD + "head.3.bias",
        },
        "vjepa": {
            "model.backbone._norm_mean", "model.backbone._norm_std",
            VJ_BB + PEFT + "blocks.0.attn.qkv.lora_A.default.weight",
            VJ_BB + PEFT + "blocks.0.attn.qkv.lora_B.default.weight",
            HEAD + "head.1.weight", HEAD + "head.1.bias",
        },
        "xclip": {
            XC_BB + PEFT + f"vision_model.encoder.layers.0.{a}.q_proj.lora_{m}.default.weight"
            for a in ("self_attn", "message_attn") for m in "AB"
        } | {HEAD + "head.1.weight", HEAD + "head.1.bias"},
    }
    for kind, (make_base, make_sd) in KINDS.items():
        base = make_base()
        sd = make_sd(base)
        kept = select_trained(sd, base, kind)
        assert set(kept) == expected[kind], kind
        for k, v in kept.items():
            assert torch.equal(v, sd[k])


def test_select_trained_reads_the_ema_encoder_of_vjepa():
    blob = _vjepa_base_blob()
    sd = _vjepa_sd(dict(blob["ema_encoder"]))
    assert len(select_trained(sd, dict(blob["ema_encoder"]), "vjepa")) == 6
    assert len(select_trained(sd, dict(blob["encoder"]), "vjepa")) > 6


def test_select_trained_keeps_a_changed_frozen_tensor():
    base = _dino_base()
    sd = _dino_sd(base)
    sd[DINO_BB + PEFT + "layer.0.norm1.weight"] = base["layer.0.norm1.weight"] + 0.5
    sd[DINO_BB + PEFT + "embeddings.cls_token"] = base["embeddings.cls_token"].double()
    sd[DINO_BB + PEFT + "layer.1.norm1.weight"] = torch.ones(4)
    kept = select_trained(sd, base, "dinov3")
    for key in ("layer.0.norm1.weight", "embeddings.cls_token", "layer.1.norm1.weight"):
        assert DINO_BB + PEFT + key in kept


def test_select_trained_without_a_base_keeps_everything():
    sd = _freq_sd()
    kept = select_trained(sd, {}, "freq")
    assert list(kept) == list(sd)
    assert kept[FREQ_BB + "features_cnn.1.num_batches_tracked"].dtype == torch.int64


def test_reassemble_round_trip():
    for kind, (make_base, make_sd) in KINDS.items():
        base = make_base()
        sd = make_sd(base)
        keys = _without_loss(sd)
        out = reassemble(select_trained(sd, base, kind), base, keys, kind)
        assert list(out) == keys
        for k in keys:
            assert etp._identical(out[k], sd[k]), (kind, k)
    sd = _freq_sd()
    out = reassemble(select_trained(sd, {}, "freq"), {}, list(sd), "freq")
    assert all(etp._identical(out[k], sd[k]) for k in sd)


def test_reassemble_refuses_a_key_it_cannot_source():
    base = _dino_base()
    sd = _dino_sd(base)
    parts = select_trained(sd, base, "dinov3")
    del parts[DINO_HEAD + "head.3.bias"]
    with pytest.raises(KeyError):
        reassemble(parts, base, _without_loss(sd), "dinov3")


def test_sanitise_rejects_host_paths():
    for bad in ("/srv/x", "dir=/opt/runs", "see /data/a", "~/runs", "C:\\runs", "D:/runs"):
        with pytest.raises(ValueError):
            sanitise_config({"a": {"b": ["fine", bad]}})
    for name in MACHINE:
        with pytest.raises(ValueError):
            sanitise_config({"a": ["fine", f"runs-on-{name}"]}, forbid=MACHINE)
    with pytest.raises(ValueError):
        sanitise_config({"/srv/x": 1})
    for fine in ("./training/logs", "configs/datasets/manifests/rgb", "facebook/dinov3", "https://example.org/a",
                 "finetuned_models/FT_on_FF++_c23_32frames/checkpoint-min_val_loss.pth", etp.FSFM_REBUILD):
        assert sanitise_config({"a": fine}, forbid=MACHINE) == {"a": fine}
    cfg = {"log_dir": "./training/logs", "lora": {"r": 8, "targets": ("q_proj", "v_proj")}, "lr": 1e-4, "x": None}
    out = sanitise_config(cfg)
    assert out == {
        "log_dir": "./training/logs", "lora": {"r": 8, "targets": ["q_proj", "v_proj"]}, "lr": 1e-4, "x": None
    }
    assert json.loads(json.dumps(out)) == out


# ---------------------------------------------------------------- extraction on synthetic checkpoints


def _pin(monkeypatch, name: str, path: Path) -> None:
    """Record ``path`` as the base ``name`` for this test, as BASES records the real base files."""
    monkeypatch.setitem(etp.BASES, name, replace(etp.BASES[name], sha256=_sha256(path)))


def _write_base(tmp_path: Path, kind: str, monkeypatch=None) -> Path | None:
    d = tmp_path / "base"
    d.mkdir(exist_ok=True)
    if kind == "dinov3":
        path = d / "model.safetensors"
        save_file(_dino_base(), str(path))
    elif kind == "xclip":
        path = d / "model.safetensors"
        save_file(_xclip_base(), str(path))
    elif kind == "vjepa":
        path = d / "vjepa2_1_vitl_dist_vitG_384.pt"
        torch.save(_vjepa_base_blob(), path)
    else:
        return None
    if monkeypatch is not None:
        _pin(monkeypatch, BASE_OF[kind], path)
    return path


def _sd_for(kind: str):
    if kind == "freq":
        return _freq_sd()
    make_base, make_sd = KINDS[kind]
    return make_sd(make_base())


def _synthetic_run(tmp_path: Path, run: str, name: str, epoch: int, sd, commit: str | None = "0123abcd") -> Path:
    ckpt = tmp_path / "runs" / run / "checkpoints" / name
    ckpt.parent.mkdir(parents=True)
    torch.save(
        {
            "epoch": epoch,
            "global_step": 100,
            "state_dict": sd,
            "callbacks": {"ModelCheckpoint": {"dirpath": "/srv/buildhost/runs/" + run}},
            "optimizer_states": [{"state": {}}],
            "lr_schedulers": [],
            "config": {"log_dir": "./training/logs", "backbone": {"weights_dir": "./pretrained/x"}},
        },
        ckpt,
    )
    if commit is not None:
        (ckpt.parent.parent / "reproducibility.json").write_text(
            json.dumps({"git_commit": commit, "hostname": "buildhost"}), encoding="utf-8"
        )
    return ckpt


def test_sidecar_schema(tmp_path, monkeypatch):
    run = "wacv_dinov3_32fa_s137"
    sd = _sd_for("dinov3")
    ckpt = _synthetic_run(tmp_path, run, "epoch=04-video_auc=0.8648.ckpt", 4, sd)
    base_file = _write_base(tmp_path, "dinov3", monkeypatch)
    out_dir = tmp_path / "release"
    side = extract(ckpt, base_file, out_dir, run, forbid=MACHINE)

    assert set(side) == SIDECAR_KEYS
    assert (side["run"], side["expert"], side["variant"], side["seed"]) == (run, "dinov3", "32FA", 137)
    assert (side["epoch"], side["val_video_auc"]) == (4, 0.8648)
    assert side["source_file"] == f"{run}/checkpoints/epoch=04-video_auc=0.8648.ckpt"
    assert side["source_sha256"] == _sha256(ckpt)
    assert side["train_commit"] == "0123abcd"
    assert side["base_id"] == "facebook/dinov3-vitl16-pretrain-lvd1689m"
    assert side["base_revision"] == "ea8dc2863c51be0a264bab82070e3e8836b02d51"
    assert side["base_file"] == "model.safetensors"
    assert side["base_sha256"] == _sha256(base_file)
    assert side["base_licence"] == "LICENSE-DINOv3.md"
    assert side["key_prefix"] == "model._orig_mod.backbone.model.base_model.model."
    assert side["base_key_prefix"] == ""
    assert side["peft_wrapped"] is True
    assert side["kept_keys"] == {"backbone": 0, "lora": 2, "head": 4, "other": 0}
    assert side["dropped_groups"]["backbone_equal_to_base"] == 5
    assert side["dropped_groups"]["loss_fn"] == 1
    assert "optimizer_states" in side["dropped_groups"]["checkpoint_entries"]
    assert "callbacks" in side["dropped_groups"]["checkpoint_entries"]
    assert side["config"]["backbone"]["weights_dir"] == "./pretrained/x"
    assert side["parts_file"] == "dinov3_32fa_s137.safetensors"

    parts = out_dir / "dinov3_32fa_s137.safetensors"
    assert side["parts_sha256"] == _sha256(parts)
    assert set(load_file(str(parts))) == set(select_trained(sd, _dino_base(), "dinov3"))
    text = json.dumps(side)
    assert "/srv/" not in text and "buildhost" not in text and str(tmp_path) not in text

    assert verify(ckpt, base_file, parts, "dinov3") == {
        "n_compared": len(sd) - 1, "n_mismatch": 0, "n_backbone_equal_base": 5, "n_skipped_loss": 1
    }
    # the key list is the evaluated state_dict's order without loss_fn.*, and the digest is that of its tensors
    assert side["keys"] == _without_loss(sd)
    assert side["state_dict_sha256"] == tensors_sha256({k: sd[k] for k in side["keys"]})


def test_sidecar_keys_reassemble_the_model_from_the_release_file_and_the_base_alone(tmp_path, monkeypatch):
    for kind, run, name in (("dinov3", "wacv_dinov3_32fa_s42", "epoch=03-video_auc=0.8409.ckpt"),
                            ("vjepa", "wacv_vjepa_32fc_s42", "epoch=07-video_auc=0.9205.ckpt"),
                            ("xclip", "wacv_xclip_32xc_s42", "epoch=02-video_auc=0.7708.ckpt")):
        sd = _sd_for(kind)
        ckpt = _synthetic_run(tmp_path / kind, run, name, int(name[6:8]), sd)
        base_file = _write_base(tmp_path / kind, kind, monkeypatch)
        side = extract(ckpt, base_file, tmp_path / kind / "release", run)
        parts = load_file(str(tmp_path / kind / "release" / side["parts_file"]))
        with etp.open_base(BASE_OF[kind], base_file) as base:
            rebuilt = reassemble(parts, base, side["keys"], kind)
            assert list(rebuilt) == side["keys"]
            assert tensors_sha256(rebuilt) == side["state_dict_sha256"], kind
    sd = _sd_for("freq")
    ckpt = _synthetic_run(tmp_path / "freq", "wacv_freq_32fa_s42", "epoch=04-video_auc=0.6363.ckpt", 4, sd)
    side = extract(ckpt, None, tmp_path / "freq" / "release", "wacv_freq_32fa_s42")
    rebuilt = reassemble(load_file(str(tmp_path / "freq" / "release" / side["parts_file"])), {}, side["keys"], "freq")
    assert tensors_sha256(rebuilt) == side["state_dict_sha256"]


def test_vjepa_sidecar_reads_the_ema_encoder_and_keeps_the_buffers(tmp_path, monkeypatch):
    run = "wacv_vjepa_32fc_s42"
    sd = _sd_for("vjepa")
    ckpt = _synthetic_run(tmp_path, run, "epoch=07-video_auc=0.9205.ckpt", 7, sd)
    base_file = _write_base(tmp_path, "vjepa", monkeypatch)
    side = extract(ckpt, base_file, tmp_path / "release", run)
    assert (side["expert"], side["variant"], side["seed"]) == ("vjepa", "32FC", 42)
    assert side["key_prefix"] == "model.backbone.model.base_model.model."
    assert side["base_key_prefix"] == "module.backbone."
    assert side["base_file"] == "vjepa2_1_vitl_dist_vitG_384.pt"
    assert side["base_licence"] == "LICENSE-VJEPA2.1.md"
    assert side["kept_keys"] == {"backbone": 0, "lora": 2, "head": 2, "other": 2}
    assert side["dropped_groups"]["backbone_equal_to_base"] == 6
    parts = tmp_path / "release" / "vjepa_32fc_s42.safetensors"
    assert verify(ckpt, base_file, parts, "vjepa") == {
        "n_compared": len(sd) - 1, "n_mismatch": 0, "n_backbone_equal_base": 6, "n_skipped_loss": 1
    }


def test_xclip_sidecar(tmp_path, monkeypatch):
    run = "wacv_xclip_32xc_s1729"
    sd = _sd_for("xclip")
    ckpt = _synthetic_run(tmp_path, run, "epoch=02-video_auc=0.7635.ckpt", 2, sd)
    base_file = _write_base(tmp_path, "xclip", monkeypatch)
    side = extract(ckpt, base_file, tmp_path / "release", run)
    assert (side["expert"], side["variant"], side["seed"]) == ("xclip", "32XC", 1729)
    assert side["base_id"] == "microsoft/xclip-large-patch14"
    assert side["base_licence"] == "LICENSE-XCLIP.md"
    assert side["kept_keys"] == {"backbone": 0, "lora": 4, "head": 2, "other": 0}
    assert side["dropped_groups"]["backbone_equal_to_base"] == 6
    parts = tmp_path / "release" / "xclip_32xc_s1729.safetensors"
    assert verify(ckpt, base_file, parts, "xclip")["n_mismatch"] == 0


def test_freq_sidecar_ships_the_whole_state(tmp_path):
    run = "wacv_freq_32fa_s42"
    sd = _sd_for("freq")
    ckpt = _synthetic_run(tmp_path, run, "epoch=04-video_auc=0.6363.ckpt", 4, sd, commit=None)
    side = extract(ckpt, None, tmp_path / "release", run)
    assert side["train_commit"] == "not recorded"
    for field in ("base_id", "base_revision", "base_file", "base_sha256", "base_url", "base_licence",
                  "base_key_prefix"):
        assert side[field] is None, field
    assert side["peft_wrapped"] is False
    assert side["key_prefix"] == "model._orig_mod.backbone."
    assert side["kept_keys"] == {"backbone": 4, "lora": 0, "head": 2, "other": 0}
    assert side["dropped_groups"]["backbone_equal_to_base"] == 0
    parts = tmp_path / "release" / "freq_32fa_s42.safetensors"
    assert set(load_file(str(parts))) == set(sd)
    assert verify(ckpt, None, parts, "freq") == {
        "n_compared": len(sd), "n_mismatch": 0, "n_backbone_equal_base": 0, "n_skipped_loss": 0
    }


def test_extract_and_verify_refuse_a_base_file_that_is_not_the_recorded_one(tmp_path):
    run = "wacv_dinov3_32fa_s42"
    ckpt = _synthetic_run(tmp_path, run, "epoch=03-video_auc=0.8409.ckpt", 3, _sd_for("dinov3"))
    base_file = _write_base(tmp_path, "dinov3")  # not pinned: its sha256 is not BASES["dinov3"].sha256
    with pytest.raises(ValueError):
        extract(ckpt, base_file, tmp_path / "release", run)
    assert not (tmp_path / "release").exists()
    parts = tmp_path / "parts.safetensors"
    save_file(select_trained(_sd_for("dinov3"), _dino_base(), "dinov3"), str(parts))
    with pytest.raises(ValueError):
        verify(ckpt, base_file, parts, "dinov3")


def test_extract_refuses_a_base_for_an_expert_without_one(tmp_path, monkeypatch):
    run = "wacv_freq_32fa_s42"
    ckpt = _synthetic_run(tmp_path, run, "epoch=04-video_auc=0.6363.ckpt", 4, _sd_for("freq"))
    with pytest.raises(ValueError):
        extract(ckpt, _write_base(tmp_path, "dinov3", monkeypatch), tmp_path / "release", run)
    run = "wacv_dinov3_32fa_s42"
    ckpt = _synthetic_run(tmp_path, run, "epoch=03-video_auc=0.8409.ckpt", 3, _sd_for("dinov3"))
    with pytest.raises(ValueError):
        extract(ckpt, None, tmp_path / "release", run)


def test_extract_refuses_run_names_it_does_not_know(tmp_path, monkeypatch):
    base_file = _write_base(tmp_path, "dinov3", monkeypatch)
    for run in ("wacv_dinov3_32fc_s42", "wacv_resnet_32fa_s42", "orthoflow_gtl_lora_s42"):
        ckpt = _synthetic_run(tmp_path, run, "epoch=03-video_auc=0.8409.ckpt", 3, _sd_for("dinov3"))
        with pytest.raises(ValueError):
            extract(ckpt, base_file, tmp_path / "release", run)


def test_extract_refuses_a_config_that_names_the_machine(tmp_path, monkeypatch):
    run = "wacv_dinov3_32fa_s42"
    ckpt = _synthetic_run(tmp_path, run, "epoch=03-video_auc=0.8409.ckpt", 3, _sd_for("dinov3"))
    with pytest.raises(ValueError):
        extract(ckpt, _write_base(tmp_path, "dinov3", monkeypatch), tmp_path / "release", run, forbid=("training",))


def test_extract_refuses_an_epoch_that_disagrees_with_the_file_name(tmp_path, monkeypatch):
    run = "wacv_dinov3_32fa_s42"
    ckpt = _synthetic_run(tmp_path, run, "epoch=03-video_auc=0.8409.ckpt", 2, _sd_for("dinov3"))
    with pytest.raises(ValueError):
        extract(ckpt, _write_base(tmp_path, "dinov3", monkeypatch), tmp_path / "release", run)


def test_extract_refuses_a_lora_expert_without_peft_wrapping(tmp_path, monkeypatch):
    run = "wacv_dinov3_32fa_s42"
    sd = OrderedDict((k.replace(PEFT, ""), v) for k, v in _sd_for("dinov3").items())
    ckpt = _synthetic_run(tmp_path, run, "epoch=03-video_auc=0.8409.ckpt", 3, sd)
    with pytest.raises(ValueError):
        extract(ckpt, _write_base(tmp_path, "dinov3", monkeypatch), tmp_path / "release", run)


def _released(tmp_path, monkeypatch, kind="xclip", run="wacv_xclip_32xc_s42", name="epoch=02-video_auc=0.7708.ckpt"):
    ckpt = _synthetic_run(tmp_path, run, name, 2, _sd_for(kind))
    base_file = _write_base(tmp_path, kind, monkeypatch)
    side = extract(ckpt, base_file, tmp_path / "release", run)
    return ckpt, base_file, tmp_path / "release" / side["parts_file"]


def test_verify_detects_a_changed_tensor(tmp_path, monkeypatch):
    ckpt, base_file, parts = _released(tmp_path, monkeypatch)
    tensors = load_file(str(parts))
    tensors[HEAD + "head.1.bias"] = tensors[HEAD + "head.1.bias"] + 1e-7
    save_file(tensors, str(parts))
    assert verify(ckpt, base_file, parts, "xclip")["n_mismatch"] == 1


def test_verify_counts_a_tensor_neither_released_nor_in_the_base(tmp_path, monkeypatch):
    ckpt, base_file, parts = _released(tmp_path, monkeypatch)
    tensors = load_file(str(parts))
    del tensors[HEAD + "head.1.bias"]
    save_file(tensors, str(parts))
    result = verify(ckpt, base_file, parts, "xclip")
    assert result["n_mismatch"] == 1
    assert result["n_backbone_equal_base"] == 7  # the six base tensors and the missing head bias


def test_verify_counts_a_released_tensor_the_checkpoint_lacks(tmp_path, monkeypatch):
    ckpt, base_file, parts = _released(tmp_path, monkeypatch)
    tensors = load_file(str(parts))
    tensors[HEAD + "head.2.weight"] = torch.ones(2)
    tensors["loss_fn.core.strategy.weights"] = torch.ones(3)  # in the checkpoint, but never released
    save_file(tensors, str(parts))
    result = verify(ckpt, base_file, parts, "xclip")
    assert result["n_mismatch"] == 2
    assert result["n_skipped_loss"] == 1


def test_extract_writes_the_same_bytes_every_time(tmp_path, monkeypatch):
    run = "wacv_vjepa_32fc_s137"
    ckpt = _synthetic_run(tmp_path, run, "epoch=08-video_auc=0.9281.ckpt", 8, _sd_for("vjepa"))
    base_file = _write_base(tmp_path, "vjepa", monkeypatch)
    digests = {extract(ckpt, base_file, tmp_path / f"release{i}", run)["parts_sha256"] for i in range(6)}
    assert len(digests) == 1


# ---------------------------------------------------------------- the FSFM head, rebuilt from upstream


def _fsfm_upstream(tmp_path: Path, seed: int = 5) -> tuple[Path, dict]:
    g = _gen(seed)
    model = OrderedDict(
        [
            ("blocks.0.norm1.weight", torch.randn(4, generator=g)),
            ("fc_norm.weight", torch.randn(4, generator=g)),
            ("head.weight", torch.randn(2, 4, generator=g)),
            ("head.bias", torch.randn(2, generator=g)),
        ]
    )
    path = tmp_path / f"upstream{seed}" / "checkpoint-min_val_loss.pth"
    path.parent.mkdir(parents=True)
    torch.save({"model": model, "epoch": 9, "args": argparse.Namespace(nb_classes=2)}, path)
    return path, model


def _fsfm_head(tmp_path: Path, model: dict, order=(1, 0)) -> Path:
    swap = torch.tensor(order)
    head = tmp_path / "pretrained" / "fsfm" / "fsfm_framework_head.ckpt"
    head.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {
                "model.head.head.1.weight": model["head.weight"][swap].contiguous(),
                "model.head.head.1.bias": model["head.bias"][swap].contiguous(),
            }
        },
        head,
    )
    return head


FSFM_CONFIG = {"backbone_name": "fsfm", "backbone_config": {"weights_dir": "./pretrained/fsfm/x.pth"}}


def test_rebuild_fsfm_head_swaps_the_two_rows(tmp_path, monkeypatch):
    upstream, model = _fsfm_upstream(tmp_path)
    _pin(monkeypatch, "fsfm", upstream)
    head = rebuild_fsfm_head(upstream)
    assert set(head) == {"model.head.head.1.weight", "model.head.head.1.bias"}
    assert etp._identical(head["model.head.head.1.weight"][0], model["head.weight"][1])
    assert etp._identical(head["model.head.head.1.weight"][1], model["head.weight"][0])
    assert etp._identical(head["model.head.head.1.bias"], model["head.bias"].flip(0))


def test_rebuild_fsfm_head_refuses_a_file_that_is_not_the_recorded_upstream(tmp_path, monkeypatch):
    upstream, _ = _fsfm_upstream(tmp_path)
    _pin(monkeypatch, "fsfm", upstream)
    other, _ = _fsfm_upstream(tmp_path, seed=6)
    with pytest.raises(ValueError):
        rebuild_fsfm_head(other)


def test_tensors_sha256_is_canonical():
    a = {"b": torch.tensor([1.0, 2.0]), "a": torch.arange(3)}
    same = {"a": torch.arange(3), "b": torch.tensor([1.0, 2.0])}
    assert tensors_sha256(a) == tensors_sha256(same)
    assert tensors_sha256(a) != tensors_sha256({**a, "b": torch.tensor([1.0, -2.0])})
    assert tensors_sha256(a) != tensors_sha256({**a, "b": torch.tensor([1.0, 2.0], dtype=torch.float64)})
    assert tensors_sha256(a) != tensors_sha256({**a, "b": torch.tensor([[1.0, 2.0]])})
    assert tensors_sha256({"z": torch.tensor([0.0])}) != tensors_sha256({"z": torch.tensor([-0.0])})


def test_fsfm_sidecar(tmp_path, monkeypatch):
    upstream, model = _fsfm_upstream(tmp_path)
    _pin(monkeypatch, "fsfm", upstream)
    head = _fsfm_head(tmp_path, model)
    side = fsfm_sidecar(head, upstream, FSFM_CONFIG, forbid=MACHINE)
    assert set(side) == FSFM_SIDECAR_KEYS
    assert (side["run"], side["expert"], side["variant"], side["seed"]) == (None, "fsfm", "32FA", 42)
    assert (side["epoch"], side["val_video_auc"], side["train_commit"]) == (None, None, "upstream")
    assert side["source_file"] == "pretrained/fsfm/fsfm_framework_head.ckpt"
    assert side["source_sha256"] == _sha256(head)
    assert side["base_id"] == "Wolowolo/fsfm-3c"
    assert side["base_sha256"] == _sha256(upstream)
    assert side["base_licence"] == "LICENSE-FSFM.md"
    assert side["head_from_base"] == {
        "model.head.head.1.weight": "head.weight", "model.head.head.1.bias": "head.bias", "row_order": [1, 0]
    }
    assert "rebuild_fsfm_head(" in side["rebuild"]
    assert side["rebuilt_head_sha256"] == tensors_sha256(rebuild_fsfm_head(upstream))
    assert side["verify"] == {"n_compared": 2, "n_mismatch": 0, "n_skipped_loss": 0}
    assert side["config"] == FSFM_CONFIG


def test_fsfm_sidecar_refuses_a_head_that_is_not_the_rebuild(tmp_path, monkeypatch):
    upstream, model = _fsfm_upstream(tmp_path)
    _pin(monkeypatch, "fsfm", upstream)
    head = _fsfm_head(tmp_path, model, order=(0, 1))
    with pytest.raises(ValueError):
        fsfm_sidecar(head, upstream, FSFM_CONFIG)


# ---------------------------------------------------------------- the CLI


def test_cli_writes_parts_and_sidecar(tmp_path, monkeypatch):
    run = "wacv_dinov3_32fa_s1729"
    ckpt = _synthetic_run(tmp_path, run, "epoch=03-video_auc=0.8608.ckpt", 3, _sd_for("dinov3"))
    base_file = _write_base(tmp_path, "dinov3", monkeypatch)
    out, sidecars = tmp_path / "data" / "release", tmp_path / "checkpoints"
    argv = ["extract", "--base", str(base_file), "--out", str(out), "--sidecars", str(sidecars), str(ckpt)]
    assert etp.main(argv) == 0
    side = json.loads((sidecars / "dinov3_32fa_s1729.json").read_text(encoding="utf-8"))
    assert set(side) == SIDECAR_KEYS | {"verify"}
    assert set(side["verify"]) == VERIFY_KEYS
    assert side["verify"]["n_mismatch"] == 0
    assert side["verify"]["n_skipped_loss"] == side["dropped_groups"]["loss_fn"] == 1
    assert side["parts_sha256"] == _sha256(out / "dinov3_32fa_s1729.safetensors")


def test_cli_extracts_freq_without_a_base(tmp_path):
    run = "wacv_freq_32fa_s137"
    ckpt = _synthetic_run(tmp_path, run, "epoch=02-video_auc=0.6216.ckpt", 2, _sd_for("freq"))
    out, sidecars = tmp_path / "out", tmp_path / "checkpoints"
    assert etp.main(["extract", "--out", str(out), "--sidecars", str(sidecars), str(ckpt)]) == 0
    assert (sidecars / "freq_32fa_s137.json").exists()


def test_cli_refuses_other_base_weights(tmp_path):
    run = "wacv_xclip_32xc_s42"
    ckpt = _synthetic_run(tmp_path, run, "epoch=02-video_auc=0.7708.ckpt", 2, _sd_for("xclip"))
    base_file = _write_base(tmp_path, "xclip")
    sidecars = tmp_path / "checkpoints"
    argv = ["extract", "--base", str(base_file), "--out", str(tmp_path / "out"), "--sidecars", str(sidecars),
            str(ckpt)]
    assert etp.main(argv) != 0
    assert not sidecars.exists() or not any(sidecars.iterdir())


def test_cli_refuses_checkpoints_of_different_bases_in_one_call(tmp_path, monkeypatch):
    a = _synthetic_run(tmp_path, "wacv_dinov3_32fa_s42", "epoch=03-video_auc=0.8409.ckpt", 3, _sd_for("dinov3"))
    b = _synthetic_run(tmp_path, "wacv_xclip_32xc_s42", "epoch=02-video_auc=0.7708.ckpt", 2, _sd_for("xclip"))
    base_file = _write_base(tmp_path, "dinov3", monkeypatch)
    sidecars = tmp_path / "checkpoints"
    argv = ["extract", "--base", str(base_file), "--out", str(tmp_path / "out"), "--sidecars", str(sidecars),
            str(a), str(b)]
    assert etp.main(argv) != 0
    assert not sidecars.exists() or not any(sidecars.iterdir())


def test_cli_fsfm(tmp_path, monkeypatch):
    upstream, model = _fsfm_upstream(tmp_path)
    _pin(monkeypatch, "fsfm", upstream)
    head = _fsfm_head(tmp_path, model)
    config = tmp_path / "fsfm--32FA--score.yaml"
    config.write_text(
        "backbone_name: fsfm\nbackbone_config:\n  weights_dir: ./pretrained/fsfm/x.pth\n", encoding="utf-8"
    )
    sidecars = tmp_path / "checkpoints"
    argv = ["fsfm", "--base", str(upstream), "--config", str(config), "--sidecars", str(sidecars), str(head)]
    assert etp.main(argv) == 0
    side = json.loads((sidecars / "fsfm_32fa_s42.json").read_text(encoding="utf-8"))
    assert set(side) == FSFM_SIDECAR_KEYS
    assert side["config"] == FSFM_CONFIG
    assert side["verify"]["n_mismatch"] == 0
    assert not list(tmp_path.rglob("*.safetensors"))


def test_cli_fsfm_refuses_another_upstream_file(tmp_path, monkeypatch):
    upstream, model = _fsfm_upstream(tmp_path)
    _pin(monkeypatch, "fsfm", upstream)
    other, _ = _fsfm_upstream(tmp_path, seed=6)
    head = _fsfm_head(tmp_path, model)
    config = tmp_path / "c.yaml"
    config.write_text("backbone_name: fsfm\n", encoding="utf-8")
    sidecars = tmp_path / "checkpoints"
    argv = ["fsfm", "--base", str(other), "--config", str(config), "--sidecars", str(sidecars), str(head)]
    assert etp.main(argv) != 0
    assert not sidecars.exists()
