# CHECKPOINTS

The experts of the paper (DINOv3, V-JEPA 2.1, FREQ-DCT, X-CLIP), each at seeds 42, 137 and 1729, released as the parts that training changed. That is 12 files. Each is a `.safetensors` archive with a JSON sidecar of the same stem in `checkpoints/` that records how it was made. The FSFM expert is not a release file (see "FSFM" below), and it keeps a sidecar too, so `checkpoints/` holds 13.

## The files

Each file is made from the checkpoint a shipped score tree was made from: the one named in that tree's `SOURCE.txt`. `results/provenance/experts.csv` maps every score tree to its checkpoint, epoch, validation Video-AUC, checkpoint sha256, training commit, release file and base. The 64-frame trees (`64FA`, `64FC`) were scored with the same 32-frame checkpoints. The epoch and validation Video-AUC are those in the checkpoint's file name, and `src/checkpoints/test_evaluated_checkpoints.py` checks every sidecar against the score trees. The values below come from the sidecars (epoch, validation AUC, `parts_sha256`) and from the release files in `data/release` (size); `src/test_manifest.py` checks them against the sidecars again.

The files are not kept in git. Download each into `data/release/` and check it with `sha256sum`; the sha256 of each is also recorded as `parts_sha256` in its sidecar. The download locations are not yet published.

| Expert | Seed | Epoch | Val AUC | File | Size | sha256 | URL |
|---|---|---|---|---|---|---|---|
| DINOv3 | 42 | 3 | 0.8409 | `dinov3_32fa_s42.safetensors` | 121,707,456 B | `8477f7a2b1ae001d05d68dbde404335b7a6b981dbb8728b09111beba66b93651` | URL pending (Google Drive) |
| DINOv3 | 137 | 4 | 0.8648 | `dinov3_32fa_s137.safetensors` | 121,707,456 B | `59f7882c7389c4cb66f2b633e96e00533482d49f5b6e67f33aa452d028db9884` | URL pending (Google Drive) |
| DINOv3 | 1729 | 3 | 0.8608 | `dinov3_32fa_s1729.safetensors` | 121,707,456 B | `655a65cb4a404732070913fa15329a6e66f26d90b89c9bd73cf90e211c2ab675` | URL pending (Google Drive) |
| V-JEPA 2.1 | 42 | 7 | 0.9205 | `vjepa_32fc_s42.safetensors` | 6,369,360 B | `db62e79b6f931df9d1fc9cdaae42b4b1f9471774449ab9e0f69ce6ead59b7186` | URL pending (Google Drive) |
| V-JEPA 2.1 | 137 | 8 | 0.9281 | `vjepa_32fc_s137.safetensors` | 6,369,360 B | `528da8e518a89d60a956fce3e6bc9e047a384556d6ef0f348d1010b3af376a89` | URL pending (Google Drive) |
| V-JEPA 2.1 | 1729 | 4 | 0.9321 | `vjepa_32fc_s1729.safetensors` | 6,369,360 B | `8eb8fd360853ad4d2193feb58701f9d143a9c5c92bb27e638149f890af25ebef` | URL pending (Google Drive) |
| FREQ-DCT | 42 | 4 | 0.6363 | `freq_32fa_s42.safetensors` | 4,129,216 B | `1fad88a4fcb4eeb6956a6aab234192493a0b6b26d26f5943c4151993b256e5b2` | URL pending (Google Drive) |
| FREQ-DCT | 137 | 2 | 0.6216 | `freq_32fa_s137.safetensors` | 4,129,216 B | `362e2efc2e9b5136a6d3018b9f4c315324cfd6dc17cc883d1a2c5f4cc9d31357` | URL pending (Google Drive) |
| FREQ-DCT | 1729 | 4 | 0.6365 | `freq_32fa_s1729.safetensors` | 4,129,216 B | `b0f45bcabd6e91bdb5bd32e6d30f088f3a235d1e6c400d380bb10baeb868ab64` | URL pending (Google Drive) |
| X-CLIP | 42 | 2 | 0.7708 | `xclip_32xc_s42.safetensors` | 12,625,584 B | `ba4518803a715756db1edff8a0286543a218d61cd4178dcbc562974a4230126a` | URL pending (Google Drive) |
| X-CLIP | 137 | 7 | 0.7760 | `xclip_32xc_s137.safetensors` | 12,625,584 B | `54b0f5c3c4fdf6ae25fd473eaebdd16909277a2d49e42dd6a2d0c7140a41f674` | URL pending (Google Drive) |
| X-CLIP | 1729 | 2 | 0.7635 | `xclip_32xc_s1729.safetensors` | 12,625,584 B | `eb381066963ad952173c6276a4343597354d9c947c38e05e214b2c7a24fbd430` | URL pending (Google Drive) |

## FSFM

FSFM is not a release file. The frozen FS-VFM ViT-L/16 is the authors' own release and runs unchanged from its own checkpoint. The scoring put a two-tensor head over it, and that head is the upstream checkpoint's `head.weight` and `head.bias` with the two output rows swapped to this repository's label order (the upstream detector orders its logits [fake, real]; the framework reads probability 1 as the fake score). Nothing derived from FSFM is therefore redistributed: the head is rebuilt from the upstream file.

| Field | Value |
|---|---|
| Name | `Wolowolo/fsfm-3c` |
| URL | https://huggingface.co/Wolowolo/fsfm-3c |
| Revision | `59f7b50a1865d53b0cc1c80ec620022c39b11c9a` |
| File | `finetuned_models/FS-VFM_extensions/cross_dataset_DFD_and_DiFF/ViT-L_VF2_600e/FT_on_FF++_c23_32frames/checkpoint-min_val_loss.pth` |
| sha256 of that file | `6853808b4a4a719253fd3129335dc41b3667a423e1160c3147af2e5d275abcf7` |
| Licence | Creative Commons Attribution-NonCommercial 4.0 (`LICENSE-FSFM.md`) |

The revision was recorded after the download, not before it. The sha256 is what proves the file is the one the scores were made with, so check the sha256 and treat the revision as a pointer to where the file lives.

Rebuild the head from the repository root (needs torch and safetensors, which the repository environment does not install):

```python
import sys; sys.path.insert(0, "src/checkpoints")
from pathlib import Path
from extract_trained_parts import rebuild_fsfm_head

head = rebuild_fsfm_head(Path("checkpoint-min_val_loss.pth"))   # the upstream file, sha256 checked
# {"model.head.head.1.weight": ..., "model.head.head.1.bias": ...}
```

`rebuild_fsfm_head` refuses any file whose sha256 differs from the one above. `checkpoints/fsfm_32fa_s42.json` records the rebuild call, the digest of the rebuilt head (`rebuilt_head_sha256`, a format-independent digest of the tensors) and the check that the rebuilt head equals, tensor by tensor and bit for bit, the head checkpoint the scoring loaded (2 tensors compared, 0 mismatches). The FSFM expert is frozen, so one scoring at seed 42 serves all seeds.

## Base licences

The base weights are not redistributed here. A released file is a derivative of its base and follows the base's licence.

| Expert | Base | Licence of the base | Released parts |
|---|---|---|---|
| DINOv3 | `facebook/dinov3-vitl16-pretrain-lvd1689m` | DINOv3 License (`LICENSE-DINOv3.md`) | distributed under the DINOv3 License |
| V-JEPA 2.1 | ViT-L/16 `ema_encoder` of `vjepa2_1_vitl_dist_vitG_384.pt` (facebookresearch/vjepa2) | MIT (`LICENSE-VJEPA2.1.md`) | MIT |
| X-CLIP | `microsoft/xclip-large-patch14` | MIT (`LICENSE-XCLIP.md`) | MIT |
| FREQ-DCT | none | not applicable | MIT, this repository's licence (`LICENSE`) |
| FSFM | `Wolowolo/fsfm-3c` | CC BY-NC 4.0 (`LICENSE-FSFM.md`) | nothing released |

`LICENSE-XCLIP.md` is the licence file of the `microsoft/VideoX` repository, copied verbatim, which is why its title line names 2D-TAN. The V-JEPA 2.1 base is a direct download with no revision, so its sidecar records the download's ETag and its sha256 instead.

## What was removed

In each original Lightning checkpoint almost all of the weight is a frozen public backbone, which is not ours to redistribute, plus training state. A released file keeps only

- every backbone tensor that differs from the base weights (none, for these experts: the backbones are frozen and adapted by LoRA);
- the LoRA adapter tensors `lora_A` and `lora_B`;
- the classification head;
- any other `state_dict` entry the base cannot supply (the two input-normalisation buffers of V-JEPA 2.1);

under the key names of the original `state_dict`. For FREQ-DCT, which has no public base, the whole `state_dict` ships.

Removed:

- the frozen tensors that equal the base, bitwise: 415 for DINOv3, 300 for V-JEPA 2.1 and 927 for X-CLIP, each identical to the base weights in dtype, shape and bytes;
- the training objective's own parameters (`loss_fn.*`, 17 tensors for each of those three), which inference does not call and which are not needed to run a model;
- optimiser state, learning-rate schedulers, loop state, step counters and callback state, the last of which recorded absolute paths of the training machine.

| Expert | Kept: LoRA | Kept: head | Kept: other | Kept: backbone | Removed: equal to base |
|---|---|---|---|---|---|
| DINOv3 | 288 | 4 | 0 | 0 | 415 |
| V-JEPA 2.1 | 194 | 2 | 2 | 0 | 300 |
| FREQ-DCT | 0 | 4 | 0 | 23 | none (no base) |
| X-CLIP | 192 | 2 | 0 | 0 | 927 |

The extraction script is `src/checkpoints/extract_trained_parts.py`. Its `verify` function rebuilds every non-`loss_fn` tensor of the original checkpoint from the released parts and the base weights, and compares the result with the original tensor by tensor on dtype, shape and raw bytes, so `-0.0` and `+0.0` differ. A released tensor that the original checkpoint lacks counts as a mismatch. All 12 files gave 0 mismatches, and each sidecar records the counts under `verify`. That is the proof that the rebuild is bit for bit: the model rebuilt from the parts and the base has exactly the tensors of the checkpoint that produced the scores, except for the `loss_fn.*` buffers, which inference does not use.

## How to reassemble a model

Common to every base: build the detector from the sidecar's `config` field (the resolved training configuration, with paths removed), load the base weights into its backbone, and load the released tensors over them with `strict=False`. The released file holds only part of the `state_dict`, so a strict load would report the base tensors as missing; the training-only `loss_fn.*` buffers are absent too and are not needed for inference. The keys in a file are the original `state_dict` names. In a PEFT-wrapped backbone each adapted layer stores its base weight as `<name>.base_layer.weight` and `.bias`, which maps back to `<name>.weight` and `.bias`. The sidecar fields `key_prefix`, `base_key_prefix` and `peft_wrapped` give the layout, and `kept_keys` and `dropped_groups` count what each file holds and what was left out. `base_key` and `reassemble` in `src/checkpoints/extract_trained_parts.py` are the reference for the key mapping, at the level of `state_dict` entries.

Check each base with its recorded sha256 before use: `check_base` in the same file refuses any other file.

**DINOv3.**
1. Fetch `facebook/dinov3-vitl16-pretrain-lvd1689m`, revision `ea8dc2863c51be0a264bab82070e3e8836b02d51`, file `model.safetensors` (gated; accept the DINOv3 License first). Its sha256 is `dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179`.
2. Backbone keys are `model._orig_mod.backbone.model.base_model.model.<hugging-face key>`; `_orig_mod` comes from `torch.compile` and `base_model.model.` from PEFT. The head is `model._orig_mod.head.*`, a two-layer head (4 tensors).
3. Wrap the base model with PEFT first (rank 64, alpha 128, dropout 0.05, on `q_proj`, `k_proj`, `v_proj`, `o_proj`, `up_proj` and `down_proj`), then load the adapter tensors and the head.

**V-JEPA 2.1.**
1. Download `vjepa2_1_vitl_dist_vitG_384.pt` from https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt. There is no revision; the recorded ETag is `75aac8d267d11f285683714d390dc0ed-615` and the sha256 is `7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6`.
2. The base tensors are the `ema_encoder` entry of that file, with keys under `module.backbone.`. Backbone keys in a released file are `model.backbone.model.base_model.model.<key>` (no `torch.compile`); the head is `model.head.*` (a linear head, 2 tensors). The two kept buffers `model.backbone._norm_mean` and `model.backbone._norm_std` are set from the configuration.
3. Wrap with PEFT (rank 4, alpha 8, on `qkv`, `proj`, `fc1` and `fc2`), then load the adapter tensors, the buffers and the head.

**X-CLIP.**
1. Fetch `microsoft/xclip-large-patch14`, revision `a9dd1429a16cf305df2aaea232d5e8dceba1c675`, file `model.safetensors`. Its sha256 is `5dfd16f191d773419419419b3ed4f4b72c20923347b0265373bd733fd69f7332`.
2. Backbone keys are `model.backbone.model.base_model.model.<hugging-face key>`; the head is `model.head.*` (a linear head, 2 tensors).
3. Wrap with PEFT (rank 16, alpha 32, dropout 0.05, on `q_proj`, `k_proj`, `v_proj` and `out_proj`; the MIT module and prompt generator are not adapted), then load the adapter tensors and the head.

**FREQ-DCT.** No base. The file holds the whole network: build the detector from the sidecar's `config` and load the file with `strict=False`. Keys are `model._orig_mod.backbone.*` and `model._orig_mod.head.*` (23 and 4 tensors).

**FSFM.** Load the upstream checkpoint as it is, and replace its head with the tensors from `rebuild_fsfm_head` (see above).

The training code is in the Deepfake Workbench, at the commits the sidecars record under `train_commit`; running a model on your own video is done by the `deepfake-workbench` adapter (dfwb-research), which is not yet released.

## Licence

The released DINOv3 parts are derivatives of DINOv3 and are distributed under the DINOv3 License (`LICENSE-DINOv3.md`). The released V-JEPA 2.1 and X-CLIP parts are distributed under the MIT licences of their bases (`LICENSE-VJEPA2.1.md`, `LICENSE-XCLIP.md`). The released FREQ-DCT parts, which have no third-party base, are distributed under this repository's MIT licence (`LICENSE`). The code and text of this repository are MIT.
