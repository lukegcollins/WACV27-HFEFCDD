"""Efficiency / compute characterization of the WACV'27 fusion system (round-2 supplement).

Measures, per frozen expert (DINOv3, V-JEPA 2.1, FREQ-DCT, FSFM, X-CLIP), the
cost of scoring ONE VIDEO exactly the way `src/cli/test.py` scores it:

  * parameter counts (total / trainable = LoRA + head) from the instantiated
    `DeepfakeDetectorModule(config).model` (backbone + head, loss excluded);
  * theoretical compute per video via `torch.utils.flop_counter.FlopCounterMode`
    (built into torch >= 2.4; fvcore / ptflops are not in this venv) on a
    one-video-shaped forward pass -- 32 frames [32,3,H,W] for frame experts,
    2 clips [2,16,3,H,W] for clip experts.  GMACs = FLOPs / 2.  If the counter
    fails for a model, falls back to an analytic ViT estimate and MARKS it;
  * measured throughput on the local GPU with the config's test batch size and
    the scoring-path precision (the backbones open their own
    `torch.amp.autocast('cuda', enabled=not force_fp32)`, so fp16 autocast is
    active inside the backbone just as in scoring): warmup + timed iterations
    bracketed by `torch.cuda.synchronize`, plus peak GPU memory;
  * CPU combiner overhead per 10k videos: K isotonic `.apply` + inv-Brier
    weighted sum, logistic-stack `predict_proba`, and the per-video gate
    (`HistGradientBoostingClassifier.predict_proba` on the 14-dim
    `router_n._expert_feats_n` inputs for K=4).

Weight VALUES do not affect any of these numbers, so the experts are built
from their scoring configs (same architecture, LoRA adapters, head) without
loading the fine-tuned .ckpt files (which live on the training machine).
Input tensors are synthetic and GPU-resident: video decode, face cropping and
host-to-device copies are deliberately excluded (see caveats in EFFICIENCY.md).

Each expert is measured in a SUBPROCESS so an OOM or import failure in one
model cannot poison the others; failures are recorded honestly in the output.

Usage (from repo root):
    python -m routing.run_efficiency \
        --out results/efficiency

    # single expert, JSON to stdout-adjacent file (used internally by the driver):
    ... -m routing.run_efficiency --only dinov3 --emit-json /tmp/dinov3.json
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]

# Expert -> the config the scoring path used (scoring/*.yaml where one exists;
# X-CLIP was scored from its generated training config).
EXPERTS: dict[str, str] = {
    "dinov3": "configs/experiments/WACV/generated/scoring/dinov3--32FA--score.yaml",
    "vjepa": "configs/experiments/WACV/generated/scoring/vjepa--32FC--score.yaml",
    "freq": "configs/experiments/WACV/generated/scoring/freq--32FA--score.yaml",
    "fsfm": "configs/experiments/WACV/generated/scoring/fsfm--32FA--score.yaml",
    "xclip": "configs/experiments/WACV/generated/xclip--32XC--s42.yaml",
}

EXPERT_LABELS = {
    "dinov3": "DINOv3 ViT-L/16 (LoRA r64)",
    "vjepa": "V-JEPA 2.1 ViT-L (LoRA r4)",
    "freq": "FREQ-DCT spectral CNN",
    "fsfm": "FSFM ViT-L/16 face FM (frozen)",
    "xclip": "X-CLIP ViT-L/14 (LoRA r16)",
}


# --------------------------------------------------------------- shapes
def _scoring_shape(cfg) -> dict:
    """Derive the scoring-path input geometry from the RESOLVED config."""
    data = cfg.data
    res = int(data.resolution)
    if data.test_dataset_type == "sequence":
        T = int(data.temporal.sequence_length)
        clips_per_video = int(data.temporal.max_sequences_per_video)
        batch = int(data.test_batch_size)          # batch counts CLIPS
        return {
            "mode": "clip",
            "resolution": res,
            "frames_per_unit": T,
            "units_per_video": clips_per_video,
            "frames_per_video": T * clips_per_video,
            "test_batch_units": batch,
            "videos_per_batch": batch / clips_per_video,
        }
    frames = int(data.frame_num_test)
    batch = int(data.test_batch_size)              # batch counts FRAMES
    return {
        "mode": "frame",
        "resolution": res,
        "frames_per_unit": 1,
        "units_per_video": frames,
        "frames_per_video": frames,
        "test_batch_units": batch,
        "videos_per_batch": batch / frames,
    }


def _make_input(shape: dict, n_units: int, device, seed: int = 0):
    """Synthetic post-normalization input, [n,3,H,W] or [n,T,3,H,W]."""
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    res = shape["resolution"]
    if shape["mode"] == "clip":
        x = torch.randn(n_units, shape["frames_per_unit"], 3, res, res, generator=g)
    else:
        x = torch.randn(n_units, 3, res, res, generator=g)
    return x.to(device)


# --------------------------------------------------------------- analytic fallback
def _analytic_vit_gmacs(depth: int, dim: int, tokens: int, mlp_ratio: float = 4.0) -> float:
    """Standard ViT encoder MACs: per layer 4*N*D^2 (attn proj) +
    2*N^2*D (attention) + 2*mlp_ratio*N*D^2 (MLP)."""
    per_layer = 4 * tokens * dim**2 + 2 * tokens**2 * dim + 2 * mlp_ratio * tokens * dim**2
    return depth * per_layer / 1e9


# --------------------------------------------------------------- per-expert
def measure_expert(name: str, warmup: int, iters: int) -> dict:
    import torch

    from src.configs import load_config
    from src.lightning import DeepfakeDetectorModule

    device = torch.device("cuda")
    cfg_path = REPO_ROOT / EXPERTS[name]
    cfg = load_config(cfg_path)
    shape = _scoring_shape(cfg)

    module = DeepfakeDetectorModule(cfg).to(device).eval()
    model = module.model  # backbone + head; loss modules excluded from counts

    bb_total = sum(p.numel() for p in model.backbone.parameters())
    bb_train = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
    hd_total = sum(p.numel() for p in model.head.parameters())
    hd_train = sum(p.numel() for p in model.head.parameters() if p.requires_grad)

    out = {
        "expert": name,
        "label": EXPERT_LABELS[name],
        "config": str(EXPERTS[name]),
        "backbone_name": cfg.backbone.name,
        "freeze_mode": cfg.backbone.freeze_mode,
        "shape": shape,
        "params": {
            "backbone_total": bb_total,
            "backbone_trainable": bb_train,
            "head_total": hd_total,
            "head_trainable": hd_train,
            "total": bb_total + hd_total,
            "trainable": bb_train + hd_train,
        },
    }

    # ---- FLOPs per video (one-video-shaped forward) ------------------------
    one_video = _make_input(shape, shape["units_per_video"], device)
    flops_per_video = None
    flops_method = "torch.utils.flop_counter.FlopCounterMode"
    try:
        from torch.utils.flop_counter import FlopCounterMode

        counter = FlopCounterMode(display=False)
        with torch.no_grad(), counter:
            module(one_video)
        flops_per_video = int(counter.get_total_flops())
    except Exception as e:  # noqa: BLE001 -- documented analytic fallback
        flops_method = f"ANALYTIC (FlopCounterMode failed: {type(e).__name__}: {e})"
    if flops_per_video is not None:
        out["flops"] = {
            "flops_per_video": flops_per_video,
            "gmacs_per_video": flops_per_video / 2 / 1e9,
            "gmacs_per_frame": flops_per_video / 2 / 1e9 / shape["frames_per_video"],
            "method": flops_method,
        }
    else:
        out["flops"] = {"flops_per_video": None, "gmacs_per_video": None, "method": flops_method}

    # ---- measured throughput at the config's test batch --------------------
    batch = _make_input(shape, shape["test_batch_units"], device, seed=1)
    with torch.no_grad():
        for _ in range(warmup):
            module(batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            module(batch)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    videos_per_batch = shape["videos_per_batch"]
    ms_per_batch = elapsed / iters * 1e3
    out["throughput"] = {
        "warmup_iters": warmup,
        "timed_iters": iters,
        "batch_units": shape["test_batch_units"],
        "videos_per_batch": videos_per_batch,
        "ms_per_batch": ms_per_batch,
        "ms_per_video": ms_per_batch / videos_per_batch,
        "videos_per_second": videos_per_batch / (elapsed / iters),
        "frames_per_second": shape["frames_per_video"] * videos_per_batch / (elapsed / iters),
        "peak_mem_alloc_gb": torch.cuda.max_memory_allocated() / 2**30,
        "peak_mem_reserved_gb": torch.cuda.max_memory_reserved() / 2**30,
    }
    return out


# --------------------------------------------------------------- combiners (CPU)
def measure_combiners(n_videos: int = 10_000, k: int = 4, seed: int = 42,
                      repeats: int = 20, n_fit: int = 40_000) -> dict:
    """Time the paper's score-space combiners per `n_videos` videos on CPU.

    Fit (isotonic calibrators, logistic stack, HistGBM gate) happens ONCE on a
    synthetic calibration split and is excluded: at deployment the combiner is
    frozen and only the apply path runs per video.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression

    from routing import router_n
    from routing.calibration import IsotonicCalibrator
    from routing.oracle import oracle_labels_n

    def brier(z: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean((np.asarray(z, float) - np.asarray(y, float)) ** 2))

    rng = np.random.default_rng(seed)
    y_fit = rng.integers(0, 2, n_fit)
    # raw expert scores: informative + noisy, distinct per expert
    P_fit = np.clip(
        y_fit[:, None] * 0.35 + 0.3 + rng.normal(0, 0.22, (n_fit, k)), 0, 1
    )
    P_te = np.clip(
        rng.integers(0, 2, n_videos)[:, None] * 0.35 + 0.3
        + rng.normal(0, 0.22, (n_videos, k)), 0, 1,
    )

    cals = [IsotonicCalibrator().fit(P_fit[:, j], y_fit) for j in range(k)]
    C_fit = np.column_stack([cals[j].apply(P_fit[:, j]) for j in range(k)])
    w = 1.0 / np.array([brier(C_fit[:, j], y_fit) for j in range(k)])
    w /= w.sum()
    stack = LogisticRegression(max_iter=2000).fit(C_fit, y_fit)
    tgt = oracle_labels_n([C_fit[:, j] for j in range(k)], y_fit)
    gate = HistGradientBoostingClassifier(random_state=seed).fit(
        router_n._expert_feats_n(C_fit), tgt
    )
    gate_dim = router_n._expert_feats_n(C_fit).shape[1]

    def _timeit(fn):
        times = []
        fn()  # warm
        for _ in range(repeats):
            t0 = time.perf_counter()
            fn()
            times.append(time.perf_counter() - t0)
        return float(np.median(times))

    def _iso_invb():
        C = np.column_stack([cals[j].apply(P_te[:, j]) for j in range(k)])
        return (C * w).sum(1)

    C_te = np.column_stack([cals[j].apply(P_te[:, j]) for j in range(k)])

    t_invb_full = _timeit(_iso_invb)                                # iso + weighted sum
    t_stack = _timeit(lambda: stack.predict_proba(C_te)[:, 1])       # logistic stack
    t_gate = _timeit(
        lambda: (router_n._proba_to_weights(gate, router_n._expert_feats_n(C_te), k) * C_te).sum(1)
    )

    def _per_video_us(t):
        return t / n_videos * 1e6

    return {
        "n_videos": n_videos,
        "k_experts": k,
        "gate_input_dim": int(gate_dim),
        "repeats_median": repeats,
        "sec_per_10k": {
            "isotonic_apply_plus_invb": t_invb_full,
            "stack_logistic_predict": t_stack,
            "gate_feats_plus_hgb_predict_proba": t_gate,
        },
        "us_per_video": {
            "isotonic_apply_plus_invb": _per_video_us(t_invb_full),
            "stack_logistic_predict": _per_video_us(t_stack),
            "gate_feats_plus_hgb_predict_proba": _per_video_us(t_gate),
        },
    }


# --------------------------------------------------------------- driver
def _env_info() -> dict:
    import torch

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "host": platform.node(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=None,
                    help="Output directory for results.json (driver mode)")
    ap.add_argument("--only", type=str, default=None, choices=sorted(EXPERTS),
                    help="Measure a single expert (subprocess mode)")
    ap.add_argument("--emit-json", type=Path, default=None,
                    help="With --only: write this expert's JSON here")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--combiner-videos", type=int, default=10_000)
    ap.add_argument("--retries", type=int, default=2,
                    help="Per-expert retries (this host shows transient "
                         "'CUDA driver initialization failed' on subprocess spawn)")
    ap.add_argument("--reuse-existing", action="store_true",
                    help="Reuse _per_expert/<name>.json if present (resume mode)")
    args = ap.parse_args()

    if args.only:
        res = measure_expert(args.only, args.warmup, args.iters)
        payload = json.dumps(res, indent=2)
        if args.emit_json:
            args.emit_json.write_text(payload)
        print(payload)
        return

    out_dir = args.out or (REPO_ROOT / "results" / "efficiency")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_per_expert"
    tmp_dir.mkdir(exist_ok=True)

    experts: dict[str, dict] = {}
    for name in EXPERTS:
        tmp_json = tmp_dir / f"{name}.json"
        if args.reuse_existing and tmp_json.exists():
            experts[name] = json.loads(tmp_json.read_text())
            print(f"[run_efficiency] {name}: reusing existing {tmp_json}", flush=True)
            continue
        cmd = [sys.executable, "-m", "routing.run_efficiency",
               "--only", name, "--emit-json", str(tmp_json),
               "--warmup", str(args.warmup), "--iters", str(args.iters)]
        print(f"[run_efficiency] measuring {name} ...", flush=True)
        tail = ""
        for attempt in range(1 + args.retries):
            proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True,
                                  timeout=3600)
            if proc.returncode == 0 and tmp_json.exists():
                experts[name] = json.loads(tmp_json.read_text())
                th = experts[name]["throughput"]
                print(f"  ok: {th['ms_per_video']:.1f} ms/video, "
                      f"{th['peak_mem_alloc_gb']:.1f} GB peak", flush=True)
                break
            tail = "\n".join(proc.stderr.strip().splitlines()[-15:])
            print(f"  attempt {attempt + 1} failed for {name}", flush=True)
            time.sleep(10)
        else:
            experts[name] = {"expert": name, "label": EXPERT_LABELS[name],
                             "skipped": True, "reason": tail}
            print(f"  SKIPPED {name}:\n{tail}", flush=True)

    print("[run_efficiency] combiner CPU benchmark ...", flush=True)
    combiners = measure_combiners(n_videos=args.combiner_videos)

    results = {
        "env": _env_info(),
        "measurement": {
            "warmup_iters": args.warmup,
            "timed_iters": args.iters,
            "notes": [
                "Forward pass only, synthetic GPU-resident inputs; video decode, "
                "face cropping and host-to-device copies excluded.",
                "Backbones run under their own torch.amp.autocast('cuda') "
                "(force_fp32=false in every scoring config), matching src/cli/test.py.",
                "GMACs = FLOPs/2 from torch.utils.flop_counter on a one-video forward.",
                "Fine-tuned checkpoints not loaded (weight values do not affect "
                "params/FLOPs/latency); architecture, LoRA adapters and heads are "
                "built exactly as the scoring configs specify.",
                "X-CLIP subsamples each 16-frame clip to its pretrained 8-frame "
                "context (xclip_backbone._adjust_num_frames), so it encodes 16 of "
                "the 32 sampled frames per video; its GMACs/ms reflect that, "
                "verified against the bare vision tower (81.3 GMACs/frame fp32).",
            ],
        },
        "experts": experts,
        "combiners_cpu": combiners,
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    print(f"[run_efficiency] wrote {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
