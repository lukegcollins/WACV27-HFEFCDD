"""Checkpoint-independent smoke tests for tools/routing/run_efficiency.py.

No GPU, no model weights: exercises the shape derivation, the analytic
fallback formula, and the CPU combiner benchmark on tiny synthetic data.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from routing.run_efficiency import (
    EXPERTS,
    _analytic_vit_gmacs,
    _scoring_shape,
    measure_combiners,
)


def _cfg(test_dataset_type, resolution, *, frame_num_test=32, test_batch_size=512,
         sequence_length=16, max_sequences_per_video=2):
    temporal = SimpleNamespace(
        sequence_length=sequence_length,
        max_sequences_per_video=max_sequences_per_video,
    )
    data = SimpleNamespace(
        test_dataset_type=test_dataset_type,
        resolution=resolution,
        frame_num_test=frame_num_test,
        test_batch_size=test_batch_size,
        temporal=temporal,
    )
    return SimpleNamespace(data=data)


def test_scoring_shape_frame_mode():
    s = _scoring_shape(_cfg("single", 224, frame_num_test=32, test_batch_size=512))
    assert s["mode"] == "frame"
    assert s["frames_per_video"] == 32
    assert s["units_per_video"] == 32
    assert s["videos_per_batch"] == pytest.approx(16.0)


def test_scoring_shape_clip_mode():
    s = _scoring_shape(_cfg("sequence", 256, test_batch_size=32,
                            sequence_length=16, max_sequences_per_video=2))
    assert s["mode"] == "clip"
    assert s["frames_per_video"] == 32
    assert s["units_per_video"] == 2
    assert s["videos_per_batch"] == pytest.approx(16.0)


def test_analytic_vit_gmacs_vitl16_224_ballpark():
    # ViT-L/16 @224: 24 layers, dim 1024, 197 tokens -> ~60 GMACs/frame
    g = _analytic_vit_gmacs(depth=24, dim=1024, tokens=197)
    assert 45 < g < 80


def test_expert_config_paths_exist():
    from routing.run_efficiency import REPO_ROOT

    if not (REPO_ROOT / "configs").is_dir():
        pytest.skip("needs the Workbench's configs/ directory (the expert scoring configs), which this repository does "
                    "not include")
    for rel in EXPERTS.values():
        assert (REPO_ROOT / rel).exists(), rel


def test_measure_combiners_tiny():
    res = measure_combiners(n_videos=200, k=4, seed=0, repeats=2, n_fit=600)
    assert res["k_experts"] == 4
    # K=4 gate features: 4 scores + 4 confidences + 6 pairwise = 14
    assert res["gate_input_dim"] == 14
    for v in res["us_per_video"].values():
        assert np.isfinite(v) and v > 0
