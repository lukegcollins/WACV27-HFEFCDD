"""Load per-expert videos.csv trees and join into one per-video table.

KEY: scores are joined per video on (dataset, task, video_id, label). The short
`video_id` is a SOURCE-video id reused across a dataset's manipulation methods, so
`task` (the method) is part of the key to keep each manipulation a distinct video;
`label` keeps paired-id datasets two-class. All experts agree on `task` per
(video_id, label) (incl. FSFM's separate driver), so the join matches the same
physical video across experts.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _key_cols(df: pd.DataFrame) -> list[str]:
    """Per-video join/dedup key (dataset, task, video_id, label): `task` (the method)
    is part of the key because a source video_id is reused across a dataset's
    manipulations, so each manipulation stays a distinct video. Drops `task` only when
    the column is absent."""
    return ["dataset", "task", "video_id", "label"] if "task" in df.columns \
        else ["dataset", "video_id", "label"]


def load_expert_scores(scores_dir: str | Path) -> pd.DataFrame:
    """Concatenate every per_dataset/*/videos.csv under scores_dir.

    Returns columns: dataset, video_id, label, prediction, frame_count, task.
    `dataset` is taken from the per_dataset/<name> directory name.
    """
    scores_dir = Path(scores_dir)
    root = scores_dir / "per_dataset"
    frames = []
    for ds_dir in sorted(root.iterdir()):
        csv_path = ds_dir / "videos.csv"
        if not csv_path.is_file():
            continue
        d = pd.read_csv(csv_path)
        if d.empty:
            continue
        d["dataset"] = ds_dir.name
        frames.append(d)
    if not frames:
        raise FileNotFoundError(f"no per_dataset/*/videos.csv under {root}")
    out = pd.concat(frames, ignore_index=True)
    # Robust dtypes: an empty/partial videos.csv can promote label/prediction to
    # object dtype, which makes roc_auc_score raise "unknown format". Coerce and
    # drop any unparseable rows so downstream metrics are safe.
    out["label"] = pd.to_numeric(out["label"], errors="coerce")
    out["prediction"] = pd.to_numeric(out["prediction"], errors="coerce")
    out = out.dropna(subset=["label", "prediction"])
    out["label"] = out["label"].astype(int)
    # DeeperForensics 32f REAL videos were extracted into doubled dir names
    # (".../M004_x_camera_y_M004_x_camera_y"); the 64fc reals are single
    # (".../M004_x_camera_y"). Collapse the exact-double tail so the two frame
    # protocols join on a canonical video_id. Restricted to DeFo (safe no-op
    # for single ids and for all other datasets).
    def _dedouble(vid: str) -> str:
        pre, _, last = vid.rpartition("/")
        n = len(last)
        if "_" in last and n % 2 == 1 and last[: (n - 1) // 2] == last[(n + 1) // 2:]:
            return f"{pre}/{last[: (n - 1) // 2]}"
        return vid
    m = out["video_id"].astype(str).str.startswith("DeeperForensics-1.0")
    if m.any():
        out.loc[m, "video_id"] = out.loc[m, "video_id"].astype(str).map(_dedouble)
    # One score per (method, source-video, label): dedup on (dataset, task, video_id,
    # label) keeps each manipulation method distinct (a source id is reused across a
    # dataset's manipulations), while still collapsing genuine same-(method,id,label)
    # repeats (a real video listed under several pairings).
    out = out.drop_duplicates(_key_cols(out), keep="first")
    return out.reset_index(drop=True)


def join_experts(vjepa: pd.DataFrame, dinov3: pd.DataFrame) -> pd.DataFrame:
    """Inner-join two experts into one per-video table on the per-video key.

    Thin wrapper over `join_experts_n`, so the key is `_key_cols` =
    (dataset, task, video_id, label) whenever a `task` column is present (always true
    for real score CSVs). `task` (the method) is part of the key because a source
    `video_id` is reused across a dataset's manipulations, so each manipulation stays a
    distinct video; `label` keeps paired-id datasets (FFIW10K) two-class, aligning
    real->real and fake->fake. Output columns are p_vjepa, p_dinov3 as before.
    """
    return join_experts_n({"vjepa": vjepa, "dinov3": dinov3})


def join_experts_n(experts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Inner-join N experts on (dataset, task, video_id, label) into one per-video table.

    `experts` maps a short name -> a per-expert frame (as from
    load_expert_scores). Each expert's `prediction` becomes column `p_<name>`.
    `task` (the method) is part of the key because a source video_id is reused across a
    dataset's manipulations, so each manipulation stays a distinct video; `label` keeps
    paired-id datasets (FFIW10K) two-class. Generalises join_experts to >=3 experts
    (e.g. FSFM).
    """
    if not experts:
        raise ValueError("join_experts_n requires at least one expert")
    items = list(experts.items())
    name0, df0 = items[0]
    key = _key_cols(df0)
    base = df0.rename(columns={"prediction": f"p_{name0}"})[key + [f"p_{name0}"]]
    for name, df in items[1:]:
        right = df.rename(columns={"prediction": f"p_{name}"})[key + [f"p_{name}"]]
        base = base.merge(right, on=key, how="inner")
    return base.reset_index(drop=True)


def coverage_report(vjepa: pd.DataFrame, dinov3: pd.DataFrame, joined: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset counts: scored by vjepa, by dinov3, by both."""
    def counts(df, name):
        return df.groupby("dataset").size().rename(name)
    out = pd.concat([
        counts(vjepa, "n_vjepa"),
        counts(dinov3, "n_dinov3"),
        counts(joined, "n_both"),
    ], axis=1).fillna(0).astype(int)
    return out.reset_index()
