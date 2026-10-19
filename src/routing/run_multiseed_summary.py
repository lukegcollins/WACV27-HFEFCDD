"""Cross-seed summary of the headline routing metrics (P1 calibration win, P2 diversity law).

Each training seed retrains three experts (dinov3, vjepa, freq); FSFM is FROZEN, so
its single scoring (``fsfm--32FA_s<fsfm_seed>``) is reused for every seed. Per
seed × K(2,3,4) × protocol(crossfit,lodo) we compute -- with the SAME calibrated
soft-gate / mean-fusion / oracle primitives as ``run_diversity_curve`` plus the
``run_tier1_theorem`` proper-scoring rules -- the metrics the reviewers asked for
error bars on, then report **mean ± std across seeds**:

  - gate_soft / mean_fusion macro video-AUC and the paired gate−mf delta  (the AUC tie)
  - gate_soft / mean_fusion Brier + log-loss, and Brier reduction %        (the P1 win)
  - per-video oracle headroom, all-wrong rate, BlindSpotGain               (the P2 law)

CPU-only. Writes ``multiseed_summary.{json,md}`` under the analysis dir.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from routing.io_join import load_expert_scores, join_experts_n
from routing import router_n
from routing.oracle import baseline_table_n
from routing import tier0_stats as T
from routing.tier1_oracle_theorem import brier, log_loss

CANON = ["vjepa", "dinov3", "fsfm", "freq"]
# VARIANT carries the opt-in 5th expert (xclip @ 32XC); CANON stays 4-wide so the
# default cross-seed summary is unchanged. xclip is retrained per-seed (NOT frozen).
VARIANT = {"vjepa": "32FC", "dinov3": "32FA", "fsfm": "32FA", "freq": "32FA", "xclip": "32XC"}
FROZEN = {"fsfm"}                    # frozen experts reuse a single (fsfm_seed) scoring
KS = (2, 3, 4)                       # 2=vjepa+dinov3, 3=+fsfm, 4=+freq (canonical order)


_REPO = Path(__file__).resolve().parents[2]

def ks_for(experts) -> tuple:
    """The K values to summarise for an expert list: 2..len(experts) (canonical order).
    Default 4-expert -> (2,3,4); the K=5 extension (+xclip) -> (2,3,4,5)."""
    return tuple(range(2, len(experts) + 1))


def expert_dirs_for_seed(root, seed: int, fsfm_seed: int = 42, experts=CANON) -> dict[str, Path]:
    """Score dir per expert for a given training seed. Frozen experts (FSFM) reuse
    their `fsfm_seed` scoring; retrained experts use `seed`."""
    root = Path(root)
    out = {}
    for n in experts:
        s = fsfm_seed if n in FROZEN else seed
        out[n] = root / f"{n}--{VARIANT[n]}_s{s}"
    return out


def aggregate(values: list) -> dict:
    """mean / sample-std (ddof=1, 0.0 when n<2) / n / surviving values; drops None/NaN."""
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return {"mean": None, "std": None, "n": 0, "values": []}
    arr = np.asarray(vals, float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return {"mean": float(arr.mean()), "std": std, "n": len(vals), "values": vals}


def _seed_rows(df, seed: int, n_boot: int, experts=CANON, ks=KS) -> dict:
    """All (mode, K) metric rows for one seed's joined expert frame."""
    y = df["label"].to_numpy(); ds = df["dataset"].to_numpy()
    rows: dict[str, dict[int, dict]] = {}
    for mode in ("crossfit", "lodo"):
        rows[mode] = {}
        prev_allwrong = None
        for k in ks:
            names = experts[:k]
            pred_cols = [f"p_{n}" for n in names]
            raw_preds = [df[c].to_numpy() for c in pred_cols]
            if mode == "crossfit":
                C, W = router_n.crossfit(df, pred_cols, [], k=5, seed=seed,
                                         use_calibration=True, gate_inputs="expert", model="gbm")
            else:
                C, W = router_n.lodo(df, pred_cols, [], seed=seed,
                                     use_calibration=True, gate_inputs="expert", model="gbm")
            mean_fusion = C.mean(axis=1)
            gate_soft = (W * C).sum(axis=1)
            bt = baseline_table_n(df, pred_cols, names, seed=seed)
            delta = T.paired_delta_ci(gate_soft, mean_fusion, y, ds, n_boot=n_boot, seed=seed)
            allwrong = T.all_wrong_rate(raw_preds, y)
            blindspot = None if prev_allwrong is None else (prev_allwrong - allwrong)
            prev_allwrong = allwrong
            gb, mb = brier(gate_soft, y), brier(mean_fusion, y)
            rows[mode][k] = {
                "best_single": bt["best_single"],
                "mean_fusion_auc": T.macro_auc(mean_fusion, y, ds),
                "gate_soft_auc": T.macro_auc(gate_soft, y, ds),
                "gate_minus_mf_pp": delta["delta"] * 100,
                "gate_minus_mf_sig": bool(delta["significant"]),
                "gate_soft_brier": gb,
                "mean_fusion_brier": mb,
                "brier_reduction_pct": (1.0 - gb / mb) * 100 if mb > 0 else 0.0,
                "gate_soft_logloss": log_loss(gate_soft, y),
                "mean_fusion_logloss": log_loss(mean_fusion, y),
                "oracle_pervideo": bt["oracle_pervideo"],
                "oracle_headroom_pp": bt["headroom_pervideo_pp"],
                "all_wrong_rate": allwrong,
                "blindspot_gain": blindspot,
            }
    return rows


# metric -> (display label, formatter, scale-to-pp?)
_METRICS = [
    ("gate_soft_auc",      "gate_soft macro-AUC",      "{:.4f}"),
    ("mean_fusion_auc",    "mean_fusion macro-AUC",    "{:.4f}"),
    ("gate_minus_mf_pp",   "Δ gate−mf (pp)",           "{:+.3f}"),
    ("gate_soft_brier",    "gate_soft Brier",          "{:.4f}"),
    ("mean_fusion_brier",  "mean_fusion Brier",        "{:.4f}"),
    ("brier_reduction_pct","Brier reduction (%)",      "{:+.2f}"),
    ("gate_soft_logloss",  "gate_soft log-loss",       "{:.4f}"),
    ("mean_fusion_logloss","mean_fusion log-loss",     "{:.4f}"),
    ("oracle_headroom_pp", "oracle headroom (pp)",     "{:+.2f}"),
    ("all_wrong_rate",     "all-experts-wrong rate",   "{:.4f}"),
    ("blindspot_gain",     "BlindSpotGain (Δall-wrong)","{:+.4f}"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root", default=str(_REPO / "results" / "scores"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 137, 1729])
    ap.add_argument("--fsfm-seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=_REPO / "results" / "analysis" / "multiseed")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--experts", nargs="+", default=list(CANON),
                    help="canonical-order expert set (default: the 4 canonical experts). "
                         "Pass 'vjepa dinov3 fsfm freq xclip' for the K=5 extension.")
    a = ap.parse_args()
    experts = list(a.experts)
    ks = ks_for(experts)

    per_seed: dict[int, dict] = {}
    n_videos: dict[int, int] = {}
    for seed in a.seeds:
        dirs = expert_dirs_for_seed(a.scores_root, seed, a.fsfm_seed, experts)
        missing = [n for n, d in dirs.items() if not d.exists()]
        if missing:
            print(f"!! seed {seed}: missing expert dirs {missing} -> skipped")
            continue
        df = join_experts_n({n: load_expert_scores(dirs[n]) for n in experts})
        n_videos[seed] = int(len(df))
        print(f"seed {seed}: joined {len(df)} videos / {df['dataset'].nunique()} datasets")
        per_seed[seed] = _seed_rows(df, seed, a.n_boot, experts, ks)

    seeds_done = sorted(per_seed)
    summary: dict = {"seeds": seeds_done, "n_videos_per_seed": n_videos,
                     "experts_by_k": {k: experts[:k] for k in ks}, "by_mode": {}}
    for mode in ("crossfit", "lodo"):
        summary["by_mode"][mode] = {}
        for k in ks:
            agg = {}
            for metric, _, _ in _METRICS:
                agg[metric] = aggregate([per_seed[s][mode][k].get(metric) for s in seeds_done])
            # how many seeds had a SIGNIFICANT gate−mf delta (consensus, not averaged)
            sig_votes = sum(1 for s in seeds_done if per_seed[s][mode][k]["gate_minus_mf_sig"])
            agg["gate_minus_mf_sig_votes"] = {"n_sig": sig_votes, "n_seeds": len(seeds_done)}
            summary["by_mode"][mode][k] = agg

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "multiseed_summary.json").write_text(json.dumps(summary, indent=2))

    # ---- markdown ----
    legend = ", ".join(f"{k}={'+'.join(experts[:k]) if k == ks[0] else '+' + experts[k-1]}" for k in ks)
    L = [f"# Cross-seed routing summary -- seeds {seeds_done} "
         f"(FSFM frozen @ s{a.fsfm_seed}; {a.n_boot}-boot cluster CI per seed)\n",
         f"Videos/seed: {n_videos}. Mean ± std (sample, ddof=1) across "
         f"{len(seeds_done)} seeds. K: {legend}.\n"]
    head = "| metric | " + " | ".join(f"K={k}" for k in ks) + " |"
    sep = "|---|" + "---|" * len(ks)
    for mode in ("crossfit", "lodo"):
        L += [f"\n## {mode}\n", head, sep]
        for metric, label, fmt in _METRICS:
            cells = []
            for k in ks:
                a_ = summary["by_mode"][mode][k][metric]
                if a_["mean"] is None:
                    cells.append("--")
                else:
                    cells.append(f"{fmt.format(a_['mean'])} ± {fmt.format(a_['std']).lstrip('+')}")
            L.append(f"| {label} | " + " | ".join(cells) + " |")
        # significance-consensus row
        votes = [summary["by_mode"][mode][k]["gate_minus_mf_sig_votes"] for k in ks]
        cells = [f"{v['n_sig']}/{v['n_seeds']}" for v in votes]
        L.append("| gate>mf sig (seeds) | " + " | ".join(cells) + " |")
    (a.out / "multiseed_summary.md").write_text("\n".join(L))
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
