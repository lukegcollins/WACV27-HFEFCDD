"""K=5 operating-point analysis — honest-LOFO certification of the K=5 gate tie.

Audit item (2026-07-10 missed-findings audit): the K=5 routing tie was never
certified under the honest LOFO protocol (multiseed_k5 ran crossfit/lodo only),
and the paper's "calibration win grows K4->K5" sentence (05b) is quoted under
crossfit only. This thin wrapper closes both gaps WITHOUT touching shared code:

  * imports the audited entry point ``routing.run_operating_points``
    (which since 2026-07-10 carries the corrected DFDM(-C23)->CDF family alias)
  * extends CANON with the 5th expert ``xclip`` (variant 32XC, retrained
    per-seed — NOT added to FROZEN; only fsfm stays frozen @ s42)
  * runs protocols **lofo** (the honest certification) + **crossfit** (the
    reference the paper's K5 claims were quoted under)

Everything else — combiners, folds, 2000-iter paired family-cluster bootstrap,
recal_brier — is the unmodified run_operating_points machinery, so K=5 rows are
directly comparable to the K=4 rows in ``operating_points_dfdm_alias/``.

Usage (CPU-only):
  python -m routing.run_operating_points_k5 \
    --scores-root results/scores \
    --protocols lofo crossfit \
    --out results/analysis/operating_points_k5_dfdm_alias
"""
from __future__ import annotations

import sys
from pathlib import Path

from routing import run_operating_points as rop

K5_CANON = ["vjepa", "dinov3", "fsfm", "freq", "xclip"]
_REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = _REPO / "output" / "operating_points_k5_dfdm_alias"


def main() -> int:
    # xclip must already be a known variant (32XC) and must NOT be frozen.
    assert rop.VARIANT["xclip"] == "32XC", "xclip variant drifted from 32XC"
    assert "xclip" not in rop.FROZEN, "xclip is retrained per-seed, not frozen"
    assert ("DFDM-C23" in rop.FAMILY and rop.FAMILY["DFDM-C23"] == "CDF"), \
        "expected the 2026-07-10 DFDM->CDF alias in run_operating_points.FAMILY"
    rop.CANON = K5_CANON  # module-global: main()/best_k_name() read this
    if not any(a == "--out" or a.startswith("--out=") for a in sys.argv[1:]):
        sys.argv += ["--out", str(DEFAULT_OUT)]
    return rop.main()


if __name__ == "__main__":
    sys.exit(main())
