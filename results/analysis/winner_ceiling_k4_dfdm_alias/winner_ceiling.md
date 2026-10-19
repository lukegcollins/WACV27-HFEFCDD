# Winner-predictability ceiling (LOFO)

- videos: **43452**  | experts (4): vjepa, dinov3, fsfm, freq
- oracle-winner counts per expert: {'vjepa': 14144, 'dinov3': 16947, 'fsfm': 9690, 'freq': 2671}

- **q_ceiling (out-of-family, LeaveOneGroupOut)**: **0.8438 ± 0.0592** over 12 family folds
- q_ceiling_iid (random 5-fold, in-distribution): 0.8787
- q_majority (always pick the most-often-best expert): 0.3900
- out-of-family headroom over majority: **+0.4537**

**Reading:** the per-video winner is predictable out-of-family (q_ceiling +0.454 over majority). So routing's failure is NOT an unpredictability artifact -- even a near-optimal gate (q up to q_ceiling) still cannot beat global fusion on AUC, because the corner theorem caps any within-hull soft router. Compare q_ceiling to the realized gate's q (operating-points) to quantify the remaining gate headroom that AUC nonetheless forbids.
