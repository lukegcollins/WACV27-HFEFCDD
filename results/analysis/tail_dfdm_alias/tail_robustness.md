# Tail robustness -- the constructive positive the corner theorem permits

**Verdict:** TAIL POSITIVE under honest LOFO -- diversity law (all-wrong K2->K4 −4.7pp, sig); fusion robustness: worst_family_auc, aurc_lower, tpr_at_1pct

## lofo (HONEST)  -- experts by AUC: dinov3, vjepa, fsfm, freq
- all-wrong curve: K1=15.2%, K2=7.1%, K3=4.6%, K4=2.3%
- **diversity law** all-wrong K2−K4: +4.74pp [+2.97,+6.18] SIG
- fusion worst_family_auc (invb − best_single): +4.15pp [+2.88,+6.86] SIG
- fusion aurc_lower (invb − best_single): +2.01pp [+0.85,+2.95] SIG
- fusion tpr_at_1pct (invb − best_single): +21.16pp [+3.28,+26.25] SIG

## crossfit (leaky contrast)  -- experts by AUC: dinov3, vjepa, fsfm, freq
- all-wrong curve: K1=14.8%, K2=6.8%, K3=4.4%, K4=2.3%
- **diversity law** all-wrong K2−K4: +4.46pp [+2.79,+5.89] SIG
- fusion worst_family_auc (invb − best_single): +4.23pp [+2.99,+6.75] SIG
- fusion aurc_lower (invb − best_single): +1.65pp [+0.63,+2.68] SIG
- fusion tpr_at_1pct (invb − best_single): +15.82pp [+3.96,+22.57] SIG

## lodo (leaky contrast)  -- experts by AUC: dinov3, vjepa, fsfm, freq
- all-wrong curve: K1=15.3%, K2=7.1%, K3=4.6%, K4=2.2%
- **diversity law** all-wrong K2−K4: +4.86pp [+3.04,+6.29] SIG
- fusion worst_family_auc (invb − best_single): +6.69pp [+2.99,+7.88] SIG
- fusion aurc_lower (invb − best_single): +2.03pp [+0.87,+2.98] SIG
- fusion tpr_at_1pct (invb − best_single): +21.40pp [+3.68,+26.99] SIG

