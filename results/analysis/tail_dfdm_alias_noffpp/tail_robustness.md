# Tail robustness -- the constructive positive the corner theorem permits

**Verdict:** TAIL POSITIVE under honest LOFO -- diversity law (all-wrong K2->K4 −4.9pp, sig); fusion robustness: worst_family_auc, aurc_lower, tpr_at_1pct

## lofo (HONEST)  -- experts by AUC: dinov3, vjepa, fsfm, freq
- all-wrong curve: K1=15.7%, K2=7.3%, K3=4.9%, K4=2.5%
- **diversity law** all-wrong K2−K4: +4.88pp [+3.09,+6.20] SIG
- fusion worst_family_auc (invb − best_single): +4.12pp [+2.90,+5.27] SIG
- fusion aurc_lower (invb − best_single): +2.13pp [+0.88,+2.95] SIG
- fusion tpr_at_1pct (invb − best_single): +22.48pp [+4.22,+27.10] SIG

## crossfit (leaky contrast)  -- experts by AUC: dinov3, vjepa, fsfm, freq
- all-wrong curve: K1=15.3%, K2=7.0%, K3=4.6%, K4=2.4%
- **diversity law** all-wrong K2−K4: +4.59pp [+2.85,+6.00] SIG
- fusion worst_family_auc (invb − best_single): +4.24pp [+3.02,+5.16] SIG
- fusion aurc_lower (invb − best_single): +1.74pp [+0.65,+2.72] SIG
- fusion tpr_at_1pct (invb − best_single): +16.76pp [+5.11,+23.19] SIG

## lodo (leaky contrast)  -- experts by AUC: dinov3, vjepa, fsfm, freq
- all-wrong curve: K1=16.0%, K2=7.4%, K3=4.9%, K4=2.4%
- **diversity law** all-wrong K2−K4: +5.01pp [+3.12,+6.32] SIG
- fusion worst_family_auc (invb − best_single): +6.77pp [+3.03,+7.91] SIG
- fusion aurc_lower (invb − best_single): +2.14pp [+0.89,+3.00] SIG
- fusion tpr_at_1pct (invb − best_single): +22.55pp [+4.61,+27.33] SIG

