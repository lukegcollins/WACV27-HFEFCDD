# Tail robustness -- the constructive positive the corner theorem permits

**Verdict:** TAIL POSITIVE under honest LOFO -- diversity law (all-wrong K2->K5 −5.3pp, sig); fusion robustness: worst_family_auc, aurc_lower, tpr_at_1pct

## lofo (HONEST)  -- experts by AUC: dinov3, vjepa, fsfm, xclip, freq
- all-wrong curve: K1=15.2%, K2=7.1%, K3=4.6%, K4=3.7%, K5=1.8%
- **diversity law** all-wrong K2−K5: +5.26pp [+3.54,+6.74] SIG
- **marginal** all-wrong K4−K5 (value of expert #5): +1.89pp [+0.88,+2.90] SIG
- fusion worst_family_auc (invb − best_single): +3.84pp [+2.90,+4.79] SIG
- fusion aurc_lower (invb − best_single): +1.79pp [+0.80,+2.58] SIG
- fusion tpr_at_1pct (invb − best_single): +20.05pp [+4.09,+28.64] SIG

## crossfit (leaky contrast)  -- experts by AUC: dinov3, vjepa, fsfm, xclip, freq
- all-wrong curve: K1=14.8%, K2=6.8%, K3=4.4%, K4=3.4%, K5=1.8%
- **diversity law** all-wrong K2−K5: +5.01pp [+3.24,+6.59] SIG
- **marginal** all-wrong K4−K5 (value of expert #5): +1.63pp [+0.85,+2.48] SIG
- fusion worst_family_auc (invb − best_single): +4.09pp [+2.99,+4.77] SIG
- fusion aurc_lower (invb − best_single): +1.55pp [+0.70,+2.37] SIG
- fusion tpr_at_1pct (invb − best_single): +15.56pp [+4.68,+23.70] SIG

## lodo (leaky contrast)  -- experts by AUC: dinov3, vjepa, fsfm, xclip, freq
- all-wrong curve: K1=15.3%, K2=7.1%, K3=4.6%, K4=3.6%, K5=1.7%
- **diversity law** all-wrong K2−K5: +5.38pp [+3.61,+6.85] SIG
- **marginal** all-wrong K4−K5 (value of expert #5): +1.91pp [+0.89,+2.93] SIG
- fusion worst_family_auc (invb − best_single): +6.54pp [+3.00,+7.14] SIG
- fusion aurc_lower (invb − best_single): +1.84pp [+0.85,+2.66] SIG
- fusion tpr_at_1pct (invb − best_single): +20.84pp [+4.73,+28.62] SIG

