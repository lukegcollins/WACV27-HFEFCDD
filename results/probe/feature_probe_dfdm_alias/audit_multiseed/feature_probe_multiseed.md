# Feature-fusion gate -- multi-seed summary (3 seeds)

| combiner | macro AUC | micro AUC |
|---|---|---|
| best_single | 0.9301±0.0018 | 0.9036±0.0092 |
| mean | 0.9508±0.0006 | 0.9326±0.0008 |
| stack | 0.9534±0.0011 | 0.9347±0.0014 |
| **invb** | 0.9528±0.0008 | 0.9342±0.0010 |
| gate | 0.9502±0.0009 | 0.9279±0.0011 |
| **probe** | 0.9483±0.0027 | 0.9456±0.0026 |

Probe − reference (mean±std over seeds; significant-seed count):
- vs invb: macro Δ=-0.0046±0.0035 (0/3 sig)  |  micro Δ=0.0114±0.0035 (1/3 sig)
- vs mean: macro Δ=-0.0026±0.0033 (0/3 sig)  |  micro Δ=0.0130±0.0033 (1/3 sig)
- vs best_single: macro Δ=0.0182±0.0041 (3/3 sig)  |  micro Δ=0.0419±0.0118 (3/3 sig)
