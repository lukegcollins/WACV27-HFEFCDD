"""Test the leakage-reversal extractor pulls per-protocol gate−mean edges + the
sign reversal from an operating_points-shaped dict."""
from routing.run_leakage_table import build


def _proto(gate_auc, mean_auc, gate_pauc, mean_pauc, gate_tpr, mean_tpr, ci):
    def agg(v): return {"mean": v, "std": 0.0, "values": [v]}
    rank = {"auc": {"gate": agg(gate_auc), "mean": agg(mean_auc), "invb": agg(mean_auc + 0.002),
                    "best_single": agg(mean_auc - 0.015), "_wins": {"gate>mean": "0/3"}},
            "pauc5": {"gate": agg(gate_pauc), "mean": agg(mean_pauc)},
            "tpr1": {"gate": agg(gate_tpr), "mean": agg(mean_tpr)}}
    rob = {"ci_auc": {"gate_minus_mean": ci,
                      "invb_minus_mean": {"delta": 0.002, "lo": 0.0005, "hi": 0.003, "significant": True}}}
    return {"rank": rank, "robustness": rob}


def test_build_extracts_reversal_and_deltas():
    d = {"seeds": [42, 137, 1729], "by_protocol": {
        "crossfit": _proto(0.957, 0.956, 0.87, 0.865, 0.70, 0.68,
                            {"delta": 0.001, "lo": -0.0002, "hi": 0.0022, "significant": False}),
        "lodo": _proto(0.955, 0.955, 0.872, 0.864, 0.70, 0.678,
                       {"delta": -0.001, "lo": -0.0025, "hi": 0.0005, "significant": False}),
        "lofo": _proto(0.952, 0.955, 0.864, 0.864, 0.667, 0.677,
                       {"delta": -0.0033, "lo": -0.0068, "hi": -0.0005, "significant": True}),
    }}
    res = build(d)
    assert res["reversal"]["reverses_sign"] is True          # +early -> -lofo
    assert res["rows"]["lofo"]["gate_minus_mean"]["auc"]["significant"] is True
    assert res["rows"]["lofo"]["gate_minus_mean"]["tpr1"] < 0   # low-FPR edge reverses
    assert res["rows"]["lofo"]["invb_minus_mean_auc"]["delta"] > 0   # invb holds
