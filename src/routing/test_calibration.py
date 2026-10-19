import numpy as np
from routing.calibration import IsotonicCalibrator

def test_isotonic_is_monotonic_and_bounded():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, 500)
    # true prob is a squashed version of raw; labels drawn from it
    true_p = raw ** 2
    y = (rng.uniform(0, 1, 500) < true_p).astype(int)
    cal = IsotonicCalibrator().fit(raw, y)
    out = cal.apply(np.array([0.0, 0.25, 0.5, 0.75, 1.0]))
    assert np.all(np.diff(out) >= -1e-9)        # monotone non-decreasing
    assert out.min() >= 0.0 and out.max() <= 1.0

def test_calibration_improves_or_keeps_bce_on_train():
    rng = np.random.default_rng(1)
    raw = rng.uniform(0, 1, 1000)
    y = (rng.uniform(0, 1, 1000) < raw).astype(int)
    cal = IsotonicCalibrator().fit(raw, y)
    from routing.metrics import bce
    assert bce(cal.apply(raw), y).mean() <= bce(raw, y).mean() + 1e-6
