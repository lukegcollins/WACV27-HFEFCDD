import numpy as np
from routing.metrics import auc, bce, eer

def test_auc_perfect_and_random():
    y = np.array([0, 0, 1, 1])
    assert auc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert abs(auc(np.array([0.5, 0.5, 0.5, 0.5]), y) - 0.5) < 1e-9

def test_bce_lower_when_confident_correct():
    y = np.array([1, 0])
    confident = bce(np.array([0.99, 0.01]), y)
    unsure = bce(np.array([0.6, 0.4]), y)
    assert (confident < unsure).all()

def test_eer_is_zero_for_perfect_separation():
    y = np.array([0, 0, 1, 1])
    assert eer(np.array([0.1, 0.2, 0.8, 0.9]), y) < 1e-6
