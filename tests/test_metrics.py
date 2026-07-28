import numpy as np
import pytest

from rglg.metrics import linear_to_db, nmse_db, nmse_linear, support_recall


def test_nmse_linear_and_db_are_explicit():
    truth = np.array([1.0, 0.0])
    estimate = np.array([0.5, 0.0])
    assert nmse_linear(estimate, truth) == pytest.approx(0.25)
    assert nmse_db(estimate, truth) == pytest.approx(-6.020599913279624)
    assert linear_to_db(0.25) == pytest.approx(nmse_db(estimate, truth))


def test_nmse_rejects_undefined_or_nonfinite_inputs():
    with pytest.raises(ValueError, match="zero truth"):
        nmse_linear(np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="finite"):
        nmse_linear(np.array([np.nan]), np.ones(1))


def test_support_recall_exact_and_tolerant():
    estimated = np.array([3, 8, 20])
    truth = np.array([2, 8, 17])
    assert support_recall(estimated, truth) == pytest.approx(1.0 / 3.0)
    assert support_recall(estimated, truth, tolerance=1) == pytest.approx(2.0 / 3.0)
