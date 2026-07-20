"""Out-of-sample monitor statistics shared by later RG-LG stages."""

from __future__ import annotations

import numpy as np


def normalized_monitor_residual(
    observations: np.ndarray,
    predictions: np.ndarray,
    noise_variance: float,
    epsilon: float = 0.0,
) -> float:
    """Return residual energy normalized per complex observation.

    ``noise_variance`` means ``E[|n|^2]`` for one complex sample.  Both SMV
    arrays ``(N_monitor,)`` and MMV arrays ``(N_monitor, T)`` are accepted.
    The denominator uses ``residual.size`` and therefore includes the missing
    factor ``T`` in the MMV case.  Under a correct independent-noise model the
    statistic has expectation approximately one.
    """
    observed = np.asarray(observations)
    predicted = np.asarray(predictions)
    if observed.shape != predicted.shape:
        raise ValueError("observations and predictions must have the same shape")
    if observed.ndim not in (1, 2) or observed.size == 0:
        raise ValueError("monitor arrays must be non-empty SMV or MMV arrays")
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(predicted)):
        raise ValueError("monitor arrays must contain only finite values")
    if not np.isfinite(noise_variance) or noise_variance < 0.0:
        raise ValueError("noise_variance must be finite and non-negative")
    if not np.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and non-negative")

    denominator = observed.size * float(noise_variance) + float(epsilon)
    if denominator <= 0.0:
        raise ValueError("the monitor-residual denominator must be positive")
    residual = observed - predicted
    energy = float(np.vdot(residual, residual).real)
    return energy / denominator
