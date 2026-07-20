"""Step 1 estimator primitives: least-squares helpers.

OMP/SOMP are introduced in Step 2.  They are intentionally not imported
before ``greedy.py`` exists, so importing :mod:`rglg.estimators` remains valid
at the end of Step 1.
"""

from rglg.estimators.ls import (
    dft_ls,
    least_squares,
    oracle_support_ls,
    scatter_to_full,
)
__all__ = [
    "least_squares",
    "scatter_to_full",
    "dft_ls",
    "oracle_support_ls",
]
