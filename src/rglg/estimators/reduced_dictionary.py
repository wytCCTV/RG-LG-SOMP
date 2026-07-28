"""Stage-3 reduced-dictionary candidate sets.

Only the frozen local neighbourhood lives here for now.  Scout grids, the
monitor gate, directed expansion, and reset logic are later Stage-3 modules
and must not be added before their pre-registered experiments (route.md §7.2).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np


def local_neighborhood(
    support_prev: Iterable[int] | np.ndarray,
    radius: int,
    grid_size: int,
) -> np.ndarray:
    """Return the union of ``[idx-radius, idx+radius]`` fine-grid columns.

    Exactly the pseudocode frozen in the experiment plan (03 §8.2): intervals
    are clipped to ``[0, grid_size)``, overlapping intervals are de-duplicated,
    and the result is sorted so equal-correlation tie-breaks stay reproducible.
    """
    radius = int(radius)
    grid_size = int(grid_size)
    if radius < 0:
        raise ValueError("radius must be non-negative")
    if grid_size < 1:
        raise ValueError("grid_size must be positive")
    support = np.asarray(list(support_prev), dtype=int)
    if support.ndim != 1 or support.size == 0:
        raise ValueError("support_prev must be a non-empty one-dimensional array")
    if np.any((support < 0) | (support >= grid_size)):
        raise ValueError("support_prev lies outside the dictionary grid")

    # Vectorised union of clipped intervals; identical output to the §8.2
    # set-based pseudocode (sorted unique ints) — pinned by unit tests.
    offsets = np.arange(-radius, radius + 1, dtype=int)
    columns = np.clip(support[:, None] + offsets[None, :], 0, grid_size - 1)
    return np.unique(columns)
