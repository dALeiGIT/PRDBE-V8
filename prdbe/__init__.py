"""PRDBE-V8: topological co-dyeing and friction within one functional container.

Reference implementation of the analysis in the V8 manuscript. The package is
deliberately small: it does one thing, namely measure the increment of the joint
persistent homology of two functional fields over the sum of its parts, window
by window, and it keeps every parameter in ``config``.
"""

from .config import WindowConfig, AtlasConfig, FilterConfig, StatsConfig, PALETTE
from .topology import (
    corr_windows,
    distance_from_corr,
    persistence,
    total_persistence,
    n_loops,
    analyse_run,
    RunResult,
)
from .stats import co_dyeing_fraction, permutation_peaks, strength_coupling

__all__ = [
    "WindowConfig",
    "AtlasConfig",
    "FilterConfig",
    "StatsConfig",
    "PALETTE",
    "corr_windows",
    "distance_from_corr",
    "persistence",
    "total_persistence",
    "n_loops",
    "analyse_run",
    "RunResult",
    "co_dyeing_fraction",
    "permutation_peaks",
    "strength_coupling",
]

__version__ = "1.0.0"
