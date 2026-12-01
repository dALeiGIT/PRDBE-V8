"""Summary statistics and the permutation test."""

from typing import Sequence

import numpy as np


def co_dyeing_fraction(delta: np.ndarray) -> float:
    """Proportion of windows with dA_intra > 0."""
    delta = np.asarray(delta, dtype=float)
    if delta.size == 0:
        return float("nan")
    return float(np.mean(delta > 0))


def strength_coupling(strength_a: np.ndarray, strength_b: np.ndarray) -> float:
    """Pearson correlation between the two fields' topological strength series.

    The coarse proxy for phase alignment used throughout the manuscript.
    """
    a = np.asarray(strength_a, dtype=float)
    b = np.asarray(strength_b, dtype=float)
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def permutation_peaks(run_deltas: Sequence[np.ndarray], n_perm: int = 1000,
                      seed: int = 0) -> dict:
    """Window-label permutation within runs, for the co-dyeing peak and the
    friction trough.

    The statistic is the maximum and the minimum of the across-run mean series.
    The null keeps each run's own marginal distribution and destroys the temporal
    order inside the run; it therefore asks whether the observed peak and trough
    could have arisen from an arbitrary ordering of the same windows.

    p-values use the (1 + count) / (1 + n_perm) estimator, so a p of 0 is never
    reported.
    """
    M = np.vstack([np.asarray(x, dtype=float) for x in run_deltas])
    n_windows = M.shape[1]
    if not np.all(M.shape[1] == n_windows):
        raise ValueError("runs must have equal window counts to be averaged")

    observed = M.mean(axis=0)
    obs_peak = float(np.max(observed))
    obs_trough = float(np.min(observed))

    rng = np.random.default_rng(seed)
    null_peak = np.empty(n_perm)
    null_trough = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = np.empty_like(M)
        for j in range(M.shape[0]):
            shuffled[j] = M[j, rng.permutation(n_windows)]
        mean_series = shuffled.mean(axis=0)
        null_peak[i] = mean_series.max()
        null_trough[i] = mean_series.min()

    p_peak = float((1 + np.sum(null_peak >= obs_peak)) / (1 + n_perm))
    p_trough = float((1 + np.sum(null_trough <= obs_trough)) / (1 + n_perm))

    return {
        "peak": obs_peak,
        "trough": obs_trough,
        "p_peak": p_peak,
        "p_trough": p_trough,
        "peak_window": int(np.argmax(observed)),
        "trough_window": int(np.argmin(observed)),
        "n_perm": int(n_perm),
        "n_runs": int(M.shape[0]),
        "mean_series": observed,
    }
