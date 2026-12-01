"""The measurement itself.

Definition 1 (topological abundance).  For a point set Omega in one window,
A(Omega) = sum_i (d_i - b_i) over the finite one-dimensional bars [b_i, d_i) of
its persistence diagram under the filtration d = 1 - |r|.

Definition 2 (intra-container relative increment).
    dA_intra = A(Omega_A u Omega_B) - A(Omega_A) - A(Omega_B)
Positive: co-dyeing. Negative: friction.

Nothing in this module knows about brains, atlases or files. It takes a time
series and two column index arrays and returns numbers.
"""

from dataclasses import dataclass
from typing import Iterator, Tuple

import numpy as np
from ripser import ripser

from .config import WindowConfig


@dataclass
class RunResult:
    """Window-by-window output for one run."""

    start: np.ndarray          # first TR index of each window
    strength_a: np.ndarray     # A(Omega_A)
    strength_b: np.ndarray     # A(Omega_B)
    strength_joint: np.ndarray # A(Omega_A u Omega_B)
    delta_a: np.ndarray        # dA_intra
    n_loops: np.ndarray        # n_1 in the joint diagram
    tau: np.ndarray            # A / n_1, mean loop lifetime

    def __len__(self) -> int:
        return int(self.delta_a.size)


def corr_windows(ts: np.ndarray, window_tr: int, step_tr: int) -> Iterator[Tuple[int, np.ndarray]]:
    """Yield ``(start, correlation matrix)`` for each complete window."""
    n_time = ts.shape[0]
    if n_time < window_tr:
        raise ValueError(f"series of {n_time} TR is shorter than the window ({window_tr} TR)")
    for start in range(0, n_time - window_tr + 1, step_tr):
        segment = ts[start : start + window_tr]
        yield start, np.corrcoef(segment.T)


def distance_from_corr(r: np.ndarray) -> np.ndarray:
    """d = 1 - |r|, symmetrised, zero diagonal."""
    d = 1.0 - np.abs(r)
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)
    return d


def persistence(d: np.ndarray, cap: float, max_dim: int = 1) -> np.ndarray:
    """One-dimensional persistence diagram of a precomputed distance matrix."""
    dgms = ripser(d, distance_matrix=True, maxdim=max_dim, thresh=cap)["dgms"]
    return dgms[max_dim]


def total_persistence(dgm: np.ndarray) -> float:
    """Sum of finite bar lengths. Infinite bars (classes alive at ``cap``) are
    excluded: they index structure the filtration did not resolve, not structure
    that persisted."""
    if dgm is None or len(dgm) == 0:
        return 0.0
    finite = dgm[np.isfinite(dgm[:, 1])]
    if finite.size == 0:
        return 0.0
    return float(np.sum(finite[:, 1] - finite[:, 0]))


def n_loops(dgm: np.ndarray) -> int:
    """Number of finite one-dimensional bars."""
    if dgm is None or len(dgm) == 0:
        return 0
    return int(np.sum(np.isfinite(dgm[:, 1])))


def analyse_run(ts: np.ndarray, idx_a: np.ndarray, idx_b: np.ndarray,
                cfg: WindowConfig = WindowConfig()) -> RunResult:
    """Window the series, build the three complexes per window, return the series.

    Parameters
    ----------
    ts : (n_time, n_regions) array, already preprocessed and z-scored.
    idx_a, idx_b : column indices of the two fields.
    """
    idx_a = np.asarray(idx_a, dtype=int)
    idx_b = np.asarray(idx_b, dtype=int)
    if np.intersect1d(idx_a, idx_b).size:
        raise ValueError("the two fields share a region; the boundary would not be a boundary")

    starts, sa, sb, sj, da, nl = [], [], [], [], [], []

    for start, r in corr_windows(ts, cfg.window_tr, cfg.step_tr):
        d_full = distance_from_corr(r)
        d_a = d_full[np.ix_(idx_a, idx_a)]
        d_b = d_full[np.ix_(idx_b, idx_b)]

        dgm_a = persistence(d_a, cfg.dist_cap, cfg.max_dim)
        dgm_b = persistence(d_b, cfg.dist_cap, cfg.max_dim)
        dgm_j = persistence(d_full, cfg.dist_cap, cfg.max_dim)

        a = total_persistence(dgm_a)
        b = total_persistence(dgm_b)
        j = total_persistence(dgm_j)

        starts.append(start)
        sa.append(a)
        sb.append(b)
        sj.append(j)
        da.append(j - a - b)
        nl.append(n_loops(dgm_j))

    n_loops_arr = np.asarray(nl, dtype=float)
    strength_joint = np.asarray(sj, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau = np.where(n_loops_arr > 0, strength_joint / np.maximum(n_loops_arr, 1.0), np.nan)

    return RunResult(
        start=np.asarray(starts, dtype=int),
        strength_a=np.asarray(sa, dtype=float),
        strength_b=np.asarray(sb, dtype=float),
        strength_joint=strength_joint,
        delta_a=np.asarray(da, dtype=float),
        n_loops=n_loops_arr.astype(int),
        tau=tau,
    )
