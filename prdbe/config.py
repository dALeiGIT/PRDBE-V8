"""Every number that enters a figure lives here.

Changing a value in this file is the only supported way to change an analysis.
The defaults are the settings reported in the manuscript; they are frozen so
that a rerun cannot silently differ from the published analysis.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class WindowConfig:
    """Sliding-window and filtration settings."""

    t_r: float = 2.34          # repetition time, seconds (7 T resting data)
    window_tr: int = 15        # window length in TR
    step_tr: int = 3           # step in TR (80 % overlap)
    dist_cap: float = 0.60     # filtration range [0, cap], d = 1 - |r|
    max_dim: int = 1           # homology dimension reported

    @property
    def window_s(self) -> float:
        return self.window_tr * self.t_r

    @property
    def min_abs_r(self) -> float:
        """Smallest |r| retained by the distance truncation."""
        return 1.0 - self.dist_cap


@dataclass(frozen=True)
class AtlasConfig:
    """Parcellation and the rule that splits it into two fields."""

    n_rois: int = 400
    networks: int = 7
    resolution_mm: int = 2
    dmn_token: str = "Default"   # Schaefer label substring -> Omega_A
    cen_token: str = "Cont"      # Schaefer label substring -> Omega_B


@dataclass(frozen=True)
class FilterConfig:
    """Preprocessing. ``gsr`` differs between the two datasets by design of the
    original scripts, not by choice; see README, 'Reproducibility notes'."""

    low_hz: float = 0.01
    high_hz: float = 0.10
    detrend: bool = True
    zscore: bool = True
    gsr_rest: bool = True
    gsr_task: bool = False


@dataclass(frozen=True)
class StatsConfig:
    """Inference."""

    n_perm: int = 1000
    seed: int = 20261201


PALETTE = {
    "dmn": "#2f6fb0",
    "cen": "#c0392b",
    "delta": "#6b4c9a",
    "co_dyeing": "#7fc97f",
    "friction": "#f4a460",
    "tau": "#3f8f5f",
    "grid": "#d9d9d9",
    "text": "#222222",
}
