"""Figures.

Four panels recur in the manuscript and in the appendix:

    strength  beta_1 topological strength of the two fields versus time
    delta     dA_intra versus time, co-dyeing and friction filled separately
    tau       mean loop lifetime versus time
    phase     scattering of (A(Omega_A), A(Omega_B)) coloured by window index

The functions below take pre-computed arrays, not ``RunResult`` objects, so the
same code draws a single run and a group average.
"""

from typing import Iterable, Sequence, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .config import PALETTE, WindowConfig  # noqa: E402

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "dejavusans"
plt.rcParams["axes.unicode_minus"] = False

LABEL_A = r"DMN ($\Omega_A$)"
LABEL_B = r"CEN ($\Omega_B$)"
DELTA = r"$\Delta A_{\mathrm{intra}}$"


def _style(ax, xlabel: str = "", ylabel: str = "", title: str = "") -> None:
    ax.grid(True, color=PALETTE["grid"], linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#888888")
    ax.tick_params(labelsize=8, colors=PALETTE["text"])
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=8.5)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8.5)
    if title:
        ax.set_title(title, fontsize=9, color=PALETTE["text"])


def panel_strength(ax, time_s: np.ndarray, a: np.ndarray, b: np.ndarray,
                   a_sd: np.ndarray = None, b_sd: np.ndarray = None,
                   title: str = "Topological Strength") -> None:
    if a_sd is not None:
        ax.fill_between(time_s, a - a_sd, a + a_sd, color=PALETTE["dmn"], alpha=0.18, linewidth=0)
    if b_sd is not None:
        ax.fill_between(time_s, b - b_sd, b + b_sd, color=PALETTE["cen"], alpha=0.18, linewidth=0)
    ax.plot(time_s, a, color=PALETTE["dmn"], linewidth=1.1, label=LABEL_A)
    ax.plot(time_s, b, color=PALETTE["cen"], linewidth=1.1, label=LABEL_B)
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    _style(ax, "Time (s)", r"$\beta_1$ strength", title)


def panel_delta(ax, time_s: np.ndarray, delta: np.ndarray, sd: np.ndarray = None,
                title: str = "Intra-Container Topological Emergence") -> None:
    if sd is not None:
        ax.fill_between(time_s, delta - sd, delta + sd, color=PALETTE["delta"], alpha=0.16,
                        linewidth=0)
    ax.fill_between(time_s, 0, np.clip(delta, 0, None), color=PALETTE["co_dyeing"], alpha=0.55,
                    linewidth=0, label=r"Co-dyeing ($\Delta A > 0$)")
    ax.fill_between(time_s, np.clip(delta, None, 0), 0, color=PALETTE["friction"], alpha=0.55,
                    linewidth=0, label=r"Friction ($\Delta A < 0$)")
    ax.plot(time_s, delta, color=PALETTE["delta"], linewidth=1.2, label=DELTA)
    ax.axhline(0.0, color="#666666", linewidth=0.7)
    ax.legend(fontsize=7, loc="lower right", frameon=True, framealpha=0.9,
              facecolor="white", edgecolor="none")
    _style(ax, "Time (s)", DELTA, title)


def panel_tau(ax, time_s: np.ndarray, tau: np.ndarray, sd: np.ndarray = None,
              title: str = "Mean Loop Lifetime") -> None:
    if sd is not None:
        ax.fill_between(time_s, tau - sd, tau + sd, color=PALETTE["tau"], alpha=0.18, linewidth=0)
    ax.plot(time_s, tau, color=PALETTE["tau"], linewidth=1.2, label=r"Mean loop lifetime $\tau$")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    _style(ax, "Time (s)", r"$\tau = A\,/\,n_1$", title)


def panel_phase(ax, a: np.ndarray, b: np.ndarray, index: np.ndarray = None,
                title: str = "Phase Space") -> None:
    if index is None:
        index = np.arange(a.size)
    sc = ax.scatter(a, b, c=index, cmap="viridis", s=16, edgecolor="none")
    cb = plt.colorbar(sc, ax=ax, pad=0.015)
    cb.set_label("Window index", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    _style(ax, r"DMN $\beta_1$ strength", r"CEN $\beta_1$ strength", title)


def shade_events(ax, blocks: Iterable[Tuple[float, float]], alpha: float = 0.18) -> None:
    for start, stop in blocks:
        ax.axvspan(start, stop, color="#9e9e9e", alpha=alpha, linewidth=0)


def stack_panels(results: Sequence, cfg: WindowConfig, panels: Sequence[str],
                 out_path: str, title: str = "", dpi: int = 300) -> str:
    """Draw one figure from one or more ``RunResult`` objects.

    With several runs, the curves are averaged and the band is ±1 SD across runs.
    """
    results = list(results)
    n = len(panels)
    fig, axes = plt.subplots(n, 1, figsize=(7.2, 1.95 * n + 0.4), sharex=False)
    if n == 1:
        axes = [axes]

    def stack(attr):
        return np.vstack([getattr(r, attr) for r in results])

    time_s = results[0].start * cfg.t_r
    mean = {k: stack(k).mean(axis=0) for k in
            ("strength_a", "strength_b", "delta_a", "tau")}
    sd = {k: stack(k).std(axis=0, ddof=1) if len(results) > 1 else None for k in
          ("strength_a", "strength_b", "delta_a", "tau")}

    for ax, kind in zip(axes, panels):
        if kind == "strength":
            panel_strength(ax, time_s, mean["strength_a"], mean["strength_b"],
                           sd["strength_a"], sd["strength_b"])
        elif kind == "delta":
            panel_delta(ax, time_s, mean["delta_a"], sd["delta_a"])
        elif kind == "tau":
            panel_tau(ax, time_s, mean["tau"], sd["tau"])
        elif kind == "phase":
            ax.clear()
            panel_phase(ax, mean["strength_a"], mean["strength_b"])
        else:
            raise ValueError(f"unknown panel {kind!r}")

    if title:
        fig.suptitle(title, fontsize=10, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path
