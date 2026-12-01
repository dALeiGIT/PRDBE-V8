"""Self-check that needs no data.

Run this first. It answers two questions.

1. **Is the estimator arithmetically right?** With a hard boundary the joint
   complex is the disjoint union of the two parts, its homology is the direct
   sum, and dA_intra must vanish exactly. This is the only case with an
   analytic answer, so it is the only case worth asserting on. A nonzero value
   would mean the three complexes are not built from the same filtration.

2. **Does the chain run?** Window -> correlation -> filtration -> persistence ->
   increment -> summary, end to end, on synthetic series.

The synthetic part is a plumbing test, not a model of the brain. The magnitudes
it prints depend entirely on how the generator was written and carry no
empirical meaning; do not read them as a reproduction of anything.

    python experiments/exp_synthetic_check.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prdbe import WindowConfig  # noqa: E402
from prdbe.plots import stack_panels  # noqa: E402
from prdbe.stats import co_dyeing_fraction, strength_coupling  # noqa: E402
from prdbe.topology import (  # noqa: E402
    analyse_run,
    persistence,
    total_persistence,
)

HERE = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(os.path.dirname(HERE), "results", "figures")


def check_additivity(cfg: WindowConfig = WindowConfig()) -> None:
    """Hard boundary: dA_intra must be exactly zero."""
    from scipy.spatial.distance import cdist

    rng = np.random.default_rng(7)
    n_a, n_b = 40, 40
    pts_a = rng.normal(size=(n_a, 2)) * 0.12
    pts_b = rng.normal(size=(n_b, 2)) * 0.12 + np.array([3.0, 0.0])

    d_a = cdist(pts_a, pts_a)
    d_b = cdist(pts_b, pts_b)

    d_joint = np.full((n_a + n_b, n_a + n_b), 10.0)
    d_joint[:n_a, :n_a] = d_a
    d_joint[n_a:, n_a:] = d_b
    np.fill_diagonal(d_joint, 0.0)

    a = total_persistence(persistence(d_a, cfg.dist_cap, cfg.max_dim))
    b = total_persistence(persistence(d_b, cfg.dist_cap, cfg.max_dim))
    j = total_persistence(persistence(d_joint, cfg.dist_cap, cfg.max_dim))
    delta = j - a - b

    print(f"[1] hard boundary   A_A={a:.6f}  A_B={b:.6f}  A_joint={j:.6f}  dA={delta:+.2e}")
    if abs(delta) > 1e-9:
        raise SystemExit("FAIL: the joint complex is not the disjoint union of its parts")
    print("    PASS")


def simulate(n_runs: int = 3, n_time: int = 300, n_per_field: int = 20,
             seed: int = 11):
    """Two fields driven by two latent factors with a shared component.

    Enough structure that the pipeline has edges to work with, nothing more.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_runs):
        f1 = rng.normal(size=n_time)
        f2 = rng.normal(size=n_time)
        shared = rng.normal(size=n_time)
        f1 = f1 + 0.4 * shared
        f2 = f2 + 0.4 * shared

        a = 0.8 * f1[:, None] * rng.uniform(0.7, 1.0, n_per_field)
        a += rng.normal(size=(n_time, n_per_field))
        b = 0.8 * f2[:, None] * rng.uniform(0.7, 1.0, n_per_field)
        b += rng.normal(size=(n_time, n_per_field))

        ts = np.column_stack([a, b])
        ts = (ts - ts.mean(axis=0)) / ts.std(axis=0, ddof=1)
        out.append((ts, np.arange(n_per_field), np.arange(n_per_field, 2 * n_per_field)))
    return out


def check_pipeline(cfg: WindowConfig = WindowConfig()) -> None:
    print("[2] synthetic end-to-end")
    results = []
    for i, (ts, idx_a, idx_b) in enumerate(simulate()):
        res = analyse_run(ts, idx_a, idx_b, cfg)
        results.append(res)
        print(f"    run {i + 1}: windows={len(res)}  "
              f"dA=[{res.delta_a.min():+.3f}, {res.delta_a.max():+.3f}]  "
              f"tau=[{np.nanmin(res.tau):.3f}, {np.nanmax(res.tau):.3f}]  "
              f"r={strength_coupling(res.strength_a, res.strength_b):+.2f}  "
              f"frac(dA>0)={co_dyeing_fraction(res.delta_a):.2f}")

    expected = (300 - cfg.window_tr) // cfg.step_tr + 1
    if any(len(r) != expected for r in results):
        raise SystemExit(f"FAIL: expected {expected} windows per run")
    if not all(np.all(np.isfinite(r.delta_a)) for r in results):
        raise SystemExit("FAIL: non-finite increment")

    os.makedirs(FIG_DIR, exist_ok=True)
    out = os.path.join(FIG_DIR, "synthetic_check.png")
    stack_panels(results, cfg, ("strength", "delta", "tau", "phase"), out,
                 title="Synthetic plumbing check - not a result")
    print(f"    wrote {out}")
    print("    PASS (magnitudes are arbitrary; the generator is not the brain)")


if __name__ == "__main__":
    cfg = WindowConfig()
    check_additivity(cfg)
    check_pipeline(cfg)
    print("\nAll checks passed.")
