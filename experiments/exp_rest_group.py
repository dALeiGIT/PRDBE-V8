"""Group-level resting state: Figure 1 and the permutation test.

    python experiments/exp_rest_group.py --bids-root /path/to/7t_root \
        --subjects 011 012 013 --runs 01 02 03 --out results

Expects BIDS layout ``sub-<id>/func/sub-<id>_task-rest_run-<r>_bold.nii[.gz]``.
Writes per-run arrays to ``results/rest_group.npz``, the four-panel figure to
``results/figures/fig1_rest_group.png`` and a summary to stdout.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prdbe import AtlasConfig, FilterConfig, StatsConfig, WindowConfig  # noqa: E402
from prdbe.atlas import fetch_schaefer, field_indices_from_values  # noqa: E402
from prdbe.plots import stack_panels  # noqa: E402
from prdbe.series import (  # noqa: E402
    preprocess,
    read_repetition_time,
    resolve_bold,
    roi_means,
)
from prdbe.stats import co_dyeing_fraction, permutation_peaks, strength_coupling  # noqa: E402
from prdbe.topology import analyse_run  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True)
    parser.add_argument("--subjects", nargs="+", required=True)
    parser.add_argument("--runs", nargs="+", default=["01"])
    parser.add_argument("--task", default="rest")
    parser.add_argument("--out", default="results")
    parser.add_argument("--no-gsr", action="store_true")
    parser.add_argument("--tr", type=float, default=None,
                        help="override the sidecar RepetitionTime")
    args = parser.parse_args()

    wcfg, acfg = WindowConfig(), AtlasConfig()
    fcfg, scfg = FilterConfig(), StatsConfig()

    atlas_img, names = fetch_schaefer(acfg.n_rois, acfg.networks, acfg.resolution_mm)

    results, tags = [], []
    tr_used = None
    for subject in args.subjects:
        for run in args.runs:
            path = resolve_bold(args.bids_root, subject, args.task, run)
            ts, labels = roi_means(path, atlas_img)
            if not results:
                idx_a, idx_b, kept = field_indices_from_values(
                    labels, names, acfg.dmn_token, acfg.cen_token)
                print(f"parcels: {len(kept)}  field A: {len(idx_a)}  field B: {len(idx_b)}")
            run_wcfg = WindowConfig(t_r=read_repetition_time(path, args.tr or wcfg.t_r))
            if tr_used is None:
                tr_used = run_wcfg.t_r
            ts = preprocess(ts, fcfg, run_wcfg, gsr=not args.no_gsr)
            res = analyse_run(ts, idx_a, idx_b, run_wcfg)
            results.append(res)
            tags.append(f"sub-{subject}_run-{run}")
            print(f"  {tags[-1]}: windows={len(res)} "
                  f"dA=[{res.delta_a.min():+.3f}, {res.delta_a.max():+.3f}]")

    wcfg = WindowConfig(t_r=tr_used if tr_used is not None else wcfg.t_r)

    os.makedirs(os.path.join(args.out, "figures"), exist_ok=True)
    np.savez(
        os.path.join(args.out, "rest_group.npz"),
        tags=np.asarray(tags),
        delta_a=np.vstack([r.delta_a for r in results]),
        strength_a=np.vstack([r.strength_a for r in results]),
        strength_b=np.vstack([r.strength_b for r in results]),
        tau=np.vstack([r.tau for r in results]),
        start=results[0].start,
    )

    perm = permutation_peaks([r.delta_a for r in results], scfg.n_perm, scfg.seed)
    coupling = [strength_coupling(r.strength_a, r.strength_b) for r in results]
    summary = {
        "n_runs": len(results),
        "peak": perm["peak"],
        "trough": perm["trough"],
        "p_peak": perm["p_peak"],
        "p_trough": perm["p_trough"],
        "peak_window": perm["peak_window"],
        "trough_window": perm["trough_window"],
        "coupling_mean": float(np.nanmean(coupling)),
        "coupling_per_run": [float(x) for x in coupling],
        "co_dyeing_fraction": float(np.mean([co_dyeing_fraction(r.delta_a) for r in results])),
    }
    with open(os.path.join(args.out, "rest_group_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print(f"\npeak {summary['peak']:+.3f} (p={summary['p_peak']:.3f})  "
          f"trough {summary['trough']:+.3f} (p={summary['p_trough']:.3f})  "
          f"mean r={summary['coupling_mean']:.2f}")

    out_fig = os.path.join(args.out, "figures", "fig1_rest_group.png")
    stack_panels(results, wcfg, ("strength", "delta", "tau", "phase"), out_fig,
                 title=f"Group level, N={len(results)} runs")
    print(f"wrote {out_fig}")


if __name__ == "__main__":
    main()
