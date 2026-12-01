"""Single-subject task run: Figure 3, with task blocks shaded.

    python experiments/exp_task_single.py --bids-root /path/to/ds001618 \
        --subject 01 --task autobio --run 01 --out results

The events file is read only to mark the blocks. A scan whose events cover the
whole duration has no resting baseline inside it, and the figure will show that
plainly; the script does not silently manufacture a contrast.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prdbe import AtlasConfig, FilterConfig, WindowConfig  # noqa: E402
from prdbe.atlas import fetch_schaefer, field_indices_from_values  # noqa: E402
from prdbe.plots import panel_delta, panel_phase, panel_strength, shade_events  # noqa: E402
from prdbe.series import (  # noqa: E402
    events_to_windows,
    load_events,
    preprocess,
    read_repetition_time,
    resolve_bold,
    roi_means,
)
from prdbe.stats import co_dyeing_fraction, strength_coupling  # noqa: E402
from prdbe.topology import analyse_run  # noqa: E402

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--run", default="01")
    parser.add_argument("--out", default="results")
    parser.add_argument("--tr", type=float, default=None,
                        help="repetition time; read from the BIDS sidecar if omitted")
    args = parser.parse_args()

    acfg, fcfg = AtlasConfig(), FilterConfig()

    atlas_img, names = fetch_schaefer(acfg.n_rois, acfg.networks, acfg.resolution_mm)
    bold = resolve_bold(args.bids_root, args.subject, args.task, args.run)
    wcfg = WindowConfig(t_r=read_repetition_time(bold, args.tr))

    ts, labels = roi_means(bold, atlas_img)
    idx_a, idx_b, kept = field_indices_from_values(
        labels, names, acfg.dmn_token, acfg.cen_token)
    ts = preprocess(ts, fcfg, wcfg, gsr=fcfg.gsr_task)

    res = analyse_run(ts, idx_a, idx_b, wcfg)

    events_path = bold.replace("_bold.nii.gz", "_events.tsv").replace("_bold.nii", "_events.tsv")
    blocks = load_events(events_path) if os.path.exists(events_path) else []
    covered = events_to_windows(blocks, wcfg.t_r, wcfg.window_tr, wcfg.step_tr, ts.shape[0])

    summary = {
        "bold": bold,
        "n_windows": len(res),
        "co_dyeing_fraction": co_dyeing_fraction(res.delta_a),
        "coupling": strength_coupling(res.strength_a, res.strength_b),
        "delta_min": float(res.delta_a.min()),
        "delta_max": float(res.delta_a.max()),
        "windows_under_task": len(covered),
        "coverage": len(covered) / max(len(res), 1),
        "events_file": events_path if os.path.exists(events_path) else None,
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "task_single_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    time_s = res.start * wcfg.t_r
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4))
    panel_strength(axes[0], time_s, res.strength_a, res.strength_b,
                   title=f"sub-{args.subject} {args.task} run-{args.run}")
    panel_delta(axes[1], time_s, res.delta_a)
    panel_phase(axes[2], res.strength_a, res.strength_b)
    for ax in axes[:2]:
        shade_events(ax, blocks)
    fig.tight_layout()
    out_fig = os.path.join(args.out, "figures", f"fig3_task_sub-{args.subject}_{args.task}.png")
    os.makedirs(os.path.dirname(out_fig), exist_ok=True)
    fig.savefig(out_fig, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"wrote {out_fig}")


if __name__ == "__main__":
    main()
