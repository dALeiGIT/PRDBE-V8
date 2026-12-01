"""The three-task comparison behind Table 1.

    python experiments/exp_task_table.py --bids-root /path/to/ds001618 \
        --subject 01 --tasks autobio self nback --out results

One run per task, one participant. The output is descriptive: no inferential
statistic is computed across tasks, because three runs from one person cannot
support one. The printed ordering is a target for replication, not a result.
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from prdbe import AtlasConfig, FilterConfig, WindowConfig  # noqa: E402
from prdbe.atlas import fetch_schaefer, field_indices_from_values  # noqa: E402
from prdbe.series import (  # noqa: E402
    preprocess,
    read_repetition_time,
    resolve_bold,
    roi_means,
)
from prdbe.stats import co_dyeing_fraction, strength_coupling  # noqa: E402
from prdbe.topology import analyse_run  # noqa: E402

DEMAND = {
    "autobio": "self-reference, episodic retrieval",
    "self": "self-evaluation, inference about others",
    "nback": "external attention, updating",
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bids-root", required=True)
    parser.add_argument("--subject", required=True)
    parser.add_argument("--tasks", nargs="+", default=["autobio", "self", "nback"])
    parser.add_argument("--run", default="01")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()

    acfg, fcfg = AtlasConfig(), FilterConfig()
    atlas_img, names = fetch_schaefer(acfg.n_rois, acfg.networks, acfg.resolution_mm)

    rows = []
    for task in args.tasks:
        bold = resolve_bold(args.bids_root, args.subject, task, args.run)
        wcfg = WindowConfig(t_r=read_repetition_time(bold))
        ts, labels = roi_means(bold, atlas_img)
        idx_a, idx_b, _ = field_indices_from_values(
            labels, names, acfg.dmn_token, acfg.cen_token)
        ts = preprocess(ts, fcfg, wcfg, gsr=fcfg.gsr_task)
        res = analyse_run(ts, idx_a, idx_b, wcfg)

        row = {
            "task": task,
            "cognitive demand": DEMAND.get(task, ""),
            "r": round(strength_coupling(res.strength_a, res.strength_b), 3),
            "delta_a_intra": round(float(np.mean(res.delta_a)), 3),
            "co_dyeing_pct": round(100.0 * co_dyeing_fraction(res.delta_a), 1),
            "dmn_strength": round(float(np.mean(res.strength_a)), 2),
            "cen_strength": round(float(np.mean(res.strength_b)), 2),
            "n_windows": len(res),
        }
        rows.append(row)
        print(row)

    os.makedirs(os.path.join(args.out, "tables"), exist_ok=True)
    out_csv = os.path.join(args.out, "tables", "task_comparison.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out_csv}")

    ordered = sorted(rows, key=lambda r: r["r"])
    print("\nordered by synchronisation r:")
    for row in ordered:
        print(f"  r={row['r']:.2f}  dA={row['delta_a_intra']:+.3f}  "
              f"co-dyeing={row['co_dyeing_pct']:.1f}%  ({row['task']})")
    print("descriptive only: one participant, one run per task, "
          "no test across tasks")


if __name__ == "__main__":
    main()
