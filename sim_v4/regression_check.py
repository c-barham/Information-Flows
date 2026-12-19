"""Compare legacy-mode runs of sim_v4 with the original v3 result CSVs.

Example::

    python -m sim_v4.regression_check --trials 20 --time-steps 4000
    python -m sim_v4.regression_check --trials 20 --time-steps 1000 2000 4000 8000 --in-degree 3

For each in-degree d and time-series length T, runs the no-triad (control) condition at
the requested (P, Qmax) cells and prints the mean Spearman correlation next to the
values in ``output/test_heatmaps_18_DAG{d}_v{0..3}/triad_participation_30/
control_rank_results.csv``. The submitted figures match the ``_v2`` runs.
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import pandas as pd

from .pipeline import TrialConfig, run_trial

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def v3_value(d, version, P, Q):
    f = os.path.join(ROOT, "output", f"test_heatmaps_18_DAG{d}_v{version}",
                     "triad_participation_30", "control_rank_results.csv")
    if not os.path.exists(f):
        return float("nan")
    df = pd.read_csv(f, index_col=0)
    return float(df.loc[P, f"{Q}"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--time-steps", type=int, nargs="+", default=[4000])
    ap.add_argument("--in-degree", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cells", type=str, nargs="+", default=["0.7,0.9", "0.1,0.6", "0.4,0.3"],
                    help="P,Qmax pairs")
    ap.add_argument("--seed", type=int, default=20261211)
    ap.add_argument("--no-legacy", action="store_true", help="also run the revised pipeline")
    args = ap.parse_args()

    rows = []
    for d in args.in_degree:
        for cell in args.cells:
            P, Q = (float(x) for x in cell.split(","))
            for T in args.time_steps:
                for legacy in ([True, False] if args.no_legacy else [True]):
                    cfg = TrialConfig(time_steps=T, in_degree=d, P=P, Qmax=Q, triad_counts=(0,),
                                      topk=False, baselines=False, triad_diagnostics=False,
                                      legacy=legacy)
                    t0 = time.time()
                    vals = [run_trial(cfg, args.seed + 1000 * i)[0][0]["spearman"]
                            for i in range(args.trials)]
                    rows.append({"d": d, "P": P, "Qmax": Q, "T": T, "legacy": legacy,
                                 "mean": np.nanmean(vals), "sd": np.nanstd(vals),
                                 "n_nan": int(np.sum(np.isnan(vals))),
                                 "sec_per_trial": (time.time() - t0) / args.trials,
                                 **{f"v3_v{v}": v3_value(d, v, P, Q) for v in range(4)}})
                    print(pd.DataFrame(rows[-1:]).round(3).to_string(index=False, header=len(rows) == 1))
    out = pd.DataFrame(rows)
    print("\nSummary\n", out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
